//! Deterministic, headless editor model for the 3Tone universal editor.
//!
//! The model owns the dock layout, the node-graph document (using
//! [`threetone::ui_node_editor::NodeEditor`] for geometry/selection/interaction),
//! node parameters, console log, content browser, viewport camera/animation state,
//! project persistence (project directory with `project.ogon` manifest and
//! `scenes/location.native.ogon` scene in canonical [`threetone::ogon`] format;
//! JSON is an external format converted outside the editor through the CLI),
//! the in-editor Project Manager state (directory browser, New/Open/Save As,
//! bounded recent-projects config), graph validation/run through the real engine
//! [`Graph`]/[`Executor`]/[`Value`] runtime, and a bounded transactional
//! undo/redo [`CommandHistory`] for editor edits (graph, location,
//! mesh/material preview, rigging).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f32::consts::TAU;
use std::fs;
use std::io;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use threetone::assets::TextureAsset;
use threetone::collab::{PeerId, PeerPresence};
use threetone::environment_kit::{KitModuleId, SceneLayer, MAX_PARAMS_SCALE, MIN_PARAMS_SCALE};
use threetone::ga::Motor;
use threetone::location_ops::LocationOp;
use threetone::native_scene::NativeScene;
#[cfg(test)]
use threetone::net::InMemoryNetwork;
use threetone::nodes::register_core_kernels;
use threetone::ogon::{
    OgonDocument, OgonEdge, OgonEndpoint, OgonError, OgonGraph, OgonMetadata, OgonNode, OgonRole,
    OgonValue, OGON_VERSION,
};
use threetone::profile::FrameProfiler;
use threetone::runtime::{Executor, NodeKernel, Value};
use threetone::ui_core::{Color, Rect, UiTheme, Vec2};
use threetone::ui_dock::{DockError, DockLayout, PanelId, SplitDir};
use threetone::ui_dock_ui::{DockStyle, DockUiConfig, DockUiState};
#[cfg(test)]
use threetone::ui_node_editor::EditorError;
use threetone::ui_node_editor::{
    EditorCamera, EditorNodeId, LinkId, NodeEditor, NodeSpec, PortDirection, PortRef, PortSpec,
};
use threetone::{Connection, Graph, Node, NodeId};

use crate::anim_ui::AnimationWorkspaceState;
use crate::assets_ui::AssetBrowserState;
use crate::command_history::{
    CommandHistory, CommandMeta, CommandOutcome, EditorEdit, EditorEditKind, EditorHistory,
    EditorSnapshot, GraphSnapshot, HistoryError, LocationSnapshot, ViewportSnapshot,
};
use crate::dcc::DccWorkspaceState;
use crate::lang::{self, Lang};
use crate::location::{LocationParamField, LocationState};
use crate::rigging::{
    Joint, RigError, RigPreview, RigPreviewError, RigPreviewSource, RiggingState, Weight,
};
use crate::session::{
    self, CommitResult, DiscoveredHost, LeaseStart, OwnHistoryOutcome, SceneSyncReason,
    SessionArgs, SessionError, SessionLaunch, SessionNotice, SessionPanelState, SessionState,
};
use crate::story::StoryWorkspaceState;
use crate::viewport::{
    self, Bounds3, GizmoAxis, GizmoFrame, LocalBoundsKey, LocalModuleInfo, ViewProjector,
};

/// Current project schema version (OGON project `schema` attribute).
pub const PROJECT_SCHEMA: u64 = 1;
/// Canonical editor project `format` metadata value in OGON documents.
pub const PROJECT_OGON_FORMAT: &str = "3tone.editor.project";
/// Canonical editor project `schema` metadata value in OGON documents.
pub const PROJECT_OGON_SCHEMA: &str = "3tone.editor.project.v1";
/// OGON node type carrying project-level editor state.
pub const PROJECT_OGON_NODE_TYPE: &str = "Project";
/// OGON node type carrying one editor graph node.
pub const PROJECT_OGON_GRAPH_NODE_TYPE: &str = "Node";
/// OGON directed hyperedge type used for editor graph links.
pub const PROJECT_OGON_LINK_TYPE: &str = "connection";
/// Default fixed animation step for the Step command (seconds).
pub const FIXED_STEP: f32 = 1.0 / 60.0;
/// Maximum nodes accepted when loading a project.
pub const MAX_PROJECT_NODES: usize = 16_384;
/// Maximum links accepted when loading a project.
pub const MAX_PROJECT_LINKS: usize = 65_536;
/// Maximum console entries retained (ring behaviour).
pub const CONSOLE_CAPACITY: usize = 400;
/// Maximum characters kept from one console message.
pub const CONSOLE_TEXT_LIMIT: usize = 360;
/// Hit radius in screen pixels for graph ports.
pub const PORT_HIT_RADIUS: f32 = 9.0;
/// Pick radius used when finishing a link drag.
pub const PORT_PICK_RADIUS: f32 = 12.0;
/// Screen-space tolerance for link hit-testing.
pub const LINK_HIT_TOLERANCE: f32 = 6.0;
/// Number of profiler sparkline bars rendered by the Profiler panel.
pub const SPARKLINE_BARS: usize = 120;

/// Legacy sibling OGON path for a location scene next to a project file.
///
/// The canonical project directory layout stores its scene at
/// `scenes/location.native.ogon` ([`EditorModel::location_path`]); this helper
/// keeps the pre-project-directory `<stem>.location.native.ogon` convention and
/// is used as a read-only legacy fallback when a project has no canonical scene.
#[must_use]
pub fn default_location_path(project_path: &Path) -> PathBuf {
    project_path.with_extension("location.native.ogon")
}

/// Canonical project manifest file name inside a project directory.
pub const PROJECT_MANIFEST_NAME: &str = "project.ogon";
/// Project-relative location scene path.
pub const PROJECT_LOCATION_RELATIVE: &str = "scenes/location.native.ogon";
/// Project subdirectories created on creation and Save/Save As.
pub const PROJECT_SUBDIRS: [&str; 4] = ["scenes", "assets", "scripts", "saves"];
/// Maximum entries kept in the recent projects list.
pub const MAX_RECENT_PROJECTS: usize = 32;
/// Header line of the deterministic recent-project list file.
pub const RECENT_PROJECTS_HEADER: &str = "3tone.editor.recent.v1";
/// Maximum recent-project file size accepted by the loader (bytes).
const MAX_RECENT_FILE_BYTES: u64 = 1024 * 1024;
/// Maximum bytes of one stored recent project path.
const MAX_RECENT_PATH_BYTES: usize = 4096;
/// Maximum attempts when picking `NewProject`, `NewProject2`, ... names.
const MAX_NEW_PROJECT_ATTEMPTS: usize = 10_000;

/// Default visible project directory for the first launch without a project.
///
/// Uses `%USERPROFILE%/Documents/3ToneProjects/Untitled` on Windows and
/// `$HOME/3ToneProjects/Untitled` elsewhere, falling back to the current
/// working directory when no home profile is known. The directory is never
/// created until the user creates or saves a project.
#[must_use]
pub fn default_project_dir() -> PathBuf {
    let user_profile = std::env::var_os("USERPROFILE").filter(|value| !value.is_empty());
    let home = std::env::var_os("HOME").filter(|value| !value.is_empty());
    if cfg!(windows) {
        if let Some(profile) = user_profile {
            return PathBuf::from(profile)
                .join("Documents")
                .join("3ToneProjects")
                .join("Untitled");
        }
        if let Some(home) = home {
            return PathBuf::from(home).join("3ToneProjects").join("Untitled");
        }
    } else {
        if let Some(home) = home {
            return PathBuf::from(home).join("3ToneProjects").join("Untitled");
        }
        if let Some(profile) = user_profile {
            return PathBuf::from(profile)
                .join("Documents")
                .join("3ToneProjects")
                .join("Untitled");
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

/// Default user-config path for the bounded recent-projects list.
///
/// `%APPDATA%/3tone/editor_recent.ogon` on Windows, otherwise
/// `$HOME/.config/3tone/editor_recent.ogon`, falling back to
/// `<temp>/3tone/editor_recent.ogon` when no profile directory is known.
#[must_use]
pub fn default_recent_projects_path() -> PathBuf {
    if let Some(appdata) = std::env::var_os("APPDATA").filter(|value| !value.is_empty()) {
        return PathBuf::from(appdata)
            .join("3tone")
            .join("editor_recent.ogon");
    }
    if let Some(home) = std::env::var_os("HOME").filter(|value| !value.is_empty()) {
        return PathBuf::from(home)
            .join(".config")
            .join("3tone")
            .join("editor_recent.ogon");
    }
    std::env::temp_dir()
        .join("3tone")
        .join("editor_recent.ogon")
}

/// Home directory used by the project manager quick-location buttons.
#[must_use]
pub fn user_home_dir() -> Option<PathBuf> {
    for key in ["USERPROFILE", "HOME"] {
        if let Some(value) = std::env::var_os(key).filter(|value| !value.is_empty()) {
            let path = PathBuf::from(value);
            if path.is_dir() {
                return Some(path);
            }
        }
    }
    None
}

/// Project directory input resolved to an absolute path when possible.
fn absolute_project_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    }
}

/// Stable comparison key for project directory deduplication.
fn recent_project_key(path: &Path) -> String {
    let text = absolute_project_path(path).to_string_lossy().to_string();
    let trimmed = text.trim_end_matches(['/', '\\']);
    let trimmed = if trimmed.is_empty() { &text } else { trimmed };
    if cfg!(windows) {
        trimmed.to_lowercase()
    } else {
        trimmed.to_string()
    }
}

/// Whether `dir` looks like an available project directory with a manifest.
#[must_use]
pub fn is_project_directory(dir: &Path) -> bool {
    dir.is_dir() && dir.join(PROJECT_MANIFEST_NAME).is_file()
}

/// Bounded deterministic recent-project list persisted as a string format.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecentProjects {
    entries: Vec<PathBuf>,
}

impl RecentProjects {
    /// Empty recent list.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Build a deduplicated, bounded recent list preserving input order.
    #[must_use]
    pub fn from_entries(entries: impl IntoIterator<Item = PathBuf>) -> Self {
        let mut list = Self::new();
        for entry in entries {
            list.push_unique_back(entry);
        }
        list
    }

    fn push_unique_back(&mut self, dir: PathBuf) {
        if self.entries.len() >= MAX_RECENT_PROJECTS {
            return;
        }
        let key = recent_project_key(&dir);
        if self
            .entries
            .iter()
            .any(|entry| recent_project_key(entry) == key)
        {
            return;
        }
        self.entries.push(dir);
    }

    /// Recent project directories, most recent first.
    #[must_use]
    pub fn entries(&self) -> &[PathBuf] {
        &self.entries
    }

    /// Number of stored entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the list is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn push_unique(&mut self, dir: PathBuf) {
        let key = recent_project_key(&dir);
        self.entries
            .retain(|entry| recent_project_key(entry) != key);
        self.entries.insert(0, dir);
        if self.entries.len() > MAX_RECENT_PROJECTS {
            self.entries.truncate(MAX_RECENT_PROJECTS);
        }
    }

    /// Add or promote `dir` to the front of the list, deduplicating and bounding.
    pub fn add(&mut self, dir: &Path) {
        if dir.as_os_str().is_empty() {
            return;
        }
        self.push_unique(absolute_project_path(dir));
    }

    /// Remove entries whose directory or manifest is no longer available.
    ///
    /// Returns `true` when at least one entry was removed.
    pub fn prune_unavailable(&mut self) -> bool {
        let before = self.entries.len();
        self.entries.retain(|dir| is_project_directory(dir));
        self.entries.len() != before
    }

    /// Parse the deterministic string format. Invalid/corrupt input yields empty.
    #[must_use]
    pub fn parse(text: &str) -> Self {
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let mut lines = text.lines();
        let Some(header) = lines.next() else {
            return Self::new();
        };
        if header.trim_end_matches('\r') != RECENT_PROJECTS_HEADER {
            return Self::new();
        }
        let mut parsed = Vec::new();
        for line in lines {
            let line = line.trim_end_matches('\r');
            if line.is_empty() || line.len() > MAX_RECENT_PATH_BYTES {
                continue;
            }
            if line.chars().any(char::is_control) {
                continue;
            }
            parsed.push(PathBuf::from(line));
        }
        Self::from_entries(parsed)
    }

    /// Serialize to deterministic header + one path per line.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut text =
            String::with_capacity(RECENT_PROJECTS_HEADER.len() + self.entries.len() * 64 + 16);
        text.push_str(RECENT_PROJECTS_HEADER);
        text.push('\n');
        for entry in &self.entries {
            let line = entry.to_string_lossy();
            if line.is_empty() || line.chars().any(char::is_control) {
                continue;
            }
            text.push_str(&line);
            text.push('\n');
        }
        text
    }

    /// Load from `path`, pruning unavailable projects. Missing/corrupt files
    /// yield an empty list and never fail.
    #[must_use]
    pub fn load(path: &Path) -> Self {
        if path.as_os_str().is_empty() {
            return Self::new();
        }
        if let Ok(metadata) = fs::metadata(path) {
            if !metadata.is_file() || metadata.len() > MAX_RECENT_FILE_BYTES {
                return Self::new();
            }
        } else {
            return Self::new();
        }
        let Ok(text) = fs::read_to_string(path) else {
            return Self::new();
        };
        let mut list = Self::parse(&text);
        list.prune_unavailable();
        list
    }

    /// Persist atomically through a temporary sibling and rename.
    ///
    /// # Errors
    ///
    /// Returns a string error when the parent directory cannot be created, the
    /// temporary file cannot be written, or the rename fails.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if path.as_os_str().is_empty() {
            return Err("recent projects path is empty".to_string());
        }
        if path.file_name().and_then(|name| name.to_str()).is_none() {
            return Err(format!("invalid recent projects path '{}'", path.display()));
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|error| {
                    format!(
                        "failed to create recent config directory '{}': {error}",
                        parent.display()
                    )
                })?;
            }
        }
        let text = self.to_text();
        write_project_file_atomic(path, &text).map_err(|error| {
            format!(
                "failed to write recent projects '{}': {error}",
                path.display()
            )
        })
    }
}

/// Project Manager tabs.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ProjectManagerTab {
    /// Create a new project in the browser directory.
    New,
    /// Open a project directory.
    #[default]
    Open,
    /// Save the current project into the browser directory.
    SaveAs,
}

impl ProjectManagerTab {
    /// All tabs in display order.
    pub const ALL: [Self; 3] = [Self::New, Self::Open, Self::SaveAs];

    /// Localized tab label.
    #[must_use]
    pub fn label(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::New => s.pm_tab_new,
            Self::Open => s.pm_tab_open,
            Self::SaveAs => s.pm_tab_save_as,
        }
    }
}

/// Quick navigation targets offered by the Project Manager directory browser.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProjectQuickLocation {
    /// User home directory.
    Home,
    /// `Documents` inside the home directory.
    Documents,
    /// `Desktop` inside the home directory.
    Desktop,
    /// Current project directory or working directory fallback.
    Current,
    /// Root drive(s) entry point.
    Drives,
}

impl ProjectQuickLocation {
    /// All quick buttons in display order.
    pub const ALL: [Self; 5] = [
        Self::Home,
        Self::Documents,
        Self::Desktop,
        Self::Current,
        Self::Drives,
    ];

    /// Localized quick button label.
    #[must_use]
    pub fn label(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::Home => s.pm_home,
            Self::Documents => s.pm_documents,
            Self::Desktop => s.pm_desktop,
            Self::Current => s.pm_current,
            Self::Drives => s.pm_drives,
        }
    }
}

/// One directory row in the Project Manager browser.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProjectBrowserEntry {
    /// Absolute or browser-relative directory path.
    pub path: PathBuf,
    /// Deterministic display name (directory file name).
    pub name: String,
    /// Whether the directory contains `project.ogon`.
    pub has_manifest: bool,
}

/// State of the in-editor Project Manager modal.
#[derive(Clone, Debug)]
pub struct ProjectManagerState {
    /// Whether the modal is open.
    pub open: bool,
    /// Active tab.
    pub tab: ProjectManagerTab,
    /// Directory currently displayed by the browser.
    pub browser_dir: PathBuf,
    /// Deterministically sorted child directories.
    pub entries: Vec<ProjectBrowserEntry>,
    /// First visible directory row (bounded scroll offset).
    pub scroll: usize,
    /// Recent projects loaded from the user config.
    pub recent: RecentProjects,
    /// Last localized action error shown in the modal.
    pub message: Option<String>,
    /// Whether `message` is an error (red) rather than informational.
    pub message_is_error: bool,
}

impl Default for ProjectManagerState {
    fn default() -> Self {
        Self {
            open: false,
            tab: ProjectManagerTab::Open,
            browser_dir: PathBuf::new(),
            entries: Vec::new(),
            scroll: 0,
            recent: RecentProjects::new(),
            message: None,
            message_is_error: false,
        }
    }
}

impl ProjectManagerState {
    /// Whether the browser directory itself contains a project manifest.
    #[must_use]
    pub fn current_has_manifest(&self) -> bool {
        is_project_directory(&self.browser_dir)
    }
}

/// Deterministic directory listing used by the Project Manager browser.
fn list_project_directories(dir: &Path, lang: Lang) -> Result<Vec<ProjectBrowserEntry>, String> {
    let path_text = dir.display().to_string();
    let read_dir = fs::read_dir(dir)
        .map_err(|error| lang::msg_project_browser_read(lang, &path_text, &error.to_string()))?;
    let mut entries: Vec<ProjectBrowserEntry> = Vec::new();
    for entry in read_dir {
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if name.is_empty() {
            continue;
        }
        entries.push(ProjectBrowserEntry {
            has_manifest: path.join(PROJECT_MANIFEST_NAME).is_file(),
            path,
            name,
        });
    }
    entries.sort_by(|left, right| {
        left.name
            .to_lowercase()
            .cmp(&right.name.to_lowercase())
            .then_with(|| left.name.cmp(&right.name))
            .then_with(|| left.path.cmp(&right.path))
    });
    Ok(entries)
}

/// Validate that `dir` exists and is a directory, returning a localized error.
fn validate_existing_directory(dir: &Path, lang: Lang) -> Result<(), String> {
    if dir.as_os_str().is_empty() {
        return Err(lang::msg_project_dir_empty(lang));
    }
    if !dir.exists() {
        return Err(lang::msg_project_dir_missing(
            lang,
            &dir.display().to_string(),
        ));
    }
    if !dir.is_dir() {
        return Err(lang::msg_project_dir_invalid(
            lang,
            &dir.display().to_string(),
        ));
    }
    Ok(())
}

/// Create the canonical project directory structure (`scenes/assets/scripts/saves`).
fn create_project_directories(dir: &Path, lang: Lang) -> Result<(), String> {
    if dir.as_os_str().is_empty() {
        return Err(lang::msg_project_dir_empty(lang));
    }
    if dir.exists() && !dir.is_dir() {
        return Err(lang::msg_project_dir_invalid(
            lang,
            &dir.display().to_string(),
        ));
    }
    for subdir in PROJECT_SUBDIRS {
        let path = dir.join(subdir);
        fs::create_dir_all(&path).map_err(|error| {
            lang::msg_project_create_dir(lang, &path.display().to_string(), &error.to_string())
        })?;
    }
    Ok(())
}

/// Write the project manifest and location scene as a tmp+rename bundle.
///
/// Both texts are prepared by the caller before any write. Temporary siblings
/// are removed on failure; the previous location file is restored if the
/// manifest rename fails after the location rename succeeded.
fn write_project_bundle_atomic(
    dir: &Path,
    project_text: &str,
    location_text: &str,
    lang: Lang,
) -> Result<(), String> {
    create_project_directories(dir, lang)?;
    let project_path = dir.join(PROJECT_MANIFEST_NAME);
    let location_path = dir.join(PROJECT_LOCATION_RELATIVE);
    let location_parent = location_path
        .parent()
        .ok_or_else(|| lang::msg_project_dir_invalid(lang, &dir.display().to_string()))?;
    fs::create_dir_all(location_parent).map_err(|error| {
        lang::msg_project_create_dir(
            lang,
            &location_parent.display().to_string(),
            &error.to_string(),
        )
    })?;
    let previous_location = fs::read(&location_path).ok();
    let counter = PROJECT_SAVE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let project_temp = temp_sibling_path(&project_path, counter)
        .map_err(|error| lang::msg_write_file(lang, &project_path.display().to_string(), &error))?;
    let location_temp = temp_sibling_path(&location_path, counter).map_err(|error| {
        lang::msg_write_file(lang, &location_path.display().to_string(), &error)
    })?;
    let write_temp = |path: &Path, target: &Path, text: &str| -> Result<(), String> {
        fs::write(path, text).map_err(|error| {
            lang::msg_write_file(lang, &target.display().to_string(), &error.to_string())
        })
    };
    if let Err(error) = write_temp(&project_temp, &project_path, project_text) {
        let _ = fs::remove_file(&project_temp);
        let _ = fs::remove_file(&location_temp);
        return Err(error);
    }
    if let Err(error) = write_temp(&location_temp, &location_path, location_text) {
        let _ = fs::remove_file(&project_temp);
        let _ = fs::remove_file(&location_temp);
        return Err(error);
    }
    if let Err(error) = fs::rename(&location_temp, &location_path) {
        let _ = fs::remove_file(&project_temp);
        let _ = fs::remove_file(&location_temp);
        return Err(lang::msg_write_file(
            lang,
            &location_path.display().to_string(),
            &error.to_string(),
        ));
    }
    if let Err(error) = fs::rename(&project_temp, &project_path) {
        let _ = fs::remove_file(&project_temp);
        if let Some(previous) = previous_location {
            if let Err(restore_error) = fs::write(&location_path, previous) {
                return Err(format!(
                    "{}; {}",
                    lang::msg_write_file(
                        lang,
                        &project_path.display().to_string(),
                        &error.to_string()
                    ),
                    lang::msg_location_bundle_restore_failed(
                        lang,
                        &location_path.display().to_string(),
                        &restore_error.to_string()
                    )
                ));
            }
        } else {
            let _ = fs::remove_file(&location_path);
        }
        return Err(lang::msg_write_file(
            lang,
            &project_path.display().to_string(),
            &error.to_string(),
        ));
    }
    Ok(())
}

/// Build the temporary sibling path used by atomic writes.
fn temp_sibling_path(path: &Path, counter: u64) -> Result<PathBuf, String> {
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format!("path has no UTF-8 file name '{}'", path.display()))?;
    let temp_name = format!(".{file_name}.{}.{}.tmp", std::process::id(), counter);
    Ok(path.with_file_name(temp_name))
}

/// Resolve a CLI/Project Manager input (project directory or its manifest file).
fn resolve_project_directory(path: &Path, lang: Lang) -> Result<PathBuf, String> {
    if path.as_os_str().is_empty() {
        return Err(lang::msg_project_dir_empty(lang));
    }
    let file_name = path.file_name().and_then(|name| name.to_str());
    let is_manifest_name =
        file_name.is_some_and(|name| name.eq_ignore_ascii_case(PROJECT_MANIFEST_NAME));
    if path.is_dir() {
        return Ok(absolute_project_path(path));
    }
    if path.is_file() {
        if is_manifest_name {
            let parent = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            return Ok(absolute_project_path(parent));
        }
        return Err(lang::msg_project_path_invalid(
            lang,
            &path.display().to_string(),
        ));
    }
    if is_manifest_name {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        return Err(lang::msg_project_manifest_missing(
            lang,
            &parent.display().to_string(),
        ));
    }
    Err(lang::msg_project_dir_missing(
        lang,
        &path.display().to_string(),
    ))
}

/// Serialize the base sample project and generated location for a new project.
fn base_project_files(dir: &Path, lang: Lang) -> Result<(String, String), String> {
    let mut base = EditorModel::new(dir.to_path_buf(), None);
    base.lang = lang;
    let project_text = base.project_ogon_string()?;
    let location_text = base.location_scene_ogon_text()?;
    Ok((project_text, location_text))
}

/// Remove files/subfolders created for an existing empty directory project on failure.
fn cleanup_empty_project_target(dir: &Path) {
    let _ = fs::remove_file(dir.join(PROJECT_MANIFEST_NAME));
    for subdir in PROJECT_SUBDIRS {
        let _ = fs::remove_dir_all(dir.join(subdir));
    }
}

// ---------------------------------------------------------------------------
// Panels and dock layout
// ---------------------------------------------------------------------------

/// Editor dock panels selectable through shortcuts and the View menu.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Panel {
    /// 3D viewport rendered by the engine renderer.
    Viewport,
    /// Node-graph editor canvas.
    NodeGraph,
    /// Selection/parameter inspector.
    Inspector,
    /// Event console.
    Console,
    /// Content browser.
    Content,
    /// Frame profiler.
    Profiler,
    /// Environment kit / native location editor.
    Location,
    /// Rigging panel: skeleton hierarchy, skin weights and skinning preview.
    Rigging,
    /// Story/scenario workspace panel.
    Story,
    /// GA-DCC mesh modeling workspace panel.
    Dcc,
    /// Animation workspace panel (clips, tracks, keys, timeline).
    Animation,
    /// Materials workspace panel (PBR material authoring / OGON files).
    Materials,
    /// Scene hierarchy / outliner list.
    Outliner,
    /// Combined timeline/log view for the bottom dock.
    TimelineLog,
    /// Localization QA panel (string catalog / overflow / pseudo-locale).
    Localization,
    /// Replay/QA inspector panel (recording inspect/verify/playback/diff).
    Replay,
    /// Play/Test mode panel (2D scene playtest, save/load, input).
    Playtest,
}

impl Panel {
    /// Panel order used by digit shortcuts 1..6, F6/F7 and the view menu.
    pub const ALL: [Self; 17] = [
        Self::Viewport,
        Self::NodeGraph,
        Self::Inspector,
        Self::Console,
        Self::Content,
        Self::Profiler,
        Self::Location,
        Self::Rigging,
        Self::Story,
        Self::Dcc,
        Self::Animation,
        Self::Materials,
        Self::Outliner,
        Self::TimelineLog,
        Self::Localization,
        Self::Replay,
        Self::Playtest,
    ];

    /// Panels docked in the collapsible bottom strip by default.
    pub const BOTTOM_TABS: [Self; 4] = [
        Self::Content,
        Self::Console,
        Self::Profiler,
        Self::TimelineLog,
    ];

    /// Stable persisted dock panel id.
    #[must_use]
    pub fn id(self) -> PanelId {
        PanelId::named(self.persisted_name())
    }

    /// Stable persisted panel name.
    #[must_use]
    pub const fn persisted_name(self) -> &'static str {
        match self {
            Self::Viewport => "editor.viewport",
            Self::NodeGraph => "editor.node_graph",
            Self::Inspector => "editor.inspector",
            Self::Console => "editor.console",
            Self::Content => "editor.content",
            Self::Profiler => "editor.profiler",
            Self::Location => "editor.location",
            Self::Rigging => "editor.rigging",
            Self::Story => "editor.story",
            Self::Dcc => "editor.dcc",
            Self::Animation => "editor.animation",
            Self::Materials => "editor.materials",
            Self::Outliner => "editor.outliner",
            Self::TimelineLog => "editor.timeline_log",
            Self::Localization => "editor.localization",
            Self::Replay => "editor.replay",
            Self::Playtest => "editor.playtest",
        }
    }

    /// Localized tab title shown in the dock and View menu.
    #[must_use]
    pub fn title(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::Viewport => s.panel_viewport,
            Self::NodeGraph => s.panel_node_graph,
            Self::Inspector => s.panel_inspector,
            Self::Console => s.panel_console,
            Self::Content => s.panel_content,
            Self::Profiler => s.panel_profiler,
            Self::Location => s.panel_location,
            Self::Rigging => s.panel_rigging,
            Self::Story => s.panel_story,
            Self::Dcc => s.panel_dcc,
            Self::Animation => s.panel_animation,
            Self::Materials => s.panel_materials,
            Self::Outliner => s.panel_outliner,
            Self::TimelineLog => s.panel_timeline_log,
            Self::Localization => s.panel_localization,
            Self::Replay => s.panel_replay,
            Self::Playtest => s.panel_playtest,
        }
    }

    /// Short localized toolbar toggle label.
    #[must_use]
    pub fn toggle_label(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::Viewport => s.toggle_viewport,
            Self::NodeGraph => s.toggle_node_graph,
            Self::Inspector => s.toggle_inspector,
            Self::Console => s.toggle_console,
            Self::Content => s.toggle_content,
            Self::Profiler => s.toggle_profiler,
            Self::Location => s.toggle_location,
            Self::Rigging => s.toggle_rigging,
            Self::Story => s.toggle_story,
            Self::Dcc => s.toggle_dcc,
            Self::Animation => s.toggle_animation,
            Self::Materials => s.toggle_materials,
            Self::Outliner => s.toggle_outliner,
            Self::TimelineLog => s.toggle_timeline_log,
            Self::Localization => s.toggle_localization,
            Self::Replay => s.toggle_replay,
            Self::Playtest => s.toggle_playtest,
        }
    }

    /// Workspace whose default layout owns this panel.
    #[must_use]
    pub const fn home_workspace(self) -> Workspace {
        match self {
            Self::NodeGraph => Workspace::Nodes,
            Self::Location => Workspace::Location,
            Self::Rigging => Workspace::Rigging,
            Self::Dcc => Workspace::Model,
            Self::Animation => Workspace::Animation,
            Self::Materials => Workspace::Assets,
            Self::Story
            | Self::Viewport
            | Self::Inspector
            | Self::Console
            | Self::Content
            | Self::Profiler
            | Self::Outliner
            | Self::TimelineLog
            | Self::Localization
            | Self::Replay
            | Self::Playtest => Workspace::World,
        }
    }
}

/// Top-level editor workspace shown in the workbench switcher.
///
/// Workspaces are activity contexts (not just panel presets): each maps to a
/// descriptor (activity context, document kind, host view, default panel and
/// bottom-tool-dock policy). Adding Geometry/Materials/UI/Runtime later means
/// adding a variant, descriptor and layout branch without rewriting the shell.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Workspace {
    /// World workspace: Outliner + World Viewport + Inspector + bottom tools.
    World,
    /// Node graph workspace: Graph Canvas + Inspector + bottom console.
    Nodes,
    /// Location workspace: Scene Outliner + Viewport + Inspector/Location.
    Location,
    /// Rigging/animation workspace: skeleton Outliner + Viewport + Rigging.
    Rigging,
    /// GA-DCC modeling workspace: mesh primitives/editing/preview.
    Model,
    /// Assets workspace: Asset Browser + Resource Inspector.
    Assets,
    /// Diagnostics workspace: Console + Profiler + diagnostic Inspector.
    Diagnostics,
    /// Animation workspace: clips, tracks, keys, timeline and preview.
    Animation,
}

/// Activity context addressed by the Workspace Manager.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkspaceContext {
    /// World/scene editing.
    World,
    /// Node graph activity.
    Graph,
    /// Native location editing.
    Location,
    /// Rigging and animation.
    Rigging,
    /// GA-DCC mesh modeling.
    Dcc,
    /// Asset/library browsing.
    Assets,
    /// Diagnostics and profiling.
    Diagnostics,
    /// Animation editing (clips, keys, timeline).
    Animation,
}

/// Document domain shown by the Document Manager for a workspace.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DocumentKind {
    /// Project + sample world scene.
    World,
    /// Node graph document.
    Graph,
    /// Native location scene document.
    LocationScene,
    /// Rig document.
    Rig,
    /// GA-DCC mesh document.
    DccMesh,
    /// Content library / asset.
    ContentLibrary,
    /// Diagnostics log/profile snapshots.
    Diagnostics,
    /// Animation clip document.
    AnimationClip,
}

impl DocumentKind {
    /// Stable document domain id used in diagnostics/search details.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::World => "world",
            Self::Graph => "graph",
            Self::LocationScene => "location_scene",
            Self::Rig => "rig",
            Self::DccMesh => "dcc_mesh",
            Self::ContentLibrary => "content_library",
            Self::Diagnostics => "diagnostics",
            Self::AnimationClip => "animation_clip",
        }
    }
}

/// Specialized central host view (Viewport/Canvas Host layer).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HostViewKind {
    /// World 3D viewport.
    WorldViewport,
    /// Node graph canvas.
    GraphCanvas,
    /// Native location 3D viewport.
    LocationViewport,
    /// Rigging/skinning preview viewport.
    RiggingViewport,
    /// Asset browser surface.
    AssetBrowser,
    /// Diagnostic console/profiler surface.
    DiagnosticView,
    /// Animation timeline and preview.
    AnimationTimeline,
}

/// Declarative descriptor for a workspace (extensible shell metadata).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorkspaceDescriptor {
    /// Activity context.
    pub context: WorkspaceContext,
    /// Document domain.
    pub document: DocumentKind,
    /// Specialized central host view.
    pub host_view: HostViewKind,
    /// Main panel focused when activated.
    pub default_panel: Panel,
    /// Whether the collapsible bottom tool dock is hosted.
    pub bottom_tool_dock: bool,
}

impl Workspace {
    /// All workspaces in deterministic switcher order.
    pub const ALL: [Self; 8] = [
        Self::World,
        Self::Nodes,
        Self::Location,
        Self::Rigging,
        Self::Model,
        Self::Assets,
        Self::Diagnostics,
        Self::Animation,
    ];

    /// Stable persisted workspace id.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::World => "world",
            Self::Nodes => "nodes",
            Self::Location => "location",
            Self::Rigging => "rigging",
            Self::Model => "dcc",
            Self::Assets => "assets",
            Self::Diagnostics => "diagnostics",
            Self::Animation => "animation",
        }
    }

    /// Parse a persisted workspace id with localized errors.
    ///
    /// Legacy projects using the old `"model"` id load into [`Workspace::World`].
    pub fn parse_for(text: &str, lang: Lang) -> Result<Self, String> {
        match text {
            "world" | "model" => Ok(Self::World),
            "nodes" => Ok(Self::Nodes),
            "location" => Ok(Self::Location),
            "rigging" => Ok(Self::Rigging),
            "dcc" => Ok(Self::Model),
            "assets" => Ok(Self::Assets),
            "diagnostics" => Ok(Self::Diagnostics),
            "animation" => Ok(Self::Animation),
            other => Err(lang::msg_unknown_workspace(lang, other)),
        }
    }

    /// Localized workspace label.
    #[must_use]
    pub fn label(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::World => s.ws_world,
            Self::Nodes => s.ws_nodes,
            Self::Location => s.ws_location,
            Self::Rigging => s.ws_rigging,
            Self::Model => s.ws_model,
            Self::Assets => s.ws_assets,
            Self::Diagnostics => s.ws_diagnostics,
            Self::Animation => s.ws_animation,
        }
    }

    /// Localized workspace activity tooltip.
    #[must_use]
    pub fn tooltip(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::World => s.ws_tip_world,
            Self::Nodes => s.ws_tip_nodes,
            Self::Location => s.ws_tip_location,
            Self::Rigging => s.ws_tip_rigging,
            Self::Model => s.ws_tip_model,
            Self::Assets => s.ws_tip_assets,
            Self::Diagnostics => s.ws_tip_diagnostics,
            Self::Animation => s.ws_tip_animation,
        }
    }

    /// Declarative shell metadata for this workspace.
    #[must_use]
    pub const fn descriptor(self) -> WorkspaceDescriptor {
        match self {
            Self::World => WorkspaceDescriptor {
                context: WorkspaceContext::World,
                document: DocumentKind::World,
                host_view: HostViewKind::WorldViewport,
                default_panel: Panel::Viewport,
                bottom_tool_dock: true,
            },
            Self::Nodes => WorkspaceDescriptor {
                context: WorkspaceContext::Graph,
                document: DocumentKind::Graph,
                host_view: HostViewKind::GraphCanvas,
                default_panel: Panel::NodeGraph,
                bottom_tool_dock: true,
            },
            Self::Location => WorkspaceDescriptor {
                context: WorkspaceContext::Location,
                document: DocumentKind::LocationScene,
                host_view: HostViewKind::LocationViewport,
                default_panel: Panel::Viewport,
                bottom_tool_dock: false,
            },
            Self::Rigging => WorkspaceDescriptor {
                context: WorkspaceContext::Rigging,
                document: DocumentKind::Rig,
                host_view: HostViewKind::RiggingViewport,
                default_panel: Panel::Rigging,
                bottom_tool_dock: false,
            },
            Self::Model => WorkspaceDescriptor {
                context: WorkspaceContext::Dcc,
                document: DocumentKind::DccMesh,
                host_view: HostViewKind::WorldViewport,
                default_panel: Panel::Dcc,
                bottom_tool_dock: false,
            },
            Self::Assets => WorkspaceDescriptor {
                context: WorkspaceContext::Assets,
                document: DocumentKind::ContentLibrary,
                host_view: HostViewKind::AssetBrowser,
                default_panel: Panel::Content,
                bottom_tool_dock: false,
            },
            Self::Diagnostics => WorkspaceDescriptor {
                context: WorkspaceContext::Diagnostics,
                document: DocumentKind::Diagnostics,
                host_view: HostViewKind::DiagnosticView,
                default_panel: Panel::Console,
                bottom_tool_dock: false,
            },
            Self::Animation => WorkspaceDescriptor {
                context: WorkspaceContext::Animation,
                document: DocumentKind::AnimationClip,
                host_view: HostViewKind::AnimationTimeline,
                default_panel: Panel::Animation,
                bottom_tool_dock: false,
            },
        }
    }

    /// Activity context (Workspace Manager layer).
    #[must_use]
    pub const fn context(self) -> WorkspaceContext {
        self.descriptor().context
    }

    /// Document domain (Document Manager layer).
    #[must_use]
    pub const fn document_kind(self) -> DocumentKind {
        self.descriptor().document
    }

    /// Specialized host view (Viewport/Canvas Host layer).
    #[must_use]
    pub const fn host_view(self) -> HostViewKind {
        self.descriptor().host_view
    }

    /// Workspace slot index for layout/selection storage.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::World => 0,
            Self::Nodes => 1,
            Self::Location => 2,
            Self::Rigging => 3,
            Self::Model => 4,
            Self::Assets => 5,
            Self::Diagnostics => 6,
            Self::Animation => 7,
        }
    }

    /// Whether the workspace hosts the collapsible bottom tab strip.
    #[must_use]
    pub const fn has_bottom_strip(self) -> bool {
        self.descriptor().bottom_tool_dock
    }

    /// Main panel that receives focus when the workspace is activated.
    #[must_use]
    pub const fn default_panel(self) -> Panel {
        self.descriptor().default_panel
    }
}

/// Viewport manipulation tool selection (T-222 consumes this hook).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ViewportTool {
    /// Selection tool.
    Select,
    /// Translate gizmo.
    Move,
    /// Rotate gizmo.
    Rotate,
    /// Scale gizmo.
    Scale,
}

impl ViewportTool {
    /// All tools in toolbar order.
    pub const ALL: [Self; 4] = [Self::Select, Self::Move, Self::Rotate, Self::Scale];

    /// Stable id.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Select => "select",
            Self::Move => "move",
            Self::Rotate => "rotate",
            Self::Scale => "scale",
        }
    }

    /// Localized tool label.
    #[must_use]
    pub fn label(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::Select => s.viewport_tool_select,
            Self::Move => s.viewport_tool_move,
            Self::Rotate => s.viewport_tool_rotate,
            Self::Scale => s.viewport_tool_scale,
        }
    }
}

/// Transform space for the future viewport gizmo (T-222 hook).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransformSpace {
    /// Local object axes.
    Local,
    /// World axes.
    World,
}

impl TransformSpace {
    /// Toggle local/world.
    #[must_use]
    pub const fn toggled(self) -> Self {
        match self {
            Self::Local => Self::World,
            Self::World => Self::Local,
        }
    }

    /// Localized label.
    #[must_use]
    pub fn label(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::Local => s.viewport_space_local,
            Self::World => s.viewport_space_world,
        }
    }
}

/// Selection context shared by the Outliner, Inspector and viewport overlay.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SceneSelection {
    /// No scene object selected.
    #[default]
    None,
    /// Active sandbox preview mesh object.
    SandboxObject,
    /// Sandbox preview camera.
    SandboxCamera,
    /// Sandbox scene light.
    SandboxLight,
    /// Object index in `location.scene.objects`.
    LocationObject(usize),
}

/// Kind of a row returned by the contextual Outliner.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutlinerEntryKind {
    /// Non-selectable group header.
    Group,
    /// Sandbox preview mesh object.
    SandboxObject,
    /// Sandbox preview camera.
    SandboxCamera,
    /// Sandbox scene light.
    SandboxLight,
    /// Object index in the location scene.
    LocationObject(usize),
    /// Skeleton joint index.
    SkeletonJoint(usize),
    /// Graph node id.
    GraphNode(EditorNodeId),
}

/// One rendered Outliner row (pure model description for UI and tests).
#[derive(Clone, Debug, PartialEq)]
pub struct OutlinerEntry {
    /// Selection/action payload.
    pub kind: OutlinerEntryKind,
    /// Primary row label (already localized/truncated by the UI as needed).
    pub label: String,
    /// Secondary detail text (module/material/camera info).
    pub detail: String,
    /// Indentation depth (0 = group header).
    pub depth: u8,
    /// Whether the row is selected.
    pub selected: bool,
    /// Whether the row is hidden.
    pub hidden: bool,
    /// Whether the object has a collider.
    pub has_collider: bool,
    /// Whether the object has a material override.
    pub has_material: bool,
    /// Whether the Visibility column toggles this row.
    pub can_toggle_visibility: bool,
}

/// Transform summary shown by the contextual Inspector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObjectTransform {
    /// Position in world/sandbox space.
    pub position: [f32; 3],
    /// Euler rotation in degrees.
    pub rotation_deg: [f32; 3],
    /// Scale multiplier per axis.
    pub scale: [f32; 3],
}

/// Maximum number of global search results returned to the palette.
pub const MAX_GLOBAL_SEARCH_RESULTS: usize = 256;

/// Action executed when a global search result is activated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SearchAction {
    /// Switch workspace.
    SwitchWorkspace(Workspace),
    /// Execute an editor command.
    Command(EditorCommand),
    /// Focus/open a panel.
    FocusPanel(Panel),
    /// Select a sandbox object/camera/light in the World workspace.
    SelectSandbox(SceneSelection),
    /// Select a native location object in the Location workspace.
    SelectLocationObject(usize),
    /// Select a graph node in the Nodes workspace.
    SelectGraphNode(EditorNodeId),
    /// Select a content asset in the Assets workspace.
    SelectContent(usize),
    /// Select a rigging joint in the Rigging workspace.
    SelectSkeletonJoint(usize),
}

/// One global search result row.
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalSearchResult {
    /// Localized category label.
    pub category: &'static str,
    /// Primary label (name / title).
    pub label: String,
    /// Secondary detail text.
    pub detail: String,
    /// Action to execute on activation.
    pub action: SearchAction,
}

/// Height of the dock tab strip/title bar in logical pixels.
pub const DOCK_TAB_BAR_HEIGHT: f32 = 28.0;

/// Dark or light editor theme.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ThemeMode {
    /// Dark theme (default).
    Dark,
    /// Light theme.
    Light,
}

impl ThemeMode {
    /// Persisted theme name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dark => "dark",
            Self::Light => "light",
        }
    }

    /// Localized human-readable theme name.
    #[must_use]
    pub fn display_name(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::Dark => s.theme_dark,
            Self::Light => s.theme_light,
        }
    }

    /// Parse a persisted theme name with localized errors.
    pub fn parse_for(text: &str, lang: Lang) -> Result<Self, String> {
        match text {
            "dark" => Ok(Self::Dark),
            "light" => Ok(Self::Light),
            other => Err(lang::msg_unknown_theme(lang, other)),
        }
    }

    /// Toggle between dark and light.
    #[must_use]
    pub const fn toggled(self) -> Self {
        match self {
            Self::Dark => Self::Light,
            Self::Light => Self::Dark,
        }
    }
}

/// Build the UI theme for a theme mode.
#[must_use]
pub fn ui_theme(mode: ThemeMode) -> UiTheme {
    let mut theme = match mode {
        ThemeMode::Dark => UiTheme::dark(),
        ThemeMode::Light => UiTheme::light(),
    };
    theme.colors.accent = Color::new(76, 141, 255, 255);
    theme
}

/// Build the dock chrome style for a theme mode.
///
/// Leaf and floating content backgrounds are transparent so the 3D viewport can
/// show through its leaf; the frontend draws opaque backgrounds for every other
/// panel content region.
#[must_use]
pub fn dock_style(mode: ThemeMode) -> DockStyle {
    match mode {
        ThemeMode::Dark => DockStyle {
            leaf_background: Color::new(0, 0, 0, 0),
            tab_bar_background: Color::new(21, 24, 30, 255),
            tab_background: Color::new(38, 43, 52, 255),
            active_tab_background: Color::new(52, 59, 73, 255),
            active_tab_accent: Color::new(76, 141, 255, 255),
            close_button: Color::new(72, 80, 94, 255),
            splitter: Color::new(14, 16, 20, 255),
            splitter_active: Color::new(76, 141, 255, 255),
            floating_background: Color::new(0, 0, 0, 0),
            floating_border: Color::new(72, 82, 98, 255),
            floating_title_background: Color::new(30, 35, 44, 255),
            drop_target_fill: Color::new(76, 141, 255, 60),
            drop_target_outline: Color::new(120, 178, 255, 255),
            drag_preview: Color::new(150, 162, 182, 255),
        },
        ThemeMode::Light => DockStyle {
            leaf_background: Color::new(0, 0, 0, 0),
            tab_bar_background: Color::new(208, 214, 224, 255),
            tab_background: Color::new(226, 231, 239, 255),
            active_tab_background: Color::new(248, 250, 252, 255),
            active_tab_accent: Color::new(45, 111, 217, 255),
            close_button: Color::new(120, 130, 146, 255),
            splitter: Color::new(176, 184, 196, 255),
            splitter_active: Color::new(45, 111, 217, 255),
            floating_background: Color::new(0, 0, 0, 0),
            floating_border: Color::new(140, 150, 166, 255),
            floating_title_background: Color::new(214, 220, 230, 255),
            drop_target_fill: Color::new(45, 111, 217, 52),
            drop_target_outline: Color::new(45, 111, 217, 255),
            drag_preview: Color::new(90, 102, 120, 255),
        },
    }
}

/// Build the default workbench layout for `workspace`.
///
/// Ratios are chosen so the center Viewport keeps at least 55% of the window
/// width in the Model/Location workbenches at 1024x640 and 1280x800 while the
/// Outliner stays narrow and the bottom strip is ~150-180 px tall at 1280x800.
#[must_use]
pub fn default_workspace_layout(workspace: Workspace) -> DockLayout {
    fn build(workspace: Workspace) -> Result<DockLayout, DockError> {
        let mut layout = DockLayout::new();
        let outliner = Panel::Outliner.id();
        let viewport = Panel::Viewport.id();
        let inspector = Panel::Inspector.id();
        let node_graph = Panel::NodeGraph.id();
        let content = Panel::Content.id();
        let console = Panel::Console.id();
        let profiler = Panel::Profiler.id();
        let timeline = Panel::TimelineLog.id();
        let location = Panel::Location.id();
        let rigging = Panel::Rigging.id();
        let story = Panel::Story.id();
        let dcc = Panel::Dcc.id();
        let animation = Panel::Animation.id();
        let playtest = Panel::Playtest.id();
        match workspace {
            Workspace::World => {
                layout.open_panel(outliner)?;
                layout.split_leaf(outliner, SplitDir::Vertical, 0.76, content)?;
                layout.split_leaf(outliner, SplitDir::Horizontal, 0.18, viewport)?;
                layout.split_leaf(viewport, SplitDir::Horizontal, 0.70, inspector)?;
                layout.focus_panel(inspector)?;
                layout.open_panel(story)?;
                layout.open_panel(playtest)?;
                layout.focus_panel(inspector)?;
                layout.focus_panel(content)?;
                layout.open_panel(console)?;
                layout.open_panel(profiler)?;
                layout.open_panel(timeline)?;
                layout.activate_tab(console)?;
                layout.focus_panel(viewport)?;
            }
            Workspace::Nodes => {
                layout.open_panel(node_graph)?;
                layout.split_leaf(node_graph, SplitDir::Vertical, 0.76, content)?;
                layout.split_leaf(node_graph, SplitDir::Horizontal, 0.70, inspector)?;
                layout.focus_panel(content)?;
                layout.open_panel(console)?;
                layout.open_panel(profiler)?;
                layout.open_panel(timeline)?;
                layout.activate_tab(console)?;
                layout.focus_panel(node_graph)?;
            }
            Workspace::Location => {
                layout.open_panel(outliner)?;
                layout.split_leaf(outliner, SplitDir::Horizontal, 0.18, viewport)?;
                layout.split_leaf(viewport, SplitDir::Horizontal, 0.70, inspector)?;
                layout.split_leaf(inspector, SplitDir::Vertical, 0.50, location)?;
                layout.focus_panel(viewport)?;
            }
            Workspace::Rigging => {
                layout.open_panel(outliner)?;
                layout.split_leaf(outliner, SplitDir::Horizontal, 0.16, viewport)?;
                layout.split_leaf(viewport, SplitDir::Horizontal, 0.60, rigging)?;
                layout.focus_panel(rigging)?;
            }
            Workspace::Model => {
                layout.open_panel(outliner)?;
                layout.split_leaf(outliner, SplitDir::Vertical, 0.76, console)?;
                layout.split_leaf(outliner, SplitDir::Horizontal, 0.18, dcc)?;
                layout.split_leaf(dcc, SplitDir::Horizontal, 0.70, inspector)?;
                layout.focus_panel(dcc)?;
            }
            Workspace::Assets => {
                let materials = Panel::Materials.id();
                layout.open_panel(content)?;
                layout.split_leaf(content, SplitDir::Horizontal, 0.68, inspector)?;
                layout.split_leaf(content, SplitDir::Vertical, 0.58, materials)?;
                layout.focus_panel(content)?;
            }
            Workspace::Diagnostics => {
                let localization = Panel::Localization.id();
                let replay = Panel::Replay.id();
                layout.open_panel(console)?;
                layout.split_leaf(console, SplitDir::Horizontal, 0.68, inspector)?;
                layout.split_leaf(console, SplitDir::Vertical, 0.62, profiler)?;
                layout.split_leaf(inspector, SplitDir::Vertical, 0.55, localization)?;
                layout.split_leaf(localization, SplitDir::Vertical, 0.50, replay)?;
                layout.focus_panel(console)?;
            }
            Workspace::Animation => {
                layout.open_panel(outliner)?;
                layout.split_leaf(outliner, SplitDir::Vertical, 0.76, console)?;
                layout.split_leaf(outliner, SplitDir::Horizontal, 0.18, animation)?;
                layout.split_leaf(animation, SplitDir::Horizontal, 0.70, inspector)?;
                layout.focus_panel(animation)?;
            }
        }
        Ok(layout)
    }
    build(workspace).unwrap_or_else(|_| DockLayout::new())
}

/// Build a clone of `layout` with the bottom strip panels closed.
#[must_use]
pub fn collapsed_bottom_layout(layout: &DockLayout, fallback_focus: Panel) -> DockLayout {
    let mut collapsed = layout.clone();
    for panel in Panel::BOTTOM_TABS {
        if collapsed.is_open(panel.id()) {
            let _ = collapsed.close_panel(panel.id());
        }
    }
    let focus_id = fallback_focus.id();
    if collapsed.is_open(focus_id) || collapsed.open_panel(focus_id).is_ok() {
        let _ = collapsed.focus_panel(focus_id);
    }
    collapsed
}

/// Map a dock panel id back to the editor panel enum.
pub fn panel_from_id(id: PanelId) -> Option<Panel> {
    Panel::ALL.into_iter().find(|panel| panel.id() == id)
}

/// Content rectangle of a docked leaf or floating window below its tab/title bar.
#[must_use]
pub fn leaf_content_rect(leaf: Rect, tab_bar_height: f32) -> Option<Rect> {
    if !leaf.min.is_finite() || !leaf.max.is_finite() || leaf.width() <= 0.0 {
        return None;
    }
    let top = leaf.min.y + tab_bar_height.min(leaf.height());
    if !top.is_finite() || top >= leaf.max.y {
        return None;
    }
    Rect::new(Vec2::new(leaf.min.x, top), leaf.max).ok()
}

/// Visible panel content hit in the dock layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PanelHit {
    /// Panel active in the leaf/floating window.
    pub panel: Panel,
    /// Content rectangle below the tab strip/title bar.
    pub content: Rect,
    /// Full leaf or floating window rectangle.
    pub leaf: Rect,
    /// Whether the panel is floating (always on top of docked panels).
    pub floating: bool,
}

/// Find the visible panel content rectangle containing `point`.
///
/// Floating windows are tested topmost first; points over a tab strip or title
/// bar return `None` so dock chrome can consume them.
#[must_use]
pub fn panel_at_point(layout: &DockLayout, viewport: Rect, point: Vec2) -> Option<PanelHit> {
    if !point.is_finite() {
        return None;
    }
    for floating in layout.floating().iter().rev() {
        if floating.rect.contains(point) {
            let content = leaf_content_rect(floating.rect, DOCK_TAB_BAR_HEIGHT)?;
            if content.contains(point) {
                return Some(PanelHit {
                    panel: panel_from_id(floating.panel)?,
                    content,
                    leaf: floating.rect,
                    floating: true,
                });
            }
            return None;
        }
    }
    let placements = layout.layout(viewport).ok()?;
    for placement in placements.iter().rev() {
        if placement.rect.contains(point) {
            let content = leaf_content_rect(placement.rect, DOCK_TAB_BAR_HEIGHT)?;
            if content.contains(point) {
                return Some(PanelHit {
                    panel: panel_from_id(placement.panel)?,
                    content,
                    leaf: placement.rect,
                    floating: false,
                });
            }
            return None;
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Node kinds, parameters, templates
// ---------------------------------------------------------------------------

/// Parameter editing control and validation range.
#[derive(Clone, Copy, Debug)]
pub enum ParamControl {
    /// Bounded floating-point slider.
    Float { min: f32, max: f32 },
    /// Bounded integer slider/stepper.
    Integer { min: i64, max: i64 },
    /// Unit-range `0.0..=1.0` floating-point slider.
    Unit,
    /// Unit-range RGB vector edited with three sliders.
    Vec3Unit,
    /// Boolean checkbox.
    Bool,
    /// Text value cycled through fixed presets.
    TextCycle(&'static [&'static str]),
}

/// Compile-time default parameter value.
#[derive(Clone, Copy, Debug)]
pub enum DefaultValue {
    /// Floating-point default.
    Number(f64),
    /// Integer default.
    Integer(i64),
    /// Unit vector default.
    Vector3([f32; 3]),
    /// Boolean default.
    Bool(bool),
    /// Text preset default.
    Text(&'static str),
}

impl DefaultValue {
    /// Convert the compile-time default into a live [`ParamValue`].
    #[must_use]
    pub fn value(self) -> ParamValue {
        match self {
            Self::Number(value) => ParamValue::Number(value),
            Self::Integer(value) => ParamValue::Integer(value),
            Self::Vector3(value) => ParamValue::Vector3(value),
            Self::Bool(value) => ParamValue::Bool(value),
            Self::Text(value) => ParamValue::Text(value.to_string()),
        }
    }
}

/// Declarative parameter specification for a node kind.
#[derive(Clone, Copy, Debug)]
pub struct ParamSpec {
    /// Parameter name passed to the core graph node.
    pub name: &'static str,
    /// Editing control and validation bounds.
    pub control: ParamControl,
    /// Default value from the node template.
    pub default: DefaultValue,
}

/// Runtime parameter value stored per editor node.
#[derive(Clone, Debug, PartialEq)]
pub enum ParamValue {
    /// Floating-point value.
    Number(f64),
    /// Integer value.
    Integer(i64),
    /// Three-component vector.
    Vector3([f32; 3]),
    /// Boolean toggle.
    Bool(bool),
    /// Text preset.
    Text(String),
}

impl ParamValue {
    /// Type name shown in the inspector and in error messages.
    #[must_use]
    pub fn type_name(&self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::Number(_) => s.type_number,
            Self::Integer(_) => s.type_integer,
            Self::Vector3(_) => s.type_vec3,
            Self::Bool(_) => s.type_bool,
            Self::Text(_) => s.type_text,
        }
    }

    /// Convert to the core runtime [`Value`] stored on core graph nodes.
    #[must_use]
    pub fn to_graph_value(&self) -> Value {
        match self {
            Self::Number(value) => Value::Number(*value),
            Self::Integer(value) => Value::Integer(*value),
            Self::Vector3(value) => Value::Vector3(*value),
            Self::Bool(value) => Value::Bool(*value),
            Self::Text(value) => Value::Text(value.clone()),
        }
    }
}

/// Validate a parameter value against its control bounds.
pub fn validate_param(spec: &ParamSpec, value: &ParamValue, lang: Lang) -> Result<(), String> {
    match (spec.control, value) {
        (ParamControl::Float { min, max }, ParamValue::Number(number)) => {
            if !number.is_finite() || *number < f64::from(min) || *number > f64::from(max) {
                Err(lang::msg_param_bounds_float(
                    lang, spec.name, min, max, *number,
                ))
            } else {
                Ok(())
            }
        }
        (ParamControl::Unit, ParamValue::Number(number)) => {
            if !number.is_finite() || !(0.0..=1.0).contains(number) {
                Err(lang::msg_param_bounds_unit(lang, spec.name, *number))
            } else {
                Ok(())
            }
        }
        (ParamControl::Integer { min, max }, ParamValue::Integer(number)) => {
            if *number < min || *number > max {
                Err(lang::msg_param_bounds_int(
                    lang, spec.name, min, max, *number,
                ))
            } else {
                Ok(())
            }
        }
        (ParamControl::Vec3Unit, ParamValue::Vector3(value)) => {
            if value
                .iter()
                .all(|component| component.is_finite() && (0.0..=1.0).contains(component))
            {
                Ok(())
            } else {
                Err(lang::msg_param_rgb_unit(lang, spec.name))
            }
        }
        (ParamControl::Bool, ParamValue::Bool(_)) => Ok(()),
        (ParamControl::TextCycle(presets), ParamValue::Text(text)) => {
            if presets.contains(&text.as_str()) {
                Ok(())
            } else {
                let presets_text = format!("{presets:?}");
                Err(lang::msg_param_preset(lang, spec.name, &presets_text, text))
            }
        }
        (control, value) => {
            let control_text = format!("{control:?}");
            Err(lang::msg_param_wrong_type(
                lang,
                spec.name,
                &control_text,
                value.type_name(lang),
            ))
        }
    }
}

/// Node kinds available in the editor and palette.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum NodeKind {
    /// Floating-point constant (`ConstantFloat` core node).
    ConstantFloat,
    /// RGB vector constant (`ConstantVec3` core node).
    ConstantVec3,
    /// Number gain (`Gain` core node).
    Gain,
    /// Procedural checker texture (`CheckerTexture` core node).
    CheckerTexture,
    /// Procedural fractal noise texture (`NoiseTexture` core node).
    NoiseTexture,
    /// Editor scene output consumed by the viewport (`SceneOutput` kernel).
    SceneOutput,
}

impl NodeKind {
    /// Palette order.
    pub const ALL: [Self; 6] = [
        Self::ConstantFloat,
        Self::Gain,
        Self::ConstantVec3,
        Self::CheckerTexture,
        Self::NoiseTexture,
        Self::SceneOutput,
    ];

    /// Core graph node name registered in the executor.
    #[must_use]
    pub const fn core_name(self) -> &'static str {
        match self {
            Self::ConstantFloat => "ConstantFloat",
            Self::ConstantVec3 => "ConstantVec3",
            Self::Gain => "Gain",
            Self::CheckerTexture => "CheckerTexture",
            Self::NoiseTexture => "NoiseTexture",
            Self::SceneOutput => "SceneOutput",
        }
    }

    /// Localized display title shown on graph nodes, the inspector, and the palette.
    #[must_use]
    pub fn title(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::ConstantFloat => s.node_number,
            Self::ConstantVec3 => s.node_color,
            Self::Gain => s.node_gain,
            Self::CheckerTexture => s.node_checker,
            Self::NoiseTexture => s.node_noise,
            Self::SceneOutput => s.node_output,
        }
    }

    /// Persisted kind name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.core_name()
    }

    /// Parse a persisted kind name with localized errors.
    pub fn parse_for(text: &str, lang: Lang) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.as_str() == text)
            .ok_or_else(|| lang::msg_unknown_node_kind(lang, text))
    }

    /// Input port specifications.
    #[must_use]
    pub fn inputs(self) -> Vec<PortSpec> {
        match self {
            Self::ConstantFloat
            | Self::ConstantVec3
            | Self::CheckerTexture
            | Self::NoiseTexture => Vec::new(),
            Self::Gain => vec![PortSpec::new("input", "number")],
            Self::SceneOutput => vec![
                PortSpec::new("texture", "texture"),
                PortSpec::new("speed", "number"),
                PortSpec::new("brightness", "number"),
                PortSpec::new("tint", "vec3"),
            ],
        }
    }

    /// Output port specifications.
    #[must_use]
    pub fn outputs(self) -> Vec<PortSpec> {
        match self {
            Self::ConstantFloat => vec![PortSpec::new("value", "number")],
            Self::ConstantVec3 => vec![PortSpec::new("value", "vec3")],
            Self::Gain => vec![PortSpec::new("output", "number")],
            Self::CheckerTexture | Self::NoiseTexture => vec![PortSpec::new("texture", "texture")],
            Self::SceneOutput => vec![PortSpec::new("summary", "text")],
        }
    }

    /// Parameter specifications in inspector order.
    #[must_use]
    pub fn param_specs(self) -> &'static [ParamSpec] {
        const FLOAT_VALUE: &[ParamSpec] = &[ParamSpec {
            name: "value",
            control: ParamControl::Float {
                min: -5.0,
                max: 5.0,
            },
            default: DefaultValue::Number(1.0),
        }];
        const COLOR_VALUE: &[ParamSpec] = &[ParamSpec {
            name: "value",
            control: ParamControl::Vec3Unit,
            default: DefaultValue::Vector3([1.0, 1.0, 1.0]),
        }];
        const GAIN_PARAMS: &[ParamSpec] = &[ParamSpec {
            name: "gain",
            control: ParamControl::Float {
                min: -4.0,
                max: 4.0,
            },
            default: DefaultValue::Number(1.0),
        }];
        const CHECKER_PARAMS: &[ParamSpec] = &[
            ParamSpec {
                name: "width",
                control: ParamControl::Integer { min: 8, max: 256 },
                default: DefaultValue::Integer(64),
            },
            ParamSpec {
                name: "height",
                control: ParamControl::Integer { min: 8, max: 256 },
                default: DefaultValue::Integer(64),
            },
            ParamSpec {
                name: "cellsX",
                control: ParamControl::Integer { min: 1, max: 32 },
                default: DefaultValue::Integer(8),
            },
            ParamSpec {
                name: "cellsY",
                control: ParamControl::Integer { min: 1, max: 32 },
                default: DefaultValue::Integer(8),
            },
        ];
        const NOISE_PARAMS: &[ParamSpec] = &[
            ParamSpec {
                name: "width",
                control: ParamControl::Integer { min: 8, max: 256 },
                default: DefaultValue::Integer(64),
            },
            ParamSpec {
                name: "height",
                control: ParamControl::Integer { min: 8, max: 256 },
                default: DefaultValue::Integer(64),
            },
            ParamSpec {
                name: "seed",
                control: ParamControl::Integer { min: 0, max: 1000 },
                default: DefaultValue::Integer(7),
            },
            ParamSpec {
                name: "octaves",
                control: ParamControl::Integer { min: 1, max: 8 },
                default: DefaultValue::Integer(4),
            },
            ParamSpec {
                name: "scale",
                control: ParamControl::Float {
                    min: 0.5,
                    max: 64.0,
                },
                default: DefaultValue::Number(4.0),
            },
            ParamSpec {
                name: "persistence",
                control: ParamControl::Unit,
                default: DefaultValue::Number(0.5),
            },
        ];
        const OUTPUT_PARAMS: &[ParamSpec] = &[
            ParamSpec {
                name: "visible",
                control: ParamControl::Bool,
                default: DefaultValue::Bool(true),
            },
            ParamSpec {
                name: "label",
                control: ParamControl::TextCycle(&["3Tone", "Editor", "Demo"]),
                default: DefaultValue::Text("3Tone"),
            },
        ];
        match self {
            Self::ConstantFloat => FLOAT_VALUE,
            Self::ConstantVec3 => COLOR_VALUE,
            Self::Gain => GAIN_PARAMS,
            Self::CheckerTexture => CHECKER_PARAMS,
            Self::NoiseTexture => NOISE_PARAMS,
            Self::SceneOutput => OUTPUT_PARAMS,
        }
    }

    /// Default parameter map for a newly created node of this kind.
    #[must_use]
    pub fn default_params(self) -> BTreeMap<String, ParamValue> {
        let mut params = BTreeMap::new();
        for spec in self.param_specs() {
            params.insert(spec.name.to_string(), spec.default.value());
        }
        params
    }

    /// World-space node size for the graph canvas.
    #[must_use]
    pub const fn node_size(self) -> [f32; 2] {
        match self {
            Self::SceneOutput => [200.0, 160.0],
            Self::ConstantFloat | Self::ConstantVec3 => [170.0, 80.0],
            Self::Gain => [170.0, 92.0],
            Self::CheckerTexture | Self::NoiseTexture => [170.0, 86.0],
        }
    }

    /// Column used by deterministic auto-layout.
    #[must_use]
    const fn layout_column(self) -> usize {
        match self {
            Self::ConstantFloat
            | Self::ConstantVec3
            | Self::CheckerTexture
            | Self::NoiseTexture => 0,
            Self::Gain => 1,
            Self::SceneOutput => 2,
        }
    }

    /// Parameter specification lookup by name.
    #[must_use]
    pub fn param_spec(self, name: &str) -> Option<&'static ParamSpec> {
        self.param_specs().iter().find(|spec| spec.name == name)
    }
}

/// Per-node editor metadata kept in sync with the [`NodeEditor`] document.
#[derive(Clone, Debug, PartialEq)]
pub struct EditorNodeData {
    /// Node kind.
    pub kind: NodeKind,
    /// Current parameter values.
    pub params: BTreeMap<String, ParamValue>,
}

// ---------------------------------------------------------------------------
// Console
// ---------------------------------------------------------------------------

/// Console message severity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LogLevel {
    /// Informational event.
    Info,
    /// Non-fatal warning.
    Warn,
    /// Error/failure.
    Error,
}

impl LogLevel {
    /// Short uppercase localized tag shown in the console line.
    #[must_use]
    pub fn tag(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::Info => s.log_info,
            Self::Warn => s.log_warn,
            Self::Error => s.log_error,
        }
    }
}

/// One console log entry.
#[derive(Clone, Debug, PartialEq)]
pub struct LogEntry {
    /// Severity level.
    pub level: LogLevel,
    /// Frame number at log time.
    pub frame: u64,
    /// Simulation time in seconds at log time.
    pub time: f32,
    /// Single-line message text.
    pub text: String,
}

/// Bounded console log ring with scroll offset from the newest line.
#[derive(Clone, Debug)]
pub struct ConsoleLog {
    entries: VecDeque<LogEntry>,
    capacity: usize,
    /// Lines scrolled up from the bottom (0 = auto-follow newest).
    pub scroll: usize,
    /// Total messages pushed since creation (including evicted ones).
    pub total_pushed: u64,
}

impl Default for ConsoleLog {
    fn default() -> Self {
        Self::new(CONSOLE_CAPACITY)
    }
}

impl ConsoleLog {
    /// Create a console retaining at most `capacity` entries.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            entries: VecDeque::with_capacity(capacity),
            capacity,
            scroll: 0,
            total_pushed: 0,
        }
    }

    /// Push a message, evicting the oldest entry when the ring is full.
    pub fn push(&mut self, level: LogLevel, frame: u64, time: f32, text: impl AsRef<str>) {
        let cleaned: String = text
            .as_ref()
            .chars()
            .map(|ch| {
                if ch == '\n' || ch == '\r' || ch == '\t' {
                    ' '
                } else {
                    ch
                }
            })
            .take(CONSOLE_TEXT_LIMIT)
            .collect();
        if self.entries.len() >= self.capacity {
            let _ = self.entries.pop_front();
        }
        self.entries.push_back(LogEntry {
            level,
            frame,
            time: if time.is_finite() { time.max(0.0) } else { 0.0 },
            text: cleaned,
        });
        self.total_pushed = self.total_pushed.saturating_add(1);
    }

    /// Remove all retained messages and reset scroll.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.scroll = 0;
    }

    /// Number of retained messages.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no messages are retained.
    #[cfg(test)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Retained entries oldest-to-newest.
    pub fn entries(&self) -> impl Iterator<Item = &LogEntry> {
        self.entries.iter()
    }

    /// Entry at logical index `0` = oldest.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&LogEntry> {
        self.entries.get(index)
    }

    /// Scroll by `delta_lines` (positive = older lines), clamped to `max_scroll`.
    pub fn scroll_by(&mut self, delta_lines: i64, max_scroll: usize) {
        let current = i64::try_from(self.scroll).unwrap_or(i64::MAX);
        let next = current
            .saturating_add(delta_lines)
            .clamp(0, i64::try_from(max_scroll).unwrap_or(i64::MAX));
        self.scroll = usize::try_from(next).unwrap_or(0);
    }

    /// Clamp the stored scroll offset after layout changes or new messages.
    pub fn clamp_scroll(&mut self, max_scroll: usize) {
        if self.scroll > max_scroll {
            self.scroll = max_scroll;
        }
    }

    /// Count messages of a given level (useful for tests and diagnostics).
    #[cfg(test)]
    #[must_use]
    pub fn count_level(&self, level: LogLevel) -> usize {
        self.entries
            .iter()
            .filter(|entry| entry.level == level)
            .count()
    }
}

// ---------------------------------------------------------------------------
// Content browser
// ---------------------------------------------------------------------------

/// Built-in procedural/content entries always available.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BuiltinAsset {
    /// Procedure checker texture (64x64).
    CheckerTexture,
    /// Procedure fractal noise texture (64x64).
    NoiseTexture,
    /// Unit cube mesh with normals.
    CubeMesh,
    /// UV sphere mesh with normals.
    SphereMesh,
    /// Unit quad/plane mesh with normals.
    QuadMesh,
    /// Default lit material.
    Material,
    /// Sample node graph project.
    ExampleGraph,
    /// Default dock layout preset.
    DockLayout,
}

impl BuiltinAsset {
    /// Built-in entries in fixed order.
    pub const ALL: [Self; 8] = [
        Self::CheckerTexture,
        Self::NoiseTexture,
        Self::CubeMesh,
        Self::SphereMesh,
        Self::QuadMesh,
        Self::Material,
        Self::ExampleGraph,
        Self::DockLayout,
    ];

    /// Display name shown in the content browser and inspector.
    #[must_use]
    pub fn name(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::CheckerTexture => s.builtin_checker_name,
            Self::NoiseTexture => s.builtin_noise_name,
            Self::CubeMesh => s.builtin_cube_name,
            Self::SphereMesh => s.builtin_sphere_name,
            Self::QuadMesh => s.builtin_quad_name,
            Self::Material => s.builtin_material_name,
            Self::ExampleGraph => s.builtin_example_graph_name,
            Self::DockLayout => s.builtin_dock_layout_name,
        }
    }

    /// Human-readable localized description.
    #[must_use]
    pub fn detail(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::CheckerTexture => s.builtin_checker_detail,
            Self::NoiseTexture => s.builtin_noise_detail,
            Self::CubeMesh => s.builtin_cube_detail,
            Self::SphereMesh => s.builtin_sphere_detail,
            Self::QuadMesh => s.builtin_quad_detail,
            Self::Material => s.builtin_material_detail,
            Self::ExampleGraph => s.builtin_example_graph_detail,
            Self::DockLayout => s.builtin_dock_layout_detail,
        }
    }
}

/// Coarse content kind shown in the browser and inspector.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ContentKind {
    /// Procedural or image texture.
    Texture,
    /// Mesh geometry.
    Mesh,
    /// Material asset.
    Material,
    /// Node graph project.
    Graph,
    /// Dock layout preset.
    Layout,
    /// Image file from disk.
    Image,
    /// Font file from disk.
    Font,
    /// Data/document file from disk.
    Data,
    /// Unknown file type.
    File,
    /// Directory entry.
    Folder,
}

impl ContentKind {
    /// Short localized tag for the browser row.
    #[must_use]
    pub fn label(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::Texture => s.kind_tag_texture,
            Self::Mesh => s.kind_tag_mesh,
            Self::Material => s.kind_tag_material,
            Self::Graph => s.kind_tag_graph,
            Self::Layout => s.kind_tag_layout,
            Self::Image => s.kind_tag_image,
            Self::Font => s.kind_tag_font,
            Self::Data => s.kind_tag_data,
            Self::File => s.kind_tag_file,
            Self::Folder => s.kind_tag_folder,
        }
    }

    /// Localized human-readable kind name for the inspector.
    #[must_use]
    pub fn display_name(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::Texture => s.kind_texture,
            Self::Mesh => s.kind_mesh,
            Self::Material => s.kind_material,
            Self::Graph => s.kind_graph,
            Self::Layout => s.kind_layout,
            Self::Image => s.kind_image,
            Self::Font => s.kind_font,
            Self::Data => s.kind_data,
            Self::File => s.kind_file,
            Self::Folder => s.kind_folder,
        }
    }
}

/// Where a content entry came from.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ContentSource {
    /// Compiled-in/procedural entry.
    Builtin,
    /// Real file on disk (path relative to the content root or absolute scan path).
    File(PathBuf),
}

/// One content browser entry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ContentItem {
    /// Display name.
    pub name: String,
    /// Coarse kind.
    pub kind: ContentKind,
    /// Detail text (resolution, vertex count, byte size, path).
    pub detail: String,
    /// Source location.
    pub source: ContentSource,
    /// Built-in identity when the entry is procedural.
    pub builtin: Option<BuiltinAsset>,
    /// File size in bytes for scanned files (`None` for built-ins and folders).
    pub size_bytes: Option<u64>,
}

/// Content browser state: built-in items plus a scan of one real folder.
#[derive(Clone, Debug)]
pub struct ContentBrowser {
    /// Combined list (built-ins first, then scanned entries sorted by name).
    pub items: Vec<ContentItem>,
    /// Selected index into `items`.
    pub selected: Option<usize>,
    /// Vertical scroll offset in rows.
    pub scroll: usize,
    root: Option<PathBuf>,
    scanned: Vec<ContentItem>,
}

/// Maximum number of scanned directory entries retained.
pub const MAX_CONTENT_SCAN_ENTRIES: usize = 8192;

impl ContentBrowser {
    /// Create a browser with built-in entries only (Russian default locale).
    #[must_use]
    pub fn new() -> Self {
        let mut browser = Self {
            items: Vec::new(),
            selected: None,
            scroll: 0,
            root: None,
            scanned: Vec::new(),
        };
        browser.rebuild_items(None, Lang::Ru);
        browser
    }

    /// Resolve and refresh the content directory.
    ///
    /// Returns a warning string when the folder is missing or unreadable; built-in
    /// entries are still listed and the selection is clamped safely.
    pub fn refresh(&mut self, root: Option<&Path>, lang: Lang) -> Option<String> {
        self.root = root.map(Path::to_path_buf);
        let mut warning = None;
        match root {
            None => {
                self.scanned.clear();
                warning = Some(lang::msg_content_not_configured(lang));
            }
            Some(dir) => {
                if dir.is_dir() {
                    match scan_content_dir(dir, lang) {
                        Ok(entries) => self.scanned = entries,
                        Err(error) => {
                            self.scanned.clear();
                            warning = Some(lang::msg_with_error(
                                lang,
                                lang.s().err_content_scan,
                                &error,
                            ));
                        }
                    }
                } else {
                    self.scanned.clear();
                    let path = dir.display().to_string();
                    warning = Some(lang::msg_content_missing(lang, &path));
                }
            }
        }
        let previous = self.selected_item().cloned();
        self.rebuild_items(previous.as_ref(), lang);
        warning
    }

    /// Re-localize built-in entries and rescan the current root for the new locale.
    pub fn set_lang(&mut self, lang: Lang) {
        let previous = self.selected_item().cloned();
        self.scanned = match self.root.clone() {
            Some(root) => scan_content_dir(&root, lang).unwrap_or_default(),
            None => Vec::new(),
        };
        self.rebuild_items(previous.as_ref(), lang);
    }

    fn rebuild_items(&mut self, previous: Option<&ContentItem>, lang: Lang) {
        let mut items = Vec::new();
        for builtin in BuiltinAsset::ALL {
            let kind = match builtin {
                BuiltinAsset::CheckerTexture | BuiltinAsset::NoiseTexture => ContentKind::Texture,
                BuiltinAsset::CubeMesh | BuiltinAsset::SphereMesh | BuiltinAsset::QuadMesh => {
                    ContentKind::Mesh
                }
                BuiltinAsset::Material => ContentKind::Material,
                BuiltinAsset::ExampleGraph => ContentKind::Graph,
                BuiltinAsset::DockLayout => ContentKind::Layout,
            };
            items.push(ContentItem {
                name: builtin.name(lang).to_string(),
                kind,
                detail: builtin.detail(lang).to_string(),
                source: ContentSource::Builtin,
                builtin: Some(builtin),
                size_bytes: None,
            });
        }
        items.extend(self.scanned.iter().cloned());
        let selected = previous
            .and_then(|prev| {
                items
                    .iter()
                    .position(|item| match (prev.builtin, item.builtin) {
                        (Some(left), Some(right)) => left == right,
                        _ => item.name == prev.name && item.source == prev.source,
                    })
            })
            .or_else(|| (!items.is_empty()).then_some(0));
        self.items = items;
        self.selected = selected;
        self.scroll = 0;
    }

    /// Currently selected item, if any.
    #[must_use]
    pub fn selected_item(&self) -> Option<&ContentItem> {
        self.selected.and_then(|index| self.items.get(index))
    }

    /// Select a valid index, or clear the selection if out of range.
    pub fn select(&mut self, index: Option<usize>) {
        self.selected = index.filter(|index| *index < self.items.len());
    }

    /// Row count of scanned entries currently listed.
    #[must_use]
    pub fn scanned_count(&self) -> usize {
        self.scanned.len()
    }
}

impl Default for ContentBrowser {
    fn default() -> Self {
        Self::new()
    }
}

fn scan_content_dir(dir: &Path, lang: Lang) -> Result<Vec<ContentItem>, String> {
    let read_dir = fs::read_dir(dir).map_err(|error| error.to_string())?;
    let mut entries = Vec::new();
    for entry in read_dir {
        if entries.len() >= MAX_CONTENT_SCAN_ENTRIES {
            break;
        }
        let Ok(entry) = entry else { continue };
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        let path_text = path.display().to_string();
        let (kind, detail, size_bytes) = if metadata.is_dir() {
            (
                ContentKind::Folder,
                lang::msg_content_folder_detail(lang, &path_text),
                None,
            )
        } else {
            let extension = path
                .extension()
                .and_then(|ext| ext.to_str())
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            let kind = match extension.as_str() {
                "png" | "jpg" | "jpeg" | "bmp" | "tga" | "gif" => ContentKind::Image,
                "obj" | "fbx" | "gltf" | "glb" | "3msh" => ContentKind::Mesh,
                "ttf" | "otf" | "ttc" => ContentKind::Font,
                "json" | "txt" | "md" | "3pak" | "3proj" => ContentKind::Data,
                _ => ContentKind::File,
            };
            (
                kind,
                lang::msg_content_file_detail(lang, metadata.len(), &path_text),
                Some(metadata.len()),
            )
        };
        entries.push(ContentItem {
            name,
            kind,
            detail,
            source: ContentSource::File(path),
            builtin: None,
            size_bytes,
        });
    }
    entries.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(entries)
}

// ---------------------------------------------------------------------------
// Viewport state
// ---------------------------------------------------------------------------

/// Mesh shape drawn at the centre of the editor viewport.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MeshShape {
    /// Cube mesh.
    Cube,
    /// UV sphere mesh.
    Sphere,
    /// Flat quad/plane mesh.
    Quad,
}

impl MeshShape {
    /// Parse persisted name with localized errors.
    pub fn parse_for(text: &str, lang: Lang) -> Result<Self, String> {
        match text {
            "cube" => Ok(Self::Cube),
            "sphere" => Ok(Self::Sphere),
            "quad" => Ok(Self::Quad),
            other => Err(lang::msg_unknown_mesh_shape(lang, other)),
        }
    }

    /// Persisted name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cube => "cube",
            Self::Sphere => "sphere",
            Self::Quad => "quad",
        }
    }

    /// Localized display name for UI labels.
    #[must_use]
    pub fn display_name(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::Cube => s.mesh_cube,
            Self::Sphere => s.mesh_sphere,
            Self::Quad => s.mesh_quad,
        }
    }
}

/// Optional content-browser texture override for the viewport.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TexturePreview {
    /// Use the texture connected to the `SceneOutput` node.
    Graph,
    /// Preview the Checker node output.
    Checker,
    /// Preview the Noise node output.
    Noise,
}

impl TexturePreview {
    /// Parse persisted name with localized errors.
    pub fn parse_for(text: &str, lang: Lang) -> Result<Self, String> {
        match text {
            "graph" => Ok(Self::Graph),
            "checker" => Ok(Self::Checker),
            "noise" => Ok(Self::Noise),
            other => Err(lang::msg_unknown_texture_preview(lang, other)),
        }
    }

    /// Persisted name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Graph => "graph",
            Self::Checker => "checker",
            Self::Noise => "noise",
        }
    }

    /// Localized display name for UI labels.
    #[must_use]
    pub fn display_name(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::Graph => s.preview_graph,
            Self::Checker => s.preview_checker,
            Self::Noise => s.preview_noise,
        }
    }
}

/// Values extracted from the last successful graph execution.
#[derive(Clone, Debug, PartialEq)]
pub struct AppliedScene {
    /// Rotation speed multiplier connected to `SceneOutput`.
    pub speed: f64,
    /// Brightness multiplier connected to `SceneOutput`.
    pub brightness: f64,
    /// RGB tint connected to `SceneOutput`.
    pub tint: [f32; 3],
    /// Whether the `SceneOutput` mesh is visible.
    pub visible: bool,
    /// Texture connected to the `SceneOutput` texture input.
    pub texture: Option<TextureAsset>,
    /// Output of the Checker node (if present).
    pub checker: Option<TextureAsset>,
    /// Output of the Noise node (if present).
    pub noise: Option<TextureAsset>,
    /// Summary string produced by the `SceneOutput` kernel.
    pub summary: String,
}

impl Default for AppliedScene {
    fn default() -> Self {
        Self {
            speed: 0.7,
            brightness: 0.765,
            tint: [1.0, 0.85, 0.7],
            visible: true,
            texture: None,
            checker: None,
            noise: None,
            summary: Lang::Ru.s().default_summary.to_string(),
        }
    }
}

impl AppliedScene {
    /// Create a scene with a localized "not executed yet" summary.
    #[must_use]
    pub fn with_defaults(lang: Lang) -> Self {
        Self {
            summary: lang.s().default_summary.to_string(),
            ..Self::default()
        }
    }
}

/// Viewport camera, playback, and presentation state.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewportState {
    /// Orbit yaw around the target (radians).
    pub yaw: f32,
    /// Orbit pitch (-1.25..=1.45 radians).
    pub pitch: f32,
    /// Camera distance from the target (1.5..=30).
    pub distance: f32,
    /// Orbit target point.
    pub target: [f32; 3],
    /// Whether graph playback/animation is running.
    pub running: bool,
    /// Whether playback is paused.
    pub paused: bool,
    /// Accumulated rotation phase (radians).
    pub phase: f32,
    /// Object mesh shape.
    pub mesh_shape: MeshShape,
    /// Texture source shown on the object/floor.
    pub texture_preview: TexturePreview,
    /// Values produced by graph execution.
    pub applied: AppliedScene,
}

impl Default for ViewportState {
    fn default() -> Self {
        Self {
            yaw: 0.72,
            pitch: 0.42,
            distance: 5.6,
            target: [0.0, 0.55, 0.0],
            running: true,
            paused: false,
            phase: 0.0,
            mesh_shape: MeshShape::Cube,
            texture_preview: TexturePreview::Graph,
            applied: AppliedScene::default(),
        }
    }
}

impl ViewportState {
    /// Reset camera to the default orbit view.
    pub fn reset_camera(&mut self) {
        self.reset_camera_fields();
    }

    fn reset_camera_fields(&mut self) {
        let defaults = Self::default();
        self.yaw = defaults.yaw;
        self.pitch = defaults.pitch;
        self.distance = defaults.distance;
        self.target = defaults.target;
    }

    /// Orbit the camera by screen drag deltas (logical pixels).
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        self.yaw = (self.yaw + dx * 0.01).rem_euclid(TAU);
        self.pitch = (self.pitch - dy * 0.01).clamp(-1.25, 1.45);
    }

    /// Pan the camera target by screen drag deltas (logical pixels).
    pub fn pan(&mut self, dx: f32, dy: f32) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        let factor = self.distance * 0.0018;
        let right = [self.yaw.cos(), 0.0, -self.yaw.sin()];
        self.target[0] = (self.target[0] - right[0] * dx * factor).clamp(-30.0, 30.0);
        self.target[2] = (self.target[2] - right[2] * dx * factor).clamp(-30.0, 30.0);
        self.target[1] = (self.target[1] + dy * factor).clamp(-10.0, 20.0);
    }

    /// Zoom by a wheel delta (positive zooms in).
    pub fn zoom(&mut self, wheel: f32) {
        if !wheel.is_finite() {
            return;
        }
        let factor = 0.88_f32.powf(wheel.clamp(-8.0, 8.0));
        self.distance = (self.distance * factor).clamp(1.5, 30.0);
    }

    /// Camera eye position derived from yaw/pitch/distance/target.
    #[must_use]
    pub fn eye(&self) -> [f32; 3] {
        let cos_pitch = self.pitch.cos();
        let eye = [
            self.target[0] + self.distance * cos_pitch * self.yaw.sin(),
            self.target[1] + self.distance * self.pitch.sin(),
            self.target[2] + self.distance * cos_pitch * self.yaw.cos(),
        ];
        if eye.iter().all(|value| value.is_finite()) {
            eye
        } else {
            [0.0, 2.0, 6.0]
        }
    }

    /// Advance animation by `dt` seconds while running and not paused.
    pub fn advance(&mut self, dt: f32) {
        if !self.running || self.paused || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let speed = if self.applied.speed.is_finite() {
            self.applied.speed
        } else {
            0.0
        };
        let next = self.phase + dt * speed as f32;
        self.phase = if next.is_finite() {
            next.rem_euclid(TAU)
        } else {
            0.0
        };
    }

    /// Advance animation by one fixed step regardless of pause state.
    pub fn step(&mut self) {
        let speed = if self.applied.speed.is_finite() {
            self.applied.speed
        } else {
            0.0
        };
        let next = self.phase + FIXED_STEP * speed as f32;
        self.phase = if next.is_finite() {
            next.rem_euclid(TAU)
        } else {
            0.0
        };
    }

    /// Active texture for rendering according to the preview override.
    #[must_use]
    pub fn active_texture(&self) -> Option<&TextureAsset> {
        match self.texture_preview {
            TexturePreview::Graph => self.applied.texture.as_ref(),
            TexturePreview::Checker => self.applied.checker.as_ref(),
            TexturePreview::Noise => self.applied.noise.as_ref(),
        }
    }
}

// ---------------------------------------------------------------------------
// Graph runtime (core Graph / Executor / Value)
// ---------------------------------------------------------------------------

struct SceneOutputKernel {
    lang: Lang,
}

impl NodeKernel for SceneOutputKernel {
    fn evaluate(&self, _inputs: &[Value]) -> Result<Vec<Value>, String> {
        Err(lang::msg_scene_kernel_needs_params(self.lang))
    }

    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::Texture(texture), Value::Number(speed), Value::Number(brightness), Value::Vector3(tint)] =
            inputs
        else {
            return Err(lang::msg_scene_kernel_inputs(self.lang));
        };
        if !speed.is_finite() || !brightness.is_finite() {
            return Err(lang::msg_scene_kernel_nonfinite_numbers(self.lang));
        }
        if tint.iter().any(|component| !component.is_finite()) {
            return Err(lang::msg_scene_kernel_nonfinite_tint(self.lang));
        }
        let visible = match node.parameter("visible") {
            Some(Value::Bool(value)) => *value,
            None => true,
            Some(other) => {
                return Err(lang::msg_scene_kernel_bool(self.lang, other.type_name()));
            }
        };
        let label = match node.parameter("label") {
            Some(Value::Text(text)) => text.as_str(),
            None => "3Tone",
            Some(other) => {
                return Err(lang::msg_scene_kernel_text(self.lang, other.type_name()));
            }
        };
        let visible_text = if visible {
            self.lang.s().yes
        } else {
            self.lang.s().no
        };
        Ok(vec![Value::Text(lang::msg_scene_output_summary(
            self.lang,
            label,
            texture.width,
            texture.height,
            visible_text,
            *speed,
            *brightness,
            tint[0],
            tint[1],
            tint[2],
        ))])
    }
}

/// Successful graph evaluation extracted for the viewport and inspector.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalOutcome {
    summary: String,
    checker: Option<TextureAsset>,
    noise: Option<TextureAsset>,
    texture: Option<TextureAsset>,
    speed: f64,
    brightness: f64,
    tint: [f32; 3],
    visible: bool,
}

/// Last validation/run result shown in the Inspector.
#[derive(Clone, Debug, PartialEq)]
pub struct RunReport {
    /// Whether validation/run succeeded.
    pub ok: bool,
    /// Command label (`Validate`, `Run`, `Auto`).
    pub title: String,
    /// Summary or error detail.
    pub detail: String,
}

/// Result of a content-browser apply action.
#[derive(Clone, Debug, PartialEq)]
pub struct ApplyOutcome {
    /// Whether the action changed graph/viewport/layout state.
    pub applied: bool,
    /// Human-readable log line.
    pub message: String,
}

// ---------------------------------------------------------------------------
// Graph interaction state
// ---------------------------------------------------------------------------

/// Active raw-pointer interaction on the node-graph canvas.
#[derive(Clone, Debug, PartialEq)]
pub enum GraphInteraction {
    /// No active interaction.
    None,
    /// Dragging a node.
    NodeDrag {
        /// Dragged node id.
        node: EditorNodeId,
    },
    /// Dragging a marquee selection rectangle.
    Marquee,
    /// Dragging a link from an output port.
    LinkDrag,
    /// Panning the camera with the right/middle button.
    Pan {
        /// Last pointer position in canvas-local coordinates.
        last: [f32; 2],
    },
}

/// Remote peer selection overlay entry for the viewport/status UI.
#[derive(Clone, Debug, PartialEq)]
pub struct PeerSelectionOverlay {
    /// Remote peer identifier.
    pub peer: PeerId,
    /// Display name.
    pub name: String,
    /// Deterministic peer color (RGB).
    pub color: [u8; 3],
    /// Selected location object indices in the current scene.
    pub object_indices: Vec<usize>,
}

/// Editor commands triggered by toolbar buttons and keyboard shortcuts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EditorCommand {
    /// Reset the sample project.
    New,
    /// Load the project file.
    Open,
    /// Save the project file.
    Save,
    /// Open the Save As tab of the Project Manager.
    SaveAs,
    /// Open the Project Manager modal (directory browser, New/Open/Save As/recent).
    Projects,
    /// Validate and execute the graph without changing play state.
    Validate,
    /// Start/stop graph playback (executes on start).
    RunStop,
    /// Toggle pause while running.
    Pause,
    /// Advance animation by one fixed step.
    Step,
    /// Toggle dark/light theme.
    Theme,
    /// Toggle Russian/English UI locale.
    Language,
    /// Request application exit.
    Quit,
}

// ---------------------------------------------------------------------------
// Editor model
// ---------------------------------------------------------------------------

struct ViewportTransformDrag {
    tool: ViewportTool,
    axis: GizmoAxis,
    object_index: usize,
    space: TransformSpace,
    start_cursor: Vec2,
    start_transform: Motor,
    start_scale: f32,
    frame: GizmoFrame,
    camera_forward: [f32; 3],
    before: LocationSnapshot,
}

/// Complete headless editor state.
pub struct EditorModel {
    /// Docked panel layout and dock drag state for the active workspace view.
    pub dock: DockUiState,
    /// Active workbench workspace.
    pub workspace: Workspace,
    /// Stored full layout per workspace (indexed by [`Workspace`] order).
    workspace_layouts: [DockLayout; 8],
    /// Last fitted dock viewport size used to clamp layouts on resize.
    layout_viewport: [f32; 2],
    /// Per-workspace scene selection so switching workspaces preserves context.
    workspace_selections: [SceneSelection; 8],
    /// Whether the bottom tab strip is collapsed in the active workspace.
    pub bottom_collapsed: bool,
    /// Shared Outliner / Inspector / viewport-overlay scene selection.
    pub selection: SceneSelection,
    /// Active viewport manipulation tool (T-222 hook).
    pub viewport_tool: ViewportTool,
    /// Active transform space for the viewport gizmo (T-222 hook).
    pub transform_space: TransformSpace,
    /// Whether viewport snapping is enabled (T-222 hook).
    pub snap_enabled: bool,
    /// Viewport snap step in world units (T-222 hook).
    pub snap_step: f32,
    /// Whether the World workspace temporarily shows the sandbox preview.
    world_sandbox: bool,
    /// Cached local module bounds/anchor counts for deterministic picking.
    object_bounds_cache: BTreeMap<LocalBoundsKey, LocalModuleInfo>,
    /// Active viewport transform-gizmo drag transaction.
    viewport_drag: Option<ViewportTransformDrag>,
    /// Object currently hovered by the viewport cursor.
    hovered_object: Option<usize>,
    /// Last hover pick query key (scene revision, viewport rect, cursor).
    hover_query: Option<(u64, Rect, Vec2)>,
    /// Request the Outliner to scroll the selected row into view once.
    reveal_selection: bool,
    /// Outliner search query.
    pub outliner_search: String,
    /// Whether keyboard input is routed to the Outliner search field.
    pub outliner_search_active: bool,
    /// Optional Outliner layer filter.
    pub outliner_layer_filter: Option<SceneLayer>,
    /// Editor-side hidden object ids (rendering hook for T-222).
    pub outliner_hidden: BTreeSet<String>,
    /// Global project search query (Ctrl+F / Search palette).
    pub global_search: String,
    /// Whether keyboard input is routed to the global search palette.
    pub global_search_active: bool,
    /// Active theme.
    pub theme: ThemeMode,
    /// Active UI locale (Russian by default).
    pub lang: Lang,
    /// Node editor document and view.
    pub graph: NodeEditor,
    /// Per-node kind and parameters (one entry per graph node).
    pub node_data: BTreeMap<EditorNodeId, EditorNodeData>,
    /// Console log ring.
    pub console: ConsoleLog,
    /// Active graph canvas interaction.
    pub graph_interaction: GraphInteraction,
    /// Viewport camera/playback/presentation state.
    pub viewport: ViewportState,
    /// Content browser state.
    pub content: ContentBrowser,
    /// Environment kit / native location editor state.
    pub location: LocationState,
    /// Story/scenario workspace state (OGON `scripts/story.scenario.ogon`).
    pub story: StoryWorkspaceState,
    /// DCC mesh modeling workspace state (OGON `scenes/mesh.ga.dcc.ogon`).
    pub dcc: DccWorkspaceState,
    /// Animation workspace state (OGON `scenes/animation.clip.ogon`).
    pub animation: AnimationWorkspaceState,
    /// Asset browser / manifest state for the Assets workspace.
    pub asset_browser: AssetBrowserState,
    /// Materials library/editor state (T-318b).
    pub materials: crate::materials_ui::MaterialsState,
    /// Localization QA workspace state (string catalog / overflow / pseudo).
    pub localization: crate::localization_ui::LocalizationState,
    /// Replay/QA workspace state (recording inspect/verify/playback/diff).
    pub replay: crate::replay_ui::ReplayUiState,
    /// Play/Test mode workspace state (2D scene playtest).
    pub playtest: crate::playtest_ui::PlaytestUiState,
    /// Active LAN location collaboration session, if any.
    pub session: Option<SessionState>,
    /// Session modal and LAN discovery listener state.
    pub session_panel: SessionPanelState,
    /// Participant name supplied via `--session-name` for panel actions.
    session_preferred_name: Option<String>,
    /// Deterministic in-memory network override used by headless UI tests.
    #[cfg(test)]
    pub session_test_network: Option<InMemoryNetwork>,
    /// Monotonic session clock in milliseconds.
    session_clock_ms: u64,
    /// Fractional millisecond accumulator for frame-driven session time.
    session_clock_accum_ms: f64,
    /// Rigging state for the editor.
    pub rigging: RiggingState,
    /// Last built skinning preview (derived, not part of undo snapshots).
    rig_preview: Option<RigPreview>,
    /// Last validation/run/auto execution result.
    pub last_result: Option<RunReport>,
    /// Monotonic editor frame counter.
    pub frame: u64,
    /// Accumulated simulation time in seconds.
    pub sim_time: f32,
    /// Quit requested (window loop reads this).
    pub quit: bool,
    /// Project directory containing `project.ogon` and the canonical project folders.
    pub project_dir: PathBuf,
    /// Recent-project config file path (`APPDATA`/`HOME` config or temp fallback).
    pub recent_path: PathBuf,
    /// In-editor Project Manager modal state.
    pub project_manager: ProjectManagerState,
    /// Whether there are unsaved edits since the last Save/Open/New.
    pub dirty: bool,
    /// Short status text for the status bar.
    pub status: String,
    /// Index into [`NodeKind::ALL`] used by the palette Add button.
    pub palette_index: usize,
    history: EditorHistory,
    last_auto_error: Option<String>,
    content_dir_display: String,
}

impl EditorModel {
    /// Create a new editor model for `project_dir` with the sample graph and default layout.
    ///
    /// The project directory is not created until the project is created or
    /// saved. Project files are addressed through [`Self::project_path`] and
    /// [`Self::location_path`].
    #[must_use]
    pub fn new(project_dir: PathBuf, content_dir: Option<&Path>) -> Self {
        let location_path = project_dir.join("scenes").join("location.native.ogon");
        let recent_path = default_recent_projects_path();
        let workspace_layouts = Workspace::ALL.map(default_workspace_layout);
        let dock = match DockUiState::with_config_and_style(
            workspace_layouts[Workspace::World.index()].clone(),
            DockUiConfig::default(),
            dock_style(ThemeMode::Dark),
        ) {
            Ok(state) => state,
            Err(_) => DockUiState::new(DockLayout::new()),
        };
        let lang = Lang::Ru;
        let content_dir_display = content_dir.map_or_else(
            || lang.s().content_dir_none.to_string(),
            |path| path.display().to_string(),
        );
        let mut model = Self {
            dock,
            workspace: Workspace::World,
            workspace_layouts,
            layout_viewport: [1280.0, 748.0],
            workspace_selections: [SceneSelection::None; 8],
            bottom_collapsed: false,
            selection: SceneSelection::None,
            viewport_tool: ViewportTool::Select,
            transform_space: TransformSpace::World,
            snap_enabled: false,
            snap_step: 0.25,
            world_sandbox: false,
            object_bounds_cache: BTreeMap::new(),
            viewport_drag: None,
            hovered_object: None,
            hover_query: None,
            reveal_selection: false,
            outliner_search: String::new(),
            outliner_search_active: false,
            outliner_layer_filter: None,
            outliner_hidden: BTreeSet::new(),
            global_search: String::new(),
            global_search_active: false,
            theme: ThemeMode::Dark,
            lang,
            graph: NodeEditor::new(),
            node_data: BTreeMap::new(),
            console: ConsoleLog::default(),
            graph_interaction: GraphInteraction::None,
            viewport: ViewportState {
                applied: AppliedScene::with_defaults(lang),
                ..ViewportState::default()
            },
            content: ContentBrowser::new(),
            location: LocationState::new(location_path),
            story: StoryWorkspaceState::new(&project_dir),
            dcc: DccWorkspaceState::new(&project_dir),
            animation: AnimationWorkspaceState::new(&project_dir),
            asset_browser: AssetBrowserState::new(&project_dir),
            materials: crate::materials_ui::MaterialsState::new(&project_dir),
            localization: crate::localization_ui::LocalizationState::new(),
            replay: crate::replay_ui::ReplayUiState::new(),
            playtest: crate::playtest_ui::PlaytestUiState::new(),
            session: None,
            session_panel: SessionPanelState::new(),
            session_preferred_name: None,
            #[cfg(test)]
            session_test_network: None,
            session_clock_ms: 0,
            session_clock_accum_ms: 0.0,
            rigging: RiggingState::new(),
            rig_preview: None,
            last_result: None,
            frame: 0,
            sim_time: 0.0,
            quit: false,
            project_dir,
            recent_path,
            project_manager: ProjectManagerState::default(),
            dirty: false,
            status: lang.s().status_ready.to_string(),
            palette_index: 0,
            history: CommandHistory::with_limit(crate::command_history::MAX_HISTORY_ENTRIES)
                .unwrap_or_default(),
            last_auto_error: None,
            content_dir_display,
        };
        model.reset_sample_graph();
        // Frame the editable World scene from a readable three-quarter overview.
        model.viewport.yaw = 0.72;
        model.viewport.pitch = 0.40;
        model.viewport.distance = 18.5;
        model.viewport.target = [0.0, 1.3, 0.0];
        if let Some(warning) = model.content.refresh(content_dir, lang) {
            model.log_warn(&warning);
        } else {
            let scanned = model.content.scanned_count();
            model.log_info(lang::msg_content_scanned_at_start(
                lang,
                scanned,
                &model.content_dir_display,
            ));
        }
        let project_path = model.project_path().display().to_string();
        model.log_info(lang::msg_project_path(lang, &project_path));
        model
    }

    /// Canonical project manifest path: `<project_dir>/project.ogon`.
    #[must_use]
    pub fn project_path(&self) -> PathBuf {
        self.project_dir.join(PROJECT_MANIFEST_NAME)
    }

    /// Canonical location scene path: `<project_dir>/scenes/location.native.ogon`.
    #[must_use]
    pub fn location_path(&self) -> PathBuf {
        self.project_dir.join("scenes").join("location.native.ogon")
    }

    /// Localized title of a graph node kind, falling back to its stored title.
    #[must_use]
    pub fn node_title(&self, id: EditorNodeId) -> &str {
        if let Some(data) = self.node_data.get(&id) {
            data.kind.title(self.lang)
        } else {
            self.graph
                .node(id)
                .map_or("?", threetone::ui_node_editor::EditorNode::title)
        }
    }

    // -- Workspaces, layout and Outliner/Inspector model ---------------------

    fn sync_current_layout(&mut self) {
        if !self.bottom_collapsed {
            self.workspace_layouts[self.workspace.index()] = self.dock.layout().clone();
        }
    }

    fn effective_layout(&self, workspace: Workspace) -> &DockLayout {
        if workspace == self.workspace && !self.bottom_collapsed {
            self.dock.layout()
        } else {
            &self.workspace_layouts[workspace.index()]
        }
    }

    /// Full stored layout for a workspace (even if currently collapsed).
    #[must_use]
    pub fn workspace_layout(&self, workspace: Workspace) -> &DockLayout {
        self.effective_layout(workspace)
    }

    fn replace_dock_layout(&mut self, layout: DockLayout) -> Result<(), String> {
        let state = DockUiState::with_config_and_style(
            layout,
            DockUiConfig::default(),
            dock_style(self.theme),
        )
        .map_err(|error| error.to_string())?;
        self.dock = state;
        Ok(())
    }

    fn normalize_selection_for_workspace(&mut self, workspace: Workspace) {
        match workspace {
            Workspace::Location => {
                let Some(scene) = self.location.scene() else {
                    self.selection = SceneSelection::None;
                    return;
                };
                if scene.objects.is_empty() {
                    self.location.selected = 0;
                    self.selection = SceneSelection::None;
                    return;
                }
                let requested = match self.selection {
                    SceneSelection::LocationObject(index) => index,
                    _ => self.location.selected,
                };
                let index = requested.min(scene.objects.len() - 1);
                self.location.selected = index;
                self.selection = SceneSelection::LocationObject(index);
            }
            Workspace::World
            | Workspace::Nodes
            | Workspace::Rigging
            | Workspace::Model
            | Workspace::Assets
            | Workspace::Diagnostics
            | Workspace::Animation => {
                if let SceneSelection::LocationObject(index) = self.selection {
                    match self.location.scene() {
                        Some(scene) if index < scene.objects.len() => {
                            self.location.selected = index;
                        }
                        _ => self.selection = SceneSelection::None,
                    }
                }
            }
        }
        self.workspace_selections[workspace.index()] = self.selection;
    }

    /// Switch the active workspace, preserving each workspace's dock layout and
    /// selection context (Workspace Manager + Document Manager contract).
    ///
    /// Returns `true` when the workspace changed.
    pub fn switch_workspace(&mut self, workspace: Workspace) -> bool {
        if self.workspace == workspace {
            if workspace == Workspace::Location {
                self.ensure_location_preview_active();
            }
            return false;
        }
        if self.dock.is_dragging() {
            let _ = self.dock.cancel_drag();
        }
        self.discard_viewport_drag();
        self.hovered_object = None;
        self.hover_query = None;
        self.cancel_graph_interaction();
        self.sync_current_layout();
        self.workspace_selections[self.workspace.index()] = self.selection;
        let viewport = Rect::new(
            Vec2::ZERO,
            Vec2::new(
                self.layout_viewport[0].max(1.0),
                self.layout_viewport[1].max(1.0),
            ),
        )
        .unwrap_or_default();
        let mut layout = self.workspace_layouts[workspace.index()].clone();
        clamp_workspace_layout(&mut layout, workspace, viewport);
        if let Err(error) = self.replace_dock_layout(layout) {
            let lang = self.lang;
            let text = lang::msg_with_error(lang, lang.s().err_dock_reset, &error);
            self.log_error(text.clone());
            self.status = text;
            return false;
        }
        self.workspace = workspace;
        self.bottom_collapsed = false;
        if workspace == Workspace::Location {
            self.ensure_location_preview_active();
        } else if self.location.active {
            self.location.active = false;
        }
        self.selection = self.workspace_selections[workspace.index()];
        self.normalize_selection_for_workspace(workspace);
        self.global_search_active = false;
        let lang = self.lang;
        let label = workspace.label(lang);
        self.log_info(lang::msg_workspace_switched(lang, label));
        self.status = lang::msg_workspace_switched(lang, label);
        true
    }

    fn ensure_location_preview_active(&mut self) {
        if self.location.scene().is_none() {
            let preset = self.location.preset;
            let seed = self.location.seed;
            let _ = self.location.regenerate(preset, seed);
        }
        if !self.location.active {
            self.location.active = true;
            self.location.revision = self.location.revision.wrapping_add(1).max(1);
            // Frame the whole courtyard from a twilight three-quarter overview.
            self.viewport.yaw = 0.72;
            self.viewport.pitch = 0.40;
            self.viewport.distance = 18.5;
            self.viewport.target = [0.0, 1.3, 0.0];
        }
    }

    /// Whether the 3D viewport currently renders the editable `NativeScene`.
    ///
    /// World defaults to the editable scene (with an explicit sandbox override),
    /// Location always enables the auto-preview, and other workspaces keep their
    /// sandbox/rigging previews unless the Location preview is explicitly on.
    #[must_use]
    pub fn scene_preview_visible(&self) -> bool {
        if self.location.scene().is_none() {
            return false;
        }
        if self.workspace == Workspace::World {
            !self.world_sandbox
        } else {
            self.location.active
        }
    }

    /// Toggle the viewport preview between the editable scene and sandbox.
    pub fn toggle_preview_mode(&mut self) {
        if self.workspace == Workspace::World {
            self.world_sandbox = !self.world_sandbox;
            self.discard_viewport_drag();
            self.hovered_object = None;
            self.hover_query = None;
            let lang = self.lang;
            let label = if self.world_sandbox {
                lang.s().viewport_mode_sandbox
            } else {
                lang.s().viewport_mode_world
            };
            let text = lang::msg_viewport_mode_changed(lang, label);
            self.status = text;
            return;
        }
        self.discard_viewport_drag();
        self.hovered_object = None;
        self.hover_query = None;
        self.location_toggle_active();
    }

    /// Clamp all stored layouts and the active dock layout to the current
    /// workbench viewport size. Called on window resize and workspace switches
    /// so panels never collapse to zero/negative sizes or leave the window.
    pub fn fit_layouts_for_viewport(&mut self, viewport: Rect) {
        if !viewport.width().is_finite()
            || !viewport.height().is_finite()
            || viewport.width() < 320.0
            || viewport.height() < 240.0
        {
            return;
        }
        self.layout_viewport = [viewport.width(), viewport.height()];
        let current = self.workspace;
        if self.bottom_collapsed {
            let mut full = self.workspace_layouts[current.index()].clone();
            clamp_workspace_layout(&mut full, current, viewport);
            self.workspace_layouts[current.index()] = full;
            let mut layout = self.dock.layout().clone();
            clamp_workspace_layout(&mut layout, current, viewport);
            if &layout != self.dock.layout() {
                let _ = self.replace_dock_layout(layout);
            }
        } else {
            let mut layout = self.dock.layout().clone();
            clamp_workspace_layout(&mut layout, current, viewport);
            if &layout != self.dock.layout() {
                let _ = self.replace_dock_layout(layout);
            }
            self.workspace_layouts[current.index()] = self.dock.layout().clone();
        }
        for workspace in Workspace::ALL {
            if workspace == current && !self.bottom_collapsed {
                continue;
            }
            let mut layout = self.workspace_layouts[workspace.index()].clone();
            clamp_workspace_layout(&mut layout, workspace, viewport);
            self.workspace_layouts[workspace.index()] = layout;
        }
    }

    /// Reset all workspace layouts to their default workbench presets.
    pub fn reset_layouts(&mut self) {
        self.workspace_layouts = Workspace::ALL.map(default_workspace_layout);
        self.bottom_collapsed = false;
        let layout = self.workspace_layouts[self.workspace.index()].clone();
        if let Err(error) = self.replace_dock_layout(layout) {
            let lang = self.lang;
            let text = lang::msg_with_error(lang, lang.s().err_dock_reset, &error);
            self.log_error(text.clone());
            self.status = text;
            return;
        }
        let lang = self.lang;
        let message = lang::msg_dock_layout_reset(lang);
        self.log_info(&message);
        self.status = message;
    }

    /// Whether the current workspace displays (or can expand) a bottom strip.
    #[must_use]
    pub fn has_bottom_strip_control(&self) -> bool {
        self.bottom_collapsed
            || Panel::BOTTOM_TABS
                .iter()
                .any(|panel| self.dock.layout().is_open(panel.id()))
    }

    /// Collapse or expand the bottom tab strip for the active workspace.
    pub fn toggle_bottom_panel(&mut self) -> bool {
        if !self.has_bottom_strip_control() {
            return false;
        }
        let lang = self.lang;
        if self.bottom_collapsed {
            let layout = self.workspace_layouts[self.workspace.index()].clone();
            if let Err(error) = self.replace_dock_layout(layout) {
                let text = lang::msg_with_error(lang, lang.s().err_dock_reset, &error);
                self.log_error(text.clone());
                self.status = text;
                return false;
            }
            self.bottom_collapsed = false;
        } else {
            self.sync_current_layout();
            let layout = collapsed_bottom_layout(
                &self.workspace_layouts[self.workspace.index()],
                self.workspace.default_panel(),
            );
            if let Err(error) = self.replace_dock_layout(layout) {
                let text = lang::msg_with_error(lang, lang.s().err_dock_reset, &error);
                self.log_error(text.clone());
                self.status = text;
                return false;
            }
            self.bottom_collapsed = true;
        }
        let text = lang::msg_bottom_panel_state(lang, self.bottom_collapsed);
        self.log_info(&text);
        self.status = text;
        true
    }

    /// Select a viewport tool (T-222 hook).
    pub fn set_viewport_tool(&mut self, tool: ViewportTool) {
        if self.viewport_tool == tool {
            return;
        }
        self.viewport_tool = tool;
        let lang = self.lang;
        let text = lang::msg_viewport_tool_changed(lang, tool.label(lang));
        self.log_info(&text);
        self.status = text;
    }

    /// Toggle local/world transform space (T-222 hook).
    pub fn toggle_transform_space(&mut self) {
        self.transform_space = self.transform_space.toggled();
        let lang = self.lang;
        let text = lang::msg_viewport_space_changed(lang, self.transform_space.label(lang));
        self.log_info(&text);
        self.status = text;
    }

    /// Toggle grid snapping (T-222 hook).
    pub fn toggle_snap(&mut self) {
        self.snap_enabled = !self.snap_enabled;
    }

    /// Select a scene selection target, keeping `location.selected` in sync.
    pub fn select_scene_selection(&mut self, selection: SceneSelection) -> bool {
        let selected = match selection {
            SceneSelection::None
            | SceneSelection::SandboxObject
            | SceneSelection::SandboxCamera
            | SceneSelection::SandboxLight => true,
            SceneSelection::LocationObject(index) => {
                let Some(scene) = self.location.scene() else {
                    return false;
                };
                if index >= scene.objects.len() {
                    return false;
                }
                self.location.selected = index;
                true
            }
        };
        if selected {
            if self.viewport_drag.is_some() && self.selection != selection {
                self.discard_viewport_drag();
            }
            self.selection = selection;
            self.workspace_selections[self.workspace.index()] = selection;
        }
        selected
    }

    /// Activate an Outliner row (selection / joint / graph node sync).
    ///
    /// Returns `true` only when the active selection actually changed, so UI
    /// callers can log real selections without duplicating messages on repeat
    /// clicks or layout/focus changes.
    pub fn activate_outliner_entry(&mut self, kind: OutlinerEntryKind) -> bool {
        match kind {
            OutlinerEntryKind::Group => false,
            OutlinerEntryKind::SandboxObject => {
                let target = SceneSelection::SandboxObject;
                let changed = self.selection != target;
                self.select_scene_selection(target) && changed
            }
            OutlinerEntryKind::SandboxCamera => {
                let target = SceneSelection::SandboxCamera;
                let changed = self.selection != target;
                self.select_scene_selection(target) && changed
            }
            OutlinerEntryKind::SandboxLight => {
                let target = SceneSelection::SandboxLight;
                let changed = self.selection != target;
                self.select_scene_selection(target) && changed
            }
            OutlinerEntryKind::LocationObject(index) => {
                let target = SceneSelection::LocationObject(index);
                let changed = self.selection != target || self.location.selected != index;
                self.select_scene_selection(target) && changed
            }
            OutlinerEntryKind::SkeletonJoint(index) => {
                let changed = self.rigging.selected_joint != Some(index);
                match self.rigging_select_joint(Some(index)) {
                    Ok(()) => changed,
                    Err(error) => {
                        let lang = self.lang;
                        let text = lang::msg_rigging_error(lang, &error.to_string());
                        self.log_error(text.clone());
                        self.status = text;
                        false
                    }
                }
            }
            OutlinerEntryKind::GraphNode(id) => {
                let changed = self.graph.selected_nodes().len() != 1
                    || !self.graph.selected_nodes().contains(&id);
                match self.graph.select_only_node(id) {
                    Ok(()) => changed,
                    Err(_) => false,
                }
            }
        }
    }

    /// Toggle the editor-side visibility flag of a location object.
    pub fn toggle_outliner_visibility(&mut self, index: usize) -> bool {
        let Some(object_id) = self
            .location
            .scene()
            .and_then(|scene| scene.objects.get(index))
            .map(|object| object.id.clone())
        else {
            return false;
        };
        let hidden = if self.outliner_hidden.remove(&object_id) {
            false
        } else {
            self.outliner_hidden.insert(object_id.clone());
            true
        };
        self.location.revision = self.location.revision.wrapping_add(1).max(1);
        self.hover_query = None;
        self.hovered_object = None;
        let lang = self.lang;
        let state = if hidden {
            lang.s().viewport_no
        } else {
            lang.s().viewport_yes
        };
        let text = lang::msg_outliner_visibility(lang, &object_id, state);
        self.log_info(&text);
        self.status = text;
        true
    }

    /// Cycle the Outliner layer filter through all layers and back to "all".
    pub fn cycle_outliner_layer_filter(&mut self) {
        self.outliner_layer_filter = match self.outliner_layer_filter {
            None => Some(SceneLayer::ALL[0]),
            Some(current) => {
                let position = SceneLayer::ALL
                    .iter()
                    .position(|layer| *layer == current)
                    .map_or(SceneLayer::ALL.len(), |index| index + 1);
                SceneLayer::ALL.get(position).copied()
            }
        };
    }

    /// Clear Outliner search input and exit text-entry mode.
    pub fn clear_outliner_search(&mut self) {
        self.outliner_search.clear();
        self.outliner_search_active = false;
    }

    fn outliner_matches(query: &str, fields: &[&str]) -> bool {
        let query = query.trim().to_lowercase();
        if query.is_empty() {
            return true;
        }
        fields
            .iter()
            .any(|field| field.to_lowercase().contains(&query))
    }

    fn module_display(module: KitModuleId, lang: Lang) -> &'static str {
        match lang {
            Lang::Ru => module.label_ru(),
            Lang::En => module.id(),
        }
    }

    fn layer_display(layer: SceneLayer, lang: Lang) -> &'static str {
        let s = lang.s();
        match layer {
            SceneLayer::Ground => s.layer_ground,
            SceneLayer::Structures => s.layer_structures,
            SceneLayer::Props => s.layer_props,
            SceneLayer::Nature => s.layer_nature,
            SceneLayer::Interactive => s.layer_interactive,
            SceneLayer::Triggers => s.layer_triggers,
            SceneLayer::Decor => s.layer_decor,
        }
    }

    fn rigging_joint_depth(model: &EditorModel, index: usize) -> usize {
        let mut depth = 0usize;
        let mut current = model
            .rigging
            .skeleton
            .joint(index)
            .and_then(|joint| joint.parent);
        while let Some(parent) = current {
            depth = depth.saturating_add(1);
            if depth >= 8 {
                break;
            }
            current = model
                .rigging
                .skeleton
                .joint(parent)
                .and_then(|joint| joint.parent);
        }
        depth
    }

    /// Build the contextual Outliner rows for the active workspace.
    #[must_use]
    pub fn outliner_entries(&self, lang: Lang) -> Vec<OutlinerEntry> {
        let s = lang.s();
        let mut entries = Vec::new();
        match self.workspace {
            Workspace::World | Workspace::Nodes | Workspace::Model => {
                let group_label = s.outliner_group_preview;
                let mesh_name = self.viewport.mesh_shape.display_name(lang);
                let object_label = format!("{}: {}", s.outliner_object, mesh_name);
                let object_detail = format!(
                    "{} · {} {}",
                    self.viewport.texture_preview.display_name(lang),
                    s.viewport_visible,
                    if self.viewport.applied.visible {
                        s.viewport_yes
                    } else {
                        s.viewport_no
                    }
                );
                let camera_detail = format!(
                    "yaw {:.0}° · pitch {:.0}° · {:.1}",
                    self.viewport.yaw.to_degrees(),
                    self.viewport.pitch.to_degrees(),
                    self.viewport.distance
                );
                let light_detail = format!(
                    "{} {:.2} · {} {:.2}",
                    s.viewport_speed,
                    self.viewport.applied.speed,
                    s.port_brightness,
                    self.viewport.applied.brightness
                );
                let rows: [(OutlinerEntryKind, &str, String); 3] = [
                    (
                        OutlinerEntryKind::SandboxObject,
                        &object_label,
                        object_detail,
                    ),
                    (
                        OutlinerEntryKind::SandboxCamera,
                        s.outliner_camera,
                        camera_detail,
                    ),
                    (
                        OutlinerEntryKind::SandboxLight,
                        s.outliner_light,
                        light_detail,
                    ),
                ];
                let filtered: Vec<_> = rows
                    .into_iter()
                    .filter(|(_, label, detail)| {
                        Self::outliner_matches(&self.outliner_search, &[label, detail])
                    })
                    .collect();
                if !filtered.is_empty() {
                    entries.push(OutlinerEntry {
                        kind: OutlinerEntryKind::Group,
                        label: group_label.to_string(),
                        detail: format!("{}: {}", s.outliner_objects_count, filtered.len()),
                        depth: 0,
                        selected: false,
                        hidden: false,
                        has_collider: false,
                        has_material: false,
                        can_toggle_visibility: false,
                    });
                    for (kind, label, detail) in filtered {
                        let selected = match kind {
                            OutlinerEntryKind::SandboxObject => {
                                self.selection == SceneSelection::SandboxObject
                            }
                            OutlinerEntryKind::SandboxCamera => {
                                self.selection == SceneSelection::SandboxCamera
                            }
                            OutlinerEntryKind::SandboxLight => {
                                self.selection == SceneSelection::SandboxLight
                            }
                            _ => false,
                        };
                        let hidden = match kind {
                            OutlinerEntryKind::SandboxObject => !self.viewport.applied.visible,
                            _ => false,
                        };
                        entries.push(OutlinerEntry {
                            kind,
                            label: label.to_string(),
                            detail,
                            depth: 1,
                            selected,
                            hidden,
                            has_collider: false,
                            has_material: true,
                            can_toggle_visibility: false,
                        });
                    }
                }
                if self.workspace == Workspace::Nodes {
                    let mut graph_items = Vec::new();
                    for (id, data) in &self.node_data {
                        let title = data.kind.title(lang);
                        let label = format!("#{} {}", id.get(), title);
                        let detail = data.kind.core_name().to_string();
                        if Self::outliner_matches(&self.outliner_search, &[&label, &detail]) {
                            graph_items.push((*id, label, detail));
                        }
                    }
                    if !graph_items.is_empty() {
                        entries.push(OutlinerEntry {
                            kind: OutlinerEntryKind::Group,
                            label: s.outliner_group_graph.to_string(),
                            detail: format!("{}: {}", s.outliner_nodes_count, graph_items.len()),
                            depth: 0,
                            selected: false,
                            hidden: false,
                            has_collider: false,
                            has_material: false,
                            can_toggle_visibility: false,
                        });
                        for (id, label, detail) in graph_items {
                            entries.push(OutlinerEntry {
                                kind: OutlinerEntryKind::GraphNode(id),
                                label,
                                detail,
                                depth: 1,
                                selected: self.graph.selected_nodes().contains(&id),
                                hidden: false,
                                has_collider: false,
                                has_material: false,
                                can_toggle_visibility: false,
                            });
                        }
                    }
                }
                if self.workspace == Workspace::World {
                    self.append_location_outliner_entries(lang, &mut entries);
                }
            }
            Workspace::Animation => {
                entries.push(OutlinerEntry {
                    kind: OutlinerEntryKind::Group,
                    label: s.anim_title.to_string(),
                    detail: format!("{}: {}", s.anim_clip, self.animation.clip_name),
                    depth: 0,
                    selected: false,
                    hidden: false,
                    has_collider: false,
                    has_material: false,
                    can_toggle_visibility: false,
                });
                for (idx, track) in self.animation.tracks.iter().enumerate() {
                    let selected = idx == self.animation.selected_track;
                    entries.push(OutlinerEntry {
                        kind: OutlinerEntryKind::Group,
                        label: format!("#{} {} {}", idx, track.kind_label(lang), track.target()),
                        detail: format!("{}: {}", s.anim_keys, track.key_count()),
                        depth: 1,
                        selected,
                        hidden: false,
                        has_collider: false,
                        has_material: false,
                        can_toggle_visibility: false,
                    });
                }
                for (idx, event) in self.animation.events.iter().enumerate().take(12) {
                    entries.push(OutlinerEntry {
                        kind: OutlinerEntryKind::Group,
                        label: format!("{} #{} {}", s.anim_events, idx, event.name),
                        detail: format!("t={:.3}", event.time),
                        depth: 1,
                        selected: idx == self.animation.selected_event,
                        hidden: false,
                        has_collider: false,
                        has_material: false,
                        can_toggle_visibility: false,
                    });
                }
            }
            Workspace::Location => {
                self.append_location_outliner_entries(lang, &mut entries);
            }
            Workspace::Assets | Workspace::Diagnostics => {}
            Workspace::Rigging => {
                let joint_count = self.rigging.skeleton.len();
                let mut items = Vec::new();
                for index in 0..joint_count {
                    let Some(joint) = self.rigging.skeleton.joint(index) else {
                        continue;
                    };
                    let label = format!("#{} {}", index, joint.name);
                    let parent = joint
                        .parent
                        .map_or_else(|| s.rigging_root.to_string(), |parent| format!("#{parent}"));
                    let detail = format!("{}: {}", s.rigging_parent, parent);
                    if Self::outliner_matches(&self.outliner_search, &[&label, &detail]) {
                        items.push((index, label, detail));
                    }
                }
                if !items.is_empty() {
                    entries.push(OutlinerEntry {
                        kind: OutlinerEntryKind::Group,
                        label: s.outliner_group_skeleton.to_string(),
                        detail: format!("{}: {}", s.outliner_joints_count, items.len()),
                        depth: 0,
                        selected: false,
                        hidden: false,
                        has_collider: false,
                        has_material: false,
                        can_toggle_visibility: false,
                    });
                    for (index, label, detail) in items {
                        let depth = (Self::rigging_joint_depth(self, index) + 1).min(8) as u8;
                        entries.push(OutlinerEntry {
                            kind: OutlinerEntryKind::SkeletonJoint(index),
                            label,
                            detail,
                            depth,
                            selected: self.rigging.selected_joint == Some(index),
                            hidden: false,
                            has_collider: false,
                            has_material: false,
                            can_toggle_visibility: false,
                        });
                    }
                }
            }
        }
        entries
    }

    fn append_location_outliner_entries(&self, lang: Lang, entries: &mut Vec<OutlinerEntry>) {
        let s = lang.s();
        let Some(scene) = self.location.scene() else {
            return;
        };
        let filter_layer = self.outliner_layer_filter;
        for layer in SceneLayer::ALL {
            if filter_layer.is_some_and(|filtered| filtered != layer) {
                continue;
            }
            let group_indices: Vec<usize> = scene
                .objects
                .iter()
                .enumerate()
                .filter(|(_, object)| object.layer == layer)
                .filter(|(_, object)| {
                    let module = Self::module_display(object.module, lang);
                    let material = object
                        .material
                        .map_or("-", threetone::environment_kit::KitMaterial::id);
                    Self::outliner_matches(
                        &self.outliner_search,
                        &[&object.id, module, layer.id(), material],
                    )
                })
                .map(|(index, _)| index)
                .collect();
            if group_indices.is_empty() {
                continue;
            }
            if self.workspace == Workspace::World {
                entries.push(OutlinerEntry {
                    kind: OutlinerEntryKind::Group,
                    label: s.outliner_group_location.to_string(),
                    detail: format!("{}: {}", s.outliner_objects_count, scene.objects.len()),
                    depth: 0,
                    selected: false,
                    hidden: false,
                    has_collider: false,
                    has_material: false,
                    can_toggle_visibility: false,
                });
            }
            entries.push(OutlinerEntry {
                kind: OutlinerEntryKind::Group,
                label: Self::layer_display(layer, lang).to_string(),
                detail: format!("{}: {}", s.outliner_objects_count, group_indices.len()),
                depth: 0,
                selected: false,
                hidden: false,
                has_collider: false,
                has_material: false,
                can_toggle_visibility: false,
            });
            for index in group_indices {
                let Some(object) = scene.objects.get(index) else {
                    continue;
                };
                let module = Self::module_display(object.module, lang);
                let material = object
                    .material
                    .map_or_else(|| "-".to_string(), |material| material.id().to_string());
                let label = object.id.clone();
                let detail = format!("{module} · {material}");
                let selected = self.selection == SceneSelection::LocationObject(index);
                entries.push(OutlinerEntry {
                    kind: OutlinerEntryKind::LocationObject(index),
                    label,
                    detail,
                    depth: 1,
                    selected,
                    hidden: self.outliner_hidden.contains(&object.id),
                    has_collider: object.collider.is_some(),
                    has_material: object.material.is_some(),
                    can_toggle_visibility: true,
                });
            }
        }
    }

    /// Index of the selected location object if valid.
    #[must_use]
    pub fn selected_location_index(&self) -> Option<usize> {
        let SceneSelection::LocationObject(index) = self.selection else {
            return None;
        };
        let scene = self.location.scene()?;
        (index < scene.objects.len()).then_some(index)
    }

    /// Transform summary of a location object.
    #[must_use]
    pub fn location_object_transform(&self, index: usize) -> Option<ObjectTransform> {
        let object = self.location.scene()?.objects.get(index)?;
        let position = object.transform.apply_point([0.0, 0.0, 0.0]).ok()?;
        let rotation_deg = quaternion_euler_degrees(object.transform.to_quaternion().ok()?);
        let scale = object.params.scale;
        let scale = if scale.is_finite() {
            [scale, scale, scale]
        } else {
            [1.0, 1.0, 1.0]
        };
        Some(ObjectTransform {
            position,
            rotation_deg,
            scale,
        })
    }

    /// Transform summary for the current sandbox/location selection.
    #[must_use]
    pub fn selection_transform(&self) -> Option<ObjectTransform> {
        match self.selection {
            SceneSelection::SandboxObject => {
                let phase = if self.viewport.phase.is_finite() {
                    self.viewport.phase
                } else {
                    0.0
                };
                let rotation = [0.0, phase.to_degrees(), 0.0];
                let scale = match self.viewport.mesh_shape {
                    MeshShape::Cube => [0.95, 0.95, 0.95],
                    MeshShape::Sphere => [0.72, 0.72, 0.72],
                    MeshShape::Quad => [1.5, 1.0, 0.9],
                };
                Some(ObjectTransform {
                    position: [0.0, 0.85, 0.0],
                    rotation_deg: rotation,
                    scale,
                })
            }
            SceneSelection::SandboxCamera => {
                let eye = self.viewport.eye();
                Some(ObjectTransform {
                    position: eye,
                    rotation_deg: [
                        self.viewport.pitch.to_degrees(),
                        self.viewport.yaw.to_degrees(),
                        0.0,
                    ],
                    scale: [1.0, 1.0, 1.0],
                })
            }
            SceneSelection::SandboxLight => Some(ObjectTransform {
                position: [3.0, 4.0, 2.0],
                rotation_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            }),
            SceneSelection::LocationObject(index) => self.location_object_transform(index),
            SceneSelection::None => None,
        }
    }

    /// Short localized title of the current selection.
    #[must_use]
    pub fn selection_title(&self, lang: Lang) -> Option<String> {
        let s = lang.s();
        match self.selection {
            SceneSelection::None => None,
            SceneSelection::SandboxObject => Some(format!(
                "{}: {}",
                s.inspector_sandbox_object,
                self.viewport.mesh_shape.display_name(lang)
            )),
            SceneSelection::SandboxCamera => Some(s.inspector_sandbox_camera.to_string()),
            SceneSelection::SandboxLight => Some(s.inspector_sandbox_light.to_string()),
            SceneSelection::LocationObject(index) => self
                .location
                .scene()
                .and_then(|scene| scene.objects.get(index))
                .map(|object| object.id.clone()),
        }
    }

    // -- Viewport direct manipulation (T-222) -------------------------------

    /// World-space bounds of a scene object (cached local module bounds plus
    /// current rigid transform and uniform `params.scale`).
    pub fn object_world_bounds_by_index(&mut self, index: usize) -> Option<Bounds3> {
        let Self {
            location,
            object_bounds_cache,
            ..
        } = self;
        let scene = location.scene()?;
        let object = scene.objects.get(index)?;
        viewport::object_world_bounds(object_bounds_cache, object)
    }

    /// Number of anchors emitted by a scene object's generated module.
    pub fn object_anchor_count(&mut self, index: usize) -> Option<usize> {
        let Self {
            location,
            object_bounds_cache,
            ..
        } = self;
        let scene = location.scene()?;
        let object = scene.objects.get(index)?;
        let info =
            viewport::module_info_cached(object_bounds_cache, object.module, &object.params)?;
        Some(info.anchors)
    }

    /// Whether an object is hidden in the editor Outliner.
    #[must_use]
    pub fn is_object_hidden(&self, index: usize) -> bool {
        self.location
            .scene()
            .and_then(|scene| scene.objects.get(index))
            .is_some_and(|object| self.outliner_hidden.contains(&object.id))
    }

    /// Object currently hovered by the viewport cursor.
    #[must_use]
    pub fn hovered_object(&self) -> Option<usize> {
        self.hovered_object
    }

    /// Whether a gizmo drag transaction is active.
    #[must_use]
    pub fn viewport_drag_active(&self) -> bool {
        self.viewport_drag.is_some()
    }

    /// Active gizmo drag handle (tool, axis, object index), if any.
    #[must_use]
    pub fn active_viewport_drag(&self) -> Option<(ViewportTool, GizmoAxis, usize)> {
        self.viewport_drag
            .as_ref()
            .map(|drag| (drag.tool, drag.axis, drag.object_index))
    }

    /// Whether the Outliner should reveal the selection on the next draw.
    pub fn take_reveal_selection(&mut self) -> bool {
        std::mem::take(&mut self.reveal_selection)
    }

    /// Screen-space gizmo frame of the selected scene object, if any.
    #[must_use]
    pub fn selected_gizmo_frame(&self, rect: Rect) -> Option<GizmoFrame> {
        if !self.scene_preview_visible() || self.viewport_tool == ViewportTool::Select {
            return None;
        }
        let index = self.selected_location_index()?;
        let scene = self.location.scene()?;
        let object = scene.objects.get(index)?;
        if self.outliner_hidden.contains(&object.id) {
            return None;
        }
        let projector = ViewProjector::new(rect, &self.viewport)?;
        viewport::build_gizmo_frame(
            &projector,
            &object.transform,
            self.transform_space,
            self.viewport_tool,
        )
    }

    /// Pick the nearest visible scene object under `cursor`, if any.
    pub fn pick_object_at(&mut self, rect: Rect, cursor: Vec2) -> Option<usize> {
        if !self.scene_preview_visible() || !cursor.is_finite() || !rect.contains(cursor) {
            return None;
        }
        let Self {
            location,
            object_bounds_cache,
            outliner_hidden,
            viewport,
            ..
        } = self;
        let scene = location.scene()?;
        let projector = ViewProjector::new(rect, viewport)?;
        let ray = projector.ray(cursor)?;
        let mut bounds = Vec::with_capacity(scene.objects.len());
        for object in &scene.objects {
            if outliner_hidden.contains(&object.id) {
                bounds.push(None);
            } else {
                bounds.push(viewport::object_world_bounds(object_bounds_cache, object));
            }
        }
        let (index, _) = viewport::pick_nearest_bounds(&ray, &bounds)?;
        Some(index)
    }

    /// Update hover highlight for the current cursor position without logging.
    pub fn update_viewport_hover(&mut self, rect: Option<Rect>, cursor: Vec2) {
        if self.viewport_drag.is_some() {
            self.hover_query = None;
            return;
        }
        let Some(rect) = rect else {
            self.hovered_object = None;
            self.hover_query = None;
            return;
        };
        if !cursor.is_finite() || !rect.contains(cursor) || !self.scene_preview_visible() {
            self.hovered_object = None;
            self.hover_query = None;
            return;
        }
        let key = (self.location.revision, rect, cursor);
        if self.hover_query == Some(key) {
            return;
        }
        self.hover_query = Some(key);
        self.hovered_object = self.pick_object_at(rect, cursor);
    }

    /// Handle an LMB press inside the viewport content rectangle.
    ///
    /// Returns `true` when the scene consumed the press (gizmo drag started or
    /// selection changed/cleared); empty clicks clear the selection.
    pub fn viewport_pointer_press(&mut self, rect: Rect, cursor: Vec2) -> bool {
        if !cursor.is_finite() || !rect.contains(cursor) || !self.scene_preview_visible() {
            return false;
        }
        if let Some(frame) = self.selected_gizmo_frame(rect) {
            if let Some(axis) = viewport::hit_test_gizmo(&frame, self.viewport_tool, cursor) {
                if let Some(index) = self.selected_location_index() {
                    let object = self
                        .location
                        .scene()
                        .and_then(|scene| scene.objects.get(index))
                        .map(|object| (object.id.clone(), object.transform, object.params.scale));
                    if let Some((object_id, start_transform, start_scale)) = object {
                        if self.session.is_some() && self.session_begin_lease(&object_id).is_err() {
                            return true;
                        }
                        let camera_forward = ViewProjector::new(rect, &self.viewport)
                            .map_or([0.0, 0.0, -1.0], |projector| projector.forward);
                        let before = self.location_snapshot();
                        self.viewport_drag = Some(ViewportTransformDrag {
                            tool: self.viewport_tool,
                            axis,
                            object_index: index,
                            space: self.transform_space,
                            start_cursor: cursor,
                            start_transform,
                            start_scale,
                            frame,
                            camera_forward,
                            before,
                        });
                        self.hovered_object = Some(index);
                        self.hover_query = None;
                        self.status = self.lang.s().viewport_drag_hint.to_string();
                        return true;
                    }
                }
            }
        }
        if let Some(index) = self.pick_object_at(rect, cursor) {
            let target = SceneSelection::LocationObject(index);
            let changed = self.selection != target || self.location.selected != index;
            self.hovered_object = Some(index);
            if changed {
                self.select_scene_selection(target);
                let id = self
                    .location
                    .scene()
                    .and_then(|scene| scene.objects.get(index))
                    .map_or_else(String::new, |object| object.id.clone());
                let text = lang::msg_outliner_selected(self.lang, &id);
                self.log_info(&text);
                self.status = text;
                self.reveal_selection = true;
            }
        } else {
            if self.selection != SceneSelection::None {
                self.selection = SceneSelection::None;
                self.workspace_selections[self.workspace.index()] = SceneSelection::None;
                let text = lang::msg_pick_cleared(self.lang);
                self.log_info(&text);
                self.status = text;
            }
            self.hovered_object = None;
        }
        self.hover_query = Some((self.location.revision, rect, cursor));
        true
    }

    /// Update the active gizmo drag from cursor movement (live preview, no
    /// history entries or preview uploads until release).
    pub fn viewport_pointer_move(&mut self, cursor: Vec2, snap_hold: bool) {
        if !cursor.is_finite() {
            return;
        }
        let Some(drag) = self.viewport_drag.as_ref() else {
            return;
        };
        let tool = drag.tool;
        let axis = drag.axis;
        let start_cursor = drag.start_cursor;
        let start_transform = drag.start_transform;
        let start_scale = drag.start_scale;
        let space = drag.space;
        let frame = drag.frame.clone();
        let camera_forward = drag.camera_forward;
        let object_index = drag.object_index;
        let snap = self.snap_enabled || snap_hold;
        let snap_step = if snap && self.snap_step.is_finite() && self.snap_step > 0.0 {
            Some(self.snap_step)
        } else {
            None
        };
        let axis_world = frame.axes_world[axis.index()];
        let Ok(start_pos) = start_transform.apply_point([0.0, 0.0, 0.0]) else {
            return;
        };
        let cursor_delta = cursor - start_cursor;
        let mut next_transform: Option<Motor> = None;
        let mut next_scale: Option<f32> = None;
        match tool {
            ViewportTool::Select => return,
            ViewportTool::Move => {
                if let Some((screen_axis, screen_length)) = frame.axis_screen(axis) {
                    if screen_length.is_finite() && screen_length > 1.0e-4 {
                        let world_per_pixel = frame.axis_length_world / screen_length;
                        let world_axis_index = if space == TransformSpace::World {
                            Some(axis.index())
                        } else {
                            None
                        };
                        next_transform = viewport::drag_move_transform(
                            &start_transform,
                            start_pos,
                            axis_world,
                            world_axis_index,
                            screen_axis,
                            world_per_pixel,
                            cursor_delta,
                            snap_step,
                        );
                    }
                }
            }
            ViewportTool::Rotate => {
                let snap_angle = snap.then(|| viewport::ANGLE_SNAP_DEG.to_radians());
                let angle = viewport::drag_rotate_angle(
                    frame.origin,
                    start_cursor,
                    cursor,
                    axis_world,
                    camera_forward,
                    snap_angle,
                );
                next_transform =
                    viewport::rotate_about_pivot(&start_transform, start_pos, axis_world, angle);
            }
            ViewportTool::Scale => {
                let scale_snap = snap.then_some(viewport::SCALE_SNAP_STEP);
                next_scale = Some(viewport::drag_uniform_scale(
                    start_scale,
                    cursor_delta,
                    scale_snap,
                ));
            }
        }
        let Some(scene) = self.location.scene.as_mut() else {
            return;
        };
        let Some(object) = scene.objects.get_mut(object_index) else {
            return;
        };
        match tool {
            ViewportTool::Move | ViewportTool::Rotate => {
                if let Some(transform) = next_transform {
                    let finite = transform
                        .coefficients()
                        .iter()
                        .all(|value| value.is_finite())
                        && transform.apply_point([0.0, 0.0, 0.0]).is_ok();
                    if finite {
                        object.transform = transform;
                        if object.validate().is_err() {
                            object.transform = start_transform;
                        }
                    }
                }
            }
            ViewportTool::Scale => {
                if let Some(scale) = next_scale {
                    let mut params = object.params.clone();
                    params.scale = scale;
                    if params.validate().is_ok() {
                        object.params.scale = scale;
                    }
                }
            }
            ViewportTool::Select => {}
        }
        self.session_send_drag_preview();
    }

    /// Finish the active gizmo drag, committing a single history entry when
    /// the object actually changed. Returns `true` when an edit was committed.
    pub fn viewport_pointer_release(&mut self, cursor: Vec2, snap_hold: bool) -> bool {
        if self.viewport_drag.is_none() {
            return false;
        }
        self.viewport_pointer_move(cursor, snap_hold);
        let Some(drag) = self.viewport_drag.take() else {
            return false;
        };
        let current = self
            .location
            .scene()
            .and_then(|scene| scene.objects.get(drag.object_index))
            .map(|object| (object.id.clone(), object.transform, object.params.scale));
        let Some((object_id, current_transform, current_scale)) = current else {
            self.hover_query = None;
            let now_ms = self.session_clock_ms;
            if let Some(session) = self.session.as_mut() {
                session.cancel_active_lease(now_ms);
            }
            return false;
        };
        let changed = (current_scale - drag.start_scale).abs() > 1.0e-6
            || !current_transform.approx_eq(&drag.start_transform, 1.0e-5);
        if !changed {
            if let Some(object) = self
                .location
                .scene
                .as_mut()
                .and_then(|scene| scene.objects.get_mut(drag.object_index))
            {
                object.transform = drag.start_transform;
                object.params.scale = drag.start_scale;
            }
            let now_ms = self.session_clock_ms;
            if let Some(session) = self.session.as_mut() {
                session.release_local_lease(&object_id, now_ms);
            }
            self.hover_query = None;
            self.status = self.lang.s().status_ready.to_string();
            return false;
        }
        if self.session.is_some() {
            let before_scene = drag.before.scene.clone();
            let op = LocationOp::SetTransform {
                object_id: object_id.clone(),
                transform: current_transform,
                scale: current_scale,
            };
            let Some(before_scene) = before_scene else {
                self.rebuild_session_display(None);
                return false;
            };
            if self
                .session_commit_local_op(op, &before_scene, true)
                .is_err()
            {
                self.rebuild_session_display(None);
                return false;
            }
            self.location.revision = self.location.revision.wrapping_add(1).max(1);
            let after = EditorSnapshot::Location(self.location_snapshot());
            let committed = self.record_edit_or_log(
                EditorEditKind::LocationTransform,
                EditorSnapshot::Location(drag.before),
                after,
            );
            self.hover_query = None;
            if committed {
                self.dirty = true;
                let text = lang::msg_object_transformed(self.lang, &object_id);
                self.log_info(&text);
                self.status = text;
            }
            return committed;
        }
        self.location.revision = self.location.revision.wrapping_add(1).max(1);
        let after = EditorSnapshot::Location(self.location_snapshot());
        let committed = self.record_edit_or_log(
            EditorEditKind::LocationTransform,
            EditorSnapshot::Location(drag.before),
            after,
        );
        self.hover_query = None;
        if committed {
            self.dirty = true;
            let text = lang::msg_object_transformed(self.lang, &object_id);
            self.log_info(&text);
            self.status = text;
        }
        committed
    }

    fn restore_drag_state(&mut self, drag: &ViewportTransformDrag) {
        if let Some(object) = self
            .location
            .scene
            .as_mut()
            .and_then(|scene| scene.objects.get_mut(drag.object_index))
        {
            object.transform = drag.start_transform;
            object.params.scale = drag.start_scale;
        }
    }

    fn discard_viewport_drag(&mut self) {
        let object_id = self.viewport_drag.as_ref().and_then(|drag| {
            self.location
                .scene()
                .and_then(|scene| scene.objects.get(drag.object_index))
                .map(|object| object.id.clone())
        });
        if self.viewport_drag.is_some() {
            let now_ms = self.session_clock_ms;
            if let Some(session) = self.session.as_mut() {
                if let Some(object_id) = object_id {
                    session.release_local_lease(&object_id, now_ms);
                }
            }
        }
        if let Some(drag) = self.viewport_drag.take() {
            self.restore_drag_state(&drag);
        }
        self.hover_query = None;
    }

    /// Cancel the active gizmo drag (Esc) restoring the original transform/scale
    /// without recording history or uploading a preview revision.
    pub fn cancel_viewport_drag(&mut self) -> bool {
        let object_id = self.viewport_drag.as_ref().and_then(|drag| {
            self.location
                .scene()
                .and_then(|scene| scene.objects.get(drag.object_index))
                .map(|object| object.id.clone())
        });
        let Some(drag) = self.viewport_drag.take() else {
            return false;
        };
        self.restore_drag_state(&drag);
        let now_ms = self.session_clock_ms;
        if let Some(session) = self.session.as_mut() {
            if let Some(object_id) = object_id {
                session.release_local_lease(&object_id, now_ms);
            }
        }
        self.hover_query = None;
        let text = lang::msg_viewport_drag_cancelled(self.lang);
        self.log_info(&text);
        self.status = text;
        true
    }

    /// Focus the camera on the selected object's world bounds (F key).
    pub fn focus_selected(&mut self) {
        let lang = self.lang;
        if let Some(index) = self.selected_location_index() {
            if let Some(bounds) = self.object_world_bounds_by_index(index) {
                let center = bounds.center();
                let half = bounds.half_extents();
                let radius = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2])
                    .sqrt()
                    .max(0.5);
                let tangent = (viewport::VIEWPORT_FOV_Y * 0.5).tan().max(0.05);
                let distance = (radius / tangent * 1.4).clamp(1.5, 30.0);
                if center.iter().all(|value| value.is_finite()) && distance.is_finite() {
                    self.viewport.target = center;
                    self.viewport.distance = distance;
                }
                let label = self
                    .selection_title(lang)
                    .unwrap_or_else(|| lang.s().viewport_no_selection.to_string());
                let text = lang::msg_viewport_focus(lang, &label);
                self.log_info(&text);
                self.status = text;
                return;
            }
        }
        if self.selection == SceneSelection::SandboxObject {
            self.viewport.target = [0.0, 0.85, 0.0];
            self.viewport.distance = 5.6;
            let label = self
                .selection_title(lang)
                .unwrap_or_else(|| lang.s().viewport_no_selection.to_string());
            let text = lang::msg_viewport_focus(lang, &label);
            self.log_info(&text);
            self.status = text;
            return;
        }
        let text = lang::msg_viewport_focus_none(lang);
        self.log_warn(&text);
        self.status = text;
    }

    /// Reset the camera (Home / Reset button), framing the editable scene when
    /// it is visible.
    pub fn reset_viewport_camera(&mut self) {
        self.viewport.reset_camera();
        if self.scene_preview_visible() {
            self.viewport.yaw = 0.72;
            self.viewport.pitch = 0.40;
            self.viewport.distance = 18.5;
            self.viewport.target = [0.0, 1.3, 0.0];
        }
        let text = lang::msg_viewport_camera_reset(self.lang);
        self.log_info(&text);
        self.status = text;
    }

    fn apply_selected_object_transform<F>(&mut self, build: F) -> Result<(), String>
    where
        F: FnOnce(&threetone::native_scene::NativeObject) -> Result<(Motor, f32), String>,
    {
        let lang = self.lang;
        let Some(index) = self.selected_location_index() else {
            return Err(lang::msg_no_object_selected(lang));
        };
        let before = EditorSnapshot::Location(self.location_snapshot());
        let object_id = self
            .location
            .scene()
            .and_then(|scene| scene.objects.get(index))
            .map(|object| object.id.clone())
            .ok_or_else(|| lang::msg_no_object_selected(lang))?;
        let (new_transform, new_scale) = {
            let scene = self
                .location
                .scene()
                .ok_or_else(|| lang.s().location_no_scene.to_string())?;
            let object = scene
                .objects
                .get(index)
                .ok_or_else(|| lang::msg_no_object_selected(lang))?;
            build(object)?
        };
        if !new_scale.is_finite() {
            return Err(lang::msg_value_non_finite(lang));
        }
        if !(MIN_PARAMS_SCALE..=MAX_PARAMS_SCALE).contains(&new_scale) {
            return Err(lang::msg_scale_range(
                lang,
                MIN_PARAMS_SCALE,
                MAX_PARAMS_SCALE,
                new_scale,
            ));
        }
        if new_transform
            .coefficients()
            .iter()
            .any(|value| !value.is_finite())
            || new_transform.apply_point([0.0, 0.0, 0.0]).is_err()
        {
            return Err(lang::msg_transform_invalid(lang));
        }
        let before_scene = self.location.scene.clone();
        let has_session = self.session.is_some();
        if has_session {
            self.session_begin_lease(&object_id)?;
        }
        let (old_transform, old_params, changed) = {
            let scene = self
                .location
                .scene
                .as_mut()
                .ok_or_else(|| lang.s().location_no_scene.to_string())?;
            let object = scene
                .objects
                .get_mut(index)
                .ok_or_else(|| lang::msg_no_object_selected(lang))?;
            let old_transform = object.transform;
            let old_params = object.params.clone();
            let changed = (object.params.scale - new_scale).abs() > 1.0e-6
                || !object.transform.approx_eq(&new_transform, 1.0e-6);
            if changed {
                object.transform = new_transform;
                object.params.scale = new_scale;
            }
            (old_transform, old_params, changed)
        };
        if !changed {
            if has_session {
                let now_ms = self.session_clock_ms;
                if let Some(session) = self.session.as_mut() {
                    session.release_local_lease(&object_id, now_ms);
                }
            }
            return Ok(());
        }
        let invalid = {
            let scene = self
                .location
                .scene()
                .ok_or_else(|| lang.s().location_no_scene.to_string())?;
            scene
                .objects
                .get(index)
                .and_then(|object| object.validate().err())
                .or_else(|| scene.validate().err())
        };
        if let Some(error) = invalid {
            if let Some(object) = self
                .location
                .scene
                .as_mut()
                .and_then(|scene| scene.objects.get_mut(index))
            {
                object.transform = old_transform;
                object.params = old_params;
            }
            if has_session {
                let now_ms = self.session_clock_ms;
                if let Some(session) = self.session.as_mut() {
                    session.release_local_lease(&object_id, now_ms);
                }
            }
            return Err(format!("{}: {error}", lang::msg_transform_invalid(lang)));
        }
        if has_session {
            let Some(before_scene) = before_scene else {
                self.rebuild_session_display(None);
                return Err(lang.s().location_no_scene.to_string());
            };
            let op = LocationOp::SetTransform {
                object_id: object_id.clone(),
                transform: new_transform,
                scale: new_scale,
            };
            if let Err(error) = self.session_commit_local_op(op, &before_scene, true) {
                self.rebuild_session_display(None);
                return Err(error);
            }
        }
        self.location.revision = self.location.revision.wrapping_add(1).max(1);
        let after = EditorSnapshot::Location(self.location_snapshot());
        if !self.record_edit_or_log(EditorEditKind::LocationTransform, before, after) {
            return Err(lang.s().err_history_operation.to_string());
        }
        self.dirty = true;
        self.hover_query = None;
        let text = lang::msg_object_transformed(lang, &object_id);
        self.log_info(&text);
        self.status = text;
        Ok(())
    }

    /// Set one position component of the selected scene object (world space).
    pub fn set_selected_object_position(&mut self, axis: usize, value: f32) -> Result<(), String> {
        let lang = self.lang;
        if axis >= 3 {
            return Err(lang::msg_transform_invalid(lang));
        }
        if !value.is_finite() {
            let text = lang::msg_value_non_finite(lang);
            self.log_error(&text);
            self.status.clone_from(&text);
            return Err(text);
        }
        let result = self.apply_selected_object_transform(|object| {
            let position = object
                .transform
                .apply_point([0.0, 0.0, 0.0])
                .map_err(|_| lang::msg_transform_invalid(lang))?;
            let quaternion = object
                .transform
                .to_quaternion()
                .map_err(|_| lang::msg_transform_invalid(lang))?;
            let mut next_position = position;
            next_position[axis] = value;
            let rotation = Motor::from_quaternion(quaternion)
                .map_err(|_| lang::msg_transform_invalid(lang))?;
            let translation =
                Motor::translation(next_position[0], next_position[1], next_position[2])
                    .map_err(|_| lang::msg_transform_invalid(lang))?;
            let transform = translation
                .compose(&rotation)
                .map_err(|_| lang::msg_transform_invalid(lang))?;
            Ok((transform, object.params.scale))
        });
        if let Err(error) = &result {
            self.log_error(error);
            self.status.clone_from(error);
        }
        result
    }

    /// Step one position component of the selected scene object by `delta`.
    pub fn nudge_selected_object_position(
        &mut self,
        axis: usize,
        delta: f32,
    ) -> Result<(), String> {
        let lang = self.lang;
        if axis >= 3 || !delta.is_finite() {
            return Err(lang::msg_value_non_finite(lang));
        }
        let Some(index) = self.selected_location_index() else {
            return Err(lang::msg_no_object_selected(lang));
        };
        let Some(transform) = self.location_object_transform(index) else {
            return Err(lang::msg_transform_invalid(lang));
        };
        let value = transform.position[axis] + delta;
        if !value.is_finite() {
            let text = lang::msg_value_non_finite(lang);
            self.log_error(&text);
            self.status.clone_from(&text);
            return Err(text);
        }
        self.set_selected_object_position(axis, value)
    }

    /// Set one Euler rotation component (degrees, X/Y/Z) of the selected object.
    pub fn set_selected_object_rotation_component(
        &mut self,
        axis: usize,
        value_deg: f32,
    ) -> Result<(), String> {
        let lang = self.lang;
        if axis >= 3 {
            return Err(lang::msg_transform_invalid(lang));
        }
        if !value_deg.is_finite() {
            let text = lang::msg_value_non_finite(lang);
            self.log_error(&text);
            self.status.clone_from(&text);
            return Err(text);
        }
        let result = self.apply_selected_object_transform(|object| {
            let position = object
                .transform
                .apply_point([0.0, 0.0, 0.0])
                .map_err(|_| lang::msg_transform_invalid(lang))?;
            let quaternion = object
                .transform
                .to_quaternion()
                .map_err(|_| lang::msg_transform_invalid(lang))?;
            let mut euler = quaternion_euler_degrees(quaternion);
            euler[axis] = value_deg;
            let next_quaternion = quaternion_from_euler_degrees(euler)
                .ok_or_else(|| lang::msg_transform_invalid(lang))?;
            let rotation = Motor::from_quaternion(next_quaternion)
                .map_err(|_| lang::msg_transform_invalid(lang))?;
            let translation = Motor::translation(position[0], position[1], position[2])
                .map_err(|_| lang::msg_transform_invalid(lang))?;
            let transform = translation
                .compose(&rotation)
                .map_err(|_| lang::msg_transform_invalid(lang))?;
            Ok((transform, object.params.scale))
        });
        if let Err(error) = &result {
            self.log_error(error);
            self.status.clone_from(error);
        }
        result
    }

    /// Step one Euler rotation component (degrees) of the selected object.
    pub fn nudge_selected_object_rotation(
        &mut self,
        axis: usize,
        delta_deg: f32,
    ) -> Result<(), String> {
        let lang = self.lang;
        if axis >= 3 || !delta_deg.is_finite() {
            return Err(lang::msg_value_non_finite(lang));
        }
        let Some(index) = self.selected_location_index() else {
            return Err(lang::msg_no_object_selected(lang));
        };
        let Some(transform) = self.location_object_transform(index) else {
            return Err(lang::msg_transform_invalid(lang));
        };
        let value = wrap_degrees(transform.rotation_deg[axis] + delta_deg);
        self.set_selected_object_rotation_component(axis, value)
    }

    /// Set the uniform `KitParams.scale` of the selected object.
    pub fn set_selected_object_scale(&mut self, value: f32) -> Result<(), String> {
        let lang = self.lang;
        if !value.is_finite() {
            let text = lang::msg_value_non_finite(lang);
            self.log_error(&text);
            self.status.clone_from(&text);
            return Err(text);
        }
        if !(MIN_PARAMS_SCALE..=MAX_PARAMS_SCALE).contains(&value) {
            let text = lang::msg_scale_range(lang, MIN_PARAMS_SCALE, MAX_PARAMS_SCALE, value);
            self.log_error(&text);
            self.status.clone_from(&text);
            return Err(text);
        }
        let result = self.apply_selected_object_transform(|object| Ok((object.transform, value)));
        if let Err(error) = &result {
            self.log_error(error);
            self.status.clone_from(error);
        }
        result
    }

    /// Step the uniform scale of the selected object, clamped to kit limits.
    pub fn nudge_selected_object_scale(&mut self, delta: f32) -> Result<(), String> {
        let lang = self.lang;
        if !delta.is_finite() {
            return Err(lang::msg_value_non_finite(lang));
        }
        let Some(index) = self.selected_location_index() else {
            return Err(lang::msg_no_object_selected(lang));
        };
        let Some(object) = self
            .location
            .scene()
            .and_then(|scene| scene.objects.get(index))
        else {
            return Err(lang::msg_transform_invalid(lang));
        };
        let value = ((object.params.scale + delta).clamp(MIN_PARAMS_SCALE, MAX_PARAMS_SCALE)
            * 1000.0)
            .round()
            / 1000.0;
        self.set_selected_object_scale(value)
    }

    /// Run the global search palette query across workspaces, commands,
    /// panels, content, graph nodes, scene objects and skeleton joints.
    #[must_use]
    pub fn global_search_results(&self, lang: Lang) -> Vec<GlobalSearchResult> {
        let s = lang.s();
        let query = self.global_search.as_str();
        let mut results: Vec<GlobalSearchResult> = Vec::new();
        for workspace in Workspace::ALL {
            let label = workspace.label(lang).to_string();
            let detail = format!(
                "{} · {} · {}",
                s.search_category_workspace,
                workspace.id(),
                workspace.document_kind().id()
            );
            push_search_result(
                &mut results,
                query,
                s.search_category_workspace,
                label,
                detail,
                SearchAction::SwitchWorkspace(workspace),
            );
        }
        let commands: [(EditorCommand, &'static str); 11] = [
            (EditorCommand::New, s.cmd_new),
            (EditorCommand::Open, s.cmd_open),
            (EditorCommand::Save, s.cmd_save),
            (EditorCommand::SaveAs, s.cmd_save_as),
            (EditorCommand::Projects, s.cmd_projects),
            (EditorCommand::Validate, s.cmd_validate),
            (
                EditorCommand::RunStop,
                if self.viewport.running {
                    s.cmd_stop
                } else {
                    s.cmd_run
                },
            ),
            (
                EditorCommand::Pause,
                if self.viewport.paused {
                    s.cmd_resume
                } else {
                    s.cmd_pause
                },
            ),
            (EditorCommand::Step, s.cmd_step),
            (EditorCommand::Theme, s.cmd_theme),
            (EditorCommand::Quit, s.cmd_quit),
        ];
        for (command, label) in commands {
            push_search_result(
                &mut results,
                query,
                s.search_category_command,
                label.to_string(),
                format!("{} · {:?}", s.search_category_command, command),
                SearchAction::Command(command),
            );
        }
        for panel in Panel::ALL {
            let label = panel.title(lang).to_string();
            push_search_result(
                &mut results,
                query,
                s.search_category_panel,
                label,
                format!("{} · {}", s.search_category_panel, panel.id().get()),
                SearchAction::FocusPanel(panel),
            );
        }
        for (index, item) in self.content.items.iter().enumerate() {
            let detail = format!(
                "{} · {}",
                s.search_category_content,
                item.kind.display_name(lang)
            );
            push_search_result(
                &mut results,
                query,
                s.search_category_content,
                item.name.clone(),
                detail,
                SearchAction::SelectContent(index),
            );
        }
        for (id, data) in &self.node_data {
            let label = format!("#{} {}", id.get(), data.kind.title(lang));
            let detail = format!("{} · {}", s.search_category_node, data.kind.core_name());
            push_search_result(
                &mut results,
                query,
                s.search_category_node,
                label,
                detail,
                SearchAction::SelectGraphNode(*id),
            );
        }
        let object_label = format!(
            "{}: {}",
            s.outliner_object,
            self.viewport.mesh_shape.display_name(lang)
        );
        push_search_result(
            &mut results,
            query,
            s.search_category_scene,
            object_label,
            s.search_category_scene.to_string(),
            SearchAction::SelectSandbox(SceneSelection::SandboxObject),
        );
        push_search_result(
            &mut results,
            query,
            s.search_category_scene,
            s.outliner_camera.to_string(),
            s.search_category_scene.to_string(),
            SearchAction::SelectSandbox(SceneSelection::SandboxCamera),
        );
        push_search_result(
            &mut results,
            query,
            s.search_category_scene,
            s.outliner_light.to_string(),
            s.search_category_scene.to_string(),
            SearchAction::SelectSandbox(SceneSelection::SandboxLight),
        );
        if let Some(scene) = self.location.scene() {
            for (index, object) in scene.objects.iter().enumerate() {
                let module = Self::module_display(object.module, lang);
                let layer = Self::layer_display(object.layer, lang);
                let material = object
                    .material
                    .map_or("-", threetone::environment_kit::KitMaterial::id);
                let detail = format!(
                    "{} · {module} · {layer} · {material}",
                    s.search_category_scene
                );
                push_search_result(
                    &mut results,
                    query,
                    s.search_category_scene,
                    object.id.clone(),
                    detail,
                    SearchAction::SelectLocationObject(index),
                );
            }
        }
        for index in 0..self.rigging.skeleton.len() {
            let Some(joint) = self.rigging.skeleton.joint(index) else {
                continue;
            };
            let label = format!("#{index} {}", joint.name);
            let detail = format!("{} · {}", s.search_category_joint, joint.name);
            push_search_result(
                &mut results,
                query,
                s.search_category_joint,
                label,
                detail,
                SearchAction::SelectSkeletonJoint(index),
            );
        }
        results
    }

    /// Execute a global search result action, switching workspace context as needed.
    pub fn activate_search_action(&mut self, action: SearchAction) -> bool {
        match action {
            SearchAction::SwitchWorkspace(workspace) => {
                if self.workspace == workspace {
                    return true;
                }
                self.switch_workspace(workspace)
            }
            SearchAction::Command(command) => {
                self.execute_command(command);
                true
            }
            SearchAction::FocusPanel(panel) => {
                self.focus_panel(panel);
                true
            }
            SearchAction::SelectSandbox(selection) => {
                if self.workspace != Workspace::World {
                    self.switch_workspace(Workspace::World);
                }
                self.select_scene_selection(selection)
            }
            SearchAction::SelectLocationObject(index) => {
                if self.workspace != Workspace::Location {
                    self.switch_workspace(Workspace::Location);
                }
                self.select_scene_selection(SceneSelection::LocationObject(index))
            }
            SearchAction::SelectGraphNode(id) => {
                if self.workspace != Workspace::Nodes {
                    self.switch_workspace(Workspace::Nodes);
                }
                self.graph.select_only_node(id).is_ok()
            }
            SearchAction::SelectContent(index) => {
                if self.workspace != Workspace::Assets {
                    self.switch_workspace(Workspace::Assets);
                }
                if index < self.content.items.len() {
                    self.select_content(Some(index));
                    true
                } else {
                    false
                }
            }
            SearchAction::SelectSkeletonJoint(index) => {
                if self.workspace != Workspace::Rigging {
                    self.switch_workspace(Workspace::Rigging);
                }
                self.rigging_select_joint(Some(index)).is_ok()
            }
        }
    }

    /// Switch the UI locale, refreshing dynamic labels and logging the change.
    pub fn set_language(&mut self, lang: Lang) {
        if self.lang == lang {
            return;
        }
        let old = self.lang;
        self.lang = lang;
        let s_old = old.s();
        let s_new = lang.s();
        let old_summary = self.viewport.applied.summary.clone();
        if let Some(report) = self.last_result.as_mut() {
            if report.title == s_old.report_auto {
                report.title = s_new.report_auto.to_string();
            } else if report.title == s_old.report_validate {
                report.title = s_new.report_validate.to_string();
            } else if report.title == s_old.report_run {
                report.title = s_new.report_run.to_string();
            }
        }
        if self.viewport.applied.summary == s_old.default_summary {
            self.viewport.applied.summary = s_new.default_summary.to_string();
        } else if let Ok(outcome) = self.evaluate_graph() {
            if self.apply_outcome(&outcome).is_ok() {
                if let Some(report) = self.last_result.as_mut() {
                    if report.detail == old_summary {
                        report.detail = outcome.summary;
                    }
                }
            }
        }
        if self.content_dir_display == s_old.content_dir_none {
            self.content_dir_display = s_new.content_dir_none.to_string();
        }
        self.content.set_lang(lang);
        self.status = s_new.status_ready.to_string();
        self.log_info(lang::msg_language_notice(lang));
    }

    /// Toggle between Russian and English UI locales.
    pub fn toggle_language(&mut self) {
        self.set_language(self.lang.toggled());
    }

    /// Push an informational console message.
    pub fn log_info(&mut self, text: impl AsRef<str>) {
        self.console
            .push(LogLevel::Info, self.frame, self.sim_time, text);
    }

    /// Push a warning console message.
    pub fn log_warn(&mut self, text: impl AsRef<str>) {
        self.console
            .push(LogLevel::Warn, self.frame, self.sim_time, text);
    }

    /// Push an error console message.
    pub fn log_error(&mut self, text: impl AsRef<str>) {
        self.console
            .push(LogLevel::Error, self.frame, self.sim_time, text);
    }

    /// Advance frame counters and viewport animation by `dt` seconds.
    pub fn begin_frame(&mut self, dt: f32) {
        self.begin_frame_with_now(dt, None);
    }

    /// Frame advance with an optional external monotonic session clock.
    ///
    /// When `now_ms` is supplied (real editor loop elapsed time) the session
    /// clock is set monotonically to that value; otherwise it advances by the
    /// clamped frame delta, which keeps headless tests deterministic.
    pub fn begin_frame_with_now(&mut self, dt: f32, now_ms: Option<u64>) {
        self.frame = self.frame.saturating_add(1);
        let step = if dt.is_finite() && dt > 0.0 {
            dt.min(0.25)
        } else {
            0.0
        };
        self.sim_time += step;
        self.viewport.advance(step);
        if let Some(now) = now_ms {
            if now > self.session_clock_ms {
                self.session_clock_ms = now;
            }
            self.session_clock_accum_ms = 0.0;
        } else {
            self.session_clock_accum_ms += f64::from(step) * 1000.0;
            let whole = self.session_clock_accum_ms.floor();
            if whole >= 1.0 {
                let delta = whole as u64;
                self.session_clock_ms = self.session_clock_ms.saturating_add(delta);
                self.session_clock_accum_ms -= whole;
            }
        }
        self.poll_session_now();
    }

    // -- LAN location session (T-288) ---------------------------------------

    /// Sets the monotonic session clock to at least `now_ms`.
    #[cfg(test)]
    fn set_session_clock_ms(&mut self, now_ms: u64) {
        if now_ms > self.session_clock_ms {
            self.session_clock_ms = now_ms;
            self.session_clock_accum_ms = 0.0;
        }
    }

    /// Sets the session clock and polls the active session deterministically.
    #[cfg(test)]
    pub fn poll_session_at(&mut self, now_ms: u64) {
        self.set_session_clock_ms(now_ms);
        self.poll_session_now();
    }

    fn poll_session_now(&mut self) {
        let now_ms = self.session_clock_ms;
        let _ = self.session_panel.poll(now_ms);
        if self.session.is_none() {
            return;
        }
        let poll = match self.session.as_mut() {
            Some(session) => match session.poll(now_ms) {
                Ok(result) => result,
                Err(error) => {
                    let lang = self.lang;
                    let text = error.localized(lang);
                    self.log_error(lang::msg_with_error(
                        lang,
                        lang.s().err_session_action,
                        &text,
                    ));
                    return;
                }
            },
            None => return,
        };
        let session::SessionPoll {
            notices,
            scene_sync,
            display_dirty,
            autosave_due,
        } = poll;
        if let Some(reason) = scene_sync {
            self.rebuild_session_display(Some(reason));
        } else if display_dirty {
            self.rebuild_session_display(None);
        }
        if let Some(revision) = autosave_due {
            self.run_session_autosave(revision, now_ms);
        }
        for notice in notices {
            self.handle_session_notice(notice, now_ms);
        }
        let desired = self.desired_session_presence();
        if let Some(session) = self.session.as_mut() {
            session.update_presence(desired, now_ms);
        }
    }

    /// Starts a UDP session host on `0.0.0.0:<port>` with the default name.
    pub fn start_host_session(&mut self, port: u16) -> Result<(), String> {
        self.start_host_session_named(port, None)
    }

    /// Starts a UDP session host with an optional participant name.
    pub fn start_host_session_named(
        &mut self,
        port: u16,
        name: Option<&str>,
    ) -> Result<(), String> {
        self.start_host_session_named_with_token(port, name, None)
    }

    /// Starts a UDP session host with an optional participant name and token.
    pub fn start_host_session_named_with_token(
        &mut self,
        port: u16,
        name: Option<&str>,
        token: Option<threetone::collab::SessionToken>,
    ) -> Result<(), String> {
        if self.session.is_some() {
            return Err(self.report_session_error(&SessionError::AlreadyInSession));
        }
        let lang = self.lang;
        let raw_name = name.map_or_else(
            || lang.s().session_default_host_name.to_string(),
            ToOwned::to_owned,
        );
        let name = match session::validate_session_name(&raw_name, lang) {
            Ok(name) => name,
            Err(error) => return Err(self.report_session_error(&error)),
        };
        let Some(scene) = self.location.scene.clone() else {
            return Err(self.report_session_error(&SessionError::NoScene));
        };
        let now_ms = self.session_clock_ms;
        let session = match token {
            Some(token) => {
                SessionState::start_host_udp_with_token(port, &name, scene, lang, Some(token))
            }
            None => SessionState::start_host_udp(port, &name, scene, lang),
        };
        let session = match session {
            Ok(session) => session,
            Err(error) => return Err(self.report_session_error(&error)),
        };
        self.install_session(session, true, now_ms);
        Ok(())
    }

    /// Starts an in-memory session host for deterministic headless tests.
    #[cfg(test)]
    pub fn start_host_session_with_network(
        &mut self,
        network: &InMemoryNetwork,
        endpoint_port: u16,
        name: &str,
    ) -> Result<(), String> {
        self.start_host_session_with_network_with_token(network, endpoint_port, name, None)
    }

    /// Starts an in-memory session host with an optional token for tests.
    #[cfg(test)]
    pub fn start_host_session_with_network_with_token(
        &mut self,
        network: &InMemoryNetwork,
        endpoint_port: u16,
        name: &str,
        token: Option<threetone::collab::SessionToken>,
    ) -> Result<(), String> {
        if self.session.is_some() {
            return Err(self.report_session_error(&SessionError::AlreadyInSession));
        }
        let lang = self.lang;
        let Some(scene) = self.location.scene.clone() else {
            return Err(self.report_session_error(&SessionError::NoScene));
        };
        let now_ms = self.session_clock_ms;
        let session = match SessionState::start_host_memory_with_token(
            network,
            endpoint_port,
            name,
            scene,
            lang,
            token,
        ) {
            Ok(session) => session,
            Err(error) => return Err(self.report_session_error(&error)),
        };
        self.install_session(session, true, now_ms);
        Ok(())
    }

    /// Joins a UDP host at `host` with an optional participant name.
    pub fn join_session(&mut self, host: SocketAddr, name: Option<&str>) -> Result<(), String> {
        self.join_session_with_token(host, name, None)
    }

    /// Joins a UDP host at `host` with an optional participant name and token.
    pub fn join_session_with_token(
        &mut self,
        host: SocketAddr,
        name: Option<&str>,
        token: Option<threetone::collab::SessionToken>,
    ) -> Result<(), String> {
        if self.session.is_some() {
            return Err(self.report_session_error(&SessionError::AlreadyInSession));
        }
        let lang = self.lang;
        let raw_name = name.map_or_else(
            || lang.s().session_default_client_name.to_string(),
            ToOwned::to_owned,
        );
        let name = match session::validate_session_name(&raw_name, lang) {
            Ok(name) => name,
            Err(error) => return Err(self.report_session_error(&error)),
        };
        let now_ms = self.session_clock_ms;
        let session = match token {
            Some(token) => SessionState::start_join_udp_with_token(host, &name, lang, Some(token)),
            None => SessionState::start_join_udp(host, &name, lang),
        };
        let session = match session {
            Ok(session) => session,
            Err(error) => return Err(self.report_session_error(&error)),
        };
        self.install_session(session, false, now_ms);
        Ok(())
    }

    /// Joins an in-memory host for deterministic headless tests.
    #[cfg(test)]
    pub fn join_session_with_network(
        &mut self,
        network: &InMemoryNetwork,
        host: SocketAddr,
        name: &str,
    ) -> Result<(), String> {
        self.join_session_with_network_with_token(network, host, name, None)
    }

    /// Joins an in-memory host with an optional token for tests.
    #[cfg(test)]
    pub fn join_session_with_network_with_token(
        &mut self,
        network: &InMemoryNetwork,
        host: SocketAddr,
        name: &str,
        token: Option<threetone::collab::SessionToken>,
    ) -> Result<(), String> {
        if self.session.is_some() {
            return Err(self.report_session_error(&SessionError::AlreadyInSession));
        }
        let lang = self.lang;
        let now_ms = self.session_clock_ms;
        let session =
            match SessionState::start_join_memory_with_token(network, host, name, lang, token) {
                Ok(session) => session,
                Err(error) => return Err(self.report_session_error(&error)),
            };
        self.install_session(session, false, now_ms);
        Ok(())
    }

    /// Applies parsed CLI session arguments (host/join/name/token).
    pub fn apply_session_args(&mut self, args: &SessionArgs) -> Result<(), String> {
        self.session_preferred_name.clone_from(&args.name);
        let launch = args.mode();
        let name = args.name.as_deref();
        let token = args.session_token;
        match launch {
            SessionLaunch::None => Ok(()),
            SessionLaunch::Host { port } => {
                self.start_host_session_named_with_token(port, name, token)
            }
            SessionLaunch::Join { host } => self.join_session_with_token(host, name, token),
        }
    }

    fn install_session(&mut self, session: SessionState, is_host: bool, now_ms: u64) {
        let lang = self.lang;
        let host_addr = session.host_addr();
        let port = session.port();
        let revision = session.revision();
        let lan = session.lan_hint_text(lang);
        let has_lan = !session.lan_ips().is_empty();
        let discovery_error = session.discovery_error().map(ToOwned::to_owned);
        let invite = session.invite_string();
        self.history.clear();
        self.viewport_drag = None;
        self.hover_query = None;
        self.hovered_object = None;
        self.session = Some(session);
        let desired = self.desired_session_presence();
        if let Some(session) = self.session.as_mut() {
            session.update_presence(desired, now_ms);
        }
        self.session_panel.invite.clone_from(&invite);
        if is_host {
            let text = lang::msg_session_host_started(lang, &lan, port, revision);
            self.log_info(&text);
            if let Some(invite) = invite.as_ref() {
                self.log_info(lang::msg_session_invite(lang, invite));
                self.session_panel.message = Some(lang::msg_session_invite(lang, invite));
                self.session_panel.message_is_error = false;
            }
            self.log_info(lang.s().session_firewall_hint);
            if !has_lan {
                self.log_warn(lang.s().session_lan_ip_unknown);
            }
            if let Some(detail) = discovery_error {
                self.log_warn(lang::msg_session_announce_failed(lang, &detail));
            }
            self.status = lang::msg_session_host_open(lang, &lan, port);
        } else {
            let host_text = host_addr.to_string();
            let text = lang::msg_session_guest_connecting(lang, &host_text);
            self.log_info(&text);
            if let Some(invite) = invite.as_ref() {
                let invite_text = lang::msg_session_invite(lang, invite);
                self.log_info(&invite_text);
                self.session_panel.message = Some(invite_text);
                self.session_panel.message_is_error = false;
            }
            self.status = text;
        }
    }

    /// Stops the active session (host notifies peers; guest sends Leave) and
    /// keeps the scene. Clears discovered hosts/selection and stops the
    /// discovery listener.
    pub fn stop_session(&mut self) {
        let Some(mut session) = self.session.take() else {
            return;
        };
        let lang = self.lang;
        let now_ms = self.session_clock_ms;
        let was_host = session.is_host();
        let peer_count = session.peer_count();
        let canonical = session.canonical_scene();
        let last_revision = session.last_saved_revision();
        let close_result = session.close(now_ms);
        let panel_open = self.session_panel.open;
        self.session_panel.reset();
        if panel_open {
            self.ensure_session_discovery_listener();
        }
        if let Some(scene) = canonical {
            let prev_id = self.selected_location_object_id();
            self.location.scene = Some(scene);
            self.location.revision = self.location.revision.wrapping_add(1).max(1);
            self.restore_selection_after_scene_replace(prev_id.as_deref(), false);
        }
        self.viewport_drag = None;
        self.hover_query = None;
        self.hovered_object = None;
        self.history.clear();
        if let Err(error) = close_result {
            let detail = error.localized(lang);
            let text = lang::msg_with_error(lang, lang.s().err_session_action, &detail);
            self.log_error(&text);
            self.status = text;
        } else {
            if was_host {
                if peer_count > 1 {
                    let notified = lang::msg_session_host_notified(lang);
                    self.log_info(&notified);
                }
            } else {
                let leave = lang::msg_session_leave_sent(lang);
                self.log_info(&leave);
            }
            let text = lang::msg_session_stopped(lang);
            self.log_info(&text);
            if last_revision.is_some() {
                let saved = lang::msg_session_saved_by_host(lang, last_revision.unwrap_or(0));
                self.log_info(&saved);
            }
            self.status = text;
        }
    }

    // -- Session panel / LAN discovery (T-289) ------------------------------

    /// Whether the Session modal is open.
    #[must_use]
    pub fn session_panel_is_open(&self) -> bool {
        self.session_panel.open
    }

    /// Opens the Session/LAN panel and starts the discovery listener.
    pub fn open_session_panel(&mut self) {
        if self.project_manager.open {
            self.close_project_manager();
        }
        self.session_panel.open = true;
        self.session_panel.message = None;
        self.session_panel.message_is_error = false;
        self.ensure_session_discovery_listener();
    }

    /// Closes the Session modal and stops its discovery listener.
    pub fn close_session_panel(&mut self) {
        self.session_panel.open = false;
        self.session_panel.message = None;
        self.session_panel.message_is_error = false;
        self.session_panel.comment_edit_active = false;
        self.session_panel.stop_listener();
    }

    fn ensure_session_discovery_listener(&mut self) {
        let lang = self.lang;
        match self.session_panel.ensure_listener() {
            Ok(()) => {
                if let Some(port) = self.session_panel.listener_port() {
                    let text = lang::msg_session_panel_scan(lang, port);
                    self.log_info(&text);
                }
            }
            Err(detail) => {
                let text = lang::msg_session_panel_listener_failed(lang, &detail);
                self.log_warn(&text);
                self.session_panel.message = Some(text.clone());
                self.session_panel.message_is_error = true;
                self.status = text;
            }
        }
    }

    /// Clears discovered hosts, restarts the discovery listener and logs the
    /// scan start (Find hosts in LAN button).
    pub fn session_panel_scan_hosts(&mut self) {
        let lang = self.lang;
        self.session_panel.clear_hosts();
        self.session_panel.message = None;
        self.session_panel.message_is_error = false;
        match self.session_panel.restart_listener() {
            Ok(()) => {
                if let Some(port) = self.session_panel.listener_port() {
                    let text = lang::msg_session_panel_scan(lang, port);
                    self.log_info(&text);
                    self.status = text;
                }
            }
            Err(detail) => {
                let text = lang::msg_session_panel_listener_failed(lang, &detail);
                self.log_warn(&text);
                self.session_panel.message = Some(text.clone());
                self.session_panel.message_is_error = true;
                self.status = text;
            }
        }
    }

    /// Discovered LAN hosts in deterministic order.
    #[must_use]
    pub fn session_panel_hosts(&self) -> Vec<DiscoveredHost> {
        self.session_panel.discovery.hosts()
    }

    /// Selects a discovered host row if it is currently in the list.
    pub fn session_panel_select_host(&mut self, addr: SocketAddr) {
        if self.session_panel.discovery.contains(addr) {
            self.session_panel.selected_host = Some(addr);
            self.session_panel.message = None;
            self.session_panel.message_is_error = false;
        }
    }

    /// Whether "Create session (LAN)" is enabled.
    #[must_use]
    pub fn session_panel_create_enabled(&self) -> bool {
        self.session.is_none()
    }

    /// Whether "Find hosts in LAN" is enabled.
    #[must_use]
    pub fn session_panel_find_enabled(&self) -> bool {
        self.session.is_none()
    }

    /// Whether "Connect" is enabled (no active session and a host selected).
    #[must_use]
    pub fn session_panel_connect_enabled(&self) -> bool {
        self.session.is_none() && self.session_panel.selected_host.is_some()
    }

    /// Whether "Stop session" is enabled.
    #[must_use]
    pub fn session_panel_stop_enabled(&self) -> bool {
        self.session.is_some()
    }

    /// Listener status line for the Session panel.
    #[must_use]
    pub fn session_panel_listener_text(&self, lang: Lang) -> String {
        match self.session_panel.listener_port() {
            Some(port) => lang::msg_session_listening(lang, port),
            None => lang.s().session_listening_off.to_string(),
        }
    }

    /// Creates a LAN host from the Session panel using `--session-name` when
    /// supplied or the localized default host name.
    ///
    /// # Errors
    ///
    /// Returns a localized error string on failure and stores it in the panel
    /// message.
    pub fn session_panel_create_host(&mut self) -> Result<(), String> {
        let name = self.session_preferred_name.clone();
        let result = self.create_host_from_panel(name.as_deref());
        match &result {
            Ok(()) => {
                self.session_panel.message = None;
                self.session_panel.message_is_error = false;
            }
            Err(error) => {
                self.session_panel.message = Some(error.clone());
                self.session_panel.message_is_error = true;
            }
        }
        result
    }

    #[cfg(test)]
    fn create_host_from_panel(&mut self, name: Option<&str>) -> Result<(), String> {
        if let Some(network) = self.session_test_network.clone() {
            let raw_name = name.map_or_else(
                || self.lang.s().session_default_host_name.to_string(),
                ToOwned::to_owned,
            );
            self.start_host_session_with_network(&network, session::DEFAULT_SESSION_PORT, &raw_name)
        } else {
            self.start_host_session_named(session::DEFAULT_SESSION_PORT, name)
        }
    }

    #[cfg(not(test))]
    fn create_host_from_panel(&mut self, name: Option<&str>) -> Result<(), String> {
        self.start_host_session_named(session::DEFAULT_SESSION_PORT, name)
    }

    /// Connects to the selected discovered LAN host.
    ///
    /// # Errors
    ///
    /// Returns a localized error string when no host is selected or joining
    /// fails; the message is also stored in the panel.
    pub fn session_panel_connect_selected(&mut self) -> Result<(), String> {
        let Some(host) = self.session_panel.selected_host else {
            let text = lang::msg_session_panel_no_host(self.lang);
            self.log_warn(&text);
            self.status.clone_from(&text);
            self.session_panel.message = Some(text.clone());
            self.session_panel.message_is_error = true;
            return Err(text);
        };
        let result = self.join_session_from_panel(host);
        match &result {
            Ok(()) => {
                self.session_panel.message = None;
                self.session_panel.message_is_error = false;
            }
            Err(error) => {
                self.session_panel.message = Some(error.clone());
                self.session_panel.message_is_error = true;
            }
        }
        result
    }

    #[cfg(test)]
    fn join_session_from_panel(&mut self, host: SocketAddr) -> Result<(), String> {
        let name = self.session_preferred_name.clone();
        if let Some(network) = self.session_test_network.clone() {
            let raw_name =
                name.unwrap_or_else(|| self.lang.s().session_default_client_name.to_string());
            self.join_session_with_network(&network, host, &raw_name)
        } else {
            self.join_session(host, name.as_deref())
        }
    }

    #[cfg(not(test))]
    fn join_session_from_panel(&mut self, host: SocketAddr) -> Result<(), String> {
        let name = self.session_preferred_name.clone();
        self.join_session(host, name.as_deref())
    }

    /// Localized status lines for the Session panel: role, peers, revision,
    /// LAN addresses, RTT, firewall and host-only hints.
    #[must_use]
    pub fn session_panel_status_lines(&self, lang: Lang) -> Vec<String> {
        let s = lang.s();
        let mut lines = Vec::new();
        let Some(session) = self.session.as_ref() else {
            lines.push(lang::msg_session_err_not_in_session(lang));
            lines.push(self.session_panel_listener_text(lang));
            return lines;
        };
        lines.push(session.status_text(lang));
        if session.is_host() {
            lines.push(lang::msg_session_host_open(
                lang,
                &session.lan_hint_text(lang),
                session.port(),
            ));
            lines.push(s.session_firewall_hint.to_string());
            lines.push(self.session_panel_listener_text(lang));
            if session.lan_ips().is_empty() {
                lines.push(s.session_lan_ip_unknown.to_string());
            }
            if session.discovery_active() {
                lines.push(lang::msg_session_announce(
                    lang,
                    session::DEFAULT_DISCOVERY_PORT,
                ));
            } else {
                lines.push(s.session_announce_off.to_string());
            }
        } else {
            lines.push(self.session_panel_listener_text(lang));
            lines.push(lang::msg_session_guest_host_label(
                lang,
                &session.host_addr().to_string(),
            ));
            if !self.session_host_only_allowed() {
                lines.push(s.session_guest_host_only_hint.to_string());
            }
        }
        lines
    }

    /// Peer rows for the Session panel: `(colored_label, RGB color)` sorted by
    /// peer id including local/self marker, role, workspace and selection.
    #[must_use]
    pub fn session_panel_peer_lines(&self, lang: Lang) -> Vec<(String, [u8; 3])> {
        let s = lang.s();
        let Some(session) = self.session.as_ref() else {
            return Vec::new();
        };
        let local_peer = session.local_peer();
        let mut lines = Vec::new();
        for peer in session.peers() {
            let name = if peer.name.is_empty() {
                session.peer_name(peer.id)
            } else {
                peer.name.clone()
            };
            let mut role = session::role_label(peer.role, lang).to_string();
            if Some(peer.id) == local_peer {
                role.push_str(" · ");
                role.push_str(s.session_role_self);
            }
            let workspace = if peer.presence.workspace.is_empty() {
                "-"
            } else {
                peer.presence.workspace.as_str()
            };
            let selection = if peer.presence.selection.is_empty() {
                s.session_peer_none.to_string()
            } else {
                peer.presence.selection.join(", ")
            };
            let detail = lang::msg_session_peer_detail(
                lang,
                &name,
                &role,
                s.session_peer_workspace,
                workspace,
                s.session_peer_selected,
                &selection,
            );
            lines.push((detail, session::peer_color(peer.id)));
        }
        lines
    }

    /// Active lease rows for the Session panel (`занято: <object> — <peer>`).
    #[must_use]
    pub fn session_panel_lease_lines(&self, lang: Lang) -> Vec<String> {
        let Some(session) = self.session.as_ref() else {
            return Vec::new();
        };
        let now_ms = self.session_clock_ms;
        session
            .leases(now_ms)
            .into_iter()
            .map(|lease| {
                let holder = session.peer_name(lease.holder);
                lang::msg_session_lease_busy(lang, &lease.key, &holder)
            })
            .collect()
    }

    /// Audit/history lines for the Session panel (deterministic, newest last).
    #[must_use]
    pub fn session_panel_audit_lines(&self, lang: Lang) -> Vec<String> {
        let Some(session) = self.session.as_ref() else {
            return Vec::new();
        };
        let s = lang.s();
        session
            .audit_log()
            .iter()
            .map(|entry| {
                let role = entry.role.map_or("-", |r| session::role_label(r, lang));
                let obj = entry.object_id.as_deref().unwrap_or("-");
                let detail = if entry.detail.is_empty() {
                    "-"
                } else {
                    entry.detail.as_str()
                };
                format!(
                    "#{} t={} {}={} {} ({}) {} obj={} {}: {}",
                    entry.seq,
                    entry.time_ms,
                    s.session_audit_rev,
                    entry.revision,
                    entry.author,
                    role,
                    entry.kind.as_str(),
                    obj,
                    entry.result.as_str(),
                    detail
                )
            })
            .collect()
    }

    /// Review comments for the Session panel.
    #[must_use]
    pub fn session_panel_review_comments(&self) -> &[session::ReviewComment] {
        self.session_panel.review.comments()
    }

    /// Selects a review comment by id.
    pub fn session_panel_select_comment(&mut self, id: u64) {
        if self.session_panel.review.get(id).is_some() {
            self.session_panel.selected_comment_id = Some(id);
            self.session_panel.message = None;
            self.session_panel.message_is_error = false;
        }
    }

    /// Activates/deactivates the comment draft input.
    pub fn session_panel_set_comment_edit(&mut self, active: bool) {
        self.session_panel.comment_edit_active = active;
        if !active {
            // keep draft
        }
    }

    /// Appends text to the comment draft (bounded).
    pub fn session_panel_comment_push_char(&mut self, ch: char) {
        if !self.session_panel.comment_edit_active {
            return;
        }
        let mut next = self.session_panel.comment_draft.clone();
        next.push(ch);
        if next.len() <= session::MAX_REVIEW_TEXT_BYTES {
            self.session_panel.comment_draft = next;
        }
    }

    /// Backspace in comment draft.
    pub fn session_panel_comment_backspace(&mut self) {
        if !self.session_panel.comment_edit_active {
            return;
        }
        self.session_panel.comment_draft.pop();
    }

    /// Adds a review comment from the current draft.
    pub fn session_panel_add_review_comment(&mut self) {
        let lang = self.lang;
        let text = self.session_panel.comment_draft.clone();
        let (author, role) = if let Some(session_state) = self.session.as_ref() {
            let peer = session_state
                .local_peer()
                .unwrap_or(threetone::collab::PeerId::HOST);
            (
                session_state.peer_name(peer),
                Some(session_state.local_role()),
            )
        } else {
            (
                self.session_preferred_name
                    .clone()
                    .unwrap_or_else(|| lang.s().session_default_host_name.to_string()),
                None,
            )
        };
        let revision = self
            .session
            .as_ref()
            .map_or(0, session::SessionState::revision);
        let now_ms = self.session_clock_ms;
        match self
            .session_panel
            .review
            .add_comment(revision, &author, role, &text, now_ms)
        {
            Ok(id) => {
                self.session_panel.selected_comment_id = Some(id);
                self.session_panel.comment_draft.clear();
                self.session_panel.comment_edit_active = false;
                self.session_panel.message = Some(lang.s().session_review_saved.to_string());
                self.session_panel.message_is_error = false;
            }
            Err(error) => {
                let msg = error.localized(lang);
                self.session_panel.message = Some(msg);
                self.session_panel.message_is_error = true;
            }
        }
    }

    /// Toggles resolved state for selected review comment.
    pub fn session_panel_toggle_review_resolved(&mut self) {
        let lang = self.lang;
        let Some(id) = self.session_panel.selected_comment_id else {
            self.session_panel.message = Some(lang.s().session_review_not_found.to_string());
            self.session_panel.message_is_error = true;
            return;
        };
        let Some(comment) = self.session_panel.review.get(id).cloned() else {
            self.session_panel.message = Some(lang.s().session_review_not_found.to_string());
            self.session_panel.message_is_error = true;
            return;
        };
        match self
            .session_panel
            .review
            .set_resolved(id, !comment.resolved)
        {
            Ok(()) => {
                self.session_panel.message = None;
                self.session_panel.message_is_error = false;
            }
            Err(error) => {
                let msg = error.localized(lang);
                self.session_panel.message = Some(msg);
                self.session_panel.message_is_error = true;
            }
        }
    }

    /// Deletes selected review comment.
    pub fn session_panel_delete_review_comment(&mut self) {
        let lang = self.lang;
        let Some(id) = self.session_panel.selected_comment_id else {
            self.session_panel.message = Some(lang.s().session_review_not_found.to_string());
            self.session_panel.message_is_error = true;
            return;
        };
        match self.session_panel.review.delete_comment(id) {
            Ok(()) => {
                if self.session_panel.selected_comment_id == Some(id) {
                    self.session_panel.selected_comment_id = self
                        .session_panel
                        .review
                        .comments()
                        .last()
                        .map(|comment| comment.id);
                }
                self.session_panel.message = None;
                self.session_panel.message_is_error = false;
            }
            Err(error) => {
                let msg = error.localized(lang);
                self.session_panel.message = Some(msg);
                self.session_panel.message_is_error = true;
            }
        }
    }

    /// Requests a reconnect Hello for a disconnected client session.
    #[cfg(test)]
    pub fn session_reconnect(&mut self) -> Result<(), String> {
        let now_ms = self.session_clock_ms;
        let result = match self.session.as_mut() {
            Some(session) => session.reconnect(now_ms),
            None => Err(SessionError::NotInSession),
        };
        match result {
            Ok(()) => Ok(()),
            Err(error) => Err(self.report_session_error(&error)),
        }
    }

    /// Localized one-line session status for the status bar, if active.
    #[must_use]
    pub fn session_status_text(&self, lang: Lang) -> Option<String> {
        self.session
            .as_ref()
            .map(|session| session.status_text(lang))
    }

    /// Whether host-only location operations are currently allowed (no session
    /// or local host).
    #[must_use]
    pub fn session_host_only_allowed(&self) -> bool {
        match self.session.as_ref() {
            Some(session) => session.is_host(),
            None => true,
        }
    }

    /// Remote peer selection overlays mapped to current scene object indices.
    #[must_use]
    pub fn session_peer_selections(&self) -> Vec<PeerSelectionOverlay> {
        let Some(session) = self.session.as_ref() else {
            return Vec::new();
        };
        let local_peer = session.local_peer();
        let Some(scene) = self.location.scene.as_ref() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for peer in session.peers() {
            if Some(peer.id) == local_peer || peer.presence.selection.is_empty() {
                continue;
            }
            let mut indices = Vec::new();
            for selected in &peer.presence.selection {
                if let Some(index) = scene
                    .objects
                    .iter()
                    .position(|object| &object.id == selected)
                {
                    if !indices.contains(&index) {
                        indices.push(index);
                    }
                }
            }
            if indices.is_empty() {
                continue;
            }
            let name = if peer.name.is_empty() {
                session.peer_name(peer.id)
            } else {
                peer.name
            };
            out.push(PeerSelectionOverlay {
                peer: peer.id,
                name,
                color: session::peer_color(peer.id),
                object_indices: indices,
            });
        }
        out
    }

    fn report_session_error(&mut self, error: &SessionError) -> String {
        let lang = self.lang;
        let text = error.localized(lang);
        self.log_error(&text);
        self.status.clone_from(&text);
        text
    }

    fn selected_location_object_id(&self) -> Option<String> {
        let SceneSelection::LocationObject(index) = self.selection else {
            return None;
        };
        self.location
            .scene()
            .and_then(|scene| scene.objects.get(index))
            .map(|object| object.id.clone())
    }

    fn restore_selection_after_scene_replace(&mut self, prev_id: Option<&str>, clear: bool) {
        let count = self
            .location
            .scene
            .as_ref()
            .map_or(0, |scene| scene.objects.len());
        if count == 0 {
            self.location.selected = 0;
            if matches!(self.selection, SceneSelection::LocationObject(_)) {
                self.selection = SceneSelection::None;
                self.workspace_selections[self.workspace.index()] = self.selection;
            }
            return;
        }
        if !matches!(self.selection, SceneSelection::LocationObject(_)) {
            if self.location.selected >= count {
                self.location.selected = count - 1;
            }
            return;
        }
        if clear {
            self.location.selected = 0;
            self.selection = SceneSelection::None;
            self.workspace_selections[self.workspace.index()] = self.selection;
            return;
        }
        let index = prev_id.and_then(|id| {
            self.location
                .scene
                .as_ref()
                .and_then(|scene| scene.objects.iter().position(|object| object.id == id))
        });
        if let Some(index) = index {
            self.location.selected = index;
            self.selection = SceneSelection::LocationObject(index);
            self.workspace_selections[self.workspace.index()] = self.selection;
        } else {
            self.location.selected = 0;
            self.selection = SceneSelection::None;
            self.workspace_selections[self.workspace.index()] = self.selection;
        }
    }

    fn capture_drag_overlay(&self) -> Option<(String, Motor, f32)> {
        let drag = self.viewport_drag.as_ref()?;
        let scene = self.location.scene.as_ref()?;
        let object = scene.objects.get(drag.object_index)?;
        Some((object.id.clone(), object.transform, object.params.scale))
    }

    fn rebuild_session_display(&mut self, reason: Option<SceneSyncReason>) {
        let Some(session) = self.session.as_ref() else {
            return;
        };
        let Some(canonical) = session.canonical_scene() else {
            return;
        };
        let reset = matches!(
            reason,
            Some(
                SceneSyncReason::Connected
                    | SceneSyncReason::Resynced
                    | SceneSyncReason::Replaced
                    | SceneSyncReason::Rejected
            )
        );
        let prev_id = self.selected_location_object_id();
        let had_location_selection = matches!(self.selection, SceneSelection::LocationObject(_));
        if reset {
            self.viewport_drag = None;
            self.hover_query = None;
            self.hovered_object = None;
            self.history.clear();
        }
        let drag_overlay = if reset {
            None
        } else {
            self.capture_drag_overlay()
        };
        let preview_ops = session.remote_preview_ops();
        let active_key = session.active_lease_key().map(ToOwned::to_owned);
        let pending_ops = if session.is_host() {
            Vec::new()
        } else {
            session.pending_local_ops()
        };
        let mut scene = canonical;
        for (key, op) in preview_ops {
            if active_key.as_deref() == Some(key.as_str()) {
                continue;
            }
            let _ = session::apply_preview_op(&mut scene, &op);
        }
        for op in pending_ops {
            let _ = session::apply_display_op(&mut scene, &op);
        }
        if let Some((object_id, transform, scale)) = drag_overlay {
            if let Some(object) = scene
                .objects
                .iter_mut()
                .find(|object| object.id == object_id)
            {
                object.transform = transform;
                object.params.scale = scale;
            }
        }
        let seed = scene.seed;
        self.location.scene = Some(scene);
        self.location.seed = seed;
        self.location.revision = self.location.revision.wrapping_add(1).max(1);
        self.hover_query = None;
        let clear_selection = reset
            && matches!(
                reason,
                Some(SceneSyncReason::Connected | SceneSyncReason::Replaced)
            );
        if had_location_selection {
            self.restore_selection_after_scene_replace(prev_id.as_deref(), clear_selection);
        } else if !matches!(self.selection, SceneSelection::LocationObject(_)) {
            let count = self
                .location
                .scene
                .as_ref()
                .map_or(0, |scene| scene.objects.len());
            if count == 0 {
                self.location.selected = 0;
            } else if self.location.selected >= count {
                self.location.selected = count - 1;
            }
        }
    }

    fn desired_session_presence(&self) -> PeerPresence {
        let workspace = self.workspace.id().to_owned();
        let selection = match self.selection {
            SceneSelection::LocationObject(index) => self
                .location
                .scene()
                .and_then(|scene| scene.objects.get(index))
                .map(|object| vec![object.id.clone()])
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        PeerPresence {
            workspace,
            selection,
        }
    }

    fn session_begin_lease(&mut self, object_id: &str) -> Result<LeaseStart, String> {
        let now_ms = self.session_clock_ms;
        let lang = self.lang;
        let result = match self.session.as_mut() {
            Some(session) => session.begin_local_lease(object_id, now_ms),
            None => return Ok(LeaseStart::Granted),
        };
        match result {
            Ok(LeaseStart::Granted) => Ok(LeaseStart::Granted),
            Ok(LeaseStart::Pending) => Ok(LeaseStart::Pending),
            Ok(LeaseStart::Denied { holder }) => {
                let name = self
                    .session
                    .as_ref()
                    .map_or_else(|| holder.to_string(), |session| session.peer_name(holder));
                let text = lang::msg_session_object_busy(lang, object_id, &name);
                self.log_warn(&text);
                self.status.clone_from(&text);
                Err(text)
            }
            Err(error) => Err(self.report_session_error(&error)),
        }
    }

    fn session_commit_local_op(
        &mut self,
        op: LocationOp,
        before_scene: &NativeScene,
        release_after: bool,
    ) -> Result<CommitResult, String> {
        let now_ms = self.session_clock_ms;
        let lang = self.lang;
        let result = match self.session.as_mut() {
            Some(session) => session.commit_local_edit(op, before_scene, now_ms, release_after),
            None => return Err(lang::msg_session_err_not_in_session(lang)),
        };
        match result {
            Ok(result) => Ok(result),
            Err(error) => {
                if let Some(session) = self.session.as_mut() {
                    session.cancel_active_lease(now_ms);
                }
                let detail = error.localized(lang);
                let text = lang::msg_with_error(lang, lang.s().err_session_action, &detail);
                self.log_error(&text);
                self.status.clone_from(&text);
                Err(text)
            }
        }
    }

    fn session_send_drag_preview(&mut self) {
        if self.session.is_none() {
            return;
        }
        let now_ms = self.session_clock_ms;
        let op = {
            let Some(drag) = self.viewport_drag.as_ref() else {
                return;
            };
            let Some(scene) = self.location.scene.as_ref() else {
                return;
            };
            let Some(object) = scene.objects.get(drag.object_index) else {
                return;
            };
            LocationOp::SetTransform {
                object_id: object.id.clone(),
                transform: object.transform,
                scale: object.params.scale,
            }
        };
        let LocationOp::SetTransform { object_id, .. } = &op else {
            return;
        };
        let object_id = object_id.clone();
        if let Some(session) = self.session.as_mut() {
            let _ = session.renew_active_lease(now_ms);
            let _ = session.send_local_preview(&object_id, &op, now_ms);
        }
    }

    fn run_session_autosave(&mut self, revision: u64, now_ms: u64) {
        let lang = self.lang;
        let scene = match self.session.as_ref() {
            Some(session) if session.is_host() => session.canonical_scene(),
            _ => None,
        };
        let Some(scene) = scene else {
            return;
        };
        let path = self.location_path();
        match self.write_scene_ogon(&scene, &path) {
            Ok(()) => {
                if let Some(session) = self.session.as_mut() {
                    session.mark_host_saved(revision, path.clone(), now_ms);
                }
                self.location.path.clone_from(&path);
                let path_text = path.display().to_string();
                let text = lang::msg_session_autosaved(lang, &path_text, revision);
                self.log_info(&text);
                self.status = text;
            }
            Err(error) => {
                let text = lang::msg_session_autosave_failed(lang, &error);
                self.log_error(&text);
                self.status = text;
            }
        }
    }

    fn handle_session_notice(&mut self, notice: SessionNotice, _now_ms: u64) {
        let lang = self.lang;
        match notice {
            SessionNotice::PeerJoined { name, .. } => {
                let text = lang::msg_session_peer_joined(lang, &name);
                self.log_info(&text);
            }
            SessionNotice::PeerLeft { name, reason, .. } => {
                let text = lang::msg_session_peer_left(lang, &name, &reason);
                self.log_info(&text);
            }
            SessionNotice::Connected {
                peer_id: _,
                role: _,
                revision,
            } => {
                let text = lang::msg_session_connected(lang, revision);
                self.log_info(&text);
                self.status = text;
                if self
                    .session
                    .as_ref()
                    .is_some_and(|session| !session.is_host())
                    && self.workspace != Workspace::Location
                {
                    let _ = self.switch_workspace(Workspace::Location);
                }
            }
            SessionNotice::Reconnected { revision } => {
                let text = lang::msg_session_reconnected(lang, revision);
                self.log_info(&text);
                self.status = text;
            }
            SessionNotice::Disconnected { reason } => {
                let text = lang::msg_session_disconnected(lang, &reason);
                self.log_error(&text);
                self.status = text;
            }
            SessionNotice::Resynced { revision } => {
                let text = lang::msg_session_resynced(lang, revision);
                self.log_info(&text);
                self.status = text;
            }
            SessionNotice::LocalLeaseLost {
                object_id,
                holder,
                expired,
            } => {
                if self.viewport_drag.is_some() {
                    self.viewport_drag = None;
                    self.hover_query = None;
                }
                self.rebuild_session_display(None);
                let text = if expired {
                    lang::msg_session_lease_expired(lang, &object_id)
                } else {
                    let name = holder.map_or_else(
                        || "?".to_owned(),
                        |holder| {
                            self.session.as_ref().map_or_else(
                                || holder.to_string(),
                                |session| session.peer_name(holder),
                            )
                        },
                    );
                    lang::msg_session_object_busy(lang, &object_id, &name)
                };
                self.log_warn(&text);
                self.status = text;
            }
            SessionNotice::Busy { object_id, holder } => {
                let drag_matches = self.viewport_drag.as_ref().is_some_and(|drag| {
                    self.location
                        .scene
                        .as_ref()
                        .and_then(|scene| scene.objects.get(drag.object_index))
                        .is_some_and(|object| object.id == object_id)
                });
                if drag_matches {
                    self.viewport_drag = None;
                    self.hover_query = None;
                }
                self.rebuild_session_display(None);
                let name = self
                    .session
                    .as_ref()
                    .map_or_else(|| holder.to_string(), |session| session.peer_name(holder));
                let text = lang::msg_session_object_busy(lang, &object_id, &name);
                self.log_warn(&text);
                self.status = text;
            }
            SessionNotice::Committed {
                revision,
                author,
                local,
            } => {
                if !local {
                    let name = self
                        .session
                        .as_ref()
                        .map_or_else(|| author.to_string(), |session| session.peer_name(author));
                    let text = lang::msg_session_remote_commit(lang, &name, revision);
                    self.log_info(&text);
                }
            }
            SessionNotice::DocumentReplaced { revision } => {
                let text = lang::msg_session_document_replaced(lang, revision);
                self.log_info(&text);
                self.status = text;
            }
            SessionNotice::Rejected { code, message } => {
                let detail = match code {
                    Some(threetone::collab::RejectCode::StaleRevision) => {
                        lang::msg_session_reject_stale(lang)
                    }
                    Some(threetone::collab::RejectCode::PermissionDenied) => {
                        lang::msg_session_reject_permission(lang)
                    }
                    _ => message,
                };
                let text = lang::msg_session_rejected(lang, &detail);
                self.log_error(&text);
                self.status = text;
            }
            SessionNotice::SnapshotRejected { reason } => {
                let text = lang::msg_session_snapshot_rejected(lang, &reason);
                self.log_error(&text);
                self.status = text;
            }
        }
    }

    fn session_host_only_blocked(&mut self) -> bool {
        if self
            .session
            .as_ref()
            .is_some_and(|session| !session.is_host())
        {
            let lang = self.lang;
            let text = lang::msg_session_host_only(lang);
            self.log_warn(&text);
            self.status = text;
            return true;
        }
        false
    }

    fn synthetic_history_meta(&self, kind: EditorEditKind) -> Result<CommandMeta, HistoryError> {
        let snapshot = EditorSnapshot::Location(self.location_snapshot());
        let edit = EditorEdit::new(kind, snapshot.clone(), snapshot)?;
        let mut history = EditorHistory::with_limit(1)?;
        match history.record_applied(edit)? {
            CommandOutcome::Recorded(meta) => Ok(meta),
            CommandOutcome::Grouped { .. } => Err(HistoryError::CommandFailed {
                kind: "session.history".to_owned(),
                message: "unexpected grouped history outcome".to_owned(),
                rollback_error: None,
            }),
        }
    }

    fn run_session_undo_redo(&mut self, is_undo: bool) -> Result<CommandMeta, HistoryError> {
        if self.viewport_drag.is_some() {
            self.cancel_viewport_drag();
        }
        let now_ms = self.session_clock_ms;
        let lang = self.lang;
        let outcome = match self.session.as_mut() {
            Some(session) => {
                if is_undo {
                    session.undo_local(now_ms)
                } else {
                    session.redo_local(now_ms)
                }
            }
            None => Err(SessionError::NotInSession),
        };
        match outcome {
            Ok(OwnHistoryOutcome::Nothing) => {
                let text = if is_undo {
                    lang::msg_history_nothing_undo(lang)
                } else {
                    lang::msg_history_nothing_redo(lang)
                };
                self.log_warn(&text);
                self.status = text;
                Err(if is_undo {
                    HistoryError::NothingToUndo
                } else {
                    HistoryError::NothingToRedo
                })
            }
            Ok(OwnHistoryOutcome::Applied { op }) => {
                self.rebuild_session_display(Some(SceneSyncReason::Committed));
                let kind = session_op_edit_kind(&op);
                let meta = self.synthetic_history_meta(kind)?;
                let label = self.history_meta_label(&meta);
                let text = if is_undo {
                    lang::msg_session_undo_done(lang, &label)
                } else {
                    lang::msg_session_redo_done(lang, &label)
                };
                self.dirty = true;
                self.log_info(&text);
                self.status = text;
                Ok(meta)
            }
            Ok(OwnHistoryOutcome::Queued { op }) => {
                if let Some(scene) = self.location.scene.as_mut() {
                    let _ = session::apply_display_op(scene, &op);
                    self.location.revision = self.location.revision.wrapping_add(1).max(1);
                }
                let kind = session_op_edit_kind(&op);
                let meta = self.synthetic_history_meta(kind)?;
                let label = self.history_meta_label(&meta);
                let text = if is_undo {
                    lang::msg_session_undo_done(lang, &label)
                } else {
                    lang::msg_session_redo_done(lang, &label)
                };
                self.dirty = true;
                self.log_info(&text);
                self.status = text;
                Ok(meta)
            }
            Err(error) => {
                if let Some(session) = self.session.as_mut() {
                    let _ = session.request_resync(now_ms);
                }
                let detail = error.localized(lang);
                let text = lang::msg_with_error(lang, lang.s().err_session_action, &detail);
                self.log_error(&text);
                self.status.clone_from(&text);
                Err(HistoryError::CommandFailed {
                    kind: if is_undo {
                        "session.undo".to_owned()
                    } else {
                        "session.redo".to_owned()
                    },
                    message: text,
                    rollback_error: None,
                })
            }
        }
    }

    fn write_scene_ogon(&self, scene: &NativeScene, path: &Path) -> Result<(), String> {
        let lang = self.lang;
        if path.as_os_str().is_empty() {
            return Err(lang::msg_location_path_empty(lang));
        }
        let path_text = path.display().to_string();
        scene
            .validate()
            .map_err(|error| lang::msg_location_validation(lang, &error.to_string()))?;
        let text = scene.to_ogon_string().map_err(|error| {
            lang::msg_location_serialize(lang, SceneFileFormat::Ogon.label(), &error.to_string())
        })?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|error| {
                    lang::msg_location_folder(
                        lang,
                        &parent.display().to_string(),
                        &error.to_string(),
                    )
                })?;
            }
        }
        if path.file_name().and_then(|name| name.to_str()).is_none() {
            return Err(lang::msg_location_path_invalid(lang, &path_text));
        }
        write_project_file_atomic(path, &text)
            .map_err(|error| lang::msg_write_file(lang, &path_text, &error.to_string()))?;
        Ok(())
    }

    // -- Command history ----------------------------------------------------

    fn graph_snapshot(&self) -> GraphSnapshot {
        GraphSnapshot {
            graph: self.graph.clone(),
            node_data: self.node_data.clone(),
            palette_index: self.palette_index,
            viewport_applied: self.viewport.applied.clone(),
            last_result: self.last_result.clone(),
        }
    }

    fn location_snapshot(&self) -> LocationSnapshot {
        LocationSnapshot {
            scene: self.location.scene.clone(),
            preset: self.location.preset,
            seed: self.location.seed,
            selected: self.location.selected,
            path: self.location.path.clone(),
            last_message: self.location.last_message.clone(),
            last_ok: self.location.last_ok,
        }
    }

    fn viewport_snapshot(&self) -> ViewportSnapshot {
        ViewportSnapshot {
            mesh_shape: self.viewport.mesh_shape,
            texture_preview: self.viewport.texture_preview,
        }
    }

    fn rigging_snapshot(&self) -> RiggingState {
        self.rigging.clone()
    }

    fn commit_viewport_edit(&mut self, kind: EditorEditKind, before: ViewportSnapshot) -> bool {
        let after = self.viewport_snapshot();
        self.record_edit_or_log(
            kind,
            EditorSnapshot::Viewport(before),
            EditorSnapshot::Viewport(after),
        )
    }

    fn restore_snapshot(&mut self, snapshot: &EditorSnapshot) {
        match snapshot {
            EditorSnapshot::Graph(snapshot) => self.restore_graph_snapshot(snapshot),
            EditorSnapshot::Location(snapshot) => self.restore_location_snapshot(snapshot),
            EditorSnapshot::Viewport(snapshot) => self.restore_viewport_snapshot(*snapshot),
            EditorSnapshot::Rigging(snapshot) => self.restore_rigging_snapshot(snapshot),
        }
    }

    pub(crate) fn restore_graph_snapshot(&mut self, snapshot: &GraphSnapshot) {
        self.graph.clone_from(&snapshot.graph);
        self.node_data.clone_from(&snapshot.node_data);
        self.palette_index = snapshot.palette_index;
        self.viewport.applied.clone_from(&snapshot.viewport_applied);
        self.last_result.clone_from(&snapshot.last_result);
        self.graph_interaction = GraphInteraction::None;
        self.last_auto_error = None;
    }

    pub(crate) fn restore_location_snapshot(&mut self, snapshot: &LocationSnapshot) {
        self.location.scene.clone_from(&snapshot.scene);
        self.location.preset = snapshot.preset;
        self.location.seed = snapshot.seed;
        self.location.selected = snapshot.selected;
        self.location.path.clone_from(&snapshot.path);
        self.location
            .last_message
            .clone_from(&snapshot.last_message);
        self.location.last_ok = snapshot.last_ok;
        self.location.revision = self.location.revision.wrapping_add(1).max(1);
        self.viewport_drag = None;
        self.hovered_object = None;
        self.hover_query = None;
        self.reveal_selection = false;
        self.sync_location_selection_after_scene_change();
    }

    pub(crate) fn restore_viewport_snapshot(&mut self, snapshot: ViewportSnapshot) {
        self.viewport.mesh_shape = snapshot.mesh_shape;
        self.viewport.texture_preview = snapshot.texture_preview;
    }

    pub(crate) fn restore_rigging_snapshot(&mut self, snapshot: &RiggingState) {
        self.rigging.clone_from(snapshot);
        self.rig_preview = None;
    }

    fn commit_edit(
        &mut self,
        kind: EditorEditKind,
        before: EditorSnapshot,
        after: EditorSnapshot,
    ) -> Result<CommandOutcome, HistoryError> {
        let backup = before.clone();
        let edit = match EditorEdit::new(kind, before, after) {
            Ok(edit) => edit,
            Err(error) => {
                self.restore_snapshot(&backup);
                return Err(error);
            }
        };
        match self.history.record_applied(edit) {
            Ok(outcome) => Ok(outcome),
            Err(error) => {
                self.restore_snapshot(&backup);
                Err(error)
            }
        }
    }

    fn commit_edit_execute(
        &mut self,
        kind: EditorEditKind,
        before: EditorSnapshot,
        after: EditorSnapshot,
    ) -> Result<CommandOutcome, HistoryError> {
        let backup = before.clone();
        let edit = EditorEdit::new(kind, before, after)?;
        let mut history = std::mem::take(&mut self.history);
        let result = history.execute(self, edit);
        self.history = history;
        if result.is_err() {
            self.restore_snapshot(&backup);
        }
        result
    }

    /// Localized label of the operation that undo would revert next.
    #[must_use]
    pub fn next_undo_label(&self) -> Option<String> {
        if let Some(session) = self.session.as_ref() {
            return session.next_undo_label(self.lang);
        }
        self.history
            .next_undo_meta()
            .map(|meta| self.history_meta_label(&meta))
    }

    /// Localized label of the operation that redo would re-apply next.
    #[must_use]
    pub fn next_redo_label(&self) -> Option<String> {
        if let Some(session) = self.session.as_ref() {
            return session.next_redo_label(self.lang);
        }
        self.history
            .next_redo_meta()
            .map(|meta| self.history_meta_label(&meta))
    }

    fn report_history_record_error(&mut self, error: &HistoryError) {
        let text = lang::msg_history_error(
            self.lang,
            self.lang.s().err_history_operation,
            &error.to_string(),
        );
        self.log_error(text.clone());
        self.status = text;
    }

    fn record_edit_or_log(
        &mut self,
        kind: EditorEditKind,
        before: EditorSnapshot,
        after: EditorSnapshot,
    ) -> bool {
        match self.commit_edit(kind, before, after) {
            Ok(_) => true,
            Err(error) => {
                self.report_history_record_error(&error);
                false
            }
        }
    }

    fn history_meta_label(&self, meta: &CommandMeta) -> String {
        if meta.kind == "batch" {
            return meta.label.clone();
        }
        if let Some(kind) = EditorEditKind::from_kind_str(&meta.kind) {
            return match self.lang {
                Lang::Ru => kind.label_ru().to_string(),
                Lang::En => kind.label_en().to_string(),
            };
        }
        meta.label.clone()
    }

    /// Bounded undo/redo history owned by the editor model.
    #[must_use]
    pub fn history(&self) -> &EditorHistory {
        &self.history
    }

    /// Number of committed undo entries.
    #[must_use]
    pub fn history_undo_depth(&self) -> usize {
        if let Some(session) = self.session.as_ref() {
            return session.own_undo_depth();
        }
        self.history.undo_depth()
    }

    /// Number of committed redo entries.
    #[must_use]
    pub fn history_redo_depth(&self) -> usize {
        if let Some(session) = self.session.as_ref() {
            return session.own_redo_depth();
        }
        self.history.redo_depth()
    }

    /// Current nested edit-batch depth (`0` when no batch is open).
    #[must_use]
    pub fn history_batch_depth(&self) -> usize {
        self.history.batch_depth()
    }

    /// Whether an undo entry is currently available.
    #[must_use]
    pub fn history_can_undo(&self) -> bool {
        if let Some(session) = self.session.as_ref() {
            return session.can_undo_own();
        }
        self.history.can_undo()
    }

    /// Whether a redo entry is currently available.
    #[must_use]
    pub fn history_can_redo(&self) -> bool {
        if let Some(session) = self.session.as_ref() {
            return session.can_redo_own();
        }
        self.history.can_redo()
    }

    /// Undo the most recent editor edit, logging a localized status line.
    ///
    /// # Errors
    ///
    /// Returns [`HistoryError`] when there is nothing to undo, a batch is open,
    /// or the reverted entry could not be restored (state and stack position
    /// are preserved in that case).
    pub fn undo(&mut self) -> Result<CommandMeta, HistoryError> {
        if self.session.is_some() {
            return self.run_session_undo_redo(true);
        }
        if self.viewport_drag.is_some() {
            self.cancel_viewport_drag();
        }
        let mut history = std::mem::take(&mut self.history);
        let result = history.undo(self);
        self.history = history;
        match result {
            Ok(meta) => {
                let label = self.history_meta_label(&meta);
                let text = lang::msg_history_undone(self.lang, meta.id.get(), &label);
                self.dirty = true;
                self.log_info(&text);
                self.status = text;
                Ok(meta)
            }
            Err(error) => {
                let text = if matches!(&error, HistoryError::NothingToUndo) {
                    lang::msg_history_nothing_undo(self.lang)
                } else {
                    lang::msg_history_error(
                        self.lang,
                        self.lang.s().err_history_undo,
                        &error.to_string(),
                    )
                };
                if matches!(&error, HistoryError::NothingToUndo) {
                    self.log_warn(&text);
                } else {
                    self.log_error(&text);
                }
                self.status = text;
                Err(error)
            }
        }
    }

    /// Re-apply the most recently undone editor edit.
    ///
    /// # Errors
    ///
    /// Returns [`HistoryError`] when there is nothing to redo, a batch is open,
    /// or re-applying failed (the entry stays on the redo stack).
    pub fn redo(&mut self) -> Result<CommandMeta, HistoryError> {
        if self.session.is_some() {
            return self.run_session_undo_redo(false);
        }
        if self.viewport_drag.is_some() {
            self.cancel_viewport_drag();
        }
        let mut history = std::mem::take(&mut self.history);
        let result = history.redo(self);
        self.history = history;
        match result {
            Ok(meta) => {
                let label = self.history_meta_label(&meta);
                let text = lang::msg_history_redone(self.lang, meta.id.get(), &label);
                self.dirty = true;
                self.log_info(&text);
                self.status = text;
                Ok(meta)
            }
            Err(error) => {
                let text = if matches!(&error, HistoryError::NothingToRedo) {
                    lang::msg_history_nothing_redo(self.lang)
                } else {
                    lang::msg_history_error(
                        self.lang,
                        self.lang.s().err_history_redo,
                        &error.to_string(),
                    )
                };
                if matches!(&error, HistoryError::NothingToRedo) {
                    self.log_warn(&text);
                } else {
                    self.log_error(&text);
                }
                self.status = text;
                Err(error)
            }
        }
    }

    /// Begin (or nest) a batch that groups subsequent edits into one undo entry.
    ///
    /// # Errors
    ///
    /// Returns [`HistoryError`] for invalid/empty labels, exceeded nesting depth
    /// or exhausted command ids.
    pub fn begin_history_batch(&mut self, label: impl Into<String>) -> Result<(), HistoryError> {
        let result = self.history.begin_batch(label);
        if let Err(error) = &result {
            let text = lang::msg_history_error(
                self.lang,
                self.lang.s().err_history_operation,
                &error.to_string(),
            );
            self.log_error(text.clone());
            self.status = text;
        }
        result
    }

    /// Close one batch nesting level; the outermost close commits one entry.
    ///
    /// # Errors
    ///
    /// Returns [`HistoryError`] when no batch is open, the outermost group is
    /// empty, or the committed entry could not be recorded.
    pub fn end_history_batch(&mut self) -> Result<CommandOutcome, HistoryError> {
        let mut history = std::mem::take(&mut self.history);
        let result = history.end_batch(self);
        self.history = history;
        match result {
            Ok(CommandOutcome::Recorded(meta)) => {
                let text =
                    lang::msg_history_batch_committed(self.lang, meta.id.get(), meta.operations);
                self.dirty = true;
                self.log_info(&text);
                self.status = text;
                Ok(CommandOutcome::Recorded(meta))
            }
            Ok(grouped) => Ok(grouped),
            Err(error) => {
                let text = lang::msg_history_error(
                    self.lang,
                    self.lang.s().err_history_operation,
                    &error.to_string(),
                );
                self.log_error(&text);
                self.status = text;
                Err(error)
            }
        }
    }

    /// Cancel the open batch and revert all pending edits in reverse order.
    ///
    /// # Errors
    ///
    /// Returns [`HistoryError`] when no batch is open or a revert fails.
    pub fn cancel_history_batch(&mut self) -> Result<(), HistoryError> {
        let mut history = std::mem::take(&mut self.history);
        let result = history.cancel_batch(self);
        self.history = history;
        match result {
            Ok(()) => {
                let text = lang::msg_history_batch_cancelled(self.lang);
                self.dirty = true;
                self.log_warn(&text);
                self.status = text;
                Ok(())
            }
            Err(error) => {
                let text = lang::msg_history_error(
                    self.lang,
                    self.lang.s().err_history_operation,
                    &error.to_string(),
                );
                self.log_error(&text);
                self.status = text;
                Err(error)
            }
        }
    }

    // -- Project lifecycle --------------------------------------------------

    /// Reset graph, layout, viewport, and theme to the sample project (New).
    pub fn new_project(&mut self) {
        self.theme = ThemeMode::Dark;
        self.workspace_layouts = Workspace::ALL.map(default_workspace_layout);
        self.workspace_selections = [SceneSelection::None; 8];
        self.workspace = Workspace::World;
        self.bottom_collapsed = false;
        self.selection = SceneSelection::None;
        self.global_search.clear();
        self.global_search_active = false;
        self.viewport_tool = ViewportTool::Select;
        self.transform_space = TransformSpace::World;
        self.snap_enabled = false;
        self.snap_step = 0.25;
        self.world_sandbox = false;
        self.viewport_drag = None;
        self.hovered_object = None;
        self.hover_query = None;
        self.reveal_selection = false;
        self.outliner_search.clear();
        self.outliner_search_active = false;
        self.outliner_layer_filter = None;
        self.outliner_hidden.clear();
        let layout = self.workspace_layouts[Workspace::World.index()].clone();
        if let Err(error) = self.replace_dock_layout(layout) {
            self.log_error(lang::msg_with_error(
                self.lang,
                self.lang.s().err_dock_reset,
                &error,
            ));
        }
        self.viewport = ViewportState {
            applied: AppliedScene::with_defaults(self.lang),
            ..ViewportState::default()
        };
        self.viewport.yaw = 0.72;
        self.viewport.pitch = 0.40;
        self.viewport.distance = 18.5;
        self.viewport.target = [0.0, 1.3, 0.0];
        self.reset_sample_graph();
        self.graph_interaction = GraphInteraction::None;
        self.last_auto_error = None;
        self.location = LocationState::new(self.location_path());
        self.story.reset_default();
        self.story.set_project_dir(&self.project_dir);
        self.dcc.reset_default();
        self.dcc.set_project_dir(&self.project_dir);
        self.animation.reset_default(self.lang);
        self.animation.set_project_dir(&self.project_dir);
        self.asset_browser.reset_for_project(&self.project_dir);
        self.materials.reset_for_project(&self.project_dir);
        self.materials.refresh_files(&self.project_dir);
        match self
            .asset_browser
            .load_manifest_from_disk(&self.project_dir)
        {
            Ok(true) => {
                self.asset_browser.set_status(
                    true,
                    format!(
                        "Asset manifest loaded: {}",
                        self.asset_browser.manifest.entries.len()
                    ),
                );
            }
            Ok(false) => {}
            Err(err) => {
                let msg = format!("Asset manifest load failed: {err}");
                self.asset_browser.set_status(false, msg.clone());
                self.log_warn(&msg);
            }
        }
        self.rigging = RiggingState::new();
        self.rig_preview = None;
        self.console.clear();
        self.history.clear();
        self.log_info(lang::msg_new_project(self.lang));
        self.dirty = false;
        self.status = self.lang.s().status_new_project.to_string();
    }

    /// Reset the graph to the built-in sample project (Reset Graph button).
    pub fn reset_graph_to_sample(&mut self) {
        let before = EditorSnapshot::Graph(self.graph_snapshot());
        self.reset_sample_graph();
        self.graph_interaction = GraphInteraction::None;
        self.dirty = true;
        let after = EditorSnapshot::Graph(self.graph_snapshot());
        if self.record_edit_or_log(EditorEditKind::GraphResetSample, before, after) {
            self.log_info(lang::msg_sample_graph_reset(self.lang));
        }
    }

    fn reset_sample_graph(&mut self) {
        self.graph = NodeEditor::new();
        self.node_data.clear();
        if let Ok(camera) = EditorCamera::new([10.0, 40.0], 0.62) {
            *self.graph.camera_mut() = camera;
        }
        let speed = self.add_sample_node(
            NodeKind::ConstantFloat,
            [30.0, 30.0],
            &[("value", ParamValue::Number(0.7))],
        );
        let spin = self.add_sample_node(
            NodeKind::Gain,
            [240.0, 30.0],
            &[("gain", ParamValue::Number(1.0))],
        );
        let brightness = self.add_sample_node(
            NodeKind::ConstantFloat,
            [30.0, 110.0],
            &[("value", ParamValue::Number(0.85))],
        );
        let shade = self.add_sample_node(
            NodeKind::Gain,
            [240.0, 110.0],
            &[("gain", ParamValue::Number(0.9))],
        );
        let tint = self.add_sample_node(
            NodeKind::ConstantVec3,
            [30.0, 190.0],
            &[("value", ParamValue::Vector3([1.0, 0.85, 0.7]))],
        );
        let checker = self.add_sample_node(
            NodeKind::CheckerTexture,
            [30.0, 270.0],
            &[
                ("width", ParamValue::Integer(64)),
                ("height", ParamValue::Integer(64)),
                ("cellsX", ParamValue::Integer(8)),
                ("cellsY", ParamValue::Integer(8)),
            ],
        );
        let noise = self.add_sample_node(
            NodeKind::NoiseTexture,
            [240.0, 270.0],
            &[
                ("width", ParamValue::Integer(64)),
                ("height", ParamValue::Integer(64)),
                ("seed", ParamValue::Integer(7)),
                ("octaves", ParamValue::Integer(4)),
                ("scale", ParamValue::Number(4.0)),
                ("persistence", ParamValue::Number(0.5)),
            ],
        );
        let output = self.add_sample_node(
            NodeKind::SceneOutput,
            [470.0, 110.0],
            &[
                ("visible", ParamValue::Bool(true)),
                ("label", ParamValue::Text("3Tone".to_string())),
            ],
        );
        let links = [
            (speed, 0, spin, 0),
            (brightness, 0, shade, 0),
            (spin, 0, output, 1),
            (shade, 0, output, 2),
            (tint, 0, output, 3),
            (checker, 0, output, 0),
        ];
        let _ = noise;
        for (from_node, from_port, to_node, to_port) in links {
            let from = PortRef {
                node: from_node,
                port: from_port,
                direction: PortDirection::Output,
            };
            let to = PortRef {
                node: to_node,
                port: to_port,
                direction: PortDirection::Input,
            };
            if let Err(error) = self.graph.connect(from, to) {
                self.log_error(lang::msg_with_error(
                    self.lang,
                    self.lang.s().err_sample_link,
                    &error.to_string(),
                ));
            }
        }
        self.graph.clear_selection();
        self.sync_runtime_silent();
    }

    fn add_sample_node(
        &mut self,
        kind: NodeKind,
        position: [f32; 2],
        overrides: &[(&str, ParamValue)],
    ) -> EditorNodeId {
        let spec = NodeSpec::new(
            kind.title(self.lang),
            position,
            kind.node_size(),
            kind.inputs(),
            kind.outputs(),
        );
        match self.graph.add_node(spec) {
            Ok(id) => {
                let mut params = kind.default_params();
                for (name, value) in overrides {
                    params.insert((*name).to_string(), value.clone());
                }
                self.node_data.insert(id, EditorNodeData { kind, params });
                id
            }
            Err(error) => {
                self.log_error(lang::msg_with_error(
                    self.lang,
                    self.lang.s().err_sample_node,
                    &error.to_string(),
                ));
                EditorNodeId::new(0)
            }
        }
    }

    // -- Graph editing ------------------------------------------------------

    /// Add a node of `kind` at the first free deterministic grid slot.
    pub fn add_node(&mut self, kind: NodeKind) -> Option<EditorNodeId> {
        let before = EditorSnapshot::Graph(self.graph_snapshot());
        let position = self.free_node_position();
        let spec = NodeSpec::new(
            kind.title(self.lang),
            position,
            kind.node_size(),
            kind.inputs(),
            kind.outputs(),
        );
        match self.graph.add_node(spec) {
            Ok(id) => {
                self.node_data.insert(
                    id,
                    EditorNodeData {
                        kind,
                        params: kind.default_params(),
                    },
                );
                if let Err(error) = self.graph.select_only_node(id) {
                    self.log_warn(lang::msg_with_error(
                        self.lang,
                        self.lang.s().err_select_new_node,
                        &error.to_string(),
                    ));
                }
                self.graph_interaction = GraphInteraction::None;
                self.dirty = true;
                self.sync_runtime_silent();
                let after = EditorSnapshot::Graph(self.graph_snapshot());
                if !self.record_edit_or_log(EditorEditKind::GraphAddNode, before, after) {
                    return None;
                }
                self.log_info(lang::msg_added_node(
                    self.lang,
                    id.get(),
                    kind.title(self.lang),
                ));
                Some(id)
            }
            Err(error) => {
                self.log_error(lang::msg_with_error(
                    self.lang,
                    self.lang.s().err_add_node,
                    &error.to_string(),
                ));
                None
            }
        }
    }

    fn free_node_position(&self) -> [f32; 2] {
        for row in 0..12 {
            for column in 0..10 {
                let candidate = [28.0 + column as f32 * 196.0, 28.0 + row as f32 * 112.0];
                let rect = Rect::new(
                    Vec2::new(candidate[0], candidate[1]),
                    Vec2::new(candidate[0] + 170.0, candidate[1] + 92.0),
                );
                let Ok(rect) = rect else { continue };
                let occupied = self.graph.nodes().any(|node| {
                    let node_rect = node.rect();
                    rect.intersects(node_rect)
                });
                if !occupied {
                    return candidate;
                }
            }
        }
        [40.0, 40.0]
    }

    /// Add the next palette node kind (cycles through [`NodeKind::ALL`]).
    pub fn add_palette_node(&mut self) -> Option<EditorNodeId> {
        let kind = NodeKind::ALL[self.palette_index % NodeKind::ALL.len()];
        self.palette_index = (self.palette_index + 1) % NodeKind::ALL.len();
        self.add_node(kind)
    }

    /// Connect an output port to an input port with validation and logging.
    #[cfg(test)]
    pub fn connect_ports(&mut self, from: PortRef, to: PortRef) -> Result<LinkId, EditorError> {
        match self.graph.connect(from, to) {
            Ok(link) => {
                self.log_info(lang::msg_connected_ports(
                    self.lang,
                    from.node.get(),
                    from.port,
                    to.node.get(),
                    to.port,
                ));
                self.dirty = true;
                self.sync_runtime_silent();
                Ok(link)
            }
            Err(error) => {
                self.log_error(lang::msg_graph_link_context(self.lang, &error.to_string()));
                Err(error)
            }
        }
    }

    /// Delete all selected links and nodes (Delete key / inspector button).
    pub fn delete_selection(&mut self) -> usize {
        let before = EditorSnapshot::Graph(self.graph_snapshot());
        let links: Vec<LinkId> = self.graph.selected_links().iter().copied().collect();
        let nodes: Vec<EditorNodeId> = self.graph.selected_nodes().iter().copied().collect();
        let mut removed = 0_usize;
        for link in links {
            match self.graph.disconnect(link) {
                Ok(()) => {
                    removed += 1;
                    self.log_info(lang::msg_deleted_link(self.lang, link.get()));
                }
                Err(error) => self.log_warn(lang::msg_with_error(
                    self.lang,
                    self.lang.s().err_delete_link,
                    &error.to_string(),
                )),
            }
        }
        for node in nodes {
            let title = self.node_data.get(&node).map_or_else(
                || self.lang.s().panel_fallback,
                |data| data.kind.title(self.lang),
            );
            match self.graph.remove_node(node) {
                Ok(()) => {
                    self.node_data.remove(&node);
                    removed += 1;
                    if let GraphInteraction::NodeDrag { node: drag } = self.graph_interaction {
                        if drag == node {
                            self.graph_interaction = GraphInteraction::None;
                        }
                    }
                    self.log_info(lang::msg_deleted_node(self.lang, node.get(), title));
                }
                Err(error) => self.log_warn(lang::msg_with_error(
                    self.lang,
                    self.lang.s().err_delete_node,
                    &error.to_string(),
                )),
            }
        }
        if removed > 0 {
            self.dirty = true;
            self.sync_runtime_silent();
            let after = EditorSnapshot::Graph(self.graph_snapshot());
            if !self.record_edit_or_log(EditorEditKind::GraphDeleteSelection, before, after) {
                return 0;
            }
        }
        removed
    }

    /// Reset a node's parameters to the template defaults.
    pub fn reset_node_params(&mut self, node: EditorNodeId) {
        let Some(kind) = self.node_data.get(&node).map(|data| data.kind) else {
            self.log_warn(lang::msg_reset_node_metadata_missing(self.lang));
            return;
        };
        let before = EditorSnapshot::Graph(self.graph_snapshot());
        if let Some(data) = self.node_data.get_mut(&node) {
            data.params = kind.default_params();
        }
        self.dirty = true;
        self.sync_runtime_silent();
        let after = EditorSnapshot::Graph(self.graph_snapshot());
        if self.record_edit_or_log(EditorEditKind::GraphResetParams, before, after) {
            self.log_info(lang::msg_reset_node_params(self.lang, node.get()));
        }
    }

    /// Set one node parameter after validating the value type/bounds.
    pub fn set_node_param(
        &mut self,
        node: EditorNodeId,
        name: &str,
        value: ParamValue,
    ) -> Result<(), String> {
        let kind = self
            .node_data
            .get(&node)
            .map(|data| data.kind)
            .ok_or_else(|| lang::msg_node_no_metadata(self.lang, node.get()))?;
        let spec = kind
            .param_spec(name)
            .ok_or_else(|| lang::msg_node_no_parameter(self.lang, node.get(), name))?;
        validate_param(spec, &value, self.lang)?;
        let before = EditorSnapshot::Graph(self.graph_snapshot());
        let data = self
            .node_data
            .get_mut(&node)
            .ok_or_else(|| lang::msg_node_no_metadata(self.lang, node.get()))?;
        data.params.insert(name.to_string(), value);
        self.dirty = true;
        self.sync_runtime_silent();
        let after = EditorSnapshot::Graph(self.graph_snapshot());
        self.commit_edit(EditorEditKind::GraphSetParam, before, after)
            .map_err(|error| {
                lang::msg_history_error(
                    self.lang,
                    self.lang.s().err_history_operation,
                    &error.to_string(),
                )
            })?;
        Ok(())
    }

    /// Deterministic column/row auto-layout of all graph nodes.
    pub fn auto_layout(&mut self) {
        let before = EditorSnapshot::Graph(self.graph_snapshot());
        let mut columns: BTreeMap<usize, Vec<EditorNodeId>> = BTreeMap::new();
        for node in self.graph.nodes() {
            let column = self
                .node_data
                .get(&node.id())
                .map_or(0, |data| data.kind.layout_column());
            columns.entry(column).or_default().push(node.id());
        }
        let mut failed = 0_usize;
        for (column, ids) in columns {
            for (row, id) in ids.into_iter().enumerate() {
                let x = 30.0 + column as f32 * 220.0;
                let y = 30.0 + row as f32 * 112.0;
                if self.graph.set_node_position(id, [x, y]).is_err() {
                    failed += 1;
                }
            }
        }
        if let Ok(camera) = EditorCamera::new([10.0, 40.0], 0.62) {
            *self.graph.camera_mut() = camera;
        }
        self.dirty = true;
        let after = EditorSnapshot::Graph(self.graph_snapshot());
        if !self.record_edit_or_log(EditorEditKind::GraphAutoLayout, before, after) {
            return;
        }
        self.log_info(lang::msg_auto_layout_applied(self.lang));
        if failed > 0 {
            self.log_warn(lang::msg_auto_layout_skipped(self.lang, failed));
        }
    }

    // -- Graph pointer interactions ----------------------------------------

    /// Begin a primary-button press on the graph canvas in canvas-local pixels.
    pub fn graph_pointer_press(&mut self, point: Vec2, toggle: bool) {
        if !point.is_finite() {
            return;
        }
        let screen = [point.x, point.y];
        if let Some(port) = self.graph.hit_port(screen, PORT_HIT_RADIUS) {
            if port.direction == PortDirection::Output {
                if let Ok(world) = self.graph.camera().screen_to_world(screen) {
                    match self.graph.begin_link_drag(port, world) {
                        Ok(()) => {
                            self.graph_interaction = GraphInteraction::LinkDrag;
                            self.status = lang::msg_dragging_link(self.lang, port.node.get());
                            return;
                        }
                        Err(error) => self.log_warn(lang::msg_with_error(
                            self.lang,
                            self.lang.s().err_link_drag,
                            &error.to_string(),
                        )),
                    }
                }
            }
        }
        if let Some(node) = self.graph.hit_node(screen) {
            let result = if toggle {
                self.graph.toggle_node_selection(node)
            } else {
                self.graph.select_only_node(node)
            };
            if let Err(error) = result {
                self.log_warn(lang::msg_with_error(
                    self.lang,
                    self.lang.s().err_select_node,
                    &error.to_string(),
                ));
                return;
            }
            if let Ok(world) = self.graph.camera().screen_to_world(screen) {
                match self.graph.begin_node_drag(node, world) {
                    Ok(()) => {
                        self.graph_interaction = GraphInteraction::NodeDrag { node };
                    }
                    Err(error) => {
                        self.graph_interaction = GraphInteraction::None;
                        self.log_warn(lang::msg_with_error(
                            self.lang,
                            self.lang.s().err_node_drag,
                            &error.to_string(),
                        ));
                    }
                }
            }
            let title = self.node_title(node).to_string();
            self.log_info(lang::msg_selected_node(self.lang, node.get(), &title));
            self.dirty = false;
            return;
        }
        if let Some(link) = self.graph.hit_link(screen, LINK_HIT_TOLERANCE) {
            let result = if toggle {
                self.graph.toggle_link_selection(link)
            } else {
                self.graph.select_only_link(link)
            };
            if let Err(error) = result {
                self.log_warn(lang::msg_with_error(
                    self.lang,
                    self.lang.s().err_select_link,
                    &error.to_string(),
                ));
            } else {
                self.log_info(lang::msg_selected_link(self.lang, link.get()));
            }
            return;
        }
        if self.graph.begin_marquee(screen).is_ok() {
            self.graph_interaction = GraphInteraction::Marquee;
        }
    }

    /// Begin panning the graph camera with the right or middle mouse button.
    pub fn graph_begin_pan(&mut self, point: Vec2) {
        if point.is_finite() {
            self.graph_interaction = GraphInteraction::Pan {
                last: [point.x, point.y],
            };
        }
    }

    /// Update the active graph interaction for a pointer move in canvas-local pixels.
    pub fn graph_pointer_move(&mut self, point: Vec2) {
        if !point.is_finite() {
            return;
        }
        let screen = [point.x, point.y];
        match self.graph_interaction {
            GraphInteraction::NodeDrag { .. } => {
                if let Ok(world) = self.graph.camera().screen_to_world(screen) {
                    if let Err(error) = self.graph.update_node_drag(world) {
                        self.log_warn(lang::msg_with_error(
                            self.lang,
                            self.lang.s().err_node_drag_update,
                            &error.to_string(),
                        ));
                    }
                }
            }
            GraphInteraction::Marquee => {
                if let Err(error) = self.graph.update_marquee(screen) {
                    self.log_warn(lang::msg_with_error(
                        self.lang,
                        self.lang.s().err_marquee_update,
                        &error.to_string(),
                    ));
                }
            }
            GraphInteraction::LinkDrag => {
                if let Ok(world) = self.graph.camera().screen_to_world(screen) {
                    if let Err(error) = self.graph.update_link_drag(world) {
                        self.log_warn(lang::msg_with_error(
                            self.lang,
                            self.lang.s().err_link_drag_update,
                            &error.to_string(),
                        ));
                    }
                }
            }
            GraphInteraction::Pan { last } => {
                let delta = [point.x - last[0], point.y - last[1]];
                if self.graph.camera_mut().pan_by(delta).is_ok() {
                    self.graph_interaction = GraphInteraction::Pan { last: screen };
                }
            }
            GraphInteraction::None => {}
        }
    }

    /// Finish the active graph interaction at a canvas-local pointer position.
    pub fn graph_pointer_release(&mut self, point: Vec2) {
        if !point.is_finite() {
            return;
        }
        let screen = [point.x, point.y];
        let interaction = std::mem::replace(&mut self.graph_interaction, GraphInteraction::None);
        match interaction {
            GraphInteraction::NodeDrag { .. } => match self.graph.end_node_drag() {
                Ok(Some(node)) => {
                    let position = self
                        .graph
                        .node(node)
                        .map_or([0.0, 0.0], threetone::ui_node_editor::EditorNode::position);
                    self.log_info(lang::msg_moved_node(
                        self.lang,
                        node.get(),
                        position[0],
                        position[1],
                    ));
                    self.dirty = true;
                }
                Ok(None) => {}
                Err(error) => self.log_warn(lang::msg_with_error(
                    self.lang,
                    self.lang.s().err_node_drag_end,
                    &error.to_string(),
                )),
            },
            GraphInteraction::Marquee => match self.graph.end_marquee() {
                Ok(selected) => {
                    self.log_info(lang::msg_marquee_selected(self.lang, selected.len()));
                }
                Err(error) => self.log_warn(lang::msg_with_error(
                    self.lang,
                    self.lang.s().err_marquee_end,
                    &error.to_string(),
                )),
            },
            GraphInteraction::LinkDrag => {
                let target = self.graph.hit_port(screen, PORT_PICK_RADIUS);
                match self.graph.end_link_drag(target) {
                    Ok(Some(link)) => {
                        self.log_info(lang::msg_created_link(self.lang, link.get()));
                        self.dirty = true;
                        self.sync_runtime_silent();
                    }
                    Ok(None) => {
                        self.status = self.lang.s().status_link_drag_cancelled.to_string();
                    }
                    Err(error) => {
                        self.log_error(lang::msg_with_error(
                            self.lang,
                            self.lang.s().err_link_rejected,
                            &error.to_string(),
                        ));
                    }
                }
            }
            GraphInteraction::Pan { .. } | GraphInteraction::None => {}
        }
    }

    /// Zoom the graph camera around a canvas-local pointer position.
    pub fn graph_wheel(&mut self, point: Vec2, delta_y: f32) {
        if !point.is_finite() || !delta_y.is_finite() || delta_y == 0.0 {
            return;
        }
        let screen = [point.x, point.y];
        let Ok(world) = self.graph.camera().screen_to_world(screen) else {
            return;
        };
        let factor = 1.12_f32.powf(delta_y.clamp(-4.0, 4.0));
        if self.graph.camera_mut().zoom_by(factor).is_err() {
            return;
        }
        let zoom = self.graph.camera().zoom();
        let pan = [point.x - zoom * world[0], point.y - zoom * world[1]];
        let _ = self.graph.camera_mut().set_pan(pan);
    }

    /// Cancel any active graph canvas interaction (for example on Escape).
    pub fn cancel_graph_interaction(&mut self) {
        match std::mem::replace(&mut self.graph_interaction, GraphInteraction::None) {
            GraphInteraction::NodeDrag { .. } => {
                let _ = self.graph.end_node_drag();
            }
            GraphInteraction::Marquee => {
                let _ = self.graph.end_marquee();
            }
            GraphInteraction::LinkDrag => {
                self.graph.cancel_link_drag();
            }
            GraphInteraction::Pan { .. } | GraphInteraction::None => {}
        }
    }

    // -- Graph validation and execution ------------------------------------

    fn evaluate_graph(&self) -> Result<EvalOutcome, String> {
        if self.graph.node_count() != self.node_data.len() {
            return Err(lang::msg_graph_out_of_sync(self.lang));
        }
        let mut graph = Graph::new();
        let mut id_map: BTreeMap<EditorNodeId, NodeId> = BTreeMap::new();
        for node in self.graph.nodes() {
            let editor_id = node.id();
            let data = self
                .node_data
                .get(&editor_id)
                .ok_or_else(|| lang::msg_node_no_metadata(self.lang, editor_id.get()))?;
            let inputs: Vec<String> = node
                .inputs()
                .iter()
                .map(|spec| spec.data_type.clone())
                .collect();
            let outputs: Vec<String> = node
                .outputs()
                .iter()
                .map(|spec| spec.data_type.clone())
                .collect();
            let mut core_node = Node::new(data.kind.core_name(), inputs, outputs);
            for (name, value) in &data.params {
                core_node.set_parameter(name.clone(), value.to_graph_value());
            }
            let core_id = graph.add_node(core_node).map_err(|error| {
                lang::msg_add_core_node(self.lang, editor_id.get(), &error.to_string())
            })?;
            id_map.insert(editor_id, core_id);
        }
        for link in self.graph.links() {
            let source = id_map
                .get(&link.from().node)
                .copied()
                .ok_or_else(|| lang::msg_link_missing_source(self.lang, link.id().get()))?;
            let destination = id_map
                .get(&link.to().node)
                .copied()
                .ok_or_else(|| lang::msg_link_missing_target(self.lang, link.id().get()))?;
            let connection = Connection {
                source,
                source_port: link.from().port,
                destination,
                destination_port: link.to().port,
            };
            graph.connect(connection).map_err(|error| {
                lang::msg_link_context(self.lang, link.id().get(), &error.to_string())
            })?;
        }
        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        executor.register_kind("SceneOutput", SceneOutputKernel { lang: self.lang });
        let mut roots = Vec::new();
        let mut output_node: Option<EditorNodeId> = None;
        for (editor_id, data) in &self.node_data {
            if data.kind == NodeKind::SceneOutput {
                if output_node.is_none() {
                    output_node = Some(*editor_id);
                }
                if let Some(core_id) = id_map.get(editor_id).copied() {
                    roots.push(core_id);
                }
            } else if matches!(data.kind, NodeKind::CheckerTexture | NodeKind::NoiseTexture) {
                // Texture generators are evaluated even when unconnected so the
                // Content Browser preview can show their latest output.
                if let Some(core_id) = id_map.get(editor_id).copied() {
                    roots.push(core_id);
                }
            }
        }
        let results = if roots.is_empty() {
            executor
                .run()
                .map_err(|error| lang::msg_execution_failed(self.lang, &error.to_string()))?
        } else {
            executor
                .run_to(&roots)
                .map_err(|error| lang::msg_execution_failed(self.lang, &error.to_string()))?
        };

        let mut checker = None;
        let mut noise = None;
        for (editor_id, data) in &self.node_data {
            let Some(core_id) = id_map.get(editor_id).copied() else {
                continue;
            };
            let Some(first) = results.get(&core_id).and_then(|values| values.first()) else {
                continue;
            };
            if let Value::Texture(texture) = first {
                match data.kind {
                    NodeKind::CheckerTexture => checker = Some((**texture).clone()),
                    NodeKind::NoiseTexture => noise = Some((**texture).clone()),
                    _ => {}
                }
            }
        }

        let Some(output_id) = output_node else {
            return Ok(EvalOutcome {
                summary: lang::msg_no_scene_output(self.lang, results.len()),
                checker,
                noise,
                texture: None,
                speed: self.viewport.applied.speed,
                brightness: self.viewport.applied.brightness,
                tint: self.viewport.applied.tint,
                visible: self.viewport.applied.visible,
            });
        };
        let output_data = self
            .node_data
            .get(&output_id)
            .ok_or_else(|| lang::msg_scene_output_metadata_missing(self.lang))?;
        let visible = match output_data.params.get("visible") {
            Some(ParamValue::Bool(value)) => *value,
            _ => true,
        };
        let mut texture: Option<TextureAsset> = None;
        let mut speed: Option<f64> = None;
        let mut brightness: Option<f64> = None;
        let mut tint: Option<[f32; 3]> = None;
        for link in self.graph.links() {
            if link.to().node != output_id {
                continue;
            }
            let Some(source_core) = id_map.get(&link.from().node).copied() else {
                continue;
            };
            let Some(value) = results
                .get(&source_core)
                .and_then(|values| values.get(link.from().port as usize))
            else {
                continue;
            };
            match link.to().port {
                0 => {
                    if let Value::Texture(source_texture) = value {
                        texture = Some((**source_texture).clone());
                    }
                }
                1 => {
                    if let Value::Number(number) = value {
                        speed = Some(*number);
                    }
                }
                2 => {
                    if let Value::Number(number) = value {
                        brightness = Some(*number);
                    }
                }
                3 => {
                    if let Value::Vector3(vector) = value {
                        tint = Some(*vector);
                    }
                }
                _ => {}
            }
        }
        let speed = speed.ok_or_else(|| {
            lang::msg_scene_input_not_connected(self.lang, lang::port_label(self.lang, "speed"))
        })?;
        let brightness = brightness.ok_or_else(|| {
            lang::msg_scene_input_not_connected(
                self.lang,
                lang::port_label(self.lang, "brightness"),
            )
        })?;
        let tint = tint.ok_or_else(|| {
            lang::msg_scene_input_not_connected(self.lang, lang::port_label(self.lang, "tint"))
        })?;
        if !speed.is_finite() || !brightness.is_finite() {
            return Err(lang::msg_scene_kernel_nonfinite_values(self.lang));
        }
        if tint.iter().any(|component| !component.is_finite()) {
            return Err(lang::msg_scene_kernel_nonfinite_tint(self.lang));
        }
        let summary = results
            .get(&id_map[&output_id])
            .and_then(|values| values.first())
            .and_then(|value| match value {
                Value::Text(text) => Some(text.clone()),
                _ => None,
            })
            .unwrap_or_else(|| lang::msg_nodes_executed(self.lang, results.len()));
        Ok(EvalOutcome {
            summary,
            checker,
            noise,
            texture,
            speed,
            brightness,
            tint,
            visible,
        })
    }

    fn apply_outcome(&mut self, outcome: &EvalOutcome) -> Result<(), String> {
        if !outcome.speed.is_finite()
            || !outcome.brightness.is_finite()
            || outcome.tint.iter().any(|component| !component.is_finite())
        {
            return Err(lang::msg_execution_nonfinite_params(self.lang));
        }
        self.viewport.applied = AppliedScene {
            speed: outcome.speed,
            brightness: outcome.brightness,
            tint: outcome.tint,
            visible: outcome.visible,
            texture: outcome.texture.clone(),
            checker: outcome.checker.clone(),
            noise: outcome.noise.clone(),
            summary: outcome.summary.clone(),
        };
        Ok(())
    }

    fn sync_runtime_silent(&mut self) {
        match self.evaluate_graph() {
            Ok(outcome) => {
                if let Err(error) = self.apply_outcome(&outcome) {
                    self.last_result = Some(RunReport {
                        ok: false,
                        title: self.lang.s().report_auto.to_string(),
                        detail: error.clone(),
                    });
                    if self.last_auto_error.as_deref() != Some(error.as_str()) {
                        self.log_warn(lang::msg_with_error(
                            self.lang,
                            self.lang.s().err_auto_run,
                            &error,
                        ));
                        self.last_auto_error = Some(error);
                    }
                } else {
                    self.last_result = Some(RunReport {
                        ok: true,
                        title: self.lang.s().report_auto.to_string(),
                        detail: outcome.summary.clone(),
                    });
                    self.last_auto_error = None;
                }
            }
            Err(error) => {
                self.last_result = Some(RunReport {
                    ok: false,
                    title: self.lang.s().report_auto.to_string(),
                    detail: error.clone(),
                });
                if self.last_auto_error.as_deref() != Some(error.as_str()) {
                    self.log_warn(lang::msg_with_error(
                        self.lang,
                        self.lang.s().err_auto_run_detail,
                        &error,
                    ));
                    self.status = self.lang.s().status_graph_error.to_string();
                    self.last_auto_error = Some(error);
                }
            }
        }
    }

    fn run_validate(&mut self, label: &str) -> bool {
        match self.evaluate_graph() {
            Ok(outcome) => match self.apply_outcome(&outcome) {
                Ok(()) => {
                    self.last_result = Some(RunReport {
                        ok: true,
                        title: label.to_string(),
                        detail: outcome.summary.clone(),
                    });
                    self.log_info(lang::msg_validated(self.lang, label, &outcome.summary));
                    self.status = lang::msg_validate_status_ok(self.lang, label);
                    self.last_auto_error = None;
                    true
                }
                Err(error) => {
                    self.last_result = Some(RunReport {
                        ok: false,
                        title: label.to_string(),
                        detail: error.clone(),
                    });
                    self.log_error(lang::msg_validate_failed(self.lang, label, &error));
                    self.status = lang::msg_validate_status_failed(self.lang, label);
                    false
                }
            },
            Err(error) => {
                self.last_result = Some(RunReport {
                    ok: false,
                    title: label.to_string(),
                    detail: error.clone(),
                });
                self.log_error(lang::msg_validate_failed(self.lang, label, &error));
                self.status = lang::msg_validate_status_failed(self.lang, label);
                false
            }
        }
    }

    // -- Commands and shortcuts --------------------------------------------

    /// Execute a toolbar/keyboard editor command.
    pub fn execute_command(&mut self, command: EditorCommand) {
        match command {
            EditorCommand::New => {
                if self.project_manager.open {
                    let _ = self.project_manager_create_new();
                } else {
                    self.open_project_manager(ProjectManagerTab::New);
                }
            }
            EditorCommand::Open => {
                if self.project_manager.open {
                    let _ = self.project_manager_open_current();
                } else {
                    self.open_project_manager(ProjectManagerTab::Open);
                }
            }
            EditorCommand::Save => self.save_project(),
            EditorCommand::SaveAs => self.open_project_manager(ProjectManagerTab::SaveAs),
            EditorCommand::Projects => self.open_project_manager(ProjectManagerTab::Open),
            EditorCommand::Validate => {
                let label = self.lang.s().report_validate;
                let _ = self.run_validate(label);
            }
            EditorCommand::RunStop => {
                if self.viewport.running {
                    self.viewport.running = false;
                    self.viewport.paused = false;
                    self.status = self.lang.s().status_stopped.to_string();
                    self.log_info(lang::msg_run_stopped(self.lang));
                } else {
                    let label = self.lang.s().report_run;
                    let ok = self.run_validate(label);
                    if ok {
                        self.viewport.running = true;
                        self.viewport.paused = false;
                        self.log_info(lang::msg_run_started(self.lang));
                    }
                }
            }
            EditorCommand::Pause => {
                if self.viewport.running {
                    self.viewport.paused = !self.viewport.paused;
                    if self.viewport.paused {
                        self.log_info(lang::msg_animation_paused(self.lang));
                        self.status = self.lang.s().status_paused.to_string();
                    } else {
                        self.log_info(lang::msg_animation_resumed(self.lang));
                        self.status = self.lang.s().status_running.to_string();
                    }
                } else {
                    self.log_warn(lang::msg_pause_ignored(self.lang));
                }
            }
            EditorCommand::Step => {
                if !self.viewport.running {
                    self.viewport.running = true;
                    self.viewport.paused = true;
                }
                self.viewport.step();
                self.log_info(lang::msg_step_phase(self.lang, self.viewport.phase));
            }
            EditorCommand::Theme => {
                self.theme = self.theme.toggled();
                self.dock.set_style(dock_style(self.theme));
                let theme_name = self.theme.display_name(self.lang);
                self.log_info(lang::msg_theme_switched(self.lang, theme_name));
            }
            EditorCommand::Language => self.toggle_language(),
            EditorCommand::Quit => {
                self.quit = true;
                self.log_info(lang::msg_quit_requested(self.lang));
            }
        }
    }

    /// Open/focus a panel by enum variant.
    ///
    /// Panels that belong to another workspace switch to their workspace first;
    /// otherwise the panel is focused, or opened in the focused leaf if closed.
    pub fn focus_panel(&mut self, panel: Panel) {
        let id = panel.id();
        let title = panel.title(self.lang);
        if self.bottom_collapsed
            && Panel::BOTTOM_TABS.contains(&panel)
            && self.workspace.has_bottom_strip()
        {
            self.toggle_bottom_panel();
        }
        if !self.dock.layout().is_open(id) {
            let home = panel.home_workspace();
            if self.workspace != home {
                self.switch_workspace(home);
            }
        }
        let lang = self.lang;
        let layout = self.dock.layout_mut();
        if layout.is_open(id) {
            if let Err(error) = layout.focus_panel(id) {
                self.log_warn(lang::msg_panel_error(
                    lang,
                    lang.s().err_panel_focus,
                    title,
                    &error.to_string(),
                ));
            }
        } else {
            match layout.open_panel(id) {
                Ok(()) => self.log_info(lang::msg_opened_panel(lang, title)),
                Err(error) => {
                    self.log_error(lang::msg_panel_error(
                        lang,
                        lang.s().err_panel_open,
                        title,
                        &error.to_string(),
                    ));
                }
            }
        }
    }

    /// Close a panel if it is open.
    pub fn close_panel(&mut self, panel: Panel) {
        let id = panel.id();
        let title = panel.title(self.lang);
        if self.dock.layout().is_open(id) {
            if let Err(error) = self.dock.layout_mut().close_panel(id) {
                self.log_warn(lang::msg_panel_error(
                    self.lang,
                    self.lang.s().err_panel_close,
                    title,
                    &error.to_string(),
                ));
            } else {
                self.log_info(lang::msg_closed_panel(self.lang, title));
            }
        }
    }

    /// Toggle panel visibility (View menu).
    pub fn toggle_panel(&mut self, panel: Panel) {
        if self.dock.layout().is_open(panel.id()) {
            self.close_panel(panel);
        } else {
            self.focus_panel(panel);
        }
    }

    /// Focus the next (or previous) open panel in deterministic order (Tab).
    pub fn cycle_panel(&mut self, reverse: bool) {
        let open: Vec<PanelId> = Panel::ALL
            .into_iter()
            .filter(|panel| self.dock.layout().is_open(panel.id()))
            .map(Panel::id)
            .collect();
        if open.is_empty() {
            return;
        }
        let current = self.dock.layout().focused();
        let position = current.and_then(|id| open.iter().position(|open_id| *open_id == id));
        let next_index = match (position, reverse) {
            (Some(index), false) => (index + 1) % open.len(),
            (Some(index), true) => (index + open.len() - 1) % open.len(),
            (None, _) => 0,
        };
        if let Some(next_id) = open.get(next_index).copied() {
            if let Err(error) = self.dock.layout_mut().focus_panel(next_id) {
                self.log_warn(lang::msg_with_error(
                    self.lang,
                    self.lang.s().err_panel_cycle,
                    &error.to_string(),
                ));
            }
        }
    }

    /// Apply held A/D and arrow navigation keys to the viewport camera.
    ///
    /// W/E/R/Q are reserved for viewport tool shortcuts and do not move the
    /// camera; vertical orbit is driven by RMB drag.
    pub fn apply_navigation_keys(&mut self, snapshot: &threetone::input::InputSnapshot, dt: f32) {
        if self.outliner_search_active
            || self.global_search_active
            || self.project_manager.open
            || self.session_panel.open
            || self.viewport_drag.is_some()
        {
            return;
        }
        let down = |code: i32| snapshot.keys_down.contains(&code);
        let step = if dt.is_finite() && dt > 0.0 {
            dt.min(0.1)
        } else {
            1.0 / 60.0
        };
        let mut yaw_delta = 0.0_f32;
        let mut pan_x = 0.0_f32;
        let mut pan_y = 0.0_f32;
        if down(KEY_A) {
            yaw_delta -= 1.0;
        }
        if down(KEY_D) {
            yaw_delta += 1.0;
        }
        if down(KEY_LEFT) {
            pan_x -= 1.0;
        }
        if down(KEY_RIGHT) {
            pan_x += 1.0;
        }
        if down(KEY_UP) {
            pan_y -= 1.0;
        }
        if down(KEY_DOWN) {
            pan_y += 1.0;
        }
        let speed = step * 120.0;
        if yaw_delta != 0.0 {
            self.viewport.orbit(yaw_delta * speed, 0.0);
        }
        if pan_x != 0.0 || pan_y != 0.0 {
            self.viewport.pan(pan_x * speed, pan_y * speed);
        }
    }

    fn edit_search_text(
        query: &mut String,
        snapshot: &threetone::input::InputSnapshot,
    ) -> (bool, bool) {
        let mut consumed = false;
        let mut escape = false;
        for code in &snapshot.keys_pressed {
            match *code {
                256 => {
                    escape = true;
                    consumed = true;
                }
                259 => {
                    query.pop();
                    consumed = true;
                }
                32 => {
                    if query.chars().count() < 48 {
                        query.push(' ');
                    }
                    consumed = true;
                }
                48..=57 => {
                    if query.chars().count() < 48 {
                        let digit = char::from_u32(*code as u32).unwrap_or('0');
                        query.push(digit);
                    }
                    consumed = true;
                }
                65..=90 => {
                    if query.chars().count() < 48 {
                        let letter =
                            char::from_u32(*code as u32).map_or('a', |ch| ch.to_ascii_lowercase());
                        query.push(letter);
                    }
                    consumed = true;
                }
                _ => {}
            }
        }
        (consumed, escape)
    }

    fn handle_global_search_keys(&mut self, snapshot: &threetone::input::InputSnapshot) -> bool {
        if !self.global_search_active {
            return false;
        }
        let (consumed, escape) = Self::edit_search_text(&mut self.global_search, snapshot);
        if escape {
            self.global_search_active = false;
        }
        consumed
    }

    fn handle_outliner_search_keys(&mut self, snapshot: &threetone::input::InputSnapshot) -> bool {
        if !self.outliner_search_active {
            return false;
        }
        let (consumed, escape) = Self::edit_search_text(&mut self.outliner_search, snapshot);
        if escape {
            self.outliner_search_active = false;
        }
        consumed
    }

    fn edit_story_text(
        query: &mut String,
        snapshot: &threetone::input::InputSnapshot,
    ) -> (bool, bool, bool) {
        let mut consumed = false;
        let mut escape = false;
        let mut enter = false;
        for code in &snapshot.keys_pressed {
            match *code {
                256 => {
                    escape = true;
                    consumed = true;
                }
                257 => {
                    enter = true;
                    consumed = true;
                }
                259 => {
                    query.pop();
                    consumed = true;
                }
                32 => {
                    if query.chars().count() < 96 {
                        query.push(' ');
                    }
                    consumed = true;
                }
                45 | 46 | 95 => {
                    if query.chars().count() < 96 {
                        if let Some(ch) = char::from_u32(*code as u32) {
                            query.push(ch);
                        }
                    }
                    consumed = true;
                }
                48..=57 | 65..=90 => {
                    if query.chars().count() < 96 {
                        let ch = char::from_u32(*code as u32).unwrap_or('a');
                        let out = if (65..=90).contains(code) {
                            ch.to_ascii_lowercase()
                        } else {
                            ch
                        };
                        query.push(out);
                    }
                    consumed = true;
                }
                _ => {}
            }
        }
        (consumed, escape, enter)
    }

    fn handle_session_comment_keys(&mut self, snapshot: &threetone::input::InputSnapshot) -> bool {
        if !self.session_panel.open || !self.session_panel.comment_edit_active {
            return false;
        }
        let mut consumed = false;
        for code in &snapshot.keys_pressed {
            match *code {
                256 => {
                    // Escape
                    self.session_panel.comment_edit_active = false;
                    consumed = true;
                }
                257 | 335 => {
                    // Enter / KP Enter
                    self.session_panel_add_review_comment();
                    return true;
                }
                259 => {
                    // Backspace
                    self.session_panel_comment_backspace();
                    consumed = true;
                }
                32 => {
                    // Space
                    self.session_panel_comment_push_char(' ');
                    consumed = true;
                }
                45 | 46 | 44 | 58 | 59 | 95 | 39 => {
                    if let Some(ch) = char::from_u32(*code as u32) {
                        self.session_panel_comment_push_char(ch);
                    }
                    consumed = true;
                }
                48..=57 | 65..=90 => {
                    let ch = char::from_u32(*code as u32).unwrap_or('a');
                    let out = if (65..=90).contains(code) {
                        ch.to_ascii_lowercase()
                    } else {
                        ch
                    };
                    self.session_panel_comment_push_char(out);
                    consumed = true;
                }
                _ => {}
            }
        }
        consumed
    }

    fn handle_materials_edit_keys(&mut self, snapshot: &threetone::input::InputSnapshot) -> bool {
        if self.materials.edit_field.is_none() {
            return false;
        }
        let (consumed, escape, enter) =
            Self::edit_story_text(&mut self.materials.edit_buffer, snapshot);
        if escape {
            self.materials.cancel_edit();
            self.status = "Edit cancelled".to_string();
        } else if enter {
            match self.materials.apply_edit() {
                Ok(()) => {
                    self.status = "Material updated".to_string();
                }
                Err(error) => {
                    self.materials.set_status(false, error.clone());
                    self.status = "Material edit failed".to_string();
                    self.log_error(error);
                }
            }
        }
        consumed
    }

    fn handle_story_edit_keys(&mut self, snapshot: &threetone::input::InputSnapshot) -> bool {
        if self.story.edit_field.is_none() {
            return false;
        }
        let (consumed, escape, enter) =
            Self::edit_story_text(&mut self.story.edit_buffer, snapshot);
        if escape {
            self.story.cancel_edit();
            self.status = "Редактирование сценария отменено".to_string();
        } else if enter {
            match self.story.apply_edit() {
                Ok(()) => {
                    self.status = "Поле сценария обновлено".to_string();
                }
                Err(error) => {
                    self.story.last_error = Some(error.clone());
                    self.status = "Ошибка редактирования сценария".to_string();
                    self.log_error(error);
                }
            }
        }
        consumed
    }

    /// Handle keyboard shortcuts from an input snapshot.
    pub fn handle_shortcuts(&mut self, snapshot: &threetone::input::InputSnapshot) {
        let ctrl = snapshot
            .keys_down
            .iter()
            .any(|code| *code == KEY_CTRL_LEFT || *code == KEY_CTRL_RIGHT);
        let shift = snapshot
            .keys_down
            .iter()
            .any(|code| *code == KEY_SHIFT_LEFT || *code == KEY_SHIFT_RIGHT);
        let pressed = |code: i32| snapshot.keys_pressed.contains(&code);
        if self.project_manager.open {
            if pressed(KEY_ESCAPE) {
                self.close_project_manager();
            }
            return;
        }
        if self.session_panel.open {
            if pressed(KEY_ESCAPE) {
                self.close_session_panel();
            }
            return;
        }
        if ctrl && pressed(KEY_F) {
            self.global_search_active = !self.global_search_active;
            if self.global_search_active {
                self.global_search.clear();
                self.outliner_search_active = false;
            }
            return;
        }
        if ctrl && pressed(KEY_S) {
            self.execute_command(EditorCommand::Save);
            return;
        }
        if ctrl && pressed(KEY_L) {
            self.execute_command(EditorCommand::Open);
            return;
        }
        if ctrl && pressed(KEY_N) {
            self.execute_command(EditorCommand::New);
            return;
        }
        if ctrl && pressed(KEY_Z) {
            if shift {
                let _ = self.redo();
            } else {
                let _ = self.undo();
            }
            return;
        }
        if ctrl && pressed(KEY_Y) {
            let _ = self.redo();
            return;
        }
        if self.handle_global_search_keys(snapshot) {
            return;
        }
        if self.handle_outliner_search_keys(snapshot) {
            return;
        }
        if self.handle_session_comment_keys(snapshot) {
            return;
        }
        if self.handle_story_edit_keys(snapshot) {
            return;
        }
        if self.handle_materials_edit_keys(snapshot) {
            return;
        }
        if !ctrl && self.viewport_drag.is_none() {
            if pressed(KEY_Q) {
                self.set_viewport_tool(ViewportTool::Select);
            }
            if pressed(KEY_W) {
                self.set_viewport_tool(ViewportTool::Move);
            }
            if pressed(KEY_E) {
                self.set_viewport_tool(ViewportTool::Rotate);
            }
            if pressed(KEY_R) {
                self.set_viewport_tool(ViewportTool::Scale);
            }
            if pressed(KEY_L) {
                self.toggle_transform_space();
            }
        }
        if pressed(KEY_F) && !self.viewport_drag_active() {
            self.focus_selected();
        }
        if pressed(KEY_F5) {
            let label = self.lang.s().report_validate;
            let ok = self.run_validate(label);
            if ok {
                self.viewport.running = true;
                self.viewport.paused = false;
            }
        }
        if pressed(KEY_SPACE) {
            self.execute_command(EditorCommand::Pause);
        }
        if pressed(KEY_DELETE) {
            let _ = self.delete_selection();
        }
        if pressed(KEY_TAB) {
            self.cycle_panel(shift);
        }
        for (index, panel) in Panel::ALL.into_iter().take(6).enumerate() {
            if pressed(KEY_1 + index as i32) {
                self.focus_panel(panel);
            }
        }
        if pressed(KEY_7) {
            self.execute_command(EditorCommand::Theme);
        }
        if pressed(KEY_F6) {
            self.focus_panel(Panel::Location);
            if !self.location.active {
                self.location_toggle_active();
            }
        }
        if pressed(KEY_F7) {
            self.focus_panel(Panel::Rigging);
        }
        if pressed(KEY_HOME) && !self.viewport_drag_active() {
            self.reset_viewport_camera();
        }
        if pressed(KEY_ESCAPE) {
            if self.viewport_drag.is_some() {
                self.cancel_viewport_drag();
            } else if matches!(
                self.graph_interaction,
                GraphInteraction::NodeDrag { .. }
                    | GraphInteraction::Marquee
                    | GraphInteraction::LinkDrag
                    | GraphInteraction::Pan { .. }
            ) || self.dock.is_dragging()
            {
                self.cancel_graph_interaction();
                if self.dock.is_dragging() {
                    let _ = self.dock.cancel_drag();
                }
                self.status = self.lang.s().status_cancelled.to_string();
            } else if self.history_batch_depth() > 0 {
                let _ = self.cancel_history_batch();
            } else {
                self.execute_command(EditorCommand::Quit);
            }
        }
    }

    // -- Location / environment kit actions ---------------------------------

    fn location_message(&self, ru: &str, en: &str) -> String {
        match self.lang {
            Lang::Ru => ru.to_string(),
            Lang::En => en.to_string(),
        }
    }

    /// Toggle the 3D viewport location preview (generates a default scene if needed).
    pub fn location_toggle_active(&mut self) {
        self.discard_viewport_drag();
        self.hovered_object = None;
        self.hover_query = None;
        let was_active = self.location.active;
        self.location.toggle_active();
        if self.location.active && !was_active {
            // Frame the whole courtyard from a twilight three-quarter overview.
            self.viewport.yaw = 0.72;
            self.viewport.pitch = 0.40;
            self.viewport.distance = 18.5;
            self.viewport.target = [0.0, 1.3, 0.0];
        }
        let message = self.location_message(
            "локация: предпросмотр переключён",
            "location: preview toggled",
        );
        self.log_info(&message);
        self.status = message;
    }

    /// Regenerate the current preset/seed.
    pub fn location_generate(&mut self) {
        if self.session_host_only_blocked() {
            return;
        }
        self.discard_viewport_drag();
        self.hovered_object = None;
        self.hover_query = None;
        let preset = self.location.preset;
        let seed = self.location.seed;
        let before = EditorSnapshot::Location(self.location_snapshot());
        match self.location.regenerate(preset, seed) {
            Ok(()) => {
                if self.session.is_some() {
                    let _ = self.apply_session_generated_scene(
                        before,
                        EditorEditKind::LocationGenerate,
                        ("ошибка генерации локации", "location generation failed"),
                    );
                    return;
                }
                let after = EditorSnapshot::Location(self.location_snapshot());
                if !self.record_edit_or_log(EditorEditKind::LocationGenerate, before, after) {
                    return;
                }
                self.sync_location_selection_after_scene_change();
                let text = self.location.last_message.clone();
                self.log_info(&text);
                self.status = text;
            }
            Err(error) => {
                let text =
                    self.location_message("ошибка генерации локации", "location generation failed");
                self.log_error(format!("{text}: {error}"));
                self.status = text;
            }
        }
    }

    /// Cycle to the next location preset and regenerate.
    pub fn location_cycle_preset(&mut self) {
        if self.session_host_only_blocked() {
            return;
        }
        self.discard_viewport_drag();
        self.hovered_object = None;
        self.hover_query = None;
        let before = EditorSnapshot::Location(self.location_snapshot());
        match self.location.cycle_preset() {
            Ok(()) => {
                if self.session.is_some() {
                    let _ = self.apply_session_generated_scene(
                        before,
                        EditorEditKind::LocationPreset,
                        ("пресет локации отклонён", "location preset rejected"),
                    );
                    return;
                }
                let after = EditorSnapshot::Location(self.location_snapshot());
                if !self.record_edit_or_log(EditorEditKind::LocationPreset, before, after) {
                    return;
                }
                self.sync_location_selection_after_scene_change();
                let text = self.location.last_message.clone();
                self.log_info(&text);
                self.status = text;
            }
            Err(error) => {
                let text =
                    self.location_message("пресет локации отклонён", "location preset rejected");
                self.log_error(format!("{text}: {error}"));
                self.status = text;
            }
        }
    }

    /// Nudge the location generator seed and regenerate.
    pub fn location_nudge_seed(&mut self, delta: i64) {
        if self.session_host_only_blocked() {
            return;
        }
        self.discard_viewport_drag();
        self.hovered_object = None;
        self.hover_query = None;
        let before = EditorSnapshot::Location(self.location_snapshot());
        match self.location.nudge_seed(delta) {
            Ok(()) => {
                if self.session.is_some() {
                    let _ = self.apply_session_generated_scene(
                        before,
                        EditorEditKind::LocationSeed,
                        ("seed локации отклонён", "location seed rejected"),
                    );
                    return;
                }
                let after = EditorSnapshot::Location(self.location_snapshot());
                if !self.record_edit_or_log(EditorEditKind::LocationSeed, before, after) {
                    return;
                }
                self.sync_location_selection_after_scene_change();
                let text = self.location.last_message.clone();
                self.log_info(&text);
                self.status = text;
            }
            Err(error) => {
                let text = self.location_message("seed локации отклонён", "location seed rejected");
                self.log_error(format!("{text}: {error}"));
                self.status = text;
            }
        }
    }

    fn apply_session_generated_scene(
        &mut self,
        before: EditorSnapshot,
        kind: EditorEditKind,
        failure_prefix: (&str, &str),
    ) -> bool {
        let lang = self.lang;
        let Some(scene) = self.location.scene.clone() else {
            let text = self.location_message(failure_prefix.0, failure_prefix.1);
            self.log_error(&text);
            self.status = text;
            return false;
        };
        let now_ms = self.session_clock_ms;
        let result = match self.session.as_mut() {
            Some(session) => session.replace_document_local(scene, now_ms),
            None => Ok(0),
        };
        if let Err(error) = result {
            if let EditorSnapshot::Location(snapshot) = &before {
                self.restore_location_snapshot(snapshot);
            }
            let prefix = self.location_message(failure_prefix.0, failure_prefix.1);
            let text = lang::msg_with_error(lang, &prefix, &error.localized(lang));
            self.log_error(&text);
            self.status = text;
            return false;
        }
        self.selection = SceneSelection::None;
        self.location.selected = 0;
        self.workspace_selections[self.workspace.index()] = SceneSelection::None;
        let after = EditorSnapshot::Location(self.location_snapshot());
        if !self.record_edit_or_log(kind, before, after) {
            return false;
        }
        self.dirty = true;
        self.hover_query = None;
        let text = self.location.last_message.clone();
        self.log_info(&text);
        self.status = text;
        true
    }

    fn sync_location_selection_after_scene_change(&mut self) {
        let had_selection = matches!(self.selection, SceneSelection::LocationObject(_));
        if !had_selection && self.workspace != Workspace::Location {
            return;
        }
        match self.location.scene() {
            Some(scene) if !scene.objects.is_empty() => {
                let index = self.location.selected.min(scene.objects.len() - 1);
                self.location.selected = index;
                self.selection = SceneSelection::LocationObject(index);
            }
            _ => {
                self.location.selected = 0;
                if had_selection || self.workspace == Workspace::Location {
                    self.selection = SceneSelection::None;
                }
            }
        }
        self.workspace_selections[self.workspace.index()] = self.selection;
    }

    /// Select the previous/next object of the location.
    pub fn location_select_step(&mut self, delta: i32) {
        self.discard_viewport_drag();
        self.location.select_step(delta);
        self.sync_location_selection_after_scene_change();
        if let Some(object) = self.location.selected_object() {
            let id = object.id.clone();
            let module = object.module.label_ru();
            let text = format!(
                "{}: {id} ({module})",
                self.location_message("объект", "object")
            );
            self.log_info(&text);
            self.status = text;
        }
    }

    /// Edit one parameter of the selected location object (transactional).
    pub fn location_adjust_selected(&mut self, field: LocationParamField, value: f32) {
        self.discard_viewport_drag();
        if self.session.is_some() {
            let lang = self.lang;
            let Some(scene) = self.location.scene.as_ref() else {
                let prefix =
                    self.location_message("параметр объекта отклонён", "object parameter rejected");
                let detail = lang.s().location_no_scene.to_string();
                let text = lang::msg_with_error(lang, &prefix, &detail);
                self.log_error(&text);
                self.status = text;
                return;
            };
            if scene.objects.is_empty() {
                let text =
                    self.location_message("параметр объекта отклонён", "object parameter rejected");
                self.log_error(format!("{text}: {}", lang.s().location_no_scene));
                self.status = text;
                return;
            }
            let index = self.location.selected % scene.objects.len();
            let object_id = match scene.objects.get(index) {
                Some(object) => object.id.clone(),
                None => return,
            };
            let before_scene = self.location.scene.clone();
            let before = EditorSnapshot::Location(self.location_snapshot());
            if self.session_begin_lease(&object_id).is_err() {
                return;
            }
            if let Err(error) = self.location.adjust_selected(field, value) {
                let now_ms = self.session_clock_ms;
                if let Some(session) = self.session.as_mut() {
                    session.release_local_lease(&object_id, now_ms);
                }
                let prefix =
                    self.location_message("параметр объекта отклонён", "object parameter rejected");
                let text = lang::msg_with_error(lang, &prefix, &error);
                self.log_error(&text);
                self.status = text;
                return;
            }
            let params = self
                .location
                .scene()
                .and_then(|scene| scene.objects.get(index))
                .map(|object| object.params.clone());
            let Some(params) = params else {
                return;
            };
            let op = LocationOp::SetObjectConfig {
                object_id: object_id.clone(),
                scale: matches!(field, LocationParamField::Scale).then_some(params.scale),
                moss: matches!(field, LocationParamField::Moss).then_some(params.moss),
                glow: matches!(field, LocationParamField::Glow).then_some(params.glow),
                variant: matches!(field, LocationParamField::Variant).then_some(params.variant),
            };
            let Some(before_scene) = before_scene else {
                return;
            };
            if self
                .session_commit_local_op(op, &before_scene, true)
                .is_err()
            {
                self.rebuild_session_display(None);
                return;
            }
            let after = EditorSnapshot::Location(self.location_snapshot());
            if !self.record_edit_or_log(EditorEditKind::LocationAdjust, before, after) {
                return;
            }
            let text = self.location.last_message.clone();
            self.log_info(&text);
            self.status = text;
            return;
        }
        let before = EditorSnapshot::Location(self.location_snapshot());
        match self.location.adjust_selected(field, value) {
            Ok(()) => {
                let after = EditorSnapshot::Location(self.location_snapshot());
                if !self.record_edit_or_log(EditorEditKind::LocationAdjust, before, after) {
                    return;
                }
                let text = self.location.last_message.clone();
                self.log_info(&text);
                self.status = text;
            }
            Err(error) => {
                let text =
                    self.location_message("параметр объекта отклонён", "object parameter rejected");
                self.log_error(format!("{text}: {error}"));
                self.status = text;
            }
        }
    }

    fn report_location_load_failure(&mut self, error: &str) {
        let lang = self.lang;
        let prefix = self.location_message("ошибка загрузки локации", "location load failed");
        let text = lang::msg_with_error(lang, &prefix, error);
        self.location.last_message = text.clone();
        self.location.last_ok = false;
        self.log_error(&text);
        self.status = text;
    }

    fn finish_location_load(&mut self, before: EditorSnapshot) {
        let after = EditorSnapshot::Location(self.location_snapshot());
        if !self.record_edit_or_log(EditorEditKind::LocationLoad, before, after) {
            return;
        }
        self.sync_location_selection_after_scene_change();
        let text = self.location.last_message.clone();
        self.log_info(&text);
        self.status = text;
    }

    /// Save the current native location scene to its path.
    ///
    /// Always writes canonical OGON (`*.native.ogon`); a `.json` target is
    /// rejected with a localized error because JSON is an external format. The
    /// file is replaced atomically via a temporary file and rename, and
    /// validation failures leave any existing destination untouched.
    pub fn location_save(&mut self) {
        let lang = self.lang;
        if let Some(session) = self.session.as_ref() {
            if !session.is_host() {
                let text = lang::msg_session_guest_save_host(lang);
                self.location.last_message = text.clone();
                self.location.last_ok = true;
                self.log_info(&text);
                self.status = text;
                return;
            }
            let scene = session.canonical_scene();
            let revision = session.revision();
            let Some(scene) = scene else {
                let text = lang.s().location_no_scene.to_string();
                self.log_error(&text);
                self.status = text;
                return;
            };
            let path = self.location_path();
            match self.write_scene_ogon(&scene, &path) {
                Ok(()) => {
                    let now_ms = self.session_clock_ms;
                    if let Some(session) = self.session.as_mut() {
                        session.mark_host_saved(revision, path.clone(), now_ms);
                    }
                    self.location.path.clone_from(&path);
                    let text =
                        lang::msg_session_saved_manual(lang, &path.display().to_string(), revision);
                    self.location.last_message = text.clone();
                    self.location.last_ok = true;
                    self.log_info(&text);
                    self.status = text;
                }
                Err(error) => {
                    let prefix =
                        self.location_message("ошибка сохранения локации", "location save failed");
                    let text = lang::msg_with_error(lang, &prefix, &error);
                    self.location.last_message = text.clone();
                    self.location.last_ok = false;
                    self.log_error(&text);
                    self.status = text;
                }
            }
            return;
        }
        let path = self.location.path.clone();
        let result = ensure_scene_save_format(&path, lang)
            .and_then(|format| self.location.save_to(&path).map(|()| format));
        match result {
            Ok(format) => {
                let text =
                    lang::msg_location_saved(lang, format.label(), &path.display().to_string());
                self.location.path = path;
                self.location.last_message = text.clone();
                self.location.last_ok = true;
                self.log_info(&text);
                self.status = text;
            }
            Err(error) => {
                let prefix =
                    self.location_message("ошибка сохранения локации", "location save failed");
                let text = lang::msg_with_error(lang, &prefix, &error);
                self.location.last_message = text.clone();
                self.location.last_ok = false;
                self.log_error(&text);
                self.status = text;
            }
        }
    }

    /// Load the native location scene from its path.
    ///
    /// Only OGON scenes are accepted (`.ogon` extension or `#!ogon` header) and
    /// parsed with [`NativeScene::from_ogon_str`]. `.json` files or JSON content
    /// are rejected with a localized error hinting at external CLI conversion,
    /// and invalid scenes are rejected without mutating the current scene, seed,
    /// selection or history.
    pub fn location_load(&mut self) {
        self.discard_viewport_drag();
        self.hovered_object = None;
        self.hover_query = None;
        let lang = self.lang;
        let path = self.location.path.clone();
        let before = EditorSnapshot::Location(self.location_snapshot());
        let (format, _text) = match load_location_scene_source(&path, lang) {
            Ok(source) => source,
            Err(error) => {
                self.report_location_load_failure(&error);
                return;
            }
        };
        match self.location.load_from(&path) {
            Ok(()) => {
                let (name, count) = self.location.scene.as_ref().map_or_else(
                    || (String::new(), 0),
                    |scene| (scene.name.clone(), scene.objects.len()),
                );
                self.location.last_message =
                    lang::msg_location_loaded(lang, format.label(), &name, count);
                self.location.last_ok = true;
                self.finish_location_load(before);
            }
            Err(error) => {
                let text = lang::msg_location_parse(lang, format.label(), &error);
                self.report_location_load_failure(&text);
            }
        }
    }

    // -- Rigging actions ----------------------------------------------------

    /// Last built skinning preview on engine `SkeletonAsset`/`MeshAsset`.
    #[must_use]
    pub fn rigging_preview(&self) -> Option<&RigPreview> {
        self.rig_preview.as_ref()
    }

    fn rigging_batch_label(&self, ru: &'static str, en: &'static str) -> &'static str {
        match self.lang {
            Lang::Ru => ru,
            Lang::En => en,
        }
    }

    fn build_rig_preview(&self, source: &RigPreviewSource) -> Result<RigPreview, RigPreviewError> {
        match source {
            RigPreviewSource::Synthetic => RigPreview::build_synthetic(&self.rigging),
            RigPreviewSource::Native(path) => RigPreview::load_native(path, &self.rigging),
        }
    }

    fn report_rig_preview_error(&mut self, error: &RigPreviewError, clear_preview: bool) {
        if clear_preview {
            self.rig_preview = None;
        }
        let text = lang::msg_rigging_preview_error(self.lang, &error.to_string());
        self.rigging.last_message = text.clone();
        self.rigging.last_ok = false;
        self.log_error(&text);
        self.status = text;
    }

    fn accept_rig_preview(&mut self, preview: RigPreview, loaded_native: Option<&Path>) {
        let text = match loaded_native {
            Some(path) => {
                let path_text = path.display().to_string();
                lang::msg_rigging_preview_native_loaded(self.lang, &path_text, preview.checksum())
            }
            None => {
                lang::msg_rigging_preview_ok(self.lang, preview.source_label(), preview.checksum())
            }
        };
        self.rigging.last_message = text.clone();
        self.rigging.last_ok = true;
        self.rig_preview = Some(preview);
        self.log_info(&text);
        self.status = text;
    }

    /// Rebuild the skinning preview from the currently selected source.
    ///
    /// # Errors
    ///
    /// Returns [`RigPreviewError`] when the edited skeleton/weights or the
    /// selected native asset cannot be converted/skinned; the preview is
    /// cleared and the localized error is logged/statused.
    pub fn rigging_preview_build(&mut self) -> Result<(), RigPreviewError> {
        let source = self.rigging.preview_source.clone();
        match self.build_rig_preview(&source) {
            Ok(preview) => {
                self.accept_rig_preview(preview, None);
                Ok(())
            }
            Err(error) => {
                self.report_rig_preview_error(&error, true);
                Err(error)
            }
        }
    }

    /// Switch the preview to the deterministic synthetic skeleton/mesh and
    /// rebuild it. On failure the previous source and preview stay untouched.
    ///
    /// # Errors
    ///
    /// Returns [`RigPreviewError`] when the synthetic skeleton/mesh cannot be
    /// validated or skinned.
    pub fn rigging_use_synthetic_preview(&mut self) -> Result<(), RigPreviewError> {
        let source = RigPreviewSource::Synthetic;
        match self.build_rig_preview(&source) {
            Ok(preview) => {
                self.rigging.preview_source = source;
                self.accept_rig_preview(preview, None);
                Ok(())
            }
            Err(error) => {
                self.report_rig_preview_error(&error, false);
                Err(error)
            }
        }
    }

    /// Load a real native asset into the preview. On failure the previous
    /// preview source and built preview remain unchanged; the error is logged.
    ///
    /// # Errors
    ///
    /// Returns [`RigPreviewError`] for I/O, parse, missing-skin, skeleton,
    /// mesh, or skinning failures.
    pub fn rigging_load_native_preview(&mut self, path: &Path) -> Result<(), RigPreviewError> {
        let source = RigPreviewSource::Native(path.to_path_buf());
        match self.build_rig_preview(&source) {
            Ok(preview) => {
                self.rigging.preview_source = source;
                self.accept_rig_preview(preview, Some(path));
                Ok(())
            }
            Err(error) => {
                self.report_rig_preview_error(&error, false);
                Err(error)
            }
        }
    }

    /// Validate the skeleton and skin weights, logging a localized status.
    ///
    /// # Errors
    ///
    /// Returns [`RigError`] when validation fails.
    pub fn rigging_validate(&mut self) -> Result<(), RigError> {
        match self.rigging.validate() {
            Ok(()) => {
                let text = lang::msg_rigging_validate_ok(
                    self.lang,
                    self.rigging.skeleton.len(),
                    self.rigging.preview_count(),
                );
                self.rigging.last_message = text.clone();
                self.rigging.last_ok = true;
                self.log_info(&text);
                self.status = text;
                Ok(())
            }
            Err(error) => {
                let text = lang::msg_rigging_error(self.lang, &error.to_string());
                self.rigging.last_message = text.clone();
                self.rigging.last_ok = false;
                self.log_error(&text);
                self.status = text;
                Err(error)
            }
        }
    }

    /// Add a joint to the rigging skeleton and record it in the edit history.
    ///
    /// # Errors
    ///
    /// Returns [`RigError`] when the joint or hierarchy is invalid, a rigging
    /// limit is exceeded, or the history entry cannot be recorded (the rigging
    /// state is restored on failure).
    pub fn rigging_add_joint(&mut self, joint: Joint) -> Result<usize, RigError> {
        let before = self.rigging_snapshot();
        let index = self.rigging.skeleton.add_joint(joint)?;
        self.rigging.last_message = format!("добавлен сустав #{index}");
        self.rigging.last_ok = true;
        let after = self.rigging_snapshot();
        self.commit_edit(
            EditorEditKind::RiggingAddJoint,
            EditorSnapshot::Rigging(before),
            EditorSnapshot::Rigging(after),
        )
        .map_err(|error| RigError::HistoryFailed(error.to_string()))?;
        self.rig_preview = None;
        Ok(index)
    }

    /// Add a deterministic child joint under the selected joint (or the last
    /// joint when nothing is selected).
    ///
    /// # Errors
    ///
    /// Returns [`RigError`] when the generated joint or hierarchy is invalid,
    /// a limit is exceeded, or the history entry cannot be recorded.
    pub fn rigging_add_child_joint(&mut self) -> Result<usize, RigError> {
        let existing = self.rigging.skeleton.len();
        let parent = if existing == 0 {
            None
        } else {
            let selected = self
                .rigging
                .selected_joint
                .filter(|index| *index < existing)
                .unwrap_or(existing - 1);
            Some(selected)
        };
        let name = format!("joint_{existing}");
        let translation = if parent.is_some() {
            [0.0, 0.6, 0.0]
        } else {
            [0.0, 0.0, 0.0]
        };
        let joint = Joint::new(name, parent, translation, [0.0, 0.0, 0.0, 1.0])?;
        self.rigging_add_joint(joint)
    }

    /// Add a deterministic chain of joints as one atomic batch edit.
    ///
    /// # Errors
    ///
    /// Returns [`RigError`] when a joint cannot be added/recorded; all edits
    /// from the batch are reverted on failure.
    pub fn rigging_add_chain_batch(&mut self) -> Result<usize, RigError> {
        const CHAIN_LEN: usize = 3;
        let label = self.rigging_batch_label("цепочка суставов", "joint chain");
        self.begin_history_batch(label)
            .map_err(|error| RigError::HistoryFailed(error.to_string()))?;
        let result = (|| -> Result<usize, RigError> {
            let existing = self.rigging.skeleton.len();
            let mut parent = if existing == 0 {
                None
            } else {
                Some(
                    self.rigging
                        .selected_joint
                        .filter(|index| *index < existing)
                        .unwrap_or(existing - 1),
                )
            };
            let mut last_index = 0usize;
            for _ in 0..CHAIN_LEN {
                let next_index = self.rigging.skeleton.len();
                let name = format!("joint_{next_index}");
                let translation = if parent.is_some() {
                    [0.0, 0.6, 0.0]
                } else {
                    [0.0, 0.0, 0.0]
                };
                let joint = Joint::new(name, parent, translation, [0.0, 0.0, 0.0, 1.0])?;
                let index = self.rigging_add_joint(joint)?;
                last_index = index;
                parent = Some(index);
            }
            Ok(last_index)
        })();
        match result {
            Ok(last_index) => match self.end_history_batch() {
                Ok(_) => {
                    let _ = self.rigging_select_joint(Some(last_index));
                    let text = lang::msg_rigging_chain_added(self.lang, CHAIN_LEN);
                    self.rigging.last_message = text.clone();
                    self.rigging.last_ok = true;
                    self.log_info(&text);
                    self.status = text;
                    self.rig_preview = None;
                    Ok(CHAIN_LEN)
                }
                Err(error) => {
                    let _ = self.cancel_history_batch();
                    Err(RigError::HistoryFailed(error.to_string()))
                }
            },
            Err(error) => {
                let cancel = self.cancel_history_batch();
                if let Err(cancel_error) = cancel {
                    return Err(RigError::HistoryFailed(format!(
                        "{error}; отмена группы: {cancel_error}"
                    )));
                }
                Err(error)
            }
        }
    }

    /// Assign validated skin weights to a vertex (transactional undoable edit).
    ///
    /// # Errors
    ///
    /// Returns [`RigError`] for invalid influences/weights/limits or when the
    /// history entry cannot be recorded (state is restored on failure).
    pub fn rigging_assign_weights(
        &mut self,
        vertex: usize,
        influences: Vec<Weight>,
        normalize: bool,
    ) -> Result<(), RigError> {
        let before = self.rigging_snapshot();
        self.rigging.assign_weights(vertex, influences, normalize)?;
        let after = self.rigging_snapshot();
        self.commit_edit(
            EditorEditKind::RiggingWeights,
            EditorSnapshot::Rigging(before),
            EditorSnapshot::Rigging(after),
        )
        .map_err(|error| RigError::HistoryFailed(error.to_string()))?;
        self.rig_preview = None;
        Ok(())
    }

    /// Paint the weight of `joint` on `vertex` toward `amount` and record it.
    /// Returns `true` when the stored weights actually changed.
    ///
    /// # Errors
    ///
    /// Returns [`RigError`] for invalid joint/amount/limits or when the
    /// history entry cannot be recorded (state is restored on failure).
    pub fn rigging_paint_weight(
        &mut self,
        vertex: usize,
        joint: usize,
        amount: f32,
    ) -> Result<bool, RigError> {
        let before = self.rigging_snapshot();
        self.rigging.paint_weights(vertex, joint, amount, true)?;
        let after = self.rigging_snapshot();
        if before.weights == after.weights {
            self.rigging.last_message = before.last_message;
            self.rigging.last_ok = before.last_ok;
            return Ok(false);
        }
        self.commit_edit(
            EditorEditKind::RiggingWeights,
            EditorSnapshot::Rigging(before),
            EditorSnapshot::Rigging(after),
        )
        .map_err(|error| RigError::HistoryFailed(error.to_string()))?;
        self.rig_preview = None;
        Ok(true)
    }

    /// Assign deterministic rigid auto-weights to the first preview vertices as
    /// one atomic batch edit. Returns the number of assigned vertices.
    ///
    /// # Errors
    ///
    /// Returns [`RigError`] when the skeleton is empty, a limit is exceeded, or
    /// the batch cannot be committed; all edits are reverted on failure.
    pub fn rigging_auto_weights_batch(&mut self) -> Result<usize, RigError> {
        let joint_count = self.rigging.skeleton.len();
        if joint_count == 0 {
            return Err(RigError::InvalidHierarchy);
        }
        if self.rigging.max_influences == 0 {
            return Err(RigError::InvalidValue {
                context: "max_influences",
            });
        }
        let mut pending: Vec<(usize, Weight)> = Vec::new();
        for vertex in 0..16usize {
            let joint = if joint_count > 1 {
                (vertex / 4) % joint_count
            } else {
                0
            };
            let desired = [Weight { joint, value: 1.0 }];
            let current_matches = self.rigging.weights.get(vertex).is_some_and(|entry| {
                entry.influences().len() == 1
                    && entry.influences()[0].joint == joint
                    && (entry.influences()[0].value - 1.0).abs() < 1e-6
            });
            if !current_matches {
                pending.push((vertex, desired[0]));
            }
        }
        if pending.is_empty() {
            return Ok(0);
        }
        let label = self.rigging_batch_label("авто-веса", "auto weights");
        self.begin_history_batch(label)
            .map_err(|error| RigError::HistoryFailed(error.to_string()))?;
        let mut assigned = 0usize;
        for (vertex, weight) in pending {
            match self.rigging_assign_weights(vertex, vec![weight], false) {
                Ok(()) => assigned += 1,
                Err(error) => {
                    let cancel = self.cancel_history_batch();
                    if let Err(cancel_error) = cancel {
                        return Err(RigError::HistoryFailed(format!(
                            "{error}; отмена группы: {cancel_error}"
                        )));
                    }
                    return Err(error);
                }
            }
        }
        match self.end_history_batch() {
            Ok(_) => {
                let text = lang::msg_rigging_auto_weights(self.lang, assigned);
                self.rigging.last_message = text.clone();
                self.rigging.last_ok = true;
                self.log_info(&text);
                self.status = text;
                self.rig_preview = None;
                Ok(assigned)
            }
            Err(error) => {
                let _ = self.cancel_history_batch();
                Err(RigError::HistoryFailed(error.to_string()))
            }
        }
    }

    /// Normalize all skin weights; returns `true` when weights actually changed.
    ///
    /// # Errors
    ///
    /// Returns [`RigError`] when the history entry cannot be recorded (the
    /// rigging state is restored on failure).
    pub fn rigging_normalize_weights(&mut self) -> Result<bool, RigError> {
        let before = self.rigging_snapshot();
        self.rigging.normalize_all();
        let after = self.rigging_snapshot();
        if before.weights == after.weights {
            self.rigging.last_message = before.last_message;
            self.rigging.last_ok = before.last_ok;
            return Ok(false);
        }
        self.commit_edit(
            EditorEditKind::RiggingNormalize,
            EditorSnapshot::Rigging(before),
            EditorSnapshot::Rigging(after),
        )
        .map_err(|error| RigError::HistoryFailed(error.to_string()))?;
        self.rig_preview = None;
        Ok(true)
    }

    /// Change the maximum skin influence limit as an undoable edit.
    /// Returns `true` when the limit changed.
    ///
    /// # Errors
    ///
    /// Returns [`RigError`] for limits outside `1..=MAX_INFLUENCES` or when the
    /// history entry cannot be recorded.
    pub fn rigging_set_max_influences(&mut self, limit: usize) -> Result<bool, RigError> {
        if self.rigging.max_influences == limit {
            self.rigging.set_max_influences(limit)?;
            return Ok(false);
        }
        let before = self.rigging_snapshot();
        self.rigging.set_max_influences(limit)?;
        let after = self.rigging_snapshot();
        self.commit_edit(
            EditorEditKind::RiggingMaxInfluences,
            EditorSnapshot::Rigging(before),
            EditorSnapshot::Rigging(after),
        )
        .map_err(|error| RigError::HistoryFailed(error.to_string()))?;
        self.rig_preview = None;
        Ok(true)
    }

    /// Toggle joint limits on the selected rigging joint as an undoable edit.
    ///
    /// # Errors
    ///
    /// Returns [`RigError`] when no joint is selected or the history entry
    /// cannot be recorded.
    pub fn rigging_toggle_selected_limits(&mut self) -> Result<bool, RigError> {
        let Some(index) = self.rigging.selected_joint else {
            return Err(RigError::InvalidValue {
                context: "selected_joint",
            });
        };
        let before = self.rigging_snapshot();
        let mut after_state = before.clone();
        let current = after_state
            .skeleton
            .joint(index)
            .ok_or(RigError::IndexOutOfRange {
                index,
                limit: after_state.skeleton.len(),
            })?
            .clone();
        let enabled = !current.limits_enabled();
        let mut limits = current.limits;
        limits.enabled = enabled;
        if enabled
            && is_zero_vec3(limits.min_euler)
            && is_zero_vec3(limits.max_euler)
            && is_zero_vec3(limits.min_trans)
            && is_zero_vec3(limits.max_trans)
        {
            limits.min_euler = [-90.0, -90.0, -90.0];
            limits.max_euler = [90.0, 90.0, 90.0];
            limits.min_trans = [-1.0, -1.0, -1.0];
            limits.max_trans = [1.0, 1.0, 1.0];
        }
        let joint_count = after_state.skeleton.len();
        let joint = after_state
            .skeleton
            .joint_mut(index)
            .ok_or(RigError::IndexOutOfRange {
                index,
                limit: joint_count,
            })?;
        joint.set_limits(limits)?;
        after_state.last_message = lang::msg_rigging_limits_toggled(self.lang, index, enabled);
        after_state.last_ok = true;
        self.commit_edit_execute(
            EditorEditKind::RiggingLimits,
            EditorSnapshot::Rigging(before),
            EditorSnapshot::Rigging(after_state),
        )
        .map_err(|error| RigError::HistoryFailed(error.to_string()))?;
        self.rig_preview = None;
        Ok(true)
    }

    /// Remove all stored weights from one vertex as an undoable edit.
    /// Returns `true` when the vertex had weights.
    ///
    /// # Errors
    ///
    /// Returns [`RigError`] when the history entry cannot be recorded (state is
    /// restored on failure).
    pub fn rigging_clear_vertex_weights(&mut self, vertex: usize) -> Result<bool, RigError> {
        let before = self.rigging_snapshot();
        let Some(_) = self.rigging.weights.remove(vertex) else {
            return Ok(false);
        };
        self.rigging.last_message = if self.rigging.weights.is_empty() {
            "риггинг: все веса очищены".to_owned()
        } else {
            format!("риггинг: веса вершины {vertex} очищены")
        };
        self.rigging.last_ok = true;
        let after = self.rigging_snapshot();
        self.commit_edit(
            EditorEditKind::RiggingWeights,
            EditorSnapshot::Rigging(before),
            EditorSnapshot::Rigging(after),
        )
        .map_err(|error| RigError::HistoryFailed(error.to_string()))?;
        self.rig_preview = None;
        Ok(true)
    }

    /// Select a rigging joint by index (view selection; not an undoable edit).
    ///
    /// # Errors
    ///
    /// Returns [`RigError::IndexOutOfRange`] when the joint index is out of
    /// bounds.
    pub fn rigging_select_joint(&mut self, index: Option<usize>) -> Result<(), RigError> {
        self.rigging.select_joint(index)
    }

    /// Select a preview vertex for assign/paint operations.
    ///
    /// # Errors
    ///
    /// Returns [`RigError::IndexOutOfRange`] when the vertex index exceeds the
    /// weighted-vertex limit.
    pub fn rigging_select_vertex(&mut self, vertex: usize) -> Result<(), RigError> {
        if vertex >= crate::rigging::MAX_WEIGHTED_VERTICES {
            return Err(RigError::IndexOutOfRange {
                index: vertex,
                limit: crate::rigging::MAX_WEIGHTED_VERTICES,
            });
        }
        self.rigging.vertex = vertex;
        Ok(())
    }

    /// Start/restart ragdoll preview from the current rigging skeleton.
    pub fn rigging_ragdoll_start(&mut self) {
        match self
            .rigging
            .ragdoll
            .start_demo_ragdoll(&self.rigging.skeleton)
        {
            Ok(()) => {
                let joints = self.rigging.skeleton.len();
                let bodies = self
                    .rigging
                    .ragdoll
                    .ragdoll
                    .as_ref()
                    .map_or(0, threetone::ragdoll::Ragdoll::len);
                let text = lang::msg_ragdoll_started(self.lang, joints, bodies);
                self.rigging.ragdoll.last_message = text.clone();
                self.rigging.ragdoll.last_ok = true;
                self.log_info(&text);
                self.status = text;
            }
            Err(error) => {
                let text = lang::msg_ragdoll_error(self.lang, &error);
                self.rigging.ragdoll.last_message = text.clone();
                self.rigging.ragdoll.last_ok = false;
                self.rigging.ragdoll.playing = false;
                self.log_error(&text);
                self.status = text;
            }
        }
    }

    /// Reset active ragdoll to its initial pose.
    pub fn rigging_ragdoll_reset(&mut self) {
        match self.rigging.ragdoll.reset_ragdoll(&self.rigging.skeleton) {
            Ok(()) => {
                let text = lang::msg_ragdoll_reset(self.lang);
                self.rigging.ragdoll.last_message = text.clone();
                self.rigging.ragdoll.last_ok = true;
                self.log_info(&text);
                self.status = text;
            }
            Err(error) => {
                let text = lang::msg_ragdoll_error(self.lang, &error);
                self.rigging.ragdoll.last_message = text.clone();
                self.rigging.ragdoll.last_ok = false;
                self.log_error(&text);
                self.status = text;
            }
        }
    }

    /// Toggle ragdoll play/pause.
    pub fn rigging_ragdoll_toggle_play(&mut self) {
        if self.rigging.ragdoll.ragdoll.is_none() {
            self.rigging_ragdoll_start();
            if self.rigging.ragdoll.ragdoll.is_some() {
                self.rigging.ragdoll.playing = true;
            }
            return;
        }
        self.rigging.ragdoll.playing = !self.rigging.ragdoll.playing;
    }

    /// Step ragdoll by one fixed frame.
    pub fn rigging_ragdoll_step(&mut self) {
        if self.rigging.ragdoll.ragdoll.is_none() {
            self.rigging_ragdoll_start();
            if self.rigging.ragdoll.ragdoll.is_none() {
                return;
            }
        }
        match self.rigging.ragdoll.step_ragdoll_fixed() {
            Ok(()) => {
                let text = lang::msg_ragdoll_step(
                    self.lang,
                    self.rigging.ragdoll.step_count,
                    self.rigging.ragdoll.sim_time_s,
                );
                self.rigging.ragdoll.last_message = text.clone();
                self.rigging.ragdoll.last_ok = true;
                self.status = text;
            }
            Err(error) => {
                let text = lang::msg_ragdoll_error(self.lang, &error);
                self.rigging.ragdoll.last_message = text.clone();
                self.rigging.ragdoll.last_ok = false;
                self.rigging.ragdoll.playing = false;
                self.log_error(&text);
                self.status = text;
            }
        }
    }

    /// Apply impulse to selected ragdoll joint.
    pub fn rigging_ragdoll_impulse(&mut self, impulse: [f32; 3]) {
        if self.rigging.ragdoll.ragdoll.is_none() {
            self.rigging_ragdoll_start();
            if self.rigging.ragdoll.ragdoll.is_none() {
                return;
            }
        }
        // Ensure selected joint is valid.
        if self.rigging.ragdoll.selected_joint.is_none() {
            self.rigging.ragdoll.selected_joint = self
                .rigging
                .ragdoll
                .ragdoll
                .as_ref()
                .and_then(|r| r.root_joint().or(Some(0)));
        }
        let joint = self.rigging.ragdoll.selected_joint.unwrap_or(0);
        match self.rigging.ragdoll.apply_impulse_to_selected(impulse) {
            Ok(()) => {
                let text = lang::msg_ragdoll_impulse(self.lang, joint);
                self.rigging.ragdoll.last_message = text.clone();
                self.rigging.ragdoll.last_ok = true;
                self.log_info(&text);
                self.status = text;
            }
            Err(error) => {
                let text = lang::msg_ragdoll_error(self.lang, &error);
                self.rigging.ragdoll.last_message = text.clone();
                self.rigging.ragdoll.last_ok = false;
                self.log_error(&text);
                self.status = text;
            }
        }
    }

    /// Save ragdoll state to default path atomically.
    pub fn rigging_ragdoll_save(&mut self) {
        let path = self.rigging.ragdoll.last_path.clone().unwrap_or_else(|| {
            PathBuf::from(crate::rigging::RagdollPreviewState::DEFAULT_SAVE_PATH)
        });
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(error) = std::fs::create_dir_all(parent) {
                    let text =
                        lang::msg_ragdoll_error(self.lang, &format!("create save dir: {error}"));
                    self.rigging.ragdoll.last_message = text.clone();
                    self.rigging.ragdoll.last_ok = false;
                    self.log_error(&text);
                    self.status = text;
                    return;
                }
            }
        }
        match self.rigging.ragdoll.save_ragdoll_state(&path) {
            Ok(()) => {
                let path_text = path.display().to_string();
                let text = lang::msg_ragdoll_saved(self.lang, &path_text);
                self.rigging.ragdoll.last_message = text.clone();
                self.rigging.ragdoll.last_ok = true;
                self.log_info(&text);
                self.status = text;
            }
            Err(error) => {
                let text = lang::msg_ragdoll_error(self.lang, &error);
                self.rigging.ragdoll.last_message = text.clone();
                self.rigging.ragdoll.last_ok = false;
                self.log_error(&text);
                self.status = text;
            }
        }
    }

    /// Load ragdoll state from default path.
    pub fn rigging_ragdoll_load(&mut self) {
        let path = self.rigging.ragdoll.last_path.clone().unwrap_or_else(|| {
            PathBuf::from(crate::rigging::RagdollPreviewState::DEFAULT_SAVE_PATH)
        });
        if self.rigging.ragdoll.ragdoll.is_none() {
            self.rigging_ragdoll_start();
            if self.rigging.ragdoll.ragdoll.is_none() {
                return;
            }
        }
        match self.rigging.ragdoll.load_ragdoll_state(&path) {
            Ok(()) => {
                let path_text = path.display().to_string();
                let text = lang::msg_ragdoll_loaded(self.lang, &path_text);
                self.rigging.ragdoll.last_message = text.clone();
                self.rigging.ragdoll.last_ok = true;
                self.log_info(&text);
                self.status = text;
            }
            Err(error) => {
                let text = lang::msg_ragdoll_error(self.lang, &error);
                self.rigging.ragdoll.last_message = text.clone();
                self.rigging.ragdoll.last_ok = false;
                self.log_error(&text);
                self.status = text;
            }
        }
    }

    /// Advance ragdoll simulation when playing (called from editor update/tick).
    pub fn rigging_ragdoll_tick(&mut self, dt: f32) {
        if !self.rigging.ragdoll.playing || self.rigging.ragdoll.ragdoll.is_none() {
            return;
        }
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let clamped = dt.clamp(0.0, 0.1);
        if let Err(error) = self.rigging.ragdoll.step_ragdoll(clamped) {
            let text = lang::msg_ragdoll_error(self.lang, &error);
            self.rigging.ragdoll.last_message = text;
            self.rigging.ragdoll.last_ok = false;
            self.rigging.ragdoll.playing = false;
        }
    }

    // -- Content actions ----------------------------------------------------

    /// Refresh the content browser folder scan.
    pub fn refresh_content(&mut self, root: Option<&Path>) {
        let lang = self.lang;
        match self.content.refresh(root, lang) {
            Some(warning) => self.log_warn(warning),
            None => self.log_info(lang::msg_content_refresh(
                lang,
                self.content.scanned_count(),
            )),
        }
        self.dirty = true;
    }

    /// Select a content item and log its metadata.
    pub fn select_content(&mut self, index: Option<usize>) {
        self.content.select(index);
        if let Some(item) = self.content.selected_item() {
            let detail = item.detail.clone();
            let kind = item.kind.label(self.lang).to_string();
            let name = item.name.clone();
            self.log_info(lang::msg_content_selected(self.lang, &name, &kind, &detail));
        }
    }

    /// Apply the selected built-in content item (mesh/texture/graph/layout).
    pub fn apply_selected_content(&mut self) -> ApplyOutcome {
        let lang = self.lang;
        let Some(item) = self.content.selected_item().cloned() else {
            return ApplyOutcome {
                applied: false,
                message: lang::msg_content_no_selection(lang),
            };
        };
        let Some(builtin) = item.builtin else {
            let message =
                lang::msg_content_apply_file(lang, &item.name, item.kind.label(lang), &item.detail);
            self.log_info(&message);
            return ApplyOutcome {
                applied: false,
                message,
            };
        };
        let message = match builtin {
            BuiltinAsset::CubeMesh => {
                let before = self.viewport_snapshot();
                self.viewport.mesh_shape = MeshShape::Cube;
                if !self.commit_viewport_edit(EditorEditKind::ViewportMesh, before) {
                    return ApplyOutcome {
                        applied: false,
                        message: lang.s().err_history_operation.to_string(),
                    };
                }
                lang::msg_mesh_shape_changed(lang, MeshShape::Cube.display_name(lang))
            }
            BuiltinAsset::SphereMesh => {
                let before = self.viewport_snapshot();
                self.viewport.mesh_shape = MeshShape::Sphere;
                if !self.commit_viewport_edit(EditorEditKind::ViewportMesh, before) {
                    return ApplyOutcome {
                        applied: false,
                        message: lang.s().err_history_operation.to_string(),
                    };
                }
                lang::msg_mesh_shape_changed(lang, MeshShape::Sphere.display_name(lang))
            }
            BuiltinAsset::QuadMesh => {
                let before = self.viewport_snapshot();
                self.viewport.mesh_shape = MeshShape::Quad;
                if !self.commit_viewport_edit(EditorEditKind::ViewportMesh, before) {
                    return ApplyOutcome {
                        applied: false,
                        message: lang.s().err_history_operation.to_string(),
                    };
                }
                lang::msg_mesh_shape_changed(lang, MeshShape::Quad.display_name(lang))
            }
            BuiltinAsset::CheckerTexture => {
                let before = self.viewport_snapshot();
                self.viewport.texture_preview = TexturePreview::Checker;
                if !self.commit_viewport_edit(EditorEditKind::ViewportTexture, before) {
                    return ApplyOutcome {
                        applied: false,
                        message: lang.s().err_history_operation.to_string(),
                    };
                }
                lang::msg_texture_preview_changed(lang, TexturePreview::Checker.display_name(lang))
            }
            BuiltinAsset::NoiseTexture => {
                let before = self.viewport_snapshot();
                self.viewport.texture_preview = TexturePreview::Noise;
                if !self.commit_viewport_edit(EditorEditKind::ViewportTexture, before) {
                    return ApplyOutcome {
                        applied: false,
                        message: lang.s().err_history_operation.to_string(),
                    };
                }
                lang::msg_texture_preview_changed(lang, TexturePreview::Noise.display_name(lang))
            }
            BuiltinAsset::Material => {
                let before = self.viewport_snapshot();
                self.viewport.texture_preview = TexturePreview::Graph;
                if !self.commit_viewport_edit(EditorEditKind::ViewportMaterial, before) {
                    return ApplyOutcome {
                        applied: false,
                        message: lang.s().err_history_operation.to_string(),
                    };
                }
                lang::msg_material_preview_changed(lang)
            }
            BuiltinAsset::ExampleGraph => {
                let before = EditorSnapshot::Graph(self.graph_snapshot());
                self.reset_sample_graph();
                self.graph_interaction = GraphInteraction::None;
                let after = EditorSnapshot::Graph(self.graph_snapshot());
                if !self.record_edit_or_log(EditorEditKind::GraphResetSample, before, after) {
                    return ApplyOutcome {
                        applied: false,
                        message: lang.s().err_history_operation.to_string(),
                    };
                }
                lang::msg_sample_graph_from_example(lang)
            }
            BuiltinAsset::DockLayout => {
                let workspace = self.workspace;
                let layout = default_workspace_layout(workspace);
                self.workspace_layouts = Workspace::ALL.map(default_workspace_layout);
                self.bottom_collapsed = false;
                if let Err(error) = self.replace_dock_layout(layout.clone()) {
                    let message =
                        lang::msg_with_error(lang, lang.s().err_dock_preset, error.as_str());
                    self.log_error(&message);
                    return ApplyOutcome {
                        applied: false,
                        message,
                    };
                }
                self.workspace_layouts[workspace.index()] = layout;
                lang::msg_dock_layout_reset(lang)
            }
        };
        self.log_info(lang::msg_content_apply(lang, &message));
        self.dirty = true;
        ApplyOutcome {
            applied: true,
            message,
        }
    }

    // -- Project lifecycle --------------------------------------------------

    fn location_scene_ogon_text(&self) -> Result<String, String> {
        let lang = self.lang;
        let scene = match self.session.as_ref() {
            Some(session) => session
                .canonical_scene()
                .or_else(|| self.location.scene.clone()),
            None => self.location.scene.clone(),
        };
        let Some(scene) = scene else {
            return Err(lang::msg_project_location_missing(lang));
        };
        scene
            .validate()
            .map_err(|error| lang::msg_location_validation(lang, &error.to_string()))?;
        scene.to_ogon_string().map_err(|error| {
            lang::msg_location_serialize(lang, SceneFileFormat::Ogon.label(), &error.to_string())
        })
    }

    fn persist_project_bundle_to(&self, dir: &Path) -> Result<(), String> {
        let lang = self.lang;
        // Validate and serialize OGON documents before any filesystem mutation.
        self.project_ogon_string()?;
        let location_text = self.location_scene_ogon_text()?;
        let story_text = crate::story::serialize_story_ogon(&self.story.document)?;
        let dcc_text = crate::dcc::serialize_dcc_ogon(&self.dcc.document)?;
        let anim_text = crate::anim_ui::serialize_animation_text(&self.animation)?;
        let review_text = self
            .session_panel
            .review
            .to_ogon_string()
            .map_err(|error| error.localized(lang))?;
        create_project_directories(dir, lang)?;
        let project_path = dir.join(PROJECT_MANIFEST_NAME);
        let location_path = dir.join(PROJECT_LOCATION_RELATIVE);
        let story_path = crate::story::story_path(dir);
        let dcc_path = crate::dcc::dcc_path(dir);
        let anim_path = crate::anim_ui::animation_path(dir);
        let review_path = dir.join(session::REVIEW_RELATIVE_PATH);
        let location_parent = location_path
            .parent()
            .ok_or_else(|| lang::msg_project_dir_invalid(lang, &dir.display().to_string()))?;
        fs::create_dir_all(location_parent).map_err(|error| {
            lang::msg_project_create_dir(
                lang,
                &location_parent.display().to_string(),
                &error.to_string(),
            )
        })?;
        let previous_manifest = fs::read(&project_path).ok();
        let previous_story = fs::read(&story_path).ok();
        let previous_dcc = fs::read(&dcc_path).ok();
        let previous_anim = fs::read(&anim_path).ok();
        let previous_review = fs::read(&review_path).ok();
        // Save story atomically (independent OGON file in scripts/).
        crate::story::write_atomic(&story_path, &story_text)?;
        // Save DCC atomically (independent OGON file in scenes/).
        crate::dcc::write_atomic(&dcc_path, &dcc_text)?;
        // Save animation atomically (independent OGON file in scenes/).
        crate::anim_ui::write_atomic(&anim_path, &anim_text)?;
        // Save coop review atomically (independent OGON file in saves/).
        crate::story::write_atomic(&review_path, &review_text)?;
        self.save_to_path(&project_path)?;
        if let Err(error) =
            write_project_file_atomic(&location_path, &location_text).map_err(|error| {
                lang::msg_write_file(
                    lang,
                    &location_path.display().to_string(),
                    &error.to_string(),
                )
            })
        {
            let restore_result = match previous_manifest {
                Some(previous) => fs::write(&project_path, previous),
                None => fs::remove_file(&project_path),
            };
            if let Err(restore_error) = restore_result {
                return Err(format!(
                    "{}; {}",
                    error,
                    lang::msg_location_bundle_restore_failed(
                        lang,
                        &project_path.display().to_string(),
                        &restore_error.to_string()
                    )
                ));
            }
            // restore story best-effort
            match previous_story {
                Some(previous) => {
                    let _ = fs::write(&story_path, previous);
                }
                None => {
                    let _ = fs::remove_file(&story_path);
                }
            }
            // restore dcc best-effort
            match previous_dcc {
                Some(previous) => {
                    let _ = fs::write(&dcc_path, previous);
                }
                None => {
                    let _ = fs::remove_file(&dcc_path);
                }
            }
            // restore animation best-effort
            match previous_anim {
                Some(previous) => {
                    let _ = fs::write(&anim_path, previous);
                }
                None => {
                    let _ = fs::remove_file(&anim_path);
                }
            }
            // restore review best-effort
            match previous_review {
                Some(previous) => {
                    let _ = fs::write(&review_path, previous);
                }
                None => {
                    let _ = fs::remove_file(&review_path);
                }
            }
            return Err(error);
        }
        Ok(())
    }

    /// Save the current project and location into `self.project_dir`.
    ///
    /// Writes `<project_dir>/project.ogon` and
    /// `<project_dir>/scenes/location.native.ogon` atomically through temporary
    /// siblings; canonical project folders are created if missing.
    pub fn save_project(&mut self) {
        let dir = self.project_dir.clone();
        let path_text = self.project_path().display().to_string();
        let lang = self.lang;
        match self.persist_project_bundle_to(&dir) {
            Ok(()) => {
                self.dirty = false;
                self.location.path = self.location_path();
                if self.session.as_ref().is_some_and(SessionState::is_host) {
                    let revision = self.session.as_ref().map_or(0, SessionState::revision);
                    let now_ms = self.session_clock_ms;
                    let path = self.location_path();
                    if let Some(session) = self.session.as_mut() {
                        session.mark_host_saved(revision, path, now_ms);
                    }
                    let saved = lang::msg_session_saved_by_host(lang, revision);
                    self.log_info(&saved);
                }
                self.status = lang::msg_product_saved_status(lang, &path_text);
                self.log_info(lang::msg_project_saved(lang, &path_text));
            }
            Err(error) => {
                self.status = lang.s().status_save_failed.to_string();
                self.log_error(lang::msg_save_failed(lang, &error));
            }
        }
    }

    /// Save the current project and location into another project directory.
    ///
    /// Serialization and validation run before any filesystem mutation. On
    /// success the active `project_dir`, `location.path`, dirty flag and recent
    /// list update; on any error the open project state is left untouched.
    pub fn save_as_project(&mut self, dir: &Path) -> Result<(), String> {
        let lang = self.lang;
        if dir.as_os_str().is_empty() {
            return Err(lang::msg_project_dir_empty(lang));
        }
        if dir.exists() && !dir.is_dir() {
            return Err(lang::msg_project_dir_invalid(
                lang,
                &dir.display().to_string(),
            ));
        }
        let existed = dir.exists();
        let was_empty_existing = existed
            && fs::read_dir(dir)
                .ok()
                .and_then(|mut read_dir| read_dir.next())
                .is_none();
        if let Err(error) = self.persist_project_bundle_to(dir) {
            if !existed {
                let _ = fs::remove_dir_all(dir);
            } else if was_empty_existing {
                cleanup_empty_project_target(dir);
            }
            return Err(error);
        }
        let new_dir = absolute_project_path(dir);
        self.project_dir.clone_from(&new_dir);
        self.location.path = self.location_path();
        self.asset_browser.sync_project_identity(&self.project_dir);
        self.dirty = false;
        self.record_recent_project(&new_dir);
        let path_text = self.project_path().display().to_string();
        self.status = lang::msg_project_saved_as(lang, &path_text);
        self.log_info(lang::msg_project_saved_as(lang, &path_text));
        Ok(())
    }

    /// Open a project directory (or its `project.ogon` manifest) transactionally.
    ///
    /// The manifest and optional `scenes/location.native.ogon` are read and
    /// validated before any editor state is mutated. Errors leave the open
    /// project, scene, history, dirty flag and recent list untouched.
    pub fn open_project_at(&mut self, path: &Path) -> Result<(), String> {
        let lang = self.lang;
        let dir = resolve_project_directory(path, lang)?;
        let manifest_path = dir.join(PROJECT_MANIFEST_NAME);
        if !manifest_path.is_file() {
            return Err(lang::msg_project_manifest_missing(
                lang,
                &dir.display().to_string(),
            ));
        }
        let scenes_dir = dir.join("scenes");
        if scenes_dir.exists() && !scenes_dir.is_dir() {
            return Err(lang::msg_location_path_invalid(
                lang,
                &scenes_dir.display().to_string(),
            ));
        }
        let canonical_location_path = scenes_dir.join("location.native.ogon");
        let legacy_location_path = default_location_path(&manifest_path);
        let location_path = if canonical_location_path.exists() {
            canonical_location_path
        } else if legacy_location_path.is_file() {
            legacy_location_path
        } else {
            canonical_location_path
        };
        let loaded_scene = if location_path.exists() {
            if !location_path.is_file() {
                return Err(lang::msg_location_path_invalid(
                    lang,
                    &location_path.display().to_string(),
                ));
            }
            let location_text = fs::read_to_string(&location_path).map_err(|error| {
                lang::msg_read_file(
                    lang,
                    &location_path.display().to_string(),
                    &error.to_string(),
                )
            })?;
            detect_scene_file_format(&location_path, &location_text, lang)?;
            let scene = NativeScene::from_ogon_str(&location_text)
                .map_err(|error| lang::msg_location_parse(lang, "OGON", &error.to_string()))?;
            scene
                .validate()
                .map_err(|error| lang::msg_location_validation(lang, &error.to_string()))?;
            Some(scene)
        } else {
            None
        };
        let story_path = crate::story::story_path(&dir);
        let loaded_story = if story_path.exists() {
            if !story_path.is_file() {
                return Err(format!(
                    "Путь сценария не является файлом: '{}'",
                    story_path.display()
                ));
            }
            let story_text = fs::read_to_string(&story_path).map_err(|error| {
                format!(
                    "Не удалось прочитать сценарий '{}': {error}",
                    story_path.display()
                )
            })?;
            Some(crate::story::parse_story_ogon(&story_text, &story_path)?)
        } else {
            None
        };
        let dcc_path = crate::dcc::dcc_path(&dir);
        let loaded_dcc = if dcc_path.exists() {
            if !dcc_path.is_file() {
                return Err(format!("DCC path is not a file: '{}'", dcc_path.display()));
            }
            let dcc_text = fs::read_to_string(&dcc_path)
                .map_err(|error| format!("failed to read DCC '{}': {error}", dcc_path.display()))?;
            Some(crate::dcc::parse_dcc_ogon(&dcc_text, &dcc_path)?)
        } else {
            None
        };
        let anim_path = crate::anim_ui::animation_path(&dir);
        let loaded_anim = if anim_path.exists() {
            if !anim_path.is_file() {
                return Err(format!(
                    "Animation path is not a file: '{}'",
                    anim_path.display()
                ));
            }
            let anim_text = fs::read_to_string(&anim_path).map_err(|error| {
                format!(
                    "failed to read animation '{}': {error}",
                    anim_path.display()
                )
            })?;
            Some(crate::anim_ui::parse_animation_text(
                &anim_text, &anim_path, self.lang,
            )?)
        } else {
            None
        };
        let review_path = dir.join(session::REVIEW_RELATIVE_PATH);
        let loaded_review = if review_path.exists() {
            if !review_path.is_file() {
                return Err(lang::msg_session_review_invalid_path(
                    lang,
                    &review_path.display().to_string(),
                ));
            }
            let review_text = fs::read_to_string(&review_path).map_err(|error| {
                lang::msg_session_review_read_failed(
                    lang,
                    &review_path.display().to_string(),
                    &error.to_string(),
                )
            })?;
            Some(
                session::ReviewStore::from_ogon_str(&review_text)
                    .map_err(|error| error.localized(lang))?,
            )
        } else {
            None
        };
        // Manifest parsing/validation is transactional; location/story were already
        // validated above so no partial state is possible.
        self.load_from_path(&manifest_path)?;
        self.project_dir.clone_from(&dir);
        let final_location_path = self.location_path();
        let mut location = LocationState::new(final_location_path.clone());
        if let Some(scene) = loaded_scene {
            let name = scene.name.clone();
            let count = scene.objects.len();
            let seed = scene.seed;
            location.scene = Some(scene);
            location.selected = 0;
            location.seed = seed;
            location.revision = location.revision.wrapping_add(1).max(1);
            location.path = final_location_path;
            let message = lang::msg_location_loaded(self.lang, "OGON", &name, count);
            location.last_message = message;
            location.last_ok = true;
        } else {
            location.path = final_location_path;
            location.last_ok = true;
        }
        self.location = location;
        if let Some(document) = loaded_story {
            self.story.document = document;
            self.story.path = crate::story::story_path(&self.project_dir);
            self.story.clamp_selection();
            self.story.dirty = false;
            self.story.last_error = None;
            self.story.last_status = format!("Сценарий загружен: {}", self.story.path.display());
            self.story.preview = crate::story::StoryPreviewState::default();
            self.story.preview_runtime = None;
        } else {
            self.story.reset_default();
            self.story.set_project_dir(&self.project_dir);
            self.story.last_status = "Файл сценария не найден, создан новый документ".to_string();
        }
        if let Some(document) = loaded_dcc {
            self.dcc.document = document;
            self.dcc.path = crate::dcc::dcc_path(&self.project_dir);
            self.dcc.dirty = false;
            self.dcc.last_error = None;
            self.dcc.last_status = format!("DCC loaded: {}", self.dcc.path.display());
        } else {
            self.dcc.reset_default();
            self.dcc.set_project_dir(&self.project_dir);
        }
        if let Some(animation) = loaded_anim {
            self.animation = animation;
            self.animation.path = crate::anim_ui::animation_path(&self.project_dir);
            self.animation.dirty = false;
            self.animation.last_error = None;
            self.animation.last_status =
                lang::msg_anim_loaded(self.lang, &self.animation.path.display().to_string());
        } else {
            self.animation.reset_default(self.lang);
            self.animation.set_project_dir(&self.project_dir);
        }
        if let Some(review) = loaded_review {
            self.session_panel.review = review;
        } else {
            self.session_panel.review = session::ReviewStore::new();
        }
        self.session_panel.selected_comment_id = None;
        self.session_panel.comment_draft.clear();
        self.session_panel.comment_edit_active = false;
        self.session_panel.audit_scroll = 0;
        self.session_panel.comment_scroll = 0;
        self.asset_browser.reset_for_project(&self.project_dir);
        match self
            .asset_browser
            .load_manifest_from_disk(&self.project_dir)
        {
            Ok(true) => {
                self.asset_browser.set_status(
                    true,
                    format!(
                        "Asset manifest loaded: {} entries",
                        self.asset_browser.manifest.entries.len()
                    ),
                );
            }
            Ok(false) => {
                self.asset_browser.set_status(
                    true,
                    "Asset manifest: not found (use Refresh/Save)".to_owned(),
                );
            }
            Err(err) => {
                let msg = format!("Asset manifest load failed: {err}");
                self.asset_browser.set_status(false, msg.clone());
                self.log_warn(&msg);
            }
        }
        self.dirty = false;
        self.record_recent_project(&dir);
        let path_text = self.project_path().display().to_string();
        self.status = lang::msg_project_loaded_status(self.lang, &path_text);
        self.log_info(lang::msg_project_loaded(self.lang, &path_text));
        Ok(())
    }

    /// Create a new project directory `NewProject`, `NewProject2`, ... under `parent`.
    ///
    /// The directory structure, base manifest and generated location scene are
    /// written before the editor state switches to the new project.
    pub fn create_project_in(&mut self, parent: &Path) -> Result<PathBuf, String> {
        let lang = self.lang;
        validate_existing_directory(parent, lang)?;
        let parent_abs = absolute_project_path(parent);
        let mut chosen = None;
        for index in 1..=MAX_NEW_PROJECT_ATTEMPTS {
            let name = if index == 1 {
                "NewProject".to_string()
            } else {
                format!("NewProject{index}")
            };
            let candidate = parent_abs.join(name);
            if !candidate.exists() {
                chosen = Some(candidate);
                break;
            }
        }
        let target = chosen.ok_or_else(|| {
            lang::msg_project_name_exhausted(lang, &parent_abs.display().to_string())
        })?;
        self.create_project_at(&target, true)
    }

    /// Create a new project directly inside an existing empty directory.
    pub fn create_project_in_empty_dir(&mut self, dir: &Path) -> Result<PathBuf, String> {
        let lang = self.lang;
        validate_existing_directory(dir, lang)?;
        let mut read_dir = fs::read_dir(dir).map_err(|error| {
            lang::msg_project_browser_read(lang, &dir.display().to_string(), &error.to_string())
        })?;
        if read_dir.next().is_some() {
            return Err(lang::msg_project_dir_not_empty(
                lang,
                &dir.display().to_string(),
            ));
        }
        let target = absolute_project_path(dir);
        self.create_project_at(&target, false)
    }

    fn create_project_at(&mut self, target: &Path, create_root: bool) -> Result<PathBuf, String> {
        let lang = self.lang;
        if create_root {
            if target.exists() {
                return Err(lang::msg_project_dir_invalid(
                    lang,
                    &target.display().to_string(),
                ));
            }
        } else {
            validate_existing_directory(target, lang)?;
        }
        let (project_text, location_text) = base_project_files(target, lang)?;
        if let Err(error) = write_project_bundle_atomic(target, &project_text, &location_text, lang)
        {
            if create_root {
                let _ = fs::remove_dir_all(target);
            } else {
                cleanup_empty_project_target(target);
            }
            return Err(error);
        }
        self.project_dir = target.to_path_buf();
        self.new_project();
        self.dirty = false;
        let target_text = target.display().to_string();
        let message = lang::msg_project_created(self.lang, &target_text);
        self.status.clone_from(&message);
        self.log_info(&message);
        self.record_recent_project(target);
        if self.project_manager.open {
            self.project_manager.open = false;
            self.project_manager.message = None;
            self.project_manager.message_is_error = false;
        }
        Ok(target.to_path_buf())
    }

    fn record_recent_project(&mut self, dir: &Path) {
        let mut recent = RecentProjects::load(&self.recent_path);
        recent.add(dir);
        if let Err(error) = recent.save(&self.recent_path) {
            let lang = self.lang;
            self.log_warn(lang::msg_recent_save_failed(
                lang,
                &self.recent_path.display().to_string(),
                &error,
            ));
        }
        self.project_manager.recent = recent;
    }

    fn reload_recent_projects(&mut self) {
        let loaded = RecentProjects::load(&self.recent_path);
        let previous_text = fs::read_to_string(&self.recent_path).ok();
        if previous_text.as_deref() != Some(loaded.to_text().as_str()) && previous_text.is_some() {
            let _ = loaded.save(&self.recent_path);
        }
        self.project_manager.recent = loaded;
    }

    // -- Project Manager ----------------------------------------------------

    /// Open the in-editor Project Manager modal on `tab`.
    pub fn open_project_manager(&mut self, tab: ProjectManagerTab) {
        self.project_manager.open = true;
        self.project_manager.tab = tab;
        self.project_manager.message = None;
        self.project_manager.message_is_error = false;
        self.reload_recent_projects();
        let initial = self.initial_project_browser_dir(tab);
        if self.navigate_project_browser(&initial).is_err() {
            let fallback = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let _ = self.navigate_project_browser(&fallback);
        }
        let _ = self.project_manager_refresh();
        self.project_manager.message = None;
        self.project_manager.message_is_error = false;
    }

    fn initial_project_browser_dir(&self, tab: ProjectManagerTab) -> PathBuf {
        let current = &self.project_manager.browser_dir;
        if !current.as_os_str().is_empty() && current.is_dir() {
            return current.clone();
        }
        let home = user_home_dir();
        let documents = home.as_ref().map(|path| path.join("Documents"));
        let mut candidates: Vec<PathBuf> = Vec::new();
        if tab == ProjectManagerTab::New {
            if let Some(parent) = self.project_dir.parent() {
                if parent.is_dir() {
                    candidates.push(parent.to_path_buf());
                }
            }
            if self.project_dir.is_dir() {
                candidates.push(self.project_dir.clone());
            }
        } else {
            if self.project_dir.is_dir() {
                candidates.push(self.project_dir.clone());
            }
            if let Some(documents) = &documents {
                if documents.is_dir() {
                    candidates.push(documents.clone());
                }
            }
        }
        if let Some(documents) = &documents {
            if documents.is_dir() && !candidates.contains(documents) {
                candidates.push(documents.clone());
            }
        }
        if let Some(home) = &home {
            if home.is_dir() && !candidates.contains(home) {
                candidates.push(home.clone());
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            if cwd.is_dir() && !candidates.contains(&cwd) {
                candidates.push(cwd);
            }
        }
        candidates
            .into_iter()
            .next()
            .unwrap_or_else(|| PathBuf::from("."))
    }

    /// Close the Project Manager modal and clear transient messages.
    pub fn close_project_manager(&mut self) {
        self.project_manager.open = false;
        self.project_manager.message = None;
        self.project_manager.message_is_error = false;
    }

    /// Switch the active Project Manager tab, clearing the previous message.
    pub fn set_project_manager_tab(&mut self, tab: ProjectManagerTab) {
        self.project_manager.tab = tab;
        self.project_manager.message = None;
        self.project_manager.message_is_error = false;
    }

    fn set_project_manager_error(&mut self, message: String) {
        self.project_manager.message = Some(message);
        self.project_manager.message_is_error = true;
    }

    fn navigate_project_browser(&mut self, dir: &Path) -> Result<(), String> {
        let lang = self.lang;
        validate_existing_directory(dir, lang)?;
        let absolute = absolute_project_path(dir);
        let entries = list_project_directories(&absolute, lang)?;
        self.project_manager.browser_dir = absolute;
        self.project_manager.entries = entries;
        self.project_manager.scroll = 0;
        self.project_manager.message = None;
        self.project_manager.message_is_error = false;
        Ok(())
    }

    /// Navigate the Project Manager browser to an existing directory.
    pub fn project_manager_navigate_to(&mut self, dir: &Path) -> Result<(), String> {
        match self.navigate_project_browser(dir) {
            Ok(()) => Ok(()),
            Err(error) => {
                self.set_project_manager_error(error.clone());
                Err(error)
            }
        }
    }

    /// Navigate one level up in the Project Manager browser.
    pub fn project_manager_go_up(&mut self) -> Result<(), String> {
        let Some(parent) = self.project_manager.browser_dir.parent() else {
            return Ok(());
        };
        let parent = parent.to_path_buf();
        self.project_manager_navigate_to(&parent)
    }

    /// Resolve a quick navigation target to an existing path when available.
    #[must_use]
    pub fn quick_location_path(&self, quick: ProjectQuickLocation) -> Option<PathBuf> {
        let home = user_home_dir();
        match quick {
            ProjectQuickLocation::Home => home,
            ProjectQuickLocation::Documents => home.map(|path| path.join("Documents")),
            ProjectQuickLocation::Desktop => home.map(|path| path.join("Desktop")),
            ProjectQuickLocation::Current => {
                if self.project_dir.is_dir() {
                    Some(self.project_dir.clone())
                } else {
                    std::env::current_dir().ok()
                }
            }
            ProjectQuickLocation::Drives => {
                if cfg!(windows) {
                    let anchor = if self.project_dir.is_dir() {
                        self.project_dir.clone()
                    } else {
                        std::env::current_dir().ok()?
                    };
                    let mut root = PathBuf::new();
                    for component in anchor.components() {
                        match component {
                            std::path::Component::Prefix(_) | std::path::Component::RootDir => {
                                root.push(component.as_os_str());
                            }
                            _ => {}
                        }
                    }
                    if root.as_os_str().is_empty() {
                        None
                    } else {
                        Some(root)
                    }
                } else {
                    Some(PathBuf::from("/"))
                }
            }
        }
    }

    /// Navigate to a quick location (Home/Documents/Desktop/Current/Drives).
    pub fn project_manager_go_quick(&mut self, quick: ProjectQuickLocation) -> Result<(), String> {
        let lang = self.lang;
        let path = match self.quick_location_path(quick) {
            Some(path) if path.is_dir() => path,
            _ => {
                let error = lang::msg_project_quick_unavailable(lang, quick.label(lang));
                self.set_project_manager_error(error.clone());
                return Err(error);
            }
        };
        self.project_manager_navigate_to(&path)
    }

    /// Enter a directory row of the current browser listing.
    pub fn project_manager_enter(&mut self, index: usize) -> Result<(), String> {
        let lang = self.lang;
        let Some(entry) = self.project_manager.entries.get(index) else {
            let error = lang::msg_project_dir_missing(lang, &index.to_string());
            self.set_project_manager_error(error.clone());
            return Err(error);
        };
        let path = entry.path.clone();
        self.project_manager_navigate_to(&path)
    }

    /// Refresh the browser listing for the current directory.
    pub fn project_manager_refresh(&mut self) -> Result<(), String> {
        let lang = self.lang;
        let dir = self.project_manager.browser_dir.clone();
        match list_project_directories(&dir, lang) {
            Ok(entries) => {
                self.project_manager.entries = entries;
                let max_scroll = self.project_manager.entries.len().saturating_sub(1);
                self.project_manager.scroll = self.project_manager.scroll.min(max_scroll);
                Ok(())
            }
            Err(error) => {
                self.set_project_manager_error(error.clone());
                Err(error)
            }
        }
    }

    /// Adjust the browser scroll offset by `delta` rows (bounded).
    pub fn project_manager_scroll_by(&mut self, delta: i32) {
        let len = self.project_manager.entries.len();
        let max_scroll = len.saturating_sub(1);
        let current = self.project_manager.scroll.min(max_scroll) as i64;
        let next = (current + i64::from(delta)).clamp(0, max_scroll as i64);
        self.project_manager.scroll = usize::try_from(next).unwrap_or(0);
    }

    /// Whether the current browser directory is an empty existing directory.
    #[must_use]
    pub fn project_manager_current_dir_is_empty(&self) -> bool {
        let dir = &self.project_manager.browser_dir;
        if !dir.is_dir() {
            return false;
        }
        fs::read_dir(dir)
            .ok()
            .and_then(|mut read_dir| read_dir.next())
            .is_none()
    }

    /// Create `NewProject`/`NewProject2`... in the browser directory and open it.
    pub fn project_manager_create_new(&mut self) -> Result<PathBuf, String> {
        let dir = self.project_manager.browser_dir.clone();
        match self.create_project_in(&dir) {
            Ok(path) => {
                self.close_project_manager();
                Ok(path)
            }
            Err(error) => {
                self.set_project_manager_error(error.clone());
                self.status.clone_from(&error);
                self.log_error(&error);
                Err(error)
            }
        }
    }

    /// Create a project directly in the current empty browser directory and open it.
    pub fn project_manager_create_in_current(&mut self) -> Result<PathBuf, String> {
        let dir = self.project_manager.browser_dir.clone();
        match self.create_project_in_empty_dir(&dir) {
            Ok(path) => {
                self.close_project_manager();
                Ok(path)
            }
            Err(error) => {
                self.set_project_manager_error(error.clone());
                self.status.clone_from(&error);
                self.log_error(&error);
                Err(error)
            }
        }
    }

    /// Open the project in the current browser directory.
    pub fn project_manager_open_current(&mut self) -> Result<(), String> {
        let dir = self.project_manager.browser_dir.clone();
        if !self.project_manager.current_has_manifest() {
            let error = lang::msg_project_manifest_missing(self.lang, &dir.display().to_string());
            self.set_project_manager_error(error.clone());
            self.status = self.lang.s().status_load_failed.to_string();
            self.log_error(lang::msg_load_failed(self.lang, &error));
            return Err(error);
        }
        match self.open_project_at(&dir) {
            Ok(()) => {
                self.close_project_manager();
                Ok(())
            }
            Err(error) => {
                self.set_project_manager_error(error.clone());
                self.status = self.lang.s().status_load_failed.to_string();
                self.log_error(lang::msg_load_failed(self.lang, &error));
                Err(error)
            }
        }
    }

    /// Save the current project into the browser directory (Save As).
    pub fn project_manager_save_as_current(&mut self) -> Result<(), String> {
        let dir = self.project_manager.browser_dir.clone();
        match self.save_as_project(&dir) {
            Ok(()) => {
                self.close_project_manager();
                Ok(())
            }
            Err(error) => {
                self.set_project_manager_error(error.clone());
                self.status = self.lang.s().status_save_failed.to_string();
                self.log_error(lang::msg_save_failed(self.lang, &error));
                Err(error)
            }
        }
    }

    /// Open a recent project by index from the Project Manager list.
    pub fn project_manager_open_recent(&mut self, index: usize) -> Result<(), String> {
        let Some(dir) = self.project_manager.recent.entries().get(index).cloned() else {
            let error = lang::msg_project_recent_index(self.lang, index);
            self.set_project_manager_error(error.clone());
            return Err(error);
        };
        match self.open_project_at(&dir) {
            Ok(()) => {
                self.close_project_manager();
                Ok(())
            }
            Err(error) => {
                self.reload_recent_projects();
                self.set_project_manager_error(error.clone());
                self.status = self.lang.s().status_load_failed.to_string();
                self.log_error(lang::msg_load_failed(self.lang, &error));
                Err(error)
            }
        }
    }

    /// Serialize the editor project to deterministic canonical OGON v1 text.
    pub fn project_ogon_string(&self) -> Result<String, String> {
        let document = self.project_to_ogon()?;
        let lang = self.lang;
        document
            .to_ogon()
            .map_err(|error| lang::msg_ogon_serialize_project(lang, &error.to_string()))
    }

    /// Build the canonical OGON document representing the whole editor project.
    ///
    /// The document starts with `#!ogon version 1.0`, `#!format
    /// "3tone.editor.project"` and `#!schema "3tone.editor.project.v1"`. One
    /// `@Project project (...)` node stores schema, language, theme, workspace,
    /// bottom-collapsed flag, active dock layout, all per-workspace layouts and
    /// viewport state. Graph nodes are deterministic `@Node <id> (...)` nodes
    /// with `kind`, `position` and typed `parameters`; links are directed
    /// `connection` hyperedges using explicit port numbers and `out`/`in` roles.
    pub fn project_to_ogon(&self) -> Result<OgonDocument, String> {
        let lang = self.lang;
        let mut custom = BTreeMap::new();
        custom.insert("format".to_string(), PROJECT_OGON_FORMAT.to_string());
        custom.insert("schema".to_string(), PROJECT_OGON_SCHEMA.to_string());
        let metadata = OgonMetadata {
            version: Some(OGON_VERSION.to_string()),
            author: None,
            description: None,
            custom,
        };
        let mut graph = OgonGraph::new();
        let mut project = OgonNode::new(PROJECT_OGON_NODE_TYPE, "project");
        project
            .attributes
            .insert("schema".to_string(), OgonValue::Int(PROJECT_SCHEMA as i64));
        project.attributes.insert(
            "language".to_string(),
            OgonValue::String(self.lang.as_str().to_string()),
        );
        project.attributes.insert(
            "theme".to_string(),
            OgonValue::String(self.theme.as_str().to_string()),
        );
        project.attributes.insert(
            "workspace".to_string(),
            OgonValue::String(self.workspace.id().to_string()),
        );
        project.attributes.insert(
            "bottom_collapsed".to_string(),
            OgonValue::Bool(self.bottom_collapsed),
        );
        let dock_value = self
            .dock
            .layout()
            .to_ogon_value()
            .map_err(|error| lang::msg_dock_layout_context(lang, &error.to_string()))?;
        project.attributes.insert("dock".to_string(), dock_value);
        let mut workspaces = BTreeMap::new();
        for workspace in Workspace::ALL {
            let layout_value = self
                .workspace_layout(workspace)
                .to_ogon_value()
                .map_err(|error| lang::msg_dock_layout_context(lang, &error.to_string()))?;
            workspaces.insert(workspace.id().to_string(), layout_value);
        }
        project
            .attributes
            .insert("workspaces".to_string(), OgonValue::Object(workspaces));
        project.attributes.insert(
            "viewport".to_string(),
            viewport_to_ogon_value(&self.viewport, lang)?,
        );
        graph
            .add_node(project)
            .map_err(|error| lang::msg_ogon_serialize_project(lang, &error.to_string()))?;
        for (id, data) in &self.node_data {
            let node = self.graph.node(*id).map_err(|error| {
                lang::msg_node_param_context(lang, id.get(), &error.to_string())
            })?;
            let mut attributes = BTreeMap::new();
            attributes.insert(
                "kind".to_string(),
                OgonValue::String(data.kind.as_str().to_string()),
            );
            let position = node.position();
            let mut position_items = Vec::with_capacity(2);
            for component in position {
                position_items.push(ogon_f32_value(component, "graph node position", lang)?);
            }
            attributes.insert("position".to_string(), OgonValue::Array(position_items));
            let mut params = BTreeMap::new();
            for spec in data.kind.param_specs() {
                let value = data.params.get(spec.name).ok_or_else(|| {
                    lang::msg_project_parameter_missing(lang, id.get(), spec.name)
                })?;
                params.insert(
                    spec.name.to_string(),
                    param_value_to_ogon(spec, value, id.get(), lang)?,
                );
            }
            attributes.insert("parameters".to_string(), OgonValue::Object(params));
            graph
                .add_node(OgonNode {
                    type_name: PROJECT_OGON_GRAPH_NODE_TYPE.to_string(),
                    id: id.get().to_string(),
                    tags: Vec::new(),
                    attributes,
                })
                .map_err(|error| lang::msg_ogon_serialize_project(lang, &error.to_string()))?;
        }
        for link in self.graph.links() {
            let from = link.from();
            let to = link.to();
            let edge = OgonEdge::directed(
                PROJECT_OGON_LINK_TYPE,
                vec![OgonEndpoint::new(
                    from.node.get().to_string(),
                    from.port,
                    OgonRole::Out,
                )],
                vec![OgonEndpoint::new(
                    to.node.get().to_string(),
                    to.port,
                    OgonRole::In,
                )],
            );
            graph
                .add_edge(edge)
                .map_err(|error| lang::msg_ogon_serialize_project(lang, &error.to_string()))?;
        }
        Ok(OgonDocument::from_graph(graph, metadata))
    }

    /// Parse and validate a canonical OGON project document without mutating any editor.
    pub fn parse_project_ogon(text: &str) -> Result<LoadedProject, String> {
        Self::parse_project_ogon_for(text, Lang::Ru)
    }

    /// Parse and validate a canonical OGON project document with a fallback error locale.
    ///
    /// The whole document is parsed by [`threetone::ogon`] and every project
    /// field, dock layout, graph node/parameter, hyperedge, port and reference
    /// is validated before returning [`LoadedProject`]. Errors never leave
    /// partial editor state.
    pub fn parse_project_ogon_for(text: &str, error_lang: Lang) -> Result<LoadedProject, String> {
        let document = OgonDocument::parse(text).map_err(|error| match &error {
            OgonError::DuplicateNode { id, .. } => {
                lang::msg_project_ogon_duplicate_node(error_lang, id)
            }
            OgonError::DuplicateAttribute { key, .. } => {
                lang::msg_project_ogon_duplicate_attribute(error_lang, key)
            }
            OgonError::DuplicateMetadata { key, .. } => {
                lang::msg_project_ogon_duplicate_metadata(error_lang, key)
            }
            OgonError::UnsupportedVersion { version, .. } => {
                lang::msg_project_ogon_version(error_lang, OGON_VERSION, version)
            }
            _ => lang::msg_ogon_parse(error_lang, &error.to_string()),
        })?;
        parse_project_ogon_document(&document, error_lang)
    }

    /// Replace the editor state from a validated project document.
    pub fn apply_project(&mut self, loaded: LoadedProject) {
        self.lang = loaded.lang;
        self.theme = loaded.theme;
        self.workspace = loaded.workspace;
        self.workspace_layouts = loaded.workspace_layouts;
        self.workspace_selections = [SceneSelection::None; 8];
        self.bottom_collapsed = loaded.bottom_collapsed;
        self.dock = loaded.dock;
        self.dock.set_style(dock_style(self.theme));
        self.selection = SceneSelection::None;
        self.normalize_selection_for_workspace(self.workspace);
        self.viewport_tool = ViewportTool::Select;
        self.transform_space = TransformSpace::World;
        self.snap_enabled = false;
        self.snap_step = 0.25;
        self.world_sandbox = false;
        self.viewport_drag = None;
        self.hovered_object = None;
        self.hover_query = None;
        self.reveal_selection = false;
        self.outliner_search.clear();
        self.outliner_search_active = false;
        self.outliner_layer_filter = None;
        self.outliner_hidden.clear();
        self.global_search.clear();
        self.global_search_active = false;
        self.graph = loaded.graph;
        self.node_data = loaded.node_data;
        self.viewport = loaded.viewport;
        if self.viewport.applied.summary == Lang::Ru.s().default_summary
            || self.viewport.applied.summary == Lang::En.s().default_summary
        {
            self.viewport.applied.summary = self.lang.s().default_summary.to_string();
        }
        self.graph_interaction = GraphInteraction::None;
        self.last_auto_error = None;
        self.rig_preview = None;
        self.history.clear();
        self.status = self.lang.s().status_ready.to_string();
        self.console.clamp_scroll(0);
        self.sync_runtime_silent();
    }

    /// Serialize the project to canonical OGON and write it atomically to `path`.
    ///
    /// A `.json` target is rejected with a localized error explaining that JSON
    /// is an external format converted outside the editor through the CLI; no
    /// filesystem mutation happens on rejection.
    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        let lang = self.lang;
        if path.as_os_str().is_empty() {
            return Err(lang.s().err_project_path_empty.to_string());
        }
        let path_text = path.display().to_string();
        if path_has_json_extension(path) {
            return Err(lang::msg_project_json_save_rejected(lang, &path_text));
        }
        let text = self.project_ogon_string()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let parent_text = parent.display().to_string();
                fs::create_dir_all(parent).map_err(|error| {
                    lang::msg_create_project_folder(lang, &parent_text, &error.to_string())
                })?;
            }
        }
        write_project_file_atomic(path, &text)
            .map_err(|error| lang::msg_write_file(lang, &path_text, &error.to_string()))
    }

    /// Read, validate, and apply an OGON project file transactionally.
    ///
    /// Only OGON content (`.ogon` extension or `#!ogon` header) is accepted and
    /// parsed with [`Self::parse_project_ogon_for`]. `.json` files and JSON
    /// content are rejected with a clear localized error pointing at external
    /// CLI conversion; failures never leave partial editor state.
    pub fn load_from_path(&mut self, path: &Path) -> Result<(), String> {
        let lang = self.lang;
        let path_text = path.display().to_string();
        let text = fs::read_to_string(path)
            .map_err(|error| lang::msg_read_file(lang, &path_text, &error.to_string()))?;
        detect_project_format(path, &text, lang)?;
        let loaded = match lang {
            Lang::Ru => Self::parse_project_ogon(&text),
            Lang::En => Self::parse_project_ogon_for(&text, Lang::En),
        }
        .map_err(|error| lang::msg_parse_file(lang, &path_text, &error))?;
        self.apply_project(loaded);
        Ok(())
    }
}

/// Validated project contents ready to commit to an [`EditorModel`].
#[derive(Debug)]
pub struct LoadedProject {
    /// UI locale persisted in the project (Russian when absent in old files).
    pub lang: Lang,
    /// Theme mode.
    pub theme: ThemeMode,
    /// Rebuilt dock state with theme style.
    pub dock: DockUiState,
    /// Active workspace persisted in the project.
    pub workspace: Workspace,
    /// Full stored layout per workspace.
    pub workspace_layouts: [DockLayout; 8],
    /// Whether the bottom strip was collapsed when saved.
    pub bottom_collapsed: bool,
    /// Rebuilt node editor.
    pub graph: NodeEditor,
    /// Rebuilt node metadata.
    pub node_data: BTreeMap<EditorNodeId, EditorNodeData>,
    /// Rebuilt viewport state.
    pub viewport: ViewportState,
}

const KEY_CTRL_LEFT: i32 = 341;
const KEY_CTRL_RIGHT: i32 = 345;
const KEY_SHIFT_LEFT: i32 = 340;
const KEY_SHIFT_RIGHT: i32 = 344;
const KEY_ESCAPE: i32 = 256;
const KEY_TAB: i32 = 258;
const KEY_SPACE: i32 = 32;
const KEY_S: i32 = 83;
const KEY_L: i32 = 76;
const KEY_N: i32 = 78;
const KEY_Y: i32 = 89;
const KEY_Z: i32 = 90;
const KEY_W: i32 = 87;
const KEY_Q: i32 = 81;
const KEY_E: i32 = 69;
const KEY_R: i32 = 82;
const KEY_A: i32 = 65;
const KEY_D: i32 = 68;
const KEY_LEFT: i32 = 263;
const KEY_RIGHT: i32 = 262;
const KEY_UP: i32 = 265;
const KEY_DOWN: i32 = 264;
const KEY_DELETE: i32 = 261;
const KEY_HOME: i32 = 268;
const KEY_F: i32 = 70;
const KEY_F5: i32 = 294;
const KEY_F6: i32 = 295;
const KEY_F7: i32 = 296;
const KEY_1: i32 = 49;
const KEY_7: i32 = 55;

const SPLIT_OUT_WORLD: [bool; 1] = [false];
const SPLIT_ROOT: [bool; 0] = [];
const SPLIT_SECOND_WORLD: [bool; 2] = [false, true];
const SPLIT_SECOND_RIGHT: [bool; 1] = [true];
const SPLIT_RIGHT_VERTICAL: [bool; 2] = [true, true];
const SPLIT_CONSOLE_VERTICAL: [bool; 1] = [false];

fn find_split_ratio(
    layout: &DockLayout,
    viewport: Rect,
    dir: SplitDir,
    candidates: &[&[bool]],
) -> Option<(Vec<bool>, f32)> {
    let handles = layout.splitter_handles(viewport).ok()?;
    for candidate in candidates {
        if let Some(handle) = handles
            .iter()
            .find(|handle| handle.dir == dir && handle.path.as_slice() == *candidate)
        {
            return Some((handle.path.clone(), handle.ratio));
        }
    }
    None
}

fn set_layout_ratio(layout: &mut DockLayout, path: &[bool], ratio: f32) {
    if !ratio.is_finite() {
        return;
    }
    let clamped = ratio.clamp(0.1, 0.9);
    let _ = layout.set_split_ratio(path, clamped);
}

fn clamp_floating_panels(layout: &mut DockLayout, viewport: Rect) {
    let floating: Vec<(PanelId, Rect)> = layout
        .floating()
        .iter()
        .map(|entry| (entry.panel, entry.rect))
        .collect();
    for (panel, rect) in floating {
        let max_width = viewport.width().max(1.0);
        let max_height = viewport.height().max(1.0);
        let min_width = 120.0_f32.min(max_width);
        let min_height = 100.0_f32.min(max_height);
        let width = if rect.width().is_finite() {
            rect.width().clamp(min_width, max_width)
        } else {
            min_width
        };
        let height = if rect.height().is_finite() {
            rect.height().clamp(min_height, max_height)
        } else {
            min_height
        };
        let min_x = viewport.min.x;
        let min_y = viewport.min.y;
        let max_x = (viewport.max.x - width).max(min_x);
        let max_y = (viewport.max.y - height).max(min_y);
        let x = if rect.min.x.is_finite() {
            rect.min.x.clamp(min_x, max_x)
        } else {
            min_x
        };
        let y = if rect.min.y.is_finite() {
            rect.min.y.clamp(min_y, max_y)
        } else {
            min_y
        };
        if let Ok(clamped) = Rect::new(Vec2::new(x, y), Vec2::new(x + width, y + height)) {
            let _ = layout.set_floating_rect(panel, clamped);
        }
    }
}

fn clamp_workspace_layout(layout: &mut DockLayout, workspace: Workspace, viewport: Rect) {
    let width = viewport.width();
    let height = viewport.height();
    if !width.is_finite()
        || !height.is_finite()
        || width < 320.0
        || height < 240.0
        || layout.is_empty()
    {
        return;
    }
    clamp_floating_panels(layout, viewport);
    let scale = (width / 1024.0).clamp(0.45, 1.0);
    let scale_y = (height / 640.0).clamp(0.5, 1.0);
    let wide_scale = |extra: f32| scale.max(1.0 + extra);

    // Bottom tool dock height for World/Nodes (vertical root split).
    if matches!(workspace, Workspace::World | Workspace::Nodes) {
        if let Some((path, ratio)) =
            find_split_ratio(layout, viewport, SplitDir::Vertical, &[&SPLIT_ROOT])
        {
            let bottom = (1.0 - ratio).clamp(0.0, 1.0) * height;
            let min_bottom = 120.0_f32.min(height * 0.45);
            let max_bottom = (height * 0.34)
                .clamp(min_bottom, 190.0)
                .min((height - 80.0).max(min_bottom));
            let bottom = bottom.clamp(min_bottom, max_bottom);
            let top_ratio = ((height - bottom) / height).clamp(0.1, 0.9);
            set_layout_ratio(layout, &path, top_ratio);
        }
    }

    match workspace {
        Workspace::World
        | Workspace::Location
        | Workspace::Rigging
        | Workspace::Model
        | Workspace::Animation => {
            let out_candidates: [&[bool]; 2] = [&SPLIT_OUT_WORLD, &SPLIT_ROOT];
            let second_candidates: [&[bool]; 2] = [&SPLIT_SECOND_WORLD, &SPLIT_SECOND_RIGHT];
            let Some((out_path, r_out)) =
                find_split_ratio(layout, viewport, SplitDir::Horizontal, &out_candidates)
            else {
                return;
            };
            let Some((second_path, r_second)) =
                find_split_ratio(layout, viewport, SplitDir::Horizontal, &second_candidates)
            else {
                return;
            };
            let out_w = (r_out * width).clamp(1.0, width - 1.0);
            let remaining = (width - out_w).max(1.0);
            let center_w = (r_second * remaining).clamp(1.0, remaining - 1.0);
            let side_w = (remaining - center_w).max(1.0);
            let (min_out, max_out, min_side, max_side, min_center) =
                if workspace == Workspace::Rigging {
                    (
                        180.0 * scale,
                        230.0 * wide_scale(0.0),
                        330.0 * scale,
                        460.0 * wide_scale(0.0),
                        width * 0.42,
                    )
                } else {
                    (
                        190.0 * scale,
                        250.0 * wide_scale(0.0),
                        250.0 * scale,
                        330.0 * wide_scale(0.0),
                        width * 0.55,
                    )
                };
            let max_out_eff = max_out
                .max(min_out)
                .min((width * 0.35).max(min_out.min(width * 0.25)));
            let mut out_w = out_w.clamp(min_out.min(width * 0.25), max_out_eff);
            let min_side_eff = min_side.min(width * 0.4);
            let max_side_eff = max_side
                .max(min_side_eff)
                .min((width * 0.45).max(min_side_eff));
            let mut side_w = side_w.clamp(min_side_eff, max_side_eff);
            let budget = (width - min_center).max(2.0);
            if out_w + side_w > budget {
                let over = out_w + side_w - budget;
                let side_floor = min_side_eff.min(budget * 0.5);
                let shrink_side = over.min((side_w - side_floor).max(0.0));
                side_w -= shrink_side;
                let remaining_over = (out_w + side_w - budget).max(0.0);
                if remaining_over > 0.0 {
                    out_w = (out_w - remaining_over).max((budget - side_w).max(1.0));
                }
            }
            let center_w = (width - out_w - side_w).max(1.0);
            let r1 = (out_w / width).clamp(0.1, 0.9);
            let second_region = (width - out_w).max(1.0);
            let r2 = (center_w / second_region).clamp(0.1, 0.9);
            set_layout_ratio(layout, &out_path, r1);
            set_layout_ratio(layout, &second_path, r2);

            if workspace == Workspace::Location {
                if let Some((path, ratio)) = find_split_ratio(
                    layout,
                    viewport,
                    SplitDir::Vertical,
                    &[&SPLIT_RIGHT_VERTICAL],
                ) {
                    let min_panel = 130.0_f32.min(height * 0.3);
                    if height >= min_panel * 2.0 {
                        let min_ratio = min_panel / height;
                        let ratio = ratio.clamp(min_ratio, 1.0 - min_ratio);
                        set_layout_ratio(layout, &path, ratio);
                    }
                }
            }
        }
        Workspace::Nodes => {
            let candidates: [&[bool]; 2] = [&SPLIT_OUT_WORLD, &SPLIT_ROOT];
            if let Some((path, ratio)) =
                find_split_ratio(layout, viewport, SplitDir::Horizontal, &candidates)
            {
                let side = ((1.0 - ratio).clamp(0.0, 1.0) * width).clamp(1.0, width - 1.0);
                let min_side = 250.0 * scale;
                let max_side = 330.0 * wide_scale((width - 1280.0).max(0.0) / 5000.0);
                let min_main = width * 0.55;
                let max_side_allowed = (width - min_main).max(min_side.min(width * 0.3));
                let min_side_eff = min_side.min(max_side_allowed);
                let max_side_eff = max_side.max(min_side_eff).min(max_side_allowed);
                let side = side.clamp(min_side_eff, max_side_eff);
                let r = ((width - side) / width).clamp(0.1, 0.9);
                set_layout_ratio(layout, &path, r);
            }
        }
        Workspace::Assets | Workspace::Diagnostics => {
            if let Some((path, ratio)) =
                find_split_ratio(layout, viewport, SplitDir::Horizontal, &[&SPLIT_ROOT])
            {
                let side = ((1.0 - ratio).clamp(0.0, 1.0) * width).clamp(1.0, width - 1.0);
                let min_side = (if width < 1100.0 { 260.0 } else { 280.0 }) * scale.max(1.0 / 1.1);
                let max_side = if width < 1100.0 { 300.0 } else { 330.0 }
                    * wide_scale((width - 1280.0).max(0.0) / 6000.0);
                let min_main = width * 0.60;
                let max_side_allowed = (width - min_main).max(min_side.min(width * 0.3));
                let min_side_eff = min_side.min(max_side_allowed);
                let max_side_eff = max_side.max(min_side_eff).min(max_side_allowed);
                let side = side.clamp(min_side_eff, max_side_eff);
                let r = ((width - side) / width).clamp(0.1, 0.9);
                set_layout_ratio(layout, &path, r);
            }
            if workspace == Workspace::Diagnostics {
                if let Some((path, ratio)) = find_split_ratio(
                    layout,
                    viewport,
                    SplitDir::Vertical,
                    &[&SPLIT_CONSOLE_VERTICAL],
                ) {
                    let profiler = (1.0 - ratio).clamp(0.0, 1.0) * height;
                    let min_profiler = (140.0 * scale_y).min(height * 0.35);
                    let max_profiler = (height * 0.45).max(min_profiler);
                    let profiler = profiler.clamp(min_profiler, max_profiler);
                    let r = ((height - profiler) / height).clamp(0.1, 0.9);
                    set_layout_ratio(layout, &path, r);
                }
            }
        }
    }
}

fn push_search_result(
    results: &mut Vec<GlobalSearchResult>,
    query: &str,
    category: &'static str,
    label: String,
    detail: String,
    action: SearchAction,
) {
    if results.len() >= MAX_GLOBAL_SEARCH_RESULTS {
        return;
    }
    let query = query.trim().to_lowercase();
    if !query.is_empty()
        && !label.to_lowercase().contains(&query)
        && !detail.to_lowercase().contains(&query)
        && !action_search_text(action).contains(&query)
    {
        return;
    }
    results.push(GlobalSearchResult {
        category,
        label,
        detail,
        action,
    });
}

fn action_search_text(action: SearchAction) -> String {
    match action {
        SearchAction::SwitchWorkspace(workspace) => workspace.id().to_string(),
        SearchAction::Command(command) => format!("{command:?}").to_lowercase(),
        SearchAction::FocusPanel(panel) => panel.persisted_name().to_string(),
        SearchAction::SelectSandbox(selection) => format!("sandbox {selection:?}").to_lowercase(),
        SearchAction::SelectLocationObject(index) => format!("location object {index}"),
        SearchAction::SelectGraphNode(id) => format!("graph node {}", id.get()),
        SearchAction::SelectContent(index) => format!("content asset {index}"),
        SearchAction::SelectSkeletonJoint(index) => format!("rig joint {index}"),
    }
}

/// Whether every component is exactly positive or negative zero.
///
/// This preserves IEEE `== 0.0` semantics (including `-0.0`) without triggering
/// strict floating-point comparison lints on arrays.
fn is_zero_vec3(values: [f32; 3]) -> bool {
    values
        .iter()
        .all(|value| matches!(value.to_bits(), 0 | 0x8000_0000))
}

fn quaternion_euler_degrees(quaternion: threetone::math::Quaternion) -> [f32; 3] {
    if !quaternion.is_finite() {
        return [0.0, 0.0, 0.0];
    }
    let length = (quaternion.x * quaternion.x
        + quaternion.y * quaternion.y
        + quaternion.z * quaternion.z
        + quaternion.w * quaternion.w)
        .sqrt();
    if !length.is_finite() || length <= f32::EPSILON {
        return [0.0, 0.0, 0.0];
    }
    let x_axis = quaternion.x / length;
    let y_axis = quaternion.y / length;
    let z_axis = quaternion.z / length;
    let w_axis = quaternion.w / length;
    let sin_pitch = (2.0 * (w_axis * x_axis - y_axis * z_axis)).clamp(-1.0, 1.0);
    let pitch = sin_pitch.asin();
    let yaw = (2.0 * (w_axis * y_axis + x_axis * z_axis))
        .atan2(1.0 - 2.0 * (x_axis * x_axis + y_axis * y_axis));
    let roll = (2.0 * (w_axis * z_axis + x_axis * y_axis))
        .atan2(1.0 - 2.0 * (x_axis * x_axis + z_axis * z_axis));
    let out = [pitch.to_degrees(), yaw.to_degrees(), roll.to_degrees()];
    if out.iter().all(|value| value.is_finite()) {
        out
    } else {
        [0.0, 0.0, 0.0]
    }
}

fn wrap_degrees(mut degrees: f32) -> f32 {
    if !degrees.is_finite() {
        return 0.0;
    }
    degrees = (degrees + 180.0).rem_euclid(360.0) - 180.0;
    if degrees <= -180.0 {
        degrees += 360.0;
    }
    degrees
}

fn quaternion_from_euler_degrees(euler: [f32; 3]) -> Option<threetone::math::Quaternion> {
    if euler.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let [pitch_deg, yaw_deg, roll_deg] = euler;
    let (sp, cp) = (pitch_deg * 0.5).to_radians().sin_cos();
    let (sy, cy) = (yaw_deg * 0.5).to_radians().sin_cos();
    let (sr, cr) = (roll_deg * 0.5).to_radians().sin_cos();
    // Rotor order matching `quaternion_euler_degrees`: qy * qx * qz.
    let qx = threetone::math::Quaternion {
        x: sp,
        y: 0.0,
        z: 0.0,
        w: cp,
    };
    let qy = threetone::math::Quaternion {
        x: 0.0,
        y: sy,
        z: 0.0,
        w: cy,
    };
    let qz = threetone::math::Quaternion {
        x: 0.0,
        y: 0.0,
        z: sr,
        w: cr,
    };
    let q = quaternion_mul(qy, quaternion_mul(qx, qz));
    let length = (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w).sqrt();
    if !length.is_finite() || length <= f32::EPSILON {
        return None;
    }
    let out = threetone::math::Quaternion {
        x: q.x / length,
        y: q.y / length,
        z: q.z / length,
        w: q.w / length,
    };
    out.is_finite().then_some(out)
}

fn quaternion_mul(
    a: threetone::math::Quaternion,
    b: threetone::math::Quaternion,
) -> threetone::math::Quaternion {
    threetone::math::Quaternion {
        x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    }
}

static PROJECT_SAVE_COUNTER: AtomicU64 = AtomicU64::new(0);

struct ProjectOgonFields {
    lang: Lang,
    theme: ThemeMode,
    workspace: Workspace,
    bottom_collapsed: bool,
    dock_layout: DockLayout,
    workspace_layouts: [DockLayout; 8],
    viewport: ViewportState,
}

fn session_op_edit_kind(op: &LocationOp) -> EditorEditKind {
    match op {
        LocationOp::SetObjectConfig { .. } | LocationOp::SetObjectLayer { .. } => {
            EditorEditKind::LocationAdjust
        }
        _ => EditorEditKind::LocationTransform,
    }
}

fn write_project_file_atomic(path: &Path, text: &str) -> io::Result<()> {
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "project path has no file name")
        })?;
    let counter = PROJECT_SAVE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp_name = format!(".{file_name}.{}.{}.tmp", std::process::id(), counter);
    let temp_path = path.with_file_name(temp_name);
    if let Err(error) = fs::write(&temp_path, text) {
        let _ = fs::remove_file(&temp_path);
        return Err(error);
    }
    if let Err(error) = fs::rename(&temp_path, path) {
        let _ = fs::remove_file(&temp_path);
        return Err(error);
    }
    Ok(())
}

fn path_has_json_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
}

fn detect_project_format(path: &Path, text: &str, lang: Lang) -> Result<(), String> {
    let trimmed = text.trim_start_matches(|ch: char| ch.is_whitespace() || ch == '\u{feff}');
    let has_json_header = trimmed.starts_with('{') || trimmed.starts_with('[');
    if path_has_json_extension(path) || has_json_header {
        return Err(lang::msg_project_json_not_internal(
            lang,
            &path.display().to_string(),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SceneFileFormat {
    Ogon,
}

impl SceneFileFormat {
    const fn label(self) -> &'static str {
        match self {
            Self::Ogon => "OGON",
        }
    }
}

fn detect_scene_file_format(
    path: &Path,
    text: &str,
    lang: Lang,
) -> Result<SceneFileFormat, String> {
    let trimmed = text.trim_start_matches(|ch: char| ch.is_whitespace() || ch == '\u{feff}');
    let has_ogon_header = trimmed.starts_with("#!ogon");
    let has_json_header = trimmed.starts_with('{') || trimmed.starts_with('[');
    let path_text = path.display().to_string();
    if path_has_json_extension(path) || has_json_header {
        return Err(lang::msg_scene_json_not_internal(lang, &path_text));
    }
    let extension = path.extension().and_then(|ext| ext.to_str());
    if extension.is_some_and(|ext| ext.eq_ignore_ascii_case("ogon")) || has_ogon_header {
        Ok(SceneFileFormat::Ogon)
    } else {
        Err(lang::msg_scene_format_unknown(lang, &path_text))
    }
}

fn ensure_scene_save_format(path: &Path, lang: Lang) -> Result<SceneFileFormat, String> {
    if path_has_json_extension(path) {
        return Err(lang::msg_scene_json_save_rejected(
            lang,
            &path.display().to_string(),
        ));
    }
    Ok(SceneFileFormat::Ogon)
}

fn load_location_scene_source(
    path: &Path,
    lang: Lang,
) -> Result<(SceneFileFormat, String), String> {
    if path.as_os_str().is_empty() {
        return Err(lang::msg_location_path_empty(lang));
    }
    let path_text = path.display().to_string();
    let text = fs::read_to_string(path)
        .map_err(|error| lang::msg_read_file(lang, &path_text, &error.to_string()))?;
    let format = detect_scene_file_format(path, &text, lang)?;
    Ok((format, text))
}

fn ogon_f32_value(value: f32, field: &str, lang: Lang) -> Result<OgonValue, String> {
    if !value.is_finite() {
        return Err(lang::msg_project_ogon_nonfinite(lang, field));
    }
    Ok(OgonValue::Float(f64::from(value)))
}

fn ogon_f64_value(value: f64, field: &str, lang: Lang) -> Result<OgonValue, String> {
    if !value.is_finite() {
        return Err(lang::msg_project_ogon_nonfinite(lang, field));
    }
    Ok(OgonValue::Float(value))
}

fn viewport_to_ogon_value(viewport: &ViewportState, lang: Lang) -> Result<OgonValue, String> {
    let mut map = BTreeMap::new();
    map.insert(
        "yaw".to_string(),
        ogon_f32_value(viewport.yaw, "viewport.yaw", lang)?,
    );
    map.insert(
        "pitch".to_string(),
        ogon_f32_value(viewport.pitch, "viewport.pitch", lang)?,
    );
    map.insert(
        "distance".to_string(),
        ogon_f32_value(viewport.distance, "viewport.distance", lang)?,
    );
    let mut target = Vec::with_capacity(3);
    for component in viewport.target {
        target.push(ogon_f32_value(component, "viewport.target", lang)?);
    }
    map.insert("target".to_string(), OgonValue::Array(target));
    map.insert("running".to_string(), OgonValue::Bool(viewport.running));
    map.insert("paused".to_string(), OgonValue::Bool(viewport.paused));
    map.insert(
        "phase".to_string(),
        ogon_f32_value(viewport.phase, "viewport.phase", lang)?,
    );
    map.insert(
        "mesh_shape".to_string(),
        OgonValue::String(viewport.mesh_shape.as_str().to_string()),
    );
    map.insert(
        "texture_preview".to_string(),
        OgonValue::String(viewport.texture_preview.as_str().to_string()),
    );
    Ok(OgonValue::Object(map))
}

fn param_value_to_ogon(
    spec: &ParamSpec,
    value: &ParamValue,
    node_id: u64,
    lang: Lang,
) -> Result<OgonValue, String> {
    validate_param(spec, value, lang)
        .map_err(|error| lang::msg_graph_node_context(lang, node_id, &error))?;
    let context = lang::msg_param_context(lang, node_id, spec.name);
    match value {
        ParamValue::Number(number) => ogon_f64_value(*number, &context, lang),
        ParamValue::Integer(number) => Ok(OgonValue::Int(*number)),
        ParamValue::Vector3(components) => {
            let mut items = Vec::with_capacity(3);
            for component in components {
                items.push(ogon_f32_value(*component, &context, lang)?);
            }
            Ok(OgonValue::Array(items))
        }
        ParamValue::Bool(flag) => Ok(OgonValue::Bool(*flag)),
        ParamValue::Text(text) => Ok(OgonValue::String(text.clone())),
    }
}

fn check_ogon_keys_optional(
    object: &BTreeMap<String, OgonValue>,
    required: &[&str],
    optional: &[&str],
    context: &str,
    lang: Lang,
) -> Result<(), String> {
    for key in object.keys() {
        if !required.contains(&key.as_str()) && !optional.contains(&key.as_str()) {
            return Err(lang::msg_json_unknown_field(lang, context, key));
        }
    }
    for key in required {
        if !object.contains_key(*key) {
            return Err(lang::msg_json_missing_field(lang, context, key));
        }
    }
    Ok(())
}

fn check_ogon_keys(
    object: &BTreeMap<String, OgonValue>,
    expected: &[&str],
    context: &str,
    lang: Lang,
) -> Result<(), String> {
    check_ogon_keys_optional(object, expected, &[], context, lang)
}

fn ogon_field<'a>(
    object: &'a BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
    lang: Lang,
) -> Result<&'a OgonValue, String> {
    object
        .get(key)
        .ok_or_else(|| lang::msg_json_missing_field(lang, context, key))
}

fn ogon_object<'a>(
    value: &'a OgonValue,
    context: &str,
    lang: Lang,
) -> Result<&'a BTreeMap<String, OgonValue>, String> {
    value
        .as_object()
        .ok_or_else(|| lang::msg_ogon_expected_object(lang, context))
}

fn ogon_string<'a>(value: &'a OgonValue, context: &str, lang: Lang) -> Result<&'a str, String> {
    value
        .as_str()
        .ok_or_else(|| lang::msg_ogon_expected_type(lang, context, "string", value.type_name()))
}

fn ogon_bool(value: &OgonValue, context: &str, lang: Lang) -> Result<bool, String> {
    value
        .as_bool()
        .ok_or_else(|| lang::msg_ogon_expected_type(lang, context, "bool", value.type_name()))
}

fn ogon_f64(value: &OgonValue, context: &str, lang: Lang) -> Result<f64, String> {
    match value {
        OgonValue::Float(number) => {
            if number.is_finite() {
                Ok(*number)
            } else {
                Err(lang::msg_project_ogon_nonfinite(lang, context))
            }
        }
        OgonValue::Int(number) => Ok(*number as f64),
        other => Err(lang::msg_ogon_expected_type(
            lang,
            context,
            "number",
            other.type_name(),
        )),
    }
}

fn ogon_f32(value: &OgonValue, context: &str, lang: Lang) -> Result<f32, String> {
    let number = ogon_f64(value, context, lang)?;
    let converted = number as f32;
    if converted.is_finite() {
        Ok(converted)
    } else {
        Err(lang::msg_json_out_of_range(lang, context))
    }
}

fn ogon_f32_array<const N: usize>(
    value: &OgonValue,
    context: &str,
    lang: Lang,
) -> Result<[f32; N], String> {
    let array = value
        .as_array()
        .ok_or_else(|| lang::msg_ogon_expected_type(lang, context, "array", value.type_name()))?;
    if array.len() != N {
        return Err(lang::msg_json_array_len(lang, context, N, array.len()));
    }
    let mut out = [0.0_f32; N];
    for (index, item) in array.iter().enumerate() {
        out[index] = ogon_f32(item, context, lang)?;
    }
    Ok(out)
}

fn parse_ogon_node_id(id: &str, lang: Lang) -> Result<u64, String> {
    if id.is_empty() || !id.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(lang::msg_project_ogon_node_id(lang, id));
    }
    if id.len() > 1 && id.starts_with('0') {
        return Err(lang::msg_project_ogon_node_id(lang, id));
    }
    let value = id
        .parse::<u64>()
        .map_err(|_| lang::msg_project_ogon_node_id(lang, id))?;
    if value == 0 {
        return Err(lang::msg_graph_node_id_zero(lang));
    }
    Ok(value)
}

fn parse_dock_layout_ogon(value: &OgonValue, lang: Lang) -> Result<DockLayout, String> {
    let layout = DockLayout::from_ogon_value(value)
        .map_err(|error| lang::msg_dock_layout_context(lang, &error.to_string()))?;
    layout
        .validate()
        .map_err(|error| lang::msg_dock_layout_context(lang, &error.to_string()))?;
    Ok(layout)
}

fn parse_viewport_ogon(value: &OgonValue, lang: Lang) -> Result<ViewportState, String> {
    let object = ogon_object(value, "viewport", lang)?;
    check_ogon_keys(
        object,
        &[
            "yaw",
            "pitch",
            "distance",
            "target",
            "running",
            "paused",
            "phase",
            "mesh_shape",
            "texture_preview",
        ],
        "viewport",
        lang,
    )?;
    let yaw = ogon_f32(
        ogon_field(object, "yaw", "viewport", lang)?,
        "viewport.yaw",
        lang,
    )?;
    let pitch = ogon_f32(
        ogon_field(object, "pitch", "viewport", lang)?,
        "viewport.pitch",
        lang,
    )?;
    if !(-1.25..=1.45).contains(&pitch) {
        return Err(lang::msg_viewport_range(lang, "viewport.pitch", pitch));
    }
    let distance = ogon_f32(
        ogon_field(object, "distance", "viewport", lang)?,
        "viewport.distance",
        lang,
    )?;
    if !(1.5..=30.0).contains(&distance) {
        return Err(lang::msg_viewport_range(
            lang,
            "viewport.distance",
            distance,
        ));
    }
    let target = ogon_f32_array::<3>(
        ogon_field(object, "target", "viewport", lang)?,
        "viewport.target",
        lang,
    )?;
    if target.iter().any(|component| component.abs() > 100.0) {
        return Err(lang::msg_viewport_target_range(lang));
    }
    let running = ogon_bool(
        ogon_field(object, "running", "viewport", lang)?,
        "viewport.running",
        lang,
    )?;
    let paused = ogon_bool(
        ogon_field(object, "paused", "viewport", lang)?,
        "viewport.paused",
        lang,
    )?;
    let phase = ogon_f32(
        ogon_field(object, "phase", "viewport", lang)?,
        "viewport.phase",
        lang,
    )?;
    let mesh_shape = MeshShape::parse_for(
        ogon_string(
            ogon_field(object, "mesh_shape", "viewport", lang)?,
            "viewport.mesh_shape",
            lang,
        )?,
        lang,
    )?;
    let texture_preview = TexturePreview::parse_for(
        ogon_string(
            ogon_field(object, "texture_preview", "viewport", lang)?,
            "viewport.texture_preview",
            lang,
        )?,
        lang,
    )?;
    Ok(ViewportState {
        yaw,
        pitch,
        distance,
        target,
        running,
        paused,
        phase,
        mesh_shape,
        texture_preview,
        applied: AppliedScene::with_defaults(lang),
    })
}

fn parse_param_value_ogon(
    spec: &ParamSpec,
    raw: &OgonValue,
    node_id: u64,
    lang: Lang,
) -> Result<ParamValue, String> {
    let context = lang::msg_param_context(lang, node_id, spec.name);
    match spec.control {
        ParamControl::Float { .. } | ParamControl::Unit => {
            let number = match raw {
                OgonValue::Float(value) => {
                    if value.is_finite() {
                        *value
                    } else {
                        return Err(lang::msg_project_ogon_nonfinite(lang, &context));
                    }
                }
                OgonValue::Int(value) => *value as f64,
                other => {
                    return Err(lang::msg_ogon_expected_type(
                        lang,
                        &context,
                        "number",
                        other.type_name(),
                    ));
                }
            };
            Ok(ParamValue::Number(number))
        }
        ParamControl::Integer { .. } => match raw {
            OgonValue::Int(value) => Ok(ParamValue::Integer(*value)),
            other => Err(lang::msg_ogon_expected_type(
                lang,
                &context,
                "int",
                other.type_name(),
            )),
        },
        ParamControl::Vec3Unit => {
            let Some(array) = raw.as_array() else {
                return Err(lang::msg_ogon_expected_type(
                    lang,
                    &context,
                    "vec3",
                    raw.type_name(),
                ));
            };
            if array.len() != 3 {
                return Err(lang::msg_json_array_len(lang, &context, 3, array.len()));
            }
            let mut components = [0.0_f32; 3];
            for (index, item) in array.iter().enumerate() {
                components[index] = ogon_f32(item, &context, lang)?;
            }
            Ok(ParamValue::Vector3(components))
        }
        ParamControl::Bool => match raw {
            OgonValue::Bool(flag) => Ok(ParamValue::Bool(*flag)),
            other => Err(lang::msg_ogon_expected_type(
                lang,
                &context,
                "bool",
                other.type_name(),
            )),
        },
        ParamControl::TextCycle(_) => match raw {
            OgonValue::String(text) => Ok(ParamValue::Text(text.clone())),
            other => Err(lang::msg_ogon_expected_type(
                lang,
                &context,
                "string",
                other.type_name(),
            )),
        },
    }
}

type NodeRecord = (u64, NodeKind, [f32; 2], BTreeMap<String, ParamValue>);

fn parse_graph_ogon(
    nodes: &[&OgonNode],
    edges: &[&OgonEdge],
    lang: Lang,
) -> Result<(NodeEditor, BTreeMap<EditorNodeId, EditorNodeData>), String> {
    if nodes.len() > MAX_PROJECT_NODES {
        return Err(lang::msg_graph_nodes_limit(
            lang,
            nodes.len(),
            MAX_PROJECT_NODES,
        ));
    }
    if edges.len() > MAX_PROJECT_LINKS {
        return Err(lang::msg_graph_links_limit(
            lang,
            edges.len(),
            MAX_PROJECT_LINKS,
        ));
    }
    let mut records: Vec<NodeRecord> = Vec::with_capacity(nodes.len());
    for node in nodes {
        let context = "graph node";
        if !node.tags.is_empty() {
            return Err(lang::msg_project_ogon_unexpected_tags(lang, context));
        }
        check_ogon_keys(
            &node.attributes,
            &["kind", "position", "parameters"],
            context,
            lang,
        )?;
        let old_id = parse_ogon_node_id(&node.id, lang)?;
        if records.iter().any(|(existing, ..)| *existing == old_id) {
            return Err(lang::msg_graph_node_id_duplicate(lang, old_id));
        }
        let kind_text = ogon_string(
            ogon_field(&node.attributes, "kind", context, lang)?,
            "graph node kind",
            lang,
        )?;
        let kind = NodeKind::parse_for(kind_text, lang)?;
        let position = ogon_f32_array::<2>(
            ogon_field(&node.attributes, "position", context, lang)?,
            "graph node position",
            lang,
        )?;
        let params_value = ogon_field(&node.attributes, "parameters", context, lang)?;
        let params_object = params_value
            .as_object()
            .ok_or_else(|| lang::msg_graph_node_params_expected_object(lang))?;
        let mut params = BTreeMap::new();
        for (name, raw) in params_object {
            let spec = kind
                .param_spec(name)
                .ok_or_else(|| lang::msg_graph_node_unknown_param(lang, old_id, name))?;
            let parsed = parse_param_value_ogon(spec, raw, old_id, lang)?;
            validate_param(spec, &parsed, lang)
                .map_err(|error| lang::msg_graph_node_context(lang, old_id, &error))?;
            params.insert(name.clone(), parsed);
        }
        for spec in kind.param_specs() {
            if !params.contains_key(spec.name) {
                return Err(lang::msg_graph_node_missing_param(lang, old_id, spec.name));
            }
        }
        records.push((old_id, kind, position, params));
    }
    records.sort_by_key(|record| record.0);
    let mut editor = NodeEditor::new();
    if let Ok(camera) = EditorCamera::new([10.0, 40.0], 0.62) {
        *editor.camera_mut() = camera;
    }
    let mut id_map: BTreeMap<u64, EditorNodeId> = BTreeMap::new();
    let mut node_data = BTreeMap::new();
    for (old_id, kind, position, params) in records {
        let spec = NodeSpec::new(
            kind.title(lang),
            position,
            kind.node_size(),
            kind.inputs(),
            kind.outputs(),
        );
        let new_id = editor
            .add_node(spec)
            .map_err(|error| lang::msg_graph_node_context(lang, old_id, &error.to_string()))?;
        id_map.insert(old_id, new_id);
        node_data.insert(new_id, EditorNodeData { kind, params });
    }
    for edge in edges {
        if edge.bidirectional
            || !edge.backward_type.is_empty()
            || !edge.backward_endpoints.is_empty()
        {
            return Err(lang::msg_project_ogon_edge_shape(lang));
        }
        if edge.forward_type != PROJECT_OGON_LINK_TYPE {
            return Err(lang::msg_project_ogon_edge_type(lang, &edge.forward_type));
        }
        if !edge.attributes.is_empty() || !edge.tags.is_empty() {
            return Err(lang::msg_project_ogon_edge_extra(lang));
        }
        if edge.forward_endpoints.len() != 2 {
            return Err(lang::msg_project_ogon_edge_endpoints(
                lang,
                edge.forward_endpoints.len(),
            ));
        }
        let Some(source) = edge.forward_endpoints.first() else {
            return Err(lang::msg_project_ogon_edge_endpoints(
                lang,
                edge.forward_endpoints.len(),
            ));
        };
        let Some(target) = edge.forward_endpoints.get(1) else {
            return Err(lang::msg_project_ogon_edge_endpoints(
                lang,
                edge.forward_endpoints.len(),
            ));
        };
        if source.role != OgonRole::Out || target.role != OgonRole::In {
            return Err(lang::msg_project_ogon_edge_shape(lang));
        }
        let from_old = parse_ogon_node_id(&source.node_id, lang)?;
        let to_old = parse_ogon_node_id(&target.node_id, lang)?;
        let from_node = id_map
            .get(&from_old)
            .copied()
            .ok_or_else(|| lang::msg_graph_link_unknown_node(lang, from_old))?;
        let to_node = id_map
            .get(&to_old)
            .copied()
            .ok_or_else(|| lang::msg_graph_link_unknown_node(lang, to_old))?;
        let from_ports = editor
            .node(from_node)
            .map_err(|error| lang::msg_graph_node_context(lang, from_old, &error.to_string()))?
            .outputs()
            .len();
        let from_port = usize::try_from(source.port).map_err(|_| {
            lang::msg_project_ogon_link_port(lang, "from_port", source.port, from_old)
        })?;
        if from_port >= from_ports {
            return Err(lang::msg_project_ogon_link_port(
                lang,
                "from_port",
                source.port,
                from_old,
            ));
        }
        let to_ports = editor
            .node(to_node)
            .map_err(|error| lang::msg_graph_node_context(lang, to_old, &error.to_string()))?
            .inputs()
            .len();
        let to_port = usize::try_from(target.port)
            .map_err(|_| lang::msg_project_ogon_link_port(lang, "to_port", target.port, to_old))?;
        if to_port >= to_ports {
            return Err(lang::msg_project_ogon_link_port(
                lang,
                "to_port",
                target.port,
                to_old,
            ));
        }
        let from_port_u32 = u32::try_from(from_port).map_err(|_| {
            lang::msg_project_ogon_link_port(lang, "from_port", source.port, from_old)
        })?;
        let to_port_u32 = u32::try_from(to_port)
            .map_err(|_| lang::msg_project_ogon_link_port(lang, "to_port", target.port, to_old))?;
        editor
            .connect(
                PortRef {
                    node: from_node,
                    port: from_port_u32,
                    direction: PortDirection::Output,
                },
                PortRef {
                    node: to_node,
                    port: to_port_u32,
                    direction: PortDirection::Input,
                },
            )
            .map_err(|error| lang::msg_graph_link_context(lang, &error.to_string()))?;
    }
    Ok((editor, node_data))
}

fn parse_project_ogon_node(node: &OgonNode, error_lang: Lang) -> Result<ProjectOgonFields, String> {
    if !node.tags.is_empty() {
        return Err(lang::msg_project_ogon_unexpected_tags(
            error_lang, "project",
        ));
    }
    check_ogon_keys(
        &node.attributes,
        &[
            "schema",
            "language",
            "theme",
            "workspace",
            "bottom_collapsed",
            "dock",
            "workspaces",
            "viewport",
        ],
        "project",
        error_lang,
    )?;
    let schema = match ogon_field(&node.attributes, "schema", "project", error_lang)? {
        OgonValue::Int(value) => *value,
        other => {
            return Err(lang::msg_ogon_expected_type(
                error_lang,
                "project.schema",
                "int",
                other.type_name(),
            ));
        }
    };
    if schema != PROJECT_SCHEMA as i64 {
        let found = u64::try_from(schema).unwrap_or(u64::MAX);
        return Err(lang::msg_unsupported_schema(error_lang, found));
    }
    let language_text = ogon_string(
        ogon_field(&node.attributes, "language", "project", error_lang)?,
        "project.language",
        error_lang,
    )?;
    let Ok(lang) = Lang::parse(language_text) else {
        return Err(lang::msg_unknown_lang(error_lang, language_text));
    };
    let theme = ThemeMode::parse_for(
        ogon_string(
            ogon_field(&node.attributes, "theme", "project", lang)?,
            "project.theme",
            lang,
        )?,
        lang,
    )?;
    let workspace = Workspace::parse_for(
        ogon_string(
            ogon_field(&node.attributes, "workspace", "project", lang)?,
            "project.workspace",
            lang,
        )?,
        lang,
    )?;
    let bottom_collapsed = ogon_bool(
        ogon_field(&node.attributes, "bottom_collapsed", "project", lang)?,
        "project.bottom_collapsed",
        lang,
    )?;
    let dock_layout =
        parse_dock_layout_ogon(ogon_field(&node.attributes, "dock", "project", lang)?, lang)?;
    let workspaces = ogon_object(
        ogon_field(&node.attributes, "workspaces", "project", lang)?,
        "project.workspaces",
        lang,
    )?;
    let mut workspace_layouts = Workspace::ALL.map(default_workspace_layout);
    let mut active_in_map = false;
    for (key, entry) in workspaces {
        let parsed_workspace = Workspace::parse_for(key, lang)?;
        let layout = parse_dock_layout_ogon(entry, lang)?;
        if parsed_workspace == workspace {
            active_in_map = true;
        }
        workspace_layouts[parsed_workspace.index()] = layout;
    }
    if !active_in_map {
        workspace_layouts[workspace.index()] = dock_layout.clone();
    }
    let viewport = parse_viewport_ogon(
        ogon_field(&node.attributes, "viewport", "project", lang)?,
        lang,
    )?;
    Ok(ProjectOgonFields {
        lang,
        theme,
        workspace,
        bottom_collapsed,
        dock_layout,
        workspace_layouts,
        viewport,
    })
}

fn parse_project_ogon_document(
    document: &OgonDocument,
    error_lang: Lang,
) -> Result<LoadedProject, String> {
    let metadata = &document.metadata;
    let version = metadata
        .version
        .as_deref()
        .ok_or_else(|| lang::msg_project_ogon_missing_metadata(error_lang, "version"))?;
    if version != OGON_VERSION {
        return Err(lang::msg_project_ogon_version(
            error_lang,
            OGON_VERSION,
            version,
        ));
    }
    let format = metadata
        .custom
        .get("format")
        .map(String::as_str)
        .ok_or_else(|| lang::msg_project_ogon_missing_metadata(error_lang, "format"))?;
    if format != PROJECT_OGON_FORMAT {
        return Err(lang::msg_project_ogon_format(
            error_lang,
            PROJECT_OGON_FORMAT,
            format,
        ));
    }
    let schema = metadata
        .custom
        .get("schema")
        .map(String::as_str)
        .ok_or_else(|| lang::msg_project_ogon_missing_metadata(error_lang, "schema"))?;
    if schema != PROJECT_OGON_SCHEMA {
        return Err(lang::msg_project_ogon_schema(
            error_lang,
            PROJECT_OGON_SCHEMA,
            schema,
        ));
    }
    if metadata.author.is_some() {
        return Err(lang::msg_project_ogon_unknown_metadata(
            error_lang, "author",
        ));
    }
    if metadata.description.is_some() {
        return Err(lang::msg_project_ogon_unknown_metadata(
            error_lang,
            "description",
        ));
    }
    for key in metadata.custom.keys() {
        if key != "format" && key != "schema" {
            return Err(lang::msg_project_ogon_unknown_metadata(error_lang, key));
        }
    }
    if !document.schemas.is_empty()
        || !document.graph.data_blocks.is_empty()
        || !document.graph.tables.is_empty()
        || !document.graph.templates.is_empty()
    {
        return Err(lang::msg_project_ogon_unexpected_blocks(error_lang));
    }
    let mut project_node: Option<&OgonNode> = None;
    let mut graph_nodes: Vec<&OgonNode> = Vec::new();
    for node in &document.graph.nodes {
        if node.type_name == PROJECT_OGON_NODE_TYPE && node.id == "project" {
            if project_node.replace(node).is_some() {
                return Err(lang::msg_project_ogon_unknown_node(
                    error_lang,
                    &node.type_name,
                    &node.id,
                ));
            }
        } else if node.type_name == PROJECT_OGON_GRAPH_NODE_TYPE {
            graph_nodes.push(node);
        } else {
            return Err(lang::msg_project_ogon_unknown_node(
                error_lang,
                &node.type_name,
                &node.id,
            ));
        }
    }
    let project_node =
        project_node.ok_or_else(|| lang::msg_project_ogon_missing_project(error_lang))?;
    let fields = parse_project_ogon_node(project_node, error_lang)?;
    let lang = fields.lang;
    let edges: Vec<&OgonEdge> = document.graph.edges.iter().collect();
    let (graph, node_data) = parse_graph_ogon(&graph_nodes, &edges, lang)?;
    let dock = DockUiState::with_config_and_style(
        fields.dock_layout,
        DockUiConfig::default(),
        dock_style(fields.theme),
    )
    .map_err(|error| lang::msg_dock_layout_context(lang, &error.to_string()))?;
    Ok(LoadedProject {
        lang,
        theme: fields.theme,
        dock,
        workspace: fields.workspace,
        workspace_layouts: fields.workspace_layouts,
        bottom_collapsed: fields.bottom_collapsed,
        graph,
        node_data,
        viewport: fields.viewport,
    })
}

/// Fill `out` with normalized frame-time bars from the profiler history.
///
/// `out` is cleared and reused so the caller can keep one preallocated buffer.
/// Values are `total_seconds / max_total_seconds` in `0.0..=1.0` (0 when empty).
pub fn fill_sparkline(profiler: &FrameProfiler, out: &mut Vec<f32>, max_bars: usize) {
    out.clear();
    if max_bars == 0 {
        return;
    }
    let total = profiler.len();
    let skip = total.saturating_sub(max_bars);
    let mut max_seconds = 0.0_f32;
    for sample in profiler.iter().skip(skip) {
        if sample.total_seconds.is_finite() && sample.total_seconds > max_seconds {
            max_seconds = sample.total_seconds;
        }
    }
    for sample in profiler.iter().skip(skip) {
        let value = if max_seconds > 0.0 && sample.total_seconds.is_finite() {
            (sample.total_seconds / max_seconds).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.push(value);
    }
}

/// Format a byte count for the content browser/inspector.
#[must_use]
pub fn human_bytes(lang: Lang, bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let s = lang.s();
    let value = bytes as f64;
    if value >= GIB {
        format!("{:.2} {}", value / GIB, s.unit_gib)
    } else if value >= MIB {
        format!("{:.2} {}", value / MIB, s.unit_mib)
    } else if value >= KIB {
        format!("{:.1} {}", value / KIB, s.unit_kib)
    } else {
        format!("{bytes} {}", s.unit_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use threetone::input::{ButtonState, InputEvent, InputSnapshot, InputState};
    use threetone::profile::FrameProfiler;

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_path(label: &str) -> PathBuf {
        let counter = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "3tone_editor_test_{}_{}_{}.ogon",
            std::process::id(),
            label,
            counter
        ))
    }

    fn model() -> EditorModel {
        EditorModel::new(temp_path("project"), None)
    }

    fn model_with_content(dir: &Path) -> EditorModel {
        EditorModel::new(temp_path("content"), Some(dir))
    }

    fn port(node: EditorNodeId, port: u32, direction: PortDirection) -> PortRef {
        PortRef {
            node,
            port,
            direction,
        }
    }

    fn snapshot_with(events: impl IntoIterator<Item = InputEvent>) -> InputSnapshot {
        let mut state = InputState::new();
        state.update(events)
    }

    #[test]
    fn sample_graph_has_typed_nodes_links_and_executes() {
        let model = model();
        assert!(model.graph.node_count() >= 7);
        assert!(model.graph.link_count() >= 4);
        assert!(model.node_data.len() == model.graph.node_count());
        let output = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::SceneOutput)
            .map(|(id, _)| *id)
            .unwrap();
        let node = model.graph.node(output).unwrap();
        assert_eq!(node.inputs().len(), 4);
        let summary = model.viewport.applied.summary.clone();
        assert!(summary.contains("текстура 64x64"), "summary: {summary}");
        assert!(summary.contains("скорость=0.70"), "summary: {summary}");
        assert!(summary.contains("яркость=0.77"), "summary: {summary}");
        assert!(model.viewport.applied.texture.is_some());
        assert!(model.viewport.applied.checker.is_some());
        assert!(model.viewport.applied.noise.is_some());
        let report = model.last_result.clone().unwrap();
        assert!(report.ok);
    }

    #[test]
    fn add_remove_and_connect_validate_types_and_cycles() {
        let mut model = model();
        let before = model.graph.node_count();
        let extra = model.add_node(NodeKind::Gain).unwrap();
        assert_eq!(model.graph.node_count(), before + 1);
        let number = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::ConstantFloat)
            .map(|(id, _)| *id)
            .unwrap();
        let checker = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::CheckerTexture)
            .map(|(id, _)| *id)
            .unwrap();
        // Type mismatch: number output -> texture input (SceneOutput texture port).
        let output = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::SceneOutput)
            .map(|(id, _)| *id)
            .unwrap();
        let mismatch = model.connect_ports(
            port(number, 0, PortDirection::Output),
            port(output, 0, PortDirection::Input),
        );
        assert!(matches!(mismatch, Err(EditorError::TypeMismatch { .. })));
        assert!(model.console.count_level(LogLevel::Error) >= 1);
        // Valid connection number -> extra gain.
        let link = model
            .connect_ports(
                port(number, 0, PortDirection::Output),
                port(extra, 0, PortDirection::Input),
            )
            .unwrap();
        assert!(model.graph.link(*&link).is_ok());
        // Cycle: gain output back to its own source node input is blocked.
        let cycle = model.connect_ports(
            port(extra, 0, PortDirection::Output),
            port(extra, 0, PortDirection::Input),
        );
        assert!(matches!(cycle, Err(EditorError::SelfConnection(_))));
        let check = model.connect_ports(
            port(checker, 0, PortDirection::Output),
            port(extra, 0, PortDirection::Input),
        );
        assert!(matches!(check, Err(EditorError::TypeMismatch { .. })));
        // Delete selected node.
        model.graph.select_only_node(extra).unwrap();
        let removed = model.delete_selection();
        assert_eq!(removed, 1);
        assert!(model.node_data.get(&extra).is_none());
        assert!(model.graph.link(link).is_err());
    }

    #[test]
    fn node_pointer_select_drag_marquee_and_link_drag_work() {
        let mut model = model();
        // Select and drag the first node via screen coordinates (camera zoom 0.62, pan 10,40).
        let first = model.graph.nodes().next().map(|node| node.id()).unwrap();
        let screen_rect = model.graph.node_screen_rect(first).unwrap();
        let center = screen_rect.center();
        model.graph_pointer_press(center, false);
        assert!(model.graph.selected_nodes().contains(&first));
        model.graph_pointer_move(Vec2::new(center.x + 30.0, center.y + 12.0));
        model.graph_pointer_release(Vec2::new(center.x + 30.0, center.y + 12.0));
        let moved = model.graph.node(first).unwrap().position();
        assert!(moved[0] > 30.0);
        assert!((moved[1] - 30.0).abs() > 1.0);

        // Marquee over empty area covering the graph.
        let zoom = model.graph.camera().zoom();
        let pan = model.graph.camera().pan();
        let world_min = model.graph.camera().screen_to_world([0.0, 0.0]).unwrap();
        let world_max = model
            .graph
            .camera()
            .screen_to_world([600.0, 400.0])
            .unwrap();
        assert!(zoom > 0.0 && pan[0].is_finite());
        assert!(world_max[0] > world_min[0]);
        model.graph_pointer_press(Vec2::new(1.0, 1.0), false);
        model.graph_pointer_move(Vec2::new(900.0, 900.0));
        model.graph_pointer_release(Vec2::new(900.0, 900.0));
        assert!(model.graph.selected_nodes().len() >= 2);

        // Link drag from checker output to Gain input: rejected due to type mismatch.
        let checker = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::CheckerTexture)
            .map(|(id, _)| *id)
            .unwrap();
        let gain = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::Gain)
            .map(|(id, _)| *id)
            .unwrap();
        let from = model
            .graph
            .port_screen_position(port(checker, 0, PortDirection::Output))
            .unwrap();
        let to = model
            .graph
            .port_screen_position(port(gain, 0, PortDirection::Input))
            .unwrap();
        let links_before = model.graph.link_count();
        model.graph_pointer_press(Vec2::new(from[0], from[1]), false);
        model.graph_pointer_move(Vec2::new(to[0], to[1]));
        model.graph_pointer_release(Vec2::new(to[0], to[1]));
        assert_eq!(model.graph.link_count(), links_before);
        assert!(model.console.count_level(LogLevel::Error) >= 1);

        // Valid link drag from Noise output to output node after disconnecting checker.
        let output = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::SceneOutput)
            .map(|(id, _)| *id)
            .unwrap();
        let checker_link = model
            .graph
            .links()
            .find(|link| link.from().node == checker && link.to().node == output)
            .map(|link| link.id())
            .unwrap();
        model.graph.disconnect(checker_link).unwrap();
        let noise = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::NoiseTexture)
            .map(|(id, _)| *id)
            .unwrap();
        let from = model
            .graph
            .port_screen_position(port(noise, 0, PortDirection::Output))
            .unwrap();
        let to = model
            .graph
            .port_screen_position(port(output, 0, PortDirection::Input))
            .unwrap();
        let links_before = model.graph.link_count();
        model.graph_pointer_press(Vec2::new(from[0], from[1]), false);
        model.graph_pointer_move(Vec2::new(to[0], to[1]));
        model.graph_pointer_release(Vec2::new(to[0], to[1]));
        assert_eq!(model.graph.link_count(), links_before + 1);
    }

    #[test]
    fn graph_wheel_zoom_keeps_world_point_under_cursor() {
        let mut model = model();
        let point = Vec2::new(120.0, 90.0);
        let before = model
            .graph
            .camera()
            .screen_to_world([point.x, point.y])
            .unwrap();
        model.graph_wheel(point, 2.0);
        let after = model
            .graph
            .camera()
            .screen_to_world([point.x, point.y])
            .unwrap();
        assert!((before[0] - after[0]).abs() < 1e-3);
        assert!((before[1] - after[1]).abs() < 1e-3);
        assert!(model.graph.camera().zoom() > 0.62);
        let zoom_before = model.graph.camera().zoom();
        model.graph_wheel(point, -0.5);
        assert!(model.graph.camera().zoom() < zoom_before);
    }

    #[test]
    fn inspector_param_edits_update_runtime_and_viewport() {
        let mut model = model();
        let speed = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::ConstantFloat)
            .map(|(id, _)| *id)
            .unwrap();
        model
            .set_node_param(speed, "value", ParamValue::Number(1.5))
            .unwrap();
        assert!((model.viewport.applied.speed - 1.5).abs() < 1e-9);
        let out_of_range = model.set_node_param(speed, "value", ParamValue::Number(99.0));
        assert!(out_of_range.is_err());
        let wrong_type = model.set_node_param(speed, "value", ParamValue::Integer(1));
        assert!(wrong_type.is_err());
        let output = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::SceneOutput)
            .map(|(id, _)| *id)
            .unwrap();
        model
            .set_node_param(output, "visible", ParamValue::Bool(false))
            .unwrap();
        assert!(!model.viewport.applied.visible);
        let tint = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::ConstantVec3)
            .map(|(id, _)| *id)
            .unwrap();
        model
            .set_node_param(tint, "value", ParamValue::Vector3([0.2, 0.4, 0.6]))
            .unwrap();
        assert_eq!(model.viewport.applied.tint, [0.2, 0.4, 0.6]);
        let checker = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::CheckerTexture)
            .map(|(id, _)| *id)
            .unwrap();
        model
            .set_node_param(checker, "cellsX", ParamValue::Integer(4))
            .unwrap();
        assert_eq!(
            model.viewport.applied.checker.as_ref().map(|tex| tex.width),
            Some(64)
        );
        model.reset_node_params(speed);
        assert!((model.viewport.applied.speed - 1.0).abs() < 1e-9);
    }

    #[test]
    fn validate_run_reports_failure_when_output_is_incomplete() {
        let mut model = model();
        let output = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::SceneOutput)
            .map(|(id, _)| *id)
            .unwrap();
        let speed_link = model
            .graph
            .links()
            .find(|link| link.to().node == output && link.to().port == 1)
            .map(|link| link.id())
            .unwrap();
        model.graph.disconnect(speed_link).unwrap();
        model.execute_command(EditorCommand::Validate);
        let report = model.last_result.clone().unwrap();
        assert!(!report.ok);
        assert!(model.viewport.running);
        assert!(
            report.detail.contains("ошибка выполнения")
                || report.detail.contains("вход")
                || report.detail.to_lowercase().contains("input")
        );
        assert!(model.console.count_level(LogLevel::Error) >= 1);
        // Stop/run toggle still reports errors cleanly without panic.
        model.execute_command(EditorCommand::RunStop);
        model.execute_command(EditorCommand::Pause);
        model.execute_command(EditorCommand::Step);
        model.execute_command(EditorCommand::Theme);
        assert_eq!(model.theme, ThemeMode::Light);
    }

    #[test]
    fn console_ring_caps_history_clears_and_scrolls() {
        let mut log = ConsoleLog::new(4);
        assert!(log.is_empty());
        for index in 0..10 {
            log.push(
                LogLevel::Info,
                index,
                index as f32 * 0.5,
                format!("line {index}"),
            );
        }
        assert_eq!(log.len(), 4);
        assert_eq!(log.total_pushed, 10);
        assert_eq!(log.get(0).unwrap().text, "line 6");
        assert_eq!(log.entries().last().unwrap().text, "line 9");
        log.push(LogLevel::Error, 11, 1.0, "bad\nthing");
        assert_eq!(log.count_level(LogLevel::Error), 1);
        assert!(log.get(3).unwrap().text.contains("bad thing"));
        log.scroll_by(3, 2);
        assert_eq!(log.scroll, 2);
        log.scroll_by(-5, 2);
        assert_eq!(log.scroll, 0);
        log.scroll_by(10, 2);
        log.clamp_scroll(1);
        assert_eq!(log.scroll, 1);
        log.clear();
        assert!(log.is_empty());
        assert_eq!(log.scroll, 0);
        // Long messages are truncated to the single-line limit.
        let long = "x".repeat(CONSOLE_TEXT_LIMIT + 50);
        log.push(LogLevel::Warn, 1, 0.0, long);
        assert_eq!(log.get(0).unwrap().text.chars().count(), CONSOLE_TEXT_LIMIT);
    }

    #[test]
    fn content_browser_lists_builtins_scans_folder_and_applies() {
        let dir = std::env::temp_dir().join(format!("3tone_editor_content_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("b_texture.png"), b"pngdata").unwrap();
        fs::write(dir.join("a_notes.txt"), b"hello").unwrap();
        let mut model = model_with_content(&dir);
        assert!(model.content.items.len() >= BuiltinAsset::ALL.len() + 2);
        let names: Vec<String> = model
            .content
            .items
            .iter()
            .map(|item| item.name.clone())
            .collect();
        let pos_a = names.iter().position(|name| name == "a_notes.txt").unwrap();
        let pos_b = names
            .iter()
            .position(|name| name == "b_texture.png")
            .unwrap();
        assert!(pos_a < pos_b);
        let png = model.content.items.get(pos_b).unwrap();
        assert_eq!(png.kind, ContentKind::Image);
        assert!(matches!(png.source, ContentSource::File(_)));
        model.select_content(Some(pos_b));
        assert!(model.content.selected_item().is_some());
        // Applying a file entry is honest and does not fabricate a preview.
        let outcome = model.apply_selected_content();
        assert!(!outcome.applied);
        assert!(outcome.message.contains("файл"));
        // Applying built-in mesh changes viewport shape.
        let cube_index = model
            .content
            .items
            .iter()
            .position(|item| item.builtin == Some(BuiltinAsset::SphereMesh))
            .unwrap();
        model.select_content(Some(cube_index));
        let outcome = model.apply_selected_content();
        assert!(outcome.applied);
        assert_eq!(model.viewport.mesh_shape, MeshShape::Sphere);
        // Refresh picks up a new file and clamps invalid selections.
        fs::write(dir.join("c_new.json"), b"{}").unwrap();
        model.refresh_content(Some(&dir));
        assert!(model
            .content
            .items
            .iter()
            .any(|item| item.name == "c_new.json" && item.kind == ContentKind::Data));
        model.select_content(Some(9999));
        assert!(model.content.selected.is_none());
        // Missing folder is reported as warning, builtins remain.
        let missing = dir.join("does_not_exist");
        model.refresh_content(Some(&missing));
        assert!(model.console.count_level(LogLevel::Warn) >= 1);
        assert!(model.content.items.len() >= BuiltinAsset::ALL.len());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn profiler_sparkline_and_summary_helpers() {
        let mut profiler = FrameProfiler::new();
        let mut bars = Vec::new();
        fill_sparkline(&profiler, &mut bars, SPARKLINE_BARS);
        assert!(bars.is_empty());
        for index in 0..200_u64 {
            profiler.record(
                0.016,
                0.001,
                0.002,
                0.004,
                0.001,
                0.008 + index as f32 * 0.0001,
            );
        }
        fill_sparkline(&profiler, &mut bars, SPARKLINE_BARS);
        assert_eq!(bars.len(), SPARKLINE_BARS.min(200));
        assert!(bars.iter().all(|value| (0.0..=1.0).contains(value)));
        let max = bars.iter().copied().fold(0.0_f32, f32::max);
        assert!((max - 1.0).abs() < 1e-4);
        let summary = profiler.summary();
        assert_eq!(summary.samples, 200);
        assert!(summary.total.max_milliseconds() > summary.total.min_milliseconds());
        let capacity = bars.capacity();
        fill_sparkline(&profiler, &mut bars, 10);
        assert_eq!(bars.len(), 10);
        assert!(bars.capacity() >= capacity);
        assert!(human_bytes(Lang::Ru, 2048).contains("КиБ"));
        assert!(human_bytes(Lang::En, 2048).contains("KiB"));
    }

    #[test]
    fn save_load_project_round_trip_and_rejects_corruption() {
        let path = temp_path("roundtrip");
        let mut model = EditorModel::new(path.clone(), None);
        // Mutate state: param, new node, layout, viewport camera, theme.
        let speed = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::ConstantFloat)
            .map(|(id, _)| *id)
            .unwrap();
        model
            .set_node_param(speed, "value", ParamValue::Number(-0.35))
            .unwrap();
        let added = model.add_node(NodeKind::Gain).unwrap();
        model
            .graph
            .set_node_position(added, [333.0, 222.0])
            .unwrap();
        model.graph.select_only_node(added).unwrap();
        model.graph_pointer_press(Vec2::new(1000.0, 1000.0), false);
        model.graph_pointer_release(Vec2::new(1000.0, 1000.0));
        model.viewport.orbit(25.0, -10.0);
        model.viewport.zoom(1.5);
        model.viewport.mesh_shape = MeshShape::Quad;
        model.viewport.texture_preview = TexturePreview::Noise;
        model.execute_command(EditorCommand::Theme);
        model.auto_layout();
        let _ = model.close_panel(Panel::Profiler);
        model.save_to_path(&path).unwrap();
        let saved_text = fs::read_to_string(&path).unwrap();
        assert!(saved_text.starts_with("#!ogon version 1.0\n"));
        assert!(saved_text.contains("#!format \"3tone.editor.project\""));
        assert!(saved_text.contains("#!schema \"3tone.editor.project.v1\""));
        assert!(!saved_text.contains("\"schema\":"));

        let mut loaded = EditorModel::new(temp_path("other"), None);
        loaded.load_from_path(&path).unwrap();
        assert_eq!(loaded.theme, ThemeMode::Light);
        assert_eq!(loaded.graph.node_count(), model.graph.node_count());
        assert_eq!(loaded.graph.link_count(), model.graph.link_count());
        assert_eq!(loaded.viewport.yaw.to_bits(), model.viewport.yaw.to_bits());
        assert_eq!(loaded.viewport.mesh_shape, MeshShape::Quad);
        assert_eq!(loaded.viewport.texture_preview, TexturePreview::Noise);
        assert_eq!(loaded.dock.layout().is_open(Panel::Profiler.id()), false);
        assert_eq!(
            loaded.dock.layout().to_ogon_string().unwrap(),
            model.dock.layout().to_ogon_string().unwrap()
        );
        assert_eq!(
            loaded.project_ogon_string().unwrap(),
            model.project_ogon_string().unwrap()
        );

        // Full document round-trip through canonical OGON text.
        let text = model.project_ogon_string().unwrap();
        let project = EditorModel::parse_project_ogon(&text).unwrap();
        assert_eq!(project.node_data.len(), model.node_data.len());

        // Corruptions are rejected transactionally without mutating the loaded
        // model (theme, graph, byte-stable project output stay untouched).
        let before = loaded.project_ogon_string().unwrap();
        let before_theme = loaded.theme;
        let before_nodes = loaded.graph.node_count();
        let bad_schema_path = temp_path("bad_schema");
        let bad_schema = text.replacen("schema=1", "schema=2", 1);
        assert_ne!(bad_schema, text);
        fs::write(&bad_schema_path, &bad_schema).unwrap();
        let error = loaded.load_from_path(&bad_schema_path).unwrap_err();
        assert!(error.contains("схем") || error.contains("schema"));
        assert_eq!(loaded.project_ogon_string().unwrap(), before);
        assert_eq!(loaded.theme, before_theme);
        assert_eq!(loaded.graph.node_count(), before_nodes);

        let malformed_path = temp_path("malformed");
        fs::write(
            &malformed_path,
            "#!ogon version 1.0\n@Project project (schema=",
        )
        .unwrap();
        assert!(loaded.load_from_path(&malformed_path).is_err());
        assert_eq!(loaded.project_ogon_string().unwrap(), before);

        let bad_kind_path = temp_path("bad_kind");
        let mut document = model.project_to_ogon().unwrap();
        graph_ogon_node_mut(&mut document, "1")
            .attributes
            .insert("kind".to_string(), OgonValue::String("Bad".to_string()));
        fs::write(&bad_kind_path, document.to_ogon().unwrap()).unwrap();
        assert!(loaded.load_from_path(&bad_kind_path).is_err());
        assert_eq!(loaded.project_ogon_string().unwrap(), before);

        // Missing file fails cleanly.
        assert!(loaded.load_from_path(&temp_path("missing")).is_err());
        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(&bad_schema_path);
        let _ = fs::remove_file(&malformed_path);
        let _ = fs::remove_file(&bad_kind_path);
    }

    fn project_ogon_mut(document: &mut OgonDocument) -> &mut OgonNode {
        document
            .graph
            .nodes
            .iter_mut()
            .find(|node| node.type_name == PROJECT_OGON_NODE_TYPE && node.id == "project")
            .unwrap()
    }

    fn graph_ogon_node_mut<'a>(document: &'a mut OgonDocument, id: &str) -> &'a mut OgonNode {
        document
            .graph
            .nodes
            .iter_mut()
            .find(|node| node.type_name == PROJECT_OGON_GRAPH_NODE_TYPE && node.id == id)
            .unwrap()
    }

    fn apply_project_ogon_for_test(text: &str) -> EditorModel {
        let loaded = EditorModel::parse_project_ogon(text).unwrap();
        let mut model = EditorModel::new(temp_path("applied_ogon"), None);
        model.apply_project(loaded);
        model
    }

    #[test]
    fn ogon_project_round_trip_is_byte_stable_and_state_equal() {
        let guard = TempDirGuard::new("ogon_roundtrip");
        let path = guard.path.join("проект.ogon");
        let mut model = EditorModel::new(path.clone(), None);
        model.set_language(Lang::En);
        model.execute_command(EditorCommand::Theme);
        let speed = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::ConstantFloat)
            .map(|(id, _)| *id)
            .unwrap();
        model
            .set_node_param(speed, "value", ParamValue::Number(-0.35))
            .unwrap();
        let added = model.add_node(NodeKind::Gain).unwrap();
        model
            .graph
            .set_node_position(added, [333.0, 222.0])
            .unwrap();
        model.viewport.orbit(25.0, -10.0);
        model.viewport.zoom(1.5);
        model.viewport.mesh_shape = MeshShape::Quad;
        model.viewport.texture_preview = TexturePreview::Noise;
        model.viewport.phase = 1.25;
        model.viewport.running = false;
        model.viewport.paused = true;
        let _ = model.switch_workspace(Workspace::Nodes);
        assert!(model.toggle_bottom_panel());
        assert!(model.bottom_collapsed);

        let ogon = model.project_ogon_string().unwrap();
        assert!(ogon.starts_with("#!ogon version 1.0\n"));
        assert!(ogon.contains("#!format \"3tone.editor.project\"\n"));
        assert!(ogon.contains("#!schema \"3tone.editor.project.v1\"\n"));
        assert!(ogon.contains("@Project project ("));
        assert!(ogon.contains("@Node 1 ("));
        assert!(ogon.contains(" connection> "));
        assert!(!ogon.contains("\"schema\":"));
        assert!(!ogon.contains("\"language\":"));
        assert_eq!(model.project_ogon_string().unwrap(), ogon);

        model.save_to_path(&path).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), ogon);

        let mut loaded = EditorModel::new(guard.path.join("other.ogon"), None);
        loaded.load_from_path(&path).unwrap();
        assert_eq!(loaded.lang, Lang::En);
        assert_eq!(loaded.theme, ThemeMode::Light);
        assert_eq!(loaded.workspace, Workspace::Nodes);
        assert!(loaded.bottom_collapsed);
        assert_eq!(loaded.node_data, model.node_data);
        assert_eq!(loaded.graph.node_count(), model.graph.node_count());
        assert_eq!(loaded.graph.link_count(), model.graph.link_count());
        assert_eq!(
            loaded.dock.layout().to_ogon_string().unwrap(),
            model.dock.layout().to_ogon_string().unwrap()
        );
        assert_eq!(loaded.viewport.yaw.to_bits(), model.viewport.yaw.to_bits());
        assert_eq!(
            loaded.viewport.pitch.to_bits(),
            model.viewport.pitch.to_bits()
        );
        assert_eq!(
            loaded.viewport.distance.to_bits(),
            model.viewport.distance.to_bits()
        );
        assert_eq!(
            loaded.viewport.phase.to_bits(),
            model.viewport.phase.to_bits()
        );
        assert_eq!(loaded.viewport.running, model.viewport.running);
        assert_eq!(loaded.viewport.paused, model.viewport.paused);
        assert_eq!(loaded.viewport.mesh_shape, model.viewport.mesh_shape);
        assert_eq!(
            loaded.viewport.texture_preview,
            model.viewport.texture_preview
        );
        assert_eq!(
            loaded.viewport.target.map(f32::to_bits),
            model.viewport.target.map(f32::to_bits)
        );
        assert_eq!(
            loaded.project_ogon_string().unwrap(),
            ogon,
            "saved and reloaded project must serialize byte-identically"
        );
        assert_eq!(
            loaded.project_ogon_string().unwrap(),
            model.project_ogon_string().unwrap()
        );

        let resaved = guard.path.join("resaved.ogon");
        loaded.save_to_path(&resaved).unwrap();
        assert_eq!(fs::read_to_string(&resaved).unwrap(), ogon);
    }

    #[test]
    fn ogon_project_preserves_all_workspace_layouts_splits_floating_and_tabs() {
        let guard = TempDirGuard::new("ogon_workspaces");
        let path = guard.path.join("workspaces.ogon");
        let mut model = EditorModel::new(path.clone(), None);
        let mut expected = Vec::new();
        for (index, workspace) in Workspace::ALL.into_iter().enumerate() {
            if model.workspace != workspace {
                assert!(model.switch_workspace(workspace));
            }
            let open_panels: Vec<Panel> = Panel::ALL
                .into_iter()
                .filter(|panel| model.dock.layout().is_open(panel.id()))
                .collect();
            assert!(open_panels.len() >= 2);
            let float_panel = open_panels
                .iter()
                .copied()
                .find(|panel| panel.id() != workspace.default_panel().id())
                .unwrap_or(open_panels[0]);
            let rect = Rect::new(
                Vec2::new(40.0 + index as f32 * 8.0, 60.0 + index as f32 * 4.0),
                Vec2::new(320.0 + index as f32 * 4.0, 240.0),
            )
            .unwrap();
            model
                .dock
                .layout_mut()
                .float_panel(float_panel.id(), rect)
                .unwrap();
            if let Some(other) = Panel::ALL.into_iter().find(|panel| {
                panel.id() != float_panel.id() && model.dock.layout().is_open(panel.id())
            }) {
                let _ = model.dock.layout_mut().activate_tab(other.id());
            }
            expected.push((
                workspace,
                model.workspace_layout(workspace).to_ogon_string().unwrap(),
            ));
        }
        assert!(model.toggle_bottom_panel());
        assert!(model.bottom_collapsed);
        let ogon = model.project_ogon_string().unwrap();
        model.save_to_path(&path).unwrap();
        let loaded = apply_project_ogon_for_test(&ogon);
        assert_eq!(loaded.project_ogon_string().unwrap(), ogon);
        assert!(loaded.bottom_collapsed);
        for (workspace, layout_json) in expected {
            assert!(
                !loaded.workspace_layout(workspace).floating().is_empty(),
                "floating layout lost for {workspace:?}"
            );
            assert_eq!(
                loaded.workspace_layout(workspace).to_ogon_string().unwrap(),
                layout_json,
                "layout mismatch for {workspace:?}"
            );
        }
    }

    #[test]
    fn ogon_project_handles_empty_large_graph_and_graph_limits() {
        let guard = TempDirGuard::new("ogon_graph_sizes");
        let mut empty = EditorModel::new(guard.path.join("empty.ogon"), None);
        empty.graph = NodeEditor::new();
        empty.node_data.clear();
        empty.graph_interaction = GraphInteraction::None;
        let empty_ogon = empty.project_ogon_string().unwrap();
        assert!(empty_ogon.contains("@Project project ("));
        assert!(!empty_ogon.contains("@Node "));
        let loaded_empty = apply_project_ogon_for_test(&empty_ogon);
        assert_eq!(loaded_empty.graph.node_count(), 0);
        assert!(loaded_empty.node_data.is_empty());
        assert_eq!(loaded_empty.project_ogon_string().unwrap(), empty_ogon);

        // Large-graph round-trip is only feasible while the engine node cap is at
        // least as high as the model limit; the model limit itself is still
        // validated by the overflow case below.
        if MAX_PROJECT_NODES <= threetone::ui_node_editor::MAX_NODES {
            let mut large = EditorModel::new(guard.path.join("large.ogon"), None);
            while large.graph.node_count() < MAX_PROJECT_NODES {
                assert!(large.add_node(NodeKind::Gain).is_some());
            }
            assert_eq!(large.graph.node_count(), MAX_PROJECT_NODES);
            let large_ogon = large.project_ogon_string().unwrap();
            let loaded_large = apply_project_ogon_for_test(&large_ogon);
            assert_eq!(loaded_large.graph.node_count(), MAX_PROJECT_NODES);
            assert_eq!(loaded_large.node_data.len(), MAX_PROJECT_NODES);
            assert_eq!(loaded_large.graph.link_count(), large.graph.link_count());
            assert_eq!(loaded_large.project_ogon_string().unwrap(), large_ogon);

            assert!(large.add_node(NodeKind::Gain).is_some());
            let too_many_nodes = large.project_ogon_string().unwrap();
            let error = EditorModel::parse_project_ogon(&too_many_nodes).unwrap_err();
            assert!(
                error.contains("превышает лимит"),
                "unexpected error: {error}"
            );
        } else {
            // Synthetic overflow validation: replicate one valid node entry until
            // the model limit is exceeded, without building an oversized graph.
            let mut one = EditorModel::new(guard.path.join("one.ogon"), None);
            one.graph = NodeEditor::new();
            one.node_data.clear();
            one.graph_interaction = GraphInteraction::None;
            assert!(one.add_node(NodeKind::Gain).is_some());
            let one_ogon = one.project_ogon_string().unwrap();
            let node_line = one_ogon
                .lines()
                .find(|line| line.trim_start().starts_with("@Node 1 "))
                .expect("serialized node line")
                .to_string();

            let node_index = one_ogon
                .lines()
                .position(|line| line.trim_start().starts_with("@Node 1 "))
                .expect("serialized node index");
            let lines: Vec<&str> = one_ogon.lines().collect();
            let prefix = lines[..node_index].join("\n");
            let suffix = lines[node_index + 1..].join("\n");
            let mut node_lines = Vec::with_capacity(MAX_PROJECT_NODES + 2);
            for index in 1..=(MAX_PROJECT_NODES + 1) {
                node_lines.push(node_line.replacen("@Node 1 ", &format!("@Node {index} "), 1));
            }

            let mut too_many_nodes = prefix;
            too_many_nodes.push('\n');
            too_many_nodes.push_str(&node_lines.join("\n"));
            if !suffix.is_empty() {
                too_many_nodes.push('\n');
                too_many_nodes.push_str(&suffix);
            }
            too_many_nodes.push('\n');
            let error = EditorModel::parse_project_ogon(&too_many_nodes).unwrap_err();
            assert!(
                error.contains("превышает лимит"),
                "unexpected error: {error}"
            );
        }

        let base = EditorModel::new(guard.path.join("links.ogon"), None)
            .project_ogon_string()
            .unwrap();
        let mut too_many_links = base.clone();
        for _ in 0..MAX_PROJECT_LINKS {
            too_many_links.push_str("# 1 connection> 2\n");
        }
        assert!(too_many_links.starts_with(&base));
        let error = EditorModel::parse_project_ogon(&too_many_links).unwrap_err();
        assert!(
            error.contains("превышает лимит"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn ogon_project_preserves_all_parameter_kinds() {
        let guard = TempDirGuard::new("ogon_params");
        let mut model = EditorModel::new(guard.path.join("params.ogon"), None);
        let by_kind = |model: &EditorModel, kind: NodeKind| -> EditorNodeId {
            model
                .node_data
                .iter()
                .find(|(_, data)| data.kind == kind)
                .map(|(id, _)| *id)
                .unwrap()
        };
        let number = by_kind(&model, NodeKind::ConstantFloat);
        let integer = by_kind(&model, NodeKind::CheckerTexture);
        let vec3 = by_kind(&model, NodeKind::ConstantVec3);
        let boolean = by_kind(&model, NodeKind::SceneOutput);
        let noise = by_kind(&model, NodeKind::NoiseTexture);
        model
            .set_node_param(number, "value", ParamValue::Number(-1.25))
            .unwrap();
        model
            .set_node_param(integer, "width", ParamValue::Integer(17))
            .unwrap();
        model
            .set_node_param(vec3, "value", ParamValue::Vector3([0.25, 0.5, 0.75]))
            .unwrap();
        model
            .set_node_param(boolean, "visible", ParamValue::Bool(false))
            .unwrap();
        model
            .set_node_param(boolean, "label", ParamValue::Text("Demo".to_string()))
            .unwrap();
        model
            .set_node_param(noise, "scale", ParamValue::Number(12.5))
            .unwrap();
        model
            .set_node_param(noise, "persistence", ParamValue::Number(0.75))
            .unwrap();
        let ogon = model.project_ogon_string().unwrap();
        assert!(ogon.contains("value=-1.25"));
        assert!(ogon.contains("width=17"));
        assert!(ogon.contains("visible=false"));
        assert!(ogon.contains("label=\"Demo\""));
        assert!(ogon.contains("value=[0.25, 0.5, 0.75]"));
        let loaded = apply_project_ogon_for_test(&ogon);
        assert_eq!(loaded.node_data, model.node_data);
        assert_eq!(loaded.project_ogon_string().unwrap(), ogon);
    }

    #[test]
    fn ogon_project_import_rejects_malformed_invalid_and_broken_content() {
        let guard = TempDirGuard::new("ogon_rejects");
        let model = EditorModel::new(guard.path.join("base.ogon"), None);
        let base = model.project_ogon_string().unwrap();
        let document = model.project_to_ogon().unwrap();

        let malformed = "#!ogon version 1.0\n@Project project (schema=";
        let error = EditorModel::parse_project_ogon(malformed).unwrap_err();
        assert!(error.contains("разбор OGON"));
        let error_en = EditorModel::parse_project_ogon_for(malformed, Lang::En).unwrap_err();
        assert!(error_en.contains("OGON parse failed"));

        let mut wrong_schema = document.clone();
        wrong_schema
            .metadata
            .custom
            .insert("schema".to_string(), "wrong.schema".to_string());
        let text = wrong_schema.to_ogon().unwrap();
        let error = EditorModel::parse_project_ogon(&text).unwrap_err();
        assert!(error.contains("схема"), "unexpected error: {error}");
        let error = EditorModel::parse_project_ogon_for(&text, Lang::En).unwrap_err();
        assert!(error.contains("schema"), "unexpected error: {error}");

        let mut wrong_format = document.clone();
        wrong_format
            .metadata
            .custom
            .insert("format".to_string(), "3tone.other".to_string());
        let error = EditorModel::parse_project_ogon(&wrong_format.to_ogon().unwrap()).unwrap_err();
        assert!(error.contains("формат"), "unexpected error: {error}");

        let mut wrong_version = document.clone();
        wrong_version.metadata.version = Some("1.2".to_string());
        let error = EditorModel::parse_project_ogon(&wrong_version.to_ogon().unwrap()).unwrap_err();
        assert!(error.contains("версия"), "unexpected error: {error}");

        let mut missing_metadata = document.clone();
        missing_metadata.metadata.custom.remove("format");
        let error =
            EditorModel::parse_project_ogon(&missing_metadata.to_ogon().unwrap()).unwrap_err();
        assert!(error.contains("метаданные"), "unexpected error: {error}");

        let mut unknown_metadata = document.clone();
        unknown_metadata
            .metadata
            .custom
            .insert("extra".to_string(), "value".to_string());
        let error =
            EditorModel::parse_project_ogon(&unknown_metadata.to_ogon().unwrap()).unwrap_err();
        assert!(error.contains("неизвестные метаданные"));

        let mut unknown_kind = document.clone();
        graph_ogon_node_mut(&mut unknown_kind, "1")
            .attributes
            .insert(
                "kind".to_string(),
                OgonValue::String("UnknownKind".to_string()),
            );
        let error = EditorModel::parse_project_ogon(&unknown_kind.to_ogon().unwrap()).unwrap_err();
        assert!(
            error.contains("неизвестный тип узла"),
            "unexpected error: {error}"
        );
        let mut unknown_kind_en = unknown_kind.clone();
        project_ogon_mut(&mut unknown_kind_en)
            .attributes
            .insert("language".to_string(), OgonValue::String("en".to_string()));
        let error =
            EditorModel::parse_project_ogon(&unknown_kind_en.to_ogon().unwrap()).unwrap_err();
        assert!(
            error.contains("unknown node kind"),
            "unexpected error: {error}"
        );

        let mut wrong_schema_attr = document.clone();
        project_ogon_mut(&mut wrong_schema_attr)
            .attributes
            .insert("schema".to_string(), OgonValue::Int(2));
        let error =
            EditorModel::parse_project_ogon(&wrong_schema_attr.to_ogon().unwrap()).unwrap_err();
        assert!(
            error.contains("схем") || error.contains("schema"),
            "unexpected error: {error}"
        );

        let mut wrong_language = document.clone();
        project_ogon_mut(&mut wrong_language)
            .attributes
            .insert("language".to_string(), OgonValue::String("xx".to_string()));
        let error =
            EditorModel::parse_project_ogon(&wrong_language.to_ogon().unwrap()).unwrap_err();
        assert!(error.contains("язык"), "unexpected error: {error}");

        let mut missing_field = document.clone();
        project_ogon_mut(&mut missing_field)
            .attributes
            .remove("theme");
        let error = EditorModel::parse_project_ogon(&missing_field.to_ogon().unwrap()).unwrap_err();
        assert!(error.contains("отсутствует поле 'theme'"));

        let mut unknown_field = document.clone();
        project_ogon_mut(&mut unknown_field)
            .attributes
            .insert("extra".to_string(), OgonValue::Bool(true));
        let error = EditorModel::parse_project_ogon(&unknown_field.to_ogon().unwrap()).unwrap_err();
        assert!(error.contains("неизвестное поле 'extra'"));

        let mut invalid_dock = document.clone();
        project_ogon_mut(&mut invalid_dock)
            .attributes
            .insert("dock".to_string(), OgonValue::Float(1.0));
        let error = EditorModel::parse_project_ogon(&invalid_dock.to_ogon().unwrap()).unwrap_err();
        assert!(
            error.contains("раскладка")
                || error.contains("layout")
                || error.contains("object")
                || error.contains("объект"),
            "unexpected error: {error}"
        );

        let mut invalid_viewport = document.clone();
        if let Some(OgonValue::Object(viewport)) = project_ogon_mut(&mut invalid_viewport)
            .attributes
            .get_mut("viewport")
        {
            viewport.insert("pitch".to_string(), OgonValue::Float(9.0));
        }
        let error =
            EditorModel::parse_project_ogon(&invalid_viewport.to_ogon().unwrap()).unwrap_err();
        assert!(error.contains("вне диапазона"), "unexpected error: {error}");

        let mut broken_ref = document.clone();
        broken_ref.graph.edges[0].forward_endpoints[0].node_id = "999".to_string();
        let error = EditorModel::parse_project_ogon(&broken_ref.to_ogon().unwrap()).unwrap_err();
        assert!(
            error.contains("неизвестный узел"),
            "unexpected error: {error}"
        );
        let mut broken_ref_value = document.clone();
        project_ogon_mut(&mut broken_ref_value).attributes.insert(
            "language".to_string(),
            OgonValue::Ref("ref://node".to_string()),
        );
        let error =
            EditorModel::parse_project_ogon(&broken_ref_value.to_ogon().unwrap()).unwrap_err();
        assert!(
            error.contains("ожидался тип string"),
            "unexpected error: {error}"
        );

        let mut bad_port = document.clone();
        bad_port.graph.edges[0].forward_endpoints[0].port = 99;
        let error = EditorModel::parse_project_ogon(&bad_port.to_ogon().unwrap()).unwrap_err();
        assert!(
            error.contains("порт from_port 99"),
            "unexpected error: {error}"
        );
        let mut bad_target_port = document.clone();
        bad_target_port.graph.edges[0].forward_endpoints[1].port = 99;
        let error =
            EditorModel::parse_project_ogon(&bad_target_port.to_ogon().unwrap()).unwrap_err();
        assert!(
            error.contains("порт to_port 99"),
            "unexpected error: {error}"
        );

        let mut bad_edge_type = document.clone();
        bad_edge_type.graph.edges[0].forward_type = "other".to_string();
        let error = EditorModel::parse_project_ogon(&bad_edge_type.to_ogon().unwrap()).unwrap_err();
        assert!(error.contains("тип связи"), "unexpected error: {error}");

        let mut bad_edge_extra = document.clone();
        bad_edge_extra.graph.edges[0]
            .attributes
            .insert("x".to_string(), OgonValue::Bool(true));
        let error =
            EditorModel::parse_project_ogon(&bad_edge_extra.to_ogon().unwrap()).unwrap_err();
        assert!(
            error.contains("атрибуты и теги"),
            "unexpected error: {error}"
        );

        let mut bad_endpoints = document.clone();
        let duplicate_endpoint = bad_endpoints.graph.edges[0].forward_endpoints[0].clone();
        bad_endpoints.graph.edges[0]
            .forward_endpoints
            .push(duplicate_endpoint);
        let error = EditorModel::parse_project_ogon(&bad_endpoints.to_ogon().unwrap()).unwrap_err();
        assert!(
            error.contains("2 конечные точки"),
            "unexpected error: {error}"
        );

        let mut missing_project = document.clone();
        missing_project
            .graph
            .nodes
            .retain(|node| node.type_name != PROJECT_OGON_NODE_TYPE);
        let error =
            EditorModel::parse_project_ogon(&missing_project.to_ogon().unwrap()).unwrap_err();
        assert!(error.contains("@Project project"));

        let mut unknown_node = document.clone();
        unknown_node
            .graph
            .add_node(OgonNode::new("Alien", "alien"))
            .unwrap();
        let error = EditorModel::parse_project_ogon(&unknown_node.to_ogon().unwrap()).unwrap_err();
        assert!(error.contains("неизвестный узел OGON-проекта @Alien"));

        let mut unexpected_block = document.clone();
        unexpected_block
            .graph
            .insert_data_block("extra", OgonValue::Object(BTreeMap::new()))
            .unwrap();
        let error =
            EditorModel::parse_project_ogon(&unexpected_block.to_ogon().unwrap()).unwrap_err();
        assert!(error.contains("@data"));

        for literal in ["NaN", "Inf", "Infinity"] {
            let nan_text = base.replacen("value=0.7", &format!("value={literal}"), 1);
            assert_ne!(nan_text, base);
            let error = EditorModel::parse_project_ogon(&nan_text).unwrap_err();
            assert!(error.contains("разбор OGON"), "unexpected error: {error}");
        }

        let duplicate_node = base.replacen("@Node 2 ", "@Node 1 ", 1);
        assert_ne!(duplicate_node, base);
        let error = EditorModel::parse_project_ogon(&duplicate_node).unwrap_err();
        assert!(
            error.contains("дублирующийся узел"),
            "unexpected error: {error}"
        );
        let error_en = EditorModel::parse_project_ogon_for(&duplicate_node, Lang::En).unwrap_err();
        assert!(
            error_en.contains("duplicate node"),
            "unexpected error: {error_en}"
        );

        let duplicate_param = base.replacen(
            "parameters={value=0.7}",
            "parameters={value=0.7, value=0.8}",
            1,
        );
        assert_ne!(duplicate_param, base);
        let error = EditorModel::parse_project_ogon(&duplicate_param).unwrap_err();
        assert!(
            error.contains("дублирующийся атрибут"),
            "unexpected error: {error}"
        );
        let error_en = EditorModel::parse_project_ogon_for(&duplicate_param, Lang::En).unwrap_err();
        assert!(
            error_en.contains("duplicate attribute"),
            "unexpected error: {error_en}"
        );

        let json_text = "{\"schema\":1,\"theme\":\"dark\"}";
        let json_in_ogon = guard.path.join("json_in_ogon.ogon");
        fs::write(&json_in_ogon, json_text).unwrap();
        let mut target = EditorModel::new(guard.path.join("target.ogon"), None);
        let before = target.project_ogon_string().unwrap();
        let error = target.load_from_path(&json_in_ogon).unwrap_err();
        assert!(error.contains("JSON"), "unexpected error: {error}");
        assert!(error.contains("convert-graph"), "unexpected error: {error}");
        assert_eq!(target.project_ogon_string().unwrap(), before);

        let ogon_in_json = guard.path.join("ogon_in_json.json");
        fs::write(&ogon_in_json, &base).unwrap();
        let error = target.load_from_path(&ogon_in_json).unwrap_err();
        assert!(error.contains("JSON"), "unexpected error: {error}");
        assert!(error.contains("convert-graph"), "unexpected error: {error}");
        assert_eq!(target.project_ogon_string().unwrap(), before);

        let whitespace_json_in_ogon = guard.path.join("bom_json.ogon");
        fs::write(
            &whitespace_json_in_ogon,
            format!("\u{feff}  \n{json_text}\n"),
        )
        .unwrap();
        let error = target.load_from_path(&whitespace_json_in_ogon).unwrap_err();
        assert!(error.contains("JSON"), "unexpected error: {error}");
        assert!(error.contains("convert-graph"), "unexpected error: {error}");
        assert_eq!(target.project_ogon_string().unwrap(), before);
    }

    #[test]
    fn json_project_files_are_rejected_and_save_writes_only_ogon() {
        let guard = TempDirGuard::new("json_rejected");
        let mut model = EditorModel::new(guard.path.join("source.ogon"), None);
        model.set_language(Lang::En);
        model.execute_command(EditorCommand::Theme);
        let expected_ogon = model.project_ogon_string().unwrap();
        assert!(expected_ogon.starts_with("#!ogon version 1.0\n"));
        assert!(expected_ogon.contains("language=\"en\""));
        assert!(!expected_ogon.trim_start().starts_with('{'));

        // Saving to a `.json` target is rejected without creating or touching
        // the destination.
        let json_path = guard.path.join("exported.json");
        let error = model.save_to_path(&json_path).unwrap_err();
        assert!(error.contains("JSON"), "unexpected error: {error}");
        assert!(error.contains("convert-graph"), "unexpected error: {error}");
        assert!(!json_path.exists());
        fs::write(&json_path, "keep-existing").unwrap();
        assert!(model.save_to_path(&json_path).is_err());
        assert_eq!(fs::read_to_string(&json_path).unwrap(), "keep-existing");

        // A real OGON target round-trips byte-stably.
        let ogon_path = guard.path.join("exported.ogon");
        model.save_to_path(&ogon_path).unwrap();
        assert_eq!(fs::read_to_string(&ogon_path).unwrap(), expected_ogon);

        // Loading `.json` (even with OGON content) or JSON content in `.ogon`
        // is rejected with a hint about external conversion and never mutates
        // the target model.
        let mut imported = EditorModel::new(guard.path.join("imported.ogon"), None);
        imported.set_language(Lang::Ru);
        imported.execute_command(EditorCommand::Theme);
        let before = imported.project_ogon_string().unwrap();
        let before_lang = imported.lang;
        let before_theme = imported.theme;
        let json_text = "{\"schema\":1,\"language\":\"en\",\"theme\":\"light\"}";
        let legacy_json = guard.path.join("legacy.json");
        fs::write(&legacy_json, json_text).unwrap();
        let json_in_ogon = guard.path.join("legacy_in.ogon");
        fs::write(&json_in_ogon, json_text).unwrap();
        let ogon_in_json = guard.path.join("ogon_in_json.json");
        fs::write(&ogon_in_json, &expected_ogon).unwrap();
        for path in [&legacy_json, &json_path, &json_in_ogon, &ogon_in_json] {
            let error = imported.load_from_path(path).unwrap_err();
            assert!(error.contains("JSON"), "unexpected error: {error}");
            assert!(error.contains("convert-graph"), "unexpected error: {error}");
            assert_eq!(imported.project_ogon_string().unwrap(), before);
            assert_eq!(imported.lang, before_lang);
            assert_eq!(imported.theme, before_theme);
        }

        let mut imported_from_json =
            EditorModel::new(guard.path.join("imported_from_json.ogon"), None);
        let error = imported_from_json.load_from_path(&legacy_json).unwrap_err();
        assert!(error.contains("JSON"), "unexpected error: {error}");
        assert!(error.contains("convert-graph"), "unexpected error: {error}");
        let default_ogon = EditorModel::new(guard.path.join("expected_default.ogon"), None)
            .project_ogon_string()
            .unwrap();
        assert_eq!(
            imported_from_json.project_ogon_string().unwrap(),
            default_ogon
        );

        // Valid OGON round-trips state.
        let mut reimported = EditorModel::new(guard.path.join("reimported.ogon"), None);
        reimported.load_from_path(&ogon_path).unwrap();
        assert_eq!(reimported.lang, Lang::En);
        assert_eq!(reimported.theme, ThemeMode::Light);
        assert_eq!(reimported.project_ogon_string().unwrap(), expected_ogon);

        // Header-based detection works for project files without a known extension.
        let header_path = guard.path.join("project_no_extension");
        fs::write(&header_path, &expected_ogon).unwrap();
        let mut header_model = EditorModel::new(guard.path.join("header_out.ogon"), None);
        header_model.load_from_path(&header_path).unwrap();
        assert_eq!(header_model.project_ogon_string().unwrap(), expected_ogon);
    }

    #[test]
    fn ogon_project_is_deterministic_and_round_trip_benchmark_smoke() {
        let guard = TempDirGuard::new("ogon_bench");
        let mut model = EditorModel::new(guard.path.join("bench.ogon"), None);
        model.viewport.phase = 0.5;
        model.viewport.mesh_shape = MeshShape::Sphere;
        let baseline = model.project_ogon_string().unwrap();
        assert_eq!(model.project_ogon_string().unwrap(), baseline);

        // Input order of node declarations does not affect canonical output.
        let mut lines: Vec<&str> = baseline.lines().collect();
        let first = lines
            .iter()
            .position(|line| line.starts_with("@Node 1 "))
            .unwrap();
        let second = lines
            .iter()
            .position(|line| line.starts_with("@Node 2 "))
            .unwrap();
        lines.swap(first, second);
        let reordered = format!("{}\n", lines.join("\n"));
        let reordered_model = apply_project_ogon_for_test(&reordered);
        assert_eq!(reordered_model.project_ogon_string().unwrap(), baseline);

        let mut checksum = 0usize;
        for _ in 0..20 {
            let text = model.project_ogon_string().unwrap();
            assert_eq!(text, baseline);
            let loaded = EditorModel::parse_project_ogon(&text).unwrap();
            checksum = checksum
                .wrapping_add(text.len())
                .wrapping_add(loaded.node_data.len());
            let applied = apply_project_ogon_for_test(&text);
            assert_eq!(applied.project_ogon_string().unwrap(), baseline);
        }
        assert!(checksum > 0);
    }

    #[test]
    fn new_project_resets_sample_graph_and_layout() {
        let mut model = model();
        let _ = model.add_node(NodeKind::CheckerTexture);
        model.execute_command(EditorCommand::Theme);
        model.viewport.phase = 1.25;
        model.viewport.mesh_shape = MeshShape::Sphere;
        model.console.clear();
        model.new_project();
        assert_eq!(model.theme, ThemeMode::Dark);
        assert_eq!(model.viewport.phase, 0.0);
        assert_eq!(model.viewport.mesh_shape, MeshShape::Cube);
        assert_eq!(model.graph.node_count(), 8);
        assert_eq!(model.graph.link_count(), 6);
        assert!(model.console.total_pushed > 0);
    }

    #[test]
    fn shortcuts_and_navigation_handle_keys_and_mouse_without_panicking() {
        let guard = TempDirGuard::new("shortcut");
        let mut model = EditorModel::new(guard.path.join("project"), None);
        model.recent_path = guard.path.join("config/editor_recent.ogon");
        // Ctrl+S saves into the current project directory.
        let save = snapshot_with([
            InputEvent::Key {
                code: KEY_CTRL_LEFT,
                state: ButtonState::Pressed,
            },
            InputEvent::Key {
                code: KEY_S,
                state: ButtonState::Pressed,
            },
        ]);
        model.handle_shortcuts(&save);
        assert!(model.project_path().exists());
        assert!(model.location_path().exists());
        // Ctrl+L opens the Project Manager on the Open tab; Escape closes it.
        let load = snapshot_with([
            InputEvent::Key {
                code: KEY_CTRL_LEFT,
                state: ButtonState::Pressed,
            },
            InputEvent::Key {
                code: KEY_L,
                state: ButtonState::Pressed,
            },
        ]);
        model.handle_shortcuts(&load);
        assert!(model.project_manager.open);
        assert_eq!(model.project_manager.tab, ProjectManagerTab::Open);
        let close_manager = snapshot_with([InputEvent::Key {
            code: KEY_ESCAPE,
            state: ButtonState::Pressed,
        }]);
        model.handle_shortcuts(&close_manager);
        assert!(!model.project_manager.open);
        // Digit focuses panel, Tab cycles.
        let digit = snapshot_with([InputEvent::Key {
            code: KEY_1,
            state: ButtonState::Pressed,
        }]);
        model.handle_shortcuts(&digit);
        assert_eq!(model.dock.layout().focused(), Some(Panel::Viewport.id()));
        let tab = snapshot_with([InputEvent::Key {
            code: KEY_TAB,
            state: ButtonState::Pressed,
        }]);
        model.handle_shortcuts(&tab);
        assert_ne!(model.dock.layout().focused(), Some(Panel::Viewport.id()));
        // F5 validates and runs; space pauses; step advances phase; theme toggles via 7.
        let f5 = snapshot_with([InputEvent::Key {
            code: KEY_F5,
            state: ButtonState::Pressed,
        }]);
        model.handle_shortcuts(&f5);
        assert!(model.viewport.running);
        let space = snapshot_with([InputEvent::Key {
            code: KEY_SPACE,
            state: ButtonState::Pressed,
        }]);
        model.handle_shortcuts(&space);
        assert!(model.viewport.paused);
        let phase_before = model.viewport.phase;
        model.execute_command(EditorCommand::Step);
        assert_ne!(model.viewport.phase, phase_before);
        let theme_key = snapshot_with([InputEvent::Key {
            code: KEY_7,
            state: ButtonState::Pressed,
        }]);
        model.handle_shortcuts(&theme_key);
        assert_eq!(model.theme, ThemeMode::Light);
        // Navigation keys move the camera.
        let yaw_before = model.viewport.yaw;
        let held = snapshot_with([InputEvent::Key {
            code: KEY_D,
            state: ButtonState::Pressed,
        }]);
        model.apply_navigation_keys(&held, 1.0 / 60.0);
        assert_ne!(model.viewport.yaw, yaw_before);
        // Viewport pointer math ignores non-finite input.
        model.viewport.orbit(f32::NAN, 0.0);
        model.viewport.pan(f32::INFINITY, 0.0);
        model.viewport.zoom(f32::NAN);
        assert!(model.viewport.eye().iter().all(|value| value.is_finite()));
        // Escape quits when idle, cancels first when interacting.
        let escape = snapshot_with([InputEvent::Key {
            code: KEY_ESCAPE,
            state: ButtonState::Pressed,
        }]);
        model.graph_pointer_press(Vec2::new(1.0, 1.0), false);
        model.handle_shortcuts(&escape);
        assert!(!model.quit);
        model.handle_shortcuts(&escape);
        assert!(model.quit);
    }

    #[test]
    fn dock_panel_switching_and_panel_hit_testing() {
        let mut model = model();
        let viewport = Rect::new(Vec2::new(0.0, 30.0), Vec2::new(1280.0, 778.0)).unwrap();
        let placements = model.dock.layout().layout(viewport).unwrap();
        // Model workbench: Outliner | Viewport | Inspector + bottom tab leaf.
        assert_eq!(placements.len(), 4);
        let mut seen = Vec::new();
        for placement in &placements {
            let center = placement.rect.center();
            if let Some(hit) = panel_at_point(model.dock.layout(), viewport, center) {
                seen.push(hit.panel);
            }
        }
        assert!(seen.contains(&Panel::Outliner));
        assert!(seen.contains(&Panel::Viewport));
        assert!(seen.contains(&Panel::Inspector));
        assert!(!seen.contains(&Panel::NodeGraph));
        for panel in Panel::BOTTOM_TABS {
            assert!(model.dock.layout().is_open(panel.id()));
        }
        // Tab bar click is not treated as content.
        let first = placements.first().unwrap();
        let tab_point = Vec2::new(first.rect.min.x + 5.0, first.rect.min.y + 4.0);
        assert!(panel_at_point(model.dock.layout(), viewport, tab_point).is_none());
        // Close and reopen a panel; focus another panel in the same workspace.
        model.close_panel(Panel::Console);
        assert!(!model.dock.layout().is_open(Panel::Console.id()));
        model.focus_panel(Panel::Console);
        assert!(model.dock.layout().is_open(Panel::Console.id()));
        // Panels living in another workspace switch workspaces first.
        model.focus_panel(Panel::NodeGraph);
        assert_eq!(model.workspace, Workspace::Nodes);
        assert_eq!(model.dock.layout().focused(), Some(Panel::NodeGraph.id()));
        model.focus_panel(Panel::Location);
        assert_eq!(model.workspace, Workspace::Location);
        assert_eq!(model.dock.layout().focused(), Some(Panel::Location.id()));
        model.focus_panel(Panel::Rigging);
        assert_eq!(model.workspace, Workspace::Rigging);
        assert_eq!(model.dock.layout().focused(), Some(Panel::Rigging.id()));
        // Dock pointer events: activate through DockUiState in Model workspace.
        assert!(model.switch_workspace(Workspace::World));
        let tab_rects = model.dock.tab_rects(viewport).unwrap();
        let viewport_tab = tab_rects
            .iter()
            .find(|tab| tab.panel == Panel::Viewport.id())
            .unwrap();
        let before = model.dock.layout().focused();
        let _ = model
            .dock
            .pointer_down(viewport, viewport_tab.rect.center())
            .unwrap();
        let _ = model
            .dock
            .pointer_up(viewport, viewport_tab.rect.center())
            .unwrap();
        assert_eq!(model.dock.layout().focused(), Some(Panel::Viewport.id()));
        assert!(before.is_some());
        assert!(model.dock.layout().validate().is_ok());
    }

    #[test]
    fn workspace_layouts_are_three_column_workbench_and_preserve_state() {
        let mut model = model();
        let viewport = Rect::new(Vec2::new(0.0, 30.0), Vec2::new(1280.0, 778.0)).unwrap();
        let placements = model.dock.layout().layout(viewport).unwrap();
        assert_eq!(placements.len(), 4);
        let leaf_rect = |panel: Panel| -> Rect {
            placements
                .iter()
                .find(|placement| {
                    panel_from_id(placement.panel) == Some(panel)
                        || placement.tabs.contains(&panel.id())
                })
                .map(|placement| placement.rect)
                .unwrap()
        };
        let outliner = leaf_rect(Panel::Outliner);
        let viewport_leaf = leaf_rect(Panel::Viewport);
        let inspector = leaf_rect(Panel::Inspector);
        let bottom = leaf_rect(Panel::Content);
        assert!(viewport_leaf.width() >= 1280.0 * 0.55);
        assert!(viewport_leaf.width() > outliner.width() * 2.0);
        assert!(viewport_leaf.width() > inspector.width());
        assert!(outliner.max.x <= viewport_leaf.min.x + 0.01);
        assert!(viewport_leaf.max.x <= inspector.min.x + 0.01);
        assert!(viewport_leaf.max.y <= bottom.min.y + 0.01);
        assert!(bottom.height() >= 140.0 && bottom.height() <= 220.0);
        for panel in [Panel::NodeGraph, Panel::Location, Panel::Rigging] {
            assert!(!model.dock.layout().is_open(panel.id()));
        }
        for panel in Panel::BOTTOM_TABS {
            assert!(model.dock.layout().is_open(panel.id()));
        }

        // 1024x640 logical window: top bar 30 px, status bar 22 px.
        let small = Rect::new(Vec2::new(0.0, 30.0), Vec2::new(1024.0, 618.0)).unwrap();
        let placements_small = model.dock.layout().layout(small).unwrap();
        let viewport_small = placements_small
            .iter()
            .find(|placement| panel_from_id(placement.panel) == Some(Panel::Viewport))
            .map(|placement| placement.rect)
            .unwrap();
        assert!(viewport_small.width() >= 1024.0 * 0.55);
        assert!(small.contains_rect(viewport_small));
        let bottom_small = placements_small
            .iter()
            .find(|placement| placement.tabs.contains(&Panel::Content.id()))
            .map(|placement| placement.rect)
            .unwrap();
        assert!(bottom_small.height() >= 110.0);
        assert!(small.contains_rect(bottom_small));

        // Nodes workspace: Node Graph + Inspector + bottom Console strip.
        assert!(model.switch_workspace(Workspace::Nodes));
        assert!(model.dock.layout().is_open(Panel::NodeGraph.id()));
        assert!(model.dock.layout().is_open(Panel::Inspector.id()));
        assert!(!model.dock.layout().is_open(Panel::Viewport.id()));
        for panel in Panel::BOTTOM_TABS {
            assert!(model.dock.layout().is_open(panel.id()));
        }
        assert_eq!(model.dock.layout().focused(), Some(Panel::NodeGraph.id()));

        // Modifications in one workspace survive a switch away and back.
        assert!(model.switch_workspace(Workspace::World));
        model.close_panel(Panel::Profiler);
        assert!(!model.dock.layout().is_open(Panel::Profiler.id()));
        assert!(model.switch_workspace(Workspace::Nodes));
        assert!(model.switch_workspace(Workspace::World));
        assert!(!model.dock.layout().is_open(Panel::Profiler.id()));

        // Location workspace: Outliner + Viewport + Inspector/Location.
        assert!(model.switch_workspace(Workspace::Location));
        assert!(model.dock.layout().is_open(Panel::Outliner.id()));
        assert!(model.dock.layout().is_open(Panel::Viewport.id()));
        assert!(model.dock.layout().is_open(Panel::Inspector.id()));
        assert!(model.dock.layout().is_open(Panel::Location.id()));
        for panel in Panel::BOTTOM_TABS {
            assert!(!model.dock.layout().is_open(panel.id()));
        }
        assert!(!model.has_bottom_strip_control());
        assert!(!model.toggle_bottom_panel());
        assert!(matches!(model.selection, SceneSelection::LocationObject(_)));

        // Rigging workspace: Outliner/skeleton + Viewport + Rigging.
        assert!(model.switch_workspace(Workspace::Rigging));
        assert!(model.dock.layout().is_open(Panel::Outliner.id()));
        assert!(model.dock.layout().is_open(Panel::Viewport.id()));
        assert!(model.dock.layout().is_open(Panel::Rigging.id()));

        // Collapsible bottom strip in Model workspace.
        assert!(model.switch_workspace(Workspace::World));
        assert!(model.has_bottom_strip_control());
        assert!(model.toggle_bottom_panel());
        assert!(model.bottom_collapsed);
        for panel in Panel::BOTTOM_TABS {
            assert!(!model.dock.layout().is_open(panel.id()));
        }
        let collapsed_viewport = model
            .dock
            .layout()
            .layout(viewport)
            .unwrap()
            .into_iter()
            .find(|placement| panel_from_id(placement.panel) == Some(Panel::Viewport))
            .map(|placement| placement.rect)
            .unwrap();
        assert!(collapsed_viewport.height() > viewport_leaf.height());
        assert!(model.toggle_bottom_panel());
        assert!(!model.bottom_collapsed);
        assert!(!model.dock.layout().is_open(Panel::Profiler.id()));
        for panel in [Panel::Content, Panel::Console, Panel::TimelineLog] {
            assert!(model.dock.layout().is_open(panel.id()));
        }
        assert_eq!(model.dock.layout().focused(), Some(Panel::Viewport.id()));

        // Focusing a bottom panel while collapsed expands the strip first.
        assert!(model.toggle_bottom_panel());
        model.focus_panel(Panel::Console);
        assert!(!model.bottom_collapsed);
        assert_eq!(model.dock.layout().focused(), Some(Panel::Console.id()));
    }

    #[test]
    fn outliner_entries_are_contextual_grouped_filtered_and_synced() {
        let mut model = model();
        let rus = model.outliner_entries(Lang::Ru);
        assert_eq!(
            rus.first().map(|entry| entry.kind),
            Some(OutlinerEntryKind::Group)
        );
        for kind in [
            OutlinerEntryKind::SandboxObject,
            OutlinerEntryKind::SandboxCamera,
            OutlinerEntryKind::SandboxLight,
        ] {
            assert!(rus.iter().any(|entry| entry.kind == kind));
        }
        assert!(model.activate_outliner_entry(OutlinerEntryKind::SandboxCamera));
        assert_eq!(model.selection, SceneSelection::SandboxCamera);
        let camera_entries = model.outliner_entries(Lang::Ru);
        assert!(camera_entries
            .iter()
            .find(|entry| entry.kind == OutlinerEntryKind::SandboxCamera)
            .is_some_and(|entry| entry.selected));
        let camera_transform = model.selection_transform().unwrap();
        assert!(camera_transform
            .position
            .iter()
            .all(|value| value.is_finite()));
        assert_eq!(camera_transform.position, model.viewport.eye());
        assert!(model
            .selection_title(Lang::Ru)
            .is_some_and(|title| title.contains("Камера")));
        assert!(model.activate_outliner_entry(OutlinerEntryKind::SandboxObject));
        let object_entries = model.outliner_entries(Lang::En);
        assert!(object_entries
            .iter()
            .any(|entry| entry.kind == OutlinerEntryKind::SandboxObject && entry.selected));
        let object_transform = model.selection_transform().unwrap();
        assert!(object_transform
            .position
            .iter()
            .all(|value| value.is_finite()));
        assert!(object_transform.scale.iter().all(|value| *value > 0.0));

        // Location workspace: NativeScene objects grouped by layers.
        assert!(model.switch_workspace(Workspace::Location));
        let scene_count = model.location.object_count();
        assert!(scene_count >= 100);
        let entries = model.outliner_entries(Lang::Ru);
        let group_count = entries
            .iter()
            .filter(|entry| entry.kind == OutlinerEntryKind::Group)
            .count();
        let item_count = entries
            .iter()
            .filter(|entry| matches!(entry.kind, OutlinerEntryKind::LocationObject(_)))
            .count();
        assert_eq!(item_count, scene_count);
        assert!(group_count >= 2 && group_count <= SceneLayer::ALL.len());
        let initial_selected = model.location.selected;
        assert!(entries.iter().any(|entry| {
            entry.kind == OutlinerEntryKind::LocationObject(initial_selected) && entry.selected
        }));

        // Layer filter cycles through all layers and back to "all".
        for _ in 0..=SceneLayer::ALL.len() {
            model.cycle_outliner_layer_filter();
            let filtered = model.outliner_entries(Lang::Ru);
            if let Some(layer) = model.outliner_layer_filter {
                let scene = model.location.scene().unwrap();
                for entry in filtered
                    .iter()
                    .filter(|entry| matches!(entry.kind, OutlinerEntryKind::LocationObject(_)))
                {
                    if let OutlinerEntryKind::LocationObject(index) = entry.kind {
                        assert_eq!(scene.objects[index].layer, layer);
                    }
                }
            }
        }
        assert!(model.outliner_layer_filter.is_none());
        assert_eq!(
            model
                .outliner_entries(Lang::Ru)
                .iter()
                .filter(|entry| matches!(entry.kind, OutlinerEntryKind::LocationObject(_)))
                .count(),
            scene_count
        );

        // Text search filters by id/module/material and can return empty.
        let target_id = model.location.scene().unwrap().objects[7].id.clone();
        model.outliner_search = target_id.clone();
        let found = model.outliner_entries(Lang::Ru);
        assert!(found
            .iter()
            .any(|entry| entry.kind == OutlinerEntryKind::LocationObject(7)));
        assert!(found
            .iter()
            .filter(|entry| matches!(entry.kind, OutlinerEntryKind::LocationObject(_)))
            .all(|entry| entry.label == target_id));
        model.outliner_search = "zzz_missing_object".to_string();
        assert!(model.outliner_entries(Lang::Ru).is_empty());
        model.outliner_search.clear();

        // Selecting a row syncs location.selected and the shared selection.
        assert!(model.activate_outliner_entry(OutlinerEntryKind::LocationObject(5)));
        assert_eq!(model.location.selected, 5);
        assert_eq!(model.selection, SceneSelection::LocationObject(5));
        let selected_entries = model.outliner_entries(Lang::Ru);
        assert!(selected_entries
            .iter()
            .find(|entry| entry.kind == OutlinerEntryKind::LocationObject(5))
            .is_some_and(|entry| entry.selected));
        assert!(selected_entries
            .iter()
            .any(|entry| entry.has_material || entry.has_collider));
        let transform = model.selection_transform().unwrap();
        assert!(transform.position.iter().all(|value| value.is_finite()));
        assert!(transform.rotation_deg.iter().all(|value| value.is_finite()));
        let id_five_expected = model.location.scene().unwrap().objects[5].id.clone();
        assert_eq!(
            model.selection_title(Lang::Ru).as_deref(),
            Some(id_five_expected.as_str())
        );

        // Step navigation and visibility toggles stay in sync with the Outliner.
        model.location_select_step(1);
        assert_eq!(model.location.selected, 6);
        assert_eq!(model.selection, SceneSelection::LocationObject(6));
        let id_five = model.location.scene().unwrap().objects[5].id.clone();
        assert!(model.toggle_outliner_visibility(5));
        assert!(model.outliner_hidden.contains(&id_five));
        assert!(model
            .outliner_entries(Lang::Ru)
            .iter()
            .find(|entry| entry.kind == OutlinerEntryKind::LocationObject(5))
            .is_some_and(|entry| entry.hidden));
        assert!(model.toggle_outliner_visibility(5));
        assert!(!model.outliner_hidden.contains(&id_five));

        // Typed search input (English locale) and navigation suppression.
        model.set_language(Lang::En);
        assert!(model.switch_workspace(Workspace::World));
        model.clear_outliner_search();
        model.outliner_search_active = true;
        let typed = snapshot_with([
            InputEvent::Key {
                code: 67,
                state: ButtonState::Pressed,
            },
            InputEvent::Key {
                code: 85,
                state: ButtonState::Pressed,
            },
            InputEvent::Key {
                code: 66,
                state: ButtonState::Pressed,
            },
            InputEvent::Key {
                code: 69,
                state: ButtonState::Pressed,
            },
        ]);
        let yaw_before = model.viewport.yaw;
        model.apply_navigation_keys(&typed, 1.0 / 60.0);
        assert_eq!(model.viewport.yaw, yaw_before);
        model.handle_shortcuts(&typed);
        assert_eq!(model.outliner_search, "cube");
        assert!(model.outliner_search_active);
        assert!(model
            .outliner_entries(Lang::En)
            .iter()
            .any(|entry| entry.kind == OutlinerEntryKind::SandboxObject));
        let backspace = snapshot_with([InputEvent::Key {
            code: 259,
            state: ButtonState::Pressed,
        }]);
        model.handle_shortcuts(&backspace);
        assert_eq!(model.outliner_search, "cub");
        let escape = snapshot_with([InputEvent::Key {
            code: 256,
            state: ButtonState::Pressed,
        }]);
        model.handle_shortcuts(&escape);
        assert!(!model.outliner_search_active);
        assert!(!model.quit);
        model.clear_outliner_search();

        // Rigging workspace: skeleton hierarchy rows with joint selection sync.
        assert!(model.switch_workspace(Workspace::Rigging));
        let initial_joint_entries = model.outliner_entries(Lang::Ru);
        let skeleton_group = initial_joint_entries
            .iter()
            .find(|entry| entry.kind == OutlinerEntryKind::Group)
            .unwrap();
        assert!(!skeleton_group.detail.contains("1 суставов"));
        assert!(skeleton_group.detail.contains("суставов: 1"));
        model.rigging_add_child_joint().unwrap();
        let joint_count = model.rigging.skeleton.len();
        let joint_entries = model.outliner_entries(Lang::En);
        assert!(joint_entries
            .iter()
            .any(|entry| entry.kind == OutlinerEntryKind::Group));
        assert_eq!(
            joint_entries
                .iter()
                .filter(|entry| matches!(entry.kind, OutlinerEntryKind::SkeletonJoint(_)))
                .count(),
            joint_count
        );
        assert!(!model.activate_outliner_entry(OutlinerEntryKind::SkeletonJoint(0)));
        assert_eq!(model.rigging.selected_joint, Some(0));
        assert!(model.activate_outliner_entry(OutlinerEntryKind::SkeletonJoint(1)));
        assert_eq!(model.rigging.selected_joint, Some(1));

        // Nodes workspace: graph nodes list and selection sync.
        assert!(model.switch_workspace(Workspace::Nodes));
        let node_entries = model.outliner_entries(Lang::Ru);
        let graph_items: Vec<OutlinerEntryKind> = node_entries
            .iter()
            .filter(|entry| matches!(entry.kind, OutlinerEntryKind::GraphNode(_)))
            .map(|entry| entry.kind)
            .collect();
        assert_eq!(graph_items.len(), model.node_data.len());
        let first_node = *model.node_data.keys().next().unwrap();
        assert!(model.activate_outliner_entry(OutlinerEntryKind::GraphNode(first_node)));
        assert!(model.graph.selected_nodes().contains(&first_node));
        assert_eq!(model.selection, SceneSelection::None);
    }

    #[test]
    fn workspace_descriptors_cover_real_contexts_and_extensible_hosts() {
        use crate::model::{DocumentKind, HostViewKind, WorkspaceContext, WorkspaceDescriptor};
        let expected: [(
            Workspace,
            WorkspaceContext,
            DocumentKind,
            HostViewKind,
            Panel,
            bool,
        ); 8] = [
            (
                Workspace::World,
                WorkspaceContext::World,
                DocumentKind::World,
                HostViewKind::WorldViewport,
                Panel::Viewport,
                true,
            ),
            (
                Workspace::Nodes,
                WorkspaceContext::Graph,
                DocumentKind::Graph,
                HostViewKind::GraphCanvas,
                Panel::NodeGraph,
                true,
            ),
            (
                Workspace::Location,
                WorkspaceContext::Location,
                DocumentKind::LocationScene,
                HostViewKind::LocationViewport,
                Panel::Viewport,
                false,
            ),
            (
                Workspace::Rigging,
                WorkspaceContext::Rigging,
                DocumentKind::Rig,
                HostViewKind::RiggingViewport,
                Panel::Rigging,
                false,
            ),
            (
                Workspace::Model,
                WorkspaceContext::Dcc,
                DocumentKind::DccMesh,
                HostViewKind::WorldViewport,
                Panel::Dcc,
                false,
            ),
            (
                Workspace::Assets,
                WorkspaceContext::Assets,
                DocumentKind::ContentLibrary,
                HostViewKind::AssetBrowser,
                Panel::Content,
                false,
            ),
            (
                Workspace::Diagnostics,
                WorkspaceContext::Diagnostics,
                DocumentKind::Diagnostics,
                HostViewKind::DiagnosticView,
                Panel::Console,
                false,
            ),
            (
                Workspace::Animation,
                WorkspaceContext::Animation,
                DocumentKind::AnimationClip,
                HostViewKind::AnimationTimeline,
                Panel::Animation,
                false,
            ),
        ];
        assert_eq!(Workspace::ALL.len(), expected.len());
        for (workspace, context, document, host, panel, bottom) in expected {
            let descriptor: WorkspaceDescriptor = workspace.descriptor();
            assert_eq!(descriptor.context, context);
            assert_eq!(descriptor.document, document);
            assert_eq!(descriptor.host_view, host);
            assert_eq!(descriptor.default_panel, panel);
            assert_eq!(descriptor.bottom_tool_dock, bottom);
            assert_eq!(workspace.context(), context);
            assert_eq!(workspace.document_kind(), document);
            assert_eq!(workspace.host_view(), host);
            assert!(!workspace.label(Lang::Ru).is_empty());
            assert!(!workspace.label(Lang::En).is_empty());
            assert!(!workspace.tooltip(Lang::Ru).is_empty());
            assert!(!workspace.tooltip(Lang::En).is_empty());
            assert_eq!(
                Workspace::parse_for(workspace.id(), Lang::Ru).unwrap(),
                workspace
            );
        }
        assert_eq!(
            Workspace::parse_for("model", Lang::Ru).unwrap(),
            Workspace::World
        );
        assert_eq!(Workspace::World.label(Lang::Ru), "Мир");
        assert_eq!(Workspace::Assets.label(Lang::Ru), "Ассеты");
        assert_eq!(Workspace::Diagnostics.label(Lang::En), "Diagnostics");

        let mut model = model();
        let window = Rect::new(Vec2::new(0.0, 30.0), Vec2::new(1280.0, 778.0)).unwrap();
        assert!(model.switch_workspace(Workspace::Assets));
        assert_eq!(model.dock.layout().focused(), Some(Panel::Content.id()));
        assert!(model.dock.layout().is_open(Panel::Content.id()));
        assert!(model.dock.layout().is_open(Panel::Inspector.id()));
        for panel in [Panel::Console, Panel::Profiler, Panel::TimelineLog] {
            assert!(!model.dock.layout().is_open(panel.id()));
        }
        let assets = model.dock.layout().layout(window).unwrap();
        let content_rect = assets
            .iter()
            .find(|placement| panel_from_id(placement.panel) == Some(Panel::Content))
            .map(|placement| placement.rect)
            .unwrap();
        assert!(content_rect.width() >= 1280.0 * 0.65);

        assert!(model.switch_workspace(Workspace::Diagnostics));
        assert_eq!(model.dock.layout().focused(), Some(Panel::Console.id()));
        assert!(model.dock.layout().is_open(Panel::Console.id()));
        assert!(model.dock.layout().is_open(Panel::Profiler.id()));
        assert!(model.dock.layout().is_open(Panel::Inspector.id()));
        assert!(!model.dock.layout().is_open(Panel::Viewport.id()));
    }

    #[test]
    fn workspace_switching_preserves_selection_context_and_global_search() {
        let mut model = model();
        // Select sandbox object in World.
        assert!(model.activate_outliner_entry(OutlinerEntryKind::SandboxObject));
        assert_eq!(model.selection, SceneSelection::SandboxObject);
        // Select content asset (persists across workspaces).
        let cube_index = model
            .content
            .items
            .iter()
            .position(|item| item.builtin == Some(BuiltinAsset::CubeMesh))
            .unwrap();
        model.select_content(Some(cube_index));
        // Location selection.
        assert!(model.switch_workspace(Workspace::Location));
        assert!(matches!(model.selection, SceneSelection::LocationObject(_)));
        assert!(model.select_scene_selection(SceneSelection::LocationObject(5)));
        assert_eq!(model.location.selected, 5);
        // Nodes selection.
        assert!(model.switch_workspace(Workspace::Nodes));
        let node = *model.node_data.keys().next().unwrap();
        assert!(model.activate_outliner_entry(OutlinerEntryKind::GraphNode(node)));
        assert!(model.graph.selected_nodes().contains(&node));
        // Rigging joint selection.
        assert!(model.switch_workspace(Workspace::Rigging));
        let added_joint = model.rigging_add_child_joint().unwrap();
        assert!(model.activate_outliner_entry(OutlinerEntryKind::SkeletonJoint(added_joint)));
        assert_eq!(model.rigging.selected_joint, Some(added_joint));
        // Assets uses the persistent content selection.
        assert!(model.switch_workspace(Workspace::Assets));
        assert_eq!(model.content.selected, Some(cube_index));
        // Returning restores each workspace's context.
        assert!(model.switch_workspace(Workspace::World));
        assert_eq!(model.selection, SceneSelection::SandboxObject);
        assert!(model.switch_workspace(Workspace::Location));
        assert_eq!(model.selection, SceneSelection::LocationObject(5));
        assert_eq!(model.location.selected, 5);
        assert!(model.switch_workspace(Workspace::Nodes));
        assert!(model.graph.selected_nodes().contains(&node));
        assert!(model.switch_workspace(Workspace::Rigging));
        assert_eq!(model.rigging.selected_joint, Some(added_joint));

        // Global search covers workspaces, commands, content, scene, nodes, joints.
        model.set_language(Lang::En);
        model.global_search.clear();
        let all = model.global_search_results(Lang::En);
        assert!(all.len() <= MAX_GLOBAL_SEARCH_RESULTS);
        assert!(!all.is_empty());
        assert!(all
            .iter()
            .any(|result| result.action == SearchAction::SwitchWorkspace(Workspace::Assets)));
        assert!(all
            .iter()
            .any(|result| result.action == SearchAction::Command(EditorCommand::Save)));
        assert!(all
            .iter()
            .all(|result| !result.label.is_empty() && !result.category.is_empty()));

        model.global_search = "Cube".to_string();
        let cube_results = model.global_search_results(Lang::En);
        let cube_action = cube_results
            .iter()
            .find(|result| result.action == SearchAction::SelectContent(cube_index))
            .map(|result| result.action)
            .unwrap();
        assert!(model.activate_search_action(cube_action));
        assert_eq!(model.workspace, Workspace::Assets);
        assert_eq!(model.content.selected, Some(cube_index));

        model.global_search = "camera".to_string();
        let camera_results = model.global_search_results(Lang::En);
        let camera_action = camera_results
            .iter()
            .find(|result| {
                result.action == SearchAction::SelectSandbox(SceneSelection::SandboxCamera)
            })
            .map(|result| result.action)
            .unwrap();
        assert!(model.activate_search_action(camera_action));
        assert_eq!(model.workspace, Workspace::World);
        assert_eq!(model.selection, SceneSelection::SandboxCamera);

        let object_id = model.location.scene().unwrap().objects[7].id.clone();
        model.global_search = object_id.clone();
        let location_results = model.global_search_results(Lang::Ru);
        let location_action = location_results
            .iter()
            .find(|result| result.action == SearchAction::SelectLocationObject(7))
            .map(|result| result.action)
            .unwrap();
        assert!(model.activate_search_action(location_action));
        assert_eq!(model.workspace, Workspace::Location);
        assert_eq!(model.selection, SceneSelection::LocationObject(7));
        assert_eq!(model.location.selected, 7);

        model.set_language(Lang::En);
        model.global_search = "joint_".to_string();
        let joint_results = model.global_search_results(Lang::En);
        let joint_action = joint_results
            .iter()
            .find(|result| result.action == SearchAction::SelectSkeletonJoint(added_joint))
            .map(|result| result.action)
            .unwrap();
        assert!(model.activate_search_action(joint_action));
        assert_eq!(model.workspace, Workspace::Rigging);
        assert_eq!(model.rigging.selected_joint, Some(added_joint));

        model.global_search = "diagnostics".to_string();
        let diag_results = model.global_search_results(Lang::En);
        assert!(diag_results.iter().any(|result| {
            result.action == SearchAction::SwitchWorkspace(Workspace::Diagnostics)
        }));
        model.global_search = "nothing_matches_this".to_string();
        assert!(model.global_search_results(Lang::En).is_empty());

        // Ctrl+F toggles the search palette; typing and Escape work.
        model.global_search.clear();
        let ctrl_f = snapshot_with([
            InputEvent::Key {
                code: KEY_CTRL_LEFT,
                state: ButtonState::Pressed,
            },
            InputEvent::Key {
                code: 70,
                state: ButtonState::Pressed,
            },
        ]);
        model.handle_shortcuts(&ctrl_f);
        assert!(model.global_search_active);
        let typed = snapshot_with([
            InputEvent::Key {
                code: 67,
                state: ButtonState::Pressed,
            },
            InputEvent::Key {
                code: 79,
                state: ButtonState::Pressed,
            },
            InputEvent::Key {
                code: 78,
                state: ButtonState::Pressed,
            },
        ]);
        let yaw_before = model.viewport.yaw;
        model.apply_navigation_keys(&typed, 1.0 / 60.0);
        assert_eq!(model.viewport.yaw, yaw_before);
        model.handle_shortcuts(&typed);
        assert_eq!(model.global_search, "con");
        let escape = snapshot_with([InputEvent::Key {
            code: KEY_ESCAPE,
            state: ButtonState::Pressed,
        }]);
        model.handle_shortcuts(&escape);
        assert!(!model.global_search_active);
        assert!(!model.quit);
    }

    #[test]
    fn animation_workspace_layout_switch_and_sizes() {
        let mut model = model();
        let viewport = Rect::new(Vec2::new(0.0, 30.0), Vec2::new(1280.0, 778.0)).unwrap();
        assert!(model.switch_workspace(Workspace::Animation));
        assert_eq!(model.workspace, Workspace::Animation);
        assert!(model.dock.layout().is_open(Panel::Outliner.id()));
        assert!(model.dock.layout().is_open(Panel::Animation.id()));
        assert!(model.dock.layout().is_open(Panel::Inspector.id()));
        assert!(model.dock.layout().is_open(Panel::Console.id()));
        assert!(!model.dock.layout().is_open(Panel::Viewport.id()));
        assert!(!model.dock.layout().is_open(Panel::NodeGraph.id()));
        assert_eq!(model.dock.layout().focused(), Some(Panel::Animation.id()));

        let placements = model.dock.layout().layout(viewport).unwrap();
        let leaf_rect = |panel: Panel| -> Rect {
            placements
                .iter()
                .find(|placement| {
                    panel_from_id(placement.panel) == Some(panel)
                        || placement.tabs.contains(&panel.id())
                })
                .map(|placement| placement.rect)
                .unwrap()
        };
        let outliner = leaf_rect(Panel::Outliner);
        let anim = leaf_rect(Panel::Animation);
        let inspector = leaf_rect(Panel::Inspector);
        let console = leaf_rect(Panel::Console);
        assert!(anim.width() >= 1280.0 * 0.45);
        assert!(outliner.max.x <= anim.min.x + 0.01);
        assert!(anim.max.x <= inspector.min.x + 0.01);
        assert!(anim.max.y <= console.min.y + 0.01);
        assert!(viewport.contains_rect(anim));

        let small = Rect::new(Vec2::new(0.0, 30.0), Vec2::new(1024.0, 618.0)).unwrap();
        model.fit_layouts_for_viewport(small);
        let placements_small = model.dock.layout().layout(small).unwrap();
        let anim_small = placements_small
            .iter()
            .find(|placement| {
                panel_from_id(placement.panel) == Some(Panel::Animation)
                    || placement.tabs.contains(&Panel::Animation.id())
            })
            .map(|placement| placement.rect)
            .unwrap();
        assert!(small.contains_rect(anim_small));
        assert!(anim_small.width() >= 1024.0 * 0.40);
        assert!(model.dock.layout().validate().is_ok());
    }

    #[test]
    fn resize_clamps_all_workspace_layouts_to_viewport_minimums() {
        fn assert_positive_inside(layout: &DockLayout, viewport: Rect) {
            let placements = layout.layout(viewport).unwrap();
            assert!(!placements.is_empty());
            for (index, placement) in placements.iter().enumerate() {
                let rect = placement.rect;
                assert!(rect.width() > 0.0 && rect.height() > 0.0);
                assert!(
                    viewport.contains_rect(rect),
                    "{rect:?} outside {viewport:?}"
                );
                for other in placements.iter().skip(index + 1) {
                    let overlap = rect.intersection(other.rect);
                    assert!(
                        overlap.map_or(true, |hit| { hit.width() <= 0.01 || hit.height() <= 0.01 })
                    );
                }
            }
        }
        fn leaf_rect(layout: &DockLayout, viewport: Rect, panel: Panel) -> Rect {
            layout
                .layout(viewport)
                .unwrap()
                .into_iter()
                .find(|placement| {
                    panel_from_id(placement.panel) == Some(panel)
                        || placement.tabs.contains(&panel.id())
                })
                .map(|placement| placement.rect)
                .expect("panel leaf")
        }
        let mut model = model();
        let large = Rect::new(Vec2::new(0.0, 30.0), Vec2::new(1280.0, 778.0)).unwrap();
        model.fit_layouts_for_viewport(large);
        for workspace in Workspace::ALL {
            let _ = model.switch_workspace(workspace);
            assert_eq!(model.workspace, workspace);
            assert_positive_inside(model.dock.layout(), large);
        }
        // World/Location minima at 1280x800.
        assert!(model.switch_workspace(Workspace::World));
        let outliner = leaf_rect(model.dock.layout(), large, Panel::Outliner);
        let viewport = leaf_rect(model.dock.layout(), large, Panel::Viewport);
        let inspector = leaf_rect(model.dock.layout(), large, Panel::Inspector);
        let bottom = leaf_rect(model.dock.layout(), large, Panel::Content);
        assert!(outliner.width() >= 200.0 && outliner.width() <= 260.0);
        assert!(inspector.width() >= 280.0 && inspector.width() <= 340.0);
        assert!(viewport.width() >= 1280.0 * 0.55);
        assert!(bottom.height() >= 150.0 && bottom.height() <= 200.0);

        // Simulate live resize 1280x800 -> 1024x640 and verify all contexts.
        let small = Rect::new(Vec2::new(0.0, 30.0), Vec2::new(1024.0, 618.0)).unwrap();
        model.fit_layouts_for_viewport(small);
        for workspace in Workspace::ALL {
            let _ = model.switch_workspace(workspace);
            assert_eq!(model.workspace, workspace);
            let layout = model.dock.layout();
            assert_positive_inside(layout, small);
            match workspace {
                Workspace::World | Workspace::Location => {
                    let outliner = leaf_rect(layout, small, Panel::Outliner);
                    let viewport = leaf_rect(layout, small, Panel::Viewport);
                    let inspector = leaf_rect(layout, small, Panel::Inspector);
                    assert!(outliner.width() >= 185.0, "outliner {}", outliner.width());
                    assert!(
                        viewport.width() >= 1024.0 * 0.55 - 0.01,
                        "viewport {}",
                        viewport.width()
                    );
                    assert!(
                        inspector.width() >= 245.0 && inspector.width() <= 310.0,
                        "inspector {}",
                        inspector.width()
                    );
                    if workspace == Workspace::World {
                        let bottom = leaf_rect(layout, small, Panel::Content);
                        assert!(bottom.height() >= 120.0);
                    } else {
                        let location = leaf_rect(layout, small, Panel::Location);
                        assert!(location.height() >= 120.0);
                        assert!(inspector.height() >= 120.0);
                    }
                }
                Workspace::Nodes => {
                    let graph = leaf_rect(layout, small, Panel::NodeGraph);
                    let inspector = leaf_rect(layout, small, Panel::Inspector);
                    let bottom = leaf_rect(layout, small, Panel::Content);
                    assert!(graph.width() >= 1024.0 * 0.55 - 0.01);
                    assert!(inspector.width() >= 245.0 && inspector.width() <= 310.0);
                    assert!(bottom.height() >= 120.0);
                }
                Workspace::Rigging => {
                    let outliner = leaf_rect(layout, small, Panel::Outliner);
                    let viewport = leaf_rect(layout, small, Panel::Viewport);
                    let rigging = leaf_rect(layout, small, Panel::Rigging);
                    assert!(outliner.width() >= 175.0);
                    assert!(viewport.width() >= 440.0);
                    assert!(rigging.width() >= 325.0);
                }
                Workspace::Assets => {
                    let content = leaf_rect(layout, small, Panel::Content);
                    let inspector = leaf_rect(layout, small, Panel::Inspector);
                    assert!(content.width() >= 1024.0 * 0.60 - 0.01);
                    assert!(inspector.width() >= 255.0 && inspector.width() <= 310.0);
                }
                Workspace::Diagnostics => {
                    let console = leaf_rect(layout, small, Panel::Console);
                    let profiler = leaf_rect(layout, small, Panel::Profiler);
                    let inspector = leaf_rect(layout, small, Panel::Inspector);
                    assert!(console.width() >= 1024.0 * 0.60 - 0.01);
                    assert!(profiler.height() >= 130.0);
                    assert!(inspector.width() >= 255.0 && inspector.width() <= 310.0);
                }
                Workspace::Model => {
                    let outliner = leaf_rect(layout, small, Panel::Outliner);
                    let dcc = leaf_rect(layout, small, Panel::Dcc);
                    let inspector = leaf_rect(layout, small, Panel::Inspector);
                    let console = leaf_rect(layout, small, Panel::Console);
                    assert!(outliner.width() >= 160.0, "outliner {}", outliner.width());
                    assert!(dcc.width() >= 400.0, "dcc {}", dcc.width());
                    assert!(
                        inspector.width() >= 200.0,
                        "inspector {}",
                        inspector.width()
                    );
                    assert!(console.height() >= 90.0, "console {}", console.height());
                }
                Workspace::Animation => {
                    let outliner = leaf_rect(layout, small, Panel::Outliner);
                    let animation = leaf_rect(layout, small, Panel::Animation);
                    let inspector = leaf_rect(layout, small, Panel::Inspector);
                    let console = leaf_rect(layout, small, Panel::Console);
                    assert!(outliner.width() >= 160.0, "outliner {}", outliner.width());
                    assert!(
                        animation.width() >= 350.0,
                        "animation {}",
                        animation.width()
                    );
                    assert!(
                        inspector.width() >= 200.0,
                        "inspector {}",
                        inspector.width()
                    );
                    assert!(console.height() >= 90.0, "console {}", console.height());
                }
            }
        }
    }

    #[test]
    fn location_workspace_auto_preview_and_repeat_selection_are_consistent() {
        let mut model = model();
        assert!(model.activate_outliner_entry(OutlinerEntryKind::SandboxObject));
        // Repeated activation of the same entity is a no-op (no duplicate log).
        assert!(!model.activate_outliner_entry(OutlinerEntryKind::SandboxObject));
        assert!(!model.location.active);
        assert!(model.switch_workspace(Workspace::Location));
        assert!(model.location.active);
        assert!(matches!(model.selection, SceneSelection::LocationObject(_)));
        assert!(model.location.object_count() >= 100);
        assert!(model.activate_outliner_entry(OutlinerEntryKind::LocationObject(5)));
        assert_eq!(model.location.selected, 5);
        assert!(!model.activate_outliner_entry(OutlinerEntryKind::LocationObject(5)));
        assert!(model.switch_workspace(Workspace::World));
        assert!(!model.location.active);
        assert_eq!(model.selection, SceneSelection::SandboxObject);
        assert!(model.switch_workspace(Workspace::Location));
        assert!(model.location.active);
        assert_eq!(model.selection, SceneSelection::LocationObject(5));
        for workspace in [
            Workspace::Nodes,
            Workspace::Rigging,
            Workspace::Assets,
            Workspace::Diagnostics,
        ] {
            let _ = model.switch_workspace(workspace);
            assert!(!model.location.active);
        }
        let _ = model.switch_workspace(Workspace::Location);
        assert!(model.location.active);
    }

    #[test]
    fn workspace_layouts_and_collapsed_flag_persist_in_project_ogon() {
        let guard = TempDirGuard::new("workspaces");
        let path = guard.path.join("рабочие_пространства.ogon");
        let mut model = EditorModel::new(path.clone(), None);
        assert!(model.switch_workspace(Workspace::Nodes));
        model.close_panel(Panel::Profiler);
        assert!(!model.dock.layout().is_open(Panel::Profiler.id()));
        assert!(model.switch_workspace(Workspace::World));
        assert!(model.toggle_bottom_panel());
        assert!(model.bottom_collapsed);
        let text = model.project_ogon_string().unwrap();
        let loaded = EditorModel::parse_project_ogon(&text).unwrap();
        let mut loaded_model = EditorModel::new(guard.path.join("other.ogon"), None);
        loaded_model.apply_project(loaded);
        assert_eq!(loaded_model.workspace, Workspace::World);
        assert!(loaded_model.bottom_collapsed);
        assert_eq!(loaded_model.project_ogon_string().unwrap(), text);
        assert_eq!(
            loaded_model.dock.layout().to_ogon_string().unwrap(),
            model.dock.layout().to_ogon_string().unwrap()
        );
        assert!(!loaded_model
            .workspace_layout(Workspace::Nodes)
            .is_open(Panel::Profiler.id()));
        assert!(loaded_model.toggle_bottom_panel());
        assert!(!loaded_model.bottom_collapsed);
        for panel in Panel::BOTTOM_TABS {
            assert!(loaded_model.dock.layout().is_open(panel.id()));
        }
        assert!(loaded_model
            .workspace_layout(Workspace::World)
            .is_open(Panel::Profiler.id()));

        // Unknown workspace ids are rejected transactionally.
        let mut document = model.project_to_ogon().unwrap();
        project_ogon_mut(&mut document).attributes.insert(
            "workspace".to_string(),
            OgonValue::String("unknown".to_string()),
        );
        let invalid_text = document.to_ogon().unwrap();
        let invalid_path = guard.path.join("invalid_workspace.ogon");
        fs::write(&invalid_path, invalid_text).unwrap();
        let mut target = EditorModel::new(guard.path.join("invalid_target.ogon"), None);
        let before = target.project_ogon_string().unwrap();
        let error = target.load_from_path(&invalid_path).unwrap_err();
        assert!(
            error.contains("рабочее пространство") || error.contains("workspace"),
            "unexpected error: {error}"
        );
        assert_eq!(target.project_ogon_string().unwrap(), before);
    }

    #[test]
    fn auto_layout_and_palette_add_are_deterministic() {
        let mut model = model();
        model.auto_layout();
        let first_positions: Vec<[f32; 2]> =
            model.graph.nodes().map(|node| node.position()).collect();
        model.auto_layout();
        let second_positions: Vec<[f32; 2]> =
            model.graph.nodes().map(|node| node.position()).collect();
        assert_eq!(first_positions, second_positions);
        let count = model.graph.node_count();
        let added = model.add_palette_node().unwrap();
        assert_eq!(model.graph.node_count(), count + 1);
        assert_eq!(model.palette_index, 1);
        assert!(model.graph.selected_nodes().contains(&added));
        assert!(model.graph.node(added).is_ok());
    }

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let counter = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join("opencode").join(format!(
                "3tone_loc_{label}_{}_{counter}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn russian_labels_are_default_and_bilingual_tables_are_complete() {
        let model = model();
        assert_eq!(model.lang, Lang::Ru);
        assert_eq!(model.status, "готов");
        assert_eq!(Panel::Viewport.title(Lang::Ru), "Вьюпорт");
        assert_eq!(Panel::NodeGraph.title(Lang::Ru), "Граф узлов");
        assert_eq!(Panel::Inspector.title(Lang::Ru), "Инспектор");
        assert_eq!(Panel::Console.title(Lang::Ru), "Консоль");
        assert_eq!(Panel::Content.title(Lang::Ru), "Ресурсы");
        assert_eq!(Panel::Profiler.title(Lang::Ru), "Профайлер");
        for panel in Panel::ALL {
            for lang in Lang::ALL {
                assert!(!panel.title(lang).is_empty());
                assert!(!panel.toggle_label(lang).is_empty());
            }
        }
        for kind in NodeKind::ALL {
            for lang in Lang::ALL {
                assert!(!kind.title(lang).is_empty());
            }
            assert_ne!(kind.title(Lang::Ru), kind.title(Lang::En));
        }
        assert_eq!(NodeKind::ConstantFloat.title(Lang::Ru), "Константа (число)");
        assert_eq!(NodeKind::NoiseTexture.title(Lang::Ru), "Шум");
        assert_eq!(NodeKind::SceneOutput.title(Lang::Ru), "Вывод сцены");
        for builtin in BuiltinAsset::ALL {
            for lang in Lang::ALL {
                assert!(!builtin.name(lang).is_empty());
                assert!(!builtin.detail(lang).is_empty());
            }
        }
        assert_eq!(
            BuiltinAsset::CheckerTexture.name(Lang::Ru),
            "Шахматная текстура"
        );
        assert_eq!(
            BuiltinAsset::Material.name(Lang::Ru),
            "Материал по умолчанию"
        );
        assert_eq!(ContentKind::Texture.label(Lang::Ru), "ТЕК");
        assert_eq!(ContentKind::Texture.display_name(Lang::Ru), "текстура");
        assert_eq!(LogLevel::Info.tag(Lang::Ru), "ИНФО");
        assert_eq!(LogLevel::Warn.tag(Lang::Ru), "ВНИМ");
        assert_eq!(LogLevel::Error.tag(Lang::Ru), "ОШИБ");
        assert_eq!(ThemeMode::Dark.display_name(Lang::Ru), "Тёмная");
        assert_eq!(ThemeMode::Light.display_name(Lang::Ru), "Светлая");
        assert_eq!(MeshShape::Quad.display_name(Lang::Ru), "квад");
        assert_eq!(TexturePreview::Noise.display_name(Lang::Ru), "шум");
        assert_eq!(
            AppliedScene::with_defaults(Lang::Ru).summary,
            "ещё не выполнялось"
        );
        assert_eq!(
            AppliedScene::with_defaults(Lang::En).summary,
            "not executed yet"
        );
        assert!(model
            .console
            .entries()
            .any(|entry| entry.text.contains("путь проекта")));
    }

    #[test]
    fn language_toggle_persists_in_project_ogon_and_invalid_language_is_rejected() {
        let guard = TempDirGuard::new("lang");
        let path = guard.path.join("проект_3tone.ogon");
        let mut model = EditorModel::new(path.clone(), None);
        assert_eq!(model.lang, Lang::Ru);
        let report_title_before = model.last_result.clone().unwrap().title;
        assert_eq!(report_title_before, "Авто");
        assert!(model
            .content
            .items
            .iter()
            .any(|item| item.name == "Шахматная текстура" && item.detail.contains("процедурная")));
        let default_selected_builtin = model.content.selected_item().and_then(|item| item.builtin);
        model.execute_command(EditorCommand::Language);
        assert_eq!(model.lang, Lang::En);
        assert_eq!(model.status, "ready");
        assert_eq!(model.last_result.clone().unwrap().title, "Auto");
        assert!(model
            .last_result
            .clone()
            .unwrap()
            .detail
            .contains("tex 64x64"));
        assert!(model
            .content
            .items
            .iter()
            .any(|item| item.name == "CheckerTexture" && item.detail.contains("procedural")));
        assert_eq!(
            model.content.selected_item().and_then(|item| item.builtin),
            default_selected_builtin
        );
        assert!(model
            .console
            .entries()
            .any(|entry| entry.text == "UI language: English"));
        let node = model.node_data.keys().next().copied().unwrap();
        let title_en = model.node_title(node).to_string();
        assert!(title_en.is_ascii());
        model.set_language(Lang::Ru);
        assert_eq!(model.status, "готов");
        assert_eq!(model.last_result.clone().unwrap().title, "Авто");
        model.set_language(Lang::En);
        let saved = model.project_ogon_string().unwrap();
        assert!(saved.starts_with("#!ogon version 1.0\n"));
        assert!(saved.contains("language=\"en\""));
        assert!(saved.contains("schema=1"));
        model.save_to_path(&path).unwrap();
        let saved_ogon = fs::read_to_string(&path).unwrap();
        assert!(saved_ogon.starts_with("#!ogon version 1.0\n"));
        assert_eq!(saved_ogon, saved);
        let mut loaded = EditorModel::new(guard.path.join("other.ogon"), None);
        loaded.load_from_path(&path).unwrap();
        assert_eq!(loaded.lang, Lang::En);
        assert_eq!(loaded.status, "ready");
        assert_eq!(Panel::Viewport.title(loaded.lang), "Viewport");
        assert_eq!(loaded.project_ogon_string().unwrap(), saved);

        // Invalid language codes are rejected transactionally in OGON.
        let mut document = model.project_to_ogon().unwrap();
        project_ogon_mut(&mut document)
            .attributes
            .insert("language".to_string(), OgonValue::String("xx".to_string()));
        let invalid_path = guard.path.join("неверный_язык.ogon");
        fs::write(&invalid_path, document.to_ogon().unwrap()).unwrap();
        let before = loaded.project_ogon_string().unwrap();
        let error = loaded.load_from_path(&invalid_path).unwrap_err();
        assert!(
            error.contains("язык") || error.contains("language"),
            "unexpected error: {error}"
        );
        assert_eq!(loaded.lang, Lang::En);
        assert_eq!(loaded.project_ogon_string().unwrap(), before);
    }

    #[test]
    fn cyrillic_project_path_round_trip_in_temp_opencode() {
        let guard = TempDirGuard::new("project_path");
        let nested = guard.path.join("Папка проекта");
        let path = nested.join("project.ogon");
        let mut model = EditorModel::new(nested.clone(), None);
        model.recent_path = guard.path.join("config/editor_recent.ogon");
        model.set_language(Lang::Ru);
        let speed = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::ConstantFloat)
            .map(|(id, _)| *id)
            .unwrap();
        model
            .set_node_param(speed, "value", ParamValue::Number(-0.25))
            .unwrap();
        model.execute_command(EditorCommand::Theme);
        model.save_to_path(&path).unwrap();
        assert!(path.is_file());
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.starts_with("#!ogon version 1.0\n"));
        assert!(text.contains("#!format \"3tone.editor.project\""));
        assert!(text.contains("language=\"ru\""));
        assert!(!text.is_empty());

        model.save_project();
        assert_eq!(model.status, format!("сохранено {}", path.display()));
        assert!(model
            .console
            .entries()
            .any(|entry| entry.text.contains("проект сохранён")
                && entry.text.contains("project.ogon")));

        let mut loaded = EditorModel::new(guard.path.join("другой_проект"), None);
        loaded.recent_path = guard.path.join("config/editor_recent.ogon");
        loaded.set_language(Lang::En);
        loaded.load_from_path(&path).unwrap();
        assert_eq!(loaded.lang, Lang::Ru);
        assert_eq!(loaded.theme, ThemeMode::Light);
        assert_eq!(
            loaded.project_ogon_string().unwrap(),
            model.project_ogon_string().unwrap()
        );
        assert_eq!(
            loaded.project_ogon_string().unwrap(),
            model.project_ogon_string().unwrap()
        );

        loaded.project_dir = nested.clone();
        loaded.open_project_at(&nested).unwrap();
        assert_eq!(loaded.status, format!("загружено {}", path.display()));
        assert!(loaded
            .console
            .entries()
            .any(|entry| entry.text.contains("проект загружен")
                && entry.text.contains("project.ogon")));

        let empty = loaded.save_to_path(Path::new(""));
        assert!(empty.is_err());
        // Missing Cyrillic file fails cleanly with a localized error.
        let missing = guard.path.join("нет_файла.ogon");
        let error = loaded.load_from_path(&missing).unwrap_err();
        assert!(error.contains("чтение") || error.contains("read"));
    }

    #[test]
    fn content_browser_scans_cyrillic_files_and_folders_and_logs_utf8() {
        let guard = TempDirGuard::new("content_cyr");
        let folder = guard.path.join("Текстуры");
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("вложенный.txt"), b"nested").unwrap();
        fs::write(guard.path.join("ёжик_текстура.png"), b"png-data").unwrap();
        fs::write(guard.path.join("Проект.json"), b"{}").unwrap();
        fs::write(guard.path.join("яблоко.txt"), b"hello").unwrap();
        fs::write(guard.path.join("шум.bin"), b"1234").unwrap();

        let mut model = model_with_content(&guard.path);
        for name in [
            "Текстуры",
            "ёжик_текстура.png",
            "Проект.json",
            "яблоко.txt",
            "шум.bin",
        ] {
            let item = model
                .content
                .items
                .iter()
                .find(|item| item.name == name)
                .unwrap_or_else(|| panic!("missing Cyrillic content item {name}"));
            if name == "Текстуры" {
                assert_eq!(item.kind, ContentKind::Folder);
                assert!(item.size_bytes.is_none());
                assert!(item.detail.contains("папка:"));
            } else {
                assert!(item.size_bytes.is_some());
                assert!(item.detail.contains("байт"));
                assert!(matches!(item.source, ContentSource::File(_)));
            }
        }
        let folder_index = model
            .content
            .items
            .iter()
            .position(|item| item.name == "Текстуры")
            .unwrap();
        model.select_content(Some(folder_index));
        assert!(model.console.entries().any(|entry| {
            entry.text.contains("выбран ресурс") && entry.text.contains("Текстуры")
        }));
        let png_index = model
            .content
            .items
            .iter()
            .position(|item| item.name == "ёжик_текстура.png")
            .unwrap();
        model.select_content(Some(png_index));
        let outcome = model.apply_selected_content();
        assert!(!outcome.applied);
        assert!(outcome.message.contains("ёжик_текстура.png"));
        assert!(outcome.message.contains("файл"));
        assert!(model
            .console
            .entries()
            .any(|entry| entry.text.contains("ёжик_текстура.png") && entry.text.contains("байт")));

        // Refresh picks up another Cyrillic file without breaking UTF-8.
        fs::write(guard.path.join("Яблоко_2.json"), b"{\"a\":1}").unwrap();
        model.refresh_content(Some(&guard.path));
        let added = model
            .content
            .items
            .iter()
            .find(|item| item.name == "Яблоко_2.json")
            .unwrap();
        assert_eq!(added.kind, ContentKind::Data);
        assert_eq!(added.size_bytes, Some(7));
        assert!(model.console.entries().any(|entry| {
            entry.text.contains("обновление ресурсов") && entry.text.contains("просканировано")
        }));

        // Built-in display names are Russian by default.
        let builtin_names: Vec<&str> = model
            .content
            .items
            .iter()
            .filter(|item| item.builtin.is_some())
            .map(|item| item.name.as_str())
            .collect();
        assert!(builtin_names.contains(&"Шахматная текстура"));
        assert!(builtin_names.contains(&"Материал по умолчанию"));
    }

    #[test]
    fn console_log_preserves_cyrillic_and_truncates_by_chars() {
        let mut log = ConsoleLog::new(4);
        log.push(LogLevel::Info, 1, 0.0, "Проверка: Ёжик в тумане 123");
        assert_eq!(log.get(0).unwrap().text, "Проверка: Ёжик в тумане 123");
        assert_eq!(log.get(0).unwrap().text.chars().count(), 27);
        log.push(LogLevel::Warn, 2, 0.5, "строка\nс\tпереносом");
        assert!(log.get(1).unwrap().text.contains("строка с переносом"));
        let long_cyr = "Ёжик".repeat(200);
        log.push(LogLevel::Error, 3, 1.0, &long_cyr);
        let stored = &log.get(2).unwrap().text;
        assert_eq!(stored.chars().count(), CONSOLE_TEXT_LIMIT);
        assert!(stored
            .chars()
            .all(|ch| ch == 'Ё' || ch == 'ж' || ch == 'и' || ch == 'к'));
        log.scroll_by(2, 3);
        assert_eq!(log.scroll, 2);
        log.clear();
        assert!(log.is_empty());
        assert_eq!(log.scroll, 0);
    }

    #[test]
    fn content_browser_without_folder_reports_russian_warning() {
        let mut browser = ContentBrowser::new();
        assert!(browser
            .items
            .iter()
            .any(|item| item.name == "Шахматная текстура"));
        let warning = browser.refresh(None, Lang::Ru).unwrap();
        assert!(warning.contains("папка ресурсов не задана"));
        let warning_en = browser.refresh(None, Lang::En).unwrap();
        assert!(warning_en.contains("built-in assets only"));
    }

    #[test]
    fn history_graph_edits_undo_redo_and_invalid_edits_are_not_recorded() {
        let mut model = model();
        let baseline = model.project_ogon_string().unwrap();
        assert_eq!(model.history_undo_depth(), 0);
        assert!(!model.history_can_undo());
        assert!(!model.history_can_redo());

        let added = model.add_node(NodeKind::Gain).unwrap();
        assert!(model.graph.node(added).is_ok());
        let after_add = model.project_ogon_string().unwrap();
        assert_ne!(after_add, baseline);
        assert_eq!(model.history_undo_depth(), 1);
        assert!(model.history_can_undo());
        let add_meta = model.history().next_undo_meta().unwrap();
        assert_eq!(add_meta.kind, "graph.add_node");
        assert_eq!(add_meta.id.get(), 1);

        let speed = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::ConstantFloat)
            .map(|(id, _)| *id)
            .unwrap();
        let before_bad = model.project_ogon_string().unwrap();
        assert!(model
            .set_node_param(speed, "value", ParamValue::Number(99.0))
            .is_err());
        assert!(model
            .set_node_param(speed, "missing", ParamValue::Number(1.0))
            .is_err());
        assert_eq!(model.history_undo_depth(), 1);
        assert_eq!(model.project_ogon_string().unwrap(), before_bad);

        model
            .set_node_param(speed, "value", ParamValue::Number(0.25))
            .unwrap();
        let after_param = model.project_ogon_string().unwrap();
        assert_eq!(model.history_undo_depth(), 2);

        let undone = model.undo().unwrap();
        assert_eq!(undone.kind, "graph.set_param");
        assert_eq!(model.project_ogon_string().unwrap(), after_add);
        let undone = model.undo().unwrap();
        assert_eq!(undone.id.get(), 1);
        assert_eq!(model.project_ogon_string().unwrap(), baseline);
        assert_eq!(model.history_undo_depth(), 0);
        assert_eq!(model.history_redo_depth(), 2);
        assert_eq!(model.undo().unwrap_err(), HistoryError::NothingToUndo);
        assert_eq!(model.project_ogon_string().unwrap(), baseline);

        model.redo().unwrap();
        assert_eq!(model.project_ogon_string().unwrap(), after_add);
        let redone = model.redo().unwrap();
        assert_eq!(redone.id.get(), 2);
        assert_eq!(model.project_ogon_string().unwrap(), after_param);
        assert_eq!(model.redo().unwrap_err(), HistoryError::NothingToRedo);

        // A new edit after undo invalidates the redo stack deterministically.
        model.undo().unwrap();
        let meta = model.add_node(NodeKind::CheckerTexture).unwrap();
        assert!(model.graph.node(meta).is_ok());
        assert_eq!(model.history_redo_depth(), 0);
        assert!(!model.history_can_redo());
        assert!(model.console.entries().any(|entry| {
            entry.text.contains("отменено действие") || entry.text.contains("повторено действие")
        }));

        // Delete/reset/layout edits undo and redo atomically too.
        let mut fresh = EditorModel::new(temp_path("fresh_history"), None);
        let fresh_baseline = fresh.project_ogon_string().unwrap();
        let extra = fresh.add_node(NodeKind::NoiseTexture).unwrap();
        fresh.graph.select_only_node(extra).unwrap();
        assert_eq!(fresh.delete_selection(), 1);
        assert!(fresh.graph.node(extra).is_err());
        fresh.undo().unwrap();
        assert!(fresh.graph.node(extra).is_ok());
        fresh.undo().unwrap();
        assert_eq!(fresh.project_ogon_string().unwrap(), fresh_baseline);
        let positions: Vec<[f32; 2]> = fresh.graph.nodes().map(|node| node.position()).collect();
        fresh.auto_layout();
        let laid_out: Vec<[f32; 2]> = fresh.graph.nodes().map(|node| node.position()).collect();
        assert_ne!(positions, laid_out);
        fresh.undo().unwrap();
        let restored: Vec<[f32; 2]> = fresh.graph.nodes().map(|node| node.position()).collect();
        assert_eq!(restored, positions);
        // Reset params is undoable.
        let node = fresh
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::ConstantFloat)
            .map(|(id, _)| *id)
            .unwrap();
        fresh
            .set_node_param(node, "value", ParamValue::Number(0.3))
            .unwrap();
        fresh.reset_node_params(node);
        assert!((fresh.viewport.applied.speed - 1.0).abs() < 1e-9);
        fresh.undo().unwrap();
        assert!((fresh.viewport.applied.speed - 0.3).abs() < 1e-9);
        fresh.undo().unwrap();
        assert!((fresh.viewport.applied.speed - 0.7).abs() < 1e-9);
    }

    #[test]
    fn history_location_scene_edits_undo_redo_and_reject_invalid_values() {
        let mut model = model();
        let baseline_scene = model.location.scene.clone().unwrap();
        let baseline_ogon = baseline_scene.to_ogon_string().unwrap();
        let initial_preset = model.location.preset;
        let initial_seed = model.location.seed;

        model.location_adjust_selected(LocationParamField::Scale, 1.25);
        assert_eq!(model.history_undo_depth(), 1);
        assert!((model.location.selected_object().unwrap().params.scale - 1.25).abs() < 1e-6);
        let after_adjust = model.location.scene.clone().unwrap();
        model.undo().unwrap();
        assert_eq!(model.location.scene.as_ref().unwrap(), &baseline_scene);
        assert_eq!(
            model.location.scene().unwrap().to_ogon_string().unwrap(),
            baseline_ogon
        );
        model.redo().unwrap();
        assert_eq!(model.location.scene.as_ref().unwrap(), &after_adjust);

        let depth = model.history_undo_depth();
        model.location_adjust_selected(LocationParamField::Scale, 2000.0);
        model.location_adjust_selected(LocationParamField::Moss, f32::NAN);
        assert_eq!(model.history_undo_depth(), depth);
        assert_eq!(model.location.scene.as_ref().unwrap(), &after_adjust);

        model.location_cycle_preset();
        assert_ne!(model.location.preset, initial_preset);
        assert_eq!(model.history_undo_depth(), depth + 1);
        model.undo().unwrap();
        assert_eq!(model.location.preset, initial_preset);
        assert_eq!(model.location.scene.as_ref().unwrap(), &after_adjust);

        model.location_nudge_seed(7);
        assert_ne!(model.location.seed, initial_seed);
        model.undo().unwrap();
        assert_eq!(model.location.seed, initial_seed);
        assert_eq!(model.location.scene.as_ref().unwrap(), &after_adjust);

        model.location_generate();
        assert_eq!(model.history_undo_depth(), depth + 1);
        model.undo().unwrap();
        assert_eq!(model.location.scene.as_ref().unwrap(), &after_adjust);
    }

    #[test]
    fn history_mesh_and_material_content_edits_undo_redo() {
        let mut model = model();
        let before_mesh = model.viewport.mesh_shape;
        let before_texture = model.viewport.texture_preview;
        let sphere = model
            .content
            .items
            .iter()
            .position(|item| item.builtin == Some(BuiltinAsset::SphereMesh))
            .unwrap();
        model.select_content(Some(sphere));
        let outcome = model.apply_selected_content();
        assert!(outcome.applied);
        assert_eq!(model.viewport.mesh_shape, MeshShape::Sphere);
        assert_eq!(model.history_undo_depth(), 1);
        model.undo().unwrap();
        assert_eq!(model.viewport.mesh_shape, before_mesh);
        model.redo().unwrap();
        assert_eq!(model.viewport.mesh_shape, MeshShape::Sphere);

        let noise = model
            .content
            .items
            .iter()
            .position(|item| item.builtin == Some(BuiltinAsset::NoiseTexture))
            .unwrap();
        model.select_content(Some(noise));
        assert!(model.apply_selected_content().applied);
        assert_eq!(model.viewport.texture_preview, TexturePreview::Noise);
        model.undo().unwrap();
        assert_eq!(model.viewport.texture_preview, before_texture);

        let material = model
            .content
            .items
            .iter()
            .position(|item| item.builtin == Some(BuiltinAsset::Material))
            .unwrap();
        model.select_content(Some(material));
        assert!(model.apply_selected_content().applied);
        assert_eq!(model.viewport.texture_preview, TexturePreview::Graph);
        assert_eq!(model.history_undo_depth(), 2);
        model.undo().unwrap();
        assert_eq!(model.viewport.texture_preview, before_texture);
    }

    #[test]
    fn history_rigging_joint_weights_undo_redo_and_validation() {
        let mut model = model();
        let initial_joints = model.rigging.skeleton.len();
        let joint = Joint::new(
            "arm".to_string(),
            Some(0),
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        let index = model.rigging_add_joint(joint).unwrap();
        assert_eq!(index, initial_joints);
        assert_eq!(model.rigging.skeleton.len(), initial_joints + 1);
        assert_eq!(model.history_undo_depth(), 1);

        let invalid = Joint::new(
            "bad".to_string(),
            Some(999),
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        assert!(model.rigging_add_joint(invalid).is_err());
        assert_eq!(model.history_undo_depth(), 1);

        let weight = Weight {
            joint: 0,
            value: 1.0,
        };
        model
            .rigging_assign_weights(0, vec![weight], false)
            .unwrap();
        assert_eq!(model.rigging.preview_count(), 1);
        assert_eq!(model.history_undo_depth(), 2);

        let too_many = vec![weight; model.rigging.max_influences + 1];
        assert!(model.rigging_assign_weights(1, too_many, true).is_err());
        assert_eq!(model.history_undo_depth(), 2);
        assert_eq!(model.rigging.preview_count(), 1);
        assert!(!model.rigging_normalize_weights().unwrap());
        assert_eq!(model.history_undo_depth(), 2);

        model.undo().unwrap();
        assert_eq!(model.rigging.preview_count(), 0);
        model.undo().unwrap();
        assert_eq!(model.rigging.skeleton.len(), initial_joints);
        model.redo().unwrap();
        assert_eq!(model.rigging.skeleton.len(), initial_joints + 1);
        model.rigging_select_joint(Some(1)).unwrap();
        assert_eq!(model.rigging.selected_joint, Some(1));
        assert!(model.rigging_select_joint(Some(99)).is_err());
    }

    #[test]
    fn history_batch_groups_real_editor_edits_atomically() {
        let mut model = model();
        let baseline_graph = model.project_ogon_string().unwrap();
        let baseline_scale = model.location.selected_object().unwrap().params.scale;
        let baseline_mesh = model.viewport.mesh_shape;

        model.begin_history_batch("правка сцены").unwrap();
        assert_eq!(model.history_batch_depth(), 1);
        let added = model.add_node(NodeKind::Gain).unwrap();
        model.location_adjust_selected(LocationParamField::Scale, 1.5);
        let sphere = model
            .content
            .items
            .iter()
            .position(|item| item.builtin == Some(BuiltinAsset::SphereMesh))
            .unwrap();
        model.select_content(Some(sphere));
        assert!(model.apply_selected_content().applied);
        assert_eq!(model.history_undo_depth(), 0);
        let committed = model.end_history_batch().unwrap();
        let CommandOutcome::Recorded(meta) = committed else {
            panic!("expected committed batch");
        };
        assert_eq!(meta.kind, "batch");
        assert_eq!(meta.label, "правка сцены");
        assert_eq!(meta.operations, 3);
        assert_eq!(model.history_undo_depth(), 1);
        assert_eq!(model.history_batch_depth(), 0);
        assert!(model.graph.node(added).is_ok());
        assert!((model.location.selected_object().unwrap().params.scale - 1.5).abs() < 1e-6);
        assert_eq!(model.viewport.mesh_shape, MeshShape::Sphere);

        model.undo().unwrap();
        assert_eq!(model.project_ogon_string().unwrap(), baseline_graph);
        assert_eq!(model.viewport.mesh_shape, baseline_mesh);
        assert!(
            (model.location.selected_object().unwrap().params.scale - baseline_scale).abs() < 1e-6
        );
        assert!(model.graph.node(added).is_err());
        model.redo().unwrap();
        assert!(model.graph.node(added).is_ok());
        assert_eq!(model.viewport.mesh_shape, MeshShape::Sphere);

        // Nested groups accumulate into one atomic entry.
        let depth_before = model.history_undo_depth();
        let graph_before = model.project_ogon_string().unwrap();
        model.begin_history_batch("внешняя").unwrap();
        model.begin_history_batch("вложенная").unwrap();
        let nested = model.add_node(NodeKind::CheckerTexture).unwrap();
        let inner = model.end_history_batch().unwrap();
        assert!(matches!(
            inner,
            CommandOutcome::Grouped {
                pending_ops: 1,
                depth: 1
            }
        ));
        model.location_nudge_seed(3);
        assert!(matches!(
            model.end_history_batch().unwrap(),
            CommandOutcome::Recorded(_)
        ));
        assert_eq!(model.history_undo_depth(), depth_before + 1);
        assert!(matches!(
            model.end_history_batch().unwrap_err(),
            HistoryError::NoOpenBatch
        ));
        model.undo().unwrap();
        assert_eq!(model.project_ogon_string().unwrap(), graph_before);
        assert!(model.graph.node(nested).is_err());
    }

    #[test]
    fn history_empty_and_cancelled_batches_validate_state_and_limits() {
        let mut model = model();
        let baseline_graph = model.project_ogon_string().unwrap();
        let baseline_scale = model.location.selected_object().unwrap().params.scale;
        model.begin_history_batch("пусто").unwrap();
        assert_eq!(
            model.end_history_batch().unwrap_err(),
            HistoryError::EmptyBatch
        );
        assert_eq!(model.history_undo_depth(), 0);
        assert!(model.begin_history_batch(" ").is_err());

        model.begin_history_batch("отмена").unwrap();
        model.add_node(NodeKind::Gain).unwrap();
        model.location_adjust_selected(LocationParamField::Scale, 1.75);
        assert_ne!(model.project_ogon_string().unwrap(), baseline_graph);
        model.cancel_history_batch().unwrap();
        assert_eq!(model.project_ogon_string().unwrap(), baseline_graph);
        assert!(
            (model.location.selected_object().unwrap().params.scale - baseline_scale).abs() < 1e-6
        );
        assert_eq!(model.history_undo_depth(), 0);
        assert_eq!(model.history_batch_depth(), 0);

        // Bounded model history evicts oldest entries deterministically.
        let mut bounded = EditorModel::new(temp_path("bounded_history"), None);
        bounded.history = CommandHistory::with_limit(2).unwrap();
        for builtin in [
            BuiltinAsset::SphereMesh,
            BuiltinAsset::QuadMesh,
            BuiltinAsset::CubeMesh,
        ] {
            let index = bounded
                .content
                .items
                .iter()
                .position(|item| item.builtin == Some(builtin))
                .unwrap();
            bounded.select_content(Some(index));
            assert!(bounded.apply_selected_content().applied);
        }
        assert_eq!(bounded.history_undo_depth(), 2);
        bounded.undo().unwrap();
        assert_eq!(bounded.viewport.mesh_shape, MeshShape::Quad);
        bounded.undo().unwrap();
        assert_eq!(bounded.viewport.mesh_shape, MeshShape::Sphere);
        assert_eq!(bounded.undo().unwrap_err(), HistoryError::NothingToUndo);
    }

    #[test]
    fn history_shortcuts_ctrl_z_ctrl_y_ctrl_shift_z_and_project_lifecycle() {
        let mut model = model();
        let baseline = model.project_ogon_string().unwrap();
        let _ = model.add_node(NodeKind::Gain).unwrap();
        let after_add = model.project_ogon_string().unwrap();
        let ctrl_z = snapshot_with([
            InputEvent::Key {
                code: KEY_CTRL_LEFT,
                state: ButtonState::Pressed,
            },
            InputEvent::Key {
                code: KEY_Z,
                state: ButtonState::Pressed,
            },
        ]);
        model.handle_shortcuts(&ctrl_z);
        assert_eq!(model.project_ogon_string().unwrap(), baseline);
        let ctrl_y = snapshot_with([
            InputEvent::Key {
                code: KEY_CTRL_LEFT,
                state: ButtonState::Pressed,
            },
            InputEvent::Key {
                code: KEY_Y,
                state: ButtonState::Pressed,
            },
        ]);
        model.handle_shortcuts(&ctrl_y);
        assert_eq!(model.project_ogon_string().unwrap(), after_add);
        model.handle_shortcuts(&ctrl_z);
        assert_eq!(model.project_ogon_string().unwrap(), baseline);
        let ctrl_shift_z = snapshot_with([
            InputEvent::Key {
                code: KEY_CTRL_LEFT,
                state: ButtonState::Pressed,
            },
            InputEvent::Key {
                code: KEY_SHIFT_LEFT,
                state: ButtonState::Pressed,
            },
            InputEvent::Key {
                code: KEY_Z,
                state: ButtonState::Pressed,
            },
        ]);
        model.handle_shortcuts(&ctrl_shift_z);
        assert_eq!(model.project_ogon_string().unwrap(), after_add);

        model.new_project();
        assert_eq!(model.history_undo_depth(), 0);
        assert_eq!(model.history_redo_depth(), 0);
        assert!(!model.history_can_undo());
        assert!(!model.history_can_redo());
        assert!(!model.history().can_undo());
        assert!(!model.history().can_redo());
        assert_eq!(model.undo().unwrap_err(), HistoryError::NothingToUndo);
        assert_eq!(model.redo().unwrap_err(), HistoryError::NothingToRedo);
        assert_eq!(
            model.history().max_entries(),
            crate::command_history::MAX_HISTORY_ENTRIES
        );
        assert!(model
            .console
            .entries()
            .any(|entry| entry.text.contains("нечего отменить")));

        let path = temp_path("history_clear");
        let mut project = EditorModel::new(path.clone(), None);
        let _ = project.add_node(NodeKind::Gain).unwrap();
        project.save_to_path(&path).unwrap();
        project.load_from_path(&path).unwrap();
        assert_eq!(project.history_undo_depth(), 0);
        assert_eq!(project.history_redo_depth(), 0);
        assert!(project.undo().is_err());
        let _ = fs::remove_file(&path);

        // Failed reset of missing node metadata neither mutates state nor history.
        let mut model = EditorModel::new(temp_path("missing_reset_history"), None);
        let depth = model.history_undo_depth();
        model.reset_node_params(EditorNodeId::new(999_999));
        assert_eq!(model.history_undo_depth(), depth);
    }

    #[test]
    fn rigging_ui_actions_validate_and_undo_atomically() {
        let mut model = model();
        assert_eq!(model.rigging.skeleton.len(), 1);
        let index = model.rigging_add_child_joint().unwrap();
        assert_eq!(index, 1);
        assert_eq!(model.rigging.skeleton.joint(1).unwrap().parent, Some(0));
        assert_eq!(model.history_undo_depth(), 1);
        assert_eq!(model.rigging.last_message, "добавлен сустав #1");
        let after_child = model.rigging.clone();

        assert!(model.rigging_toggle_selected_limits().unwrap());
        assert!(model.rigging.skeleton.joint(0).unwrap().limits_enabled());
        assert_eq!(model.history_undo_depth(), 2);
        assert!(model.rigging_toggle_selected_limits().unwrap());
        assert!(!model.rigging.skeleton.joint(0).unwrap().limits_enabled());
        assert_eq!(model.history_undo_depth(), 3);
        model.undo().unwrap();
        assert!(model.rigging.skeleton.joint(0).unwrap().limits_enabled());
        model.redo().unwrap();
        assert!(!model.rigging.skeleton.joint(0).unwrap().limits_enabled());

        model.rigging_select_joint(Some(1)).unwrap();
        assert_eq!(model.rigging.selected_joint, Some(1));
        assert!(model.rigging_paint_weight(0, 1, 0.25).unwrap());
        assert_eq!(model.history_undo_depth(), 4);
        let weights = model.rigging.weights.get(0).unwrap();
        let sum: f32 = weights.influences().iter().map(|entry| entry.value).sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(weights
            .influences()
            .iter()
            .any(|entry| entry.joint == 1 && (entry.value - 0.25).abs() < 1e-5));
        assert!(!model.rigging_paint_weight(0, 1, 0.25).unwrap());
        assert_eq!(model.history_undo_depth(), 4);
        assert!(model.rigging_paint_weight(0, 1, 0.0).is_err());
        assert!(model.rigging_paint_weight(0, 99, 0.5).is_err());
        assert!(model.rigging_paint_weight(0, 1, f32::NAN).is_err());
        assert_eq!(model.history_undo_depth(), 4);

        assert!(model.rigging_set_max_influences(2).unwrap());
        assert_eq!(model.rigging.max_influences, 2);
        assert_eq!(model.history_undo_depth(), 5);
        assert!(!model.rigging_set_max_influences(2).unwrap());
        assert_eq!(model.history_undo_depth(), 5);
        assert!(model.rigging_set_max_influences(0).is_err());
        assert!(model
            .rigging_set_max_influences(crate::rigging::MAX_INFLUENCES + 1)
            .is_err());
        assert_eq!(model.rigging.max_influences, 2);
        model.undo().unwrap();
        assert_eq!(model.rigging.max_influences, crate::rigging::MAX_INFLUENCES);

        model.rigging_select_vertex(32).unwrap();
        assert_eq!(model.rigging.vertex, 32);
        assert!(model
            .rigging_select_vertex(crate::rigging::MAX_WEIGHTED_VERTICES)
            .is_err());
        assert_eq!(model.rigging.vertex, 32);

        model.rigging_validate().unwrap();
        assert!(model.rigging.last_ok);
        assert!(model.rigging.last_message.contains("риггинг проверен"));
        model.rigging_select_joint(None).unwrap();
        assert!(matches!(
            model.rigging_toggle_selected_limits(),
            Err(RigError::InvalidValue {
                context: "selected_joint"
            })
        ));
        model.rigging.skeleton.joint_mut(0).unwrap().limits = {
            let mut limits = threetone::skeleton::JointLimits::default();
            limits.enabled = true;
            limits.min_euler = [10.0, 0.0, 0.0];
            limits.max_euler = [-10.0, 0.0, 0.0];
            limits
        };
        assert!(model.rigging_validate().is_err());
        assert!(!model.rigging.last_ok);
        assert!(model.rigging.last_message.contains("ошибка риггинга"));
        model.undo().unwrap();
        model.undo().unwrap();
        model.undo().unwrap();
        model.undo().unwrap();
        assert_eq!(model.rigging.preview_count(), 0);
        assert_eq!(model.history_undo_depth(), 0);
        assert_eq!(model.history_redo_depth(), 5);
        model.redo().unwrap();
        assert_eq!(model.rigging, after_child);
    }

    #[test]
    fn rigging_chain_and_auto_weights_batches_are_atomic() {
        let mut model = model();
        let baseline = model.rigging.clone();
        let added = model.rigging_add_chain_batch().unwrap();
        assert_eq!(added, 3);
        assert_eq!(model.rigging.skeleton.len(), 4);
        assert_eq!(model.rigging.selected_joint, Some(3));
        assert_eq!(model.history_undo_depth(), 1);
        assert_eq!(model.history_batch_depth(), 0);
        let meta = model.history().next_undo_meta().unwrap();
        assert_eq!(meta.kind, "batch");
        assert_eq!(meta.label, "цепочка суставов");
        assert_eq!(meta.operations, 3);
        model.undo().unwrap();
        assert_eq!(model.rigging, baseline);
        model.redo().unwrap();
        assert_eq!(model.rigging.skeleton.len(), 4);

        let mut auto = EditorModel::new(temp_path("auto_weights"), None);
        assert_eq!(auto.rigging_auto_weights_batch().unwrap(), 16);
        assert_eq!(auto.rigging.preview_count(), 16);
        assert_eq!(auto.history_undo_depth(), 1);
        assert_eq!(auto.history().next_undo_meta().unwrap().label, "авто-веса");
        assert_eq!(auto.rigging_auto_weights_batch().unwrap(), 0);
        assert_eq!(auto.history_undo_depth(), 1);
        auto.undo().unwrap();
        assert_eq!(auto.rigging.preview_count(), 0);
        assert_eq!(auto.history_undo_depth(), 0);
        auto.redo().unwrap();
        assert_eq!(auto.rigging.preview_count(), 16);

        // A failing chain inside a batch is rolled back completely.
        let mut near_limit = EditorModel::new(temp_path("near_limit_rig"), None);
        while near_limit.rigging.skeleton.len() < crate::rigging::MAX_JOINTS - 1 {
            let index = near_limit.rigging.skeleton.len();
            let parent = index.checked_sub(1);
            near_limit
                .rigging
                .skeleton
                .add_joint(
                    Joint::new(
                        format!("filler_{index}"),
                        parent,
                        [0.0, 0.1, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        let before_failure = near_limit.rigging.clone();
        let depth_before = near_limit.history_undo_depth();
        let error = near_limit.rigging_add_chain_batch().unwrap_err();
        assert!(matches!(error, RigError::LimitExceeded { .. }));
        assert_eq!(
            near_limit.rigging.skeleton.len(),
            crate::rigging::MAX_JOINTS - 1
        );
        assert_eq!(near_limit.rigging, before_failure);
        assert_eq!(near_limit.history_undo_depth(), depth_before);
        assert_eq!(near_limit.history_batch_depth(), 0);

        // Esc cancels an open batch instead of quitting.
        let mut manual = EditorModel::new(temp_path("manual_rig_batch"), None);
        let before_batch = manual.rigging.clone();
        manual.begin_history_batch("ручная группа").unwrap();
        manual.rigging_add_child_joint().unwrap();
        assert_eq!(manual.history_batch_depth(), 1);
        let escape = snapshot_with([InputEvent::Key {
            code: KEY_ESCAPE,
            state: ButtonState::Pressed,
        }]);
        manual.handle_shortcuts(&escape);
        assert!(!manual.quit);
        assert_eq!(manual.history_batch_depth(), 0);
        assert_eq!(manual.rigging, before_batch);
        assert_eq!(manual.history_undo_depth(), 0);
        assert!(manual
            .console
            .entries()
            .any(|entry| entry.text.contains("группа изменений отменена")));
    }

    #[test]
    fn rigging_preview_synthetic_native_and_error_paths() {
        let mut model = model();
        assert!(model.rigging_preview().is_none());
        model.rigging_preview_build().unwrap();
        let first = model.rigging_preview().unwrap().clone();
        assert_eq!(first.base_vertices(), 40);
        assert_eq!(first.triangle_count(), 64);
        assert!(first.max_displacement() > 0.01);
        assert!(model.rigging.last_ok);
        assert!(model.rigging.last_message.contains("превью скиннинга"));
        model.rigging_preview_build().unwrap();
        assert_eq!(
            model.rigging_preview().unwrap().checksum(),
            first.checksum()
        );

        model.rigging_add_child_joint().unwrap();
        assert!(model.rigging_preview().is_none());
        model.rigging_preview_build().unwrap();
        let preview = model.rigging_preview().unwrap().clone();
        assert_eq!(preview.skeleton().len(), 2);
        assert!(preview.max_displacement() > 0.01);

        // Failed native load keeps source and preview unchanged.
        let source_before = model.rigging.preview_source.clone();
        let checksum_before = preview.checksum();
        let missing = temp_path("missing_rig_native");
        let error = model.rigging_load_native_preview(&missing).unwrap_err();
        assert!(matches!(error, RigPreviewError::Io(_)));
        assert_eq!(model.rigging.preview_source, source_before);
        assert_eq!(model.rigging_preview().unwrap().checksum(), checksum_before);
        assert!(!model.rigging.last_ok);
        assert!(model.rigging.last_message.contains("ошибка превью"));

        let corrupt = temp_path("corrupt_rig_native");
        fs::write(&corrupt, "{not json").unwrap();
        let error = model.rigging_load_native_preview(&corrupt).unwrap_err();
        assert!(matches!(error, RigPreviewError::Parse(_)));
        assert_eq!(model.rigging.preview_source, source_before);
        let _ = fs::remove_file(&corrupt);

        // Build a small real native asset and load it through the model.
        let mesh = threetone::assets::MeshAsset::new(
            vec![
                threetone::assets::Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                threetone::assets::Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
                threetone::assets::Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
            ],
            vec![0, 1, 2],
        )
        .unwrap();
        let skeleton = threetone::skeleton::SkeletonAsset::from_rest_pose(vec![
            threetone::skeleton::RestJoint {
                name: "root".to_string(),
                parent: None,
                rest_local: threetone::ga::Motor::translation(0.0, 0.0, 0.0).unwrap(),
                deform: true,
                socket: false,
                limits: threetone::skeleton::JointLimits::default(),
            },
        ])
        .unwrap();
        let weights = vec![threetone::skinning::SkinWeights::rigid(0); mesh.vertices.len()];
        let mut asset =
            threetone::native_asset::NativeAsset::new("rig_model", "rig model").unwrap();
        asset.mesh = Some(threetone::native_asset::NativeMesh::from_mesh(&mesh, "mesh").unwrap());
        asset.skeleton = Some(
            threetone::native_asset::NativeSkeleton::from_skeleton(&skeleton, "skeleton").unwrap(),
        );
        asset.skin = Some(
            threetone::native_asset::NativeSkin::new(
                "skin",
                "mesh",
                "skeleton",
                threetone::native_asset::NativeSkinningMode::Lbs,
                weights,
            )
            .unwrap(),
        );
        let native_path = temp_path("rig_model_native");
        fs::write(&native_path, asset.to_json_str().unwrap()).unwrap();
        model.rigging_select_joint(Some(0)).unwrap();
        model.rigging_load_native_preview(&native_path).unwrap();
        let loaded = model.rigging_preview().unwrap().clone();
        assert_eq!(loaded.base_vertices(), 3);
        assert_eq!(loaded.triangle_count(), 1);
        assert_eq!(loaded.weighted_vertices(), 3);
        assert!(loaded.source_label().contains("rig model"));
        assert!(matches!(
            model.rigging.preview_source,
            RigPreviewSource::Native(_)
        ));
        assert!(model.rigging.last_ok);
        model.rigging_use_synthetic_preview().unwrap();
        assert!(matches!(
            model.rigging.preview_source,
            RigPreviewSource::Synthetic
        ));
        assert_eq!(model.rigging_preview().unwrap().base_vertices(), 40);
        let _ = fs::remove_file(&native_path);

        // Empty skeleton errors are typed and clear a stale preview build.
        model.rigging.skeleton = crate::rigging::Skeleton::new();
        let error = model.rigging_preview_build().unwrap_err();
        assert!(matches!(error, RigPreviewError::Skeleton(_)));
        assert!(model.rigging_preview().is_none());
        assert!(!model.rigging.last_ok);
        let _ = fs::remove_file(&missing);
    }

    fn synthetic_object(
        id: &str,
        position: [f32; 3],
        scale: f32,
    ) -> threetone::native_scene::NativeObject {
        use threetone::environment_kit::KitParams;
        threetone::native_scene::NativeObject {
            id: id.to_string(),
            module: KitModuleId::ArdenCrate,
            material: None,
            transform: Motor::translation(position[0], position[1], position[2]).unwrap(),
            layer: SceneLayer::Props,
            collider: None,
            params: KitParams {
                seed: 7,
                scale,
                variant: 0,
                moss: 0.0,
                glow: 1.0,
            },
        }
    }

    fn synthetic_scene(
        objects: Vec<threetone::native_scene::NativeObject>,
    ) -> threetone::native_scene::NativeScene {
        let scene = threetone::native_scene::NativeScene {
            name: "Synthetic yard".to_string(),
            seed: 1,
            materials: Vec::new(),
            objects,
            lights: Vec::new(),
            particles: Vec::new(),
            terrain: None,
            sky: None,
            lighting: None,
            waters: Vec::new(),
            dynamics: Vec::new(),
        };
        assert!(scene.validate().is_ok());
        scene
    }

    fn viewport_rect_for_tests() -> Rect {
        Rect::new(Vec2::new(0.0, 0.0), Vec2::new(900.0, 650.0)).unwrap()
    }

    fn straight_camera(model: &mut EditorModel, distance: f32) {
        model.viewport.yaw = 0.0;
        model.viewport.pitch = 0.0;
        model.viewport.distance = distance;
        model.viewport.target = [0.0, 0.0, 0.0];
    }

    fn install_synthetic_scene(
        model: &mut EditorModel,
        scene: threetone::native_scene::NativeScene,
    ) {
        model.location.scene = Some(scene);
        model.location.selected = 0;
        model.location.revision = model.location.revision.wrapping_add(1).max(1);
        model.hovered_object = None;
        model.hover_query = None;
    }

    #[test]
    fn viewport_picking_selects_nearest_and_syncs_outliner_inspector() {
        let mut model = model();
        install_synthetic_scene(
            &mut model,
            synthetic_scene(vec![
                synthetic_object("near_crate", [0.0, 0.0, 2.0], 1.0),
                synthetic_object("far_crate", [0.0, 0.0, -2.0], 1.0),
            ]),
        );
        straight_camera(&mut model, 10.0);
        let rect = viewport_rect_for_tests();
        let center = rect.center();
        assert_eq!(model.pick_object_at(rect, center), Some(0));
        assert!(model.viewport_pointer_press(rect, center));
        assert_eq!(model.selection, SceneSelection::LocationObject(0));
        assert_eq!(model.location.selected, 0);
        assert_eq!(model.selected_location_index(), Some(0));
        assert_eq!(model.hovered_object(), Some(0));
        let entries = model.outliner_entries(Lang::Ru);
        assert!(entries
            .iter()
            .any(|entry| { entry.kind == OutlinerEntryKind::LocationObject(0) && entry.selected }));
        let transform = model.selection_transform().unwrap();
        assert!((transform.position[2] - 2.0).abs() < 1.0e-4);
        let title = model.selection_title(Lang::Ru).unwrap();
        assert!(title.contains("near_crate"));

        // Repeated click on the same object does not log selection spam.
        let logs_before = model
            .console
            .entries()
            .filter(|entry| entry.text.contains("выбрано:"))
            .count();
        assert!(model.viewport_pointer_press(rect, center));
        let logs_after = model
            .console
            .entries()
            .filter(|entry| entry.text.contains("выбрано:"))
            .count();
        assert_eq!(logs_after, logs_before);

        // Empty viewport click clears selection and Outliner highlighting.
        let empty = Vec2::new(12.0, 12.0);
        assert!(model.pick_object_at(rect, empty).is_none());
        assert!(model.viewport_pointer_press(rect, empty));
        assert_eq!(model.selection, SceneSelection::None);
        assert_eq!(model.selected_location_index(), None);
        assert!(model
            .outliner_entries(Lang::Ru)
            .iter()
            .filter(|entry| matches!(entry.kind, OutlinerEntryKind::LocationObject(_)))
            .all(|entry| !entry.selected));

        // Hover updates without selecting or logging.
        let before_logs = model.console.len();
        model.update_viewport_hover(Some(rect), center);
        assert_eq!(model.hovered_object(), Some(0));
        assert_eq!(model.selection, SceneSelection::None);
        assert_eq!(model.console.len(), before_logs);
        model.update_viewport_hover(None, center);
        assert_eq!(model.hovered_object(), None);
        // Hidden objects are skipped by picking.
        assert!(model.toggle_outliner_visibility(0));
        assert_eq!(model.pick_object_at(rect, center), Some(1));
    }

    #[test]
    fn viewport_gizmo_move_drag_snap_commit_cancel_undo_redo() {
        let mut model = model();
        install_synthetic_scene(
            &mut model,
            synthetic_scene(vec![synthetic_object("crate", [0.0, 0.0, 0.0], 1.0)]),
        );
        straight_camera(&mut model, 6.0);
        assert!(model.select_scene_selection(SceneSelection::LocationObject(0)));
        let rect = viewport_rect_for_tests();
        model.set_viewport_tool(ViewportTool::Move);
        model.snap_enabled = true;
        let frame = model.selected_gizmo_frame(rect).unwrap();
        let tip = frame.axis_tips[GizmoAxis::X.index()];
        assert_eq!(
            crate::viewport::hit_test_gizmo(&frame, ViewportTool::Move, tip),
            Some(GizmoAxis::X)
        );
        let (screen_axis, _) = frame.axis_screen(GizmoAxis::X).unwrap();
        assert!(model.viewport_pointer_press(rect, tip));
        assert!(model.viewport_drag_active());
        assert_eq!(
            model.active_viewport_drag(),
            Some((ViewportTool::Move, GizmoAxis::X, 0))
        );
        let revision_before = model.location.revision;
        let depth_before = model.history_undo_depth();
        model.viewport_pointer_move(tip + screen_axis * 100.0, false);
        let live = model.selection_transform().unwrap().position;
        assert!(live[0] > 0.0, "live preview must move the object");
        assert_eq!(model.location.revision, revision_before);
        assert_eq!(model.history_undo_depth(), depth_before);
        model.viewport_pointer_move(tip + screen_axis * 140.0, true);
        assert_eq!(model.history_undo_depth(), depth_before);
        assert!(model.viewport_pointer_release(tip + screen_axis * 140.0, true));
        assert_eq!(model.history_undo_depth(), depth_before + 1);
        assert!(model.location.revision > revision_before);
        let moved = model.selection_transform().unwrap().position;
        assert!(moved[0] > 0.0);
        assert!((moved[0] / 0.25 - (moved[0] / 0.25).round()).abs() < 1.0e-4);
        assert!(moved[1].abs() < 1.0e-5 && moved[2].abs() < 1.0e-5);
        assert!(model
            .outliner_entries(Lang::Ru)
            .iter()
            .any(|entry| { entry.kind == OutlinerEntryKind::LocationObject(0) && entry.selected }));

        // Ctrl+Z restores the transform and Ctrl+Y re-applies it.
        let ctrl_z = snapshot_with([
            InputEvent::Key {
                code: KEY_CTRL_LEFT,
                state: ButtonState::Pressed,
            },
            InputEvent::Key {
                code: KEY_Z,
                state: ButtonState::Pressed,
            },
        ]);
        model.handle_shortcuts(&ctrl_z);
        assert_eq!(model.history_undo_depth(), depth_before);
        let undone = model.selection_transform().unwrap().position;
        assert!(undone[0].abs() < 1.0e-5);
        let ctrl_y = snapshot_with([
            InputEvent::Key {
                code: KEY_CTRL_LEFT,
                state: ButtonState::Pressed,
            },
            InputEvent::Key {
                code: KEY_Y,
                state: ButtonState::Pressed,
            },
        ]);
        model.handle_shortcuts(&ctrl_y);
        assert_eq!(model.history_undo_depth(), depth_before + 1);
        let redone = model.selection_transform().unwrap().position;
        assert!((redone[0] - moved[0]).abs() < 1.0e-4);
        assert_eq!(model.selected_location_index(), Some(0));

        // Escape cancels an active drag transactionally.
        let frame = model.selected_gizmo_frame(rect).unwrap();
        let tip = frame.axis_tips[GizmoAxis::X.index()];
        let (screen_axis, _) = frame.axis_screen(GizmoAxis::X).unwrap();
        let transform_before = model.location.scene().unwrap().objects[0].transform;
        let revision_before_cancel = model.location.revision;
        assert!(model.viewport_pointer_press(rect, tip));
        model.viewport_pointer_move(tip + screen_axis * 80.0, false);
        assert!(model
            .selection_transform()
            .unwrap()
            .position
            .iter()
            .zip(transform_before.apply_point([0.0, 0.0, 0.0]).unwrap())
            .any(|(left, right)| (*left - right).abs() > 1.0e-4));
        let escape = snapshot_with([InputEvent::Key {
            code: KEY_ESCAPE,
            state: ButtonState::Pressed,
        }]);
        model.handle_shortcuts(&escape);
        assert!(!model.quit);
        assert!(!model.viewport_drag_active());
        assert!(model.location.scene().unwrap().objects[0]
            .transform
            .approx_eq(&transform_before, 1.0e-6));
        assert_eq!(model.history_undo_depth(), depth_before + 1);
        assert_eq!(model.location.revision, revision_before_cancel);
        assert!(model.status.contains("отменена"));
    }

    #[test]
    fn viewport_gizmo_rotate_and_uniform_scale_snap_and_limits() {
        let mut model = model();
        install_synthetic_scene(
            &mut model,
            synthetic_scene(vec![synthetic_object("crate", [0.0, 0.0, 0.0], 1.0)]),
        );
        straight_camera(&mut model, 6.0);
        assert!(model.select_scene_selection(SceneSelection::LocationObject(0)));
        let rect = viewport_rect_for_tests();
        model.set_viewport_tool(ViewportTool::Rotate);
        model.snap_enabled = false;
        let frame = model.selected_gizmo_frame(rect).unwrap();
        let ring_point = frame.rings[GizmoAxis::Z.index()]
            .iter()
            .copied()
            .find(|point| {
                crate::viewport::hit_test_gizmo(&frame, ViewportTool::Rotate, *point)
                    == Some(GizmoAxis::Z)
            });
        let ring_point = ring_point.expect("Z rotation ring must be hittable");
        assert!(model.viewport_pointer_press(rect, ring_point));
        let offset = ring_point - frame.origin;
        let rotated_cursor = frame.origin + Vec2::new(offset.y, -offset.x);
        // Ctrl-hold snapping is independent of the Snap toggle.
        model.viewport_pointer_move(rotated_cursor, true);
        assert_eq!(model.history_undo_depth(), 0);
        assert!(model.viewport_pointer_release(rotated_cursor, true));
        assert_eq!(model.history_undo_depth(), 1);
        let rotated_x = model.location.scene().unwrap().objects[0]
            .transform
            .apply_point([1.0, 0.0, 0.0])
            .unwrap();
        let angle = rotated_x[1].atan2(rotated_x[0]).to_degrees();
        let snapped = (angle / 15.0).round() * 15.0;
        assert!(
            (angle - snapped).abs() < 0.05,
            "angle {angle} not 15deg-snapped"
        );
        assert!(angle.abs() > 15.0);
        model.undo().unwrap();
        assert!(model.location.scene().unwrap().objects[0]
            .transform
            .approx_eq(&Motor::identity(), 1.0e-5));

        model.set_viewport_tool(ViewportTool::Scale);
        model.snap_enabled = true;
        let depth_before_scale = model.history_undo_depth();
        let frame = model.selected_gizmo_frame(rect).unwrap();
        let tip = frame.axis_tips[GizmoAxis::X.index()];
        assert!(model.viewport_pointer_press(rect, tip));
        model.viewport_pointer_move(tip + Vec2::new(140.0, 0.0), false);
        // No history entry until release, even after multiple moves.
        model.viewport_pointer_move(tip + Vec2::new(150.0, 0.0), false);
        assert_eq!(model.history_undo_depth(), depth_before_scale);
        assert!(model.viewport_pointer_release(tip + Vec2::new(150.0, 0.0), false));
        assert_eq!(model.history_undo_depth(), depth_before_scale + 1);
        let object = model.location.scene().unwrap().objects[0].clone();
        assert!((object.params.scale - 2.9).abs() < 0.11);
        let residue = (object.params.scale / 0.05 - (object.params.scale / 0.05).round()).abs();
        assert!(
            residue < 1.0e-3,
            "scale {} not snapped",
            object.params.scale
        );
        assert!(object.transform.approx_eq(&Motor::identity(), 1.0e-5));
        model.undo().unwrap();
        assert!((model.location.scene().unwrap().objects[0].params.scale - 1.0).abs() < 1.0e-6);
        assert!(model.history_redo_depth() >= 1);
    }

    #[test]
    fn object_transform_fields_validate_sync_and_undo_redo() {
        let mut model = model();
        install_synthetic_scene(
            &mut model,
            synthetic_scene(vec![synthetic_object("crate", [0.0, 0.0, 0.0], 1.0)]),
        );
        assert!(model.select_scene_selection(SceneSelection::LocationObject(0)));
        model.set_selected_object_position(0, 1.5).unwrap();
        assert!((model.selection_transform().unwrap().position[0] - 1.5).abs() < 1.0e-4);
        assert_eq!(model.history_undo_depth(), 1);
        model.nudge_selected_object_position(1, 0.25).unwrap();
        assert!((model.selection_transform().unwrap().position[1] - 0.25).abs() < 1.0e-4);
        model
            .set_selected_object_rotation_component(0, 30.0)
            .unwrap();
        let rotation = model.selection_transform().unwrap().rotation_deg;
        assert!((rotation[0] - 30.0).abs() < 0.2, "rotation {rotation:?}");
        model.nudge_selected_object_rotation(1, 15.0).unwrap();
        let rotation = model.selection_transform().unwrap().rotation_deg;
        assert!((rotation[1] - 15.0).abs() < 0.2, "rotation {rotation:?}");
        model.set_selected_object_scale(1.5).unwrap();
        let transform = model.selection_transform().unwrap();
        assert!((transform.scale[0] - 1.5).abs() < 1.0e-4);
        assert!((transform.scale[1] - 1.5).abs() < 1.0e-4);
        assert!((transform.scale[2] - 1.5).abs() < 1.0e-4);
        model.nudge_selected_object_scale(0.05).unwrap();
        assert!((model.selection_transform().unwrap().scale[0] - 1.55).abs() < 1.0e-4);
        let depth = model.history_undo_depth();
        let revision = model.location.revision;
        let before = model.location.scene().unwrap().clone();
        for error in [
            model.set_selected_object_scale(f32::NAN),
            model.set_selected_object_scale(f32::INFINITY),
            model.set_selected_object_scale(2000.0),
            model.set_selected_object_position(0, f32::NAN),
            model.set_selected_object_rotation_component(1, f32::INFINITY),
        ] {
            let message = error.expect_err("invalid transform value must be rejected");
            assert!(
                message.contains("Масштаб")
                    || message.contains("масштаб")
                    || message.contains("конечным")
                    || message.contains("значение"),
                "unexpected error: {message}"
            );
        }
        assert_eq!(model.location.revision, revision);
        assert_eq!(model.history_undo_depth(), depth);
        assert_eq!(model.location.scene().unwrap(), &before);
        // Nudge clamps to the schema scale range instead of exceeding it.
        model.set_selected_object_scale(999.5).unwrap();
        model.nudge_selected_object_scale(1.0).unwrap();
        assert!((model.selection_transform().unwrap().scale[0] - 1000.0).abs() < 1.0e-4);
        model.set_selected_object_scale(0.02).unwrap();
        model.nudge_selected_object_scale(-1.0).unwrap();
        assert!((model.selection_transform().unwrap().scale[0] - 0.01).abs() < 1.0e-4);

        // Outliner and Inspector share the selected object and its edit state.
        let entries = model.outliner_entries(Lang::Ru);
        let row = entries
            .iter()
            .find(|entry| entry.kind == OutlinerEntryKind::LocationObject(0))
            .unwrap();
        assert!(row.selected);
        assert_eq!(model.selected_location_index(), Some(0));
        let title = model.selection_title(Lang::Ru).unwrap();
        assert_eq!(title, "crate");

        // Undo/redo restores transform fields and keeps the selection in sync.
        let scale_before = model.selection_transform().unwrap().scale[0];
        model.undo().unwrap();
        assert!((model.selection_transform().unwrap().scale[0] - 0.02).abs() < 1.0e-4);
        model.undo().unwrap();
        assert!((model.selection_transform().unwrap().scale[0] - 1000.0).abs() < 1.0e-4);
        model.redo().unwrap();
        model.redo().unwrap();
        assert!((model.selection_transform().unwrap().scale[0] - scale_before).abs() < 1.0e-4);
        assert_eq!(model.selected_location_index(), Some(0));
        assert!(model
            .outliner_entries(Lang::Ru)
            .iter()
            .any(|entry| entry.kind == OutlinerEntryKind::LocationObject(0) && entry.selected));

        // Euler/quaternion helpers are inverse for regular rotations.
        for euler in [[30.0_f32, 45.0, 60.0], [-20.0, 10.0, 75.0], [0.0, 0.0, 0.0]] {
            let quaternion = quaternion_from_euler_degrees(euler).unwrap();
            let round_trip = quaternion_euler_degrees(quaternion);
            for axis in 0..3 {
                assert!(
                    (wrap_degrees(round_trip[axis] - euler[axis])).abs() < 0.2,
                    "euler {euler:?} round trip {round_trip:?}"
                );
            }
        }
    }

    #[test]
    fn modified_transform_save_load_round_trip_and_atomic_invalid_save() {
        let path = temp_path("location_transform");
        let mut model = model();
        model.location.path = path.clone();
        assert!(model.select_scene_selection(SceneSelection::LocationObject(0)));
        let object_id = model.location.scene().unwrap().objects[0].id.clone();
        model.set_selected_object_position(0, 1.25).unwrap();
        model
            .set_selected_object_rotation_component(1, 30.0)
            .unwrap();
        model.set_selected_object_scale(1.5).unwrap();
        let expected_transform = model.location.scene().unwrap().objects[0].transform;
        let expected_scale = model.location.scene().unwrap().objects[0].params.scale;
        model.location_save();
        assert!(path.exists());
        assert!(model.location.last_ok);
        assert!(model.location.last_message.contains("OGON"));
        let saved_text = fs::read_to_string(&path).unwrap();
        assert!(saved_text.starts_with("#!ogon version 1.0\n"));
        assert!(saved_text.contains("#!format \"3tone.native_scene.ogon\""));
        assert!(saved_text.contains(&object_id));
        assert!(
            NativeScene::from_ogon_str(&saved_text).is_ok(),
            "saved location must be a valid NativeScene OGON document"
        );

        // Mutate state and load the saved OGON file back.
        model.set_selected_object_position(0, -2.0).unwrap();
        model.location_load();
        assert!(model.location.last_ok);
        assert!(model.location.last_message.contains("OGON"));
        let object = &model.location.scene().unwrap().objects[0];
        assert!((object.transform.apply_point([0.0, 0.0, 0.0]).unwrap()[0] - 1.25).abs() < 1.0e-4);
        assert!((object.params.scale - expected_scale).abs() < 1.0e-6);
        assert!(object.transform.approx_eq(&expected_transform, 1.0e-4));

        // Saving over an existing file replaces it atomically with valid OGON.
        model.set_selected_object_position(0, 2.5).unwrap();
        model.location_save();
        let overwritten = fs::read_to_string(&path).unwrap();
        assert!(NativeScene::from_ogon_str(&overwritten).is_ok());
        assert!(overwritten.contains(&object_id));

        // Invalid scenes are rejected before touching the destination file.
        fs::write(&path, "keep-existing").unwrap();
        if let Some(scene) = model.location.scene.as_mut() {
            scene.objects[0].params.scale = f32::NAN;
        }
        model.location_save();
        assert!(!model.location.last_ok);
        assert!(model.status.contains("ошибка сохранения локации"));
        assert_eq!(fs::read_to_string(&path).unwrap(), "keep-existing");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn location_ogon_round_trip_preserves_scene_seed_and_selected_object() {
        let guard = TempDirGuard::new("location_ogon");
        let legacy_project = guard.path.join("проект.ogon");
        assert_eq!(
            default_location_path(&legacy_project),
            guard.path.join("проект.location.native.ogon")
        );
        let project_dir = guard.path.join("проект");
        let expected_location = project_dir.join("scenes").join("location.native.ogon");

        let mut model = EditorModel::new(project_dir.clone(), None);
        assert_eq!(model.location.path, expected_location);
        assert_eq!(model.project_path(), project_dir.join("project.ogon"));
        assert_eq!(model.location_path(), expected_location);
        model.location_cycle_preset();
        assert!(model.select_scene_selection(SceneSelection::LocationObject(2)));
        let selected_id = model
            .location
            .selected_object()
            .map(|object| object.id.clone())
            .unwrap();
        model.set_selected_object_position(2, 3.75).unwrap();
        model
            .set_selected_object_rotation_component(2, -20.0)
            .unwrap();
        model.set_selected_object_scale(1.35).unwrap();
        if let Some(scene) = model.location.scene.as_mut() {
            scene.seed = 987_654_321;
        }
        let expected_scene = model.location.scene().unwrap().clone();
        let expected_object = expected_scene
            .objects
            .iter()
            .find(|object| object.id == selected_id)
            .unwrap()
            .clone();
        assert_eq!(expected_scene.seed, 987_654_321);

        model.location_save();
        assert!(model.location.last_ok, "save error: {}", model.status);
        assert!(expected_location.exists());
        let saved_text = fs::read_to_string(&expected_location).unwrap();
        assert!(saved_text.starts_with("#!ogon version 1.0\n"));
        assert!(saved_text.contains("#!format \"3tone.native_scene.ogon\""));
        assert!(!saved_text.contains("\"objects\":["));
        let saved_scene = NativeScene::from_ogon_str(&saved_text).unwrap();
        assert_eq!(saved_scene, expected_scene);
        assert_eq!(saved_scene.seed, expected_scene.seed);
        assert_eq!(saved_scene.name, expected_scene.name);
        assert_eq!(saved_scene.objects.len(), expected_scene.objects.len());
        assert_eq!(saved_scene.materials, expected_scene.materials);
        assert_eq!(saved_scene.lights, expected_scene.lights);
        assert_eq!(saved_scene.terrain, expected_scene.terrain);

        // Regenerating removes the edits; loading the OGON scene restores all of them.
        model.location_cycle_preset();
        assert_ne!(model.location.scene().unwrap(), &expected_scene);
        model.location_load();
        assert!(model.location.last_ok, "load error: {}", model.status);
        assert!(model.location.last_message.contains("OGON"));
        assert_eq!(model.location.scene().unwrap(), &expected_scene);
        assert_eq!(model.location.selected, 0);
        let loaded_object = model
            .location
            .scene()
            .unwrap()
            .objects
            .iter()
            .find(|object| object.id == selected_id)
            .unwrap();
        assert_eq!(loaded_object, &expected_object);
        assert!(model.location.last_message.contains(&expected_scene.name));
        assert!(model
            .console
            .entries()
            .any(|entry| entry.text.contains("загружено") && entry.text.contains("OGON")));

        // Loading the saved OGON scene is deterministic (byte-identical re-save).
        model.location.path = guard.path.join("resaved.native.ogon");
        model.location_save();
        assert_eq!(
            fs::read_to_string(&model.location.path).unwrap(),
            saved_text
        );
    }

    #[test]
    fn location_save_and_load_accept_only_ogon_and_reject_json_transactionally() {
        let guard = TempDirGuard::new("location_format");
        let mut model = EditorModel::new(guard.path.join("source.ogon"), None);
        model.location_cycle_preset();
        model.select_scene_selection(SceneSelection::LocationObject(1));
        let expected_scene = model.location.scene().unwrap().clone();

        // OGON save/load round-trips the native scene.
        let ogon_path = guard.path.join("scene.native.ogon");
        model.location.path = ogon_path.clone();
        model.location_save();
        assert!(model.location.last_ok, "ogon save error: {}", model.status);
        assert!(model.location.last_message.contains("OGON"));
        let ogon_text = fs::read_to_string(&ogon_path).unwrap();
        assert!(ogon_text.starts_with("#!ogon version 1.0\n"));
        assert!(ogon_text.contains("#!format \"3tone.native_scene.ogon\""));
        assert!(NativeScene::from_ogon_str(&ogon_text).is_ok());

        let mut loaded = EditorModel::new(guard.path.join("target.ogon"), None);
        loaded.location.path = ogon_path.clone();
        loaded.location_load();
        assert!(
            loaded.location.last_ok,
            "ogon load error: {}",
            loaded.status
        );
        assert!(loaded.location.last_message.contains("OGON"));
        assert_eq!(loaded.location.scene().unwrap(), &expected_scene);

        // Saving to a `.json` target is rejected clearly without touching the file.
        let json_path = guard.path.join("legacy.native.json");
        fs::write(&json_path, "keep-existing").unwrap();
        model.location.path = json_path.clone();
        model.location_save();
        assert!(!model.location.last_ok);
        assert!(
            model.location.last_message.contains("JSON")
                && model.location.last_message.contains("convert-scene"),
            "unexpected message: {}",
            model.location.last_message
        );
        assert!(model.status.contains("JSON"));
        assert_eq!(fs::read_to_string(&json_path).unwrap(), "keep-existing");
        model.location.path = ogon_path.clone();

        // JSON content / `.json` extension / broken OGON / unknown format are
        // rejected transactionally (scene, seed, selection, path and history).
        let json_text = "{\"format\":\"3tone.native_scene\"}";
        let json_in_ogon = guard.path.join("json_in_ogon.native.ogon");
        fs::write(&json_in_ogon, json_text).unwrap();
        let ogon_in_json = guard.path.join("ogon_in_json.native.json");
        fs::write(&ogon_in_json, &ogon_text).unwrap();
        let broken_ogon = guard.path.join("broken.native.ogon");
        fs::write(&broken_ogon, "это не OGON-сцена\n").unwrap();
        let unknown_ext = guard.path.join("scene.unknown");
        fs::write(&unknown_ext, "not a scene").unwrap();

        for (path, expected_fragment, expects_json_hint) in [
            (&json_in_ogon, "JSON", true),
            (&ogon_in_json, "JSON", true),
            (&broken_ogon, "загрузка сцены OGON", false),
            (&unknown_ext, "не удалось определить формат сцены", false),
        ] {
            let before_scene = loaded.location.scene.clone();
            let before_seed = loaded.location.seed;
            let before_undo = loaded.history_undo_depth();
            loaded.location.path = path.clone();
            loaded.location.selected = 2;
            loaded.location_load();
            assert!(!loaded.location.last_ok, "path {}", path.display());
            assert!(
                loaded.status.contains(expected_fragment),
                "path {}: unexpected status '{}'",
                path.display(),
                loaded.status
            );
            if expects_json_hint {
                assert!(
                    loaded.status.contains("convert-scene"),
                    "path {}: unexpected status '{}'",
                    path.display(),
                    loaded.status
                );
            }
            assert_eq!(loaded.location.scene, before_scene);
            assert_eq!(loaded.location.seed, before_seed);
            assert_eq!(loaded.location.selected, 2);
            assert_eq!(loaded.location.path, *path);
            assert_eq!(loaded.history_undo_depth(), before_undo);
            assert!(loaded
                .console
                .entries()
                .any(|entry| entry.text.contains(expected_fragment)));
        }

        // Missing files report a localized read error and keep the scene intact.
        let missing = guard.path.join("нет_файла.native.ogon");
        loaded.location.path = missing.clone();
        let before_scene = loaded.location.scene.clone();
        loaded.location_load();
        assert!(!loaded.location.last_ok);
        assert!(loaded.status.contains("чтение"));
        assert_eq!(loaded.location.scene, before_scene);
        assert_eq!(loaded.location.path, missing);

        // English locale produces an English JSON rejection diagnostic.
        let mut english = EditorModel::new(guard.path.join("english.ogon"), None);
        english.lang = Lang::En;
        let english_before = english.location.scene.clone();
        english.location.path = json_in_ogon;
        english.location_load();
        assert!(!english.location.last_ok);
        assert!(
            english.status.contains("JSON") && english.status.contains("convert-scene"),
            "unexpected English status: {}",
            english.status
        );
        assert_eq!(english.location.scene, english_before);
    }

    #[test]
    fn project_creation_creates_structure_and_unique_new_project_names() {
        let guard = TempDirGuard::new("project_create");
        let parent = guard.path.join("projects");
        fs::create_dir_all(&parent).unwrap();
        let mut model = EditorModel::new(guard.path.join("untitled"), None);
        model.recent_path = guard.path.join("config/editor_recent.ogon");
        assert!(!parent.join("NewProject").exists());

        let first = model.create_project_in(&parent).unwrap();
        assert_eq!(
            first.file_name().and_then(|name| name.to_str()),
            Some("NewProject")
        );
        assert_eq!(model.project_dir, first);
        assert!(first.join("project.ogon").is_file());
        assert!(first.join("scenes/location.native.ogon").is_file());
        for subdir in ["scenes", "assets", "scripts", "saves"] {
            assert!(first.join(subdir).is_dir(), "missing {subdir}");
        }
        let manifest = fs::read_to_string(first.join("project.ogon")).unwrap();
        assert!(manifest.starts_with("#!ogon version 1.0\n"));
        assert!(manifest.contains("#!format \"3tone.editor.project\""));
        let location_text = fs::read_to_string(first.join("scenes/location.native.ogon")).unwrap();
        assert!(location_text.starts_with("#!ogon version 1.0\n"));
        assert!(location_text.contains("#!format \"3tone.native_scene.ogon\""));
        assert!(model.location.path.ends_with("scenes/location.native.ogon"));
        assert!(model
            .console
            .entries()
            .any(|entry| entry.text.contains("проект создан")));
        assert!(RecentProjects::load(&model.recent_path)
            .entries()
            .iter()
            .any(|entry| entry == &first));

        let second = model.create_project_in(&parent).unwrap();
        assert_eq!(
            second.file_name().and_then(|name| name.to_str()),
            Some("NewProject2")
        );
        assert!(first.join("project.ogon").is_file());
        assert!(second.join("project.ogon").is_file());
        assert_eq!(model.project_dir, second);

        // An existing empty directory can be used directly as a project root.
        let empty = parent.join("Пустая папка ёж");
        fs::create_dir_all(&empty).unwrap();
        let third = model.create_project_in_empty_dir(&empty).unwrap();
        assert_eq!(third, empty);
        assert!(empty.join("project.ogon").is_file());
        assert!(empty.join("scenes/location.native.ogon").is_file());

        // Non-empty directory and missing/file parent are rejected without state changes.
        let before_dir = model.project_dir.clone();
        let before_project = model.project_ogon_string().unwrap();
        let nonempty = parent.join("непустая");
        fs::create_dir_all(&nonempty).unwrap();
        fs::write(nonempty.join("keep.txt"), "keep").unwrap();
        let error = model.create_project_in_empty_dir(&nonempty).unwrap_err();
        assert!(error.contains("не пуста") || error.contains("not empty"));
        assert_eq!(model.project_dir, before_dir);
        assert_eq!(model.project_ogon_string().unwrap(), before_project);
        assert!(!nonempty.join("project.ogon").exists());
        let not_dir = parent.join("file.txt");
        fs::write(&not_dir, "x").unwrap();
        assert!(model.create_project_in(&not_dir).is_err());
        assert_eq!(model.project_dir, before_dir);
        assert!(!parent.join("nonexistent").join("NewProject").exists());
        assert!(model
            .create_project_in(&parent.join("nonexistent"))
            .is_err());
        assert_eq!(model.project_dir, before_dir);
    }

    #[test]
    fn project_save_as_and_open_round_trip_preserves_graph_layout_viewport_and_location() {
        let guard = TempDirGuard::new("project_roundtrip");
        let source_parent = guard.path.join("source_parent");
        fs::create_dir_all(&source_parent).unwrap();
        let mut model = EditorModel::new(guard.path.join("source"), None);
        model.recent_path = guard.path.join("config/editor_recent.ogon");
        let source_dir = model.create_project_in(&source_parent).unwrap();
        assert_eq!(model.project_dir, source_dir);

        model.execute_command(EditorCommand::Language);
        assert_eq!(model.lang, Lang::En);
        model.execute_command(EditorCommand::Theme);
        let speed = model
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::ConstantFloat)
            .map(|(id, _)| *id)
            .unwrap();
        model
            .set_node_param(speed, "value", ParamValue::Number(-0.45))
            .unwrap();
        let added = model.add_node(NodeKind::Gain).unwrap();
        model
            .graph
            .set_node_position(added, [321.0, 222.0])
            .unwrap();
        model.graph.select_only_node(added).unwrap();
        model.graph_pointer_press(Vec2::new(1000.0, 1000.0), false);
        model.graph_pointer_release(Vec2::new(1000.0, 1000.0));
        assert!(model.switch_workspace(Workspace::Nodes));
        let _ = model.close_panel(Panel::Profiler);
        model.viewport.orbit(25.0, -10.0);
        model.viewport.zoom(1.5);
        model.viewport.mesh_shape = MeshShape::Quad;
        model.viewport.texture_preview = TexturePreview::Noise;
        model.viewport.phase = 1.25;
        model.location_cycle_preset();
        assert!(model.select_scene_selection(SceneSelection::LocationObject(2)));
        model.set_selected_object_position(0, 4.25).unwrap();
        model.set_selected_object_scale(1.35).unwrap();
        if let Some(scene) = model.location.scene.as_mut() {
            scene.seed = 123_456_789;
        }

        let target = guard.path.join("Целевой проект ёж");
        model.save_as_project(&target).unwrap();
        assert_eq!(model.project_dir, target);
        assert!(target.join("project.ogon").is_file());
        assert!(target.join("scenes/location.native.ogon").is_file());
        assert!(target.join("assets").is_dir());
        assert!(target.join("scripts").is_dir());
        assert!(target.join("saves").is_dir());
        assert!(!model.dirty);
        assert!(model.status.contains("сохранён как") || model.status.contains("saved as"));
        assert!(RecentProjects::load(&model.recent_path)
            .entries()
            .first()
            .is_some_and(|entry| entry == &target));
        let expected_project_ogon = model.project_ogon_string().unwrap();
        let expected_scene = model.location.scene().unwrap().clone();
        let expected_layout = model.dock.layout().to_ogon_string().unwrap();
        let expected_positions: Vec<[f32; 2]> =
            model.graph.nodes().map(|node| node.position()).collect();
        let expected_links = model.graph.link_count();
        let expected_yaw = model.viewport.yaw.to_bits();
        let expected_distance = model.viewport.distance.to_bits();

        // Open through the manifest file path, transactionally.
        let mut loaded = EditorModel::new(guard.path.join("other"), None);
        loaded.recent_path = guard.path.join("config/editor_recent.ogon");
        loaded
            .open_project_at(&target.join("project.ogon"))
            .unwrap();
        assert_eq!(loaded.project_dir, target);
        assert_eq!(loaded.lang, Lang::En);
        assert_eq!(loaded.theme, ThemeMode::Light);
        assert_eq!(loaded.workspace, Workspace::Nodes);
        assert_eq!(loaded.project_ogon_string().unwrap(), expected_project_ogon);
        assert_eq!(loaded.location.scene().unwrap(), &expected_scene);
        assert_eq!(
            loaded.location.path,
            target.join("scenes/location.native.ogon")
        );
        assert_eq!(
            loaded.dock.layout().to_ogon_string().unwrap(),
            expected_layout
        );
        assert_eq!(loaded.graph.link_count(), expected_links);
        assert_eq!(
            loaded
                .graph
                .nodes()
                .map(|node| node.position())
                .collect::<Vec<_>>(),
            expected_positions
        );
        assert_eq!(loaded.viewport.yaw.to_bits(), expected_yaw);
        assert_eq!(loaded.viewport.distance.to_bits(), expected_distance);
        assert_eq!(
            loaded.viewport.phase.to_bits(),
            model.viewport.phase.to_bits()
        );
        assert_eq!(loaded.viewport.mesh_shape, MeshShape::Quad);
        assert_eq!(loaded.viewport.texture_preview, TexturePreview::Noise);
        assert!(!loaded.dirty);

        // Save/Ctrl+S rewrites the current project directory.
        let loaded_speed = loaded
            .node_data
            .iter()
            .find(|(_, data)| data.kind == NodeKind::ConstantFloat)
            .map(|(id, _)| *id)
            .unwrap();
        loaded
            .set_node_param(loaded_speed, "value", ParamValue::Number(0.31))
            .unwrap();
        assert!(loaded.dirty);
        loaded.save_project();
        assert!(!loaded.dirty);
        assert!(loaded.status.contains("project.ogon"));
        assert_eq!(
            fs::read_to_string(target.join("project.ogon")).unwrap(),
            loaded.project_ogon_string().unwrap()
        );
        let mut reopened = EditorModel::new(guard.path.join("reopened"), None);
        reopened.recent_path = guard.path.join("config/editor_recent.ogon");
        reopened.open_project_at(&target).unwrap();
        assert_eq!(
            reopened.project_ogon_string().unwrap(),
            loaded.project_ogon_string().unwrap()
        );
        assert_eq!(reopened.location.scene().unwrap(), &expected_scene);

        // A project without a location scene still opens with the default scene.
        let no_scene = guard.path.join("no_scene");
        fs::create_dir_all(&no_scene).unwrap();
        fs::copy(target.join("project.ogon"), no_scene.join("project.ogon")).unwrap();
        let mut default_scene = EditorModel::new(guard.path.join("default"), None);
        default_scene.recent_path = guard.path.join("config/editor_recent.ogon");
        default_scene.open_project_at(&no_scene).unwrap();
        assert!(default_scene.location.scene().is_some());
        assert!(default_scene.location.last_ok);
        assert_eq!(default_scene.project_dir, no_scene);
    }

    #[test]
    fn project_failures_leave_open_project_and_recent_list_untouched() {
        let guard = TempDirGuard::new("project_failures");
        let parent = guard.path.join("parent");
        fs::create_dir_all(&parent).unwrap();
        let mut model = EditorModel::new(guard.path.join("current"), None);
        model.recent_path = guard.path.join("config/editor_recent.ogon");
        let source = model.create_project_in(&parent).unwrap();
        let _ = model.add_node(NodeKind::Gain);
        model.dirty = true;
        let fingerprint = |m: &EditorModel| {
            (
                m.project_dir.clone(),
                m.project_ogon_string().unwrap(),
                m.location.scene.clone(),
                m.location.path.clone(),
                m.dirty,
                m.history_undo_depth(),
            )
        };
        let before = fingerprint(&model);
        let recent_before = fs::read_to_string(&model.recent_path).unwrap_or_default();

        // Save As into an existing file (invalid directory).
        let file_target = guard.path.join("not_a_dir");
        fs::write(&file_target, "file").unwrap();
        let error = model.save_as_project(&file_target).unwrap_err();
        assert!(
            error.contains("некорректная директория")
                || error.contains("invalid project directory")
        );
        assert_eq!(fingerprint(&model), before);
        assert_eq!(fs::read_to_string(&file_target).unwrap(), "file");

        // Save As into a directory where `scenes` is a file.
        let bad_target = guard.path.join("bad_target");
        fs::create_dir_all(&bad_target).unwrap();
        fs::write(bad_target.join("scenes"), "blocking file").unwrap();
        let error = model.save_as_project(&bad_target).unwrap_err();
        assert!(!error.is_empty());
        assert!(!bad_target.join("project.ogon").exists());
        assert_eq!(fingerprint(&model), before);
        assert_eq!(
            fs::read_to_string(&model.recent_path).unwrap_or_default(),
            recent_before
        );

        // Save As failure after the manifest write restores the previous manifest.
        let rollback_target = guard.path.join("rollback_target");
        fs::create_dir_all(rollback_target.join("scenes/location.native.ogon")).unwrap();
        fs::write(rollback_target.join("project.ogon"), "previous-manifest").unwrap();
        let error = model.save_as_project(&rollback_target).unwrap_err();
        assert!(!error.is_empty());
        assert_eq!(
            fs::read_to_string(rollback_target.join("project.ogon")).unwrap(),
            "previous-manifest"
        );
        assert_eq!(fingerprint(&model), before);

        // Open a directory without a manifest.
        let no_manifest = guard.path.join("no_manifest");
        fs::create_dir_all(&no_manifest).unwrap();
        let error = model.open_project_at(&no_manifest).unwrap_err();
        assert!(error.contains("project.ogon"));
        assert_eq!(fingerprint(&model), before);

        // Open a malformed manifest.
        let malformed = guard.path.join("malformed");
        fs::create_dir_all(&malformed).unwrap();
        fs::write(malformed.join("project.ogon"), "это не OGON\n").unwrap();
        let error = model.open_project_at(&malformed).unwrap_err();
        assert!(!error.is_empty());
        assert_eq!(fingerprint(&model), before);

        // Open a manifest with JSON content in `.ogon` (external format reject).
        let mismatch = guard.path.join("mismatch");
        fs::create_dir_all(&mismatch).unwrap();
        fs::write(
            mismatch.join("project.ogon"),
            "{\"schema\":1,\"language\":\"ru\",\"theme\":\"dark\"}",
        )
        .unwrap();
        let error = model.open_project_at(&mismatch).unwrap_err();
        assert!(
            error.contains("JSON") && error.contains("convert-graph"),
            "unexpected error: {error}"
        );
        assert_eq!(fingerprint(&model), before);

        // Open a project with a malformed or wrong-format location scene.
        for (label, location_text, expected) in [
            (
                "location_json",
                "{\"format\":\"3tone.native_scene\"}\n",
                "сцены",
            ),
            ("location_bad", "garbage\n", "сцены"),
        ] {
            let dir = guard.path.join(label);
            fs::create_dir_all(dir.join("scenes")).unwrap();
            fs::write(
                dir.join("project.ogon"),
                model.project_ogon_string().unwrap(),
            )
            .unwrap();
            fs::write(dir.join("scenes/location.native.ogon"), location_text).unwrap();
            let error = model.open_project_at(&dir).unwrap_err();
            assert!(
                error.contains(expected) || error.contains("scene"),
                "unexpected error: {error}"
            );
            assert_eq!(fingerprint(&model), before);
        }

        // Opening an arbitrary file or missing path is rejected without mutation.
        let error = model.open_project_at(&file_target).unwrap_err();
        assert!(!error.is_empty());
        assert_eq!(fingerprint(&model), before);
        let error = model
            .open_project_at(&guard.path.join("missing"))
            .unwrap_err();
        assert!(!error.is_empty());
        assert_eq!(fingerprint(&model), before);

        // Invalid New targets neither mutate the open project nor create files.
        let nonempty = guard.path.join("nonempty");
        fs::create_dir_all(&nonempty).unwrap();
        fs::write(nonempty.join("keep.txt"), "keep").unwrap();
        assert!(model.create_project_in_empty_dir(&nonempty).is_err());
        assert!(model.create_project_in(&file_target).is_err());
        assert_eq!(fingerprint(&model), before);
        assert!(!nonempty.join("project.ogon").exists());

        // English locale diagnostics.
        let mut english = EditorModel::new(guard.path.join("english"), None);
        english.recent_path = guard.path.join("config/english_recent.ogon");
        english.lang = Lang::En;
        let error = english.open_project_at(&no_manifest).unwrap_err();
        assert!(error.contains("project.ogon manifest") || error.contains("no project.ogon"));
        let english_before = english.project_ogon_string().unwrap();
        let error = english.save_as_project(&file_target).unwrap_err();
        assert!(error.contains("invalid project directory"));
        assert_eq!(english.project_ogon_string().unwrap(), english_before);
        assert!(source.join("project.ogon").is_file());
    }

    #[test]
    fn recent_projects_are_bounded_deduplicated_pruned_and_written_atomically() {
        let guard = TempDirGuard::new("recent_projects");
        let mut dirs = Vec::new();
        for index in 0..(MAX_RECENT_PROJECTS + 8) {
            let dir = guard.path.join(format!("project_{index}"));
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("project.ogon"), "#!ogon version 1.0\n").unwrap();
            dirs.push(dir);
        }
        let mut recent = RecentProjects::new();
        for dir in &dirs {
            recent.add(dir);
        }
        assert_eq!(recent.len(), MAX_RECENT_PROJECTS);
        assert_eq!(recent.entries()[0], dirs[MAX_RECENT_PROJECTS + 7]);
        assert_eq!(recent.entries()[MAX_RECENT_PROJECTS - 1], dirs[8]);
        recent.add(&dirs[6]);
        assert_eq!(recent.len(), MAX_RECENT_PROJECTS);
        assert_eq!(recent.entries()[0], dirs[6]);
        assert_eq!(
            recent
                .entries()
                .iter()
                .filter(|entry| **entry == dirs[6])
                .count(),
            1
        );

        let config = guard.path.join("config/editor_recent.ogon");
        recent.save(&config).unwrap();
        let text = fs::read_to_string(&config).unwrap();
        assert!(text.starts_with(&format!("{RECENT_PROJECTS_HEADER}\n")));
        assert_eq!(text.lines().count(), 1 + MAX_RECENT_PROJECTS);
        assert_eq!(text, recent.to_text());
        let tmp_leftovers: Vec<String> = fs::read_dir(config.parent().unwrap())
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().to_string())
            .filter(|name| name.ends_with(".tmp"))
            .collect();
        assert!(
            tmp_leftovers.is_empty(),
            "leftover temp files: {tmp_leftovers:?}"
        );
        let loaded = RecentProjects::load(&config);
        assert_eq!(loaded.entries(), recent.entries());

        // Missing manifest/directory entries are pruned on load.
        fs::remove_file(dirs[6].join("project.ogon")).unwrap();
        let pruned = RecentProjects::load(&config);
        assert!(pruned.entries().iter().all(|entry| entry != &dirs[6]));
        assert_eq!(pruned.len(), MAX_RECENT_PROJECTS - 1);
        let mut manual =
            RecentProjects::from_entries([dirs[0].clone(), dirs[0].clone(), dirs[1].clone()]);
        assert_eq!(manual.len(), 2);
        assert!(!manual.prune_unavailable());
        fs::remove_file(dirs[0].join("project.ogon")).unwrap();
        assert!(manual.prune_unavailable());
        assert!(manual.entries().iter().all(|entry| entry != &dirs[0]));
        assert_eq!(manual.len(), 1);

        // Corrupt/missing/oversized files load as empty lists without failing.
        assert!(RecentProjects::load(&guard.path.join("missing.ogon")).is_empty());
        let corrupt = guard.path.join("corrupt.ogon");
        fs::write(&corrupt, "not a recent list\nproject\n").unwrap();
        assert!(RecentProjects::load(&corrupt).is_empty());
        let bom = guard.path.join("bom.ogon");
        fs::write(
            &bom,
            format!(
                "\u{feff}{RECENT_PROJECTS_HEADER}\n{}\nbad\tpath\n{}\n",
                dirs[1].display(),
                dirs[1].display()
            ),
        )
        .unwrap();
        let parsed = RecentProjects::parse(&fs::read_to_string(&bom).unwrap());
        assert_eq!(parsed.entries(), &[dirs[1].clone()]);
        assert!(RecentProjects::parse("").is_empty());
        assert!(RecentProjects::parse(&format!("{RECENT_PROJECTS_HEADER}\n\n")).is_empty());

        // Atomic save failure leaves no temp file and old target directory intact.
        let blocked = guard.path.join("blocked");
        fs::write(&blocked, "file").unwrap();
        assert!(recent.save(&blocked.join("editor_recent.ogon")).is_err());
        let dir_target = guard.path.join("recent_dir");
        fs::create_dir_all(&dir_target).unwrap();
        assert!(recent.save(&dir_target).is_err());
        let leftovers: Vec<String> = fs::read_dir(guard.path.as_path())
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().to_string())
            .filter(|name| name.starts_with(".recent_dir") && name.ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");

        // Recent persistence failures never break project operations.
        let mut model = EditorModel::new(guard.path.join("recent_model"), None);
        model.recent_path = blocked.join("editor_recent.ogon");
        let target = guard.path.join("recent_model_target");
        model.save_as_project(&target).unwrap();
        assert_eq!(model.project_dir, target);
        assert!(model
            .console
            .entries()
            .any(|entry| entry.text.contains("недавних проектов")));
    }

    #[test]
    fn project_manager_navigation_new_open_save_as_recent_and_errors() {
        let guard = TempDirGuard::new("project_manager");
        let root = guard.path.join("root");
        fs::create_dir_all(&root).unwrap();
        for name in ["a", "b", "c"] {
            fs::create_dir_all(root.join(name)).unwrap();
        }
        let project_dir = root.join("project");
        fs::create_dir_all(&project_dir).unwrap();
        let config = guard.path.join("config/editor_recent.ogon");
        let mut model = EditorModel::new(project_dir.clone(), None);
        model.recent_path = config.clone();

        model.open_project_manager(ProjectManagerTab::New);
        assert!(model.project_manager.open);
        assert_eq!(model.project_manager.tab, ProjectManagerTab::New);
        assert_eq!(model.project_manager.browser_dir, root);
        let names: Vec<&str> = model
            .project_manager
            .entries
            .iter()
            .map(|entry| entry.name.as_str())
            .collect();
        assert_eq!(names, vec!["a", "b", "c", "project"]);

        model.project_manager_enter(1).unwrap();
        assert_eq!(model.project_manager.browser_dir, root.join("b"));
        model.project_manager_go_up().unwrap();
        assert_eq!(model.project_manager.browser_dir, root);
        model.project_manager_go_up().unwrap();
        assert_eq!(model.project_manager.browser_dir, guard.path.as_path());
        model.project_manager_navigate_to(&root).unwrap();

        let error = model
            .project_manager_navigate_to(&root.join("missing"))
            .unwrap_err();
        assert!(!error.is_empty());
        assert_eq!(model.project_manager.browser_dir, root);
        assert!(model.project_manager.message.is_some());
        assert!(model.project_manager.message_is_error);

        model
            .project_manager_go_quick(ProjectQuickLocation::Current)
            .unwrap();
        assert_eq!(model.project_manager.browser_dir, project_dir);
        model.project_manager_navigate_to(&root).unwrap();

        // New Project through the manager creates and opens NewProject/NewProject2.
        let created = model.project_manager_create_new().unwrap();
        assert_eq!(created, root.join("NewProject"));
        assert!(!model.project_manager.open);
        assert_eq!(model.project_dir, created);
        assert!(created.join("project.ogon").is_file());
        model.open_project_manager(ProjectManagerTab::New);
        let second = model.project_manager_create_new().unwrap();
        assert_eq!(second, root.join("NewProject2"));
        assert_eq!(model.project_dir, second);

        // Save As through the manager updates project_dir and recent.
        let _ = model.add_node(NodeKind::Gain);
        model.project_manager_navigate_to(&root).unwrap();
        let save_target = root.join("save_target");
        fs::create_dir_all(&save_target).unwrap();
        model.set_project_manager_tab(ProjectManagerTab::SaveAs);
        model.project_manager_navigate_to(&save_target).unwrap();
        model.project_manager_save_as_current().unwrap();
        assert!(!model.project_manager.open);
        assert_eq!(model.project_dir, save_target);
        assert!(save_target.join("project.ogon").is_file());
        assert_eq!(model.project_manager.recent.entries()[0], save_target);

        // Save another model into open_me and open it through the manager.
        let open_me = root.join("open_me");
        let mut other = EditorModel::new(guard.path.join("other"), None);
        other.recent_path = config.clone();
        other.set_language(Lang::En);
        other.save_as_project(&open_me).unwrap();
        let _ = model.add_node(NodeKind::CheckerTexture);
        let before_error_dir = model.project_dir.clone();
        let before_graph_nodes = model.graph.node_count();
        model.open_project_manager(ProjectManagerTab::Open);
        model.project_manager_navigate_to(&open_me).unwrap();
        assert!(model.project_manager.current_has_manifest());
        model.project_manager_open_current().unwrap();
        assert!(!model.project_manager.open);
        assert_eq!(model.project_dir, open_me);
        assert_eq!(model.lang, Lang::En);
        assert_eq!(model.project_manager.recent.entries()[0], open_me);

        // Recent list quick-open reorders entries.
        let recent_second = model.project_manager.recent.entries()[1].clone();
        model.open_project_manager(ProjectManagerTab::Open);
        model.project_manager_open_recent(1).unwrap();
        assert_eq!(model.project_dir, recent_second);
        assert_eq!(model.project_manager.recent.entries()[0], recent_second);

        // Failed Open through the manager reports a localized message and keeps state.
        let empty = root.join("empty");
        fs::create_dir_all(&empty).unwrap();
        let lang_before_error = model.lang;
        let fingerprint = (
            model.project_dir.clone(),
            model.project_ogon_string().unwrap(),
            model.location.scene.clone(),
            model.history_undo_depth(),
            model.lang,
        );
        model.open_project_manager(ProjectManagerTab::Open);
        model.project_manager_navigate_to(&empty).unwrap();
        let error = model.project_manager_open_current().unwrap_err();
        assert!(error.contains("project.ogon"));
        assert!(model.project_manager.open);
        assert!(model.project_manager.message.is_some());
        assert!(model.project_manager.message_is_error);
        assert_eq!(
            (
                model.project_dir.clone(),
                model.project_ogon_string().unwrap(),
                model.location.scene.clone(),
                model.history_undo_depth(),
                model.lang,
            ),
            fingerprint
        );
        assert_eq!(model.lang, lang_before_error);
        assert!(before_graph_nodes > 0 && before_error_dir != root.join("empty"));

        // Failed Save As through the manager keeps state and reports the error.
        let bad_target = root.join("bad_target");
        fs::create_dir_all(&bad_target).unwrap();
        fs::write(bad_target.join("scenes"), "blocking").unwrap();
        model.set_project_manager_tab(ProjectManagerTab::SaveAs);
        model.project_manager_navigate_to(&bad_target).unwrap();
        let error = model.project_manager_save_as_current().unwrap_err();
        assert!(!error.is_empty());
        assert!(model.project_manager.open);
        assert!(model.project_manager.message.is_some());
        assert_eq!(model.project_dir, recent_second);
        assert_eq!(model.project_ogon_string().unwrap(), fingerprint.1);

        // Deleting a recent project prunes it on the next manager open.
        let stale = root.join("NewProject");
        fs::remove_dir_all(&stale).unwrap();
        model.open_project_manager(ProjectManagerTab::Open);
        assert!(model
            .project_manager
            .recent
            .entries()
            .iter()
            .all(|entry| entry != &stale));
        model.close_project_manager();
        assert!(!model.project_manager.open);
    }

    #[test]
    fn project_manager_uses_only_ogon_and_rejects_legacy_json_directories() {
        let guard = TempDirGuard::new("project_pm_ogon");
        let source = guard.path.join("source");
        let mut model = EditorModel::new(source.clone(), None);
        model.recent_path = guard.path.join("config/editor_recent.ogon");
        let added = model.add_node(NodeKind::Gain).unwrap();
        model
            .graph
            .set_node_position(added, [180.0, 260.0])
            .unwrap();
        let expected_ogon = model.project_ogon_string().unwrap();
        let export_dir = guard.path.join("export_target");
        fs::create_dir_all(&export_dir).unwrap();
        model.open_project_manager(ProjectManagerTab::SaveAs);
        model.project_manager_navigate_to(&export_dir).unwrap();
        model.project_manager_save_as_current().unwrap();
        assert!(!model.project_manager.open);
        assert_eq!(model.project_dir, export_dir);
        assert!(export_dir.join("project.ogon").is_file());
        assert!(export_dir.join("scenes/location.native.ogon").is_file());
        assert!(!export_dir.join("project.json").exists());
        assert_eq!(
            fs::read_to_string(export_dir.join("project.ogon")).unwrap(),
            expected_ogon
        );

        let mut imported = EditorModel::new(guard.path.join("imported"), None);
        imported.recent_path = guard.path.join("config/editor_recent.ogon");
        imported.open_project_manager(ProjectManagerTab::Open);
        imported.project_manager_navigate_to(&export_dir).unwrap();
        imported.project_manager_open_current().unwrap();
        assert!(!imported.project_manager.open);
        assert_eq!(imported.project_dir, export_dir);
        assert_eq!(imported.project_ogon_string().unwrap(), expected_ogon);
        assert!(!imported.dirty);

        // A directory with only legacy `project.json` is rejected: manifest
        // must be `project.ogon` and the open project state stays untouched.
        let legacy_only = guard.path.join("legacy_only");
        fs::create_dir_all(&legacy_only).unwrap();
        fs::write(legacy_only.join("project.json"), "{}").unwrap();
        let before_project = imported.project_ogon_string().unwrap();
        let before_dir = imported.project_dir.clone();
        imported.open_project_manager(ProjectManagerTab::Open);
        imported.project_manager_navigate_to(&legacy_only).unwrap();
        let error = imported.project_manager_open_current().unwrap_err();
        assert!(error.contains("project.ogon"), "unexpected error: {error}");
        assert!(imported.project_manager.open);
        assert!(imported.project_manager.message_is_error);
        assert_eq!(imported.project_dir, before_dir);
        assert_eq!(imported.project_ogon_string().unwrap(), before_project);

        // A `project.ogon` containing legacy JSON is rejected with the external
        // conversion hint and leaves the open project untouched.
        let legacy_manifest = guard.path.join("legacy_manifest");
        fs::create_dir_all(&legacy_manifest).unwrap();
        fs::write(legacy_manifest.join("project.ogon"), "{\"schema\":1}").unwrap();
        imported
            .project_manager_navigate_to(&legacy_manifest)
            .unwrap();
        let error = imported.project_manager_open_current().unwrap_err();
        assert!(
            error.contains("JSON") && error.contains("convert-graph"),
            "unexpected error: {error}"
        );
        assert!(imported.project_manager.open);
        assert!(imported.project_manager.message_is_error);
        assert_eq!(imported.project_dir, before_dir);
        assert_eq!(imported.project_ogon_string().unwrap(), before_project);
    }

    #[test]
    fn project_lifecycle_is_deterministic_and_benchmark_smoke_without_instant() {
        let guard = TempDirGuard::new("project_bench");
        let parent = guard.path.join("parent");
        fs::create_dir_all(&parent).unwrap();
        let mut model = EditorModel::new(guard.path.join("bench"), None);
        model.recent_path = guard.path.join("config/editor_recent.ogon");
        let first = model.create_project_in(&parent).unwrap();
        let manifest_first = fs::read_to_string(first.join("project.ogon")).unwrap();
        let location_first = fs::read_to_string(first.join("scenes/location.native.ogon")).unwrap();
        let mut checksum = 0_usize;
        for index in 2..=4 {
            let created = model.create_project_in(&parent).unwrap();
            let expected_name = format!("NewProject{index}");
            assert_eq!(
                created.file_name().and_then(|name| name.to_str()),
                Some(expected_name.as_str())
            );
            assert_eq!(
                fs::read_to_string(created.join("project.ogon")).unwrap(),
                manifest_first
            );
            assert_eq!(
                fs::read_to_string(created.join("scenes/location.native.ogon")).unwrap(),
                location_first
            );
            let mut loaded = EditorModel::new(guard.path.join("loaded"), None);
            loaded.recent_path = guard.path.join("config/editor_recent.ogon");
            loaded.open_project_at(&created).unwrap();
            assert_eq!(loaded.project_ogon_string().unwrap(), manifest_first);
            checksum = checksum
                .wrapping_add(manifest_first.len())
                .wrapping_add(location_first.len());
        }
        assert!(checksum > 0);
    }
}
