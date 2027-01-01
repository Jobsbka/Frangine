//! Deterministic, headless editor model for the 3Tone universal editor.
//!
//! The model owns the dock layout, the node-graph document (using
//! [`threetone::ui_node_editor::NodeEditor`] for geometry/selection/interaction),
//! node parameters, console log, content browser, viewport camera/animation state,
//! project persistence (own [`threetone::json`] schema), graph validation/run
//! through the real engine [`Graph`]/[`Executor`]/[`Value`] runtime, and a
//! bounded transactional undo/redo [`CommandHistory`] for editor edits
//! (graph, location, mesh/material preview, rigging).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f32::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};

use threetone::assets::TextureAsset;
use threetone::environment_kit::{KitModuleId, SceneLayer, MAX_PARAMS_SCALE, MIN_PARAMS_SCALE};
use threetone::ga::Motor;
use threetone::json::{self, Value as JsonValue};
use threetone::nodes::register_core_kernels;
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

use crate::command_history::{
    CommandHistory, CommandMeta, CommandOutcome, EditorEdit, EditorEditKind, EditorHistory,
    EditorSnapshot, GraphSnapshot, HistoryError, LocationSnapshot, ViewportSnapshot,
};
use crate::lang::{self, Lang};
use crate::location::{LocationParamField, LocationState};
use crate::rigging::{
    Joint, RigError, RigPreview, RigPreviewError, RigPreviewSource, RiggingState, Weight,
};
use crate::viewport::{
    self, Bounds3, GizmoAxis, GizmoFrame, LocalBoundsKey, LocalModuleInfo, ViewProjector,
};

/// Current project JSON schema version.
pub const PROJECT_SCHEMA: u64 = 1;
/// Default fixed animation step for the Step command (seconds).
pub const FIXED_STEP: f32 = 1.0 / 60.0;
/// Maximum nodes accepted when loading a project.
pub const MAX_PROJECT_NODES: usize = 512;
/// Maximum links accepted when loading a project.
pub const MAX_PROJECT_LINKS: usize = 2048;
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
    /// Scene hierarchy / outliner list.
    Outliner,
    /// Combined timeline/log view for the bottom dock.
    TimelineLog,
}

impl Panel {
    /// Panel order used by digit shortcuts 1..6, F6/F7 and the view menu.
    pub const ALL: [Self; 10] = [
        Self::Viewport,
        Self::NodeGraph,
        Self::Inspector,
        Self::Console,
        Self::Content,
        Self::Profiler,
        Self::Location,
        Self::Rigging,
        Self::Outliner,
        Self::TimelineLog,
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
            Self::Outliner => "editor.outliner",
            Self::TimelineLog => "editor.timeline_log",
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
            Self::Outliner => s.panel_outliner,
            Self::TimelineLog => s.panel_timeline_log,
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
            Self::Outliner => s.toggle_outliner,
            Self::TimelineLog => s.toggle_timeline_log,
        }
    }

    /// Workspace whose default layout owns this panel.
    #[must_use]
    pub const fn home_workspace(self) -> Workspace {
        match self {
            Self::NodeGraph => Workspace::Nodes,
            Self::Location => Workspace::Location,
            Self::Rigging => Workspace::Rigging,
            Self::Viewport
            | Self::Inspector
            | Self::Console
            | Self::Content
            | Self::Profiler
            | Self::Outliner
            | Self::TimelineLog => Workspace::World,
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
    /// Assets workspace: Asset Browser + Resource Inspector.
    Assets,
    /// Diagnostics workspace: Console + Profiler + diagnostic Inspector.
    Diagnostics,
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
    /// Asset/library browsing.
    Assets,
    /// Diagnostics and profiling.
    Diagnostics,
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
    /// Content library / asset.
    ContentLibrary,
    /// Diagnostics log/profile snapshots.
    Diagnostics,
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
            Self::ContentLibrary => "content_library",
            Self::Diagnostics => "diagnostics",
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
    pub const ALL: [Self; 6] = [
        Self::World,
        Self::Nodes,
        Self::Location,
        Self::Rigging,
        Self::Assets,
        Self::Diagnostics,
    ];

    /// Stable persisted workspace id.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::World => "world",
            Self::Nodes => "nodes",
            Self::Location => "location",
            Self::Rigging => "rigging",
            Self::Assets => "assets",
            Self::Diagnostics => "diagnostics",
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
            "assets" => Ok(Self::Assets),
            "diagnostics" => Ok(Self::Diagnostics),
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
            Self::Assets => s.ws_assets,
            Self::Diagnostics => s.ws_diagnostics,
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
            Self::Assets => s.ws_tip_assets,
            Self::Diagnostics => s.ws_tip_diagnostics,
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
            Self::Assets => 4,
            Self::Diagnostics => 5,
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
pub const MAX_GLOBAL_SEARCH_RESULTS: usize = 10;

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
        match workspace {
            Workspace::World => {
                layout.open_panel(outliner)?;
                layout.split_leaf(outliner, SplitDir::Vertical, 0.76, content)?;
                layout.split_leaf(outliner, SplitDir::Horizontal, 0.18, viewport)?;
                layout.split_leaf(viewport, SplitDir::Horizontal, 0.70, inspector)?;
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
            Workspace::Assets => {
                layout.open_panel(content)?;
                layout.split_leaf(content, SplitDir::Horizontal, 0.70, inspector)?;
                layout.focus_panel(content)?;
            }
            Workspace::Diagnostics => {
                layout.open_panel(console)?;
                layout.split_leaf(console, SplitDir::Horizontal, 0.68, inspector)?;
                layout.split_leaf(console, SplitDir::Vertical, 0.62, profiler)?;
                layout.focus_panel(console)?;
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

    /// Serialize into the project JSON representation.
    pub fn to_json(&self) -> Result<JsonValue, String> {
        match self {
            Self::Number(value) => JsonValue::number(*value).map_err(|error| error.to_string()),
            Self::Integer(value) => {
                JsonValue::number(*value as f64).map_err(|error| error.to_string())
            }
            Self::Vector3(value) => {
                let mut items = Vec::with_capacity(3);
                for component in value {
                    items.push(
                        JsonValue::number(f64::from(*component))
                            .map_err(|error| error.to_string())?,
                    );
                }
                Ok(JsonValue::Array(items))
            }
            Self::Bool(value) => Ok(JsonValue::Bool(*value)),
            Self::Text(value) => Ok(JsonValue::string(value)),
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
pub const MAX_CONTENT_SCAN_ENTRIES: usize = 512;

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

/// Editor commands triggered by toolbar buttons and keyboard shortcuts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EditorCommand {
    /// Reset the sample project.
    New,
    /// Load the project file.
    Open,
    /// Save the project file.
    Save,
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
    workspace_layouts: [DockLayout; 6],
    /// Last fitted dock viewport size used to clamp layouts on resize.
    layout_viewport: [f32; 2],
    /// Per-workspace scene selection so switching workspaces preserves context.
    workspace_selections: [SceneSelection; 6],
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
    /// Project file path used by Save/Open/Ctrl+S/Ctrl+L.
    pub project_path: PathBuf,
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
    /// Create a new editor model with the sample graph and default layout.
    #[must_use]
    pub fn new(project_path: PathBuf, content_dir: Option<&Path>) -> Self {
        let location_path = project_path.with_extension("location.native.json");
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
            workspace_selections: [SceneSelection::None; 6],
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
            rigging: RiggingState::new(),
            rig_preview: None,
            last_result: None,
            frame: 0,
            sim_time: 0.0,
            quit: false,
            project_path,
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
        let project_path = model.project_path.display().to_string();
        model.log_info(lang::msg_project_path(lang, &project_path));
        model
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
            | Workspace::Assets
            | Workspace::Diagnostics => {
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
            Workspace::World | Workspace::Nodes => {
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
                        .and_then(|scene| scene.objects.get(index));
                    if let Some(object) = object {
                        let start_transform = object.transform;
                        let start_scale = object.params.scale;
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
            .and_then(|scene| scene.objects.get(drag.object_index));
        let Some(object) = current else {
            self.hover_query = None;
            return false;
        };
        let object_id = object.id.clone();
        let changed = (object.params.scale - drag.start_scale).abs() > 1.0e-6
            || !object.transform.approx_eq(&drag.start_transform, 1.0e-5);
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
            self.hover_query = None;
            self.status = self.lang.s().status_ready.to_string();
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
        if let Some(drag) = self.viewport_drag.take() {
            self.restore_drag_state(&drag);
        }
        self.hover_query = None;
    }

    /// Cancel the active gizmo drag (Esc) restoring the original transform/scale
    /// without recording history or uploading a preview revision.
    pub fn cancel_viewport_drag(&mut self) -> bool {
        let Some(drag) = self.viewport_drag.take() else {
            return false;
        };
        self.restore_drag_state(&drag);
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
            return Err(format!("{}: {error}", lang::msg_transform_invalid(lang)));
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
        let commands: [(EditorCommand, &'static str); 9] = [
            (EditorCommand::New, s.cmd_new),
            (EditorCommand::Open, s.cmd_open),
            (EditorCommand::Save, s.cmd_save),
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
        self.frame = self.frame.saturating_add(1);
        let step = if dt.is_finite() && dt > 0.0 {
            dt.min(0.25)
        } else {
            0.0
        };
        self.sim_time += step;
        self.viewport.advance(step);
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
        self.history
            .next_undo_meta()
            .map(|meta| self.history_meta_label(&meta))
    }

    /// Localized label of the operation that redo would re-apply next.
    #[must_use]
    pub fn next_redo_label(&self) -> Option<String> {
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
        self.history.undo_depth()
    }

    /// Number of committed redo entries.
    #[must_use]
    pub fn history_redo_depth(&self) -> usize {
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
        self.history.can_undo()
    }

    /// Whether a redo entry is currently available.
    #[must_use]
    pub fn history_can_redo(&self) -> bool {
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
        self.workspace_selections = [SceneSelection::None; 6];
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
        self.location =
            LocationState::new(self.project_path.with_extension("location.native.json"));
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
            EditorCommand::New => self.new_project(),
            EditorCommand::Open => self.load_project(),
            EditorCommand::Save => self.save_project(),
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
        if self.outliner_search_active || self.global_search_active || self.viewport_drag.is_some()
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
        self.discard_viewport_drag();
        self.hovered_object = None;
        self.hover_query = None;
        let preset = self.location.preset;
        let seed = self.location.seed;
        let before = EditorSnapshot::Location(self.location_snapshot());
        match self.location.regenerate(preset, seed) {
            Ok(()) => {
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
        self.discard_viewport_drag();
        self.hovered_object = None;
        self.hover_query = None;
        let before = EditorSnapshot::Location(self.location_snapshot());
        match self.location.cycle_preset() {
            Ok(()) => {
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
        self.discard_viewport_drag();
        self.hovered_object = None;
        self.hover_query = None;
        let before = EditorSnapshot::Location(self.location_snapshot());
        match self.location.nudge_seed(delta) {
            Ok(()) => {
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

    /// Save the current native location scene to its JSON path.
    pub fn location_save(&mut self) {
        let path = self.location.path.clone();
        match self.location.save_to(&path) {
            Ok(()) => {
                let text = self.location.last_message.clone();
                self.log_info(&text);
                self.status = text;
            }
            Err(error) => {
                let text =
                    self.location_message("ошибка сохранения локации", "location save failed");
                self.log_error(format!("{text}: {error}"));
                self.status = text;
            }
        }
    }

    /// Load the native location scene from its JSON path.
    pub fn location_load(&mut self) {
        self.discard_viewport_drag();
        self.hovered_object = None;
        self.hover_query = None;
        let path = self.location.path.clone();
        let before = EditorSnapshot::Location(self.location_snapshot());
        match self.location.load_from(&path) {
            Ok(()) => {
                let after = EditorSnapshot::Location(self.location_snapshot());
                if !self.record_edit_or_log(EditorEditKind::LocationLoad, before, after) {
                    return;
                }
                self.sync_location_selection_after_scene_change();
                let text = self.location.last_message.clone();
                self.log_info(&text);
                self.status = text;
            }
            Err(error) => {
                let text = self.location_message("ошибка загрузки локации", "location load failed");
                self.log_error(format!("{text}: {error}"));
                self.status = text;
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

    // -- Project save/load --------------------------------------------------

    /// Save the project to `self.project_path` and log the outcome.
    pub fn save_project(&mut self) {
        let path = self.project_path.clone();
        let path_text = path.display().to_string();
        let lang = self.lang;
        match self.save_to_path(&path) {
            Ok(()) => {
                self.dirty = false;
                self.status = lang::msg_product_saved_status(lang, &path_text);
                self.log_info(lang::msg_project_saved(lang, &path_text));
            }
            Err(error) => {
                self.status = lang.s().status_save_failed.to_string();
                self.log_error(lang::msg_save_failed(lang, &error));
            }
        }
    }

    /// Load the project from `self.project_path` and log the outcome.
    pub fn load_project(&mut self) {
        let path = self.project_path.clone();
        let path_text = path.display().to_string();
        let lang = self.lang;
        match self.load_from_path(&path) {
            Ok(()) => {
                self.dirty = false;
                self.status = lang::msg_project_loaded_status(lang, &path_text);
                self.log_info(lang::msg_project_loaded(lang, &path_text));
            }
            Err(error) => {
                self.status = lang.s().status_load_failed.to_string();
                self.log_error(lang::msg_load_failed(lang, &error));
            }
        }
    }

    /// Serialize the editor project to a pretty JSON string.
    pub fn project_json_string(&self) -> Result<String, String> {
        let value = self.project_to_json()?;
        let lang = self.lang;
        json::to_string_pretty(&value).map_err(|error| {
            lang::msg_with_error(lang, lang.s().err_serialize_project, &error.to_string())
        })
    }

    /// Build the project JSON document.
    pub fn project_to_json(&self) -> Result<JsonValue, String> {
        let lang = self.lang;
        let mut root = JsonValue::object();
        insert_json(
            lang,
            &mut root,
            "schema",
            JsonValue::number(PROJECT_SCHEMA as f64).map_err(|e| e.to_string())?,
        )?;
        insert_json(
            lang,
            &mut root,
            "language",
            JsonValue::string(self.lang.as_str()),
        )?;
        insert_json(
            lang,
            &mut root,
            "theme",
            JsonValue::string(self.theme.as_str()),
        )?;
        insert_json(
            lang,
            &mut root,
            "workspace",
            JsonValue::string(self.workspace.id()),
        )?;
        insert_json(
            lang,
            &mut root,
            "bottom_collapsed",
            JsonValue::Bool(self.bottom_collapsed),
        )?;
        let dock = self
            .dock
            .layout()
            .to_json()
            .map_err(|error| lang::msg_dock_layout_context(lang, &error.to_string()))?;
        insert_json(lang, &mut root, "dock", dock)?;
        let mut workspaces = JsonValue::object();
        for workspace in Workspace::ALL {
            let layout = self.workspace_layout(workspace);
            let value = layout
                .to_json()
                .map_err(|error| lang::msg_dock_layout_context(lang, &error.to_string()))?;
            insert_json(lang, &mut workspaces, workspace.id(), value)?;
        }
        insert_json(lang, &mut root, "workspaces", workspaces)?;
        insert_json(lang, &mut root, "graph", self.graph_to_json()?)?;
        insert_json(lang, &mut root, "viewport", self.viewport_to_json()?)?;
        Ok(root)
    }

    fn graph_to_json(&self) -> Result<JsonValue, String> {
        let lang = self.lang;
        let mut graph = JsonValue::object();
        let mut nodes = Vec::with_capacity(self.node_data.len());
        for (id, data) in &self.node_data {
            let node = self.graph.node(*id).map_err(|error| {
                lang::msg_node_param_context(lang, id.get(), &error.to_string())
            })?;
            let mut record = JsonValue::object();
            insert_json(
                lang,
                &mut record,
                "id",
                JsonValue::number(id.get() as f64).map_err(|e| e.to_string())?,
            )?;
            insert_json(
                lang,
                &mut record,
                "kind",
                JsonValue::string(data.kind.as_str()),
            )?;
            let position = node.position();
            insert_json(
                lang,
                &mut record,
                "position",
                vector_json(&[position[0], position[1]])?,
            )?;
            let mut params = JsonValue::object();
            for spec in data.kind.param_specs() {
                let value = data.params.get(spec.name).ok_or_else(|| {
                    lang::msg_project_parameter_missing(lang, id.get(), spec.name)
                })?;
                insert_json(lang, &mut params, spec.name, value.to_json()?)?;
            }
            insert_json(lang, &mut record, "parameters", params)?;
            nodes.push(record);
        }
        let mut links = Vec::new();
        for link in self.graph.links() {
            let mut record = JsonValue::object();
            insert_json(
                lang,
                &mut record,
                "from_node",
                JsonValue::number(link.from().node.get() as f64).map_err(|e| e.to_string())?,
            )?;
            insert_json(
                lang,
                &mut record,
                "from_port",
                JsonValue::number(f64::from(link.from().port)).map_err(|e| e.to_string())?,
            )?;
            insert_json(
                lang,
                &mut record,
                "to_node",
                JsonValue::number(link.to().node.get() as f64).map_err(|e| e.to_string())?,
            )?;
            insert_json(
                lang,
                &mut record,
                "to_port",
                JsonValue::number(f64::from(link.to().port)).map_err(|e| e.to_string())?,
            )?;
            links.push(record);
        }
        insert_json(lang, &mut graph, "nodes", JsonValue::Array(nodes))?;
        insert_json(lang, &mut graph, "links", JsonValue::Array(links))?;
        Ok(graph)
    }

    fn viewport_to_json(&self) -> Result<JsonValue, String> {
        let lang = self.lang;
        let mut viewport = JsonValue::object();
        insert_json(
            lang,
            &mut viewport,
            "yaw",
            JsonValue::number(f64::from(self.viewport.yaw)).map_err(|e| e.to_string())?,
        )?;
        insert_json(
            lang,
            &mut viewport,
            "pitch",
            JsonValue::number(f64::from(self.viewport.pitch)).map_err(|e| e.to_string())?,
        )?;
        insert_json(
            lang,
            &mut viewport,
            "distance",
            JsonValue::number(f64::from(self.viewport.distance)).map_err(|e| e.to_string())?,
        )?;
        insert_json(
            lang,
            &mut viewport,
            "target",
            vector_json(&self.viewport.target)?,
        )?;
        insert_json(
            lang,
            &mut viewport,
            "running",
            JsonValue::Bool(self.viewport.running),
        )?;
        insert_json(
            lang,
            &mut viewport,
            "paused",
            JsonValue::Bool(self.viewport.paused),
        )?;
        insert_json(
            lang,
            &mut viewport,
            "phase",
            JsonValue::number(f64::from(self.viewport.phase)).map_err(|e| e.to_string())?,
        )?;
        insert_json(
            lang,
            &mut viewport,
            "mesh_shape",
            JsonValue::string(self.viewport.mesh_shape.as_str()),
        )?;
        insert_json(
            lang,
            &mut viewport,
            "texture_preview",
            JsonValue::string(self.viewport.texture_preview.as_str()),
        )?;
        Ok(viewport)
    }

    /// Parse and validate a project JSON document without mutating any editor.
    #[cfg(test)]
    pub fn parse_project_json(root: &JsonValue) -> Result<LoadedProject, String> {
        Self::parse_project_json_for(root, Lang::Ru)
    }

    /// Parse and validate a project JSON document with a fallback error locale.
    pub fn parse_project_json_for(
        root: &JsonValue,
        error_lang: Lang,
    ) -> Result<LoadedProject, String> {
        check_keys_optional(
            root,
            &["schema", "theme", "dock", "graph", "viewport"],
            &["language", "workspace", "bottom_collapsed", "workspaces"],
            "project",
            error_lang,
        )?;
        let schema = json_u64(
            require_field(root, "schema", "project", error_lang)?,
            "project.schema",
            error_lang,
        )?;
        if schema != PROJECT_SCHEMA {
            return Err(lang::msg_unsupported_schema(error_lang, schema));
        }
        let lang = match root.get("language") {
            Some(value) => {
                let text = json_str(value, "project.language", error_lang)?;
                Lang::parse(text)?
            }
            None => Lang::Ru,
        };
        let theme = ThemeMode::parse_for(
            json_str(
                require_field(root, "theme", "project", error_lang)?,
                "project.theme",
                error_lang,
            )?,
            lang,
        )?;
        let workspace = match root.get("workspace") {
            Some(value) => {
                let text = json_str(value, "project.workspace", lang)?;
                Workspace::parse_for(text, lang)?
            }
            None => Workspace::World,
        };
        let bottom_collapsed = match root.get("bottom_collapsed") {
            Some(value) => json_bool(value, "project.bottom_collapsed", lang)?,
            None => false,
        };
        let dock_value = require_field(root, "dock", "project", error_lang)?;
        let dock_layout = DockLayout::from_json(dock_value)
            .map_err(|error| lang::msg_dock_layout_context(lang, &error.to_string()))?;
        dock_layout
            .validate()
            .map_err(|error| lang::msg_dock_layout_context(lang, &error.to_string()))?;
        let mut workspace_layouts = Workspace::ALL.map(default_workspace_layout);
        let mut active_in_map = false;
        if let Some(value) = root.get("workspaces") {
            let Some(entries) = value.as_object() else {
                return Err(lang::msg_json_expected_object(lang, "project.workspaces"));
            };
            for (key, entry) in entries {
                let parsed_workspace = Workspace::parse_for(key, lang)?;
                let layout = DockLayout::from_json(entry)
                    .map_err(|error| lang::msg_dock_layout_context(lang, &error.to_string()))?;
                layout
                    .validate()
                    .map_err(|error| lang::msg_dock_layout_context(lang, &error.to_string()))?;
                if parsed_workspace == workspace {
                    active_in_map = true;
                }
                workspace_layouts[parsed_workspace.index()] = layout;
            }
        }
        if !active_in_map {
            workspace_layouts[workspace.index()] = dock_layout.clone();
        }
        let (graph, node_data) =
            parse_graph(require_field(root, "graph", "project", error_lang)?, lang)?;
        let viewport = parse_viewport(
            require_field(root, "viewport", "project", error_lang)?,
            lang,
        )?;
        let dock = DockUiState::with_config_and_style(
            dock_layout,
            DockUiConfig::default(),
            dock_style(theme),
        )
        .map_err(|error| lang::msg_dock_layout_context(lang, &error.to_string()))?;
        Ok(LoadedProject {
            lang,
            theme,
            dock,
            workspace,
            workspace_layouts,
            bottom_collapsed,
            graph,
            node_data,
            viewport,
        })
    }

    /// Replace the editor state from a validated project document.
    pub fn apply_project(&mut self, loaded: LoadedProject) {
        self.lang = loaded.lang;
        self.theme = loaded.theme;
        self.workspace = loaded.workspace;
        self.workspace_layouts = loaded.workspace_layouts;
        self.workspace_selections = [SceneSelection::None; 6];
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

    /// Serialize and write the project to `path`.
    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        let lang = self.lang;
        if path.as_os_str().is_empty() {
            return Err(lang.s().err_project_path_empty.to_string());
        }
        let text = self.project_json_string()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let parent_text = parent.display().to_string();
                fs::create_dir_all(parent).map_err(|error| {
                    lang::msg_create_project_folder(lang, &parent_text, &error.to_string())
                })?;
            }
        }
        let path_text = path.display().to_string();
        fs::write(path, text)
            .map_err(|error| lang::msg_write_file(lang, &path_text, &error.to_string()))
    }

    /// Read, validate, and apply a project file transactionally.
    pub fn load_from_path(&mut self, path: &Path) -> Result<(), String> {
        let lang = self.lang;
        let path_text = path.display().to_string();
        let text = fs::read_to_string(path)
            .map_err(|error| lang::msg_read_file(lang, &path_text, &error.to_string()))?;
        let root = json::parse(&text)
            .map_err(|error| lang::msg_parse_file(lang, &path_text, &error.to_string()))?;
        let loaded = Self::parse_project_json_for(&root, lang)?;
        self.apply_project(loaded);
        Ok(())
    }
}

/// Validated project contents ready to commit to an [`EditorModel`].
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
    pub workspace_layouts: [DockLayout; 6],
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
        Workspace::World | Workspace::Location | Workspace::Rigging => {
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

fn insert_json(
    lang: Lang,
    object: &mut JsonValue,
    key: &str,
    value: JsonValue,
) -> Result<(), String> {
    object
        .insert(key, value)
        .map_err(|error| lang::msg_json_field(lang, key, &error.to_string()))
}

fn vector_json(values: &[f32]) -> Result<JsonValue, String> {
    let mut items = Vec::with_capacity(values.len());
    for value in values {
        items.push(JsonValue::number(f64::from(*value)).map_err(|error| error.to_string())?);
    }
    Ok(JsonValue::Array(items))
}

fn check_keys_optional(
    value: &JsonValue,
    required: &[&str],
    optional: &[&str],
    context: &str,
    lang: Lang,
) -> Result<(), String> {
    let object = value
        .as_object()
        .ok_or_else(|| lang::msg_json_expected_object(lang, context))?;
    for (key, _) in object {
        if !required.contains(&key.as_str()) && !optional.contains(&key.as_str()) {
            return Err(lang::msg_json_unknown_field(lang, context, key));
        }
    }
    for key in required {
        if value.get(key).is_none() {
            return Err(lang::msg_json_missing_field(lang, context, key));
        }
    }
    Ok(())
}

fn check_keys(
    value: &JsonValue,
    expected: &[&str],
    context: &str,
    lang: Lang,
) -> Result<(), String> {
    check_keys_optional(value, expected, &[], context, lang)
}

fn require_field<'a>(
    value: &'a JsonValue,
    key: &str,
    context: &str,
    lang: Lang,
) -> Result<&'a JsonValue, String> {
    value
        .get(key)
        .ok_or_else(|| lang::msg_json_missing_field(lang, context, key))
}

fn json_f64(value: &JsonValue, context: &str, lang: Lang) -> Result<f64, String> {
    match value {
        JsonValue::Number(number) if number.is_finite() => Ok(*number),
        _ => Err(lang::msg_json_expected_number(lang, context)),
    }
}

fn json_f32(value: &JsonValue, context: &str, lang: Lang) -> Result<f32, String> {
    let number = json_f64(value, context, lang)?;
    let converted = number as f32;
    if converted.is_finite() {
        Ok(converted)
    } else {
        Err(lang::msg_json_out_of_range(lang, context))
    }
}

fn json_u64(value: &JsonValue, context: &str, lang: Lang) -> Result<u64, String> {
    value
        .as_u64()
        .ok_or_else(|| lang::msg_json_expected_u64(lang, context))
}

fn json_bool(value: &JsonValue, context: &str, lang: Lang) -> Result<bool, String> {
    match value {
        JsonValue::Bool(flag) => Ok(*flag),
        _ => Err(lang::msg_json_expected_bool(lang, context)),
    }
}

fn json_str<'a>(value: &'a JsonValue, context: &str, lang: Lang) -> Result<&'a str, String> {
    value
        .as_str()
        .ok_or_else(|| lang::msg_json_expected_string(lang, context))
}

fn json_f32_array<const N: usize>(
    value: &JsonValue,
    context: &str,
    lang: Lang,
) -> Result<[f32; N], String> {
    let array = value
        .as_array()
        .ok_or_else(|| lang::msg_json_expected_array(lang, context, N))?;
    if array.len() != N {
        return Err(lang::msg_json_array_len(lang, context, N, array.len()));
    }
    let mut out = [0.0_f32; N];
    for (index, item) in array.iter().enumerate() {
        out[index] = json_f32(item, context, lang)?;
    }
    Ok(out)
}

type NodeRecord = (u64, NodeKind, [f32; 2], BTreeMap<String, ParamValue>);

fn parse_graph(
    value: &JsonValue,
    lang: Lang,
) -> Result<(NodeEditor, BTreeMap<EditorNodeId, EditorNodeData>), String> {
    check_keys(value, &["nodes", "links"], "graph", lang)?;
    let nodes = require_field(value, "nodes", "graph", lang)?
        .as_array()
        .ok_or_else(|| lang::msg_json_expected_array_plain(lang, "graph.nodes"))?;
    let links = require_field(value, "links", "graph", lang)?
        .as_array()
        .ok_or_else(|| lang::msg_json_expected_array_plain(lang, "graph.links"))?;
    if nodes.len() > MAX_PROJECT_NODES {
        return Err(lang::msg_graph_nodes_limit(
            lang,
            nodes.len(),
            MAX_PROJECT_NODES,
        ));
    }
    if links.len() > MAX_PROJECT_LINKS {
        return Err(lang::msg_graph_links_limit(
            lang,
            links.len(),
            MAX_PROJECT_LINKS,
        ));
    }
    let mut records: Vec<NodeRecord> = Vec::new();
    for record in nodes {
        check_keys(
            record,
            &["id", "kind", "position", "parameters"],
            "graph node",
            lang,
        )?;
        let id = json_u64(
            require_field(record, "id", "graph node", lang)?,
            "graph node id",
            lang,
        )?;
        if id == 0 {
            return Err(lang::msg_graph_node_id_zero(lang));
        }
        if records.iter().any(|(existing, ..)| *existing == id) {
            return Err(lang::msg_graph_node_id_duplicate(lang, id));
        }
        let kind = NodeKind::parse_for(
            json_str(
                require_field(record, "kind", "graph node", lang)?,
                "graph node kind",
                lang,
            )?,
            lang,
        )?;
        let position = json_f32_array::<2>(
            require_field(record, "position", "graph node", lang)?,
            "graph node position",
            lang,
        )?;
        let params_value = require_field(record, "parameters", "graph node", lang)?;
        let params_object = params_value
            .as_object()
            .ok_or_else(|| lang::msg_graph_node_params_expected_object(lang))?;
        let mut params = BTreeMap::new();
        for (name, raw) in params_object {
            let spec = kind
                .param_spec(name)
                .ok_or_else(|| lang::msg_graph_node_unknown_param(lang, id, name))?;
            let parsed = parse_param_value(spec, raw, id, lang)?;
            validate_param(spec, &parsed, lang)
                .map_err(|error| lang::msg_graph_node_context(lang, id, &error))?;
            params.insert(name.clone(), parsed);
        }
        for spec in kind.param_specs() {
            if !params.contains_key(spec.name) {
                return Err(lang::msg_graph_node_missing_param(lang, id, spec.name));
            }
        }
        records.push((id, kind, position, params));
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
    for record in links {
        check_keys(
            record,
            &["from_node", "from_port", "to_node", "to_port"],
            "graph link",
            lang,
        )?;
        let from_old = json_u64(
            require_field(record, "from_node", "graph link", lang)?,
            "graph link from_node",
            lang,
        )?;
        let to_old = json_u64(
            require_field(record, "to_node", "graph link", lang)?,
            "graph link to_node",
            lang,
        )?;
        let from_port = u32::try_from(json_u64(
            require_field(record, "from_port", "graph link", lang)?,
            "graph link from_port",
            lang,
        )?)
        .map_err(|_| lang::msg_graph_link_port_out_of_range(lang, "from_port"))?;
        let to_port = u32::try_from(json_u64(
            require_field(record, "to_port", "graph link", lang)?,
            "graph link to_port",
            lang,
        )?)
        .map_err(|_| lang::msg_graph_link_port_out_of_range(lang, "to_port"))?;
        let from_node = id_map
            .get(&from_old)
            .copied()
            .ok_or_else(|| lang::msg_graph_link_unknown_node(lang, from_old))?;
        let to_node = id_map
            .get(&to_old)
            .copied()
            .ok_or_else(|| lang::msg_graph_link_unknown_node(lang, to_old))?;
        editor
            .connect(
                PortRef {
                    node: from_node,
                    port: from_port,
                    direction: PortDirection::Output,
                },
                PortRef {
                    node: to_node,
                    port: to_port,
                    direction: PortDirection::Input,
                },
            )
            .map_err(|error| lang::msg_graph_link_context(lang, &error.to_string()))?;
    }
    Ok((editor, node_data))
}

fn parse_param_value(
    spec: &ParamSpec,
    raw: &JsonValue,
    node_id: u64,
    lang: Lang,
) -> Result<ParamValue, String> {
    let context = lang::msg_param_context(lang, node_id, spec.name);
    match spec.control {
        ParamControl::Float { .. } | ParamControl::Unit => {
            Ok(ParamValue::Number(json_f64(raw, &context, lang)?))
        }
        ParamControl::Integer { .. } => {
            let value = json_u64(raw, &context, lang)?;
            let value =
                i64::try_from(value).map_err(|_| lang::msg_param_integer_range(lang, &context))?;
            Ok(ParamValue::Integer(value))
        }
        ParamControl::Vec3Unit => Ok(ParamValue::Vector3(json_f32_array::<3>(
            raw, &context, lang,
        )?)),
        ParamControl::Bool => Ok(ParamValue::Bool(json_bool(raw, &context, lang)?)),
        ParamControl::TextCycle(_) => {
            Ok(ParamValue::Text(json_str(raw, &context, lang)?.to_string()))
        }
    }
}

fn parse_viewport(value: &JsonValue, lang: Lang) -> Result<ViewportState, String> {
    check_keys(
        value,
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
    let yaw = json_f32(
        require_field(value, "yaw", "viewport", lang)?,
        "viewport.yaw",
        lang,
    )?;
    let pitch = json_f32(
        require_field(value, "pitch", "viewport", lang)?,
        "viewport.pitch",
        lang,
    )?;
    if !(-1.25..=1.45).contains(&pitch) {
        return Err(lang::msg_viewport_range(lang, "viewport.pitch", pitch));
    }
    let distance = json_f32(
        require_field(value, "distance", "viewport", lang)?,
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
    let target = json_f32_array::<3>(
        require_field(value, "target", "viewport", lang)?,
        "viewport.target",
        lang,
    )?;
    if target.iter().any(|component| component.abs() > 100.0) {
        return Err(lang::msg_viewport_target_range(lang));
    }
    let running = json_bool(
        require_field(value, "running", "viewport", lang)?,
        "viewport.running",
        lang,
    )?;
    let paused = json_bool(
        require_field(value, "paused", "viewport", lang)?,
        "viewport.paused",
        lang,
    )?;
    let phase = json_f32(
        require_field(value, "phase", "viewport", lang)?,
        "viewport.phase",
        lang,
    )?;
    let mesh_shape = MeshShape::parse_for(
        json_str(
            require_field(value, "mesh_shape", "viewport", lang)?,
            "viewport.mesh_shape",
            lang,
        )?,
        lang,
    )?;
    let texture_preview = TexturePreview::parse_for(
        json_str(
            require_field(value, "texture_preview", "viewport", lang)?,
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
            "3tone_editor_test_{}_{}_{}.json",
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
        assert!(saved_text.contains("\"schema\": 1"));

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
            loaded.dock.layout().to_json_str().unwrap(),
            model.dock.layout().to_json_str().unwrap()
        );
        assert_eq!(
            loaded.project_json_string().unwrap(),
            model.project_json_string().unwrap()
        );

        // Full document round-trip through the exact same JSON text.
        let text = model.project_json_string().unwrap();
        let parsed = json::parse(&text).unwrap();
        let project = EditorModel::parse_project_json(&parsed).unwrap();
        assert_eq!(project.node_data.len(), model.node_data.len());

        // Corruptions are rejected without mutating the loaded model.
        let before = loaded.project_json_string().unwrap();
        let mut bad = json::parse(&text).unwrap();
        if let JsonValue::Object(entries) = &mut bad {
            for (key, value) in entries.iter_mut() {
                if key == "schema" {
                    *value = JsonValue::String("1".to_string());
                }
            }
        }
        assert!(EditorModel::parse_project_json(&bad).is_err());
        assert_eq!(loaded.project_json_string().unwrap(), before);
        let mut bad_kind = json::parse(&text).unwrap();
        let mut broken = false;
        if let JsonValue::Object(entries) = &mut bad_kind {
            for (key, value) in entries.iter_mut() {
                if key == "graph" {
                    if let JsonValue::Object(graph_entries) = value {
                        for (gkey, gvalue) in graph_entries.iter_mut() {
                            if gkey == "nodes" {
                                *gvalue =
                                    JsonValue::Array(vec![JsonValue::String("bad".to_string())]);
                                broken = true;
                            }
                        }
                    }
                }
            }
        }
        assert!(broken);
        assert!(EditorModel::parse_project_json(&bad_kind).is_err());
        // Missing file fails cleanly.
        assert!(loaded.load_from_path(&temp_path("missing")).is_err());
        let _ = fs::remove_file(&path);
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
        let mut model = model();
        model.project_path = temp_path("shortcut");
        // Ctrl+S saves, Ctrl+L loads.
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
        assert!(model.project_path.exists());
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
        let _ = fs::remove_file(&model.project_path);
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
        ); 6] = [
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
        assert_eq!(all.len(), MAX_GLOBAL_SEARCH_RESULTS);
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
    fn workspace_layouts_and_collapsed_flag_persist_in_project_json() {
        let guard = TempDirGuard::new("workspaces");
        let path = guard.path.join("рабочие_пространства.json");
        let mut model = EditorModel::new(path.clone(), None);
        assert!(model.switch_workspace(Workspace::Nodes));
        model.close_panel(Panel::Profiler);
        assert!(!model.dock.layout().is_open(Panel::Profiler.id()));
        assert!(model.switch_workspace(Workspace::World));
        assert!(model.toggle_bottom_panel());
        assert!(model.bottom_collapsed);
        let text = model.project_json_string().unwrap();
        let parsed = json::parse(&text).unwrap();
        let loaded = EditorModel::parse_project_json(&parsed).unwrap();
        let mut loaded_model = EditorModel::new(guard.path.join("other.json"), None);
        loaded_model.apply_project(loaded);
        assert_eq!(loaded_model.workspace, Workspace::World);
        assert!(loaded_model.bottom_collapsed);
        assert_eq!(loaded_model.project_json_string().unwrap(), text);
        assert_eq!(
            loaded_model.dock.layout().to_json_str().unwrap(),
            model.dock.layout().to_json_str().unwrap()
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

        // Legacy projects without workspace fields load into the Model workspace.
        let mut legacy = json::parse(&text).unwrap();
        if let JsonValue::Object(entries) = &mut legacy {
            entries.retain(|(key, _)| {
                key != "workspace" && key != "workspaces" && key != "bottom_collapsed"
            });
        }
        let legacy_loaded = EditorModel::parse_project_json(&legacy).unwrap();
        assert_eq!(legacy_loaded.workspace, Workspace::World);
        assert!(!legacy_loaded.bottom_collapsed);
        assert_eq!(
            legacy_loaded.dock.layout().to_json_str().unwrap(),
            model.dock.layout().to_json_str().unwrap()
        );

        // Unknown workspace ids are rejected transactionally.
        let mut invalid = json::parse(&text).unwrap();
        if let JsonValue::Object(entries) = &mut invalid {
            for (key, value) in entries.iter_mut() {
                if key == "workspace" {
                    *value = JsonValue::String("unknown".to_string());
                }
            }
        }
        let error = match EditorModel::parse_project_json(&invalid) {
            Ok(_) => panic!("invalid workspace id must be rejected"),
            Err(error) => error,
        };
        assert!(error.contains("рабочее пространство") || error.contains("workspace"));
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
    fn language_toggle_persists_optional_field_and_old_projects_default_to_russian() {
        let guard = TempDirGuard::new("lang");
        let path = guard.path.join("проект_3tone.json");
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
        let saved = model.project_json_string().unwrap();
        assert!(saved.contains("\"language\": \"en\""));
        assert!(saved.contains("\"schema\": 1"));
        model.save_to_path(&path).unwrap();
        let mut loaded = EditorModel::new(guard.path.join("other.json"), None);
        loaded.load_from_path(&path).unwrap();
        assert_eq!(loaded.lang, Lang::En);
        assert_eq!(loaded.status, "ready");
        assert_eq!(Panel::Viewport.title(loaded.lang), "Viewport");
        assert_eq!(loaded.project_json_string().unwrap(), saved);

        // Old projects without a `language` field load with Russian default.
        let mut legacy = json::parse(&saved).unwrap();
        if let JsonValue::Object(entries) = &mut legacy {
            entries.retain(|(key, _)| key != "language");
        }
        let legacy_text = json::to_string_pretty(&legacy).unwrap();
        assert!(!legacy_text.contains("\"language\""));
        let legacy_path = guard.path.join("старый_проект.json");
        fs::write(&legacy_path, &legacy_text).unwrap();
        let mut legacy_model = EditorModel::new(guard.path.join("legacy_out.json"), None);
        legacy_model.set_language(Lang::En);
        legacy_model.load_from_path(&legacy_path).unwrap();
        assert_eq!(legacy_model.lang, Lang::Ru);
        assert_eq!(legacy_model.status, "готов");
        assert_eq!(
            legacy_model.dock.layout().to_json_str().unwrap(),
            loaded.dock.layout().to_json_str().unwrap()
        );

        // Invalid language codes are rejected transactionally.
        let mut invalid = json::parse(&legacy_text).unwrap();
        if let JsonValue::Object(entries) = &mut invalid {
            entries.push(("language".to_string(), JsonValue::String("xx".to_string())));
        }
        let before = legacy_model.project_json_string().unwrap();
        assert!(legacy_model.load_from_path(&legacy_path).is_ok());
        let invalid_text = json::to_string_pretty(&invalid).unwrap();
        fs::write(&legacy_path, invalid_text).unwrap();
        let error = legacy_model.load_from_path(&legacy_path).unwrap_err();
        assert!(error.contains("язык") || error.contains("language"));
        assert_eq!(legacy_model.project_json_string().unwrap(), before);
    }

    #[test]
    fn cyrillic_project_path_round_trip_in_temp_opencode() {
        let guard = TempDirGuard::new("project_path");
        let nested = guard.path.join("Папка проекта");
        let path = nested.join("проект_3tone.json");
        let mut model = EditorModel::new(path.clone(), None);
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
        assert!(text.contains("\"schema\": 1"));
        assert!(text.contains("\"language\": \"ru\""));
        assert!(!text.is_empty());

        model.save_project();
        assert_eq!(model.status, format!("сохранено {}", path.display()));
        assert!(model
            .console
            .entries()
            .any(|entry| entry.text.contains("проект сохранён")
                && entry.text.contains("проект_3tone.json")));

        let mut loaded = EditorModel::new(guard.path.join("другой_проект.json"), None);
        loaded.set_language(Lang::En);
        loaded.load_from_path(&path).unwrap();
        assert_eq!(loaded.lang, Lang::Ru);
        assert_eq!(loaded.theme, ThemeMode::Light);
        assert_eq!(
            loaded.project_json_string().unwrap(),
            model.project_json_string().unwrap()
        );

        loaded.project_path = path.clone();
        loaded.load_project();
        assert_eq!(loaded.status, format!("загружено {}", path.display()));
        assert!(loaded
            .console
            .entries()
            .any(|entry| entry.text.contains("проект загружен")
                && entry.text.contains("проект_3tone.json")));

        let empty = loaded.save_to_path(Path::new(""));
        assert!(empty.is_err());
        // Missing Cyrillic file fails cleanly with a localized error.
        let missing = guard.path.join("нет_файла.json");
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
        let baseline = model.project_json_string().unwrap();
        assert_eq!(model.history_undo_depth(), 0);
        assert!(!model.history_can_undo());
        assert!(!model.history_can_redo());

        let added = model.add_node(NodeKind::Gain).unwrap();
        assert!(model.graph.node(added).is_ok());
        let after_add = model.project_json_string().unwrap();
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
        let before_bad = model.project_json_string().unwrap();
        assert!(model
            .set_node_param(speed, "value", ParamValue::Number(99.0))
            .is_err());
        assert!(model
            .set_node_param(speed, "missing", ParamValue::Number(1.0))
            .is_err());
        assert_eq!(model.history_undo_depth(), 1);
        assert_eq!(model.project_json_string().unwrap(), before_bad);

        model
            .set_node_param(speed, "value", ParamValue::Number(0.25))
            .unwrap();
        let after_param = model.project_json_string().unwrap();
        assert_eq!(model.history_undo_depth(), 2);

        let undone = model.undo().unwrap();
        assert_eq!(undone.kind, "graph.set_param");
        assert_eq!(model.project_json_string().unwrap(), after_add);
        let undone = model.undo().unwrap();
        assert_eq!(undone.id.get(), 1);
        assert_eq!(model.project_json_string().unwrap(), baseline);
        assert_eq!(model.history_undo_depth(), 0);
        assert_eq!(model.history_redo_depth(), 2);
        assert_eq!(model.undo().unwrap_err(), HistoryError::NothingToUndo);
        assert_eq!(model.project_json_string().unwrap(), baseline);

        model.redo().unwrap();
        assert_eq!(model.project_json_string().unwrap(), after_add);
        let redone = model.redo().unwrap();
        assert_eq!(redone.id.get(), 2);
        assert_eq!(model.project_json_string().unwrap(), after_param);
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
        let fresh_baseline = fresh.project_json_string().unwrap();
        let extra = fresh.add_node(NodeKind::NoiseTexture).unwrap();
        fresh.graph.select_only_node(extra).unwrap();
        assert_eq!(fresh.delete_selection(), 1);
        assert!(fresh.graph.node(extra).is_err());
        fresh.undo().unwrap();
        assert!(fresh.graph.node(extra).is_ok());
        fresh.undo().unwrap();
        assert_eq!(fresh.project_json_string().unwrap(), fresh_baseline);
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
        let baseline_json = baseline_scene.to_json_pretty().unwrap();
        let initial_preset = model.location.preset;
        let initial_seed = model.location.seed;

        model.location_adjust_selected(LocationParamField::Scale, 1.25);
        assert_eq!(model.history_undo_depth(), 1);
        assert!((model.location.selected_object().unwrap().params.scale - 1.25).abs() < 1e-6);
        let after_adjust = model.location.scene.clone().unwrap();
        model.undo().unwrap();
        assert_eq!(model.location.scene.as_ref().unwrap(), &baseline_scene);
        assert_eq!(
            model.location.scene().unwrap().to_json_pretty().unwrap(),
            baseline_json
        );
        model.redo().unwrap();
        assert_eq!(model.location.scene.as_ref().unwrap(), &after_adjust);

        let depth = model.history_undo_depth();
        model.location_adjust_selected(LocationParamField::Scale, 100.0);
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
        let baseline_graph = model.project_json_string().unwrap();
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
        assert_eq!(model.project_json_string().unwrap(), baseline_graph);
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
        let graph_before = model.project_json_string().unwrap();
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
        assert_eq!(model.project_json_string().unwrap(), graph_before);
        assert!(model.graph.node(nested).is_err());
    }

    #[test]
    fn history_empty_and_cancelled_batches_validate_state_and_limits() {
        let mut model = model();
        let baseline_graph = model.project_json_string().unwrap();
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
        assert_ne!(model.project_json_string().unwrap(), baseline_graph);
        model.cancel_history_batch().unwrap();
        assert_eq!(model.project_json_string().unwrap(), baseline_graph);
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
        let baseline = model.project_json_string().unwrap();
        let _ = model.add_node(NodeKind::Gain).unwrap();
        let after_add = model.project_json_string().unwrap();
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
        assert_eq!(model.project_json_string().unwrap(), baseline);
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
        assert_eq!(model.project_json_string().unwrap(), after_add);
        model.handle_shortcuts(&ctrl_z);
        assert_eq!(model.project_json_string().unwrap(), baseline);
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
        assert_eq!(model.project_json_string().unwrap(), after_add);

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
            model.set_selected_object_scale(100.0),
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
        model.set_selected_object_scale(7.99).unwrap();
        model.nudge_selected_object_scale(1.0).unwrap();
        assert!((model.selection_transform().unwrap().scale[0] - 8.0).abs() < 1.0e-4);
        model.set_selected_object_scale(0.21).unwrap();
        model.nudge_selected_object_scale(-1.0).unwrap();
        assert!((model.selection_transform().unwrap().scale[0] - 0.2).abs() < 1.0e-4);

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
        assert!((model.selection_transform().unwrap().scale[0] - 0.21).abs() < 1.0e-4);
        model.undo().unwrap();
        assert!((model.selection_transform().unwrap().scale[0] - 8.0).abs() < 1.0e-4);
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
        let saved_text = fs::read_to_string(&path).unwrap();
        assert!(saved_text.contains(&object_id));
        assert!(
            threetone::native_scene::NativeScene::from_json_str(&saved_text).is_ok(),
            "saved location must be a valid NativeScene"
        );

        // Mutate state and load the saved file back.
        model.set_selected_object_position(0, -2.0).unwrap();
        model.location_load();
        let object = &model.location.scene().unwrap().objects[0];
        assert!((object.transform.apply_point([0.0, 0.0, 0.0]).unwrap()[0] - 1.25).abs() < 1.0e-4);
        assert!((object.params.scale - expected_scale).abs() < 1.0e-6);
        assert!(object.transform.approx_eq(&expected_transform, 1.0e-4));

        // Saving over an existing file replaces it atomically with valid JSON.
        model.set_selected_object_position(0, 2.5).unwrap();
        model.location_save();
        let overwritten = fs::read_to_string(&path).unwrap();
        assert!(threetone::native_scene::NativeScene::from_json_str(&overwritten).is_ok());
        assert!(overwritten.contains(&object_id));

        // Invalid scenes are rejected before touching the destination file.
        fs::write(&path, "keep-existing").unwrap();
        if let Some(scene) = model.location.scene.as_mut() {
            scene.objects[0].params.scale = f32::NAN;
        }
        let error = model.location.save_to(&path).unwrap_err();
        assert!(!error.is_empty());
        assert_eq!(fs::read_to_string(&path).unwrap(), "keep-existing");
        let _ = fs::remove_file(&path);
    }
}
