//! Deterministic, headless editor model for the 3Tone universal editor.
//!
//! The model owns the dock layout, the node-graph document (using
//! [`threetone::ui_node_editor::NodeEditor`] for geometry/selection/interaction),
//! node parameters, console log, content browser, viewport camera/animation state,
//! project persistence (own [`threetone::json`] schema), graph validation/run
//! through the real engine [`Graph`]/[`Executor`]/[`Value`] runtime, and a
//! bounded transactional undo/redo [`CommandHistory`] for editor edits
//! (graph, location, mesh/material preview, rigging).

use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};

use threetone::assets::TextureAsset;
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
use crate::rigging::{Joint, RigError, RiggingState, Weight};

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
}

impl Panel {
    /// Panel order used by digit shortcuts 1..6, F6 and the View menu.
    pub const ALL: [Self; 7] = [
        Self::Viewport,
        Self::NodeGraph,
        Self::Inspector,
        Self::Console,
        Self::Content,
        Self::Profiler,
        Self::Location,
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
        }
    }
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

/// Default starting dock layout: Viewport over Node Graph on the left,
/// Inspector over Console with Content/Profiler tabs on the right.
pub fn default_layout() -> DockLayout {
    fn build() -> Result<DockLayout, DockError> {
        let mut layout = DockLayout::new();
        let viewport = Panel::Viewport.id();
        let node_graph = Panel::NodeGraph.id();
        let inspector = Panel::Inspector.id();
        let console = Panel::Console.id();
        let content = Panel::Content.id();
        let profiler = Panel::Profiler.id();
        let location = Panel::Location.id();
        layout.open_panel(viewport)?;
        layout.split_leaf(viewport, SplitDir::Horizontal, 0.56, inspector)?;
        layout.split_leaf(viewport, SplitDir::Vertical, 0.60, node_graph)?;
        layout.split_leaf(inspector, SplitDir::Vertical, 0.42, console)?;
        layout.split_leaf(console, SplitDir::Vertical, 0.44, profiler)?;
        layout.open_panel(content)?;
        layout.open_panel(location)?;
        Ok(layout)
    }
    match build() {
        Ok(layout) => layout,
        Err(_) => DockLayout::new(),
    }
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

/// Complete headless editor state.
pub struct EditorModel {
    /// Docked panel layout and dock drag state.
    pub dock: DockUiState,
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
        let dock = match DockUiState::with_config_and_style(
            default_layout(),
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
            last_result: None,
            frame: 0,
            sim_time: 0.0,
            quit: false,
            project_path,
            dirty: false,
            status: lang.s().status_ready.to_string(),
            palette_index: 0,
            history: CommandHistory::new(),
            last_auto_error: None,
            content_dir_display,
        };
        model.reset_sample_graph();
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

    #[allow(dead_code)] // Rigging snapshot API is exposed ahead of rigging panel wiring.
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
    }

    pub(crate) fn restore_viewport_snapshot(&mut self, snapshot: ViewportSnapshot) {
        self.viewport.mesh_shape = snapshot.mesh_shape;
        self.viewport.texture_preview = snapshot.texture_preview;
    }

    pub(crate) fn restore_rigging_snapshot(&mut self, snapshot: &RiggingState) {
        self.rigging.clone_from(snapshot);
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
    #[allow(dead_code)] // Public tooling API; batch gestures are exercised by tests.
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
    #[allow(dead_code)] // Public tooling API; composite UI gestures call this later.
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
    #[allow(dead_code)] // Public tooling API; composite UI gestures call this later.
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
    #[allow(dead_code)] // Public tooling API; composite UI gestures call this later.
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
        let layout = default_layout();
        match DockUiState::with_config_and_style(
            layout,
            DockUiConfig::default(),
            dock_style(ThemeMode::Dark),
        ) {
            Ok(state) => self.dock = state,
            Err(error) => self.log_error(lang::msg_with_error(
                self.lang,
                self.lang.s().err_dock_reset,
                &error.to_string(),
            )),
        }
        self.theme = ThemeMode::Dark;
        self.viewport = ViewportState {
            applied: AppliedScene::with_defaults(self.lang),
            ..ViewportState::default()
        };
        self.reset_sample_graph();
        self.graph_interaction = GraphInteraction::None;
        self.last_auto_error = None;
        self.location =
            LocationState::new(self.project_path.with_extension("location.native.json"));
        self.rigging = RiggingState::new();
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

    /// Open/focus a panel by enum variant (opening it in the focused leaf if closed).
    pub fn focus_panel(&mut self, panel: Panel) {
        let id = panel.id();
        let layout = self.dock.layout_mut();
        let title = panel.title(self.lang);
        if layout.is_open(id) {
            if let Err(error) = layout.focus_panel(id) {
                self.log_warn(lang::msg_panel_error(
                    self.lang,
                    self.lang.s().err_panel_focus,
                    title,
                    &error.to_string(),
                ));
            }
        } else {
            match layout.open_panel(id) {
                Ok(()) => self.log_info(lang::msg_opened_panel(self.lang, title)),
                Err(error) => {
                    self.log_error(lang::msg_panel_error(
                        self.lang,
                        self.lang.s().err_panel_open,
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

    /// Apply held WASD/arrow navigation keys to the viewport camera.
    pub fn apply_navigation_keys(&mut self, snapshot: &threetone::input::InputSnapshot, dt: f32) {
        let down = |code: i32| snapshot.keys_down.contains(&code);
        let step = if dt.is_finite() && dt > 0.0 {
            dt.min(0.1)
        } else {
            1.0 / 60.0
        };
        let mut yaw_delta = 0.0_f32;
        let mut pitch_delta = 0.0_f32;
        let mut pan_x = 0.0_f32;
        let mut pan_y = 0.0_f32;
        if down(KEY_A) {
            yaw_delta -= 1.0;
        }
        if down(KEY_D) {
            yaw_delta += 1.0;
        }
        if down(KEY_W) {
            pitch_delta += 1.0;
        }
        if down(KEY_S) {
            pitch_delta -= 1.0;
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
        if yaw_delta != 0.0 || pitch_delta != 0.0 {
            self.viewport.orbit(yaw_delta * speed, -pitch_delta * speed);
        }
        if pan_x != 0.0 || pan_y != 0.0 {
            self.viewport.pan(pan_x * speed, pan_y * speed);
        }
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
        if ctrl && pressed(KEY_S) {
            self.execute_command(EditorCommand::Save);
        }
        if ctrl && pressed(KEY_L) {
            self.execute_command(EditorCommand::Open);
        }
        if ctrl && pressed(KEY_N) {
            self.execute_command(EditorCommand::New);
        }
        if ctrl && pressed(KEY_Z) {
            if shift {
                let _ = self.redo();
            } else {
                let _ = self.undo();
            }
        }
        if ctrl && pressed(KEY_Y) {
            let _ = self.redo();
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
        if pressed(KEY_HOME) {
            self.viewport.reset_camera();
            self.log_info(lang::msg_viewport_camera_reset(self.lang));
        }
        if pressed(KEY_ESCAPE) {
            if matches!(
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
        let preset = self.location.preset;
        let seed = self.location.seed;
        let before = EditorSnapshot::Location(self.location_snapshot());
        match self.location.regenerate(preset, seed) {
            Ok(()) => {
                let after = EditorSnapshot::Location(self.location_snapshot());
                if !self.record_edit_or_log(EditorEditKind::LocationGenerate, before, after) {
                    return;
                }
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
        let before = EditorSnapshot::Location(self.location_snapshot());
        match self.location.cycle_preset() {
            Ok(()) => {
                let after = EditorSnapshot::Location(self.location_snapshot());
                if !self.record_edit_or_log(EditorEditKind::LocationPreset, before, after) {
                    return;
                }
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
        let before = EditorSnapshot::Location(self.location_snapshot());
        match self.location.nudge_seed(delta) {
            Ok(()) => {
                let after = EditorSnapshot::Location(self.location_snapshot());
                if !self.record_edit_or_log(EditorEditKind::LocationSeed, before, after) {
                    return;
                }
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

    /// Select the previous/next object of the location.
    pub fn location_select_step(&mut self, delta: i32) {
        self.location.select_step(delta);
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
        let path = self.location.path.clone();
        let before = EditorSnapshot::Location(self.location_snapshot());
        match self.location.load_from(&path) {
            Ok(()) => {
                let after = EditorSnapshot::Location(self.location_snapshot());
                if !self.record_edit_or_log(EditorEditKind::LocationLoad, before, after) {
                    return;
                }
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

    /// Add a joint to the rigging skeleton and record it in the edit history.
    ///
    /// # Errors
    ///
    /// Returns [`RigError`] when the joint or hierarchy is invalid, a rigging
    /// limit is exceeded, or the history entry cannot be recorded (the rigging
    /// state is restored on failure).
    #[allow(dead_code)] // Rigging panel wiring follows; API is covered by tests.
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
        Ok(index)
    }

    /// Assign validated skin weights to a vertex (transactional undoable edit).
    ///
    /// # Errors
    ///
    /// Returns [`RigError`] for invalid influences/weights/limits or when the
    /// history entry cannot be recorded (state is restored on failure).
    #[allow(dead_code)] // Rigging panel wiring follows; API is covered by tests.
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
        Ok(())
    }

    /// Normalize all skin weights; returns `true` when weights actually changed.
    ///
    /// # Errors
    ///
    /// Returns [`RigError`] when the history entry cannot be recorded (the
    /// rigging state is restored on failure).
    #[allow(dead_code)] // Rigging panel wiring follows; API is covered by tests.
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
        Ok(true)
    }

    /// Select a rigging joint by index (view selection; not an undoable edit).
    ///
    /// # Errors
    ///
    /// Returns [`RigError::IndexOutOfRange`] when the joint index is out of
    /// bounds.
    #[allow(dead_code)] // Rigging panel wiring follows; API is covered by tests.
    pub fn rigging_select_joint(&mut self, index: Option<usize>) -> Result<(), RigError> {
        self.rigging.select_joint(index)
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
                match DockUiState::with_config_and_style(
                    default_layout(),
                    DockUiConfig::default(),
                    dock_style(self.theme),
                ) {
                    Ok(state) => self.dock = state,
                    Err(error) => {
                        let message = lang::msg_with_error(
                            lang,
                            lang.s().err_dock_preset,
                            &error.to_string(),
                        );
                        self.log_error(&message);
                        return ApplyOutcome {
                            applied: false,
                            message,
                        };
                    }
                }
                self.dock.set_style(dock_style(self.theme));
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
        let dock = self
            .dock
            .layout()
            .to_json()
            .map_err(|error| lang::msg_dock_layout_context(lang, &error.to_string()))?;
        insert_json(lang, &mut root, "dock", dock)?;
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
            &["language"],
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
        let dock_value = require_field(root, "dock", "project", error_lang)?;
        let dock_layout = DockLayout::from_json(dock_value)
            .map_err(|error| lang::msg_dock_layout_context(lang, &error.to_string()))?;
        dock_layout
            .validate()
            .map_err(|error| lang::msg_dock_layout_context(lang, &error.to_string()))?;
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
            graph,
            node_data,
            viewport,
        })
    }

    /// Replace the editor state from a validated project document.
    pub fn apply_project(&mut self, loaded: LoadedProject) {
        self.lang = loaded.lang;
        self.theme = loaded.theme;
        self.dock = loaded.dock;
        self.dock.set_style(dock_style(self.theme));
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
const KEY_A: i32 = 65;
const KEY_D: i32 = 68;
const KEY_LEFT: i32 = 263;
const KEY_RIGHT: i32 = 262;
const KEY_UP: i32 = 265;
const KEY_DOWN: i32 = 264;
const KEY_DELETE: i32 = 261;
const KEY_HOME: i32 = 268;
const KEY_F5: i32 = 294;
const KEY_F6: i32 = 295;
const KEY_1: i32 = 49;
const KEY_7: i32 = 55;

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
        let viewport = Rect::new(Vec2::new(0.0, 36.0), Vec2::new(1280.0, 776.0)).unwrap();
        let placements = model.dock.layout().layout(viewport).unwrap();
        assert_eq!(placements.len(), 5);
        let mut seen = Vec::new();
        for placement in &placements {
            let center = placement.rect.center();
            if let Some(hit) = panel_at_point(model.dock.layout(), viewport, center) {
                seen.push(hit.panel);
            }
        }
        assert!(seen.contains(&Panel::Viewport));
        assert!(seen.contains(&Panel::NodeGraph));
        assert!(seen.contains(&Panel::Inspector));
        // Tab bar click is not treated as content.
        let first = placements.first().unwrap();
        let tab_point = Vec2::new(first.rect.min.x + 5.0, first.rect.min.y + 4.0);
        assert!(panel_at_point(model.dock.layout(), viewport, tab_point).is_none());
        // Close and reopen a panel; focus another panel.
        model.close_panel(Panel::Console);
        assert!(!model.dock.layout().is_open(Panel::Console.id()));
        model.focus_panel(Panel::Console);
        assert!(model.dock.layout().is_open(Panel::Console.id()));
        model.focus_panel(Panel::NodeGraph);
        assert_eq!(model.dock.layout().focused(), Some(Panel::NodeGraph.id()));
        // Dock pointer events: activate/close through DockUiState.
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
}
