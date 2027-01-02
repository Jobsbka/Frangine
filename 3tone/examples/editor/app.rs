//! Interactive editor frontend: input routing, dock rendering, panels, toolbar,
//! status bar, and viewport 3D submission.
//!
//! This module is pure UI composition over [`EditorModel`]: it feeds normalized
//! input into the immediate-mode widgets and dock state, draws every panel into a
//! single [`UiDrawList`], records the 3D viewport pass through [`ViewportScene`],
//! and renders the in-editor Project Manager modal (directory browser, recent
//! projects, New/Open/Save As actions).

use std::path::{Path, PathBuf};

use threetone::input::InputSnapshot;
use threetone::profile::{FrameProfiler, ProfileSummary};
use threetone::render::Renderer;
use threetone::ui_core::{
    ClipRect, Color, KeyCode, Modifiers, PointerButton, PointerId, Rect, UiEvent, UiInput, UiQuad,
    UiShader, UiTheme, UiVertex, Vec2,
};
use threetone::ui_dock::DockLayout;
use threetone::ui_dock_ui::DockUiEvent;
use threetone::ui_immediate::Ui;
use threetone::ui_node_editor::{EditorNodeId, LinkId, PortDirection};

use crate::lang::{self, Lang};
use crate::location::LocationParamField;
use crate::location_scene::{scene_entity_summary, LocationPreviewFrame};
use crate::model::{
    fill_sparkline, human_bytes, leaf_content_rect, panel_at_point, panel_from_id, ui_theme,
    ContentKind, EditorCommand, EditorModel, GraphInteraction, OutlinerEntryKind, Panel,
    ParamControl, ParamValue, ProjectManagerTab, ProjectQuickLocation, SceneSelection, ThemeMode,
    TransformSpace, ViewportTool, Workspace, CONSOLE_CAPACITY, DOCK_TAB_BAR_HEIGHT, SPARKLINE_BARS,
};
use crate::rigging::{RigPreviewSource, Weight, MAX_INFLUENCES};
use crate::scene::{SceneFrame, ViewportScene};
use crate::text::TextPainter;
use crate::viewport::{bounds_screen_rect, hit_test_gizmo, GizmoAxis, GizmoFrame, ViewProjector};

/// Compact top bar height in logical pixels (kept <= 32 px).
pub const TOOLBAR_HEIGHT: f32 = 32.0;
/// Status bar height in logical pixels.
pub const STATUS_HEIGHT: f32 = 28.0;
const TOP_BAR_BUTTON_Y: f32 = 3.0;
const TOP_BAR_BUTTON_HEIGHT: f32 = 26.0;
const OUTLINER_ROW_HEIGHT: f32 = 26.0;
const OUTLINER_GROUP_HEIGHT: f32 = 25.0;
const MENU_ROW_HEIGHT: f32 = 28.0;
const MENU_WIDTH: f32 = 224.0;

// Platform-neutral Win32/GLFW-compatible mouse and key codes.
const MOUSE_LEFT: i32 = 0;
const MOUSE_RIGHT: i32 = 1;
const MOUSE_MIDDLE: i32 = 2;
const KEY_SHIFT_LEFT: i32 = 340;
const KEY_SHIFT_RIGHT: i32 = 344;
const KEY_CTRL_LEFT: i32 = 341;
const KEY_CTRL_RIGHT: i32 = 345;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ViewportDrag {
    Orbit,
    Pan { middle: bool },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TopMenuMode {
    Closed,
    Project,
    Commands,
    Search,
}

/// Public hook for T-222 viewport direct manipulation.
///
/// The shell publishes the current viewport content rectangle, active tool,
/// transform space, snapping and scene selection every frame. Picking, gizmo
/// drawing and drag transforms can be layered on top without changing the
/// workbench layout code.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewportOverlayHook {
    /// Viewport content rectangle in logical pixels, if visible.
    pub content_rect: Option<Rect>,
    /// Active manipulation tool.
    pub tool: ViewportTool,
    /// Active transform space.
    pub transform_space: TransformSpace,
    /// Whether snapping is enabled.
    pub snap_enabled: bool,
    /// Snap step in world units.
    pub snap_step: f32,
    /// Current scene selection shared with Outliner/Inspector.
    pub selection: SceneSelection,
}

impl Default for ViewportOverlayHook {
    fn default() -> Self {
        Self {
            content_rect: None,
            tool: ViewportTool::Select,
            transform_space: TransformSpace::World,
            snap_enabled: false,
            snap_step: 0.25,
            selection: SceneSelection::None,
        }
    }
}

struct PointerFrame {
    cursor: Vec2,
    delta: Vec2,
    primary_pressed: bool,
    primary_released: bool,
    secondary_pressed: bool,
    secondary_released: bool,
    middle_pressed: bool,
    middle_released: bool,
    wheel: f32,
    shift: bool,
    ctrl: bool,
}

struct FrameCtx<'a> {
    ui: &'a mut Ui,
    text: &'a mut TextPainter,
    model: &'a mut EditorModel,
    theme: UiTheme,
    ppp: f32,
    profiler: &'a FrameProfiler,
    sparkline: &'a mut Vec<f32>,
    scene_error: Option<&'a str>,
    content_dir: Option<&'a Path>,
    dock_viewport: Rect,
    window_size: Vec2,
    cursor: Vec2,
    top_menu: &'a mut TopMenuMode,
    tooltip: &'a mut Option<(String, Rect)>,
    console_max_scroll: &'a mut usize,
    content_max_scroll: &'a mut usize,
    inspector_max_scroll: &'a mut f32,
    inspector_scroll: &'a mut f32,
    rigging_max_scroll: &'a mut f32,
    rigging_scroll: &'a mut f32,
    outliner_scroll: &'a mut usize,
    outliner_max_scroll: &'a mut usize,
}

/// Stateful editor application driven by the native window loop.
pub struct EditorApp {
    /// Headless editor model (dock, graph, viewport, console, content, project).
    pub model: EditorModel,
    /// Frame profiler recorded by the host loop.
    pub profiler: FrameProfiler,
    ui: Ui,
    text: TextPainter,
    sparkline: Vec<f32>,
    scene: Option<ViewportScene>,
    content_dir: Option<PathBuf>,
    window_size: Vec2,
    framebuffer: [u32; 2],
    dock_viewport: Rect,
    ppp: f32,
    prev_cursor: Vec2,
    frame_cursor: Vec2,
    viewport_drag: Option<ViewportDrag>,
    node_canvas_rect: Option<Rect>,
    viewport_content_rect: Option<Rect>,
    top_menu: TopMenuMode,
    last_layout_size: [u32; 2],
    console_max_scroll: usize,
    content_max_scroll: usize,
    inspector_max_scroll: f32,
    inspector_scroll: f32,
    rigging_max_scroll: f32,
    rigging_scroll: f32,
    outliner_scroll: usize,
    outliner_max_scroll: usize,
    ui_submit_error: Option<String>,
}

impl EditorApp {
    #[cfg(test)]
    pub(crate) fn draw_list(&self) -> &threetone::ui_core::UiDrawList {
        self.ui.draw_list()
    }

    /// Create the editor application at the given logical window size.
    ///
    /// `project_dir` is the project directory; project files are addressed as
    /// `<project_dir>/project.ogon` and `<project_dir>/scenes/location.native.ogon`.
    pub fn new(
        project_dir: PathBuf,
        content_dir: Option<PathBuf>,
        window_size: [u32; 2],
    ) -> Result<Self, String> {
        let mut model = EditorModel::new(project_dir, content_dir.as_deref());
        let lang_code = model.lang;
        let (text, font_message) = TextPainter::load_best(lang_code);
        if text.has_font() {
            model.log_info(&font_message);
        } else {
            model.log_warn(&font_message);
        }
        let theme_name = model.theme.display_name(lang_code);
        model.log_info(lang::theme_log(lang_code, theme_name));
        let ui = Ui::new(ui_theme(model.theme)).map_err(|error| {
            lang::msg_with_error(
                lang_code,
                lang_code.s().err_ui_theme_invalid,
                &error.to_string(),
            )
        })?;
        let scene = match ViewportScene::new_for(lang_code) {
            Ok(scene) => Some(scene),
            Err(error) => {
                model.log_error(lang::msg_with_error(
                    lang_code,
                    lang_code.s().err_scene_init,
                    &error,
                ));
                None
            }
        };
        let width = window_size[0].max(1);
        let height = window_size[1].max(1);
        let dock_viewport = Rect::new(
            Vec2::new(0.0, TOOLBAR_HEIGHT),
            Vec2::new(
                width as f32,
                (height as f32 - STATUS_HEIGHT).max(TOOLBAR_HEIGHT + 1.0),
            ),
        )
        .map_err(|error| {
            lang::msg_with_error(lang_code, lang_code.s().err_window_size, &error.to_string())
        })?;
        model.begin_frame(0.0);
        model.log_info(lang::editor_ready(
            lang_code,
            width,
            height,
            model.dock.layout().panel_count(),
            text.label(),
        ));
        Ok(Self {
            model,
            profiler: FrameProfiler::new(),
            ui,
            text,
            sparkline: Vec::with_capacity(SPARKLINE_BARS),
            scene,
            content_dir,
            window_size: Vec2::new(width as f32, height as f32),
            framebuffer: [width, height],
            dock_viewport,
            ppp: 1.0,
            prev_cursor: Vec2::ZERO,
            frame_cursor: Vec2::ZERO,
            viewport_drag: None,
            node_canvas_rect: None,
            viewport_content_rect: None,
            top_menu: TopMenuMode::Closed,
            last_layout_size: [0, 0],
            console_max_scroll: 0,
            content_max_scroll: 0,
            inspector_max_scroll: 0.0,
            inspector_scroll: 0.0,
            rigging_max_scroll: 0.0,
            rigging_scroll: 0.0,
            outliner_scroll: 0,
            outliner_max_scroll: 0,
            ui_submit_error: None,
        })
    }

    /// Update layout metrics for a window size, returning an error for invalid sizes.
    fn update_geometry(&mut self, window_size: [u32; 2]) -> Result<(), String> {
        let width = window_size[0].max(1);
        let height = window_size[1].max(1);
        self.framebuffer = [width, height];
        self.window_size = Vec2::new(width as f32, height as f32);
        let bottom = (height as f32 - STATUS_HEIGHT).max(TOOLBAR_HEIGHT + 1.0);
        self.dock_viewport = Rect::new(
            Vec2::new(0.0, TOOLBAR_HEIGHT),
            Vec2::new(width as f32, bottom),
        )
        .map_err(|error| {
            lang::msg_with_error(
                self.model.lang,
                self.model.lang.s().err_dock_viewport,
                &error.to_string(),
            )
        })?;
        self.ppp = 1.0;
        if self.last_layout_size != [width, height] {
            self.last_layout_size = [width, height];
            self.model.fit_layouts_for_viewport(self.dock_viewport);
        }
        Ok(())
    }

    /// Process one frame of input and rebuild the UI draw list.
    #[cfg(test)]
    pub fn update(&mut self, dt: f32, snapshot: &InputSnapshot, window_size: [u32; 2]) {
        self.update_with_now(dt, snapshot, window_size, None);
    }

    /// Process one frame with an optional external monotonic session clock.
    pub fn update_with_now(
        &mut self,
        dt: f32,
        snapshot: &InputSnapshot,
        window_size: [u32; 2],
        now_ms: Option<u64>,
    ) {
        if let Err(error) = self.update_geometry(window_size) {
            self.model.log_error(error);
            return;
        }
        self.model.begin_frame_with_now(dt, now_ms);
        if self.model.animation.playing {
            self.model.animation.advance(f64::from(dt));
        }
        if self.model.replay.is_playing() {
            self.model.replay.tick(dt);
        }
        self.model.rigging_ragdoll_tick(dt);
        self.model.playtest.tick(dt);
        let playtest_active = self.model.playtest.is_playing();
        let playtest_consumed = self.model.playtest.handle_play_input(snapshot);
        if !playtest_active {
            self.model.apply_navigation_keys(snapshot, dt);
        }
        if !playtest_consumed {
            self.model.handle_shortcuts(snapshot);
        }
        if self.model.quit {
            return;
        }
        let modal_open = self.model.project_manager.open || self.model.session_panel_is_open();
        if modal_open {
            self.top_menu = TopMenuMode::Closed;
            self.model.global_search_active = false;
        }
        if self.model.global_search_active {
            self.top_menu = TopMenuMode::Search;
        } else if self.top_menu == TopMenuMode::Search {
            self.top_menu = TopMenuMode::Closed;
        }
        self.text.set_lang(self.model.lang);
        if let Some(scene) = self.scene.as_mut() {
            scene.set_lang(self.model.lang);
        }
        let pointer = self.pointer_frame(snapshot);
        self.frame_cursor = pointer.cursor;
        let suppress_ui_pointer = !modal_open
            && self
                .current_menu_rect()
                .is_some_and(|rect| rect.contains(pointer.cursor));
        if !modal_open {
            self.dispatch_pointer(&pointer);
        }
        self.update_panel_geometry();
        let lang = self.model.lang;
        let ui_input = match build_ui_input_masked(
            snapshot,
            dt,
            self.window_size,
            self.ppp,
            suppress_ui_pointer,
        ) {
            Ok(input) => input,
            Err(error) => {
                self.model
                    .log_warn(lang::msg_with_error(lang, lang.s().err_ui_input, &error));
                return;
            }
        };
        self.text.begin_frame();
        if let Err(error) = self.ui.begin_frame(&ui_input) {
            self.model.log_warn(lang::msg_with_error(
                lang,
                lang.s().err_ui_begin,
                &error.to_string(),
            ));
            return;
        }
        let result = self.build_frame();
        if let Err(error) = result {
            self.model.log_error(lang::msg_with_error(
                self.model.lang,
                self.model.lang.s().err_ui_build,
                &error,
            ));
        }
        let lang = self.model.lang;
        if let Err(error) = self.ui.end_frame() {
            self.model.log_warn(lang::msg_with_error(
                lang,
                lang.s().err_ui_end,
                &error.to_string(),
            ));
        }
        self.text.set_lang(self.model.lang);
        self.text.end_frame();
        self.prev_cursor = pointer.cursor;
    }

    fn pointer_frame(&self, snapshot: &InputSnapshot) -> PointerFrame {
        let cursor = sanitize_cursor(snapshot.cursor, self.window_size.x, self.window_size.y);
        let delta = Vec2::new(cursor.x - self.prev_cursor.x, cursor.y - self.prev_cursor.y);
        let has = |list: &[i32], code: i32| list.contains(&code);
        PointerFrame {
            cursor,
            delta,
            primary_pressed: has(&snapshot.mouse_buttons_pressed, MOUSE_LEFT),
            primary_released: has(&snapshot.mouse_buttons_released, MOUSE_LEFT),
            secondary_pressed: has(&snapshot.mouse_buttons_pressed, MOUSE_RIGHT),
            secondary_released: has(&snapshot.mouse_buttons_released, MOUSE_RIGHT),
            middle_pressed: has(&snapshot.mouse_buttons_pressed, MOUSE_MIDDLE),
            middle_released: has(&snapshot.mouse_buttons_released, MOUSE_MIDDLE),
            wheel: if snapshot.scroll_delta.1.is_finite() {
                snapshot.scroll_delta.1 as f32
            } else {
                0.0
            },
            shift: snapshot
                .keys_down
                .iter()
                .any(|code| *code == KEY_SHIFT_LEFT || *code == KEY_SHIFT_RIGHT),
            ctrl: snapshot
                .keys_down
                .iter()
                .any(|code| *code == KEY_CTRL_LEFT || *code == KEY_CTRL_RIGHT),
        }
    }

    fn find_panel_content(&self, panel: Panel) -> Option<Rect> {
        find_panel_content(self.model.dock.layout(), self.dock_viewport, panel)
    }

    fn update_panel_geometry(&mut self) {
        self.viewport_content_rect = self.find_panel_content(Panel::Viewport);
        self.node_canvas_rect = self.find_panel_content(Panel::NodeGraph);
    }

    /// Read the T-222 viewport manipulation hook for the current frame.
    #[must_use]
    pub fn viewport_overlay_hook(&self) -> ViewportOverlayHook {
        ViewportOverlayHook {
            content_rect: self.viewport_content_rect,
            tool: self.model.viewport_tool,
            transform_space: self.model.transform_space,
            snap_enabled: self.model.snap_enabled,
            snap_step: self.model.snap_step,
            selection: self.model.selection,
        }
    }

    fn dispatch_pointer(&mut self, frame: &PointerFrame) {
        let dock_viewport = self.dock_viewport;
        let cursor = frame.cursor;
        let lang = self.model.lang;
        let mut dock_consumed = false;

        if self.top_menu != TopMenuMode::Closed {
            let bar = layout_top_bar(self.window_size.x, self.model.lang);
            match self.top_menu {
                TopMenuMode::Project => {
                    let menu = layout_project_menu(bar.project, self.window_size, self.model.lang);
                    if menu.rect.contains(cursor) {
                        dock_consumed = true;
                        if frame.primary_pressed {
                            if let Some(action) = menu
                                .buttons
                                .iter()
                                .find(|button| button.rect.contains(cursor))
                                .map(|button| button.action)
                            {
                                self.apply_top_menu_action(action);
                                self.top_menu = TopMenuMode::Closed;
                            }
                        }
                    } else if frame.primary_pressed && cursor.y >= TOOLBAR_HEIGHT {
                        self.top_menu = TopMenuMode::Closed;
                    }
                }
                TopMenuMode::Commands => {
                    let menu =
                        layout_commands_menu(bar.commands, self.window_size, self.model.lang);
                    if menu.rect.contains(cursor) {
                        dock_consumed = true;
                        if frame.primary_pressed {
                            if let Some(action) = menu
                                .buttons
                                .iter()
                                .find(|button| button.rect.contains(cursor))
                                .map(|button| button.action)
                            {
                                self.apply_top_menu_action(action);
                                self.top_menu = TopMenuMode::Closed;
                            }
                        }
                    } else if frame.primary_pressed && cursor.y >= TOOLBAR_HEIGHT {
                        self.top_menu = TopMenuMode::Closed;
                    }
                }
                TopMenuMode::Search => {
                    let results = self.model.global_search_results(self.model.lang);
                    let palette = layout_search_palette(
                        bar.search,
                        self.window_size,
                        self.model.lang,
                        &results,
                    );
                    if palette.rect.contains(cursor) {
                        dock_consumed = true;
                        if frame.primary_pressed {
                            if let Some(action) = palette
                                .results
                                .iter()
                                .find(|entry| entry.rect.contains(cursor))
                                .map(|entry| entry.action)
                            {
                                self.model.activate_search_action(action);
                                self.model.global_search_active = false;
                                self.top_menu = TopMenuMode::Closed;
                            }
                        }
                    } else if frame.primary_pressed && cursor.y >= TOOLBAR_HEIGHT {
                        self.model.global_search_active = false;
                        self.top_menu = TopMenuMode::Closed;
                    }
                }
                TopMenuMode::Closed => {}
            }
        }
        if self.model.outliner_search_active && frame.primary_pressed {
            let keep_active = self
                .find_panel_content(Panel::Outliner)
                .is_some_and(|content| outliner_search_rect(content).contains(cursor));
            if !keep_active {
                self.model.outliner_search_active = false;
            }
        }

        if frame.primary_pressed && dock_viewport.contains(cursor) && !dock_consumed {
            match self.model.dock.pointer_down(dock_viewport, cursor) {
                Ok(event) => match &event {
                    DockUiEvent::Closed { panel } => {
                        let lang = self.model.lang;
                        let title = panel_from_id(*panel).map_or_else(
                            || lang.s().panel_fallback.to_string(),
                            |p| p.title(lang).to_string(),
                        );
                        self.model.log_info(lang::msg_closed_panel(lang, &title));
                        dock_consumed = true;
                    }
                    DockUiEvent::Activated { .. }
                    | DockUiEvent::SplitterDragStarted { .. }
                    | DockUiEvent::FloatingDragStarted { .. } => {
                        dock_consumed = true;
                    }
                    DockUiEvent::Focused { .. }
                    | DockUiEvent::None
                    | DockUiEvent::RatioChanged { .. }
                    | DockUiEvent::MovedTab { .. }
                    | DockUiEvent::Floated { .. }
                    | DockUiEvent::MovedFloating { .. }
                    | DockUiEvent::Docked { .. } => {}
                },
                Err(error) => {
                    let lang = self.model.lang;
                    self.model.log_warn(lang::msg_with_error(
                        lang,
                        lang.s().err_dock_interaction,
                        &error.to_string(),
                    ));
                }
            }
        }
        if self.model.dock.is_dragging() {
            match self.model.dock.pointer_move(dock_viewport, cursor) {
                Ok(event) => self.log_dock_drag_event(&event),
                Err(error) => {
                    let lang = self.model.lang;
                    self.model.log_warn(lang::msg_with_error(
                        lang,
                        lang.s().err_dock_drag,
                        &error.to_string(),
                    ));
                }
            }
        }
        if frame.primary_released && self.model.dock.is_dragging() {
            match self.model.dock.pointer_up(dock_viewport, cursor) {
                Ok(event) => self.log_dock_drag_event(&event),
                Err(error) => {
                    let lang = self.model.lang;
                    self.model.log_warn(lang::msg_with_error(
                        lang,
                        lang.s().err_dock_drop,
                        &error.to_string(),
                    ));
                }
            }
            dock_consumed = true;
        }

        let hovered = panel_at_point(self.model.dock.layout(), dock_viewport, cursor);
        let content_allowed = !dock_consumed && !self.model.dock.is_dragging();

        if content_allowed && frame.primary_pressed {
            if let Some(hit) = hovered {
                match hit.panel {
                    Panel::Viewport => {
                        let s = lang.s();
                        let toggle_label = if self.model.scene_preview_visible() {
                            s.location_toggle_off
                        } else {
                            s.location_toggle_on
                        };
                        let bottom_hit = bottom_control_rect(
                            self.model.dock.layout(),
                            dock_viewport,
                            self.model.bottom_collapsed,
                        )
                        .is_some_and(|(rect, _)| rect.contains(cursor));
                        if !bottom_hit
                            && !self.model.viewport_drag_active()
                            && !viewport_chrome_blocks_camera(
                                hit.content,
                                cursor,
                                lang,
                                toggle_label,
                                self.model.transform_space,
                            )
                        {
                            self.model.viewport_pointer_press(hit.content, cursor);
                        }
                    }
                    Panel::NodeGraph => {
                        let buttons = graph_button_rects(hit.content);
                        if !buttons.iter().any(|rect| rect.contains(cursor)) {
                            let local = Vec2::new(
                                cursor.x - hit.content.min.x,
                                cursor.y - hit.content.min.y,
                            );
                            self.model.graph_pointer_press(local, frame.shift);
                        }
                    }
                    Panel::Inspector
                    | Panel::Console
                    | Panel::Content
                    | Panel::Profiler
                    | Panel::Location
                    | Panel::Rigging
                    | Panel::Outliner
                    | Panel::TimelineLog
                    | Panel::Story
                    | Panel::Dcc
                    | Panel::Animation
                    | Panel::Materials
                    | Panel::Localization
                    | Panel::Replay
                    | Panel::Playtest => {}
                }
            }
        }
        if content_allowed && (frame.secondary_pressed || frame.middle_pressed) {
            if let Some(hit) = hovered {
                match hit.panel {
                    Panel::Viewport => {
                        let s = lang.s();
                        let toggle_label = if self.model.scene_preview_visible() {
                            s.location_toggle_off
                        } else {
                            s.location_toggle_on
                        };
                        let bottom_hit = bottom_control_rect(
                            self.model.dock.layout(),
                            dock_viewport,
                            self.model.bottom_collapsed,
                        )
                        .is_some_and(|(rect, _)| rect.contains(cursor));
                        if !bottom_hit
                            && !self.model.viewport_drag_active()
                            && !viewport_chrome_blocks_camera(
                                hit.content,
                                cursor,
                                lang,
                                toggle_label,
                                self.model.transform_space,
                            )
                        {
                            self.viewport_drag = if frame.middle_pressed {
                                Some(ViewportDrag::Pan { middle: true })
                            } else if frame.shift {
                                Some(ViewportDrag::Pan { middle: false })
                            } else {
                                Some(ViewportDrag::Orbit)
                            };
                        }
                    }
                    Panel::NodeGraph => {
                        let buttons = graph_button_rects(hit.content);
                        if !buttons.iter().any(|rect| rect.contains(cursor)) {
                            let local = Vec2::new(
                                cursor.x - hit.content.min.x,
                                cursor.y - hit.content.min.y,
                            );
                            self.model.graph_begin_pan(local);
                        }
                    }
                    Panel::Inspector
                    | Panel::Console
                    | Panel::Content
                    | Panel::Profiler
                    | Panel::Location
                    | Panel::Rigging
                    | Panel::Outliner
                    | Panel::TimelineLog
                    | Panel::Story
                    | Panel::Dcc
                    | Panel::Animation
                    | Panel::Materials
                    | Panel::Localization
                    | Panel::Replay
                    | Panel::Playtest => {}
                }
            }
        }

        if let Some(drag) = self.viewport_drag {
            match drag {
                ViewportDrag::Orbit => self.model.viewport.orbit(frame.delta.x, frame.delta.y),
                ViewportDrag::Pan { .. } => {
                    self.model.viewport.pan(frame.delta.x, frame.delta.y);
                }
            }
            let release = match drag {
                ViewportDrag::Pan { middle: true } => frame.middle_released,
                ViewportDrag::Orbit | ViewportDrag::Pan { middle: false } => {
                    frame.secondary_released
                }
            };
            if release {
                self.viewport_drag = None;
            }
        }

        if self.model.viewport_drag_active() {
            if frame.primary_released {
                self.model.viewport_pointer_release(cursor, frame.ctrl);
            } else {
                self.model.viewport_pointer_move(cursor, frame.ctrl);
            }
        }

        if !matches!(self.model.graph_interaction, GraphInteraction::None) {
            if let Some(canvas) = self.find_panel_content(Panel::NodeGraph) {
                self.node_canvas_rect = Some(canvas);
                let local = Vec2::new(cursor.x - canvas.min.x, cursor.y - canvas.min.y);
                self.model.graph_pointer_move(local);
            } else {
                self.model.cancel_graph_interaction();
            }
        }

        let primary_graph_release = frame.primary_released
            && matches!(
                self.model.graph_interaction,
                GraphInteraction::NodeDrag { .. }
                    | GraphInteraction::Marquee
                    | GraphInteraction::LinkDrag
            );
        let pan_graph_release = (frame.secondary_released || frame.middle_released)
            && matches!(self.model.graph_interaction, GraphInteraction::Pan { .. });
        if primary_graph_release || pan_graph_release {
            if let Some(canvas) = self.node_canvas_rect {
                let local = Vec2::new(cursor.x - canvas.min.x, cursor.y - canvas.min.y);
                self.model.graph_pointer_release(local);
            } else {
                self.model.cancel_graph_interaction();
            }
        }

        let hover_rect = if content_allowed && !self.model.viewport_drag_active() {
            hovered.and_then(|hit| {
                if hit.panel != Panel::Viewport {
                    return None;
                }
                let s = lang.s();
                let toggle_label = if self.model.scene_preview_visible() {
                    s.location_toggle_off
                } else {
                    s.location_toggle_on
                };
                let bottom_hit = bottom_control_rect(
                    self.model.dock.layout(),
                    dock_viewport,
                    self.model.bottom_collapsed,
                )
                .is_some_and(|(rect, _)| rect.contains(cursor));
                if !bottom_hit
                    && !viewport_chrome_blocks_camera(
                        hit.content,
                        cursor,
                        lang,
                        toggle_label,
                        self.model.transform_space,
                    )
                {
                    Some(hit.content)
                } else {
                    None
                }
            })
        } else {
            None
        };
        self.model.update_viewport_hover(hover_rect, cursor);

        if frame.wheel != 0.0
            && !self.model.dock.is_dragging()
            && !self.model.viewport_drag_active()
        {
            if let Some(hit) = hovered {
                let local = Vec2::new(cursor.x - hit.content.min.x, cursor.y - hit.content.min.y);
                match hit.panel {
                    Panel::Viewport => self.model.viewport.zoom(frame.wheel),
                    Panel::NodeGraph => {
                        let buttons = graph_button_rects(hit.content);
                        if !buttons.iter().any(|rect| rect.contains(cursor)) {
                            self.model.graph_wheel(local, frame.wheel);
                        }
                    }
                    Panel::Console | Panel::TimelineLog => {
                        let lines = (frame.wheel * 3.0).round() as i64;
                        self.model.console.scroll_by(lines, self.console_max_scroll);
                    }
                    Panel::Content => {
                        let lines = (frame.wheel * 3.0).round() as i32;
                        if self.model.workspace == crate::model::Workspace::Assets {
                            if lines > 0 {
                                self.model.asset_browser.scroll = self
                                    .model
                                    .asset_browser
                                    .scroll
                                    .saturating_sub(lines as usize);
                            } else {
                                self.model.asset_browser.scroll = self
                                    .model
                                    .asset_browser
                                    .scroll
                                    .saturating_add(lines.unsigned_abs() as usize)
                                    .min(self.content_max_scroll);
                            }
                        } else if lines > 0 {
                            self.model.content.scroll =
                                self.model.content.scroll.saturating_sub(lines as usize);
                        } else {
                            self.model.content.scroll = self
                                .model
                                .content
                                .scroll
                                .saturating_add(lines.unsigned_abs() as usize)
                                .min(self.content_max_scroll);
                        }
                    }
                    Panel::Inspector => {
                        self.inspector_scroll = (self.inspector_scroll - frame.wheel * 36.0)
                            .clamp(0.0, self.inspector_max_scroll);
                    }
                    Panel::Rigging => {
                        self.rigging_scroll = (self.rigging_scroll - frame.wheel * 36.0)
                            .clamp(0.0, self.rigging_max_scroll);
                    }
                    Panel::Outliner => {
                        let lines = (frame.wheel * 3.0).round() as i32;
                        let next = if lines >= 0 {
                            self.outliner_scroll.saturating_sub(lines as usize)
                        } else {
                            self.outliner_scroll
                                .saturating_add(lines.unsigned_abs() as usize)
                        };
                        self.outliner_scroll = next.min(self.outliner_max_scroll);
                    }
                    Panel::Profiler
                    | Panel::Location
                    | Panel::Story
                    | Panel::Dcc
                    | Panel::Animation
                    | Panel::Materials
                    | Panel::Localization
                    | Panel::Replay
                    | Panel::Playtest => {}
                }
            }
        }
    }

    fn log_dock_drag_event(&mut self, event: &DockUiEvent) {
        let lang = self.model.lang;
        let fallback = lang.s().panel_fallback;
        match event {
            DockUiEvent::MovedTab {
                panel,
                target_panel,
            } => {
                let name = panel_from_id(*panel).map_or(fallback, |p| p.title(lang));
                let target = panel_from_id(*target_panel).map_or(fallback, |p| p.title(lang));
                self.model
                    .log_info(lang::msg_dock_drag_moved(lang, name, target));
            }
            DockUiEvent::Floated { panel, .. } => {
                let name = panel_from_id(*panel).map_or(fallback, |p| p.title(lang));
                self.model.log_info(lang::msg_dock_floated(lang, name));
            }
            DockUiEvent::Docked {
                panel,
                target_panel,
            } => {
                let name = panel_from_id(*panel).map_or(fallback, |p| p.title(lang));
                let target = panel_from_id(*target_panel).map_or(fallback, |p| p.title(lang));
                self.model
                    .log_info(lang::msg_dock_docked(lang, name, target));
            }
            DockUiEvent::None
            | DockUiEvent::SplitterDragStarted { .. }
            | DockUiEvent::RatioChanged { .. }
            | DockUiEvent::Activated { .. }
            | DockUiEvent::Closed { .. }
            | DockUiEvent::FloatingDragStarted { .. }
            | DockUiEvent::MovedFloating { .. }
            | DockUiEvent::Focused { .. } => {}
        }
    }

    fn current_menu_rect(&self) -> Option<Rect> {
        menu_rect_for_mode(
            &self.model,
            self.top_menu,
            self.window_size,
            self.model.lang,
        )
    }

    fn apply_top_menu_action(&mut self, action: TopMenuAction) {
        match action {
            TopMenuAction::Command(command) => self.model.execute_command(command),
            TopMenuAction::TogglePanel(panel) => self.model.toggle_panel(panel),
            TopMenuAction::ResetLayout => self.model.reset_layouts(),
            TopMenuAction::SessionHost => {
                let _ = self
                    .model
                    .start_host_session(crate::session::DEFAULT_SESSION_PORT);
            }
            TopMenuAction::SessionStop => self.model.stop_session(),
            TopMenuAction::SessionPanel => self.model.open_session_panel(),
        }
    }

    fn build_frame(&mut self) -> Result<(), String> {
        let theme = ui_theme(self.model.theme);
        let scene_error = self.scene.as_ref().and_then(|scene| scene.error());
        let content_dir = self.content_dir.as_deref();
        let mut tooltip: Option<(String, Rect)> = None;
        let mut ctx = FrameCtx {
            ui: &mut self.ui,
            text: &mut self.text,
            model: &mut self.model,
            theme,
            ppp: self.ppp,
            profiler: &self.profiler,
            sparkline: &mut self.sparkline,
            scene_error,
            content_dir,
            dock_viewport: self.dock_viewport,
            window_size: self.window_size,
            cursor: self.frame_cursor,
            top_menu: &mut self.top_menu,
            tooltip: &mut tooltip,
            console_max_scroll: &mut self.console_max_scroll,
            content_max_scroll: &mut self.content_max_scroll,
            inspector_max_scroll: &mut self.inspector_max_scroll,
            inspector_scroll: &mut self.inspector_scroll,
            rigging_max_scroll: &mut self.rigging_max_scroll,
            rigging_scroll: &mut self.rigging_scroll,
            outliner_scroll: &mut self.outliner_scroll,
            outliner_max_scroll: &mut self.outliner_max_scroll,
        };
        build_frame(&mut ctx)
    }

    /// Submit the 3D viewport pass and the UI draw list for the current frame.
    pub fn render(&mut self, renderer: &mut dyn Renderer) {
        let [width, height] = self.framebuffer;
        if width == 0 || height == 0 {
            return;
        }
        let location_active = self.model.scene_preview_visible();
        let background = if location_active {
            [0.032, 0.042, 0.068, 1.0]
        } else {
            scene_background(self.model.theme)
        };
        let viewport_rect = self.viewport_overlay_hook().content_rect;
        let rig_preview_mesh = self
            .model
            .rigging_preview()
            .map(crate::rigging::RigPreview::mesh);
        let (log_message, scene_failed) = if let Some(scene) = self.scene.as_mut() {
            let hidden = &self.model.outliner_hidden;
            let location = if location_active {
                self.model
                    .location
                    .scene
                    .as_ref()
                    .map(|scene| LocationPreviewFrame {
                        scene,
                        revision: self.model.location.revision,
                        time: self.model.sim_time,
                        hidden,
                    })
            } else {
                None
            };
            let frame = SceneFrame {
                framebuffer: [width, height],
                viewport_rect,
                pixels_per_point: self.ppp,
                background,
                eye: self.model.viewport.eye(),
                target: self.model.viewport.target,
                phase: self.model.viewport.phase,
                mesh_shape: self.model.viewport.mesh_shape,
                visible: self.model.viewport.applied.visible,
                tint: self.model.viewport.applied.tint,
                brightness: self.model.viewport.applied.brightness,
                texture: self.model.viewport.active_texture(),
                location,
                rig_preview: rig_preview_mesh,
            };
            let result = scene.render(renderer, &frame);
            let log = scene.take_log();
            (log, result.is_err())
        } else {
            let clear = [
                threetone::render::DrawCommand::SetViewport {
                    x: 0,
                    y: 0,
                    width,
                    height,
                },
                threetone::render::DrawCommand::Clear {
                    color: background,
                    depth: 1.0,
                },
            ];
            let _ = renderer.submit(&clear);
            (Some(lang::msg_3d_scene_unavailable(self.model.lang)), true)
        };
        if let Some(message) = log_message {
            self.model.log_error(message);
        }
        let lang = self.model.lang;
        if scene_failed {
            self.model.status = lang.s().status_3d_unavailable.to_string();
        }
        match renderer.submit_ui(self.ui.draw_list(), self.text.atlases(), [width, height]) {
            Ok(()) => {
                self.ui_submit_error = None;
            }
            Err(error) => {
                if self.ui_submit_error.as_deref() != Some(error.as_str()) {
                    self.model
                        .log_error(lang::msg_ui_submit_failed(lang, &error));
                    self.model.status = lang.s().status_ui_unavailable.to_string();
                    self.ui_submit_error = Some(error);
                }
            }
        }
    }

    /// Release scene/renderer resources at shutdown.
    pub fn shutdown(&mut self, renderer: &mut dyn Renderer) {
        if let Some(scene) = self.scene.as_mut() {
            if let Err(error) = scene.release(renderer) {
                self.model.log_error(error);
            }
        }
    }
}

fn scene_background(theme: ThemeMode) -> [f32; 4] {
    match theme {
        ThemeMode::Dark => [0.055, 0.065, 0.085, 1.0],
        ThemeMode::Light => [0.75, 0.79, 0.85, 1.0],
    }
}

fn sanitize_cursor(cursor: (f64, f64), width: f32, height: f32) -> Vec2 {
    let x = if cursor.0.is_finite() {
        cursor.0.clamp(-64.0, f64::from(width) + 64.0) as f32
    } else {
        0.0
    };
    let y = if cursor.1.is_finite() {
        cursor.1.clamp(-64.0, f64::from(height) + 64.0) as f32
    } else {
        0.0
    };
    Vec2::new(x, y)
}

fn find_panel_content(layout: &DockLayout, viewport: Rect, panel: Panel) -> Option<Rect> {
    for floating in layout.floating().iter().rev() {
        if panel_from_id(floating.panel) == Some(panel) {
            return leaf_content_rect(floating.rect, DOCK_TAB_BAR_HEIGHT);
        }
    }
    let placements = layout.layout(viewport).ok()?;
    for placement in placements {
        if panel_from_id(placement.panel) == Some(panel) {
            return leaf_content_rect(placement.rect, DOCK_TAB_BAR_HEIGHT);
        }
    }
    None
}

fn graph_button_rects(content: Rect) -> [Rect; 3] {
    let x = content.min.x + 8.0;
    let y = content.min.y + 8.0;
    let height = 22.0;
    let make = |left: f32, width: f32| -> Rect {
        Rect::new(Vec2::new(left, y), Vec2::new(left + width, y + height)).unwrap_or(content)
    };
    // Wide enough for the longest localized node title in the Add button.
    let add_width = 220.0;
    let layout_width = 120.0;
    let reset_width = 120.0;
    let layout_x = x + add_width + 6.0;
    let reset_x = layout_x + layout_width + 6.0;
    [
        make(x, add_width),
        make(layout_x, layout_width),
        make(reset_x, reset_width),
    ]
}

#[cfg(test)]
fn build_ui_input(
    snapshot: &InputSnapshot,
    dt: f32,
    window_size: Vec2,
    ppp: f32,
) -> Result<UiInput, String> {
    build_ui_input_masked(snapshot, dt, window_size, ppp, false)
}

fn build_ui_input_masked(
    snapshot: &InputSnapshot,
    dt: f32,
    window_size: Vec2,
    ppp: f32,
    block_pointer_buttons: bool,
) -> Result<UiInput, String> {
    let viewport = Vec2::new(window_size.x.max(1.0), window_size.y.max(1.0));
    let mut input = UiInput::new(viewport, ppp).map_err(|error| error.to_string())?;
    if dt.is_finite() {
        input
            .set_dt(dt.max(0.0))
            .map_err(|error| error.to_string())?;
    }
    let cursor = sanitize_cursor(snapshot.cursor, viewport.x, viewport.y);
    input
        .push_event(UiEvent::PointerMoved {
            pointer: PointerId::MOUSE,
            position: cursor,
        })
        .map_err(|error| error.to_string())?;
    input
        .push_event(if snapshot.focused {
            UiEvent::FocusGained
        } else {
            UiEvent::FocusLost
        })
        .map_err(|error| error.to_string())?;
    let shift = snapshot
        .keys_down
        .iter()
        .any(|code| *code == KEY_SHIFT_LEFT || *code == KEY_SHIFT_RIGHT);
    let ctrl = snapshot
        .keys_down
        .iter()
        .any(|code| *code == KEY_CTRL_LEFT || *code == KEY_CTRL_RIGHT);
    let mut modifiers = Modifiers::empty();
    if shift {
        modifiers = modifiers.union(Modifiers::SHIFT);
    }
    if ctrl {
        modifiers = modifiers.union(Modifiers::CTRL);
    }
    let button = |code: i32| -> Option<PointerButton> {
        match code {
            MOUSE_LEFT => Some(PointerButton::Primary),
            MOUSE_RIGHT => Some(PointerButton::Secondary),
            MOUSE_MIDDLE => Some(PointerButton::Middle),
            _ => None,
        }
    };
    if !block_pointer_buttons {
        for &code in &snapshot.mouse_buttons_pressed {
            if let Some(button) = button(code) {
                input
                    .push_event(UiEvent::PointerDown {
                        pointer: PointerId::MOUSE,
                        position: cursor,
                        button,
                        modifiers,
                    })
                    .map_err(|error| error.to_string())?;
            }
        }
        for &code in &snapshot.mouse_buttons_released {
            if let Some(button) = button(code) {
                input
                    .push_event(UiEvent::PointerUp {
                        pointer: PointerId::MOUSE,
                        position: cursor,
                        button,
                        modifiers,
                    })
                    .map_err(|error| error.to_string())?;
            }
        }
    }
    if snapshot.scroll_delta.0 != 0.0 || snapshot.scroll_delta.1 != 0.0 {
        let dx = if snapshot.scroll_delta.0.is_finite() {
            snapshot.scroll_delta.0 as f32
        } else {
            0.0
        };
        let dy = if snapshot.scroll_delta.1.is_finite() {
            snapshot.scroll_delta.1 as f32
        } else {
            0.0
        };
        input
            .push_event(UiEvent::Wheel {
                pointer: PointerId::MOUSE,
                position: cursor,
                delta: Vec2::new(dx, dy),
                modifiers,
            })
            .map_err(|error| error.to_string())?;
    }
    for &code in &snapshot.keys_pressed {
        if let Some(key) = ui_key_code(code) {
            input
                .push_event(UiEvent::KeyDown { key, modifiers })
                .map_err(|error| error.to_string())?;
        }
    }
    Ok(input)
}

fn ui_key_code(code: i32) -> Option<KeyCode> {
    let key = match code {
        32 => KeyCode::Space,
        48 => KeyCode::Digit0,
        49 => KeyCode::Digit1,
        50 => KeyCode::Digit2,
        51 => KeyCode::Digit3,
        52 => KeyCode::Digit4,
        53 => KeyCode::Digit5,
        54 => KeyCode::Digit6,
        55 => KeyCode::Digit7,
        56 => KeyCode::Digit8,
        57 => KeyCode::Digit9,
        65 => KeyCode::KeyA,
        66 => KeyCode::KeyB,
        67 => KeyCode::KeyC,
        68 => KeyCode::KeyD,
        69 => KeyCode::KeyE,
        70 => KeyCode::KeyF,
        71 => KeyCode::KeyG,
        72 => KeyCode::KeyH,
        73 => KeyCode::KeyI,
        74 => KeyCode::KeyJ,
        75 => KeyCode::KeyK,
        76 => KeyCode::KeyL,
        77 => KeyCode::KeyM,
        78 => KeyCode::KeyN,
        79 => KeyCode::KeyO,
        80 => KeyCode::KeyP,
        81 => KeyCode::KeyQ,
        82 => KeyCode::KeyR,
        83 => KeyCode::KeyS,
        84 => KeyCode::KeyT,
        85 => KeyCode::KeyU,
        86 => KeyCode::KeyV,
        87 => KeyCode::KeyW,
        88 => KeyCode::KeyX,
        89 => KeyCode::KeyY,
        90 => KeyCode::KeyZ,
        256 => KeyCode::Escape,
        257 => KeyCode::Enter,
        258 => KeyCode::Tab,
        259 => KeyCode::Backspace,
        260 => KeyCode::Insert,
        261 => KeyCode::Delete,
        262 => KeyCode::ArrowRight,
        263 => KeyCode::ArrowLeft,
        264 => KeyCode::ArrowDown,
        265 => KeyCode::ArrowUp,
        266 => KeyCode::PageUp,
        267 => KeyCode::PageDown,
        268 => KeyCode::Home,
        269 => KeyCode::End,
        290 => KeyCode::F1,
        291 => KeyCode::F2,
        292 => KeyCode::F3,
        293 => KeyCode::F4,
        294 => KeyCode::F5,
        295 => KeyCode::F6,
        296 => KeyCode::F7,
        297 => KeyCode::F8,
        298 => KeyCode::F9,
        299 => KeyCode::F10,
        300 => KeyCode::F11,
        301 => KeyCode::F12,
        340 => KeyCode::ShiftLeft,
        344 => KeyCode::ShiftRight,
        341 => KeyCode::CtrlLeft,
        345 => KeyCode::CtrlRight,
        _ => return None,
    };
    Some(key)
}

fn rgba(color: Color) -> [u8; 4] {
    [color.r, color.g, color.b, color.a]
}

/// Global UI text scale: editor layouts author compact base sizes (9-11 px);
/// scale them up so the rendered text stays readable on 1080p+ windows.
const UI_FONT_SCALE: f32 = 1.32;
const UI_FONT_MIN: f32 = 11.5;

fn ui_font_size(size: f32) -> f32 {
    if !size.is_finite() || size <= 0.0 {
        return size;
    }
    (size * UI_FONT_SCALE).max(UI_FONT_MIN)
}

fn approx_text_width(text: &str, size: f32) -> f32 {
    let size = ui_font_size(size);
    text.chars().count() as f32 * size * 0.56
}

const ELLIPSIS: char = '…';
const TEXT_WIDTH_CONSERVATIVE: f32 = 0.64;
/// Slightly wider factor for fitting real TTF labels so the trailing `…` is
/// never clipped by the text column.
const TEXT_FIT_FACTOR: f32 = 0.68;
const STATUS_TEXT_SIZE: f32 = 11.0;
const STATUS_PADDING_X: f32 = 10.0;
const STATUS_SEGMENT_GAP: f32 = 18.0;
const STATUS_RIGHT_GAP: f32 = 12.0;
const STATUS_RIGHT_MAX_FRACTION: f32 = 0.45;
const RIGGING_BUTTON_GAP: f32 = 6.0;

/// Truncate `text` to fit `max_width` using the deterministic width estimate,
/// appending `…` when characters were removed.
fn fit_text_with_ellipsis(text: &str, max_width: f32, size: f32) -> String {
    if text.is_empty()
        || !max_width.is_finite()
        || max_width <= 0.0
        || !size.is_finite()
        || size <= 0.0
    {
        return String::new();
    }
    let size = ui_font_size(size);
    let char_width = size * 0.56;
    let max_chars = (max_width / char_width).floor() as usize;
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    if max_chars == 0 {
        return String::new();
    }
    if max_chars == 1 {
        return ELLIPSIS.to_string();
    }
    let mut fitted: String = text.chars().take(max_chars - 1).collect();
    fitted.push(ELLIPSIS);
    fitted
}

/// Conservative text width estimate matching the real Cyrillic TTF metrics
/// closely enough that labels are ellipsized before they can clip or overlap.
fn text_width_est(text: &str, size: f32) -> f32 {
    if !size.is_finite() || size <= 0.0 {
        return 0.0;
    }
    let size = ui_font_size(size);
    text.chars().count() as f32 * size * TEXT_WIDTH_CONSERVATIVE
}

/// Fit text using the conservative width estimate and append `…` when cut.
///
/// A small right margin is reserved so real TTF glyphs wider than the estimate
/// never push the ellipsis outside the clipped label column.
fn fit_text_wide(text: &str, max_width: f32, size: f32) -> String {
    if text.is_empty()
        || !max_width.is_finite()
        || max_width <= 0.0
        || !size.is_finite()
        || size <= 0.0
    {
        return String::new();
    }
    let size = ui_font_size(size);
    let usable = (max_width - size * 0.30).max(0.0);
    let max_chars = (usable / (size * TEXT_FIT_FACTOR)).floor() as usize;
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    if max_chars == 0 {
        return if max_width >= size * 0.5 {
            ELLIPSIS.to_string()
        } else {
            String::new()
        };
    }
    if max_chars == 1 {
        return ELLIPSIS.to_string();
    }
    let mut fitted: String = text.chars().take(max_chars - 1).collect();
    fitted.push(ELLIPSIS);
    fitted
}

#[derive(Clone, Debug, PartialEq)]
struct StatusSegmentLayout {
    text: String,
    x: f32,
    width: f32,
}

#[derive(Clone, Debug, PartialEq)]
struct StatusBarLayout {
    left: Vec<Option<StatusSegmentLayout>>,
    error: Option<StatusSegmentLayout>,
    right: StatusSegmentLayout,
}

fn layout_status_bar(
    window_width: f32,
    right_label: &str,
    left_labels: &[&str],
    error_label: Option<&str>,
) -> StatusBarLayout {
    let empty_right = StatusSegmentLayout {
        text: String::new(),
        x: 0.0,
        width: 0.0,
    };
    if !window_width.is_finite() || window_width <= 0.0 {
        return StatusBarLayout {
            left: vec![None; left_labels.len()],
            error: None,
            right: empty_right,
        };
    }
    let margin = STATUS_PADDING_X.min(window_width * 0.25).max(0.0);
    let max_right_width = (window_width * STATUS_RIGHT_MAX_FRACTION)
        .min((window_width - margin * 2.0).max(0.0))
        .max(0.0);
    let right_text = fit_text_with_ellipsis(right_label, max_right_width, STATUS_TEXT_SIZE);
    let right_width = approx_text_width(&right_text, STATUS_TEXT_SIZE);
    let right_x = (window_width - margin - right_width).max(margin);
    let right = StatusSegmentLayout {
        text: right_text,
        x: right_x,
        width: right_width,
    };
    let left_limit = (right_x - STATUS_RIGHT_GAP).max(margin);
    let mut left = vec![None; left_labels.len()];
    let mut cursor_x = margin;
    let mut blocked = false;
    for (index, label) in left_labels.iter().enumerate() {
        if blocked || cursor_x >= left_limit {
            break;
        }
        let available = left_limit - cursor_x;
        if available < ui_font_size(STATUS_TEXT_SIZE) * 0.56 {
            break;
        }
        let fitted = fit_text_with_ellipsis(label, available, STATUS_TEXT_SIZE);
        if fitted.is_empty() {
            break;
        }
        let width = approx_text_width(&fitted, STATUS_TEXT_SIZE);
        let truncated = fitted != **label;
        left[index] = Some(StatusSegmentLayout {
            text: fitted,
            x: cursor_x,
            width,
        });
        cursor_x += width + STATUS_SEGMENT_GAP;
        if truncated {
            blocked = true;
        }
    }
    let mut error = None;
    if let Some(label) = error_label {
        if !blocked && cursor_x < left_limit {
            let available = left_limit - cursor_x;
            if available >= ui_font_size(STATUS_TEXT_SIZE) * 0.56 {
                let fitted = fit_text_with_ellipsis(label, available, STATUS_TEXT_SIZE);
                if !fitted.is_empty() {
                    let width = approx_text_width(&fitted, STATUS_TEXT_SIZE);
                    error = Some(StatusSegmentLayout {
                        text: fitted,
                        x: cursor_x,
                        width,
                    });
                }
            }
        }
    }
    StatusBarLayout { left, error, right }
}

fn layout_button_flow(
    labels: &[&str],
    x: f32,
    y: f32,
    right: f32,
    content: Rect,
    text_size: f32,
    padding: f32,
    min_width: f32,
    height: f32,
) -> (Vec<Rect>, f32) {
    let mut rects = Vec::with_capacity(labels.len());
    let available_total = (right - x).max(0.0);
    let mut cursor_x = x;
    let mut cursor_y = y;
    for label in labels {
        let desired = (text_width_est(label, text_size) + padding).max(min_width);
        let width = desired.min(available_total).max(0.0);
        if width <= 0.0 {
            rects.push(make_rect(x, cursor_y, x, cursor_y + height, content));
            continue;
        }
        if cursor_x > x && cursor_x + width > right + 0.001 {
            cursor_x = x;
            cursor_y += height + RIGGING_BUTTON_GAP;
        }
        let left = cursor_x;
        let right_edge = (left + width).min(right.max(left));
        rects.push(make_rect(
            left,
            cursor_y,
            right_edge,
            cursor_y + height,
            content,
        ));
        cursor_x = right_edge + RIGGING_BUTTON_GAP;
    }
    let next_y = if labels.is_empty() {
        y
    } else {
        cursor_y + height + RIGGING_BUTTON_GAP
    };
    (rects, next_y)
}

fn make_rect(x0: f32, y0: f32, x1: f32, y1: f32, fallback: Rect) -> Rect {
    Rect::new(Vec2::new(x0, y0), Vec2::new(x1, y1)).unwrap_or(fallback)
}

fn fill_rect(ui: &mut Ui, ppp: f32, rect: Rect, color: Color) -> Result<(), String> {
    ui.draw_list_mut()
        .rect_logical(rect, ppp, color, 0, UiShader::Rect)
        .map_err(|error| error.to_string())
}

fn outline_rect(
    ui: &mut Ui,
    ppp: f32,
    rect: Rect,
    thickness: f32,
    color: Color,
) -> Result<(), String> {
    let physical = rect.to_physical(ppp).map_err(|error| error.to_string())?;
    ui.draw_list_mut()
        .rect_outline(physical, thickness * ppp, color, 0, UiShader::Rect)
        .map_err(|error| error.to_string())
}

fn draw_text(
    ui: &mut Ui,
    text: &mut TextPainter,
    ppp: f32,
    value: &str,
    x: f32,
    y: f32,
    size: f32,
    color: Color,
) -> Result<(), String> {
    let size = ui_font_size(size);
    let list = ui.draw_list_mut();
    text.draw(list, value, x, y, size, rgba(color), ppp)?;
    Ok(())
}

fn ui_button_feedback(
    ui: &mut Ui,
    text: &mut TextPainter,
    ppp: f32,
    key: &str,
    rect: Rect,
    label: &str,
    enabled: bool,
    fg: Color,
    size: f32,
) -> Result<(bool, bool), String> {
    if rect.width() <= 0.0 || rect.height() <= 0.0 {
        return Ok((false, false));
    }
    let response = ui
        .button(key, rect, enabled)
        .map_err(|error| error.to_string())?;
    if !label.is_empty() {
        let fitted = fit_text_wide(label, (rect.width() - 4.0).max(0.0), size);
        if !fitted.is_empty() {
            let width = text_width_est(&fitted, size);
            let scaled = ui_font_size(size);
            let x = rect.min.x + ((rect.width() - width) * 0.5).max(2.0);
            let y = rect.min.y + (rect.height() - scaled * 1.25).max(0.0) * 0.5;
            let clip = ClipRect::from_logical(rect, ppp).map_err(|error| error.to_string())?;
            ui.draw_list_mut()
                .push_clip(clip)
                .map_err(|error| error.to_string())?;
            let draw_result = draw_text(ui, text, ppp, &fitted, x, y, size, fg);
            let _ = ui.draw_list_mut().pop_clip();
            draw_result?;
        }
    }
    Ok((response.clicked(), response.hovered()))
}

fn ui_button_sized(
    ui: &mut Ui,
    text: &mut TextPainter,
    ppp: f32,
    key: &str,
    rect: Rect,
    label: &str,
    enabled: bool,
    fg: Color,
    size: f32,
) -> Result<bool, String> {
    Ok(ui_button_feedback(ui, text, ppp, key, rect, label, enabled, fg, size)?.0)
}

fn ui_tinted_button(
    ui: &mut Ui,
    text: &mut TextPainter,
    ppp: f32,
    key: &str,
    rect: Rect,
    label: &str,
    active: bool,
    active_fill: Color,
    fg: Color,
    size: f32,
) -> Result<(bool, bool), String> {
    if rect.width() <= 0.0 || rect.height() <= 0.0 {
        return Ok((false, false));
    }
    let response = ui
        .button(key, rect, true)
        .map_err(|error| error.to_string())?;
    if active {
        fill_rect(ui, ppp, rect, active_fill)?;
    }
    if !label.is_empty() {
        let fitted = fit_text_wide(label, (rect.width() - 4.0).max(0.0), size);
        if !fitted.is_empty() {
            let width = text_width_est(&fitted, size);
            let scaled = ui_font_size(size);
            let x = rect.min.x + ((rect.width() - width) * 0.5).max(2.0);
            let y = rect.min.y + (rect.height() - scaled * 1.25).max(0.0) * 0.5;
            let clip = ClipRect::from_logical(rect, ppp).map_err(|error| error.to_string())?;
            ui.draw_list_mut()
                .push_clip(clip)
                .map_err(|error| error.to_string())?;
            let draw_result = draw_text(ui, text, ppp, &fitted, x, y, size, fg);
            let _ = ui.draw_list_mut().pop_clip();
            draw_result?;
        }
    }
    Ok((response.clicked(), response.hovered()))
}

fn ui_button(
    ui: &mut Ui,
    text: &mut TextPainter,
    ppp: f32,
    key: &str,
    rect: Rect,
    label: &str,
    enabled: bool,
    fg: Color,
) -> Result<bool, String> {
    ui_button_sized(ui, text, ppp, key, rect, label, enabled, fg, 11.0)
}

fn ui_slider(
    ui: &mut Ui,
    key: &str,
    rect: Rect,
    value: &mut f32,
    min: f32,
    max: f32,
    enabled: bool,
) -> Result<bool, String> {
    let response = ui
        .slider(key, rect, value, min, max, enabled)
        .map_err(|error| error.to_string())?;
    Ok(response.changed())
}

fn draw_wrapped(
    ui: &mut Ui,
    text: &mut TextPainter,
    ppp: f32,
    value: &str,
    x: f32,
    y: f32,
    max_width: f32,
    size: f32,
    color: Color,
) -> Result<f32, String> {
    let max_chars = ((max_width / (size * 0.56)).floor() as usize).max(8);
    let mut lines: Vec<String> = Vec::new();
    let mut current = String::new();
    for word in value.split_whitespace() {
        let word_chars = word.chars().count();
        if word_chars > max_chars {
            if !current.is_empty() {
                lines.push(std::mem::take(&mut current));
            }
            let mut chunk = String::new();
            let mut chunk_chars = 0_usize;
            for ch in word.chars() {
                if chunk_chars >= max_chars {
                    lines.push(std::mem::take(&mut chunk));
                    chunk_chars = 0;
                }
                chunk.push(ch);
                chunk_chars += 1;
            }
            current = chunk;
        } else if current.is_empty() {
            current.push_str(word);
        } else if current.chars().count() + 1 + word_chars <= max_chars {
            current.push(' ');
            current.push_str(word);
        } else {
            lines.push(std::mem::take(&mut current));
            current.push_str(word);
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    if lines.is_empty() && !value.is_empty() {
        lines.push(value.chars().take(max_chars).collect());
    }
    let line_height = ui_font_size(size) * 1.38;
    let mut cursor_y = y;
    for line in lines {
        draw_text(ui, text, ppp, &line, x, cursor_y, size, color)?;
        cursor_y += line_height;
    }
    Ok(cursor_y)
}

fn build_frame(ctx: &mut FrameCtx<'_>) -> Result<(), String> {
    if ctx.model.project_manager.open {
        return draw_project_manager_modal(ctx);
    }
    if ctx.model.session_panel_is_open() {
        return draw_session_modal(ctx);
    }
    // 1. Dock chrome (leaf tab bars, tabs, close buttons, splitters, floating frames).
    let lang = ctx.model.lang;
    let dock_list = ctx
        .model
        .dock
        .build_draw_list(ctx.dock_viewport, ctx.ppp)
        .map_err(|error| lang::msg_with_error(lang, lang.s().err_dock_draw, &error.to_string()))?;
    ctx.ui.draw_list_mut().batches.extend(dock_list.batches);

    // 2. Compact top bar.
    draw_top_bar(ctx)?;

    // 3. Panel content in z-order: docked leaves, then floating windows.
    let lang = ctx.model.lang;
    let placements = ctx
        .model
        .dock
        .layout()
        .layout(ctx.dock_viewport)
        .map_err(|error| {
            lang::msg_with_error(lang, lang.s().err_dock_layout, &error.to_string())
        })?;
    for placement in placements {
        if let Some(panel) = panel_from_id(placement.panel) {
            if let Some(content) = leaf_content_rect(placement.rect, DOCK_TAB_BAR_HEIGHT) {
                draw_panel(ctx, panel, content, placement.rect, false)?;
            }
        }
    }
    let floating: Vec<_> = ctx.model.dock.layout().floating().to_vec();
    for entry in floating {
        if let Some(panel) = panel_from_id(entry.panel) {
            if let Some(content) = leaf_content_rect(entry.rect, DOCK_TAB_BAR_HEIGHT) {
                draw_panel(ctx, panel, content, entry.rect, true)?;
            }
        }
    }

    // 4. Tab/title labels over the dock chrome.
    draw_dock_labels(ctx)?;

    // 5. Bottom strip collapse/expand control.
    draw_bottom_collapse_control(ctx)?;

    // 6. Fixed status bar.
    draw_status_bar(ctx)?;

    // 7. Active top dropdown/search palette and hover tooltip (topmost overlays).
    if *ctx.top_menu != TopMenuMode::Closed {
        draw_top_menu(ctx)?;
    }
    draw_tooltip(ctx)?;
    Ok(())
}

const PM_ROW_HEIGHT: f32 = 27.0;
const PM_MAX_VISIBLE_ROWS: usize = 12;

#[derive(Clone, Debug, PartialEq)]
struct ProjectManagerLayout {
    rect: Rect,
    close: Rect,
    tabs: [Rect; 3],
    up: Rect,
    path: Rect,
    quick: Vec<(ProjectQuickLocation, Rect)>,
    browser_header: Option<Rect>,
    list: Rect,
    rows: Vec<(usize, Rect)>,
    scroll_up: Option<Rect>,
    scroll_down: Option<Rect>,
    action_primary: Option<Rect>,
    action_secondary: Option<Rect>,
    recent_header: Option<Rect>,
    recent_rows: Vec<(usize, Rect)>,
    recent_empty: Option<Rect>,
    message: Option<Rect>,
}

fn empty_project_manager_layout() -> ProjectManagerLayout {
    ProjectManagerLayout {
        rect: empty_rect(),
        close: empty_rect(),
        tabs: [empty_rect(); 3],
        up: empty_rect(),
        path: empty_rect(),
        quick: Vec::new(),
        browser_header: None,
        list: empty_rect(),
        rows: Vec::new(),
        scroll_up: None,
        scroll_down: None,
        action_primary: None,
        action_secondary: None,
        recent_header: None,
        recent_rows: Vec::new(),
        recent_empty: None,
        message: None,
    }
}

fn layout_project_manager(window: Vec2, model: &EditorModel) -> ProjectManagerLayout {
    let mut layout = empty_project_manager_layout();
    if !window.x.is_finite() || !window.y.is_finite() || window.x < 240.0 || window.y < 200.0 {
        return layout;
    }
    let margin = if window.x >= 640.0 { 20.0 } else { 6.0 };
    let width = (window.x * 0.84)
        .clamp(260.0, 760.0)
        .min((window.x - margin * 2.0).max(0.0));
    let height = (window.y * 0.86)
        .clamp(220.0, 620.0)
        .min((window.y - margin * 2.0).max(0.0));
    if width < 200.0 || height < 160.0 {
        return layout;
    }
    let x = ((window.x - width) * 0.5).max(0.0);
    let y = ((window.y - height) * 0.5).max(0.0);
    let rect = make_rect(x, y, x + width, y + height, empty_rect());
    let pad = 10.0;
    let left = rect.min.x + pad;
    let right = rect.max.x - pad;
    let top = rect.min.y + pad;
    let bottom = rect.max.y - pad;
    let inner_w = (right - left).max(0.0);
    if inner_w < 120.0 || bottom - top < 100.0 {
        return layout;
    }
    layout.rect = rect;
    layout.close = make_rect(
        (right - 62.0).max(left + 80.0),
        top,
        right,
        top + 22.0,
        rect,
    );
    let tabs_y = top + 26.0;
    let tab_gap = 4.0;
    let tab_w = ((inner_w - tab_gap * 2.0) / 3.0).max(0.0);
    for (index, slot) in layout.tabs.iter_mut().enumerate() {
        let tab_left = left + index as f32 * (tab_w + tab_gap);
        *slot = make_rect(tab_left, tabs_y, tab_left + tab_w, tabs_y + 24.0, rect);
    }
    let nav_y = tabs_y + 28.0;
    let up_w = 74.0_f32.min(inner_w * 0.25);
    layout.up = make_rect(left, nav_y, left + up_w, nav_y + 22.0, rect);
    layout.path = make_rect(layout.up.max.x + 6.0, nav_y, right, nav_y + 22.0, rect);
    let quick_y = nav_y + 26.0;
    let mut cursor_x = left;
    for quick in ProjectQuickLocation::ALL {
        let label = quick.label(model.lang);
        let width = compact_label_width(label, 10.0, 10.0, 34.0);
        if cursor_x + width > right + 0.01 {
            break;
        }
        let quick_rect = make_rect(cursor_x, quick_y, cursor_x + width, quick_y + 22.0, rect);
        layout.quick.push((quick, quick_rect));
        cursor_x += width + 4.0;
    }
    if layout.quick.is_empty() {
        layout.quick.push((
            ProjectQuickLocation::Home,
            make_rect(left, quick_y, left + 60.0, quick_y + 22.0, rect),
        ));
    }
    let header_y = quick_y + 26.0;
    layout.browser_header = Some(make_rect(left, header_y, right, header_y + 16.0, rect));
    let list_top = header_y + 18.0;

    // Allocate bottom-up: message, action row, recent list.
    let mut remaining_bottom = bottom;
    if model.project_manager.message.is_some() {
        layout.message = Some(make_rect(
            left,
            remaining_bottom - 16.0,
            right,
            remaining_bottom,
            rect,
        ));
        remaining_bottom -= 20.0;
    }
    let action_h = 24.0;
    let action_y = remaining_bottom - action_h;
    if action_y > list_top + 24.0 {
        match model.project_manager.tab {
            ProjectManagerTab::New => {
                let primary_w = 160.0_f32.min(inner_w * 0.48);
                layout.action_primary = Some(make_rect(
                    left,
                    action_y,
                    left + primary_w,
                    action_y + action_h,
                    rect,
                ));
                let secondary_left = left + primary_w + 6.0;
                if secondary_left + 120.0 <= right {
                    layout.action_secondary = Some(make_rect(
                        secondary_left,
                        action_y,
                        (secondary_left + 220.0).min(right),
                        action_y + action_h,
                        rect,
                    ));
                }
            }
            ProjectManagerTab::Open | ProjectManagerTab::SaveAs => {
                let primary_w = 180.0_f32.min(inner_w * 0.52);
                layout.action_primary = Some(make_rect(
                    left,
                    action_y,
                    left + primary_w,
                    action_y + action_h,
                    rect,
                ));
            }
        }
        remaining_bottom = action_y - 8.0;
    }
    let recent_len = model.project_manager.recent.len();
    let recent_visible = if model.project_manager.recent.is_empty() {
        0
    } else {
        recent_len.min(3)
    };
    let recent_block = 16.0
        + if recent_visible == 0 {
            18.0
        } else {
            recent_visible as f32 * 20.0
        };
    let recent_top = remaining_bottom - recent_block;
    if recent_top > list_top + 20.0 {
        layout.recent_header = Some(make_rect(left, recent_top, right, recent_top + 16.0, rect));
        if recent_visible == 0 {
            layout.recent_empty = Some(make_rect(
                left,
                recent_top + 16.0,
                right,
                recent_top + 34.0,
                rect,
            ));
        } else {
            for index in 0..recent_visible {
                let row_top = recent_top + 16.0 + index as f32 * 20.0;
                layout
                    .recent_rows
                    .push((index, make_rect(left, row_top, right, row_top + 18.0, rect)));
            }
        }
        remaining_bottom = recent_top - 6.0;
    }
    let list_bottom = remaining_bottom.max(list_top);
    if list_bottom - list_top < 20.0 {
        return layout;
    }
    layout.list = make_rect(left, list_top, right, list_bottom, rect);
    let entries_len = model.project_manager.entries.len();
    let capacity = (((list_bottom - list_top - 2.0) / PM_ROW_HEIGHT)
        .floor()
        .max(0.0) as usize)
        .min(PM_MAX_VISIBLE_ROWS);
    if capacity == 0 {
        return layout;
    }
    let needs_scroll = entries_len > capacity;
    let row_right = if needs_scroll { right - 26.0 } else { right };
    let max_scroll = entries_len.saturating_sub(capacity);
    let start = model.project_manager.scroll.min(max_scroll);
    for offset in 0..capacity.min(entries_len.saturating_sub(start)) {
        let index = start + offset;
        let row_top = list_top + offset as f32 * PM_ROW_HEIGHT;
        layout.rows.push((
            index,
            make_rect(
                left,
                row_top,
                row_right,
                row_top + PM_ROW_HEIGHT - 2.0,
                rect,
            ),
        ));
    }
    if needs_scroll {
        let scroll_x = right - 22.0;
        let half = ((list_bottom - list_top) * 0.5).max(22.0);
        layout.scroll_up = Some(make_rect(
            scroll_x,
            list_top,
            right,
            (list_top + half).min(list_bottom),
            rect,
        ));
        layout.scroll_down = Some(make_rect(
            scroll_x,
            (list_top + half).min(list_bottom),
            right,
            list_bottom,
            rect,
        ));
    }
    layout
}

fn draw_project_manager_modal(ctx: &mut FrameCtx<'_>) -> Result<(), String> {
    let theme = ctx.theme.clone();
    let ppp = ctx.ppp;
    let lang = ctx.model.lang;
    let s = lang.s();
    let window_size = ctx.window_size;
    let full = make_rect(0.0, 0.0, window_size.x, window_size.y, empty_rect());
    fill_rect(ctx.ui, ppp, full, theme.colors.background.with_alpha(215))?;
    let layout = layout_project_manager(window_size, ctx.model);
    if layout.rect.width() <= 0.0 || layout.rect.height() <= 0.0 {
        return Ok(());
    }
    fill_rect(ctx.ui, ppp, layout.rect, theme.colors.surface_alt)?;
    outline_rect(
        ctx.ui,
        ppp,
        layout.rect,
        1.0,
        theme.colors.accent.with_alpha(200),
    )?;
    let clip = ClipRect::from_logical(layout.rect, ppp).map_err(|error| error.to_string())?;
    ctx.ui
        .draw_list_mut()
        .push_clip(clip)
        .map_err(|error| error.to_string())?;
    let result = (|| -> Result<(), String> {
        let inner_left = layout.rect.min.x + 10.0;
        let top = layout.rect.min.y + 10.0;
        let title = fit_text_wide(s.pm_title, layout.close.min.x - inner_left - 8.0, 14.0);
        draw_text(
            ctx.ui,
            ctx.text,
            ppp,
            &title,
            inner_left,
            top + 3.0,
            14.0,
            theme.colors.text,
        )?;
        let (close_clicked, _) = ui_button_feedback(
            ctx.ui,
            ctx.text,
            ppp,
            "pm.close",
            layout.close,
            s.pm_close,
            true,
            theme.colors.text,
            10.0,
        )?;
        if close_clicked {
            ctx.model.close_project_manager();
        }
        let mut active_tab = ctx.model.project_manager.tab;
        for (index, tab) in ProjectManagerTab::ALL.into_iter().enumerate() {
            let rect = layout.tabs[index];
            if rect.width() <= 0.0 {
                continue;
            }
            let (clicked, _) = ui_tinted_button(
                ctx.ui,
                ctx.text,
                ppp,
                &format!("pm.tab.{index}"),
                rect,
                tab.label(lang),
                active_tab == tab,
                theme.colors.accent.with_alpha(70),
                if active_tab == tab {
                    theme.colors.text
                } else {
                    theme.colors.text_muted
                },
                10.5,
            )?;
            if clicked {
                active_tab = tab;
                ctx.model.set_project_manager_tab(tab);
            }
        }
        let (up_clicked, _) = ui_button_feedback(
            ctx.ui,
            ctx.text,
            ppp,
            "pm.up",
            layout.up,
            s.pm_up,
            true,
            theme.colors.text,
            10.0,
        )?;
        if up_clicked {
            let _ = ctx.model.project_manager_go_up();
        }
        let dir_text = ctx.model.project_manager.browser_dir.display().to_string();
        let dir_fitted = fit_text_wide(&dir_text, layout.path.width() - 4.0, 10.0);
        if !dir_fitted.is_empty() {
            draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &dir_fitted,
                layout.path.min.x + 2.0,
                layout.path.min.y + 5.0,
                10.0,
                theme.colors.text_muted,
            )?;
        }
        for (index, (quick, rect)) in layout.quick.iter().enumerate() {
            let available = ctx
                .model
                .quick_location_path(*quick)
                .is_some_and(|path| path.is_dir());
            let (clicked, _) = ui_button_feedback(
                ctx.ui,
                ctx.text,
                ppp,
                &format!("pm.quick.{index}"),
                *rect,
                quick.label(lang),
                available,
                if available {
                    theme.colors.text
                } else {
                    theme.colors.text_disabled
                },
                10.0,
            )?;
            if clicked {
                let _ = ctx.model.project_manager_go_quick(*quick);
            }
        }
        if let Some(header) = layout.browser_header {
            let label = format!(
                "{} ({}):",
                s.pm_browser_header,
                ctx.model.project_manager.entries.len()
            );
            let fitted = fit_text_wide(&label, header.width(), 10.0);
            draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted,
                header.min.x + 2.0,
                header.min.y + 1.0,
                10.0,
                theme.colors.text_muted,
            )?;
        }
        let entries = ctx.model.project_manager.entries.clone();
        if entries.is_empty() && layout.rows.is_empty() {
            let fitted = fit_text_wide(s.pm_no_dirs, layout.list.width() - 4.0, 10.5);
            draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted,
                layout.list.min.x + 4.0,
                layout.list.min.y + 4.0,
                10.5,
                theme.colors.text_muted,
            )?;
        }
        for (index, row) in &layout.rows {
            let Some(entry) = entries.get(*index) else {
                continue;
            };
            let label = if entry.has_manifest {
                format!("{} [{}]", entry.name, s.pm_project_tag)
            } else {
                entry.name.clone()
            };
            let (clicked, _) = ui_button_feedback(
                ctx.ui,
                ctx.text,
                ppp,
                &format!("pm.dir.{index}"),
                *row,
                &label,
                true,
                if entry.has_manifest {
                    theme.colors.accent
                } else {
                    theme.colors.text
                },
                10.5,
            )?;
            if clicked {
                let _ = ctx.model.project_manager_enter(*index);
            }
        }
        if let Some(up) = layout.scroll_up {
            let (clicked, _) = ui_button_feedback(
                ctx.ui,
                ctx.text,
                ppp,
                "pm.scroll.up",
                up,
                s.pm_scroll_up,
                true,
                theme.colors.text_muted,
                9.5,
            )?;
            if clicked {
                ctx.model.project_manager_scroll_by(-1);
            }
        }
        if let Some(down) = layout.scroll_down {
            let (clicked, _) = ui_button_feedback(
                ctx.ui,
                ctx.text,
                ppp,
                "pm.scroll.down",
                down,
                s.pm_scroll_down,
                true,
                theme.colors.text_muted,
                9.5,
            )?;
            if clicked {
                ctx.model.project_manager_scroll_by(1);
            }
        }
        if let Some(primary) = layout.action_primary {
            let label = match active_tab {
                ProjectManagerTab::New => s.pm_create_project,
                ProjectManagerTab::Open => s.pm_open_project,
                ProjectManagerTab::SaveAs => s.pm_save_here,
            };
            let (clicked, _) = ui_tinted_button(
                ctx.ui,
                ctx.text,
                ppp,
                "pm.action.primary",
                primary,
                label,
                true,
                theme.colors.accent.with_alpha(70),
                theme.colors.text,
                10.5,
            )?;
            if clicked {
                match active_tab {
                    ProjectManagerTab::New => {
                        let _ = ctx.model.project_manager_create_new();
                    }
                    ProjectManagerTab::Open => {
                        let _ = ctx.model.project_manager_open_current();
                    }
                    ProjectManagerTab::SaveAs => {
                        let _ = ctx.model.project_manager_save_as_current();
                    }
                }
            }
        }
        if let Some(secondary) = layout.action_secondary {
            let label = s.pm_create_here;
            let enabled = ctx.model.project_manager_current_dir_is_empty();
            let (clicked, _) = ui_button_feedback(
                ctx.ui,
                ctx.text,
                ppp,
                "pm.action.secondary",
                secondary,
                label,
                enabled,
                if enabled {
                    theme.colors.text
                } else {
                    theme.colors.text_disabled
                },
                10.5,
            )?;
            if clicked {
                let _ = ctx.model.project_manager_create_in_current();
            }
        }
        if let Some(header) = layout.recent_header {
            let fitted = fit_text_wide(s.pm_recent_header, header.width(), 10.0);
            draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted,
                header.min.x + 2.0,
                header.min.y + 1.0,
                10.0,
                theme.colors.text_muted,
            )?;
        }
        let recent = ctx.model.project_manager.recent.entries().to_vec();
        if let Some(empty) = layout.recent_empty {
            let fitted = fit_text_wide(s.pm_recent_empty, empty.width() - 4.0, 10.0);
            draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted,
                empty.min.x + 4.0,
                empty.min.y + 2.0,
                10.0,
                theme.colors.text_muted,
            )?;
        }
        for (index, row) in &layout.recent_rows {
            let Some(path) = recent.get(*index) else {
                continue;
            };
            let label = path.display().to_string();
            let (clicked, _) = ui_button_feedback(
                ctx.ui,
                ctx.text,
                ppp,
                &format!("pm.recent.{index}"),
                *row,
                &label,
                true,
                theme.colors.text,
                10.0,
            )?;
            if clicked {
                let _ = ctx.model.project_manager_open_recent(*index);
            }
        }
        if let Some(rect) = layout.message {
            if let Some(message) = ctx.model.project_manager.message.clone() {
                let fitted = fit_text_wide(&message, rect.width() - 4.0, 10.0);
                if !fitted.is_empty() {
                    draw_text(
                        ctx.ui,
                        ctx.text,
                        ppp,
                        &fitted,
                        rect.min.x + 2.0,
                        rect.min.y + 2.0,
                        10.0,
                        if ctx.model.project_manager.message_is_error {
                            theme.colors.danger
                        } else {
                            theme.colors.accent
                        },
                    )?;
                }
            }
        }
        Ok(())
    })();
    let _ = ctx.ui.draw_list_mut().pop_clip();
    result
}

const SM_ROW_HEIGHT: f32 = 27.0;
const SM_MAX_VISIBLE_ROWS: usize = 8;
const SM_STATUS_LINES: usize = 6;
const SM_PEER_ROWS: usize = 4;
const SM_LEASE_ROWS: usize = 2;

#[derive(Clone, Debug, PartialEq)]
struct SessionModalLayout {
    rect: Rect,
    close: Rect,
    status: Rect,
    actions: [Rect; 4],
    hosts_header: Option<Rect>,
    host_list: Rect,
    host_rows: Vec<(usize, Rect)>,
    peers_header: Option<Rect>,
    peer_rows: Vec<Rect>,
    leases_header: Option<Rect>,
    lease_rows: Vec<Rect>,
    audit_header: Option<Rect>,
    audit_rows: Vec<Rect>,
    review_header: Option<Rect>,
    review_rows: Vec<(usize, Rect)>,
    review_input: Rect,
    review_add: Rect,
    review_resolve: Rect,
    review_delete: Rect,
    message: Option<Rect>,
}

fn empty_session_modal_layout() -> SessionModalLayout {
    SessionModalLayout {
        rect: empty_rect(),
        close: empty_rect(),
        status: empty_rect(),
        actions: [empty_rect(); 4],
        hosts_header: None,
        host_list: empty_rect(),
        host_rows: Vec::new(),
        peers_header: None,
        peer_rows: Vec::new(),
        leases_header: None,
        lease_rows: Vec::new(),
        audit_header: None,
        audit_rows: Vec::new(),
        review_header: None,
        review_rows: Vec::new(),
        review_input: empty_rect(),
        review_add: empty_rect(),
        review_resolve: empty_rect(),
        review_delete: empty_rect(),
        message: None,
    }
}

fn layout_session_modal(window: Vec2, model: &EditorModel) -> SessionModalLayout {
    let mut layout = empty_session_modal_layout();
    if !window.x.is_finite() || !window.y.is_finite() || window.x < 360.0 || window.y < 320.0 {
        return layout;
    }
    let margin = if window.x >= 640.0 { 16.0 } else { 6.0 };
    let width = (window.x * 0.90)
        .clamp(560.0, 980.0)
        .min((window.x - margin * 2.0).max(0.0));
    let height = (window.y * 0.92)
        .clamp(520.0, 760.0)
        .min((window.y - margin * 2.0).max(0.0));
    if width < 320.0 || height < 300.0 {
        return layout;
    }
    let x = ((window.x - width) * 0.5).max(0.0);
    let y = ((window.y - height) * 0.5).max(0.0);
    let rect = make_rect(x, y, x + width, y + height, empty_rect());
    let pad = 10.0;
    let left = rect.min.x + pad;
    let right = rect.max.x - pad;
    let top = rect.min.y + pad;
    let bottom = rect.max.y - pad;
    let inner_w = (right - left).max(0.0);
    if inner_w < 280.0 || bottom - top < 420.0 {
        return layout;
    }
    layout.rect = rect;
    layout.close = make_rect(
        (right - 86.0).max(left + 140.0),
        top,
        right,
        top + 28.0,
        rect,
    );
    let line_h = 16.0;
    let status_top = top + 32.0;
    let status_h = line_h * SM_STATUS_LINES as f32;
    layout.status = make_rect(left, status_top, right, status_top + status_h, rect);
    let actions_y = status_top + status_h + 4.0;
    let gap = 6.0;
    let action_w = ((inner_w - gap * 3.0) / 4.0).max(0.0);
    for (index, slot) in layout.actions.iter_mut().enumerate() {
        let action_left = left + index as f32 * (action_w + gap);
        *slot = make_rect(
            action_left,
            actions_y,
            action_left + action_w,
            actions_y + 28.0,
            rect,
        );
    }
    let hosts_header_y = actions_y + 34.0;
    layout.hosts_header = Some(make_rect(
        left,
        hosts_header_y,
        right,
        hosts_header_y + 20.0,
        rect,
    ));
    let list_top = hosts_header_y + 22.0;

    let mut bottom_cursor = bottom;
    let message_h = 22.0;
    if model.session_panel.message.is_some() {
        layout.message = Some(make_rect(
            left,
            bottom_cursor - message_h,
            right,
            bottom_cursor,
            rect,
        ));
        bottom_cursor -= message_h;
    }

    // Review section (bottom): input + buttons + rows + header.
    let review_input_h = 22.0;
    let review_btn_h = 22.0;
    let review_row_h = 16.0;
    let review_rows_n: usize = 2;
    let review_header_h = 18.0;
    let review_block = review_header_h
        + review_rows_n as f32 * review_row_h
        + 4.0
        + review_input_h
        + 4.0
        + review_btn_h;
    let review_top = (bottom_cursor - review_block).max(list_top);
    layout.review_header = Some(make_rect(
        left,
        review_top,
        right,
        review_top + review_header_h,
        rect,
    ));
    for row in 0..review_rows_n {
        let row_top = review_top + review_header_h + row as f32 * review_row_h;
        layout.review_rows.push((
            row,
            make_rect(left, row_top, right, row_top + review_row_h - 1.0, rect),
        ));
    }
    let review_input_top = review_top + review_header_h + review_rows_n as f32 * review_row_h + 2.0;
    let btn_w = ((inner_w - gap * 2.0) / 3.0).max(0.0);
    layout.review_input = make_rect(
        left,
        review_input_top,
        right,
        review_input_top + review_input_h,
        rect,
    );
    let review_btn_y = review_input_top + review_input_h + 2.0;
    layout.review_add = make_rect(
        left,
        review_btn_y,
        left + btn_w,
        review_btn_y + review_btn_h,
        rect,
    );
    layout.review_resolve = make_rect(
        left + btn_w + gap,
        review_btn_y,
        left + btn_w * 2.0 + gap,
        review_btn_y + review_btn_h,
        rect,
    );
    layout.review_delete = make_rect(
        left + (btn_w + gap) * 2.0,
        review_btn_y,
        left + (btn_w + gap) * 2.0 + btn_w,
        review_btn_y + review_btn_h,
        rect,
    );
    bottom_cursor = review_top - 2.0;

    // Audit section.
    let audit_row_h = 14.0;
    let audit_rows_n: usize = 2;
    let audit_header_h = 18.0;
    let audit_block = audit_header_h + audit_rows_n as f32 * audit_row_h;
    let audit_top = (bottom_cursor - audit_block).max(list_top);
    layout.audit_header = Some(make_rect(
        left,
        audit_top,
        right,
        audit_top + audit_header_h,
        rect,
    ));
    for row in 0..audit_rows_n {
        let row_top = audit_top + audit_header_h + row as f32 * audit_row_h;
        layout.audit_rows.push(make_rect(
            left,
            row_top,
            right,
            row_top + audit_row_h - 1.0,
            rect,
        ));
    }
    bottom_cursor = audit_top - 2.0;

    // Leases.
    let lease_line_h = 14.0;
    let lease_rows_n: usize = SM_LEASE_ROWS.min(2);
    let lease_block = 18.0 + lease_rows_n as f32 * lease_line_h;
    let leases_top = (bottom_cursor - lease_block).max(list_top);
    layout.leases_header = Some(make_rect(left, leases_top, right, leases_top + 18.0, rect));
    for row in 0..lease_rows_n {
        let row_top = leases_top + 18.0 + row as f32 * lease_line_h;
        layout.lease_rows.push(make_rect(
            left,
            row_top,
            right,
            row_top + lease_line_h,
            rect,
        ));
    }
    bottom_cursor = leases_top - 2.0;

    // Peers.
    let peer_row_h = 16.0;
    let peer_rows_n: usize = SM_PEER_ROWS.min(3);
    let peer_block = 18.0 + peer_rows_n as f32 * peer_row_h;
    let peers_top = (bottom_cursor - peer_block).max(list_top);
    layout.peers_header = Some(make_rect(left, peers_top, right, peers_top + 18.0, rect));
    for row in 0..peer_rows_n {
        let row_top = peers_top + 18.0 + row as f32 * peer_row_h;
        layout.peer_rows.push(make_rect(
            left,
            row_top,
            right,
            row_top + peer_row_h - 1.0,
            rect,
        ));
    }
    bottom_cursor = peers_top - 2.0;

    // Hosts list gets the remaining middle space.
    let list_bottom = bottom_cursor.max(list_top);
    layout.host_list = make_rect(left, list_top, right, list_bottom.max(list_top + 1.0), rect);
    if list_bottom - list_top >= 20.0 {
        let capacity = (((list_bottom - list_top - 2.0) / SM_ROW_HEIGHT)
            .floor()
            .max(0.0) as usize)
            .min(SM_MAX_VISIBLE_ROWS);
        let hosts = model.session_panel_hosts();
        for index in 0..capacity.min(hosts.len()) {
            let row_top = list_top + index as f32 * SM_ROW_HEIGHT;
            layout.host_rows.push((
                index,
                make_rect(left, row_top, right, row_top + SM_ROW_HEIGHT - 2.0, rect),
            ));
        }
    }
    layout
}

fn draw_session_modal(ctx: &mut FrameCtx<'_>) -> Result<(), String> {
    let theme = ctx.theme.clone();
    let ppp = ctx.ppp;
    let lang = ctx.model.lang;
    let s = lang.s();
    let window_size = ctx.window_size;
    let full = make_rect(0.0, 0.0, window_size.x, window_size.y, empty_rect());
    fill_rect(ctx.ui, ppp, full, theme.colors.background.with_alpha(215))?;
    let layout = layout_session_modal(window_size, ctx.model);
    if layout.rect.width() <= 0.0 || layout.rect.height() <= 0.0 {
        return Ok(());
    }
    fill_rect(ctx.ui, ppp, layout.rect, theme.colors.surface_alt)?;
    outline_rect(
        ctx.ui,
        ppp,
        layout.rect,
        1.0,
        theme.colors.accent.with_alpha(200),
    )?;
    let clip = ClipRect::from_logical(layout.rect, ppp).map_err(|error| error.to_string())?;
    ctx.ui
        .draw_list_mut()
        .push_clip(clip)
        .map_err(|error| error.to_string())?;
    let result = (|| -> Result<(), String> {
        let inner_left = layout.rect.min.x + 10.0;
        let top = layout.rect.min.y + 10.0;
        let title = fit_text_wide(
            s.session_panel_title,
            layout.close.min.x - inner_left - 8.0,
            14.0,
        );
        draw_text(
            ctx.ui,
            ctx.text,
            ppp,
            &title,
            inner_left,
            top + 3.0,
            14.0,
            theme.colors.text,
        )?;
        let (close_clicked, _) = ui_button_feedback(
            ctx.ui,
            ctx.text,
            ppp,
            "session.close",
            layout.close,
            s.session_close,
            true,
            theme.colors.text,
            10.0,
        )?;
        if close_clicked {
            ctx.model.close_session_panel();
            return Ok(());
        }

        let status_lines = ctx.model.session_panel_status_lines(lang);
        for (index, line) in status_lines.iter().take(SM_STATUS_LINES).enumerate() {
            let fitted = fit_text_wide(line, layout.status.width().max(0.0), 10.0);
            if fitted.is_empty() {
                continue;
            }
            draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted,
                layout.status.min.x,
                layout.status.min.y + index as f32 * 18.0 + 1.0,
                10.0,
                if index == 0 {
                    theme.colors.accent
                } else {
                    theme.colors.text_muted
                },
            )?;
        }

        let create_enabled = ctx.model.session_panel_create_enabled();
        let find_enabled = ctx.model.session_panel_find_enabled();
        let connect_enabled = ctx.model.session_panel_connect_enabled();
        let stop_enabled = ctx.model.session_panel_stop_enabled();
        let action_labels = [
            s.session_btn_create,
            s.session_btn_find,
            s.session_btn_connect,
            s.session_btn_stop,
        ];
        let action_enabled = [create_enabled, find_enabled, connect_enabled, stop_enabled];
        for (index, rect) in layout.actions.iter().enumerate() {
            let enabled = action_enabled[index];
            let (clicked, _) = ui_button_feedback(
                ctx.ui,
                ctx.text,
                ppp,
                &format!("session.action.{index}"),
                *rect,
                action_labels[index],
                enabled,
                if enabled {
                    theme.colors.text
                } else {
                    theme.colors.text_disabled
                },
                10.0,
            )?;
            if !clicked {
                continue;
            }
            match index {
                0 => {
                    let _ = ctx.model.session_panel_create_host();
                }
                1 => ctx.model.session_panel_scan_hosts(),
                2 => {
                    let _ = ctx.model.session_panel_connect_selected();
                }
                3 => ctx.model.stop_session(),
                _ => {}
            }
        }

        let hosts = ctx.model.session_panel_hosts();
        if let Some(header) = layout.hosts_header {
            let label = format!("{} ({}):", s.session_hosts_header, hosts.len());
            let fitted = fit_text_wide(&label, header.width(), 10.0);
            draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted,
                header.min.x + 2.0,
                header.min.y + 1.0,
                10.0,
                theme.colors.text_muted,
            )?;
        }
        if hosts.is_empty() {
            let fitted = fit_text_wide(
                s.session_hosts_empty,
                (layout.host_list.width() - 8.0).max(0.0),
                10.0,
            );
            if !fitted.is_empty() {
                draw_text(
                    ctx.ui,
                    ctx.text,
                    ppp,
                    &fitted,
                    layout.host_list.min.x + 4.0,
                    layout.host_list.min.y + 4.0,
                    10.0,
                    theme.colors.text_muted,
                )?;
            }
        }
        for (index, row) in &layout.host_rows {
            let Some(host) = hosts.get(*index) else {
                continue;
            };
            let selected = ctx.model.session_panel.selected_host == Some(host.addr);
            let label = host.label();
            let (clicked, _) = ui_tinted_button(
                ctx.ui,
                ctx.text,
                ppp,
                &format!("session.host.{index}"),
                *row,
                &label,
                selected,
                theme.colors.accent.with_alpha(70),
                if selected {
                    theme.colors.text
                } else {
                    theme.colors.text_muted
                },
                10.5,
            )?;
            if clicked {
                ctx.model.session_panel_select_host(host.addr);
                if ctx.model.session_panel_connect_enabled() {
                    let _ = ctx.model.session_panel_connect_selected();
                }
            }
        }

        let peers = ctx.model.session_panel_peer_lines(lang);
        if let Some(header) = layout.peers_header {
            let label = format!("{} ({}):", s.session_peers_header, peers.len());
            let fitted = fit_text_wide(&label, header.width(), 10.0);
            draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted,
                header.min.x + 2.0,
                header.min.y + 1.0,
                10.0,
                theme.colors.text_muted,
            )?;
        }
        for (row, rect) in layout.peer_rows.iter().enumerate() {
            let Some((label, color)) = peers.get(row) else {
                continue;
            };
            let swatch = make_rect(
                rect.min.x + 2.0,
                rect.min.y + 3.0,
                rect.min.x + 10.0,
                rect.min.y + 11.0,
                *rect,
            );
            fill_rect(
                ctx.ui,
                ppp,
                swatch,
                Color::new(color[0], color[1], color[2], 255),
            )?;
            let fitted = fit_text_wide(label, (rect.width() - 16.0).max(0.0), 10.0);
            if fitted.is_empty() {
                continue;
            }
            let text_rect = make_rect(rect.min.x + 14.0, rect.min.y, rect.max.x, rect.max.y, *rect);
            let clip = ClipRect::from_logical(text_rect, ppp).map_err(|error| error.to_string())?;
            ctx.ui
                .draw_list_mut()
                .push_clip(clip)
                .map_err(|error| error.to_string())?;
            let draw_result = draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted,
                rect.min.x + 14.0,
                rect.min.y + 1.0,
                10.0,
                theme.colors.text,
            );
            let _ = ctx.ui.draw_list_mut().pop_clip();
            draw_result?;
        }

        let leases = ctx.model.session_panel_lease_lines(lang);
        if let Some(header) = layout.leases_header {
            let fitted = fit_text_wide(s.session_leases_header, header.width(), 10.0);
            draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted,
                header.min.x + 2.0,
                header.min.y + 1.0,
                10.0,
                theme.colors.text_muted,
            )?;
        }
        if leases.is_empty() {
            if let Some(row) = layout.lease_rows.first() {
                let fitted =
                    fit_text_wide(s.session_lease_none, (row.width() - 8.0).max(0.0), 10.0);
                if !fitted.is_empty() {
                    draw_text(
                        ctx.ui,
                        ctx.text,
                        ppp,
                        &fitted,
                        row.min.x + 4.0,
                        row.min.y + 1.0,
                        10.0,
                        theme.colors.text_muted,
                    )?;
                }
            }
        } else {
            for (row, rect) in layout.lease_rows.iter().enumerate() {
                let Some(line) = leases.get(row) else {
                    continue;
                };
                let fitted = fit_text_wide(line, (rect.width() - 8.0).max(0.0), 10.0);
                if !fitted.is_empty() {
                    draw_text(
                        ctx.ui,
                        ctx.text,
                        ppp,
                        &fitted,
                        rect.min.x + 4.0,
                        rect.min.y + 1.0,
                        10.0,
                        theme.colors.warning,
                    )?;
                }
            }
        }

        // Audit / history
        if let Some(header) = layout.audit_header {
            let fitted = fit_text_wide(s.session_audit_header, header.width(), 10.0);
            draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted,
                header.min.x + 2.0,
                header.min.y + 1.0,
                10.0,
                theme.colors.text_muted,
            )?;
        }
        let audit_lines = ctx.model.session_panel_audit_lines(lang);
        if audit_lines.is_empty() {
            if let Some(row) = layout.audit_rows.first() {
                let fitted =
                    fit_text_wide(s.session_audit_empty, (row.width() - 8.0).max(0.0), 10.0);
                if !fitted.is_empty() {
                    draw_text(
                        ctx.ui,
                        ctx.text,
                        ppp,
                        &fitted,
                        row.min.x + 4.0,
                        row.min.y + 1.0,
                        10.0,
                        theme.colors.text_muted,
                    )?;
                }
            }
        } else {
            let start = audit_lines.len().saturating_sub(layout.audit_rows.len());
            for (row, rect) in layout.audit_rows.iter().enumerate() {
                let Some(line) = audit_lines.get(start + row) else {
                    continue;
                };
                let fitted = fit_text_wide(line, (rect.width() - 8.0).max(0.0), 10.0);
                if fitted.is_empty() {
                    continue;
                }
                draw_text(
                    ctx.ui,
                    ctx.text,
                    ppp,
                    &fitted,
                    rect.min.x + 4.0,
                    rect.min.y + 1.0,
                    10.0,
                    theme.colors.text,
                )?;
            }
        }

        // Review / comments
        if let Some(header) = layout.review_header {
            let fitted = fit_text_wide(s.session_review_header, header.width(), 10.0);
            draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted,
                header.min.x + 2.0,
                header.min.y + 1.0,
                10.0,
                theme.colors.text_muted,
            )?;
        }
        let comments = ctx.model.session_panel_review_comments().to_vec();
        if comments.is_empty() {
            if let Some((_, row)) = layout.review_rows.first() {
                let fitted =
                    fit_text_wide(s.session_review_empty, (row.width() - 8.0).max(0.0), 10.0);
                if !fitted.is_empty() {
                    draw_text(
                        ctx.ui,
                        ctx.text,
                        ppp,
                        &fitted,
                        row.min.x + 4.0,
                        row.min.y + 1.0,
                        10.0,
                        theme.colors.text_muted,
                    )?;
                }
            }
        } else {
            let start = comments.len().saturating_sub(layout.review_rows.len());
            for (row_index, (_, rect)) in layout.review_rows.iter().enumerate() {
                let Some(comment) = comments.get(start + row_index) else {
                    continue;
                };
                let selected = ctx.model.session_panel.selected_comment_id == Some(comment.id);
                let status = if comment.resolved {
                    s.session_review_resolved
                } else {
                    s.session_review_open
                };
                let label = format!(
                    "#{} r{} {} [{}]: {}",
                    comment.id, comment.revision, comment.author, status, comment.text
                );
                let (clicked, _) = ui_tinted_button(
                    ctx.ui,
                    ctx.text,
                    ppp,
                    &format!("session.review.{}", comment.id),
                    *rect,
                    &label,
                    selected,
                    theme.colors.accent.with_alpha(60),
                    if selected {
                        theme.colors.text
                    } else {
                        theme.colors.text_muted
                    },
                    10.0,
                )?;
                if clicked {
                    ctx.model.session_panel_select_comment(comment.id);
                }
            }
        }

        // Review input
        let input_rect = layout.review_input;
        if input_rect.width() > 0.0 && input_rect.height() > 0.0 {
            let active = ctx.model.session_panel.comment_edit_active;
            let draft = if ctx.model.session_panel.comment_draft.is_empty() {
                s.session_review_input.to_string()
            } else {
                ctx.model.session_panel.comment_draft.clone()
            };
            let (clicked, _) = ui_tinted_button(
                ctx.ui,
                ctx.text,
                ppp,
                "session.review.input",
                input_rect,
                &draft,
                active,
                if active {
                    theme.colors.surface
                } else {
                    theme.colors.surface_alt
                },
                if ctx.model.session_panel.comment_draft.is_empty() {
                    theme.colors.text_muted
                } else {
                    theme.colors.text
                },
                10.0,
            )?;
            if clicked {
                ctx.model.session_panel_set_comment_edit(!active);
            }
        }

        let (add_clicked, _) = ui_button_feedback(
            ctx.ui,
            ctx.text,
            ppp,
            "session.review.add",
            layout.review_add,
            s.session_review_add,
            true,
            theme.colors.text,
            10.0,
        )?;
        if add_clicked {
            ctx.model.session_panel_add_review_comment();
        }
        let resolve_label = if ctx
            .model
            .session_panel
            .selected_comment_id
            .and_then(|id| ctx.model.session_panel.review.get(id))
            .is_some_and(|c| c.resolved)
        {
            s.session_review_reopen
        } else {
            s.session_review_resolve
        };
        let (resolve_clicked, _) = ui_button_feedback(
            ctx.ui,
            ctx.text,
            ppp,
            "session.review.resolve",
            layout.review_resolve,
            resolve_label,
            ctx.model.session_panel.selected_comment_id.is_some(),
            theme.colors.text,
            10.0,
        )?;
        if resolve_clicked {
            ctx.model.session_panel_toggle_review_resolved();
        }
        let (delete_clicked, _) = ui_button_feedback(
            ctx.ui,
            ctx.text,
            ppp,
            "session.review.delete",
            layout.review_delete,
            s.session_review_delete,
            ctx.model.session_panel.selected_comment_id.is_some(),
            theme.colors.text,
            10.0,
        )?;
        if delete_clicked {
            ctx.model.session_panel_delete_review_comment();
        }

        if let Some(rect) = layout.message {
            if let Some(message) = ctx.model.session_panel.message.clone() {
                let fitted = fit_text_wide(&message, (rect.width() - 4.0).max(0.0), 10.0);
                if !fitted.is_empty() {
                    draw_text(
                        ctx.ui,
                        ctx.text,
                        ppp,
                        &fitted,
                        rect.min.x + 2.0,
                        rect.min.y + 2.0,
                        10.0,
                        if ctx.model.session_panel.message_is_error {
                            theme.colors.danger
                        } else {
                            theme.colors.accent
                        },
                    )?;
                }
            }
        }
        Ok(())
    })();
    let _ = ctx.ui.draw_list_mut().pop_clip();
    result
}

fn draw_panel(
    ctx: &mut FrameCtx<'_>,
    panel: Panel,
    content: Rect,
    leaf: Rect,
    floating: bool,
) -> Result<(), String> {
    let dock_viewport = ctx.dock_viewport;
    if !content.min.is_finite()
        || !content.max.is_finite()
        || !content.min.x.is_finite()
        || !content.min.y.is_finite()
        || content.width() <= 0.0
        || content.height() <= 0.0
    {
        return Ok(());
    }
    let Some(content) = content.intersection(dock_viewport) else {
        return Ok(());
    };
    if content.width() <= 0.5 || content.height() <= 0.5 {
        return Ok(());
    }
    let leaf = leaf.intersection(dock_viewport).unwrap_or(leaf);
    let clip = ClipRect::from_logical(content, ctx.ppp).map_err(|error| error.to_string())?;
    ctx.ui
        .draw_list_mut()
        .push_clip(clip)
        .map_err(|error| error.to_string())?;
    let result = (|| -> Result<(), String> {
        if panel != Panel::Viewport {
            let background = ctx.theme.colors.surface;
            fill_rect(ctx.ui, ctx.ppp, content, background)?;
        }
        match panel {
            Panel::Viewport => draw_viewport_panel(ctx, content),
            Panel::NodeGraph => draw_node_graph_panel(ctx, content),
            Panel::Inspector => draw_inspector_panel(ctx, content),
            Panel::Console => draw_console_panel(ctx, content),
            Panel::Content => draw_content_panel(ctx, content),
            Panel::Profiler => draw_profiler_panel(ctx, content),
            Panel::Location => draw_location_panel(ctx, content),
            Panel::Rigging => draw_rigging_panel(ctx, content),
            Panel::Story => draw_story_panel(ctx, content),
            Panel::Dcc => draw_dcc_panel(ctx, content),
            Panel::Animation => draw_animation_panel(ctx, content),
            Panel::Materials => draw_materials_panel(ctx, content),
            Panel::Outliner => draw_outliner_panel(ctx, content),
            Panel::TimelineLog => draw_timeline_log_panel(ctx, content),
            Panel::Localization => draw_localization_panel(ctx, content),
            Panel::Replay => draw_replay_panel(ctx, content),
            Panel::Playtest => draw_playtest_panel(ctx, content),
        }?;
        if floating {
            let border = ctx.model.dock.style().floating_border;
            outline_rect(ctx.ui, ctx.ppp, leaf, 1.0, border)?;
        }
        Ok(())
    })();
    let _ = ctx.ui.draw_list_mut().pop_clip();
    result
}

fn compact_label_width(label: &str, size: f32, pad: f32, min: f32) -> f32 {
    (text_width_est(label, size) + pad).max(min)
}

#[derive(Clone, Debug, PartialEq)]
struct TopBarLayout {
    brand: Rect,
    project: Rect,
    save: Rect,
    undo: Rect,
    redo: Rect,
    run: Rect,
    search: Rect,
    commands: Rect,
    session: Rect,
    workspaces: [Rect; 8],
    lang: Rect,
}

fn empty_rect() -> Rect {
    Rect::new(Vec2::ZERO, Vec2::ZERO).unwrap_or_default()
}

fn toolbar_label_width(label: &str) -> f32 {
    compact_label_width(label, 8.5, 5.0, 24.0)
}

fn layout_top_bar(window_width: f32, lang: Lang) -> TopBarLayout {
    let mut layout = TopBarLayout {
        brand: empty_rect(),
        project: empty_rect(),
        save: empty_rect(),
        undo: empty_rect(),
        redo: empty_rect(),
        run: empty_rect(),
        search: empty_rect(),
        commands: empty_rect(),
        session: empty_rect(),
        workspaces: [empty_rect(); 8],
        lang: empty_rect(),
    };
    if !window_width.is_finite() || window_width <= 1.0 {
        return layout;
    }
    let strings = lang.s();
    let top_y = TOP_BAR_BUTTON_Y;
    let button_height = TOP_BAR_BUTTON_HEIGHT;
    let margin = 8.0_f32.min(window_width * 0.25);
    let gap = 2.0;
    let brand_w =
        compact_label_width("3Tone", 13.0, 3.0, 32.0).min((window_width - margin).max(0.0));
    let brand = make_rect(
        margin,
        top_y,
        margin + brand_w,
        top_y + button_height,
        empty_rect(),
    );
    layout.brand = brand;

    let save_w = toolbar_label_width(strings.cmd_save);
    let undo_w = toolbar_label_width(strings.cmd_undo);
    let redo_w = toolbar_label_width(strings.cmd_redo);
    let run_w = toolbar_label_width(strings.cmd_run);
    let search_w = toolbar_label_width(strings.tb_search);
    let commands_w = toolbar_label_width(strings.tb_commands);
    let session_w = toolbar_label_width(strings.tb_session);
    let lang_label = if lang == Lang::Ru {
        strings.lang_button_ru
    } else {
        strings.lang_button_en
    };
    let lang_w = toolbar_label_width(lang_label);
    let actions_total =
        save_w + undo_w + redo_w + run_w + search_w + commands_w + session_w + gap * 7.0;
    let ws_widths: [f32; 8] =
        Workspace::ALL.map(|workspace| compact_label_width(workspace.label(lang), 7.8, 4.0, 20.0));
    let ws_total: f32 = ws_widths.iter().sum::<f32>() + gap * 7.0;
    let fixed_without_project =
        brand.max.x + gap + gap + actions_total + 8.0 + ws_total + gap + lang_w + margin;
    let rich_required = fixed_without_project + 48.0;
    let limit = window_width - margin;

    if window_width >= rich_required {
        let project_w = (window_width - fixed_without_project).clamp(48.0, 220.0);
        let mut cursor_x = brand.max.x + gap;
        layout.project = make_rect(
            cursor_x,
            top_y,
            cursor_x + project_w,
            top_y + button_height,
            empty_rect(),
        );
        cursor_x += project_w + gap;
        layout.save = make_rect(
            cursor_x,
            top_y,
            cursor_x + save_w,
            top_y + button_height,
            empty_rect(),
        );
        cursor_x += save_w + gap;
        layout.undo = make_rect(
            cursor_x,
            top_y,
            cursor_x + undo_w,
            top_y + button_height,
            empty_rect(),
        );
        cursor_x += undo_w + gap;
        layout.redo = make_rect(
            cursor_x,
            top_y,
            cursor_x + redo_w,
            top_y + button_height,
            empty_rect(),
        );
        cursor_x += redo_w + gap;
        layout.run = make_rect(
            cursor_x,
            top_y,
            cursor_x + run_w,
            top_y + button_height,
            empty_rect(),
        );
        cursor_x += run_w + gap;
        layout.search = make_rect(
            cursor_x,
            top_y,
            cursor_x + search_w,
            top_y + button_height,
            empty_rect(),
        );
        cursor_x += search_w + gap;
        layout.commands = make_rect(
            cursor_x,
            top_y,
            cursor_x + commands_w,
            top_y + button_height,
            empty_rect(),
        );
        cursor_x += commands_w + gap;
        layout.session = make_rect(
            cursor_x,
            top_y,
            cursor_x + session_w,
            top_y + button_height,
            empty_rect(),
        );
        let actions_end = cursor_x + session_w;
        let lang_x = window_width - margin - lang_w;
        let region_start = actions_end + 8.0;
        let region_end = lang_x - gap;
        let ws_region = (region_end - region_start).max(0.0);
        if ws_region > 0.0 && lang_x >= actions_end + 8.0 {
            let scale = if ws_total > 0.0 {
                (ws_region / ws_total).min(1.0)
            } else {
                1.0
            };
            let scaled_gap = gap * scale;
            let scaled_total: f32 =
                ws_widths.iter().map(|width| width * scale).sum::<f32>() + scaled_gap * 7.0;
            let mut cursor_x = region_start + (ws_region - scaled_total).max(0.0) * 0.5;
            for (index, width) in ws_widths.iter().enumerate() {
                let scaled_width = (width * scale).max(1.0);
                layout.workspaces[index] = make_rect(
                    cursor_x,
                    top_y,
                    cursor_x + scaled_width,
                    top_y + button_height,
                    empty_rect(),
                );
                cursor_x += scaled_width + scaled_gap;
            }
            layout.lang = make_rect(
                lang_x,
                top_y,
                lang_x + lang_w,
                top_y + button_height,
                empty_rect(),
            );
        } else {
            layout.lang = make_rect(
                lang_x,
                top_y,
                lang_x + lang_w,
                top_y + button_height,
                empty_rect(),
            );
        }
        return layout;
    }

    // Narrow fallback: keep brand and place controls left-to-right while they fit.
    let mut cursor_x = brand.max.x + gap;
    let project_w = (limit - cursor_x - actions_total - lang_w - gap * 2.0).clamp(24.0, 120.0);
    if cursor_x + project_w <= limit + 0.01 {
        layout.project = make_rect(
            cursor_x,
            top_y,
            cursor_x + project_w,
            top_y + button_height,
            empty_rect(),
        );
        cursor_x += project_w + gap;
    }
    let slots: [(&mut Rect, f32); 7] = [
        (&mut layout.save, save_w),
        (&mut layout.undo, undo_w),
        (&mut layout.redo, redo_w),
        (&mut layout.run, run_w),
        (&mut layout.search, search_w),
        (&mut layout.commands, commands_w),
        (&mut layout.session, session_w),
    ];
    for (slot, width) in slots {
        if cursor_x + width <= limit + 0.01 {
            *slot = make_rect(
                cursor_x,
                top_y,
                cursor_x + width,
                top_y + button_height,
                empty_rect(),
            );
            cursor_x += width + gap;
        }
    }
    // Place workspaces in remaining space before lang.
    let lang_x = (limit - lang_w).max(cursor_x);
    let region_start = cursor_x + 4.0;
    let region_end = lang_x - gap;
    let ws_region = (region_end - region_start).max(0.0);
    if ws_region > 0.0 {
        let scale = if ws_total > 0.0 {
            (ws_region / ws_total).min(1.0)
        } else {
            1.0
        };
        let scaled_gap = gap * scale;
        let scaled_total: f32 =
            ws_widths.iter().map(|width| width * scale).sum::<f32>() + scaled_gap * 7.0;
        let mut wx = region_start + (ws_region - scaled_total).max(0.0) * 0.5;
        for (index, width) in ws_widths.iter().enumerate() {
            let scaled_width = (width * scale).max(1.0);
            layout.workspaces[index] = make_rect(
                wx,
                top_y,
                (wx + scaled_width).min(region_end),
                top_y + button_height,
                empty_rect(),
            );
            wx += scaled_width + scaled_gap;
        }
    }
    if lang_x + lang_w <= limit + 0.01 {
        layout.lang = make_rect(
            lang_x,
            top_y,
            lang_x + lang_w,
            top_y + button_height,
            empty_rect(),
        );
    }
    layout
}

fn top_bar_project_label(model: &EditorModel, lang: Lang) -> String {
    let s = lang.s();
    let file_name = model
        .project_dir
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(s.default_project_name);
    let dirty_mark = if model.dirty { " *" } else { "" };
    format!("{file_name}{dirty_mark}")
}

fn top_bar_project_button_label(model: &EditorModel, lang: Lang) -> String {
    let s = lang.s();
    format!("{}: {}", s.tb_project, top_bar_project_label(model, lang))
}

fn draw_top_bar(ctx: &mut FrameCtx<'_>) -> Result<(), String> {
    let theme = ctx.theme.clone();
    let ppp = ctx.ppp;
    let window_size = ctx.window_size;
    let lang = ctx.model.lang;
    let layout = layout_top_bar(window_size.x, lang);
    let bar = make_rect(0.0, 0.0, window_size.x, TOOLBAR_HEIGHT, empty_rect());
    fill_rect(ctx.ui, ppp, bar, theme.colors.surface_alt)?;
    fill_rect(
        ctx.ui,
        ppp,
        make_rect(
            0.0,
            TOOLBAR_HEIGHT - 1.0,
            window_size.x,
            TOOLBAR_HEIGHT,
            bar,
        ),
        theme.colors.border,
    )?;
    let clip = ClipRect::from_logical(bar, ppp).map_err(|error| error.to_string())?;
    ctx.ui
        .draw_list_mut()
        .push_clip(clip)
        .map_err(|error| error.to_string())?;
    let result = (|| -> Result<(), String> {
        let s = lang.s();
        let text_y = TOP_BAR_BUTTON_Y + 4.0;
        if layout.brand.width() > 0.0 {
            draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                "3Tone",
                layout.brand.min.x,
                text_y,
                13.0,
                theme.colors.accent,
            )?;
        }
        if layout.project.width() > 0.0 {
            let label = top_bar_project_button_label(ctx.model, lang);
            let active = *ctx.top_menu == TopMenuMode::Project;
            let (clicked, hovered) = ui_tinted_button(
                ctx.ui,
                ctx.text,
                ppp,
                "topbar.project",
                layout.project,
                &label,
                active,
                theme.colors.accent.with_alpha(50),
                theme.colors.text,
                8.5,
            )?;
            if clicked {
                let next = if active {
                    TopMenuMode::Closed
                } else {
                    TopMenuMode::Project
                };
                *ctx.top_menu = next;
                ctx.model.global_search_active = false;
            }
            if hovered {
                *ctx.tooltip = Some((
                    format!(
                        "{}: {}",
                        s.tooltip_project,
                        ctx.model.project_path().display()
                    ),
                    layout.project,
                ));
            }
        }

        let close_overlay = |ctx: &mut FrameCtx<'_>| {
            *ctx.top_menu = TopMenuMode::Closed;
            ctx.model.global_search_active = false;
        };

        if layout.save.width() > 0.0 {
            let (clicked, hovered) = ui_button_feedback(
                ctx.ui,
                ctx.text,
                ppp,
                "topbar.save",
                layout.save,
                s.cmd_save,
                true,
                theme.colors.text,
                8.5,
            )?;
            if clicked {
                ctx.model.execute_command(EditorCommand::Save);
                close_overlay(ctx);
            }
            if hovered {
                *ctx.tooltip = Some((s.tooltip_save.to_string(), layout.save));
            }
        }
        let can_undo = ctx.model.history_can_undo();
        if layout.undo.width() > 0.0 {
            let (clicked, hovered) = ui_button_feedback(
                ctx.ui,
                ctx.text,
                ppp,
                "topbar.undo",
                layout.undo,
                s.cmd_undo,
                can_undo,
                if can_undo {
                    theme.colors.text
                } else {
                    theme.colors.text_disabled
                },
                8.5,
            )?;
            if clicked {
                let _ = ctx.model.undo();
                close_overlay(ctx);
            }
            if hovered {
                *ctx.tooltip = Some((s.tooltip_undo.to_string(), layout.undo));
            }
        }
        let can_redo = ctx.model.history_can_redo();
        if layout.redo.width() > 0.0 {
            let (clicked, hovered) = ui_button_feedback(
                ctx.ui,
                ctx.text,
                ppp,
                "topbar.redo",
                layout.redo,
                s.cmd_redo,
                can_redo,
                if can_redo {
                    theme.colors.text
                } else {
                    theme.colors.text_disabled
                },
                8.5,
            )?;
            if clicked {
                let _ = ctx.model.redo();
                close_overlay(ctx);
            }
            if hovered {
                *ctx.tooltip = Some((s.tooltip_redo.to_string(), layout.redo));
            }
        }
        if layout.run.width() > 0.0 {
            let run_label = if ctx.model.viewport.running {
                s.cmd_stop
            } else {
                s.cmd_run
            };
            let (clicked, hovered) = ui_button_feedback(
                ctx.ui,
                ctx.text,
                ppp,
                "topbar.run",
                layout.run,
                run_label,
                true,
                if ctx.model.viewport.running {
                    theme.colors.warning
                } else {
                    theme.colors.success
                },
                8.5,
            )?;
            if clicked {
                ctx.model.execute_command(EditorCommand::RunStop);
                close_overlay(ctx);
            }
            if hovered {
                *ctx.tooltip = Some((s.tooltip_run.to_string(), layout.run));
            }
        }
        if layout.search.width() > 0.0 {
            let search_active = *ctx.top_menu == TopMenuMode::Search;
            let (clicked, hovered) = ui_tinted_button(
                ctx.ui,
                ctx.text,
                ppp,
                "topbar.search",
                layout.search,
                s.tb_search,
                search_active,
                theme.colors.accent.with_alpha(60),
                theme.colors.text,
                8.5,
            )?;
            if clicked {
                if search_active {
                    *ctx.top_menu = TopMenuMode::Closed;
                    ctx.model.global_search_active = false;
                } else {
                    *ctx.top_menu = TopMenuMode::Search;
                    ctx.model.global_search.clear();
                    ctx.model.global_search_active = true;
                    ctx.model.outliner_search_active = false;
                }
            }
            if hovered {
                *ctx.tooltip = Some((s.tooltip_search.to_string(), layout.search));
            }
        }
        if layout.commands.width() > 0.0 {
            let commands_active = *ctx.top_menu == TopMenuMode::Commands;
            let (clicked, hovered) = ui_tinted_button(
                ctx.ui,
                ctx.text,
                ppp,
                "topbar.commands",
                layout.commands,
                s.tb_commands,
                commands_active,
                theme.colors.accent.with_alpha(60),
                theme.colors.text,
                8.5,
            )?;
            if clicked {
                *ctx.top_menu = if commands_active {
                    TopMenuMode::Closed
                } else {
                    TopMenuMode::Commands
                };
                ctx.model.global_search_active = false;
            }
            if hovered {
                *ctx.tooltip = Some((s.tooltip_commands.to_string(), layout.commands));
            }
        }
        if layout.session.width() > 0.0 {
            let session_active = ctx.model.session.is_some();
            let (clicked, hovered) = ui_tinted_button(
                ctx.ui,
                ctx.text,
                ppp,
                "topbar.session",
                layout.session,
                s.tb_session,
                session_active,
                theme.colors.accent.with_alpha(70),
                if session_active {
                    theme.colors.text
                } else {
                    theme.colors.accent
                },
                8.5,
            )?;
            if clicked {
                ctx.model.open_session_panel();
                close_overlay(ctx);
            }
            if hovered {
                *ctx.tooltip = Some((s.tooltip_session.to_string(), layout.session));
            }
        }
        for (index, workspace) in Workspace::ALL.into_iter().enumerate() {
            let rect = layout.workspaces[index];
            if rect.width() <= 0.0 {
                continue;
            }
            let active = ctx.model.workspace == workspace;
            let key = format!("topbar.workspace.{}", workspace.id());
            let (clicked, hovered) = ui_tinted_button(
                ctx.ui,
                ctx.text,
                ppp,
                &key,
                rect,
                workspace.label(lang),
                active,
                theme.colors.accent.with_alpha(70),
                if active {
                    theme.colors.text
                } else {
                    theme.colors.text_muted
                },
                8.5,
            )?;
            if active {
                fill_rect(
                    ctx.ui,
                    ppp,
                    make_rect(rect.min.x, rect.max.y - 2.0, rect.max.x, rect.max.y, rect),
                    theme.colors.accent,
                )?;
            }
            if clicked {
                ctx.model.switch_workspace(workspace);
                close_overlay(ctx);
            }
            if hovered {
                *ctx.tooltip = Some((
                    format!("{}: {}", workspace.label(lang), workspace.tooltip(lang)),
                    rect,
                ));
            }
        }
        if layout.lang.width() > 0.0 {
            let lang_label = if lang == Lang::Ru {
                s.lang_button_ru
            } else {
                s.lang_button_en
            };
            let (clicked, hovered) = ui_button_feedback(
                ctx.ui,
                ctx.text,
                ppp,
                "topbar.lang",
                layout.lang,
                lang_label,
                true,
                theme.colors.text,
                8.5,
            )?;
            if clicked {
                ctx.model.execute_command(EditorCommand::Language);
                close_overlay(ctx);
            }
            if hovered {
                *ctx.tooltip = Some((s.tooltip_lang.to_string(), layout.lang));
            }
        }
        Ok(())
    })();
    let _ = ctx.ui.draw_list_mut().pop_clip();
    result
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TopMenuAction {
    Command(EditorCommand),
    TogglePanel(Panel),
    ResetLayout,
    SessionHost,
    SessionStop,
    SessionPanel,
}

#[derive(Clone, Debug, PartialEq)]
struct TopMenuButton {
    action: TopMenuAction,
    label: &'static str,
    shortcut: &'static str,
    rect: Rect,
}

#[derive(Clone, Debug, PartialEq)]
struct TopMenuLayout {
    rect: Rect,
    header: Option<(String, Rect)>,
    separator: Option<Rect>,
    buttons: Vec<TopMenuButton>,
}

fn layout_menu_common(
    anchor: Rect,
    window_size: Vec2,
    lang: Lang,
    commands: &[(TopMenuAction, &'static str, &'static str)],
    panels_header: Option<&str>,
    include_panels: bool,
) -> TopMenuLayout {
    let empty = TopMenuLayout {
        rect: empty_rect(),
        header: None,
        separator: None,
        buttons: Vec::new(),
    };
    if window_size.x <= 16.0 || window_size.y <= TOOLBAR_HEIGHT + 8.0 {
        return empty;
    }
    let s = lang.s();
    let margin = 8.0;
    let width = MENU_WIDTH.min((window_size.x - margin * 2.0).max(0.0));
    if width < 60.0 {
        return empty;
    }
    let pad = 6.0;
    let panel_rows = if include_panels {
        ((Panel::ALL.len() + 1) >> 1) as f32
    } else {
        0.0
    };
    let extra = if include_panels { 7.0 + 16.0 } else { 0.0 };
    let total_height =
        pad * 2.0 + commands.len() as f32 * MENU_ROW_HEIGHT + extra + panel_rows * MENU_ROW_HEIGHT;
    let min_y = (anchor.max.y + 2.0).max(TOOLBAR_HEIGHT + 1.0);
    let available_height = (window_size.y - STATUS_HEIGHT - 4.0 - min_y).max(0.0);
    let height = total_height.min(available_height);
    if height < MENU_ROW_HEIGHT {
        return empty;
    }
    let x = anchor
        .max
        .x
        .min(window_size.x - margin)
        .max(margin)
        .min((window_size.x - margin - width).max(margin));
    let y = min_y.min((window_size.y - STATUS_HEIGHT - 4.0 - height).max(TOOLBAR_HEIGHT + 2.0));
    let rect = make_rect(x, y, x + width, y + height, empty_rect());
    if rect.width() <= 0.0 || rect.height() <= 0.0 {
        return empty;
    }
    let inner_left = rect.min.x + pad;
    let inner_right = rect.max.x - pad;
    let inner_width = (inner_right - inner_left).max(0.0);
    let mut cursor_y = rect.min.y + pad;
    let mut buttons = Vec::with_capacity(commands.len() + Panel::ALL.len());
    for &(action, label, shortcut) in commands {
        let row = make_rect(
            inner_left,
            cursor_y,
            inner_right,
            cursor_y + MENU_ROW_HEIGHT - 2.0,
            rect,
        );
        buttons.push(TopMenuButton {
            action,
            label,
            shortcut,
            rect: row,
        });
        cursor_y += MENU_ROW_HEIGHT;
    }
    let mut separator = None;
    let mut header = None;
    if include_panels {
        let sep_rect = make_rect(
            inner_left,
            cursor_y + 3.0,
            inner_right,
            cursor_y + 4.0,
            rect,
        );
        separator = Some(sep_rect);
        cursor_y += 7.0;
        let header_rect = make_rect(inner_left, cursor_y, inner_right, cursor_y + 16.0, rect);
        header = Some((
            panels_header.unwrap_or(s.menu_panels).to_string(),
            header_rect,
        ));
        cursor_y += 16.0;
        let gap = 4.0;
        let col_width = ((inner_width - gap) * 0.5).max(0.0);
        for (index, panel) in Panel::ALL.into_iter().enumerate() {
            let col = index % 2;
            let row = index / 2;
            let left = inner_left + col as f32 * (col_width + gap);
            let top = cursor_y + row as f32 * MENU_ROW_HEIGHT;
            let button_rect = make_rect(
                left,
                top,
                (left + col_width).min(inner_right),
                top + MENU_ROW_HEIGHT - 2.0,
                rect,
            );
            buttons.push(TopMenuButton {
                action: TopMenuAction::TogglePanel(panel),
                label: panel.toggle_label(lang),
                shortcut: "",
                rect: button_rect,
            });
        }
    }
    TopMenuLayout {
        rect,
        header,
        separator,
        buttons,
    }
}

fn layout_project_menu(anchor: Rect, window_size: Vec2, lang: Lang) -> TopMenuLayout {
    let s = lang.s();
    let commands: [(TopMenuAction, &'static str, &'static str); 10] = [
        (
            TopMenuAction::Command(EditorCommand::New),
            s.cmd_new,
            "Ctrl+N",
        ),
        (
            TopMenuAction::Command(EditorCommand::Open),
            s.cmd_open,
            "Ctrl+L",
        ),
        (
            TopMenuAction::Command(EditorCommand::Save),
            s.cmd_save,
            "Ctrl+S",
        ),
        (
            TopMenuAction::Command(EditorCommand::Projects),
            s.cmd_projects,
            "",
        ),
        (
            TopMenuAction::Command(EditorCommand::SaveAs),
            s.cmd_save_as,
            "",
        ),
        (
            TopMenuAction::Command(EditorCommand::Validate),
            s.cmd_validate,
            "F5",
        ),
        (TopMenuAction::SessionHost, s.menu_session_host, ""),
        (TopMenuAction::SessionStop, s.menu_session_stop, ""),
        (TopMenuAction::SessionPanel, s.menu_session_panel, ""),
        (TopMenuAction::ResetLayout, s.menu_reset_layout, ""),
    ];
    layout_menu_common(anchor, window_size, lang, &commands, None, false)
}

fn layout_commands_menu(anchor: Rect, window_size: Vec2, lang: Lang) -> TopMenuLayout {
    let s = lang.s();
    let commands: [(TopMenuAction, &'static str, &'static str); 6] = [
        (
            TopMenuAction::Command(EditorCommand::RunStop),
            s.cmd_run,
            "",
        ),
        (
            TopMenuAction::Command(EditorCommand::Pause),
            s.cmd_pause,
            "Space",
        ),
        (TopMenuAction::Command(EditorCommand::Step), s.cmd_step, ""),
        (
            TopMenuAction::Command(EditorCommand::Theme),
            s.cmd_theme,
            "7",
        ),
        (
            TopMenuAction::Command(EditorCommand::Language),
            s.inspector_language,
            "",
        ),
        (TopMenuAction::Command(EditorCommand::Quit), s.cmd_quit, ""),
    ];
    layout_menu_common(
        anchor,
        window_size,
        lang,
        &commands,
        Some(s.menu_panels),
        true,
    )
}

#[derive(Clone, Debug, PartialEq)]
struct SearchPaletteEntryLayout {
    rect: Rect,
    action: crate::model::SearchAction,
}

#[derive(Clone, Debug, PartialEq)]
struct SearchPaletteLayout {
    rect: Rect,
    input: Rect,
    header: Option<(String, Rect)>,
    results: Vec<SearchPaletteEntryLayout>,
    empty: Option<Rect>,
}

fn layout_search_palette(
    anchor: Rect,
    window_size: Vec2,
    lang: Lang,
    results: &[crate::model::GlobalSearchResult],
) -> SearchPaletteLayout {
    let s = lang.s();
    let empty = SearchPaletteLayout {
        rect: empty_rect(),
        input: empty_rect(),
        header: None,
        results: Vec::new(),
        empty: None,
    };
    if window_size.x <= 16.0 || window_size.y <= TOOLBAR_HEIGHT + 8.0 {
        return empty;
    }
    let margin = 8.0;
    let width = 300.0_f32.min((window_size.x - margin * 2.0).max(0.0));
    if width < 100.0 {
        return empty;
    }
    let pad = 6.0;
    let input_h = 26.0;
    let header_h = 16.0;
    let row_h = 22.0;
    let min_y = (anchor.max.y + 2.0).max(TOOLBAR_HEIGHT + 1.0);
    let available_height = (window_size.y - STATUS_HEIGHT - 4.0 - min_y).max(0.0);
    let base_h = pad * 2.0 + input_h + 6.0 + header_h;
    let wanted_rows = results.len().max(1) as f32;
    let height = (base_h + wanted_rows * row_h).min(available_height);
    let rows_fit = ((height - base_h) / row_h).floor().max(0.0) as usize;
    if height < pad * 2.0 + input_h || rows_fit == 0 {
        return empty;
    }
    let visible_rows = results.len().min(rows_fit);
    let used_height = base_h
        + if results.is_empty() {
            row_h
        } else {
            visible_rows as f32 * row_h
        };
    let x = anchor
        .min
        .x
        .min((window_size.x - margin - width).max(margin))
        .max(margin);
    let y = min_y.min(
        (window_size.y - STATUS_HEIGHT - 4.0 - used_height.max(height.min(available_height)))
            .max(TOOLBAR_HEIGHT + 2.0),
    );
    let rect = make_rect(
        x,
        y,
        x + width,
        y + used_height.min(available_height),
        empty_rect(),
    );
    if rect.width() <= 0.0 || rect.height() <= 0.0 {
        return empty;
    }
    let inner_left = rect.min.x + pad;
    let inner_right = rect.max.x - pad;
    let input = make_rect(
        inner_left,
        rect.min.y + pad,
        inner_right,
        rect.min.y + pad + input_h,
        rect,
    );
    let mut cursor_y = input.max.y + 6.0;
    let header_rect = make_rect(inner_left, cursor_y, inner_right, cursor_y + header_h, rect);
    let header = Some((
        format!("{} ({})", s.search_header, results.len()),
        header_rect,
    ));
    cursor_y += header_h;
    let mut entries = Vec::new();
    for result in results.iter().take(visible_rows) {
        let row = make_rect(
            inner_left,
            cursor_y,
            inner_right,
            cursor_y + row_h - 2.0,
            rect,
        );
        if row.max.y > rect.max.y + 0.01 {
            break;
        }
        entries.push(SearchPaletteEntryLayout {
            rect: row,
            action: result.action,
        });
        cursor_y += row_h;
    }
    let empty_rect_out = if results.is_empty() {
        Some(make_rect(
            inner_left,
            cursor_y,
            inner_right,
            (cursor_y + row_h - 2.0).min(rect.max.y),
            rect,
        ))
    } else {
        None
    };
    SearchPaletteLayout {
        rect,
        input,
        header,
        results: entries,
        empty: empty_rect_out,
    }
}

fn menu_rect_for_mode(
    model: &EditorModel,
    mode: TopMenuMode,
    window_size: Vec2,
    lang: Lang,
) -> Option<Rect> {
    if mode == TopMenuMode::Closed {
        return None;
    }
    let bar = layout_top_bar(window_size.x, lang);
    let rect = match mode {
        TopMenuMode::Project => layout_project_menu(bar.project, window_size, lang).rect,
        TopMenuMode::Commands => layout_commands_menu(bar.commands, window_size, lang).rect,
        TopMenuMode::Search => {
            let results = model.global_search_results(lang);
            layout_search_palette(bar.search, window_size, lang, &results).rect
        }
        TopMenuMode::Closed => empty_rect(),
    };
    (rect.width() > 0.0 && rect.height() > 0.0).then_some(rect)
}

fn menu_command_label(
    model: &EditorModel,
    lang: Lang,
    action: TopMenuAction,
) -> Option<&'static str> {
    let s = lang.s();
    match action {
        TopMenuAction::Command(EditorCommand::RunStop) => Some(if model.viewport.running {
            s.cmd_stop
        } else {
            s.cmd_run
        }),
        TopMenuAction::Command(EditorCommand::Pause) => Some(if model.viewport.paused {
            s.cmd_resume
        } else {
            s.cmd_pause
        }),
        _ => None,
    }
}

fn draw_top_menu(ctx: &mut FrameCtx<'_>) -> Result<(), String> {
    let mode = *ctx.top_menu;
    if mode == TopMenuMode::Closed {
        return Ok(());
    }
    let theme = ctx.theme.clone();
    let ppp = ctx.ppp;
    let lang = ctx.model.lang;
    let bar = layout_top_bar(ctx.window_size.x, lang);
    match mode {
        TopMenuMode::Project => {
            let layout = layout_project_menu(bar.project, ctx.window_size, lang);
            draw_menu_layout(ctx, &layout, &theme, ppp, lang)
        }
        TopMenuMode::Commands => {
            let layout = layout_commands_menu(bar.commands, ctx.window_size, lang);
            draw_menu_layout(ctx, &layout, &theme, ppp, lang)
        }
        TopMenuMode::Search => {
            let results = ctx.model.global_search_results(lang);
            let palette = layout_search_palette(bar.search, ctx.window_size, lang, &results);
            draw_search_palette(ctx, &palette, &results, &theme, ppp, lang)
        }
        TopMenuMode::Closed => Ok(()),
    }
}

fn draw_menu_layout(
    ctx: &mut FrameCtx<'_>,
    layout: &TopMenuLayout,
    theme: &UiTheme,
    ppp: f32,
    lang: Lang,
) -> Result<(), String> {
    if layout.rect.width() <= 0.0 || layout.rect.height() <= 0.0 {
        return Ok(());
    }
    let cursor = ctx.cursor;
    fill_rect(ctx.ui, ppp, layout.rect, theme.colors.surface_alt)?;
    outline_rect(ctx.ui, ppp, layout.rect, 1.0, theme.colors.border)?;
    let clip = ClipRect::from_logical(layout.rect, ppp).map_err(|error| error.to_string())?;
    ctx.ui
        .draw_list_mut()
        .push_clip(clip)
        .map_err(|error| error.to_string())?;
    let result = (|| -> Result<(), String> {
        if let Some((title, rect)) = &layout.header {
            if rect.max.y <= layout.rect.max.y + 0.01 {
                draw_text(
                    ctx.ui,
                    ctx.text,
                    ppp,
                    title,
                    rect.min.x + 2.0,
                    rect.min.y + 2.0,
                    10.0,
                    theme.colors.text_muted,
                )?;
            }
        }
        if let Some(rect) = layout.separator {
            if rect.max.y <= layout.rect.max.y + 0.01 {
                fill_rect(ctx.ui, ppp, rect, theme.colors.border)?;
            }
        }
        for button in &layout.buttons {
            if button.rect.max.y > layout.rect.max.y + 0.01 || button.rect.width() <= 0.0 {
                continue;
            }
            let label = menu_command_label(ctx.model, lang, button.action).unwrap_or(button.label);
            let active = match button.action {
                TopMenuAction::TogglePanel(panel) => ctx.model.dock.layout().is_open(panel.id()),
                _ => false,
            };
            let hovered = cursor.is_finite() && button.rect.contains(cursor);
            if active {
                fill_rect(ctx.ui, ppp, button.rect, theme.colors.accent.with_alpha(70))?;
            } else if hovered {
                fill_rect(ctx.ui, ppp, button.rect, theme.colors.accent.with_alpha(36))?;
            }
            let fitted = fit_text_wide(label, button.rect.width() - 10.0, 11.0);
            if !fitted.is_empty() {
                draw_text(
                    ctx.ui,
                    ctx.text,
                    ppp,
                    &fitted,
                    button.rect.min.x + 5.0,
                    button.rect.min.y + 4.0,
                    11.0,
                    if active || hovered {
                        theme.colors.text
                    } else {
                        theme.colors.text_muted
                    },
                )?;
            }
            if !button.shortcut.is_empty() {
                let shortcut_w = approx_text_width(button.shortcut, 9.0);
                if button.rect.width() > shortcut_w + 16.0 {
                    draw_text(
                        ctx.ui,
                        ctx.text,
                        ppp,
                        button.shortcut,
                        button.rect.max.x - shortcut_w - 4.0,
                        button.rect.min.y + 4.0,
                        9.0,
                        theme.colors.text_disabled,
                    )?;
                }
            }
        }
        Ok(())
    })();
    let _ = ctx.ui.draw_list_mut().pop_clip();
    result
}

fn draw_search_palette(
    ctx: &mut FrameCtx<'_>,
    palette: &SearchPaletteLayout,
    results: &[crate::model::GlobalSearchResult],
    theme: &UiTheme,
    ppp: f32,
    lang: Lang,
) -> Result<(), String> {
    if palette.rect.width() <= 0.0 || palette.rect.height() <= 0.0 {
        return Ok(());
    }
    let s = lang.s();
    let cursor = ctx.cursor;
    fill_rect(ctx.ui, ppp, palette.rect, theme.colors.surface_alt)?;
    outline_rect(ctx.ui, ppp, palette.rect, 1.0, theme.colors.border)?;
    let clip = ClipRect::from_logical(palette.rect, ppp).map_err(|error| error.to_string())?;
    ctx.ui
        .draw_list_mut()
        .push_clip(clip)
        .map_err(|error| error.to_string())?;
    let result = (|| -> Result<(), String> {
        fill_rect(ctx.ui, ppp, palette.input, theme.colors.background)?;
        outline_rect(ctx.ui, ppp, palette.input, 1.0, theme.colors.accent)?;
        let query = ctx.model.global_search.clone();
        let shown = if query.is_empty() {
            s.search_placeholder.to_string()
        } else {
            format!("{query}|")
        };
        let fitted = fit_text_wide(&shown, palette.input.width() - 10.0, 11.0);
        if !fitted.is_empty() {
            draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted,
                palette.input.min.x + 5.0,
                palette.input.min.y + 6.0,
                11.0,
                if query.is_empty() {
                    theme.colors.text_disabled
                } else {
                    theme.colors.text
                },
            )?;
        }
        if let Some((title, rect)) = &palette.header {
            if rect.max.y <= palette.rect.max.y + 0.01 {
                draw_text(
                    ctx.ui,
                    ctx.text,
                    ppp,
                    title,
                    rect.min.x + 2.0,
                    rect.min.y + 2.0,
                    10.0,
                    theme.colors.text_muted,
                )?;
            }
        }
        for (index, entry) in palette.results.iter().enumerate() {
            let Some(item) = results.get(index) else {
                continue;
            };
            let hovered = cursor.is_finite() && entry.rect.contains(cursor);
            if hovered {
                fill_rect(ctx.ui, ppp, entry.rect, theme.colors.accent.with_alpha(54))?;
            }
            let category_budget = 80.0_f32.min(entry.rect.width() * 0.40);
            let category = fit_text_wide(item.category, category_budget, 9.5);
            if !category.is_empty() {
                draw_text(
                    ctx.ui,
                    ctx.text,
                    ppp,
                    &category,
                    entry.rect.min.x + 5.0,
                    entry.rect.min.y + 4.0,
                    9.5,
                    theme.colors.text_muted,
                )?;
            }
            let label_x = entry.rect.min.x + category_budget + 10.0;
            let label_budget = (entry.rect.max.x - label_x - 4.0).max(0.0);
            let label = fit_text_wide(&item.label, label_budget, 10.5);
            if !label.is_empty() {
                draw_text(
                    ctx.ui,
                    ctx.text,
                    ppp,
                    &label,
                    label_x,
                    entry.rect.min.y + 4.0,
                    10.5,
                    theme.colors.text,
                )?;
            }
        }
        if let Some(rect) = palette.empty {
            let label = fit_text_wide(s.search_no_results, rect.width() - 10.0, 10.5);
            if !label.is_empty() {
                draw_text(
                    ctx.ui,
                    ctx.text,
                    ppp,
                    &label,
                    rect.min.x + 5.0,
                    rect.min.y + 4.0,
                    10.5,
                    theme.colors.text_muted,
                )?;
            }
        }
        Ok(())
    })();
    let _ = ctx.ui.draw_list_mut().pop_clip();
    result
}

fn draw_tooltip(ctx: &mut FrameCtx<'_>) -> Result<(), String> {
    let Some((text, anchor)) = ctx.tooltip.take() else {
        return Ok(());
    };
    if text.is_empty() || ctx.window_size.x <= 8.0 || ctx.window_size.y <= 8.0 {
        return Ok(());
    }
    let theme = ctx.theme.clone();
    let ppp = ctx.ppp;
    let width = (approx_text_width(&text, 10.0) + 12.0).min((ctx.window_size.x - 8.0).max(0.0));
    let height = 18.0;
    if width <= 0.0 {
        return Ok(());
    }
    let x = anchor
        .min
        .x
        .clamp(4.0, (ctx.window_size.x - 4.0 - width).max(4.0));
    let mut y = anchor.max.y + 4.0;
    if y + height > ctx.window_size.y - 4.0 {
        y = (anchor.min.y - height - 4.0).max(4.0);
    }
    let rect = make_rect(x, y, x + width, y + height, empty_rect());
    fill_rect(ctx.ui, ppp, rect, theme.colors.background)?;
    outline_rect(ctx.ui, ppp, rect, 1.0, theme.colors.accent.with_alpha(160))?;
    let fitted = fit_text_with_ellipsis(&text, width - 10.0, 10.0);
    draw_text(
        ctx.ui,
        ctx.text,
        ppp,
        &fitted,
        rect.min.x + 5.0,
        rect.min.y + 4.0,
        10.0,
        theme.colors.text,
    )?;
    Ok(())
}

fn bottom_strip_leaf_rect(layout: &DockLayout, viewport: Rect) -> Option<Rect> {
    let placements = layout.layout(viewport).ok()?;
    for placement in placements {
        if let Some(panel) = panel_from_id(placement.panel) {
            if Panel::BOTTOM_TABS.contains(&panel) {
                return Some(placement.rect);
            }
        }
    }
    None
}

fn bottom_control_rect(
    layout: &DockLayout,
    viewport: Rect,
    collapsed: bool,
) -> Option<(Rect, bool)> {
    if !viewport.width().is_finite() || viewport.width() < 80.0 || viewport.height() < 60.0 {
        return None;
    }
    if collapsed {
        let size = 22.0;
        let margin = 6.0;
        let rect = make_rect(
            viewport.max.x - margin - size,
            viewport.max.y - margin - size,
            viewport.max.x - margin,
            viewport.max.y - margin,
            viewport,
        );
        Some((rect, true))
    } else {
        let leaf = bottom_strip_leaf_rect(layout, viewport)?;
        if leaf.width() < 80.0 {
            return None;
        }
        let size = 20.0;
        let rect = make_rect(
            leaf.max.x - 6.0 - size,
            leaf.min.y + 4.0,
            leaf.max.x - 6.0,
            leaf.min.y + 4.0 + size,
            leaf,
        );
        Some((rect, false))
    }
}

fn draw_bottom_collapse_control(ctx: &mut FrameCtx<'_>) -> Result<(), String> {
    let Some((rect, collapsed)) = bottom_control_rect(
        ctx.model.dock.layout(),
        ctx.dock_viewport,
        ctx.model.bottom_collapsed,
    ) else {
        return Ok(());
    };
    let theme = ctx.theme.clone();
    let ppp = ctx.ppp;
    let lang = ctx.model.lang;
    let s = lang.s();
    let (clicked, hovered) = ui_button_feedback(
        ctx.ui,
        ctx.text,
        ppp,
        "bottom.toggle",
        rect,
        if collapsed { "+" } else { "-" },
        true,
        theme.colors.text,
        12.0,
    )?;
    if clicked {
        ctx.model.toggle_bottom_panel();
    }
    if hovered {
        *ctx.tooltip = Some((
            if collapsed {
                s.bottom_expand_tip.to_string()
            } else {
                s.bottom_collapse_tip.to_string()
            },
            rect,
        ));
    }
    Ok(())
}

fn draw_dock_labels(ctx: &mut FrameCtx<'_>) -> Result<(), String> {
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        dock_viewport,
        ..
    } = ctx;
    let ppp = *ppp;
    let lang = model.lang;
    let tabs = model
        .dock
        .tab_rects(*dock_viewport)
        .map_err(|error| error.to_string())?;
    for tab in tabs {
        let Some(panel) = panel_from_id(tab.panel) else {
            continue;
        };
        let clip = ClipRect::from_logical(tab.rect, ppp).map_err(|error| error.to_string())?;
        ui.draw_list_mut()
            .push_clip(clip)
            .map_err(|error| error.to_string())?;
        let color = if tab.active {
            theme.colors.text
        } else {
            theme.colors.text_muted
        };
        let label_width = (tab.close_rect.min.x - tab.rect.min.x - 10.0).max(0.0);
        let fitted = fit_text_with_ellipsis(panel.title(lang), label_width, 11.5);
        if !fitted.is_empty() {
            let _ = draw_text(
                ui,
                text,
                ppp,
                &fitted,
                tab.rect.min.x + 8.0,
                tab.rect.min.y + 7.0,
                11.5,
                color,
            );
        }
        let x_mark = tab.close_rect.center().x - approx_text_width("x", 11.0) * 0.5;
        let _ = draw_text(
            ui,
            text,
            ppp,
            "x",
            x_mark,
            tab.close_rect.center().y - 7.0,
            11.0,
            theme.colors.text_muted,
        );
        let _ = ui.draw_list_mut().pop_clip();
    }
    for floating in model.dock.floating_rects() {
        let Some(panel) = panel_from_id(floating.panel) else {
            continue;
        };
        let clip =
            ClipRect::from_logical(floating.title_rect, ppp).map_err(|error| error.to_string())?;
        ui.draw_list_mut()
            .push_clip(clip)
            .map_err(|error| error.to_string())?;
        let fitted = fit_text_with_ellipsis(
            panel.title(lang),
            (floating.title_rect.width() - 16.0).max(0.0),
            11.5,
        );
        if !fitted.is_empty() {
            let _ = draw_text(
                ui,
                text,
                ppp,
                &fitted,
                floating.title_rect.min.x + 8.0,
                floating.title_rect.min.y + 7.0,
                11.5,
                theme.colors.text,
            );
        }
        let _ = ui.draw_list_mut().pop_clip();
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ViewportControl {
    Tool(ViewportTool),
    Space,
    Snap,
    ResetCamera,
}

#[derive(Clone, Debug, PartialEq)]
struct ViewportToolButton {
    control: ViewportControl,
    rect: Rect,
}

#[derive(Clone, Debug, PartialEq)]
struct ViewportChromeLayout {
    scene_bar: Option<Rect>,
    location_toggle: Option<Rect>,
    tools: Vec<ViewportToolButton>,
    info_bar: Option<Rect>,
    compass: Option<Rect>,
}

fn viewport_control_label(
    control: ViewportControl,
    lang: Lang,
    space: TransformSpace,
) -> &'static str {
    let s = lang.s();
    match control {
        ViewportControl::Tool(tool) => tool.label(lang),
        ViewportControl::Space => space.label(lang),
        ViewportControl::Snap => s.viewport_snap,
        ViewportControl::ResetCamera => s.viewport_reset_camera,
    }
}

fn viewport_control_key(control: ViewportControl) -> String {
    match control {
        ViewportControl::Tool(tool) => format!("viewport.tool.{}", tool.id()),
        ViewportControl::Space => "viewport.space".to_string(),
        ViewportControl::Snap => "viewport.snap".to_string(),
        ViewportControl::ResetCamera => "viewport.reset_camera".to_string(),
    }
}

fn layout_viewport_chrome(
    content: Rect,
    lang: Lang,
    toggle_label: &str,
    space: TransformSpace,
) -> ViewportChromeLayout {
    let mut layout = ViewportChromeLayout {
        scene_bar: None,
        location_toggle: None,
        tools: Vec::new(),
        info_bar: None,
        compass: None,
    };
    if content.width() < 120.0 || content.height() < 60.0 {
        return layout;
    }
    let row_height = 22.0;
    let pad = 6.0;
    let gap = 4.0;
    let inner_left = content.min.x + pad;
    let inner_right = content.max.x - pad;
    let row1_y = content.min.y + pad;
    let toggle_w = compact_label_width(toggle_label, 10.5, 18.0, 72.0);
    if inner_right - inner_left >= toggle_w {
        layout.location_toggle = Some(make_rect(
            inner_right - toggle_w,
            row1_y,
            inner_right,
            row1_y + row_height,
            content,
        ));
    }
    let scene_right = layout
        .location_toggle
        .map_or(inner_right, |rect| rect.min.x - 6.0);
    let scene_width = scene_right - inner_left;
    if scene_width >= 80.0 {
        layout.scene_bar = Some(make_rect(
            inner_left,
            row1_y,
            inner_left + scene_width,
            row1_y + row_height,
            content,
        ));
    }
    let tools_y = row1_y + row_height + 4.0;
    if tools_y + row_height > content.max.y - pad {
        return layout;
    }
    let mut controls: Vec<ViewportControl> = ViewportTool::ALL
        .into_iter()
        .map(ViewportControl::Tool)
        .collect();
    controls.extend([
        ViewportControl::Space,
        ViewportControl::Snap,
        ViewportControl::ResetCamera,
    ]);
    let mut x = inner_left;
    for control in controls {
        let label = viewport_control_label(control, lang, space);
        let width = compact_label_width(label, 10.5, 14.0, 30.0);
        if x + width > inner_right + 0.01 {
            break;
        }
        let rect = make_rect(x, tools_y, x + width, tools_y + row_height, content);
        layout.tools.push(ViewportToolButton { control, rect });
        x += width + gap;
    }
    let below_tools = tools_y + row_height + 4.0;
    let compass_size = 42.0;
    let compass_top = content.max.y - pad - compass_size;
    if compass_top >= below_tools && inner_right - inner_left >= compass_size + 20.0 {
        layout.compass = Some(make_rect(
            inner_right - compass_size,
            compass_top,
            inner_right,
            content.max.y - pad,
            content,
        ));
    }
    let info_h = 34.0;
    let info_top = content.max.y - pad - info_h;
    let info_right = layout.compass.map_or(inner_right, |rect| rect.min.x - 6.0);
    if info_top >= below_tools && info_right - inner_left >= 120.0 {
        layout.info_bar = Some(make_rect(
            inner_left,
            info_top,
            info_right,
            content.max.y - pad,
            content,
        ));
    }
    layout
}

fn viewport_chrome_blocks_camera(
    content: Rect,
    cursor: Vec2,
    lang: Lang,
    toggle_label: &str,
    space: TransformSpace,
) -> bool {
    let layout = layout_viewport_chrome(content, lang, toggle_label, space);
    if layout
        .location_toggle
        .is_some_and(|rect| rect.contains(cursor))
    {
        return true;
    }
    if layout.scene_bar.is_some_and(|rect| rect.contains(cursor)) {
        return true;
    }
    if layout.info_bar.is_some_and(|rect| rect.contains(cursor)) {
        return true;
    }
    if layout.compass.is_some_and(|rect| rect.contains(cursor)) {
        return true;
    }
    layout
        .tools
        .iter()
        .any(|button| button.rect.contains(cursor))
}

fn draw_line_segment(
    ui: &mut Ui,
    ppp: f32,
    a: Vec2,
    b: Vec2,
    thickness: f32,
    color: Color,
) -> Result<(), String> {
    if !a.is_finite()
        || !b.is_finite()
        || !thickness.is_finite()
        || thickness <= 0.0
        || !ppp.is_finite()
        || ppp <= 0.0
    {
        return Ok(());
    }
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let length = (dx * dx + dy * dy).sqrt();
    if !length.is_finite() || length <= 1.0e-4 {
        return Ok(());
    }
    let half = thickness * 0.5;
    let nx = -dy / length * half;
    let ny = dx / length * half;
    let corners = [
        Vec2::new((a.x - nx) * ppp, (a.y - ny) * ppp),
        Vec2::new((b.x - nx) * ppp, (b.y - ny) * ppp),
        Vec2::new((b.x + nx) * ppp, (b.y + ny) * ppp),
        Vec2::new((a.x + nx) * ppp, (a.y + ny) * ppp),
    ];
    if corners.iter().any(|corner| !corner.is_finite()) {
        return Ok(());
    }
    let vertices = [
        UiVertex::new(corners[0], Vec2::ZERO, color, 0),
        UiVertex::new(corners[1], Vec2::ZERO, color, 0),
        UiVertex::new(corners[2], Vec2::ZERO, color, 0),
        UiVertex::new(corners[3], Vec2::ZERO, color, 0),
    ];
    ui.draw_list_mut()
        .push_quad(UiQuad::new(0, UiShader::Rect, vertices, [0, 1, 2, 0, 2, 3]))
        .map_err(|error| error.to_string())
}

fn draw_polyline(
    ui: &mut Ui,
    ppp: f32,
    points: &[Vec2],
    thickness: f32,
    color: Color,
) -> Result<(), String> {
    if points.len() < 2 {
        return Ok(());
    }
    for pair in points.windows(2) {
        draw_line_segment(ui, ppp, pair[0], pair[1], thickness, color)?;
    }
    Ok(())
}

fn gizmo_axis_color(axis: GizmoAxis) -> Color {
    match axis {
        GizmoAxis::X => Color::new(238, 82, 82, 255),
        GizmoAxis::Y => Color::new(92, 204, 116, 255),
        GizmoAxis::Z => Color::new(88, 146, 244, 255),
    }
}

fn draw_selection_brackets(
    ui: &mut Ui,
    ppp: f32,
    rect: Rect,
    color: Color,
    thickness: f32,
) -> Result<(), String> {
    if rect.width() <= 1.0 || rect.height() <= 1.0 {
        return Ok(());
    }
    outline_rect(ui, ppp, rect, thickness, color.with_alpha(150))?;
    let length = (rect.width().min(rect.height()) * 0.24).clamp(5.0, 14.0);
    let corners = [
        (rect.min, 1.0, 1.0),
        (Vec2::new(rect.max.x, rect.min.y), -1.0, 1.0),
        (rect.max, -1.0, -1.0),
        (Vec2::new(rect.min.x, rect.max.y), 1.0, -1.0),
    ];
    for (corner, sx, sy) in corners {
        draw_line_segment(
            ui,
            ppp,
            corner,
            Vec2::new(corner.x + sx * length, corner.y),
            thickness + 1.0,
            color,
        )?;
        draw_line_segment(
            ui,
            ppp,
            corner,
            Vec2::new(corner.x, corner.y + sy * length),
            thickness + 1.0,
            color,
        )?;
    }
    Ok(())
}

fn draw_gizmo(
    ui: &mut Ui,
    text: &mut TextPainter,
    ppp: f32,
    frame: &GizmoFrame,
    tool: ViewportTool,
    highlight: Option<GizmoAxis>,
) -> Result<(), String> {
    match tool {
        ViewportTool::Select => {}
        ViewportTool::Move | ViewportTool::Scale => {
            for axis in GizmoAxis::ALL {
                let active = highlight == Some(axis);
                let color = gizmo_axis_color(axis);
                let color = if active { color } else { color.with_alpha(205) };
                let thickness = if active { 3.2 } else { 2.2 };
                let tip = frame.axis_tips[axis.index()];
                draw_line_segment(ui, ppp, frame.origin, tip, thickness, color)?;
                let half = if tool == ViewportTool::Scale {
                    5.0
                } else {
                    4.5
                };
                let square = make_rect(
                    tip.x - half,
                    tip.y - half,
                    tip.x + half,
                    tip.y + half,
                    Rect::new(tip, tip).unwrap_or_default(),
                );
                fill_rect(ui, ppp, square, color)?;
                outline_rect(ui, ppp, square, 1.0, Color::new(12, 16, 22, 220))?;
                let label_x = tip.x + if frame.origin.x <= tip.x { 7.0 } else { -15.0 };
                let label_y = tip.y - 12.0;
                let _ = draw_text(ui, text, ppp, axis.label(), label_x, label_y, 9.5, color);
            }
            if tool == ViewportTool::Scale {
                let center = make_rect(
                    frame.origin.x - 4.0,
                    frame.origin.y - 4.0,
                    frame.origin.x + 4.0,
                    frame.origin.y + 4.0,
                    Rect::new(frame.origin, frame.origin).unwrap_or_default(),
                );
                outline_rect(ui, ppp, center, 1.5, Color::new(240, 244, 255, 220))?;
            }
        }
        ViewportTool::Rotate => {
            for axis in GizmoAxis::ALL {
                let active = highlight == Some(axis);
                let color = gizmo_axis_color(axis);
                let color = if active { color } else { color.with_alpha(190) };
                let thickness = if active { 3.2 } else { 2.0 };
                let ring = &frame.rings[axis.index()];
                draw_polyline(ui, ppp, ring, thickness, color)?;
            }
            let center = make_rect(
                frame.origin.x - 3.0,
                frame.origin.y - 3.0,
                frame.origin.x + 3.0,
                frame.origin.y + 3.0,
                Rect::new(frame.origin, frame.origin).unwrap_or_default(),
            );
            fill_rect(ui, ppp, center, Color::new(240, 244, 255, 230))?;
        }
    }
    Ok(())
}

fn draw_viewport_scene_overlay(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    if !ctx.model.scene_preview_visible() {
        return Ok(());
    }
    let Some(projector) = ViewProjector::new(content, &ctx.model.viewport) else {
        return Ok(());
    };
    let ppp = ctx.ppp;
    let theme = ctx.theme.clone();
    let grid_alpha = if ctx.model.theme == ThemeMode::Dark {
        46
    } else {
        64
    };
    let grid_color = theme.colors.border.with_alpha(grid_alpha);
    let extent = 10_i32;
    let extent_f = extent as f32;
    for line in -extent..=extent {
        let value = line as f32;
        for (a, b) in [
            ([-extent_f, 0.02, value], [extent_f, 0.02, value]),
            ([value, 0.02, -extent_f], [value, 0.02, extent_f]),
        ] {
            if let (Some(start), Some(end)) = (projector.project(a), projector.project(b)) {
                draw_line_segment(ctx.ui, ppp, start.screen, end.screen, 1.0, grid_color)?;
            }
        }
    }
    for axis in GizmoAxis::ALL {
        let unit = axis.unit();
        let end_world = [unit[0] * 2.5, 0.02 + unit[1] * 2.5, unit[2] * 2.5];
        if let (Some(start), Some(end)) = (
            projector.project([0.0, 0.02, 0.0]),
            projector.project(end_world),
        ) {
            draw_line_segment(
                ctx.ui,
                ppp,
                start.screen,
                end.screen,
                1.4,
                gizmo_axis_color(axis).with_alpha(170),
            )?;
        }
    }
    let selected = ctx.model.selected_location_index();
    let hovered = ctx.model.hovered_object();
    if let Some(index) = hovered {
        if Some(index) != selected && !ctx.model.is_object_hidden(index) {
            if let Some(bounds) = ctx.model.object_world_bounds_by_index(index) {
                if let Some(rect) = bounds_screen_rect(&projector, &bounds) {
                    let visible = rect.intersection(content).unwrap_or(rect);
                    draw_selection_brackets(
                        ctx.ui,
                        ppp,
                        visible,
                        Color::new(210, 228, 250, 200),
                        1.0,
                    )?;
                }
            }
        }
    }
    if let Some(index) = selected {
        if !ctx.model.is_object_hidden(index) {
            if let Some(bounds) = ctx.model.object_world_bounds_by_index(index) {
                if let Some(rect) = bounds_screen_rect(&projector, &bounds) {
                    let visible = rect.intersection(content).unwrap_or(rect);
                    draw_selection_brackets(
                        ctx.ui,
                        ppp,
                        visible,
                        Color::new(255, 184, 76, 255),
                        1.8,
                    )?;
                }
            }
        }
    }
    let peer_selections = ctx.model.session_peer_selections();
    for overlay in peer_selections {
        let color = Color::new(overlay.color[0], overlay.color[1], overlay.color[2], 255);
        let label = fit_text_wide(&overlay.name, (content.width() - 8.0).max(0.0), 9.5);
        let label_width = text_width_est(&label, 9.5);
        for index in overlay.object_indices {
            if ctx.model.is_object_hidden(index) {
                continue;
            }
            let visible = ctx
                .model
                .object_world_bounds_by_index(index)
                .and_then(|bounds| bounds_screen_rect(&projector, &bounds))
                .map(|rect| rect.intersection(content).unwrap_or(rect));
            if let Some(visible) = visible {
                draw_selection_brackets(ctx.ui, ppp, visible, color, 1.4)?;
                if !label.is_empty() {
                    let max_x = (content.max.x - label_width - 2.0).max(content.min.x + 2.0);
                    let label_x = visible.min.x.clamp(content.min.x + 2.0, max_x);
                    let label_y = (visible.min.y - 12.0)
                        .max(content.min.y + 2.0)
                        .min((content.max.y - 11.0).max(content.min.y + 2.0));
                    let clip_rect = make_rect(
                        content.min.x + 2.0,
                        content.min.y + 2.0,
                        content.max.x - 2.0,
                        content.max.y - 2.0,
                        content,
                    );
                    if let Ok(label_clip) = ClipRect::from_logical(clip_rect, ppp) {
                        let _ = ctx.ui.draw_list_mut().push_clip(label_clip);
                        let _ =
                            draw_text(ctx.ui, ctx.text, ppp, &label, label_x, label_y, 9.5, color);
                        let _ = ctx.ui.draw_list_mut().pop_clip();
                    }
                }
            }
        }
    }
    if let Some((tool, active_axis, _)) = ctx.model.active_viewport_drag() {
        if let Some(frame) = ctx.model.selected_gizmo_frame(content) {
            draw_gizmo(ctx.ui, ctx.text, ppp, &frame, tool, Some(active_axis))?;
        }
    } else if let Some(frame) = ctx.model.selected_gizmo_frame(content) {
        let tool = ctx.model.viewport_tool;
        let hovered_axis = if content.contains(ctx.cursor) {
            hit_test_gizmo(&frame, tool, ctx.cursor)
        } else {
            None
        };
        draw_gizmo(ctx.ui, ctx.text, ppp, &frame, tool, hovered_axis)?;
    }
    Ok(())
}

fn draw_viewport_bottom_overlay(
    ctx: &mut FrameCtx<'_>,
    chrome: &ViewportChromeLayout,
    content: Rect,
) -> Result<(), String> {
    let ppp = ctx.ppp;
    let theme = ctx.theme.clone();
    let lang = ctx.model.lang;
    let s = lang.s();
    if let Some(rect) = chrome.info_bar {
        fill_rect(ctx.ui, ppp, rect, theme.colors.background.with_alpha(205))?;
        outline_rect(ctx.ui, ppp, rect, 1.0, theme.colors.border.with_alpha(220))?;
        let selection = ctx
            .model
            .selection_title(lang)
            .unwrap_or_else(|| s.viewport_no_selection.to_string());
        let tool = ctx.model.viewport_tool.label(lang);
        let space = ctx.model.transform_space.label(lang);
        let snap = if ctx.model.snap_enabled {
            format!("{} {:.2}", s.viewport_snap, ctx.model.snap_step)
        } else {
            format!("{}: {}", s.viewport_snap, s.no)
        };
        let uniform = if ctx.model.viewport_tool == ViewportTool::Scale {
            format!(" · {}", s.viewport_uniform_short)
        } else {
            String::new()
        };
        let line1 = format!("{selection} · {tool}{uniform} · {space} · {snap}");
        let fitted1 = fit_text_wide(&line1, (rect.width() - 12.0).max(0.0), 10.0);
        if !fitted1.is_empty() {
            draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted1,
                rect.min.x + 6.0,
                rect.min.y + 4.0,
                10.0,
                theme.colors.text,
            )?;
        }
        let line2 = if ctx.model.viewport_drag_active() {
            s.viewport_drag_hint
        } else {
            s.viewport_camera_short
        };
        let fitted2 = fit_text_wide(line2, (rect.width() - 12.0).max(0.0), 9.0);
        if !fitted2.is_empty() {
            draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted2,
                rect.min.x + 6.0,
                rect.min.y + 18.0,
                9.0,
                theme.colors.text_muted,
            )?;
        }
    }
    if let Some(rect) = chrome.compass {
        fill_rect(ctx.ui, ppp, rect, theme.colors.background.with_alpha(205))?;
        outline_rect(ctx.ui, ppp, rect, 1.0, theme.colors.border.with_alpha(220))?;
        if rect.width() >= 24.0 && rect.height() >= 24.0 {
            if let Some(projector) = ViewProjector::new(content, &ctx.model.viewport) {
                let center = rect.center();
                let length = (rect.width().min(rect.height()) * 0.27).max(6.0);
                for axis in GizmoAxis::ALL {
                    let unit = axis.unit();
                    let sx = unit[0] * projector.right[0]
                        + unit[1] * projector.right[1]
                        + unit[2] * projector.right[2];
                    let sy = -(unit[0] * projector.up[0]
                        + unit[1] * projector.up[1]
                        + unit[2] * projector.up[2]);
                    let magnitude = (sx * sx + sy * sy).sqrt();
                    if !magnitude.is_finite() || magnitude <= 0.05 {
                        continue;
                    }
                    let end = Vec2::new(
                        center.x + sx / magnitude * length,
                        center.y + sy / magnitude * length,
                    );
                    let color = gizmo_axis_color(axis).with_alpha(230);
                    draw_line_segment(ctx.ui, ppp, center, end, 1.8, color)?;
                    let label_x = (end.x - 3.0).clamp(rect.min.x + 2.0, rect.max.x - 8.0);
                    let label_y = (end.y - 6.0).clamp(rect.min.y + 1.0, rect.max.y - 9.0);
                    let _ = draw_text(
                        ctx.ui,
                        ctx.text,
                        ppp,
                        axis.label(),
                        label_x,
                        label_y,
                        7.5,
                        color,
                    );
                }
            }
        }
    }
    Ok(())
}

fn draw_viewport_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let scene_error = ctx.scene_error;
    let theme = ctx.theme.clone();
    let ppp = ctx.ppp;
    let lang = ctx.model.lang;
    let s = lang.s();
    if let Some(error) = scene_error {
        fill_rect(ctx.ui, ppp, content, theme.colors.surface)?;
        draw_text(
            ctx.ui,
            ctx.text,
            ppp,
            s.viewport_unavailable,
            content.min.x + 12.0,
            content.min.y + 12.0,
            14.0,
            theme.colors.danger,
        )?;
        let _ = draw_wrapped(
            ctx.ui,
            ctx.text,
            ppp,
            error,
            content.min.x + 12.0,
            content.min.y + 36.0,
            (content.width() - 24.0).max(40.0),
            11.0,
            theme.colors.text_muted,
        )?;
        return Ok(());
    }
    if content.width() < 120.0 || content.height() < 60.0 {
        return Ok(());
    }
    let scene_visible = ctx.model.scene_preview_visible();
    let toggle_label = if scene_visible {
        s.location_toggle_off
    } else {
        s.location_toggle_on
    };
    let space = ctx.model.transform_space;
    let chrome = layout_viewport_chrome(content, lang, toggle_label, space);
    draw_viewport_scene_overlay(ctx, content)?;
    if let Some(rect) = chrome.scene_bar {
        let overlay_bg = theme.colors.background.with_alpha(210);
        let overlay_border = theme.colors.border.with_alpha(230);
        fill_rect(ctx.ui, ppp, rect, overlay_bg)?;
        outline_rect(ctx.ui, ppp, rect, 1.0, overlay_border)?;
        let scene_name = if scene_visible {
            ctx.model
                .location
                .scene()
                .map_or(s.location_no_scene, |scene| scene.name.as_str())
        } else {
            "3Tone"
        };
        let mode = if !scene_visible {
            s.viewport_mode_sandbox
        } else if ctx.model.workspace == Workspace::World {
            s.viewport_mode_world
        } else {
            s.viewport_mode_location
        };
        let line = format!("{}: {} · {}", s.viewport_scene, scene_name, mode);
        let fitted = fit_text_wide(&line, rect.width() - 14.0, 10.5);
        if !fitted.is_empty() {
            let text_clip = ClipRect::from_logical(rect, ppp).map_err(|error| error.to_string())?;
            ctx.ui
                .draw_list_mut()
                .push_clip(text_clip)
                .map_err(|error| error.to_string())?;
            let draw_result = draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted,
                rect.min.x + 7.0,
                rect.min.y + 6.0,
                10.5,
                theme.colors.text,
            );
            let _ = ctx.ui.draw_list_mut().pop_clip();
            draw_result?;
        }
    }
    if let Some(rect) = chrome.location_toggle {
        let (clicked, hovered) = ui_tinted_button(
            ctx.ui,
            ctx.text,
            ppp,
            "viewport.location.toggle",
            rect,
            toggle_label,
            scene_visible,
            theme.colors.accent.with_alpha(80),
            if scene_visible {
                theme.colors.accent
            } else {
                theme.colors.text
            },
            10.5,
        )?;
        if clicked {
            ctx.model.toggle_preview_mode();
        }
        if hovered {
            *ctx.tooltip = Some((toggle_label.to_string(), rect));
        }
    }
    for button in &chrome.tools {
        let label = viewport_control_label(button.control, lang, space);
        let active = match button.control {
            ViewportControl::Tool(tool) => ctx.model.viewport_tool == tool,
            ViewportControl::Space => ctx.model.transform_space == TransformSpace::Local,
            ViewportControl::Snap => ctx.model.snap_enabled,
            ViewportControl::ResetCamera => false,
        };
        let key = viewport_control_key(button.control);
        let (clicked, hovered) = ui_tinted_button(
            ctx.ui,
            ctx.text,
            ppp,
            &key,
            button.rect,
            label,
            active,
            theme.colors.accent.with_alpha(70),
            if active {
                theme.colors.accent
            } else {
                theme.colors.text
            },
            10.5,
        )?;
        if clicked {
            match button.control {
                ViewportControl::Tool(tool) => ctx.model.set_viewport_tool(tool),
                ViewportControl::Space => ctx.model.toggle_transform_space(),
                ViewportControl::Snap => ctx.model.toggle_snap(),
                ViewportControl::ResetCamera => ctx.model.reset_viewport_camera(),
            }
        }
        if hovered {
            let tip = match button.control {
                ViewportControl::Tool(_) => s.viewport_tooltip_tool.to_string(),
                ViewportControl::Space => s.viewport_tooltip_space.to_string(),
                ViewportControl::Snap => s.viewport_tooltip_snap.to_string(),
                ViewportControl::ResetCamera => s.viewport_tooltip_reset.to_string(),
            };
            *ctx.tooltip = Some((tip, button.rect));
        }
    }
    draw_viewport_bottom_overlay(ctx, &chrome, content)?;
    Ok(())
}

fn draw_node_graph_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let ppp = ctx.ppp;
    let graph_list = ctx
        .model
        .graph
        .build_draw_list(content, ppp)
        .map_err(|error| error.to_string())?;
    ctx.ui.draw_list_mut().batches.extend(graph_list.batches);

    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        ..
    } = ctx;
    let ppp = *ppp;
    let lang = model.lang;
    let s = lang.s();
    let zoom = model.graph.camera().zoom();
    let title_size = (12.0 * zoom).clamp(8.0, 14.0);
    let port_size = (10.0 * zoom).clamp(7.0, 11.0);
    for node in model.graph.nodes() {
        let Ok(local) = model.graph.node_screen_rect(node.id()) else {
            continue;
        };
        let rect = make_rect(
            local.min.x + content.min.x,
            local.min.y + content.min.y,
            local.max.x + content.min.x,
            local.max.y + content.min.y,
            content,
        );
        let header_height = (rect.height() * 0.28).clamp(4.0, 26.0);
        let node_title = model
            .node_data
            .get(&node.id())
            .map_or_else(|| node.title(), |data| data.kind.title(lang));
        if zoom >= 0.2 {
            let _ = draw_text(
                ui,
                text,
                ppp,
                node_title,
                rect.min.x + 5.0,
                rect.min.y + ((header_height - title_size) * 0.5).max(1.0),
                title_size,
                theme.colors.text,
            );
        }
        if zoom >= 0.35 {
            for (index, spec) in node.inputs().iter().enumerate() {
                if let Ok(port) = u32::try_from(index) {
                    let port_ref = threetone::ui_node_editor::PortRef {
                        node: node.id(),
                        port,
                        direction: PortDirection::Input,
                    };
                    if let Ok(position) = model.graph.port_screen_position(port_ref) {
                        let px = position[0] + content.min.x;
                        let py = position[1] + content.min.y;
                        let _ = draw_text(
                            ui,
                            text,
                            ppp,
                            lang::port_label(lang, &spec.name),
                            rect.min.x + 9.0,
                            py - port_size * 0.7,
                            port_size,
                            theme.colors.text_muted,
                        );
                        let _ = px;
                    }
                }
            }
            for (index, spec) in node.outputs().iter().enumerate() {
                if let Ok(port) = u32::try_from(index) {
                    let port_ref = threetone::ui_node_editor::PortRef {
                        node: node.id(),
                        port,
                        direction: PortDirection::Output,
                    };
                    if let Ok(position) = model.graph.port_screen_position(port_ref) {
                        let py = position[1] + content.min.y;
                        let label = lang::port_label(lang, &spec.name);
                        let width = approx_text_width(label, port_size);
                        let _ = draw_text(
                            ui,
                            text,
                            ppp,
                            label,
                            (rect.max.x - 9.0 - width).max(rect.min.x + 4.0),
                            py - port_size * 0.7,
                            port_size,
                            theme.colors.text_muted,
                        );
                    }
                }
            }
        }
    }

    let buttons = graph_button_rects(content);
    let next_kind =
        crate::model::NodeKind::ALL[model.palette_index % crate::model::NodeKind::ALL.len()];
    let add_label = format!("{} {}", s.graph_add_prefix, next_kind.title(lang));
    if ui_button(
        ui,
        text,
        ppp,
        "graph.add",
        buttons[0],
        &add_label,
        true,
        theme.colors.text,
    )? {
        let _ = model.add_palette_node();
    }
    if ui_button(
        ui,
        text,
        ppp,
        "graph.layout",
        buttons[1],
        s.graph_auto_layout,
        true,
        theme.colors.text,
    )? {
        model.auto_layout();
    }
    if ui_button(
        ui,
        text,
        ppp,
        "graph.reset",
        buttons[2],
        s.graph_reset,
        true,
        theme.colors.text,
    )? {
        model.reset_graph_to_sample();
    }
    Ok(())
}

fn outliner_search_rect(content: Rect) -> Rect {
    make_rect(
        content.min.x + 6.0,
        content.min.y + 6.0,
        content.max.x - 6.0,
        content.min.y + 28.0,
        content,
    )
}

fn outliner_filter_rect(content: Rect) -> Rect {
    make_rect(
        content.min.x + 6.0,
        content.min.y + 32.0,
        content.max.x - 6.0,
        content.min.y + 52.0,
        content,
    )
}

fn outliner_list_rect(content: Rect) -> Rect {
    make_rect(
        content.min.x + 4.0,
        content.min.y + 58.0,
        content.max.x - 4.0,
        content.max.y - 4.0,
        content,
    )
}

fn outliner_entry_height(entry: &crate::model::OutlinerEntry) -> f32 {
    match entry.kind {
        OutlinerEntryKind::Group => OUTLINER_GROUP_HEIGHT,
        _ => OUTLINER_ROW_HEIGHT,
    }
}

fn draw_outliner_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let theme = ctx.theme.clone();
    let ppp = ctx.ppp;
    let lang = ctx.model.lang;
    let s = lang.s();
    if content.width() < 40.0 || content.height() < 40.0 {
        return Ok(());
    }
    let search_rect = outliner_search_rect(content);
    let query = ctx.model.outliner_search.clone();
    let search_active = ctx.model.outliner_search_active;
    if !query.is_empty() && search_rect.width() > 40.0 {
        let clear_rect = make_rect(
            search_rect.max.x - 20.0,
            search_rect.min.y + 2.0,
            search_rect.max.x - 2.0,
            search_rect.max.y - 2.0,
            search_rect,
        );
        if ui_button_sized(
            ctx.ui,
            ctx.text,
            ppp,
            "outliner.search.clear",
            clear_rect,
            "x",
            true,
            theme.colors.text_muted,
            10.0,
        )? {
            ctx.model.clear_outliner_search();
        }
    }
    let response = ctx
        .ui
        .button("outliner.search.field", search_rect, true)
        .map_err(|error| error.to_string())?;
    if response.hovered() {
        *ctx.tooltip = Some((s.outliner_search_active.to_string(), search_rect));
    }
    if response.clicked() {
        ctx.model.outliner_search_active = true;
    }
    let search_border = if search_active {
        theme.colors.accent
    } else {
        theme.colors.border
    };
    outline_rect(ctx.ui, ppp, search_rect, 1.0, search_border)?;
    let search_text = if query.is_empty() {
        s.outliner_search_hint.to_string()
    } else {
        query.clone()
    };
    let search_budget = (search_rect.width() - if query.is_empty() { 12.0 } else { 26.0 }).max(0.0);
    let fitted_search = fit_text_wide(&search_text, search_budget, 10.5);
    if !fitted_search.is_empty() {
        let text_rect = make_rect(
            search_rect.min.x + 4.0,
            search_rect.min.y + 1.0,
            search_rect.max.x - 4.0,
            search_rect.max.y - 1.0,
            search_rect,
        );
        let clip = ClipRect::from_logical(text_rect, ppp).map_err(|error| error.to_string())?;
        ctx.ui
            .draw_list_mut()
            .push_clip(clip)
            .map_err(|error| error.to_string())?;
        let draw_result = draw_text(
            ctx.ui,
            ctx.text,
            ppp,
            &fitted_search,
            search_rect.min.x + 6.0,
            search_rect.min.y + 5.0,
            10.5,
            if query.is_empty() {
                theme.colors.text_disabled
            } else {
                theme.colors.text
            },
        );
        let _ = ctx.ui.draw_list_mut().pop_clip();
        draw_result?;
    }

    let filter_rect = outliner_filter_rect(content);
    if filter_rect.width() > 20.0 {
        let layer_label = match ctx.model.outliner_layer_filter {
            Some(layer) => match layer {
                threetone::environment_kit::SceneLayer::Ground => s.layer_ground,
                threetone::environment_kit::SceneLayer::Structures => s.layer_structures,
                threetone::environment_kit::SceneLayer::Props => s.layer_props,
                threetone::environment_kit::SceneLayer::Nature => s.layer_nature,
                threetone::environment_kit::SceneLayer::Interactive => s.layer_interactive,
                threetone::environment_kit::SceneLayer::Triggers => s.layer_triggers,
                threetone::environment_kit::SceneLayer::Decor => s.layer_decor,
            },
            None => s.outliner_layer_all,
        };
        let label = format!("{}: {}", s.outliner_filter_prefix, layer_label);
        let (clicked, _) = ui_tinted_button(
            ctx.ui,
            ctx.text,
            ppp,
            "outliner.layer_filter",
            filter_rect,
            &label,
            ctx.model.outliner_layer_filter.is_some(),
            theme.colors.accent.with_alpha(70),
            theme.colors.text,
            10.5,
        )?;
        if clicked {
            ctx.model.cycle_outliner_layer_filter();
            *ctx.outliner_scroll = 0;
        }
    }

    let list = outliner_list_rect(content);
    if list.width() <= 4.0 || list.height() <= 4.0 {
        return Ok(());
    }
    fill_rect(ctx.ui, ppp, list, theme.colors.background)?;
    outline_rect(ctx.ui, ppp, list, 1.0, theme.colors.border)?;
    let entries = ctx.model.outliner_entries(lang);
    let max_scroll = entries.len().saturating_sub(1);
    *ctx.outliner_max_scroll = max_scroll;
    if *ctx.outliner_scroll > max_scroll {
        *ctx.outliner_scroll = max_scroll;
    }
    if ctx.model.take_reveal_selection() {
        if let Some(target_index) = entries.iter().position(|entry| entry.selected) {
            let mut y_sim = list.min.y;
            let mut last_visible = *ctx.outliner_scroll;
            for (index, entry) in entries.iter().enumerate().skip(*ctx.outliner_scroll) {
                let height = outliner_entry_height(entry);
                if y_sim + height > list.max.y + 0.01 {
                    break;
                }
                last_visible = index;
                y_sim += height;
            }
            if target_index < *ctx.outliner_scroll || target_index > last_visible {
                *ctx.outliner_scroll = target_index.saturating_sub(1).min(max_scroll);
            }
        }
    }
    let scroll = *ctx.outliner_scroll;
    if entries.is_empty() {
        let fitted = fit_text_wide(s.outliner_no_matches, list.width() - 12.0, 10.5);
        if !fitted.is_empty() {
            draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted,
                list.min.x + 6.0,
                list.min.y + 8.0,
                10.5,
                theme.colors.text_muted,
            )?;
        }
        return Ok(());
    }
    let scrollbar_reserve = if max_scroll > 0 { 6.0 } else { 0.0 };
    let inner_right = list.max.x - scrollbar_reserve;
    let peer_overlays = ctx.model.session_peer_selections();
    let mut y = list.min.y;
    for (row_index, entry) in entries.iter().enumerate().skip(scroll) {
        let height = outliner_entry_height(entry);
        if y + height > list.max.y + 0.01 {
            break;
        }
        let row_rect = make_rect(list.min.x, y, inner_right, y + height, list);
        if entry.kind == OutlinerEntryKind::Group {
            fill_rect(
                ctx.ui,
                ppp,
                row_rect,
                theme.colors.surface_alt.with_alpha(110),
            )?;
            let show_detail = row_rect.width() >= 150.0;
            let detail = if show_detail {
                fit_text_wide(&entry.detail, (row_rect.width() * 0.45).max(0.0), 9.5)
            } else {
                String::new()
            };
            let detail_width = text_width_est(&detail, 9.5);
            let label_budget =
                (row_rect.width() - 12.0 - if show_detail { detail_width + 6.0 } else { 0.0 })
                    .max(0.0);
            let label = fit_text_wide(&entry.label, label_budget, 10.5);
            if !label.is_empty() {
                let label_rect = make_rect(
                    row_rect.min.x + 4.0,
                    row_rect.min.y,
                    (row_rect.min.x + 6.0 + label_budget + 2.0).min(row_rect.max.x - 2.0),
                    row_rect.max.y,
                    row_rect,
                );
                let clip =
                    ClipRect::from_logical(label_rect, ppp).map_err(|error| error.to_string())?;
                ctx.ui
                    .draw_list_mut()
                    .push_clip(clip)
                    .map_err(|error| error.to_string())?;
                let draw_result = draw_text(
                    ctx.ui,
                    ctx.text,
                    ppp,
                    &label,
                    row_rect.min.x + 6.0,
                    row_rect.min.y + 3.0,
                    10.5,
                    theme.colors.accent,
                );
                let _ = ctx.ui.draw_list_mut().pop_clip();
                draw_result?;
            }
            if show_detail && !detail.is_empty() && detail_width + 24.0 < row_rect.width() {
                draw_text(
                    ctx.ui,
                    ctx.text,
                    ppp,
                    &detail,
                    row_rect.max.x - detail_width - 5.0,
                    row_rect.min.y + 4.0,
                    9.5,
                    theme.colors.text_muted,
                )?;
            }
            y += height;
            continue;
        }
        let vis_width = if entry.can_toggle_visibility {
            20.0
        } else {
            0.0
        };
        let indicator_width = if entry.has_material || entry.has_collider {
            12.0
        } else {
            0.0
        };
        let row_peers: Vec<(&str, [u8; 3])> = match entry.kind {
            OutlinerEntryKind::LocationObject(index) => peer_overlays
                .iter()
                .filter(|overlay| overlay.object_indices.contains(&index))
                .map(|overlay| (overlay.name.as_str(), overlay.color))
                .collect(),
            _ => Vec::new(),
        };
        let vis_rect = if entry.can_toggle_visibility {
            Some(make_rect(
                row_rect.max.x - 19.0,
                row_rect.min.y + 2.0,
                row_rect.max.x - 1.0,
                row_rect.max.y - 1.0,
                row_rect,
            ))
        } else {
            None
        };
        if let Some(vis_rect) = vis_rect {
            let key = format!("outliner.vis.{row_index}");
            let vis_response = ctx
                .ui
                .button(&key, vis_rect, true)
                .map_err(|error| error.to_string())?;
            if vis_response.hovered() {
                *ctx.tooltip = Some((s.outliner_visibility_tip.to_string(), vis_rect));
            }
            if vis_response.clicked() {
                if let OutlinerEntryKind::LocationObject(index) = entry.kind {
                    ctx.model.toggle_outliner_visibility(index);
                }
            }
            let mark = 8.0;
            let mark_rect = make_rect(
                vis_rect.center().x - mark * 0.5,
                vis_rect.center().y - mark * 0.5,
                vis_rect.center().x + mark * 0.5,
                vis_rect.center().y + mark * 0.5,
                vis_rect,
            );
            if entry.hidden {
                outline_rect(ctx.ui, ppp, mark_rect, 1.0, theme.colors.text_muted)?;
            } else {
                fill_rect(ctx.ui, ppp, mark_rect, theme.colors.accent)?;
            }
        }
        let row_button_rect = make_rect(
            row_rect.min.x,
            row_rect.min.y,
            row_rect.max.x - vis_width,
            row_rect.max.y,
            row_rect,
        );
        let key = format!("outliner.row.{row_index}");
        let row_response = ctx
            .ui
            .button(&key, row_button_rect, true)
            .map_err(|error| error.to_string())?;
        if entry.selected {
            fill_rect(
                ctx.ui,
                ppp,
                row_button_rect,
                theme.colors.accent.with_alpha(64),
            )?;
            outline_rect(ctx.ui, ppp, row_button_rect, 1.0, theme.colors.accent)?;
        } else if row_response.hovered() {
            fill_rect(
                ctx.ui,
                ppp,
                row_button_rect,
                theme.colors.surface_alt.with_alpha(120),
            )?;
        }
        if row_response.clicked() && ctx.model.activate_outliner_entry(entry.kind) {
            let text = lang::msg_outliner_selected(lang, &entry.label);
            ctx.model.log_info(&text);
            ctx.model.status = text;
        }
        let depth = f32::from(entry.depth.min(8)) * 10.0;
        let left_pad = 6.0 + depth;
        if entry.has_material || entry.has_collider {
            let mut mark_x = row_rect.max.x - vis_width - 10.0;
            if entry.has_material {
                let mark = make_rect(
                    mark_x,
                    row_rect.min.y + 7.0,
                    mark_x + 5.0,
                    row_rect.min.y + 12.0,
                    row_rect,
                );
                fill_rect(ctx.ui, ppp, mark, theme.colors.accent)?;
                mark_x -= 8.0;
            }
            if entry.has_collider {
                let mark = make_rect(
                    mark_x,
                    row_rect.min.y + 7.0,
                    mark_x + 5.0,
                    row_rect.min.y + 12.0,
                    row_rect,
                );
                fill_rect(ctx.ui, ppp, mark, theme.colors.warning)?;
            }
        }
        let text_left = row_rect.min.x + left_pad;
        let peer_right = (row_rect.max.x - vis_width - indicator_width - 2.0).max(text_left);
        let peer_reserve = if row_peers.is_empty() {
            0.0
        } else {
            (row_rect.width() * 0.32).clamp(24.0, 72.0)
        };
        let peer_left = (peer_right - peer_reserve).max(text_left);
        let text_right = if row_peers.is_empty() {
            peer_right
        } else {
            (peer_left - 2.0).max(text_left)
        };
        let text_width = (text_right - text_left).max(0.0);
        if !row_peers.is_empty() {
            for (peer_index, (_, peer_color_rgb)) in row_peers.iter().take(3).enumerate() {
                let strip_x = row_rect.min.x + peer_index as f32 * 1.5;
                let strip = make_rect(
                    strip_x,
                    row_rect.min.y + 1.0,
                    strip_x + 1.5,
                    row_rect.max.y - 1.0,
                    row_rect,
                );
                fill_rect(
                    ctx.ui,
                    ppp,
                    strip,
                    Color::new(peer_color_rgb[0], peer_color_rgb[1], peer_color_rgb[2], 255),
                )?;
            }
            if peer_right > peer_left + 4.0 && text_width > 4.0 {
                let names = row_peers
                    .iter()
                    .map(|(name, _)| *name)
                    .collect::<Vec<_>>()
                    .join(", ");
                let fitted_peers = fit_text_wide(&names, peer_right - peer_left, 9.0);
                if !fitted_peers.is_empty() {
                    let peer_color_rgb = row_peers[0].1;
                    let peer_clip = make_rect(
                        peer_left,
                        row_rect.min.y,
                        peer_right,
                        row_rect.max.y,
                        row_rect,
                    );
                    let clip = ClipRect::from_logical(peer_clip, ppp)
                        .map_err(|error| error.to_string())?;
                    ctx.ui
                        .draw_list_mut()
                        .push_clip(clip)
                        .map_err(|error| error.to_string())?;
                    let draw_result = draw_text(
                        ctx.ui,
                        ctx.text,
                        ppp,
                        &fitted_peers,
                        peer_left,
                        row_rect.min.y + 4.0,
                        9.0,
                        Color::new(peer_color_rgb[0], peer_color_rgb[1], peer_color_rgb[2], 255),
                    );
                    let _ = ctx.ui.draw_list_mut().pop_clip();
                    draw_result?;
                }
            }
        }
        let full_label = if entry.detail.is_empty() {
            entry.label.clone()
        } else {
            format!("{} · {}", entry.label, entry.detail)
        };
        let fitted = fit_text_wide(&full_label, text_width, 10.5);
        if !fitted.is_empty() && text_width > 1.0 {
            let color = if entry.hidden {
                theme.colors.text_disabled
            } else if entry.selected {
                theme.colors.text
            } else {
                theme.colors.text_muted
            };
            let text_rect = make_rect(
                text_left,
                row_rect.min.y,
                text_right,
                row_rect.max.y,
                row_rect,
            );
            let clip = ClipRect::from_logical(text_rect, ppp).map_err(|error| error.to_string())?;
            ctx.ui
                .draw_list_mut()
                .push_clip(clip)
                .map_err(|error| error.to_string())?;
            let draw_result = draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted,
                text_left,
                row_rect.min.y + 4.0,
                10.5,
                color,
            );
            let _ = ctx.ui.draw_list_mut().pop_clip();
            draw_result?;
        }
        y += height;
    }
    if max_scroll > 0 {
        let track = make_rect(
            list.max.x - 5.0,
            list.min.y + 2.0,
            list.max.x - 2.0,
            list.max.y - 2.0,
            list,
        );
        fill_rect(ctx.ui, ppp, track, theme.colors.background)?;
        let fraction = 1.0 / entries.len().max(1) as f32;
        let visible_fraction =
            (fraction * (list.height() / OUTLINER_ROW_HEIGHT).max(1.0)).clamp(0.08, 1.0);
        let thumb_height = (track.height() * visible_fraction)
            .max(12.0)
            .min(track.height());
        let position = if max_scroll == 0 {
            0.0
        } else {
            scroll as f32 / max_scroll as f32
        };
        let thumb_y = track.min.y + (track.height() - thumb_height) * position.clamp(0.0, 1.0);
        let thumb = make_rect(
            track.min.x,
            thumb_y,
            track.max.x,
            thumb_y + thumb_height,
            track,
        );
        fill_rect(ctx.ui, ppp, thumb, theme.colors.scrollbar)?;
    }
    Ok(())
}

fn draw_timeline_log_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let theme = ctx.theme.clone();
    let ppp = ctx.ppp;
    let lang = ctx.model.lang;
    let s = lang.s();
    let header = format!(
        "{} — {} {}",
        s.panel_timeline_log,
        ctx.model.console.len(),
        s.console_entries
    );
    let fitted = fit_text_wide(&header, content.width() - 16.0, 11.5);
    if !fitted.is_empty() {
        draw_text(
            ctx.ui,
            ctx.text,
            ppp,
            &fitted,
            content.min.x + 8.0,
            content.min.y + 7.0,
            11.5,
            theme.colors.accent,
        )?;
    }
    let list = make_rect(
        content.min.x + 6.0,
        content.min.y + 26.0,
        content.max.x - 8.0,
        content.max.y - 6.0,
        content,
    );
    if list.width() <= 4.0 || list.height() <= 4.0 {
        return Ok(());
    }
    fill_rect(ctx.ui, ppp, list, theme.colors.background)?;
    outline_rect(ctx.ui, ppp, list, 1.0, theme.colors.border)?;
    let line_height = 15.0;
    let visible = ((list.height() / line_height).floor() as usize).max(1);
    let len = ctx.model.console.len();
    let max_scroll = len.saturating_sub(visible);
    *ctx.console_max_scroll = max_scroll;
    ctx.model.console.clamp_scroll(max_scroll);
    let scroll = ctx.model.console.scroll.min(len);
    let end = len - scroll;
    let start = end.saturating_sub(visible);
    let rail_x = list.min.x + 9.0;
    for (row, index) in (start..end).enumerate() {
        let Some(entry) = ctx.model.console.get(index) else {
            continue;
        };
        let color = match entry.level {
            crate::model::LogLevel::Info => theme.colors.accent,
            crate::model::LogLevel::Warn => theme.colors.warning,
            crate::model::LogLevel::Error => theme.colors.danger,
        };
        let row_y = list.min.y + row as f32 * line_height;
        let dot = make_rect(rail_x - 2.0, row_y + 5.0, rail_x + 2.0, row_y + 9.0, list);
        fill_rect(ctx.ui, ppp, dot, color)?;
        let line = format!(
            "{:7.2}s {} {}",
            entry.time,
            entry.level.tag(lang),
            entry.text
        );
        let fitted = fit_text_wide(&line, list.width() - 24.0, 10.5);
        if !fitted.is_empty() {
            draw_text(
                ctx.ui,
                ctx.text,
                ppp,
                &fitted,
                list.min.x + 18.0,
                row_y + 1.0,
                10.5,
                theme.colors.text,
            )?;
        }
    }
    Ok(())
}

fn draw_animation_inspector_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        inspector_scroll,
        inspector_max_scroll,
        ..
    } = ctx;
    let ppp = *ppp;
    let lang = model.lang;
    let s = lang.s();
    let scroll: f32 = **inspector_scroll;
    let x = content.min.x + 8.0;
    let right = content.max.x - 8.0;
    let y0 = content.min.y + 8.0 - scroll;
    let mut y = y0;
    let muted = theme.colors.text_muted;
    let accent = theme.colors.accent;

    y = inspector_section(ui, text, ppp, theme, s.anim_title, x, y, right)?;
    let lines = vec![
        format!("{}: {}", s.anim_clip, model.animation.clip_name),
        format!(
            "{}: {:.3}s  {}: {:.2}",
            s.anim_duration, model.animation.duration_s, s.anim_speed, model.animation.speed
        ),
        format!(
            "{}: {:.3}s  loop={:?}",
            s.anim_playhead, model.animation.playhead_s, model.animation.loop_mode
        ),
        format!(
            "{}: {}  {}: {}  {}: {}",
            s.anim_tracks,
            model.animation.tracks.len(),
            s.anim_keys,
            model
                .animation
                .current_track()
                .map_or(0, crate::anim_ui::EditableTrack::key_count),
            s.anim_events,
            model.animation.events.len()
        ),
        format!(
            "dirty={}  path={}",
            model.animation.dirty,
            model.animation.path.display()
        ),
    ];
    for line in lines {
        y = inspector_line(ui, text, ppp, &line, x, y, right, 10.5, muted)?;
    }
    y += 4.0;
    y = inspector_section(ui, text, ppp, theme, s.anim_tracks, x, y, right)?;
    if let Some(track) = model.animation.current_track() {
        let line = format!(
            "#{} {} target={}",
            model.animation.selected_track,
            track.kind_label(lang),
            track.target()
        );
        y = inspector_line(ui, text, ppp, &line, x, y, right, 10.5, accent)?;
        match track {
            crate::anim_ui::EditableTrack::Motor { keys, .. } => {
                if let Some(k) = keys.get(
                    model
                        .animation
                        .selected_key
                        .min(keys.len().saturating_sub(1)),
                ) {
                    let line = format!(
                        "key t={:.3} pos=[{:.3},{:.3},{:.3}] ang={:.2} {:?}",
                        k.time,
                        k.translation[0],
                        k.translation[1],
                        k.translation[2],
                        k.angle_deg,
                        k.interpolation
                    );
                    y = inspector_line(ui, text, ppp, &line, x, y, right, 10.0, muted)?;
                }
            }
            crate::anim_ui::EditableTrack::Scalar { keys, .. } => {
                if let Some(k) = keys.get(
                    model
                        .animation
                        .selected_key
                        .min(keys.len().saturating_sub(1)),
                ) {
                    let line = format!(
                        "key t={:.3} value={:.3} {:?}",
                        k.time, k.value, k.interpolation
                    );
                    y = inspector_line(ui, text, ppp, &line, x, y, right, 10.0, muted)?;
                }
            }
        }
    } else {
        y = inspector_line(ui, text, ppp, s.anim_err_no_track, x, y, right, 10.5, muted)?;
    }
    y += 4.0;
    y = inspector_section(ui, text, ppp, theme, s.anim_preview, x, y, right)?;
    let stats = model.animation.preview_stats();
    let line = format!(
        "tracks={} keys={} events={} motors={} scalars={}",
        stats.track_count,
        stats.key_count,
        stats.event_count,
        stats.sampled_motors.len(),
        stats.sampled_scalars.len()
    );
    y = inspector_line(ui, text, ppp, &line, x, y, right, 10.0, muted)?;
    if let Some(err) = stats.error {
        y = inspector_line(ui, text, ppp, &err, x, y, right, 10.0, theme.colors.danger)?;
    }
    if let Some(err) = &model.animation.last_error {
        y = inspector_line(ui, text, ppp, err, x, y, right, 10.0, theme.colors.danger)?;
    } else {
        y = inspector_line(
            ui,
            text,
            ppp,
            &model.animation.last_status,
            x,
            y,
            right,
            10.0,
            muted,
        )?;
    }

    let content_h = (y - y0 + scroll).max(content.height());
    let viewport_h = content.height().max(1.0);
    **inspector_max_scroll = (content_h - viewport_h).max(0.0);
    Ok(())
}

fn draw_inspector_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    match ctx.model.workspace.host_view() {
        crate::model::HostViewKind::GraphCanvas => draw_node_inspector_panel(ctx, content),
        crate::model::HostViewKind::AssetBrowser => draw_assets_inspector_panel(ctx, content),
        crate::model::HostViewKind::DiagnosticView => {
            draw_diagnostics_inspector_panel(ctx, content)
        }
        crate::model::HostViewKind::AnimationTimeline => {
            draw_animation_inspector_panel(ctx, content)
        }
        crate::model::HostViewKind::WorldViewport
        | crate::model::HostViewKind::LocationViewport
        | crate::model::HostViewKind::RiggingViewport => draw_scene_inspector_panel(ctx, content),
    }
}

fn draw_node_inspector_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        inspector_scroll,
        inspector_max_scroll,
        content_dir: _,
        ..
    } = ctx;
    let ppp = *ppp;
    let lang = model.lang;
    let s = lang.s();
    let start_y = content.min.y + 8.0 - **inspector_scroll;
    let mut y = start_y;
    let x = content.min.x + 10.0;
    let right = content.max.x - 10.0;
    let text_color = theme.colors.text;
    let muted = theme.colors.text_muted;
    let accent = theme.colors.accent;
    let row_label_h = 17.0;

    let selected_nodes: Vec<EditorNodeId> = model.graph.selected_nodes().iter().copied().collect();
    let selected_links: Vec<LinkId> = model.graph.selected_links().iter().copied().collect();

    if let Some(&node_id) = selected_nodes.first() {
        let info = model.graph.node(node_id).ok().map(|node| {
            let data = model.node_data.get(&node_id);
            let position = node.position();
            let title = data.map_or_else(
                || node.title().to_string(),
                |d| d.kind.title(lang).to_string(),
            );
            (
                title,
                format!(
                    "{}: ({:.1}, {:.1})",
                    s.inspector_position, position[0], position[1]
                ),
                node.inputs()
                    .iter()
                    .map(|spec| {
                        format!(
                            "{}: {}",
                            lang::port_label(lang, &spec.name),
                            lang::type_label(lang, &spec.data_type)
                        )
                    })
                    .collect::<Vec<_>>(),
                node.outputs()
                    .iter()
                    .map(|spec| {
                        format!(
                            "{}: {}",
                            lang::port_label(lang, &spec.name),
                            lang::type_label(lang, &spec.data_type)
                        )
                    })
                    .collect::<Vec<_>>(),
                data.map(|d| (d.kind, d.params.clone())),
            )
        });
        if let Some((title, position_text, inputs, outputs, data)) = info {
            y += draw_wrapped(
                ui,
                text,
                ppp,
                &format!("{} #{} '{}'", s.inspector_node, node_id.get(), title),
                x,
                y,
                right - x,
                14.0,
                accent,
            )?;
            if let Some((kind, params)) = data {
                draw_text(
                    ui,
                    text,
                    ppp,
                    &format!(
                        "{}: {} ({})",
                        s.inspector_kind,
                        kind.title(lang),
                        kind.core_name()
                    ),
                    x,
                    y,
                    11.0,
                    muted,
                )?;
                y += 16.0;
                draw_text(ui, text, ppp, &position_text, x, y, 11.0, muted)?;
                y += 16.0;
                let in_count = model
                    .graph
                    .links()
                    .filter(|link| link.to().node == node_id)
                    .count();
                let out_count = model
                    .graph
                    .links()
                    .filter(|link| link.from().node == node_id)
                    .count();
                draw_text(
                    ui,
                    text,
                    ppp,
                    &format!(
                        "{}: {in_count} {} / {out_count} {}",
                        s.inspector_links, s.inspector_in, s.inspector_out
                    ),
                    x,
                    y,
                    11.0,
                    muted,
                )?;
                y += 16.0;
                draw_text(
                    ui,
                    text,
                    ppp,
                    &format!(
                        "{}: {}",
                        s.inspector_inputs,
                        if inputs.is_empty() {
                            "-".to_string()
                        } else {
                            inputs.join(", ")
                        }
                    ),
                    x,
                    y,
                    11.0,
                    muted,
                )?;
                y += 16.0;
                draw_text(
                    ui,
                    text,
                    ppp,
                    &format!(
                        "{}: {}",
                        s.inspector_outputs,
                        if outputs.is_empty() {
                            "-".to_string()
                        } else {
                            outputs.join(", ")
                        }
                    ),
                    x,
                    y,
                    11.0,
                    muted,
                )?;
                y += 22.0;
                draw_text(
                    ui,
                    text,
                    ppp,
                    s.inspector_parameters,
                    x,
                    y,
                    12.0,
                    text_color,
                )?;
                y += 20.0;

                for spec in kind.param_specs() {
                    let current = params
                        .get(spec.name)
                        .cloned()
                        .unwrap_or_else(|| spec.default.value());
                    let key_prefix = format!("insp.{}.{}", node_id.get(), spec.name);
                    let label = lang::param_label(lang, spec.name);
                    match spec.control {
                        ParamControl::Float { .. } | ParamControl::Unit => {
                            let (min, max) = match spec.control {
                                ParamControl::Float { min, max } => (min, max),
                                _ => (0.0, 1.0),
                            };
                            let mut value = match current {
                                ParamValue::Number(number) => number as f32,
                                _ => min,
                            };
                            draw_text(ui, text, ppp, label, x, y + 1.0, 11.0, text_color)?;
                            let value_label = format!("{value:.2}");
                            let value_width = approx_text_width(&value_label, 10.0);
                            draw_text(
                                ui,
                                text,
                                ppp,
                                &value_label,
                                right - value_width,
                                y + 1.0,
                                10.0,
                                muted,
                            )?;
                            let slider_rect = make_rect(
                                x + 92.0,
                                y + 2.0,
                                (right - 44.0).max(x + 100.0),
                                y + 16.0,
                                content,
                            );
                            if ui_slider(ui, &key_prefix, slider_rect, &mut value, min, max, true)?
                            {
                                let _ = model.set_node_param(
                                    node_id,
                                    spec.name,
                                    ParamValue::Number(f64::from(value)),
                                );
                            }
                            y += 21.0;
                        }
                        ParamControl::Integer { min, max } => {
                            let mut value = match current {
                                ParamValue::Integer(number) => number as f32,
                                _ => min as f32,
                            };
                            draw_text(ui, text, ppp, label, x, y + 1.0, 11.0, text_color)?;
                            let value_label = format!("{}", value.round() as i64);
                            let value_width = approx_text_width(&value_label, 10.0);
                            draw_text(
                                ui,
                                text,
                                ppp,
                                &value_label,
                                right - value_width,
                                y + 1.0,
                                10.0,
                                muted,
                            )?;
                            let slider_rect = make_rect(
                                x + 92.0,
                                y + 2.0,
                                (right - 44.0).max(x + 100.0),
                                y + 16.0,
                                content,
                            );
                            let min_f = min as f32;
                            let max_f = max as f32;
                            if ui_slider(
                                ui,
                                &key_prefix,
                                slider_rect,
                                &mut value,
                                min_f,
                                max_f,
                                true,
                            )? {
                                let rounded = value.round().clamp(min_f, max_f) as i64;
                                let _ = model.set_node_param(
                                    node_id,
                                    spec.name,
                                    ParamValue::Integer(rounded),
                                );
                            }
                            y += 21.0;
                        }
                        ParamControl::Vec3Unit => {
                            let mut rgb = match current {
                                ParamValue::Vector3(v) => v,
                                _ => [1.0, 1.0, 1.0],
                            };
                            draw_text(
                                ui,
                                text,
                                ppp,
                                &format!("{label} (RGB)"),
                                x,
                                y,
                                11.0,
                                text_color,
                            )?;
                            y += row_label_h;
                            let mut changed = false;
                            for (channel, label) in ["R", "G", "B"].iter().enumerate() {
                                draw_text(ui, text, ppp, label, x + 8.0, y + 1.0, 10.0, muted)?;
                                let key = format!("{key_prefix}.{channel}");
                                let mut component = rgb[channel];
                                let value_label = format!("{component:.2}");
                                let value_width = approx_text_width(&value_label, 10.0);
                                draw_text(
                                    ui,
                                    text,
                                    ppp,
                                    &value_label,
                                    right - value_width,
                                    y + 1.0,
                                    10.0,
                                    muted,
                                )?;
                                let slider_rect = make_rect(
                                    x + 24.0,
                                    y + 2.0,
                                    (right - 44.0).max(x + 40.0),
                                    y + 16.0,
                                    content,
                                );
                                if ui_slider(ui, &key, slider_rect, &mut component, 0.0, 1.0, true)?
                                {
                                    rgb[channel] = component;
                                    changed = true;
                                }
                                y += 19.0;
                            }
                            if changed {
                                let _ = model.set_node_param(
                                    node_id,
                                    spec.name,
                                    ParamValue::Vector3(rgb),
                                );
                            }
                            y += 4.0;
                        }
                        ParamControl::Bool => {
                            let mut value = matches!(current, ParamValue::Bool(true));
                            draw_text(ui, text, ppp, label, x, y + 2.0, 11.0, text_color)?;
                            let check_rect =
                                make_rect(x + 96.0, y + 2.0, x + 112.0, y + 18.0, content);
                            let response = ui
                                .checkbox(&key_prefix, check_rect, &mut value, true)
                                .map_err(|error| error.to_string())?;
                            draw_text(
                                ui,
                                text,
                                ppp,
                                if value { s.yes } else { s.no },
                                x + 120.0,
                                y + 2.0,
                                11.0,
                                muted,
                            )?;
                            if response.changed() {
                                let _ = model.set_node_param(
                                    node_id,
                                    spec.name,
                                    ParamValue::Bool(value),
                                );
                            }
                            y += 24.0;
                        }
                        ParamControl::TextCycle(presets) => {
                            let current_text = match current {
                                ParamValue::Text(value) => value,
                                _ => presets.first().copied().unwrap_or("").to_string(),
                            };
                            draw_text(ui, text, ppp, label, x, y + 2.0, 11.0, text_color)?;
                            draw_text(
                                ui,
                                text,
                                ppp,
                                &current_text,
                                x + 96.0,
                                y + 2.0,
                                11.0,
                                muted,
                            )?;
                            let prev_rect =
                                make_rect(right - 72.0, y, right - 46.0, y + 20.0, content);
                            let next_rect =
                                make_rect(right - 42.0, y, right - 16.0, y + 20.0, content);
                            let prev_key = format!("{key_prefix}.prev");
                            let next_key = format!("{key_prefix}.next");
                            let prev = ui_button(
                                ui, text, ppp, &prev_key, prev_rect, "<", true, text_color,
                            )?;
                            let next = ui_button(
                                ui, text, ppp, &next_key, next_rect, ">", true, text_color,
                            )?;
                            if prev || next {
                                let index = presets
                                    .iter()
                                    .position(|preset| *preset == current_text.as_str())
                                    .unwrap_or(0);
                                let next_index = if prev {
                                    (index + presets.len().saturating_sub(1)) % presets.len().max(1)
                                } else {
                                    (index + 1) % presets.len().max(1)
                                };
                                if let Some(preset) = presets.get(next_index) {
                                    let _ = model.set_node_param(
                                        node_id,
                                        spec.name,
                                        ParamValue::Text((*preset).to_string()),
                                    );
                                }
                            }
                            y += 25.0;
                        }
                    }
                }

                y += 6.0;
                draw_text(
                    ui,
                    text,
                    ppp,
                    s.inspector_last_result,
                    x,
                    y,
                    11.0,
                    text_color,
                )?;
                y += 16.0;
                let report = model.last_result.clone();
                if let Some(report) = report {
                    let color = if report.ok {
                        theme.colors.success
                    } else {
                        theme.colors.danger
                    };
                    let detail = format!("{}: {}", report.title, report.detail);
                    y = draw_wrapped(
                        ui,
                        text,
                        ppp,
                        &detail,
                        x,
                        y,
                        (right - x).max(40.0),
                        10.0,
                        color,
                    )?;
                    y += 6.0;
                } else {
                    draw_text(ui, text, ppp, s.inspector_not_run, x, y, 10.0, muted)?;
                    y += 18.0;
                }
                let reset_rect = make_rect(x, y, x + 92.0, y + 24.0, content);
                let delete_rect = make_rect(x + 98.0, y, x + 170.0, y + 24.0, content);
                let add_rect = make_rect(x + 176.0, y, right.min(x + 258.0), y + 24.0, content);
                if ui_button(
                    ui,
                    text,
                    ppp,
                    "insp.reset_params",
                    reset_rect,
                    s.inspector_reset_params,
                    true,
                    text_color,
                )? {
                    model.reset_node_params(node_id);
                }
                if ui_button(
                    ui,
                    text,
                    ppp,
                    "insp.delete",
                    delete_rect,
                    s.inspector_delete,
                    true,
                    text_color,
                )? {
                    let _ = model.delete_selection();
                }
                if ui_button(
                    ui,
                    text,
                    ppp,
                    "insp.add_node",
                    add_rect,
                    s.inspector_add_node,
                    true,
                    text_color,
                )? {
                    let _ = model.add_palette_node();
                }
                y += 32.0;
            }
        }
    } else if let Some(&link_id) = selected_links.first() {
        if let Ok(link) = model.graph.link(link_id) {
            let from_node = model.graph.node(link.from().node).ok();
            let to_node = model.graph.node(link.to().node).ok();
            let from_spec =
                from_node.and_then(|node| node.outputs().get(link.from().port as usize));
            let to_spec = to_node.and_then(|node| node.inputs().get(link.to().port as usize));
            let from_title = model.node_data.get(&link.from().node).map_or_else(
                || from_node.map_or("?", |node| node.title()),
                |data| data.kind.title(lang),
            );
            let to_title = model.node_data.get(&link.to().node).map_or_else(
                || to_node.map_or("?", |node| node.title()),
                |data| data.kind.title(lang),
            );
            let from_type = from_spec.map_or("?", |spec| lang::type_label(lang, &spec.data_type));
            let to_type = to_spec.map_or("?", |spec| lang::type_label(lang, &spec.data_type));
            let headline = format!("{} #{}", s.inspector_link, link_id.get());
            let from_line = format!(
                "{}: {} #{} '{}' {} {} ({})",
                s.inspector_from,
                s.inspector_node,
                link.from().node.get(),
                from_title,
                s.word_port,
                link.from().port,
                from_type
            );
            let to_line = format!(
                "{}: {} #{} '{}' {} {} ({})",
                s.inspector_to,
                s.inspector_node,
                link.to().node.get(),
                to_title,
                s.word_port,
                link.to().port,
                to_type
            );
            let type_line = format!("{}: {} -> {}", s.inspector_data_type, from_type, to_type);
            y += draw_wrapped(ui, text, ppp, &headline, x, y, right - x, 14.0, accent)?;
            y += draw_wrapped(ui, text, ppp, &from_line, x, y, right - x, 11.0, text_color)?;
            y += draw_wrapped(ui, text, ppp, &to_line, x, y, right - x, 11.0, text_color)?;
            y += draw_wrapped(ui, text, ppp, &type_line, x, y, right - x, 11.0, muted)?;
            y += 8.0;
            let delete_rect = make_rect(x, y, x + 100.0, y + 24.0, content);
            if ui_button(
                ui,
                text,
                ppp,
                "insp.delete_link",
                delete_rect,
                s.inspector_delete_link,
                true,
                text_color,
            )? {
                let _ = model.delete_selection();
            }
            y += 32.0;
        }
    } else {
        draw_text(ui, text, ppp, s.inspector_graph, x, y, 13.0, accent)?;
        y += 20.0;
        let lines = [
            format!(
                "{}: {} · {}: {}",
                s.inspector_nodes_count,
                model.graph.node_count(),
                s.inspector_links_count,
                model.graph.link_count()
            ),
            format!("{}: {}", s.inspector_workspace, model.workspace.label(lang)),
            format!("{}: {}", s.inspector_theme, model.theme.display_name(lang)),
            format!(
                "{}: {}",
                s.inspector_project_file,
                model.project_path().display()
            ),
        ];
        for line in lines {
            y = draw_wrapped(
                ui,
                text,
                ppp,
                &line,
                x,
                y,
                (right - x).max(40.0),
                10.5,
                muted,
            )?;
            y += 4.0;
        }
        y += 6.0;
        let hint =
            fit_text_with_ellipsis(s.inspector_no_graph_selection, (right - x).max(0.0), 10.5);
        if !hint.is_empty() {
            draw_text(ui, text, ppp, &hint, x, y, 10.5, text_color)?;
        }
        y += 18.0;
    }

    let content_height = (y - start_y).max(0.0);
    let max_scroll = (content_height + 8.0 - content.height()).max(0.0);
    **inspector_max_scroll = max_scroll;
    if **inspector_scroll > max_scroll {
        **inspector_scroll = max_scroll;
    }
    Ok(())
}

fn inspector_section(
    ui: &mut Ui,
    text: &mut TextPainter,
    ppp: f32,
    theme: &UiTheme,
    title: &str,
    x: f32,
    y: f32,
    right: f32,
) -> Result<f32, String> {
    let fitted = fit_text_with_ellipsis(title, (right - x).max(0.0), 11.0);
    if !fitted.is_empty() {
        draw_text(ui, text, ppp, &fitted, x, y, 11.0, theme.colors.accent)?;
    }
    fill_rect(
        ui,
        ppp,
        make_rect(x, y + 14.0, right, y + 15.0, empty_rect()),
        theme.colors.border,
    )?;
    Ok(y + 19.0)
}

fn inspector_line(
    ui: &mut Ui,
    text: &mut TextPainter,
    ppp: f32,
    value: &str,
    x: f32,
    y: f32,
    right: f32,
    size: f32,
    color: Color,
) -> Result<f32, String> {
    let next = draw_wrapped(
        ui,
        text,
        ppp,
        value,
        x,
        y,
        (right - x).max(24.0),
        size,
        color,
    )?;
    Ok(next + 2.0)
}

fn format_vec3(values: [f32; 3]) -> String {
    let clean = |value: f32| if value.is_finite() { value } else { 0.0 };
    format!(
        "({:.2}, {:.2}, {:.2})",
        clean(values[0]),
        clean(values[1]),
        clean(values[2])
    )
}

fn inspector_transform(
    ui: &mut Ui,
    text: &mut TextPainter,
    ppp: f32,
    theme: &UiTheme,
    lang: Lang,
    transform: &crate::model::ObjectTransform,
    x: f32,
    mut y: f32,
    right: f32,
) -> Result<f32, String> {
    let s = lang.s();
    y = inspector_section(ui, text, ppp, theme, s.inspector_transform, x, y, right)?;
    let rows = [
        (s.inspector_position, format_vec3(transform.position)),
        (s.inspector_rotation, format_vec3(transform.rotation_deg)),
        (s.inspector_scale, format_vec3(transform.scale)),
    ];
    for (label, value) in rows {
        let line = format!("{label}: {value}");
        y = inspector_line(
            ui,
            text,
            ppp,
            &line,
            x,
            y,
            right,
            10.5,
            theme.colors.text_muted,
        )?;
    }
    Ok(y + 4.0)
}

fn inspector_stepper_row(
    ui: &mut Ui,
    text: &mut TextPainter,
    ppp: f32,
    theme: &UiTheme,
    key: &str,
    label: &str,
    value_text: &str,
    x: f32,
    y: f32,
    right: f32,
    fallback: Rect,
) -> Result<(f32, bool, bool), String> {
    let width = (right - x).max(0.0);
    if width < 92.0 {
        return Ok((y + 21.0, false, false));
    }
    let label_width = (width * 0.40).clamp(38.0, 72.0);
    let fitted_label = fit_text_with_ellipsis(label, label_width - 4.0, 10.0);
    if !fitted_label.is_empty() {
        draw_text(
            ui,
            text,
            ppp,
            &fitted_label,
            x,
            y + 3.0,
            10.0,
            theme.colors.text_muted,
        )?;
    }
    let button_w = 20.0;
    let gap = 2.0;
    let plus_rect = make_rect(right - button_w, y, right, y + 18.0, fallback);
    let minus_rect = make_rect(
        right - button_w * 2.0 - gap,
        y,
        right - button_w - gap,
        y + 18.0,
        fallback,
    );
    let value_left = x + label_width;
    let value_right = minus_rect.min.x - 4.0;
    if value_right - value_left >= 16.0 {
        let value_rect = make_rect(value_left, y, value_right, y + 18.0, fallback);
        fill_rect(ui, ppp, value_rect, theme.colors.surface_alt)?;
        outline_rect(ui, ppp, value_rect, 1.0, theme.colors.border)?;
        let fitted_value = fit_text_wide(value_text, (value_rect.width() - 6.0).max(0.0), 9.5);
        if !fitted_value.is_empty() {
            draw_text(
                ui,
                text,
                ppp,
                &fitted_value,
                value_rect.min.x + 3.0,
                value_rect.min.y + 3.5,
                9.5,
                theme.colors.text,
            )?;
        }
    }
    let minus_key = format!("insp.{key}.minus");
    let plus_key = format!("insp.{key}.plus");
    let minus_clicked = ui_button_sized(
        ui,
        text,
        ppp,
        &minus_key,
        minus_rect,
        "-",
        true,
        theme.colors.text,
        10.5,
    )?;
    let plus_clicked = ui_button_sized(
        ui,
        text,
        ppp,
        &plus_key,
        plus_rect,
        "+",
        true,
        theme.colors.text,
        10.5,
    )?;
    Ok((y + 21.0, minus_clicked, plus_clicked))
}

fn inspector_object_transform_editor(
    ui: &mut Ui,
    text: &mut TextPainter,
    ppp: f32,
    theme: &UiTheme,
    lang: Lang,
    model: &mut EditorModel,
    transform: &crate::model::ObjectTransform,
    x: f32,
    mut y: f32,
    right: f32,
    fallback: Rect,
) -> Result<f32, String> {
    const POSITION_STEP: f32 = 0.25;
    const ROTATION_STEP: f32 = 15.0;
    const SCALE_STEP: f32 = 0.05;
    let s = lang.s();
    y = inspector_section(ui, text, ppp, theme, s.inspector_transform, x, y, right)?;
    let axis_names = ["X", "Y", "Z"];
    for (axis, axis_name) in axis_names.iter().enumerate() {
        let label = format!("{} {axis_name}", s.inspector_position);
        let value = format!("{:.2}", transform.position[axis]);
        let key = format!("pos.{}", axis_name.to_ascii_lowercase());
        let (next_y, minus, plus) = inspector_stepper_row(
            ui, text, ppp, theme, &key, &label, &value, x, y, right, fallback,
        )?;
        if minus {
            let _ = model.nudge_selected_object_position(axis, -POSITION_STEP);
        }
        if plus {
            let _ = model.nudge_selected_object_position(axis, POSITION_STEP);
        }
        y = next_y;
    }
    for (axis, axis_name) in axis_names.iter().enumerate() {
        let label = format!("{} {axis_name}", s.inspector_rotation);
        let raw = transform.rotation_deg[axis];
        let clean = if raw.is_finite() && raw.abs() >= 0.05 {
            raw
        } else {
            0.0
        };
        let value = format!("{clean:.1}°");
        let key = format!("rot.{}", axis_name.to_ascii_lowercase());
        let (next_y, minus, plus) = inspector_stepper_row(
            ui, text, ppp, theme, &key, &label, &value, x, y, right, fallback,
        )?;
        if minus {
            let _ = model.nudge_selected_object_rotation(axis, -ROTATION_STEP);
        }
        if plus {
            let _ = model.nudge_selected_object_rotation(axis, ROTATION_STEP);
        }
        y = next_y;
    }
    let scale_value = format!("{:.2}", transform.scale[0]);
    let (next_y, minus, plus) = inspector_stepper_row(
        ui,
        text,
        ppp,
        theme,
        "scale",
        s.inspector_scale,
        &scale_value,
        x,
        y,
        right,
        fallback,
    )?;
    if minus {
        let _ = model.nudge_selected_object_scale(-SCALE_STEP);
    }
    if plus {
        let _ = model.nudge_selected_object_scale(SCALE_STEP);
    }
    y = next_y;
    let note = fit_text_with_ellipsis(s.viewport_uniform_scale_note, (right - x).max(0.0), 9.0);
    if !note.is_empty() {
        draw_text(ui, text, ppp, &note, x, y, 9.0, theme.colors.text_muted)?;
    }
    Ok(y + 15.0)
}

fn draw_assets_inspector_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let theme = ctx.theme.clone();
    let ppp = ctx.ppp;
    let lang = ctx.model.lang;
    let s = lang.s();
    let start_scroll = *ctx.inspector_scroll;
    let start_y = content.min.y + 8.0 - start_scroll.clamp(0.0, f32::MAX);
    let FrameCtx {
        ui,
        text,
        model,
        inspector_scroll,
        inspector_max_scroll,
        content_dir,
        ..
    } = ctx;
    let mut y = start_y;
    let x = content.min.x + 10.0;
    let right = content.max.x - 10.0;
    let text_color = theme.colors.text;
    let muted = theme.colors.text_muted;
    let accent = theme.colors.accent;

    // Manifest entry details (T-317b)
    y = inspector_section(ui, text, ppp, &theme, s.assets_title, x, y, right)?;
    let selected_asset = model.asset_browser.selected_entry().cloned();
    if let Some(entry) = selected_asset {
        y = inspector_line(
            ui,
            text,
            ppp,
            &format!("{}: {}", s.assets_id, entry.id),
            x,
            y,
            right,
            11.0,
            accent,
        )?;
        y = inspector_line(
            ui,
            text,
            ppp,
            &format!("{}: {}", s.assets_kind, entry.kind.as_str()),
            x,
            y,
            right,
            10.5,
            text_color,
        )?;
        y = inspector_line(
            ui,
            text,
            ppp,
            &format!("{}: {}", s.assets_path, entry.path),
            x,
            y,
            right,
            10.5,
            text_color,
        )?;
        y = inspector_line(
            ui,
            text,
            ppp,
            &format!("{}: {}", s.assets_size, entry.size),
            x,
            y,
            right,
            10.5,
            muted,
        )?;
        y = inspector_line(
            ui,
            text,
            ppp,
            &format!("{}: {}", s.assets_hash, entry.content_hash),
            x,
            y,
            right,
            10.0,
            muted,
        )?;
        let deps = if entry.dependencies.is_empty() {
            "-".to_owned()
        } else {
            entry
                .dependencies
                .iter()
                .map(|d| d.as_str().to_owned())
                .collect::<Vec<_>>()
                .join(", ")
        };
        y = inspector_line(
            ui,
            text,
            ppp,
            &format!("{}: {}", s.assets_deps, deps),
            x,
            y,
            right,
            10.0,
            muted,
        )?;
        let imported = entry
            .imported_from
            .clone()
            .unwrap_or_else(|| "-".to_owned());
        y = inspector_line(
            ui,
            text,
            ppp,
            &format!("{}: {}", s.assets_imported_from, imported),
            x,
            y,
            right,
            10.0,
            muted,
        )?;
        y += 4.0;
    } else {
        y = inspector_line(ui, text, ppp, s.assets_none, x, y, right, 10.5, muted)?;
    }
    let manifest_path = crate::assets_ui::AssetBrowserState::manifest_path(&model.project_dir);
    y = inspector_line(
        ui,
        text,
        ppp,
        &format!("{}: {}", s.assets_manifest_path, manifest_path.display()),
        x,
        y,
        right,
        10.0,
        muted,
    )?;
    let counters = format!(
        "{}: {} · {}: {}",
        s.assets_entries,
        model.asset_browser.manifest.entries.len(),
        s.assets_bytes,
        model.asset_browser.total_bytes()
    );
    y = inspector_line(ui, text, ppp, &counters, x, y, right, 10.0, muted)?;
    let status = if model.asset_browser.status.is_empty() {
        s.status_ready.to_string()
    } else {
        model.asset_browser.status.clone()
    };
    let status_color = if model.asset_browser.last_error.is_some() {
        theme.colors.danger
    } else {
        muted
    };
    y = inspector_line(
        ui,
        text,
        ppp,
        &format!("{}: {}", s.assets_status, status),
        x,
        y,
        right,
        10.0,
        status_color,
    )?;
    y += 6.0;

    // Existing content-browser summary (kept)
    y = inspector_section(
        ui,
        text,
        ppp,
        &theme,
        s.inspector_asset_summary,
        x,
        y,
        right,
    )?;
    if let Some(item) = model.content.selected_item().cloned() {
        y = inspector_line(
            ui,
            text,
            ppp,
            &format!("{} ({})", item.name, item.kind.display_name(lang)),
            x,
            y,
            right,
            11.5,
            accent,
        )?;
        y = inspector_line(
            ui,
            text,
            ppp,
            &format!("{}: {}", s.inspector_asset_type, item.kind.label(lang)),
            x,
            y,
            right,
            10.5,
            muted,
        )?;
        y = inspector_line(ui, text, ppp, &item.detail, x, y, right, 10.5, text_color)?;
        let source_line = match &item.source {
            crate::model::ContentSource::Builtin => s.inspector_source_builtin.to_string(),
            crate::model::ContentSource::File(path) => {
                format!("{}: {}", s.inspector_source_file, path.display())
            }
        };
        y = inspector_line(ui, text, ppp, &source_line, x, y, right, 10.0, muted)?;
        y += 4.0;
        let apply_rect = make_rect(x, y, (x + 108.0).min(right), y + 22.0, content);
        let refresh_rect = make_rect(
            (x + 114.0).min(right),
            y,
            (x + 186.0).min(right),
            y + 22.0,
            content,
        );
        if apply_rect.width() > 0.0
            && ui_button_sized(
                ui,
                text,
                ppp,
                "insp.content_apply",
                apply_rect,
                s.inspector_content_apply,
                true,
                text_color,
                10.5,
            )?
        {
            let _ = model.apply_selected_content();
        }
        if refresh_rect.width() > 0.0
            && ui_button_sized(
                ui,
                text,
                ppp,
                "insp.content_refresh",
                refresh_rect,
                s.inspector_content_refresh,
                true,
                text_color,
                10.5,
            )?
        {
            model.refresh_content(*content_dir);
        }
        y += 30.0;
    } else {
        y = inspector_line(
            ui,
            text,
            ppp,
            s.inspector_asset_none,
            x,
            y,
            right,
            10.5,
            muted,
        )?;
    }
    y = inspector_section(
        ui,
        text,
        ppp,
        &theme,
        s.inspector_project_summary,
        x,
        y,
        right,
    )?;
    let lines = [
        format!(
            "{}: {}",
            s.inspector_project_file,
            model.project_path().display()
        ),
        format!("{}: {}", s.inspector_content, model.content.items.len()),
        format!("{}: {}", s.content_scanned, model.content.scanned_count()),
    ];
    for line in lines {
        y = inspector_line(ui, text, ppp, &line, x, y, right, 10.5, muted)?;
    }
    let content_height = (y - start_y).max(0.0);
    let max_scroll = (content_height + 8.0 - content.height()).max(0.0);
    **inspector_max_scroll = max_scroll;
    if **inspector_scroll > max_scroll {
        **inspector_scroll = max_scroll;
    }
    Ok(())
}

fn draw_diagnostics_inspector_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let theme = ctx.theme.clone();
    let ppp = ctx.ppp;
    let lang = ctx.model.lang;
    let s = lang.s();
    let start_scroll = *ctx.inspector_scroll;
    let start_y = content.min.y + 8.0 - start_scroll.clamp(0.0, f32::MAX);
    let FrameCtx {
        ui,
        text,
        model,
        profiler,
        inspector_scroll,
        inspector_max_scroll,
        ..
    } = ctx;
    let mut y = start_y;
    let x = content.min.x + 10.0;
    let right = content.max.x - 10.0;
    let muted = theme.colors.text_muted;
    y = inspector_section(ui, text, ppp, &theme, s.inspector_diagnostics, x, y, right)?;
    let summary = profiler.summary();
    let latest = profiler.latest();
    let fps = match latest {
        Some(sample) if sample.total_seconds > 0.0 => 1.0 / sample.total_seconds,
        Some(sample) if sample.delta_seconds > 0.0 => 1.0 / sample.delta_seconds,
        _ => 0.0,
    };
    let error_count = model
        .console
        .entries()
        .filter(|entry| entry.level == crate::model::LogLevel::Error)
        .count();
    let warning_count = model
        .console
        .entries()
        .filter(|entry| entry.level == crate::model::LogLevel::Warn)
        .count();
    let frame_ms = latest.map_or(0.0, |sample| sample.total_milliseconds());
    let lines = [
        format!(
            "{}: {} · {}: {} · {}: {}",
            s.console_title,
            model.console.len(),
            s.inspector_diag_errors,
            error_count,
            s.inspector_diag_warnings,
            warning_count
        ),
        if summary.samples > 0 {
            format!(
                "{}: FPS {:.1} · {} {:.2} {} · {} {}",
                s.inspector_diag_profiler,
                fps,
                s.profiler_frame,
                summary.total.average_milliseconds(),
                s.profiler_ms,
                s.profiler_frames,
                summary.samples
            )
        } else {
            format!(
                "{}: {}",
                s.inspector_diag_profiler, s.inspector_diag_no_frames
            )
        },
        format!("{}: {:.2} {}", s.profiler_frame, frame_ms, s.profiler_ms),
        format!("{}: {}", s.inspector_workspace, model.workspace.label(lang)),
        format!(
            "{}: {}",
            s.inspector_project_file,
            model.project_path().display()
        ),
    ];
    for line in lines {
        y = inspector_line(ui, text, ppp, &line, x, y, right, 10.5, muted)?;
    }
    let last_error = model
        .console
        .entries()
        .filter(|entry| entry.level == crate::model::LogLevel::Error)
        .last()
        .map(|entry| format!("{}: {}", s.status_last_error, entry.text));
    if let Some(error) = last_error {
        y += 4.0;
        y = inspector_section(ui, text, ppp, &theme, s.status_last_error, x, y, right)?;
        y = inspector_line(
            ui,
            text,
            ppp,
            &error,
            x,
            y,
            right,
            10.5,
            theme.colors.danger,
        )?;
    }
    let clear_rect = make_rect(x, y + 4.0, (x + 96.0).min(right), y + 26.0, content);
    if clear_rect.width() > 0.0
        && ui_button_sized(
            ui,
            text,
            ppp,
            "diag.clear_console",
            clear_rect,
            s.console_clear,
            true,
            theme.colors.text,
            10.5,
        )?
    {
        model.console.clear();
    }
    y += 34.0;
    let content_height = (y - start_y).max(0.0);
    let max_scroll = (content_height + 8.0 - content.height()).max(0.0);
    **inspector_max_scroll = max_scroll;
    if **inspector_scroll > max_scroll {
        **inspector_scroll = max_scroll;
    }
    Ok(())
}

fn draw_scene_inspector_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let theme = ctx.theme.clone();
    let ppp = ctx.ppp;
    let lang = ctx.model.lang;
    let s = lang.s();
    let start_scroll = *ctx.inspector_scroll;
    let start_y = content.min.y + 8.0 - start_scroll.clamp(0.0, f32::MAX);
    let FrameCtx {
        ui,
        text,
        model,
        inspector_scroll,
        inspector_max_scroll,
        content_dir: _,
        ..
    } = ctx;
    let mut y = start_y;
    let x = content.min.x + 10.0;
    let right = content.max.x - 10.0;
    let muted = theme.colors.text_muted;
    let accent = theme.colors.accent;

    if let Some(index) = model.selected_location_index() {
        let object = model
            .location
            .scene()
            .and_then(|scene| scene.objects.get(index))
            .cloned();
        if let Some(object) = object {
            let title = format!("{}: {}", s.inspector_selection, object.id);
            y = inspector_line(ui, text, ppp, &title, x, y, right, 12.5, accent)?;
            if let Some(transform) = model.location_object_transform(index) {
                y = inspector_object_transform_editor(
                    ui, text, ppp, &theme, lang, model, &transform, x, y, right, content,
                )?;
            }
            y = inspector_section(ui, text, ppp, &theme, s.inspector_summary, x, y, right)?;
            let module = match lang {
                Lang::Ru => object.module.label_ru(),
                Lang::En => object.module.id(),
            };
            let layer = match object.layer {
                threetone::environment_kit::SceneLayer::Ground => s.layer_ground,
                threetone::environment_kit::SceneLayer::Structures => s.layer_structures,
                threetone::environment_kit::SceneLayer::Props => s.layer_props,
                threetone::environment_kit::SceneLayer::Nature => s.layer_nature,
                threetone::environment_kit::SceneLayer::Interactive => s.layer_interactive,
                threetone::environment_kit::SceneLayer::Triggers => s.layer_triggers,
                threetone::environment_kit::SceneLayer::Decor => s.layer_decor,
            };
            let material = object
                .material
                .map_or_else(|| "-".to_string(), |material| material.id().to_string());
            let collider = match &object.collider {
                Some(threetone::environment_kit::KitCollider::Box { .. }) => "box",
                Some(threetone::environment_kit::KitCollider::Sphere { .. }) => "sphere",
                None => "-",
            };
            let hidden = model.outliner_hidden.contains(&object.id);
            let visible = if hidden {
                s.viewport_no
            } else {
                s.viewport_yes
            };
            let anchors = model.object_anchor_count(index);
            let lines = [
                format!("{}: {module}", s.inspector_module),
                format!("{}: {layer}", s.inspector_layer),
                format!("{}: {material}", s.inspector_material),
                format!("{}: {collider}", s.inspector_collider),
                format!("{}: {visible}", s.inspector_visible),
                format!(
                    "{}: {}",
                    s.inspector_anchors,
                    anchors.map_or_else(|| "-".to_string(), |count| count.to_string())
                ),
                format!(
                    "{}: {:.2} · {}: {:.0}",
                    s.location_scale,
                    object.params.scale,
                    s.location_variant,
                    object.params.variant
                ),
                format!(
                    "{}: {:.2} · {}: {:.2} · {}: {}",
                    s.location_moss,
                    object.params.moss,
                    s.location_glow,
                    object.params.glow,
                    s.location_seed,
                    object.params.seed
                ),
            ];
            for line in lines {
                y = inspector_line(ui, text, ppp, &line, x, y, right, 10.5, muted)?;
            }
            y += 6.0;
        }
    } else if let Some(transform) = model.selection_transform() {
        let title = model
            .selection_title(lang)
            .unwrap_or_else(|| s.inspector_selection.to_string());
        y = inspector_line(ui, text, ppp, &title, x, y, right, 12.5, accent)?;
        y = inspector_transform(ui, text, ppp, &theme, lang, &transform, x, y, right)?;
        y = inspector_section(ui, text, ppp, &theme, s.inspector_summary, x, y, right)?;
        let lines = match model.selection {
            SceneSelection::SandboxObject => vec![
                format!("{}: {}", s.inspector_object_type, s.inspector_type_object),
                format!(
                    "{}: {}",
                    s.viewport_mesh,
                    model.viewport.mesh_shape.display_name(lang)
                ),
                format!(
                    "{}: {}",
                    s.viewport_tex,
                    model.viewport.texture_preview.display_name(lang)
                ),
                format!(
                    "{}: {}",
                    s.viewport_visible,
                    if model.viewport.applied.visible {
                        s.viewport_yes
                    } else {
                        s.viewport_no
                    }
                ),
                format!(
                    "{}: {:.2} · {}: {:.2} · {}: {:.3} {}",
                    s.viewport_speed,
                    model.viewport.applied.speed,
                    s.port_brightness,
                    model.viewport.applied.brightness,
                    s.viewport_phase,
                    model.viewport.phase,
                    s.unit_rad
                ),
            ],
            SceneSelection::SandboxCamera => vec![
                format!("{}: {}", s.inspector_object_type, s.inspector_type_camera),
                format!(
                    "{}: yaw {:.0}° · pitch {:.0}° · {:.2}",
                    s.location_scale,
                    model.viewport.yaw.to_degrees(),
                    model.viewport.pitch.to_degrees(),
                    model.viewport.distance
                ),
                format!(
                    "{}: {}",
                    s.location_object,
                    format_vec3(model.viewport.target)
                ),
            ],
            SceneSelection::SandboxLight => vec![
                format!("{}: {}", s.inspector_object_type, s.inspector_type_light),
                format!(
                    "{}: {:.2} · {}: {}",
                    s.viewport_speed,
                    model.viewport.applied.speed,
                    s.viewport_visible,
                    if model.viewport.applied.visible {
                        s.viewport_yes
                    } else {
                        s.viewport_no
                    }
                ),
            ],
            _ => Vec::new(),
        };
        for line in lines {
            y = inspector_line(ui, text, ppp, &line, x, y, right, 10.5, muted)?;
        }
        y += 6.0;
    } else {
        y = inspector_section(
            ui,
            text,
            ppp,
            &theme,
            s.inspector_scene_summary,
            x,
            y,
            right,
        )?;
        y = inspector_line(
            ui,
            text,
            ppp,
            s.inspector_no_selection_hint,
            x,
            y,
            right,
            10.5,
            muted,
        )?;
        y += 4.0;
        y = inspector_section(
            ui,
            text,
            ppp,
            &theme,
            s.inspector_project_summary,
            x,
            y,
            right,
        )?;
        let project_lines = [
            format!(
                "{}: {}",
                s.inspector_project_file,
                model.project_path().display()
            ),
            format!("{}: {}", s.inspector_workspace, model.workspace.label(lang)),
            format!("{}: {}", s.inspector_theme, model.theme.display_name(lang)),
            format!("{}: {}", s.inspector_language, lang.as_str()),
            format!(
                "{}: {} {}/{} · {} {}",
                s.inspector_history,
                s.status_history_undo,
                model.history_undo_depth(),
                model.history().max_entries(),
                s.status_history_redo,
                model.history_redo_depth()
            ),
        ];
        for line in project_lines {
            y = inspector_line(ui, text, ppp, &line, x, y, right, 10.5, muted)?;
        }
        y += 4.0;
        match model.workspace.context() {
            crate::model::WorkspaceContext::Location => {
                y = inspector_section(ui, text, ppp, &theme, s.inspector_scene_data, x, y, right)?;
                if let Some(scene) = model.location.scene() {
                    let lines = [
                        scene.name.clone(),
                        format!(
                            "{}: {} · {}: {} · {}: {} · {}: {}",
                            s.inspector_objects_count,
                            scene.objects.len(),
                            s.inspector_materials_count,
                            scene.materials.len(),
                            s.inspector_lights_count,
                            scene.lights.len(),
                            s.inspector_particles_count,
                            scene.particles.len()
                        ),
                        format!(
                            "{}: {} · {}: {}",
                            s.location_preset,
                            model.location.preset.label_ru(),
                            s.location_seed,
                            model.location.seed
                        ),
                        format!(
                            "{}: {}",
                            s.location_active_tag,
                            if model.location.active {
                                s.viewport_yes
                            } else {
                                s.viewport_no
                            }
                        ),
                    ];
                    for line in lines {
                        y = inspector_line(ui, text, ppp, &line, x, y, right, 10.5, muted)?;
                    }
                } else {
                    y = inspector_line(
                        ui,
                        text,
                        ppp,
                        s.location_no_scene,
                        x,
                        y,
                        right,
                        10.5,
                        theme.colors.danger,
                    )?;
                }
            }
            crate::model::WorkspaceContext::Animation => {
                y = inspector_section(ui, text, ppp, &theme, s.anim_title, x, y, right)?;
                let lines = vec![
                    format!("{}: {}", s.anim_clip, model.animation.clip_name),
                    format!("{}: {:.3}", s.anim_duration, model.animation.duration_s),
                    format!(
                        "{}: {}  {}: {}",
                        s.anim_tracks,
                        model.animation.tracks.len(),
                        s.anim_events,
                        model.animation.events.len()
                    ),
                ];
                for line in lines {
                    y = inspector_line(ui, text, ppp, &line, x, y, right, 10.5, muted)?;
                }
            }
            crate::model::WorkspaceContext::Rigging => {
                y = inspector_section(ui, text, ppp, &theme, s.panel_rigging, x, y, right)?;
                let lines = vec![
                    format!("{}: {}", s.rigging_joints, model.rigging.skeleton.len()),
                    format!(
                        "{}: {} · {}: {}",
                        s.inspector_selected_joint,
                        model
                            .rigging
                            .selected_joint
                            .map_or_else(|| "-".to_string(), |index| format!("#{index}")),
                        s.rigging_vertex,
                        model.rigging.vertex
                    ),
                    format!(
                        "{}: {}",
                        s.inspector_weight_records,
                        model.rigging.preview_count()
                    ),
                    match model.rigging_preview() {
                        Some(preview) => format!(
                            "{}: {} · {}: {} · {}: {} · {}: {:016x}",
                            s.inspector_preview,
                            s.inspector_preview_built,
                            s.rigging_preview_vertices,
                            preview.base_vertices(),
                            s.rigging_preview_triangles,
                            preview.triangle_count(),
                            s.rigging_preview_checksum,
                            preview.checksum()
                        ),
                        None => {
                            format!("{}: {}", s.inspector_preview, s.inspector_preview_not_built)
                        }
                    },
                ];
                for line in lines {
                    y = inspector_line(ui, text, ppp, &line, x, y, right, 10.5, muted)?;
                }
                if let Some(index) = model.rigging.selected_joint {
                    if let Some(joint) = model.rigging.skeleton.joint(index) {
                        y += 4.0;
                        y = inspector_section(
                            ui,
                            text,
                            ppp,
                            &theme,
                            s.inspector_selected_joint_data,
                            x,
                            y,
                            right,
                        )?;
                        let parent = joint.parent.map_or_else(
                            || s.rigging_root.to_string(),
                            |parent| format!("#{parent}"),
                        );
                        let joint_lines = [
                            format!("#{index} {}", joint.name),
                            format!("{}: {parent}", s.inspector_joint_parent),
                            format!(
                                "{}: ({:.2}, {:.2}, {:.2})",
                                s.inspector_joint_rest,
                                joint.rest_translation[0],
                                joint.rest_translation[1],
                                joint.rest_translation[2]
                            ),
                            format!(
                                "{}: {}",
                                s.inspector_joint_limits,
                                if joint.limits_enabled() {
                                    s.rigging_limits_on
                                } else {
                                    s.rigging_limits_off
                                }
                            ),
                            format!(
                                "{}: {}",
                                s.inspector_joint_weighted,
                                model
                                    .rigging_preview()
                                    .map_or(0, crate::rigging::RigPreview::weighted_vertices)
                            ),
                        ];
                        for line in joint_lines {
                            y = inspector_line(ui, text, ppp, &line, x, y, right, 10.5, muted)?;
                        }
                    }
                }
            }
            crate::model::WorkspaceContext::World
            | crate::model::WorkspaceContext::Graph
            | crate::model::WorkspaceContext::Assets
            | crate::model::WorkspaceContext::Diagnostics
            | crate::model::WorkspaceContext::Dcc => {
                y = inspector_section(ui, text, ppp, &theme, s.inspector_scene_data, x, y, right)?;
                let mut lines = vec![
                    format!(
                        "{} {} · {} {} · {} {}",
                        s.viewport_mesh,
                        model.viewport.mesh_shape.display_name(lang),
                        s.viewport_tex,
                        model.viewport.texture_preview.display_name(lang),
                        s.viewport_visible,
                        if model.viewport.applied.visible {
                            s.viewport_yes
                        } else {
                            s.viewport_no
                        }
                    ),
                    format!(
                        "{}: {} · {}: {} · {}: {}",
                        s.inspector_nodes_count,
                        model.graph.node_count(),
                        s.inspector_links_count,
                        model.graph.link_count(),
                        s.inspector_content,
                        model.content.items.len()
                    ),
                ];
                if let Some(scene) = model.location.scene() {
                    lines.push(format!(
                        "{}: {} · {}: {} · {}: {} · {}: {} · {}: {}",
                        s.viewport_scene,
                        scene.name,
                        s.inspector_objects_count,
                        scene.objects.len(),
                        s.inspector_materials_count,
                        scene.materials.len(),
                        s.inspector_lights_count,
                        scene.lights.len(),
                        s.inspector_particles_count,
                        scene.particles.len()
                    ));
                }
                for line in lines {
                    y = inspector_line(ui, text, ppp, &line, x, y, right, 10.5, muted)?;
                }
            }
        }
    }

    let content_height = (y - start_y).max(0.0);
    let max_scroll = (content_height + 8.0 - content.height()).max(0.0);
    **inspector_max_scroll = max_scroll;
    if **inspector_scroll > max_scroll {
        **inspector_scroll = max_scroll;
    }
    Ok(())
}

fn draw_location_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        cursor,
        tooltip,
        ..
    } = ctx;
    let ppp = *ppp;
    let cursor = *cursor;
    let lang = model.lang;
    let s = lang.s();
    let x = content.min.x + 8.0;
    let right = content.max.x - 8.0;
    let mut y = content.min.y + 6.0;
    let accent = theme.colors.accent;
    let text_color = theme.colors.text;
    let muted = theme.colors.text_muted;
    let host_only_enabled = model.session_host_only_allowed();
    let host_only_color = if host_only_enabled {
        text_color
    } else {
        theme.colors.text_disabled
    };
    let button_h = 20.0;

    draw_text(ui, text, ppp, s.location_title, x, y, 12.0, accent)?;
    y += 16.0;

    // Row 1: preview toggle, generate, preset cycle.
    let toggle_label = if model.location.active {
        s.location_toggle_off
    } else {
        s.location_toggle_on
    };
    let toggle_w = (approx_text_width(toggle_label, 12.0) + 18.0).max(96.0);
    let toggle_rect = make_rect(x, y, x + toggle_w, y + button_h, content);
    if ui_button(
        ui,
        text,
        ppp,
        "location.toggle",
        toggle_rect,
        toggle_label,
        true,
        Color::new(180, 225, 255, 255),
    )? {
        model.location_toggle_active();
    }
    let gen_x = x + toggle_w + 6.0;
    let gen_label = s.location_generate;
    let gen_w = (approx_text_width(gen_label, 12.0) + 18.0).max(92.0);
    if gen_x + gen_w < right {
        let rect = make_rect(gen_x, y, gen_x + gen_w, y + button_h, content);
        if ui_button(
            ui,
            text,
            ppp,
            "location.generate",
            rect,
            gen_label,
            host_only_enabled,
            host_only_color,
        )? {
            model.location_generate();
        }
        if !host_only_enabled && rect.contains(cursor) {
            **tooltip = Some((s.session_host_only.to_string(), rect));
        }
    }
    let preset_x = gen_x + gen_w + 6.0;
    let preset_label = format!(
        "{}: {}",
        s.location_preset,
        model.location.preset.label_ru()
    );
    let preset_w = (approx_text_width(&preset_label, 11.0) + 18.0).max(110.0);
    if preset_x + preset_w < right {
        let rect = make_rect(preset_x, y, preset_x + preset_w, y + button_h, content);
        if ui_button(
            ui,
            text,
            ppp,
            "location.preset",
            rect,
            &preset_label,
            host_only_enabled,
            host_only_color,
        )? {
            model.location_cycle_preset();
        }
        if !host_only_enabled && rect.contains(cursor) {
            **tooltip = Some((s.session_host_only.to_string(), rect));
        }
    }
    y += button_h + 4.0;

    // Row 2: save OGON / load OGON, seed controls, object selection.
    let save_w = (approx_text_width(s.location_save, 11.0) + 16.0).max(88.0);
    let save_rect = make_rect(x, y, x + save_w, y + button_h, content);
    if ui_button(
        ui,
        text,
        ppp,
        "location.save",
        save_rect,
        s.location_save,
        true,
        text_color,
    )? {
        model.location_save();
    }
    let load_x = x + save_w + 5.0;
    let load_w = (approx_text_width(s.location_load, 11.0) + 16.0).max(88.0);
    if load_x + load_w < right {
        let rect = make_rect(load_x, y, load_x + load_w, y + button_h, content);
        if ui_button(
            ui,
            text,
            ppp,
            "location.load",
            rect,
            s.location_load,
            true,
            text_color,
        )? {
            model.location_load();
        }
    }
    let prev_x = load_x + load_w + 8.0;
    let seed_label = format!("{} {}", s.location_seed, model.location.seed);
    let seed_w = approx_text_width(&seed_label, 10.0) + 4.0;
    let small = 22.0;
    if prev_x + 44.0 < right {
        let minus_rect = make_rect(prev_x, y, prev_x + small, y + button_h, content);
        if ui_button(
            ui,
            text,
            ppp,
            "location.seed.minus",
            minus_rect,
            "-",
            host_only_enabled,
            host_only_color,
        )? {
            model.location_nudge_seed(-1);
        }
        if !host_only_enabled && minus_rect.contains(cursor) {
            **tooltip = Some((s.session_host_only.to_string(), minus_rect));
        }
        draw_text(
            ui,
            text,
            ppp,
            &seed_label,
            prev_x + small + 3.0,
            y + 5.0,
            10.0,
            muted,
        )?;
        let plus_x = prev_x + small + seed_w + 4.0;
        let plus_rect = make_rect(plus_x, y, plus_x + small, y + button_h, content);
        if ui_button(
            ui,
            text,
            ppp,
            "location.seed.plus",
            plus_rect,
            "+",
            host_only_enabled,
            host_only_color,
        )? {
            model.location_nudge_seed(1);
        }
        if !host_only_enabled && plus_rect.contains(cursor) {
            **tooltip = Some((s.session_host_only.to_string(), plus_rect));
        }
    }
    y += button_h + 4.0;

    // Row 3: selected object navigation, variant nudge and summary.
    let prev_w = (approx_text_width(s.location_prev, 11.0) + 12.0).max(48.0);
    let prev_rect = make_rect(x, y, x + prev_w, y + button_h, content);
    if ui_button(
        ui,
        text,
        ppp,
        "location.obj.prev",
        prev_rect,
        s.location_prev,
        true,
        text_color,
    )? {
        model.location_select_step(-1);
    }
    let next_x = x + prev_w + 3.0;
    let next_w = (approx_text_width(s.location_next, 11.0) + 12.0).max(48.0);
    let next_rect = make_rect(next_x, y, next_x + next_w, y + button_h, content);
    if ui_button(
        ui,
        text,
        ppp,
        "location.obj.next",
        next_rect,
        s.location_next,
        true,
        text_color,
    )? {
        model.location_select_step(1);
    }
    let var_x = next_x + next_w + 6.0;
    let small_rect = make_rect(var_x, y, var_x + 24.0, y + button_h, content);
    if ui_button(
        ui,
        text,
        ppp,
        "location.variant.prev",
        small_rect,
        "<",
        true,
        text_color,
    )? {
        model.location_adjust_selected(LocationParamField::Variant, -1.0);
    }
    let var_x2 = var_x + 27.0;
    let small_rect2 = make_rect(var_x2, y, var_x2 + 24.0, y + button_h, content);
    if ui_button(
        ui,
        text,
        ppp,
        "location.variant.next",
        small_rect2,
        ">",
        true,
        text_color,
    )? {
        model.location_adjust_selected(LocationParamField::Variant, 1.0);
    }
    let summary = match model.location.scene() {
        Some(scene) => format!(
            "{} · {}",
            if model.location.active {
                s.location_active_tag
            } else {
                s.location_inactive_tag
            },
            scene_entity_summary(scene)
        ),
        None => format!(
            "{} {} · {} {} · {}",
            model.location.object_count(),
            s.location_objects,
            0,
            s.location_materials,
            s.location_inactive_tag
        ),
    };
    draw_text(ui, text, ppp, &summary, var_x2 + 30.0, y + 4.0, 10.0, muted)?;
    y += button_h + 4.0;

    let Some(scene) = model.location.scene() else {
        draw_text(
            ui,
            text,
            ppp,
            s.location_no_scene,
            x,
            y,
            11.0,
            theme.colors.danger,
        )?;
        return Ok(());
    };
    let selected = model.location.selected_object().cloned();
    if let Some(object) = selected {
        let index = model.location.selected % scene.objects.len().max(1) + 1;
        let collider_text = match &object.collider {
            Some(threetone::environment_kit::KitCollider::Box { .. }) => "box",
            Some(threetone::environment_kit::KitCollider::Sphere { .. }) => "sphere",
            None => "-",
        };
        let info = format!(
            "{} {index} · {} '{}' · {} {} · {} {} · {} {}",
            s.location_object,
            object.module.id(),
            object.id,
            s.location_layer,
            object.layer.id(),
            s.location_collider,
            collider_text,
            s.location_variant,
            object.params.variant,
        );
        draw_text(ui, text, ppp, &info, x, y, 10.0, text_color)?;
        y += 15.0;

        // Parameter sliders (scale / moss / glow) — compact rows for the dock leaf.
        let params_rows = [
            (
                LocationParamField::Scale,
                s.location_scale,
                object.params.scale,
                0.2_f32,
                4.0_f32,
            ),
            (
                LocationParamField::Moss,
                s.location_moss,
                object.params.moss,
                0.0_f32,
                1.0_f32,
            ),
            (
                LocationParamField::Glow,
                s.location_glow,
                object.params.glow,
                0.0_f32,
                4.0_f32,
            ),
        ];
        for (field, label, current, min, max) in params_rows {
            if y + 15.0 > content.max.y + 2.0 {
                break;
            }
            draw_text(ui, text, ppp, label, x, y + 1.0, 10.0, muted)?;
            let mut value = current;
            let value_label = format!("{value:.2}");
            draw_text(ui, text, ppp, &value_label, x + 112.0, y + 1.0, 10.0, muted)?;
            let slider_rect = make_rect(
                x + 150.0,
                y + 1.0,
                (right - 6.0).max(x + 170.0),
                y + 15.0,
                content,
            );
            let key = format!("location.param.{field:?}");
            if ui_slider(ui, &key, slider_rect, &mut value, min, max, true)? {
                model.location_adjust_selected(field, value);
            }
            y += 16.0;
        }
    }
    if y + 13.0 <= content.max.y + 1.0 {
        let status_color = if model.location.last_ok {
            theme.colors.success
        } else {
            theme.colors.danger
        };
        let _ = draw_text(
            ui,
            text,
            ppp,
            &model.location.last_message,
            x,
            y,
            10.0,
            status_color,
        );
    }
    Ok(())
}

fn layout_rigging_top_buttons(y: f32, content: Rect, lang: Lang) -> ([Rect; 5], f32) {
    let s = lang.s();
    let labels = [
        s.rigging_add_joint,
        s.rigging_add_chain,
        s.rigging_validate,
        s.rigging_synthetic,
        s.rigging_native,
    ];
    let x = content.min.x + 8.0;
    let right = (content.max.x - 8.0).max(x);
    let (flow, next_y) = layout_button_flow(&labels, x, y, right, content, 11.0, 16.0, 66.0, 20.0);
    let mut rects = [content; 5];
    for (slot, rect) in rects.iter_mut().zip(flow) {
        *slot = rect;
    }
    (rects, next_y)
}

#[cfg(test)]
fn rigging_top_button_rects(content: Rect, lang: Lang) -> [Rect; 5] {
    layout_rigging_top_buttons(content.min.y + 22.0, content, lang).0
}

fn draw_slider_row(
    ui: &mut Ui,
    text: &mut TextPainter,
    ppp: f32,
    muted: Color,
    content: Rect,
    x: f32,
    y: f32,
    right: f32,
    key: &str,
    label: &str,
    value_text: &str,
    value: &mut f32,
    min: f32,
    max: f32,
) -> Result<(bool, f32), String> {
    let available = (right - x).max(0.0);
    let label_width = approx_text_width(label, 10.0);
    let value_width = approx_text_width(value_text, 9.0);
    let label_column = label_width.min(120.0);
    let single_row_min = label_column + 6.0 + value_width + 6.0 + 60.0;
    if available >= single_row_min {
        let fitted_label = fit_text_with_ellipsis(label, label_column, 10.0);
        draw_text(ui, text, ppp, &fitted_label, x, y + 1.0, 10.0, muted)?;
        let value_x =
            (x + label_column + 6.0).max(x + approx_text_width(&fitted_label, 10.0) + 6.0);
        draw_text(ui, text, ppp, value_text, value_x, y + 1.0, 9.0, muted)?;
        let slider_left = value_x + value_width + 6.0;
        let slider_right = (right - 4.0).max(slider_left);
        let mut changed = false;
        if slider_right - slider_left >= 8.0 {
            let slider_rect = make_rect(slider_left, y + 1.0, slider_right, y + 15.0, content);
            changed = ui_slider(ui, key, slider_rect, value, min, max, true)?;
        }
        Ok((changed, 17.0))
    } else {
        let label_budget = (available - value_width - 4.0).max(0.0);
        let fitted_label = fit_text_with_ellipsis(label, label_budget, 10.0);
        if !fitted_label.is_empty() {
            draw_text(ui, text, ppp, &fitted_label, x, y + 1.0, 10.0, muted)?;
        }
        if available >= value_width {
            draw_text(
                ui,
                text,
                ppp,
                value_text,
                right - value_width,
                y + 1.0,
                9.0,
                muted,
            )?;
        }
        let mut changed = false;
        if available >= 8.0 {
            let slider_rect = make_rect(x, y + 15.0, right, y + 29.0, content);
            changed = ui_slider(ui, key, slider_rect, value, min, max, true)?;
        }
        Ok((changed, 32.0))
    }
}

fn rigging_joint_depth(skeleton: &crate::rigging::Skeleton, index: usize) -> usize {
    let mut depth = 0usize;
    let mut current = skeleton.joint(index).and_then(|joint| joint.parent);
    while let Some(parent) = current {
        depth = depth.saturating_add(1);
        if depth >= 8 {
            break;
        }
        current = skeleton.joint(parent).and_then(|joint| joint.parent);
    }
    depth
}

fn find_native_rig_asset(dir: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut candidates: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_file())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with("_rigged.native.json"))
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

fn report_rigging_error(model: &mut EditorModel, error: &crate::rigging::RigError) {
    let lang = model.lang;
    let text = lang::msg_rigging_error(lang, &error.to_string());
    model.rigging.last_message = text.clone();
    model.rigging.last_ok = false;
    model.log_error(&text);
    model.status = text;
}

fn report_rigging_text(model: &mut EditorModel, message: &str) {
    let lang = model.lang;
    let text = lang::msg_rigging_preview_error(lang, message);
    model.rigging.last_message = text.clone();
    model.rigging.last_ok = false;
    model.log_error(&text);
    model.status = text;
}

fn draw_rigging_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        content_dir,
        rigging_max_scroll,
        rigging_scroll,
        ..
    } = ctx;
    let ppp = *ppp;
    let lang = model.lang;
    let s = lang.s();
    let x = content.min.x + 8.0;
    let right = (content.max.x - 8.0).max(x);
    let start_y = content.min.y + 6.0 - **rigging_scroll;
    let mut y = start_y;
    let accent = theme.colors.accent;
    let text_color = theme.colors.text;
    let muted = theme.colors.text_muted;
    let button_h = 20.0;

    let title = fit_text_with_ellipsis(s.rigging_title, (right - x).max(0.0), 12.0);
    if !title.is_empty() {
        draw_text(ui, text, ppp, &title, x, y, 12.0, accent)?;
    }
    y += 16.0;

    let (top, top_next_y) = layout_rigging_top_buttons(y, content, lang);
    if ui_button(
        ui,
        text,
        ppp,
        "rigging.add_joint",
        top[0],
        s.rigging_add_joint,
        true,
        text_color,
    )? {
        match model.rigging_add_child_joint() {
            Ok(_) => {
                let notice = model.rigging.last_message.clone();
                model.log_info(&notice);
                model.status = notice;
            }
            Err(error) => report_rigging_error(model, &error),
        }
    }
    if ui_button(
        ui,
        text,
        ppp,
        "rigging.add_chain",
        top[1],
        s.rigging_add_chain,
        true,
        text_color,
    )? {
        if let Err(error) = model.rigging_add_chain_batch() {
            report_rigging_error(model, &error);
        }
    }
    if ui_button(
        ui,
        text,
        ppp,
        "rigging.validate",
        top[2],
        s.rigging_validate,
        true,
        text_color,
    )? {
        let _ = model.rigging_validate();
    }
    if ui_button(
        ui,
        text,
        ppp,
        "rigging.synthetic",
        top[3],
        s.rigging_synthetic,
        true,
        if matches!(&model.rigging.preview_source, RigPreviewSource::Synthetic) {
            accent
        } else {
            text_color
        },
    )? {
        let _ = model.rigging_use_synthetic_preview();
    }
    if ui_button(
        ui,
        text,
        ppp,
        "rigging.native",
        top[4],
        s.rigging_native,
        true,
        if matches!(&model.rigging.preview_source, RigPreviewSource::Native(_)) {
            accent
        } else {
            text_color
        },
    )? {
        match (*content_dir).and_then(find_native_rig_asset) {
            Some(path) => {
                let _ = model.rigging_load_native_preview(&path);
            }
            None => {
                report_rigging_text(
                    model,
                    "native-ассет *_rigged.native.json не найден в папке ресурсов",
                );
            }
        }
    }
    y = top_next_y + 2.0;

    let available = (right - x).max(0.0);
    let preview_button_w = (text_width_est(s.rigging_preview_build, 11.0) + 18.0)
        .max(108.0)
        .min(available);
    let preview_label = match &model.rigging.preview_source {
        RigPreviewSource::Synthetic => {
            format!("{}: {}", s.rigging_preview_source, s.rigging_synthetic)
        }
        RigPreviewSource::Native(path) => format!(
            "{}: {}",
            s.rigging_preview_source,
            path.file_name()
                .and_then(|name| name.to_str())
                .map_or_else(|| path.display().to_string(), str::to_string)
        ),
    };
    let source_max = (available - preview_button_w - 8.0).max(0.0);
    let source_clipped = fit_text_with_ellipsis(&preview_label, source_max, 11.0);
    if !source_clipped.is_empty() {
        draw_text(ui, text, ppp, &source_clipped, x, y + 3.0, 11.0, muted)?;
    }
    let preview_button_rect = make_rect(right - preview_button_w, y, right, y + button_h, content);
    if preview_button_rect.width() > 0.0
        && ui_button(
            ui,
            text,
            ppp,
            "rigging.preview_build",
            preview_button_rect,
            s.rigging_preview_build,
            true,
            text_color,
        )?
    {
        let _ = model.rigging_preview_build();
    }
    y += button_h + 4.0;

    let joint_count = model.rigging.skeleton.len();
    let skeleton_line = fit_text_with_ellipsis(
        &format!(
            "{} · {}: {}",
            s.rigging_skeleton, s.rigging_joints, joint_count
        ),
        (right - x).max(0.0),
        11.0,
    );
    if !skeleton_line.is_empty() {
        draw_text(ui, text, ppp, &skeleton_line, x, y, 11.0, accent)?;
    }
    y += 15.0;

    let max_rows = 4usize;
    let selected_index = model.rigging.selected_joint;
    let first_row = if joint_count <= max_rows {
        0
    } else {
        let center = selected_index.unwrap_or(0);
        center
            .saturating_sub(max_rows / 2)
            .min(joint_count - max_rows)
    };
    let last_row = (first_row + max_rows).min(joint_count);
    for index in first_row..last_row {
        let Some(joint) = model.rigging.skeleton.joint(index) else {
            continue;
        };
        let joint_name = joint.name.clone();
        let row_rect = make_rect(x, y, right, y + 16.0, content);
        let key = format!("rigging.joint.{index}");
        let clicked = ui_button(ui, text, ppp, &key, row_rect, "", true, text_color)?;
        if clicked {
            if let Err(error) = model.rigging_select_joint(Some(index)) {
                report_rigging_error(model, &error);
            }
        }
        if model.rigging.selected_joint == Some(index) {
            fill_rect(ui, ppp, row_rect, accent.with_alpha(52))?;
            outline_rect(ui, ppp, row_rect, 1.0, accent)?;
        }
        let depth = rigging_joint_depth(&model.rigging.skeleton, index);
        let indent = (depth.min(4) as f32) * 10.0;
        let label_budget = (row_rect.width() - 8.0 - indent).max(0.0);
        let label = fit_text_with_ellipsis(&format!("#{index} {joint_name}"), label_budget, 10.0);
        let color = if model.rigging.selected_joint == Some(index) {
            accent
        } else {
            text_color
        };
        if !label.is_empty() {
            let _ = draw_text(
                ui,
                text,
                ppp,
                &label,
                row_rect.min.x + 4.0 + indent,
                row_rect.min.y + 2.0,
                10.0,
                color,
            );
        }
        y += 16.0;
    }
    if joint_count > max_rows {
        let more_label = format!(
            "... {}/{}",
            selected_index.unwrap_or(0).min(joint_count - 1) + 1,
            joint_count
        );
        let more_label = fit_text_with_ellipsis(&more_label, (right - x).max(0.0), 9.0);
        if !more_label.is_empty() {
            draw_text(ui, text, ppp, &more_label, x, y, 9.0, muted)?;
        }
        y += 12.0;
    }
    y += 2.0;

    if let Some(index) = model.rigging.selected_joint {
        if let Some(joint) = model.rigging.skeleton.joint(index).cloned() {
            let parent_label = match joint.parent {
                Some(parent) => format!("#{parent}"),
                None => s.rigging_root.to_string(),
            };
            let limits_label = if joint.limits_enabled() {
                s.rigging_limits_on
            } else {
                s.rigging_limits_off
            };
            let available = (right - x).max(0.0);
            let toggle_w = (approx_text_width(s.rigging_limits_toggle, 10.0) + 14.0).max(66.0);
            let show_toggle = available > toggle_w + 80.0;
            let line_budget = if show_toggle {
                (available - toggle_w - 8.0).max(0.0)
            } else {
                available
            };
            let joint_line = fit_text_with_ellipsis(
                &format!(
                    "{} #{} '{}' · {}: {}",
                    s.rigging_selected_joint, index, joint.name, s.rigging_parent, parent_label
                ),
                line_budget,
                10.0,
            );
            if !joint_line.is_empty() {
                draw_text(ui, text, ppp, &joint_line, x, y, 10.0, text_color)?;
            }
            if show_toggle {
                let toggle_rect = make_rect(right - toggle_w, y - 2.0, right, y + 16.0, content);
                if ui_button(
                    ui,
                    text,
                    ppp,
                    "rigging.limits.toggle",
                    toggle_rect,
                    s.rigging_limits_toggle,
                    true,
                    if joint.limits_enabled() {
                        accent
                    } else {
                        muted
                    },
                )? {
                    match model.rigging_toggle_selected_limits() {
                        Ok(true) => {
                            let notice = model.rigging.last_message.clone();
                            model.log_info(&notice);
                            model.status = notice;
                        }
                        Ok(false) => {}
                        Err(error) => report_rigging_error(model, &error),
                    }
                }
            }
            y += 14.0;
            let rest_label = format!(
                "{}: ({:.2}, {:.2}, {:.2}) · {}: {}",
                s.rigging_rest,
                joint.rest_translation[0],
                joint.rest_translation[1],
                joint.rest_translation[2],
                s.rigging_limits,
                limits_label
            );
            let rest_label = fit_text_with_ellipsis(&rest_label, available, 9.0);
            if !rest_label.is_empty() {
                draw_text(ui, text, ppp, &rest_label, x, y, 9.0, muted)?;
            }
            y += 13.0;
            let bind_label = model
                .rigging_preview()
                .and_then(|preview| preview.skeleton().joint(index))
                .and_then(|joint| joint.bind_world.apply_point([0.0, 0.0, 0.0]).ok())
                .map_or_else(
                    || format!("{}: -", s.rigging_bind),
                    |point| {
                        format!(
                            "{}: ({:.2}, {:.2}, {:.2})",
                            s.rigging_bind, point[0], point[1], point[2]
                        )
                    },
                );
            let bind_label = fit_text_with_ellipsis(&bind_label, available, 9.0);
            if !bind_label.is_empty() {
                draw_text(ui, text, ppp, &bind_label, x, y, 9.0, muted)?;
            }
            y += 15.0;
        }
    } else {
        let no_joint = fit_text_with_ellipsis(s.rigging_no_joint, (right - x).max(0.0), 10.0);
        if !no_joint.is_empty() {
            draw_text(ui, text, ppp, &no_joint, x, y, 10.0, muted)?;
        }
        y += 15.0;
    }

    let weights_line = fit_text_with_ellipsis(
        &format!(
            "{} · {}: {} · {}: {}",
            s.rigging_weights,
            s.rigging_preview_weighted,
            model.rigging.preview_count(),
            s.rigging_weight_records,
            model.rigging.weights.len()
        ),
        (right - x).max(0.0),
        11.0,
    );
    if !weights_line.is_empty() {
        draw_text(ui, text, ppp, &weights_line, x, y, 11.0, accent)?;
    }
    y += 16.0;

    let max_vertices = model
        .rigging_preview()
        .map_or(32usize, |preview| preview.base_vertices().max(1));
    let raw_vertex_label = format!("{}: {}", s.rigging_vertex, model.rigging.vertex);
    let max_suffix = format!("/ {}", max_vertices.saturating_sub(1));
    let max_suffix_w = approx_text_width(&max_suffix, 9.0);
    let available = (right - x).max(0.0);
    let min_controls = 6.0 + 22.0 + 3.0 + 22.0 + 4.0 + max_suffix_w;
    let (prev_rect, next_rect, suffix_pos, nav_next_y) = if available >= min_controls {
        let label_budget = available - min_controls;
        let vertex_label = fit_text_with_ellipsis(&raw_vertex_label, label_budget, 10.0);
        if !vertex_label.is_empty() {
            draw_text(ui, text, ppp, &vertex_label, x, y + 2.0, 10.0, text_color)?;
        }
        let label_w = if vertex_label.is_empty() {
            0.0
        } else {
            approx_text_width(&vertex_label, 10.0) + 6.0
        };
        let prev = make_rect(
            x + label_w,
            y,
            (x + label_w + 22.0).min(right),
            y + 18.0,
            content,
        );
        let next_x = prev.max.x + 3.0;
        let next = make_rect(next_x, y, (next_x + 22.0).min(right), y + 18.0, content);
        let suffix_x = next.max.x + 4.0;
        let suffix_pos = if suffix_x + max_suffix_w <= right + 0.01 {
            Some((suffix_x, y + 2.0))
        } else {
            None
        };
        (prev, next, suffix_pos, y + 20.0)
    } else {
        let labels = [s.rigging_vertex_prev, s.rigging_vertex_next];
        let (rects, next_y) =
            layout_button_flow(&labels, x, y, right, content, 10.0, 8.0, 22.0, 18.0);
        let prev = rects
            .first()
            .copied()
            .unwrap_or_else(|| make_rect(x, y, x, y, content));
        let next = rects
            .get(1)
            .copied()
            .unwrap_or_else(|| make_rect(x, y, x, y, content));
        (prev, next, None, next_y)
    };
    if prev_rect.width() > 0.0
        && ui_button(
            ui,
            text,
            ppp,
            "rigging.vertex.prev",
            prev_rect,
            s.rigging_vertex_prev,
            true,
            text_color,
        )?
    {
        let target = model.rigging.vertex.saturating_sub(1);
        let _ = model.rigging_select_vertex(target);
    }
    if next_rect.width() > 0.0
        && ui_button(
            ui,
            text,
            ppp,
            "rigging.vertex.next",
            next_rect,
            s.rigging_vertex_next,
            true,
            text_color,
        )?
    {
        let target = model
            .rigging
            .vertex
            .saturating_add(1)
            .min(max_vertices.saturating_sub(1));
        let _ = model.rigging_select_vertex(target);
    }
    if let Some((suffix_x, suffix_y)) = suffix_pos {
        draw_text(ui, text, ppp, &max_suffix, suffix_x, suffix_y, 9.0, muted)?;
    }
    y = nav_next_y;

    let mut brush = model.rigging.brush_weight;
    let brush_value_text = format!("{brush:.2}");
    let (brush_changed, brush_used) = draw_slider_row(
        ui,
        text,
        ppp,
        muted,
        content,
        x,
        y,
        right,
        "rigging.brush",
        s.rigging_brush,
        &brush_value_text,
        &mut brush,
        0.01,
        1.0,
    )?;
    if brush_changed {
        model.rigging.brush_weight = brush.clamp(0.01, 1.0);
    }
    y += brush_used;
    let mut paint_strength = model.rigging.paint_strength;
    let paint_value_text = format!("{paint_strength:.2}");
    let (paint_changed, paint_used) = draw_slider_row(
        ui,
        text,
        ppp,
        muted,
        content,
        x,
        y,
        right,
        "rigging.paint_strength",
        s.rigging_paint_strength,
        &paint_value_text,
        &mut paint_strength,
        0.01,
        1.0,
    )?;
    if paint_changed {
        model.rigging.paint_strength = paint_strength.clamp(0.01, 1.0);
    }
    y += paint_used;

    let weight_actions = [
        (s.rigging_assign, "rigging.assign"),
        (s.rigging_paint, "rigging.paint"),
        (s.rigging_normalize, "rigging.normalize"),
        (s.rigging_auto_weights, "rigging.auto_weights"),
        (s.rigging_clear_weights, "rigging.clear_weights"),
    ];
    let action_labels: Vec<&str> = weight_actions.iter().map(|(label, _)| *label).collect();
    let (action_rects, action_next_y) =
        layout_button_flow(&action_labels, x, y, right, content, 11.0, 16.0, 64.0, 20.0);
    for ((label, key), rect) in weight_actions.into_iter().zip(action_rects) {
        if rect.width() <= 0.0 {
            continue;
        }
        let clicked = ui_button(ui, text, ppp, key, rect, label, true, text_color)?;
        if clicked {
            match key {
                "rigging.assign" => match model.rigging.selected_joint {
                    Some(joint) => {
                        let value = model.rigging.brush_weight.clamp(0.01, 1.0);
                        let vertex = model.rigging.vertex;
                        let joint_count = model.rigging.skeleton.len();
                        let result = Weight::new(joint, value, joint_count).and_then(|weight| {
                            model.rigging_assign_weights(vertex, vec![weight], true)
                        });
                        match result {
                            Ok(()) => {
                                let notice = lang::msg_rigging_weights_assigned(lang, vertex);
                                model.rigging.last_message.clone_from(&notice);
                                model.log_info(&notice);
                                model.status = notice;
                            }
                            Err(error) => report_rigging_error(model, &error),
                        }
                    }
                    None => report_rigging_error(
                        model,
                        &crate::rigging::RigError::InvalidValue {
                            context: "selected_joint",
                        },
                    ),
                },
                "rigging.paint" => match model.rigging.selected_joint {
                    Some(joint) => {
                        let amount = model.rigging.paint_strength.clamp(0.01, 1.0);
                        let vertex = model.rigging.vertex;
                        match model.rigging_paint_weight(vertex, joint, amount) {
                            Ok(true) => {
                                let notice = lang::msg_rigging_weights_painted(lang, vertex, joint);
                                model.rigging.last_message.clone_from(&notice);
                                model.log_info(&notice);
                                model.status = notice;
                            }
                            Ok(false) => {}
                            Err(error) => report_rigging_error(model, &error),
                        }
                    }
                    None => report_rigging_error(
                        model,
                        &crate::rigging::RigError::InvalidValue {
                            context: "selected_joint",
                        },
                    ),
                },
                "rigging.normalize" => match model.rigging_normalize_weights() {
                    Ok(changed) => {
                        let notice = lang::msg_rigging_normalized(lang, changed);
                        model.log_info(&notice);
                        model.status = notice;
                    }
                    Err(error) => report_rigging_error(model, &error),
                },
                "rigging.auto_weights" => {
                    if let Err(error) = model.rigging_auto_weights_batch() {
                        report_rigging_error(model, &error);
                    }
                }
                "rigging.clear_weights" => {
                    let vertex = model.rigging.vertex;
                    match model.rigging_clear_vertex_weights(vertex) {
                        Ok(true) => {
                            let notice = lang::msg_rigging_weights_cleared(lang, vertex);
                            model.rigging.last_message.clone_from(&notice);
                            model.log_info(&notice);
                            model.status = notice;
                        }
                        Ok(false) => {}
                        Err(error) => report_rigging_error(model, &error),
                    }
                }
                _ => {}
            }
        }
    }
    y = action_next_y;

    let mut max_influences = model.rigging.max_influences as f32;
    let max_influences_text = format!("{}", model.rigging.max_influences);
    let (max_influences_changed, max_influences_used) = draw_slider_row(
        ui,
        text,
        ppp,
        muted,
        content,
        x,
        y,
        right,
        "rigging.max_influences",
        s.rigging_max_influences,
        &max_influences_text,
        &mut max_influences,
        1.0,
        MAX_INFLUENCES as f32,
    )?;
    if max_influences_changed {
        let limit = max_influences.round().clamp(1.0, MAX_INFLUENCES as f32) as usize;
        if limit != model.rigging.max_influences {
            if let Err(error) = model.rigging_set_max_influences(limit) {
                report_rigging_error(model, &error);
            }
        }
    }
    y += max_influences_used;

    let history_labels = [s.rigging_undo, s.rigging_redo];
    let (history_rects, history_next_y) = layout_button_flow(
        &history_labels,
        x,
        y,
        right,
        content,
        11.0,
        16.0,
        78.0,
        20.0,
    );
    if let Some(undo_rect) = history_rects.first().copied() {
        if undo_rect.width() > 0.0
            && ui_button(
                ui,
                text,
                ppp,
                "rigging.undo",
                undo_rect,
                s.rigging_undo,
                model.history_can_undo(),
                text_color,
            )?
        {
            let _ = model.undo();
        }
    }
    if let Some(redo_rect) = history_rects.get(1).copied() {
        if redo_rect.width() > 0.0
            && ui_button(
                ui,
                text,
                ppp,
                "rigging.redo",
                redo_rect,
                s.rigging_redo,
                model.history_can_redo(),
                text_color,
            )?
        {
            let _ = model.redo();
        }
    }
    y = history_next_y;
    let batch_state = if model.history_batch_depth() > 0 {
        s.rigging_batch_active
    } else {
        s.rigging_batch_idle
    };
    let next_label = model
        .next_undo_label()
        .or_else(|| model.next_redo_label())
        .map_or_else(String::new, |label| format!(" · {label}"));
    let history_line = fit_text_with_ellipsis(
        &format!(
            "{} {} · {}{}",
            s.rigging_batch_idle,
            model.history_batch_depth(),
            batch_state,
            next_label
        ),
        (right - x).max(0.0),
        9.0,
    );
    if !history_line.is_empty() {
        draw_text(ui, text, ppp, &history_line, x, y, 9.0, muted)?;
        y += 13.0;
    }

    if model.history_batch_depth() == 0 {
        let labels = [s.rigging_batch_start];
        let (rects, next_y) =
            layout_button_flow(&labels, x, y, right, content, 11.0, 16.0, 120.0, 20.0);
        if let Some(start_rect) = rects.first().copied() {
            if start_rect.width() > 0.0
                && ui_button(
                    ui,
                    text,
                    ppp,
                    "rigging.batch.start",
                    start_rect,
                    s.rigging_batch_start,
                    true,
                    text_color,
                )?
            {
                let _ = model.begin_history_batch(s.rigging_batch_label);
            }
        }
        y = next_y;
    } else {
        let labels = [s.rigging_batch_end, s.rigging_batch_cancel];
        let keys = ["rigging.batch.end", "rigging.batch.cancel"];
        let (rects, next_y) =
            layout_button_flow(&labels, x, y, right, content, 11.0, 16.0, 120.0, 20.0);
        for (index, label) in labels.iter().enumerate() {
            let Some(rect) = rects.get(index).copied() else {
                continue;
            };
            let Some(key) = keys.get(index).copied() else {
                continue;
            };
            if rect.width() <= 0.0 {
                continue;
            }
            if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
                if index == 0 {
                    let _ = model.end_history_batch();
                } else {
                    let _ = model.cancel_history_batch();
                }
            }
        }
        y = next_y;
    }

    let preview_line = match model.rigging_preview() {
        Some(preview) => format!(
            "{} [{}]: {}: {} · {}: {} · {}: {} · {}: #{} · {}: {:.3} · {}: {:016x}",
            s.rigging_preview,
            preview.mode_label(),
            s.rigging_preview_vertices,
            preview.base_vertices(),
            s.rigging_preview_triangles,
            preview.triangle_count(),
            s.rigging_preview_weighted,
            preview.weighted_vertices(),
            s.rigging_pose_joint,
            preview.pose_joint(),
            s.rigging_preview_displacement,
            preview.max_displacement(),
            s.rigging_preview_checksum,
            preview.checksum(),
        ),
        None => format!("{}: {}", s.rigging_preview, s.rigging_preview_disabled),
    };
    let preview_line = fit_text_with_ellipsis(&preview_line, (right - x).max(0.0), 9.0);
    if !preview_line.is_empty() {
        draw_text(ui, text, ppp, &preview_line, x, y, 9.0, muted)?;
    }
    y += 14.0;

    let status_color = if model.rigging.last_ok {
        theme.colors.success
    } else {
        theme.colors.danger
    };
    let status_message = model.rigging.last_message.clone();
    y = draw_wrapped(
        ui,
        text,
        ppp,
        &status_message,
        x,
        y,
        (right - x).max(40.0),
        10.0,
        status_color,
    )?;

    // -- Ragdoll preview (T-325d) -----------------------------------------
    y += 6.0;
    let rag_title = fit_text_with_ellipsis(s.ragdoll_title, (right - x).max(0.0), 11.0);
    if !rag_title.is_empty() {
        draw_text(ui, text, ppp, &rag_title, x, y, 11.0, accent)?;
    }
    y += 16.0;

    let rag_actions = [
        (s.ragdoll_start, "rigging.ragdoll.start"),
        (s.ragdoll_reset, "rigging.ragdoll.reset"),
        (
            if model.rigging.ragdoll.playing {
                s.ragdoll_pause
            } else {
                s.ragdoll_play
            },
            "rigging.ragdoll.play",
        ),
        (s.ragdoll_step, "rigging.ragdoll.step"),
    ];
    let rag_labels: Vec<&str> = rag_actions.iter().map(|(label, _)| *label).collect();
    let (rag_rects, rag_next_y) =
        layout_button_flow(&rag_labels, x, y, right, content, 10.0, 14.0, 52.0, 20.0);
    for ((label, key), rect) in rag_actions.into_iter().zip(rag_rects) {
        if rect.width() <= 0.0 {
            continue;
        }
        let active = match key {
            "rigging.ragdoll.play" => model.rigging.ragdoll.playing,
            _ => false,
        };
        let color = if active { accent } else { text_color };
        if ui_button(ui, text, ppp, key, rect, label, true, color)? {
            match key {
                "rigging.ragdoll.start" => model.rigging_ragdoll_start(),
                "rigging.ragdoll.reset" => model.rigging_ragdoll_reset(),
                "rigging.ragdoll.play" => model.rigging_ragdoll_toggle_play(),
                "rigging.ragdoll.step" => model.rigging_ragdoll_step(),
                _ => {}
            }
        }
    }
    y = rag_next_y + 2.0;

    let impulse_actions = [
        (
            s.ragdoll_impulse_xp,
            "rigging.ragdoll.impulse_xp",
            [
                crate::rigging::RagdollPreviewState::DEFAULT_IMPULSE,
                0.0,
                0.0,
            ],
        ),
        (
            s.ragdoll_impulse_xn,
            "rigging.ragdoll.impulse_xn",
            [
                -crate::rigging::RagdollPreviewState::DEFAULT_IMPULSE,
                0.0,
                0.0,
            ],
        ),
        (
            s.ragdoll_impulse_yp,
            "rigging.ragdoll.impulse_yp",
            [
                0.0,
                crate::rigging::RagdollPreviewState::DEFAULT_IMPULSE,
                0.0,
            ],
        ),
        (
            s.ragdoll_impulse_yn,
            "rigging.ragdoll.impulse_yn",
            [
                0.0,
                -crate::rigging::RagdollPreviewState::DEFAULT_IMPULSE,
                0.0,
            ],
        ),
        (s.ragdoll_save, "rigging.ragdoll.save", [0.0, 0.0, 0.0]),
        (s.ragdoll_load, "rigging.ragdoll.load", [0.0, 0.0, 0.0]),
    ];
    let impulse_labels: Vec<&str> = impulse_actions.iter().map(|(label, _, _)| *label).collect();
    let (impulse_rects, impulse_next_y) = layout_button_flow(
        &impulse_labels,
        x,
        y,
        right,
        content,
        10.0,
        14.0,
        44.0,
        20.0,
    );
    for ((label, key, impulse), rect) in impulse_actions.into_iter().zip(impulse_rects) {
        if rect.width() <= 0.0 {
            continue;
        }
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "rigging.ragdoll.save" => model.rigging_ragdoll_save(),
                "rigging.ragdoll.load" => model.rigging_ragdoll_load(),
                _ => model.rigging_ragdoll_impulse(impulse),
            }
        }
    }
    y = impulse_next_y + 2.0;

    let selected_joint = model
        .rigging
        .ragdoll
        .resolved_selected_joint()
        .map_or_else(|| "-".to_owned(), |v| v.to_string());
    let status = format!(
        "{}: {} | {}: {} | {}: {} | {}: {} | {}: {} | {:.3}s",
        s.ragdoll_status,
        if model.rigging.ragdoll.ragdoll.is_some() {
            s.ragdoll_active
        } else {
            s.ragdoll_inactive
        },
        s.ragdoll_bodies,
        model.rigging.ragdoll.last_body_count,
        s.ragdoll_joints,
        model
            .rigging
            .ragdoll
            .ragdoll
            .as_ref()
            .map_or(0, threetone::ragdoll::Ragdoll::len),
        s.ragdoll_steps,
        model.rigging.ragdoll.step_count,
        s.ragdoll_joint,
        selected_joint,
        model.rigging.ragdoll.sim_time_s,
    );
    let status_line = fit_text_with_ellipsis(&status, (right - x).max(0.0), 9.0);
    if !status_line.is_empty() {
        draw_text(ui, text, ppp, &status_line, x, y, 9.0, muted)?;
    }
    y += 13.0;

    if !model.rigging.ragdoll.last_message.is_empty() {
        let msg_color = if model.rigging.ragdoll.last_ok {
            theme.colors.success
        } else {
            theme.colors.danger
        };
        let msg = fit_text_with_ellipsis(
            &model.rigging.ragdoll.last_message,
            (right - x).max(0.0),
            9.0,
        );
        if !msg.is_empty() {
            draw_text(ui, text, ppp, &msg, x, y, 9.0, msg_color)?;
        }
        y += 13.0;
    }

    // Preview box
    let preview_h = 140.0_f32.min((content.max.y - y - 8.0).max(60.0));
    let preview_rect = make_rect(x, y, right, y + preview_h, content);
    if preview_rect.width() > 20.0 && preview_rect.height() > 20.0 {
        fill_rect(
            ui,
            ppp,
            preview_rect,
            theme.colors.background.with_alpha(180),
        )?;
        outline_rect(ui, ppp, preview_rect, 1.0, muted)?;
        let points = model.rigging.ragdoll.preview_points();
        if points.is_empty() {
            let hint = fit_text_with_ellipsis(
                s.ragdoll_no_state,
                (preview_rect.width() - 8.0).max(0.0),
                10.0,
            );
            if !hint.is_empty() {
                let _ = draw_text(
                    ui,
                    text,
                    ppp,
                    &hint,
                    preview_rect.min.x + 4.0,
                    preview_rect.min.y + 4.0,
                    10.0,
                    muted,
                );
            }
        } else {
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for (_, p) in &points {
                if p[0].is_finite() && p[1].is_finite() {
                    min_x = min_x.min(p[0]);
                    max_x = max_x.max(p[0]);
                    min_y = min_y.min(p[1]);
                    max_y = max_y.max(p[1]);
                }
            }
            if !min_x.is_finite() {
                min_x = -1.0;
                max_x = 1.0;
                min_y = -1.0;
                max_y = 1.0;
            }
            let span_x = (max_x - min_x).abs().max(0.5);
            let span_y = (max_y - min_y).abs().max(0.5);
            let pad = 10.0;
            let inner_w = (preview_rect.width() - pad * 2.0).max(1.0);
            let inner_h = (preview_rect.height() - pad * 2.0).max(1.0);
            let scale = (inner_w / span_x).min(inner_h / span_y);
            let cx = preview_rect.min.x + preview_rect.width() * 0.5;
            let cy = preview_rect.min.y + preview_rect.height() * 0.5;
            let center_x = (min_x + max_x) * 0.5;
            let center_y = (min_y + max_y) * 0.5;
            let map_pt = |p: [f32; 3]| -> (f32, f32) {
                let px = cx + (p[0] - center_x) * scale;
                let py = cy - (p[1] - center_y) * scale;
                (
                    px.clamp(preview_rect.min.x + 2.0, preview_rect.max.x - 2.0),
                    py.clamp(preview_rect.min.y + 2.0, preview_rect.max.y - 2.0),
                )
            };

            let joint_positions: std::collections::BTreeMap<usize, [f32; 3]> =
                points.iter().copied().collect();
            for (joint_index, pos) in &points {
                let parent = if *joint_index < model.rigging.skeleton.len() {
                    model
                        .rigging
                        .skeleton
                        .joint(*joint_index)
                        .and_then(|j| j.parent)
                } else if *joint_index > 0 {
                    Some(*joint_index - 1)
                } else {
                    None
                };
                if let Some(parent_index) = parent {
                    if let Some(parent_pos) = joint_positions.get(&parent_index) {
                        let (ax, ay) = map_pt(*parent_pos);
                        let (bx, by) = map_pt(*pos);
                        let _ = draw_line_segment(
                            ui,
                            ppp,
                            Vec2::new(ax, ay),
                            Vec2::new(bx, by),
                            1.5,
                            accent,
                        );
                    }
                }
            }
            let selected = model.rigging.ragdoll.resolved_selected_joint();
            for (joint_index, pos) in &points {
                let (px, py) = map_pt(*pos);
                let is_selected = selected == Some(*joint_index);
                let color = if is_selected {
                    theme.colors.warning
                } else {
                    theme.colors.success
                };
                let r = if is_selected { 4.0 } else { 3.0 };
                let dot = make_rect(px - r, py - r, px + r, py + r, preview_rect);
                if dot.width() > 0.0 && dot.height() > 0.0 {
                    let _ = fill_rect(ui, ppp, dot, color);
                }
            }
        }
    }
    y += preview_h + 4.0;

    let content_height = (y - start_y).max(0.0);
    let max_scroll = (content_height + 8.0 - content.height()).max(0.0);
    **rigging_max_scroll = max_scroll;
    if **rigging_scroll > max_scroll {
        **rigging_scroll = max_scroll;
    }
    Ok(())
}

fn draw_console_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        console_max_scroll,
        ..
    } = ctx;
    let ppp = *ppp;
    let lang = model.lang;
    let s = lang.s();
    let header_height = 30.0;
    let title = format!(
        "{} — {} {} ({})",
        s.console_title,
        model.console.len(),
        s.console_entries,
        CONSOLE_CAPACITY
    );
    draw_text(
        ui,
        text,
        ppp,
        &title,
        content.min.x + 8.0,
        content.min.y + 8.0,
        12.0,
        theme.colors.text,
    )?;
    let clear_rect = make_rect(
        content.max.x - 8.0 - 78.0,
        content.min.y + 4.0,
        content.max.x - 8.0,
        content.min.y + 26.0,
        content,
    );
    if ui_button(
        ui,
        text,
        ppp,
        "console.clear",
        clear_rect,
        s.console_clear,
        true,
        theme.colors.text,
    )? {
        model.console.clear();
    }
    let list = make_rect(
        content.min.x + 6.0,
        content.min.y + header_height,
        content.max.x - 8.0,
        content.max.y - 6.0,
        content,
    );
    fill_rect(
        ui,
        ppp,
        make_rect(
            list.min.x,
            content.min.y + header_height - 6.0,
            content.max.x - 6.0,
            content.min.y + header_height - 5.0,
            content,
        ),
        theme.colors.border,
    )?;
    let line_height = 15.0;
    let visible = ((list.height() / line_height).floor() as usize).max(1);
    let len = model.console.len();
    let max_scroll = len.saturating_sub(visible);
    **console_max_scroll = max_scroll;
    model.console.clamp_scroll(max_scroll);
    let scroll = model.console.scroll.min(len);
    let end = len - scroll;
    let start = end.saturating_sub(visible);
    for (row, index) in (start..end).enumerate() {
        if let Some(entry) = model.console.get(index) {
            let color = match entry.level {
                crate::model::LogLevel::Info => theme.colors.text,
                crate::model::LogLevel::Warn => theme.colors.warning,
                crate::model::LogLevel::Error => theme.colors.danger,
            };
            let line = format!(
                "{:7.2}s {} {}",
                entry.time,
                entry.level.tag(lang),
                entry.text
            );
            draw_text(
                ui,
                text,
                ppp,
                &line,
                list.min.x + 2.0,
                list.min.y + row as f32 * line_height + 1.0,
                11.0,
                color,
            )?;
        }
    }
    if max_scroll > 0 {
        let track = make_rect(
            content.max.x - 6.0,
            list.min.y,
            content.max.x - 3.0,
            list.max.y,
            content,
        );
        fill_rect(ui, ppp, track, theme.colors.background)?;
        let fraction = visible as f32 / (len.max(1) as f32);
        let thumb_h = (track.height() * fraction).max(12.0).min(track.height());
        let position = if max_scroll == 0 {
            0.0
        } else {
            (len - visible - scroll) as f32 / max_scroll as f32
        };
        let thumb_y = track.min.y + (track.height() - thumb_h) * position.clamp(0.0, 1.0);
        let thumb = make_rect(track.min.x, thumb_y, track.max.x, thumb_y + thumb_h, track);
        fill_rect(ui, ppp, thumb, theme.colors.accent)?;
    }
    Ok(())
}

fn draw_content_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    if ctx.model.workspace == crate::model::Workspace::Assets {
        return draw_asset_manifest_panel(ctx, content);
    }
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        content_max_scroll,
        content_dir,
        ..
    } = ctx;
    let ppp = *ppp;
    let lang = model.lang;
    let s = lang.s();
    let refresh_rect = make_rect(
        content.min.x + 8.0,
        content.min.y + 5.0,
        content.min.x + 86.0,
        content.min.y + 27.0,
        content,
    );
    let apply_rect = make_rect(
        content.min.x + 92.0,
        content.min.y + 5.0,
        content.min.x + 188.0,
        content.min.y + 27.0,
        content,
    );
    if ui_button(
        ui,
        text,
        ppp,
        "content.refresh",
        refresh_rect,
        s.content_refresh,
        true,
        theme.colors.text,
    )? {
        model.refresh_content(*content_dir);
    }
    if ui_button(
        ui,
        text,
        ppp,
        "content.apply",
        apply_rect,
        s.content_apply,
        true,
        theme.colors.text,
    )? {
        let _ = model.apply_selected_content();
    }
    let info = format!(
        "{} {} · {} {}",
        model.content.items.len(),
        s.content_items,
        model.content.scanned_count(),
        s.content_scanned
    );
    draw_text(
        ui,
        text,
        ppp,
        &info,
        content.min.x + 198.0,
        content.min.y + 9.0,
        11.0,
        theme.colors.text_muted,
    )?;
    let list = make_rect(
        content.min.x + 6.0,
        content.min.y + 34.0,
        content.max.x - 8.0,
        content.max.y - 6.0,
        content,
    );
    let row_height = 20.0;
    let visible = ((list.height() / row_height).floor() as usize).max(1);
    let max_scroll = model.content.items.len().saturating_sub(visible);
    **content_max_scroll = max_scroll;
    if model.content.scroll > max_scroll {
        model.content.scroll = max_scroll;
    }
    let start = model.content.scroll.min(model.content.items.len());
    let end = (start + visible).min(model.content.items.len());
    for index in start..end {
        let row = index - start;
        let row_rect = make_rect(
            list.min.x,
            list.min.y + row as f32 * row_height,
            list.max.x,
            list.min.y + (row as f32 + 1.0) * row_height - 1.0,
            list,
        );
        let key = format!("content.row.{index}");
        let clicked = ui_button(ui, text, ppp, &key, row_rect, "", true, theme.colors.text)?;
        let selected = model.content.selected == Some(index);
        if selected {
            fill_rect(ui, ppp, row_rect, theme.colors.accent.with_alpha(56))?;
            outline_rect(ui, ppp, row_rect, 1.0, theme.colors.accent)?;
        }
        if clicked && model.content.selected != Some(index) {
            model.select_content(Some(index));
        }
        if let Some(item) = model.content.items.get(index) {
            let color = match item.kind {
                ContentKind::Folder | ContentKind::File => theme.colors.text_muted,
                _ => theme.colors.text,
            };
            let label = format!("[{}] {}", item.kind.label(lang), item.name);
            draw_text(
                ui,
                text,
                ppp,
                &label,
                row_rect.min.x + 6.0,
                row_rect.min.y + 3.0,
                11.0,
                color,
            )?;
            if item.builtin.is_none() && item.kind != ContentKind::Folder {
                let size = item
                    .size_bytes
                    .map_or_else(String::new, |bytes| human_bytes(lang, bytes));
                let width = approx_text_width(&size, 10.0);
                if row_rect.width() > width + 220.0 {
                    draw_text(
                        ui,
                        text,
                        ppp,
                        &size,
                        row_rect.max.x - width - 6.0,
                        row_rect.min.y + 4.0,
                        10.0,
                        theme.colors.text_muted,
                    )?;
                }
            }
        }
    }
    if max_scroll > 0 {
        let track = make_rect(
            content.max.x - 6.0,
            list.min.y,
            content.max.x - 3.0,
            list.max.y,
            content,
        );
        fill_rect(ui, ppp, track, theme.colors.background)?;
        let fraction = (visible as f32 / model.content.items.len().max(1) as f32).clamp(0.05, 1.0);
        let thumb_h = (track.height() * fraction).max(14.0).min(track.height());
        let position = if max_scroll == 0 {
            0.0
        } else {
            model.content.scroll as f32 / max_scroll as f32
        };
        let thumb_y = track.min.y + (track.height() - thumb_h) * position.clamp(0.0, 1.0);
        let thumb = make_rect(track.min.x, thumb_y, track.max.x, thumb_y + thumb_h, track);
        fill_rect(ui, ppp, thumb, theme.colors.accent)?;
    }
    Ok(())
}

fn draw_localization_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        ..
    } = ctx;
    let ppp = *ppp;
    let clip =
        threetone::ui_core::ClipRect::from_logical(content, ppp).map_err(|e| e.to_string())?;
    ui.draw_list_mut()
        .push_clip(clip)
        .map_err(|e| e.to_string())?;

    let result = (|| -> Result<(), String> {
        let lang = model.lang;
        let strings = lang.s();
        let left = content.min.x + 8.0;
        let right = content.max.x - 8.0;
        let mut cursor_y = content.min.y + 6.0;
        let accent = theme.colors.accent;
        let text_color = theme.colors.text;
        let muted = theme.colors.text_muted;
        let err_color = Color::new(255, 120, 120, 255);
        let ok_color = Color::new(140, 220, 140, 255);
        let button_h = 20.0;

        draw_text(
            ui,
            text,
            ppp,
            strings.panel_localization,
            left,
            cursor_y,
            12.0,
            accent,
        )?;
        cursor_y += 18.0;

        let mut bx = left;
        let actions: [(&str, &str); 5] = [
            ("loc.export", strings.loc_export),
            ("loc.pseudo_toggle", strings.loc_pseudo),
            ("loc.width_minus", "-"),
            ("loc.width_plus", "+"),
            ("loc.filter_clear", strings.console_clear),
        ];
        for (id, label) in actions {
            let w = (approx_text_width(label, 10.5) + 14.0).max(28.0);
            if bx + w > right {
                bx = left;
                cursor_y += button_h + 4.0;
            }
            let rect = make_rect(
                bx,
                cursor_y,
                (bx + w).min(right),
                cursor_y + button_h,
                content,
            );
            if rect.width() > 0.0 && ui_button(ui, text, ppp, id, rect, label, true, text_color)? {
                match id {
                    "loc.export" => {
                        let project_dir = model.project_dir.clone();
                        let _ = model
                            .localization
                            .export_catalog(Some(project_dir.as_path()));
                    }
                    "loc.pseudo_toggle" => {
                        model.localization.toggle_pseudo_mode();
                    }
                    "loc.width_minus" => {
                        model.localization.step_width_limit(-1);
                    }
                    "loc.width_plus" => {
                        model.localization.step_width_limit(1);
                    }
                    "loc.filter_clear" => {
                        model.localization.clear_filter();
                    }
                    _ => {}
                }
            }
            bx += w + 6.0;
        }
        cursor_y += button_h + 6.0;

        let filter_label = format!(
            "{}: {}",
            strings.loc_filter,
            if model.localization.filter().is_empty() {
                strings.loc_search_hint
            } else {
                model.localization.filter()
            }
        );
        draw_text(ui, text, ppp, &filter_label, left, cursor_y, 10.0, muted)?;
        let use_search_label = strings.tb_search;
        let usw = (approx_text_width(use_search_label, 10.0) + 14.0).max(52.0);
        let use_rect = make_rect(right - usw, cursor_y - 2.0, right, cursor_y + 18.0, content);
        if use_rect.width() > 0.0
            && ui_button(
                ui,
                text,
                ppp,
                "loc.filter_from_search",
                use_rect,
                use_search_label,
                true,
                text_color,
            )?
        {
            let q = model.global_search.clone();
            model.localization.set_filter(&q);
        }
        cursor_y += 20.0;

        let summary = model.localization.summary();
        let summary_line = format!(
            "{}: {}   {}: {}   {}: {}   {}: {}",
            strings.loc_total,
            summary.total,
            strings.loc_overflow,
            summary.overflow_count,
            strings.loc_empty,
            summary.empty_count,
            strings.loc_same,
            summary.same_ru_en_count
        );
        draw_text(
            ui,
            text,
            ppp,
            &summary_line,
            left,
            cursor_y,
            10.0,
            text_color,
        )?;
        cursor_y += 16.0;
        let width_line = format!(
            "{}: {} {}",
            strings.loc_width_limit,
            model.localization.width_limit(),
            strings.loc_units
        );
        draw_text(ui, text, ppp, &width_line, left, cursor_y, 10.0, muted)?;
        if let Some(key) = summary.longest_key {
            let longest = format!(
                "{}: {} (RU {} / EN {})",
                strings.loc_longest, key, summary.longest_ru_units, summary.longest_en_units
            );
            draw_text(ui, text, ppp, &longest, left + 180.0, cursor_y, 10.0, muted)?;
        }
        cursor_y += 18.0;

        if let Some(entry) = model.localization.selected_entry() {
            let selected_line = format!("{}: {}", strings.loc_selected, entry.key);
            draw_text(ui, text, ppp, &selected_line, left, cursor_y, 10.5, accent)?;
            cursor_y += 16.0;
            let ru_units = threetone::locale::display_units(entry.ru);
            let en_units = threetone::locale::display_units(entry.en);
            let ru_ok =
                threetone::locale::fits_ui_width(entry.ru, model.localization.width_limit());
            let en_ok =
                threetone::locale::fits_ui_width(entry.en, model.localization.width_limit());
            let ru_line = format!("RU ({} {}): {}", ru_units, strings.loc_units, entry.ru);
            let en_line = format!("EN ({} {}): {}", en_units, strings.loc_units, entry.en);
            draw_text(
                ui,
                text,
                ppp,
                &ru_line,
                left,
                cursor_y,
                10.0,
                if ru_ok { text_color } else { err_color },
            )?;
            cursor_y += 14.0;
            draw_text(
                ui,
                text,
                ppp,
                &en_line,
                left,
                cursor_y,
                10.0,
                if en_ok { text_color } else { err_color },
            )?;
            cursor_y += 16.0;
            if let Some((pru, pen)) = model.localization.selected_pseudo_preview() {
                draw_text(
                    ui,
                    text,
                    ppp,
                    &format!("{} (RU): {}", strings.loc_preview, pru),
                    left,
                    cursor_y,
                    9.5,
                    muted,
                )?;
                cursor_y += 13.0;
                draw_text(
                    ui,
                    text,
                    ppp,
                    &format!("{} (EN): {}", strings.loc_preview, pen),
                    left,
                    cursor_y,
                    9.5,
                    muted,
                )?;
                cursor_y += 15.0;
            }
        } else {
            draw_text(
                ui,
                text,
                ppp,
                strings.loc_no_selection,
                left,
                cursor_y,
                10.0,
                muted,
            )?;
            cursor_y += 16.0;
        }

        if let Some(err) = model.localization.last_error() {
            draw_text(ui, text, ppp, err, left, cursor_y, 9.5, err_color)?;
            cursor_y += 14.0;
        } else if !model.localization.status().is_empty() {
            draw_text(
                ui,
                text,
                ppp,
                model.localization.status(),
                left,
                cursor_y,
                9.5,
                ok_color,
            )?;
            cursor_y += 14.0;
        }
        if let Some(path) = model.localization.last_export_path() {
            let p = format!("{}: {}", strings.loc_catalog_path, path.display());
            draw_text(ui, text, ppp, &p, left, cursor_y, 9.0, muted)?;
            cursor_y += 13.0;
        }

        let header = format!("{} | RU | EN | {}", strings.loc_key, strings.loc_units);
        draw_text(ui, text, ppp, &header, left, cursor_y, 9.5, muted)?;
        cursor_y += 14.0;

        let filtered = model.localization.filtered_indices();
        let row_h = 16.0;
        let max_y = content.max.y - 8.0;
        let mut shown = 0usize;
        for index in filtered {
            if cursor_y + row_h > max_y {
                break;
            }
            if let Some(entry) = model.localization.entries().get(index).copied() {
                let selected = model.localization.selected() == index;
                let ru_units = threetone::locale::display_units(entry.ru);
                let en_units = threetone::locale::display_units(entry.en);
                let overflow =
                    !threetone::locale::fits_ui_width(entry.ru, model.localization.width_limit())
                        || !threetone::locale::fits_ui_width(
                            entry.en,
                            model.localization.width_limit(),
                        );
                let color = if selected {
                    accent
                } else if overflow {
                    err_color
                } else {
                    text_color
                };
                let ru_short = threetone::locale::truncate_with_ellipsis(entry.ru, 18);
                let en_short = threetone::locale::truncate_with_ellipsis(entry.en, 18);
                let line = format!(
                    "{} | {} | {} | {}/{}",
                    entry.key, ru_short, en_short, ru_units, en_units
                );
                let row_rect =
                    make_rect(left, cursor_y - 1.0, right, cursor_y + row_h - 2.0, content);
                let row_id = format!("loc.row.{}", entry.key);
                if row_rect.width() > 0.0
                    && ui_button(ui, text, ppp, &row_id, row_rect, &line, true, color)?
                {
                    model.localization.select_index(index);
                }
                cursor_y += row_h;
                shown += 1;
                if shown >= crate::localization_ui::MAX_VISIBLE_ROWS {
                    break;
                }
            }
        }
        Ok(())
    })();

    let _ = ui.draw_list_mut().pop_clip();
    result?;
    Ok(())
}
fn draw_playtest_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        ..
    } = ctx;
    let ppp = *ppp;
    let clip =
        threetone::ui_core::ClipRect::from_logical(content, ppp).map_err(|e| e.to_string())?;
    ui.draw_list_mut()
        .push_clip(clip)
        .map_err(|e| e.to_string())?;

    let result = (|| -> Result<(), String> {
        let lang = model.lang;
        let strings = lang.s();
        let left = content.min.x + 8.0;
        let right = content.max.x - 8.0;
        let mut cursor_y = content.min.y + 6.0;
        let accent = theme.colors.accent;
        let text_color = theme.colors.text;
        let muted = theme.colors.text_muted;
        let err_color = Color::new(255, 120, 120, 255);
        let ok_color = Color::new(140, 220, 140, 255);
        let warn_color = Color::new(255, 210, 120, 255);
        let button_h = 20.0;

        let playing = model.playtest.is_playing();
        let paused = model.playtest.is_paused();
        let has_session = model.playtest.has_session();
        let mode_label = if playing {
            strings.playtest_playing
        } else if paused {
            strings.playtest_paused
        } else {
            strings.playtest_stopped
        };
        let mode_color = if playing {
            ok_color
        } else if paused {
            warn_color
        } else {
            muted
        };
        draw_text(
            ui,
            text,
            ppp,
            strings.playtest_title,
            left,
            cursor_y,
            12.0,
            accent,
        )?;
        let mode_w = approx_text_width(mode_label, 11.0) + 14.0;
        let mode_rect = make_rect(
            (right - mode_w).max(left),
            cursor_y - 2.0,
            right,
            cursor_y + 16.0,
            content,
        );
        fill_rect(ui, ppp, mode_rect, Color::new(40, 44, 52, 255))?;
        outline_rect(ui, ppp, mode_rect, 1.0, mode_color)?;
        draw_text(
            ui,
            text,
            ppp,
            mode_label,
            mode_rect.min.x + 6.0,
            cursor_y,
            10.0,
            mode_color,
        )?;
        cursor_y += 20.0;

        // Scene buttons
        draw_text(
            ui,
            text,
            ppp,
            strings.playtest_scene,
            left,
            cursor_y,
            10.0,
            muted,
        )?;
        cursor_y += 14.0;
        let mut bx = left;
        let scene_actions: [(&str, &str); 3] = [
            ("playtest.demo", strings.playtest_demo_scene),
            ("playtest.scene_load", strings.playtest_load_scene),
            ("playtest.scene_save", strings.playtest_save_scene),
        ];
        for (id, label) in scene_actions {
            let w = (approx_text_width(label, 10.0) + 14.0).max(28.0);
            if bx + w > right {
                bx = left;
                cursor_y += button_h + 4.0;
            }
            let rect = make_rect(
                bx,
                cursor_y,
                (bx + w).min(right),
                cursor_y + button_h,
                content,
            );
            if rect.width() > 0.0 && ui_button(ui, text, ppp, id, rect, label, true, text_color)? {
                let project_dir = model.project_dir.clone();
                match id {
                    "playtest.demo" => model.playtest.create_demo_scene(),
                    "playtest.scene_load" => model.playtest.load_scene_from_project(&project_dir),
                    "playtest.scene_save" => model.playtest.save_scene_to_project(&project_dir),
                    _ => {}
                }
            }
            bx += w + 6.0;
        }
        cursor_y += button_h + 6.0;

        // Session buttons
        draw_text(
            ui,
            text,
            ppp,
            strings.playtest_session,
            left,
            cursor_y,
            10.0,
            muted,
        )?;
        cursor_y += 14.0;
        let mut bx = left;
        let play_label = if playing {
            strings.playtest_pause
        } else {
            strings.playtest_play
        };
        let session_actions: [(&str, &str); 5] = [
            ("playtest.play_pause", play_label),
            ("playtest.stop", strings.playtest_stop),
            ("playtest.step", strings.playtest_step),
            ("playtest.reset", strings.playtest_reset),
            ("playtest.dt", strings.playtest_dt),
        ];
        for (id, label) in session_actions {
            let label_text = if id == "playtest.dt" {
                format!("{} {:.3}", strings.playtest_dt, model.playtest.fixed_dt())
            } else {
                label.to_string()
            };
            let w = (approx_text_width(&label_text, 10.0) + 14.0).max(28.0);
            if bx + w > right {
                bx = left;
                cursor_y += button_h + 4.0;
            }
            let rect = make_rect(
                bx,
                cursor_y,
                (bx + w).min(right),
                cursor_y + button_h,
                content,
            );
            if rect.width() > 0.0
                && ui_button(ui, text, ppp, id, rect, &label_text, true, text_color)?
            {
                match id {
                    "playtest.play_pause" => model.playtest.toggle_pause(),
                    "playtest.stop" => model.playtest.stop(),
                    "playtest.step" => model.playtest.step_once(),
                    "playtest.reset" => model.playtest.reset(),
                    "playtest.dt" => model.playtest.cycle_fixed_dt(),
                    _ => {}
                }
            }
            bx += w + 6.0;
        }
        cursor_y += button_h + 6.0;

        // Save/load state
        let mut bx = left;
        let state_actions: [(&str, &str); 2] = [
            ("playtest.state_save", strings.playtest_save_state),
            ("playtest.state_load", strings.playtest_load_state),
        ];
        for (id, label) in state_actions {
            let w = (approx_text_width(label, 10.0) + 14.0).max(28.0);
            if bx + w > right {
                bx = left;
                cursor_y += button_h + 4.0;
            }
            let rect = make_rect(
                bx,
                cursor_y,
                (bx + w).min(right),
                cursor_y + button_h,
                content,
            );
            let enabled = if id == "playtest.state_save" {
                has_session
            } else {
                true
            };
            if rect.width() > 0.0
                && ui_button(
                    ui,
                    text,
                    ppp,
                    id,
                    rect,
                    label,
                    enabled,
                    if enabled { text_color } else { muted },
                )?
            {
                let project_dir = model.project_dir.clone();
                match id {
                    "playtest.state_save" => model.playtest.save_state_to_project(&project_dir),
                    "playtest.state_load" => model.playtest.load_state_from_project(&project_dir),
                    _ => {}
                }
            }
            bx += w + 6.0;
        }
        cursor_y += button_h + 8.0;

        // Status / counters
        let (elapsed, steps, seed) = if let Some(runner) = model.playtest.runner() {
            (runner.elapsed_seconds(), runner.step_count(), runner.seed())
        } else {
            (0.0, 0, 0)
        };
        let obj_count = model.playtest.scene().len();
        let counters = format!(
            "{}: {:.3}s | {}: {} | {}: {} | {}: {}",
            strings.playtest_time,
            elapsed,
            strings.playtest_steps,
            steps,
            strings.playtest_objects,
            obj_count,
            strings.playtest_seed,
            seed
        );
        draw_text(ui, text, ppp, &counters, left, cursor_y, 10.0, text_color)?;
        cursor_y += 14.0;

        if let Some(selected) = model.playtest.selected_object_info() {
            let info = format!(
                "{}: #{} {} | {}: ({:.2}, {:.2}) | {}: ({:.2}, {:.2})",
                strings.playtest_selected,
                selected.id,
                selected.name,
                strings.playtest_position,
                selected.position[0],
                selected.position[1],
                strings.playtest_velocity,
                selected.velocity[0],
                selected.velocity[1]
            );
            draw_text(ui, text, ppp, &info, left, cursor_y, 10.0, muted)?;
            cursor_y += 14.0;
        }

        draw_text(
            ui,
            text,
            ppp,
            strings.playtest_hint,
            left,
            cursor_y,
            9.5,
            muted,
        )?;
        cursor_y += 16.0;

        // Object list (compact)
        let rows = model.playtest.object_rows();
        let list_h = 72.0_f32.min((rows.len().max(1) as f32) * 16.0).max(32.0);
        let list_rect = make_rect(
            left,
            cursor_y,
            right.min(left + 520.0),
            (cursor_y + list_h).min(content.max.y - 120.0),
            content,
        );
        fill_rect(ui, ppp, list_rect, Color::new(28, 30, 36, 255))?;
        outline_rect(ui, ppp, list_rect, 1.0, Color::new(70, 76, 88, 255))?;
        let mut ry = list_rect.min.y + 2.0;
        for (index, row) in rows.iter().enumerate().take(8) {
            let selected = index == model.playtest.selected_object();
            let row_rect = make_rect(
                list_rect.min.x + 2.0,
                ry,
                list_rect.max.x - 2.0,
                (ry + 14.0).min(list_rect.max.y - 2.0),
                list_rect,
            );
            if row_rect.height() <= 0.0 {
                break;
            }
            if selected {
                fill_rect(ui, ppp, row_rect, Color::new(55, 70, 95, 255))?;
            }
            let line = format!(
                "#{} {}  ({:.1},{:.1}) v=({:.2},{:.2}){}",
                row.id,
                row.name,
                row.position[0],
                row.position[1],
                row.velocity[0],
                row.velocity[1],
                if row.active { "" } else { " [off]" }
            );
            if ui_button(
                ui,
                text,
                ppp,
                &format!("playtest.obj.{index}"),
                row_rect,
                &line,
                true,
                if selected { ok_color } else { text_color },
            )? {
                model.playtest.select_object(index);
            }
            ry += 16.0;
            if ry > list_rect.max.y - 2.0 {
                break;
            }
        }
        cursor_y = list_rect.max.y + 8.0;

        // 2D preview
        let preview_top = cursor_y;
        let preview_rect = make_rect(
            left,
            preview_top,
            right,
            (content.max.y - 34.0).max(preview_top + 40.0),
            content,
        );
        if preview_rect.height() > 30.0 && preview_rect.width() > 40.0 {
            fill_rect(ui, ppp, preview_rect, Color::new(18, 20, 24, 255))?;
            outline_rect(ui, ppp, preview_rect, 1.0, Color::new(80, 88, 100, 255))?;
            draw_playtest_preview(
                ui,
                text,
                ppp,
                preview_rect,
                &model.playtest,
                text_color,
                muted,
                accent,
                ok_color,
            )?;
        }

        // Status / error
        let status_y = content.max.y - 20.0;
        if let Some(err) = model.playtest.last_error() {
            draw_text(
                ui,
                text,
                ppp,
                &format!("{}: {}", strings.playtest_status, err),
                left,
                status_y,
                10.0,
                err_color,
            )?;
        } else {
            let status = if model.playtest.status().is_empty() {
                strings.status_ready
            } else {
                model.playtest.status()
            };
            draw_text(
                ui,
                text,
                ppp,
                &format!("{}: {}", strings.playtest_status, status),
                left,
                status_y,
                10.0,
                muted,
            )?;
        }

        Ok(())
    })();
    let _ = ui.draw_list_mut().pop_clip();
    result
}

fn draw_playtest_preview(
    ui: &mut Ui,
    text: &mut TextPainter,
    ppp: f32,
    rect: Rect,
    state: &crate::playtest_ui::PlaytestUiState,
    text_color: Color,
    muted: Color,
    accent: Color,
    ok_color: Color,
) -> Result<(), String> {
    let rows = state.object_rows();
    if rows.is_empty() {
        draw_text(
            ui,
            text,
            ppp,
            "No objects",
            rect.min.x + 8.0,
            rect.min.y + 8.0,
            10.0,
            muted,
        )?;
        return Ok(());
    }
    // Compute bounds.
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for row in &rows {
        min_x = min_x.min(row.position[0]);
        min_y = min_y.min(row.position[1]);
        max_x = max_x.max(row.position[0]);
        max_y = max_y.max(row.position[1]);
    }
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        draw_text(
            ui,
            text,
            ppp,
            "Invalid scene bounds",
            rect.min.x + 8.0,
            rect.min.y + 8.0,
            10.0,
            muted,
        )?;
        return Ok(());
    }
    let pad_world = 1.0_f32;
    min_x -= pad_world;
    min_y -= pad_world;
    max_x += pad_world;
    max_y += pad_world;
    let span_x = (max_x - min_x).abs().max(1.0);
    let span_y = (max_y - min_y).abs().max(1.0);
    let inner = make_rect(
        rect.min.x + 8.0,
        rect.min.y + 8.0,
        rect.max.x - 8.0,
        rect.max.y - 8.0,
        rect,
    );
    let sx = inner.width() / span_x;
    let sy = inner.height() / span_y;
    let scale = sx.min(sy);
    let origin_x = inner.min.x + (inner.width() - span_x * scale) * 0.5;
    let origin_y = inner.min.y + (inner.height() - span_y * scale) * 0.5;
    let map = |x: f32, y: f32| -> (f32, f32) {
        let px = origin_x + (x - min_x) * scale;
        let py = origin_y + (y - min_y) * scale;
        (px, py)
    };

    // axes cross at (0,0) if visible
    let (zx, zy) = map(0.0, 0.0);
    if zx >= inner.min.x && zx <= inner.max.x {
        let axis = make_rect(
            zx,
            inner.min.y,
            (zx + 1.0).min(inner.max.x),
            inner.max.y,
            inner,
        );
        fill_rect(ui, ppp, axis, Color::new(50, 55, 62, 255))?;
    }
    if zy >= inner.min.y && zy <= inner.max.y {
        let axis = make_rect(
            inner.min.x,
            zy,
            inner.max.x,
            (zy + 1.0).min(inner.max.y),
            inner,
        );
        fill_rect(ui, ppp, axis, Color::new(50, 55, 62, 255))?;
    }

    for (index, row) in rows.iter().enumerate() {
        let (px, py) = map(row.position[0], row.position[1]);
        let selected = index == state.selected_object();
        let color = if selected { ok_color } else { accent };
        let size = if selected { 6.0 } else { 4.0 };
        let dot = make_rect(px - size, py - size, px + size, py + size, inner);
        fill_rect(ui, ppp, dot, color)?;
        // velocity arrow (simple line approximation using small rects)
        let vx = row.velocity[0];
        let vy = row.velocity[1];
        if vx.is_finite() && vy.is_finite() && (vx.abs() > 0.0001 || vy.abs() > 0.0001) {
            let (tx, ty) = map(row.position[0] + vx * 0.25, row.position[1] + vy * 0.25);
            draw_line_rect(
                ui,
                ppp,
                inner,
                px,
                py,
                tx,
                ty,
                if selected {
                    ok_color
                } else {
                    Color::new(120, 160, 220, 255)
                },
            )?;
        }
        let label = row.name.clone();
        let lx = (px + 8.0).min(inner.max.x - 20.0);
        let ly = (py - 12.0).max(inner.min.y);
        draw_text(
            ui,
            text,
            ppp,
            &label,
            lx,
            ly,
            9.0,
            if selected { text_color } else { muted },
        )?;
    }
    Ok(())
}

fn draw_line_rect(
    ui: &mut Ui,
    ppp: f32,
    clip: Rect,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: Color,
) -> Result<(), String> {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let steps = ((dx.abs().max(dy.abs()) / 2.0).ceil() as i32).clamp(1, 64);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = x0 + dx * t;
        let y = y0 + dy * t;
        let r = make_rect(x - 1.0, y - 1.0, x + 1.0, y + 1.0, clip);
        if r.width() > 0.0 && r.height() > 0.0 {
            fill_rect(ui, ppp, r, color)?;
        }
    }
    Ok(())
}
fn draw_replay_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        ..
    } = ctx;
    let ppp = *ppp;
    let clip =
        threetone::ui_core::ClipRect::from_logical(content, ppp).map_err(|e| e.to_string())?;
    ui.draw_list_mut()
        .push_clip(clip)
        .map_err(|e| e.to_string())?;

    let result = (|| -> Result<(), String> {
        let lang = model.lang;
        let strings = lang.s();
        let left = content.min.x + 8.0;
        let right = content.max.x - 8.0;
        let mut cursor_y = content.min.y + 6.0;
        let accent = theme.colors.accent;
        let text_color = theme.colors.text;
        let muted = theme.colors.text_muted;
        let err_color = Color::new(255, 120, 120, 255);
        let ok_color = Color::new(140, 220, 140, 255);
        let button_h = 20.0;

        draw_text(
            ui,
            text,
            ppp,
            strings.replay_title,
            left,
            cursor_y,
            12.0,
            accent,
        )?;
        cursor_y += 18.0;

        let mut bx = left;
        let play_label = if model.replay.is_playing() {
            strings.replay_pause
        } else {
            strings.replay_play
        };
        let diff_mode_label = match model.replay.diff_mode() {
            crate::replay_ui::DiffMode::Exact => strings.replay_diff_mode.to_string() + ": Exact",
            crate::replay_ui::DiffMode::Tolerance => strings.replay_diff_mode.to_string() + ": Tol",
        };
        let actions: Vec<(&str, String)> = vec![
            ("replay.load", strings.replay_load.to_string()),
            ("replay.reload", strings.replay_reload.to_string()),
            ("replay.verify", strings.replay_verify.to_string()),
            ("replay.play", play_label.to_string()),
            ("replay.step", strings.replay_step.to_string()),
            ("replay.reset", strings.replay_reset.to_string()),
            ("replay.export", strings.replay_export.to_string()),
            ("replay.diff_mode", diff_mode_label),
        ];
        for (id, label) in &actions {
            let w = (approx_text_width(label, 10.5) + 14.0).max(28.0);
            if bx + w > right {
                bx = left;
                cursor_y += button_h + 4.0;
            }
            let rect = make_rect(
                bx,
                cursor_y,
                (bx + w).min(right),
                cursor_y + button_h,
                content,
            );
            if rect.width() > 0.0 && ui_button(ui, text, ppp, id, rect, label, true, text_color)? {
                let project_dir = model.project_dir.clone();
                match *id {
                    "replay.load" => model.replay.load_from_project(Some(project_dir.as_path())),
                    "replay.reload" => model
                        .replay
                        .reload_from_project(Some(project_dir.as_path())),
                    "replay.verify" => model.replay.verify(),
                    "replay.play" => model.replay.toggle_play(),
                    "replay.step" => model.replay.step_playback(),
                    "replay.reset" => model.replay.reset_playback(),
                    "replay.export" => {
                        let _ = model.replay.export_report(Some(project_dir.as_path()));
                    }
                    "replay.diff_mode" => model.replay.toggle_diff_mode(),
                    _ => {}
                }
            }
            bx += w + 6.0;
        }
        cursor_y += button_h + 6.0;

        if let Some(primary) = model.replay.primary() {
            let meta = primary.recording.metadata();
            let window = meta.window_size.map_or_else(
                || strings.replay_none.to_string(),
                |s| format!("{}x{}", s.width, s.height),
            );
            let line1 = format!(
                "{}: v{}  frames={}  inputs={}  dur={:.3}s  hash={:016x}",
                strings.replay_primary,
                primary.recording.version(),
                primary.recording.len(),
                primary.recording.total_inputs(),
                primary.recording.total_duration_seconds(),
                primary.recording.determinism_hash()
            );
            draw_text(ui, text, ppp, &line1, left, cursor_y, 9.5, text_color)?;
            cursor_y += 13.0;
            let line2 = format!(
                "title='{}'  window={}  verify={}",
                if meta.title.is_empty() {
                    strings.replay_none
                } else {
                    &meta.title
                },
                window,
                if primary.verify_ok { "OK" } else { "ERR" }
            );
            let line2_color = if primary.verify_ok {
                ok_color
            } else {
                err_color
            };
            draw_text(ui, text, ppp, &line2, left, cursor_y, 9.5, line2_color)?;
            cursor_y += 13.0;
        } else {
            draw_text(
                ui,
                text,
                ppp,
                strings.replay_no_recording,
                left,
                cursor_y,
                10.0,
                muted,
            )?;
            cursor_y += 14.0;
        }

        if let Some(secondary) = model.replay.secondary() {
            let line = format!(
                "{}: {}  frames={}  hash={:016x}  verify={}",
                strings.replay_secondary,
                secondary.path.display(),
                secondary.recording.len(),
                secondary.recording.determinism_hash(),
                if secondary.verify_ok { "OK" } else { "ERR" }
            );
            draw_text(ui, text, ppp, &line, left, cursor_y, 9.0, muted)?;
            cursor_y += 13.0;
        } else {
            let line = format!("{}: {}", strings.replay_secondary, strings.replay_none);
            draw_text(ui, text, ppp, &line, left, cursor_y, 9.0, muted)?;
            cursor_y += 13.0;
        }

        if let Some(err) = model.replay.last_error() {
            draw_text(ui, text, ppp, err, left, cursor_y, 9.5, err_color)?;
            cursor_y += 13.0;
        } else if !model.replay.status().is_empty() {
            draw_text(
                ui,
                text,
                ppp,
                model.replay.status(),
                left,
                cursor_y,
                9.5,
                ok_color,
            )?;
            cursor_y += 13.0;
        }

        // Playback/selection controls
        let mut bx = left;
        let nav: [(&str, &str); 4] = [
            ("replay.prev", "<"),
            ("replay.next", ">"),
            ("replay.seek", "Seek"),
            (
                "replay.play_toggle2",
                if model.replay.is_playing() {
                    "Pause"
                } else {
                    "Play"
                },
            ),
        ];
        for (id, label) in nav {
            let w = (approx_text_width(label, 10.0) + 12.0).max(28.0);
            let rect = make_rect(
                bx,
                cursor_y,
                (bx + w).min(right),
                cursor_y + button_h,
                content,
            );
            if rect.width() > 0.0 && ui_button(ui, text, ppp, id, rect, label, true, text_color)? {
                match id {
                    "replay.prev" => model.replay.select_prev_frame(),
                    "replay.next" => model.replay.select_next_frame(),
                    "replay.seek" => model.replay.seek_to_selected(),
                    "replay.play_toggle2" => model.replay.toggle_play(),
                    _ => {}
                }
            }
            bx += w + 6.0;
        }
        let pos = if let Some(rep) = model.replay.replayer() {
            format!(
                "pos={}/{}  elapsed={:.3}s  progress={:.1}%  {}",
                rep.position(),
                rep.len(),
                rep.elapsed_seconds(),
                rep.progress() * 100.0,
                if rep.is_finished() {
                    "finished"
                } else {
                    "active"
                }
            )
        } else {
            "pos=0/0".to_string()
        };
        draw_text(ui, text, ppp, &pos, bx + 8.0, cursor_y + 3.0, 9.0, muted)?;
        cursor_y += button_h + 6.0;

        // Split remaining area into frames list (left) and details/diff (right)
        let mid = left + ((right - left) * 0.55).max(120.0);

        draw_text(
            ui,
            text,
            ppp,
            strings.replay_frames,
            left,
            cursor_y,
            9.5,
            accent,
        )?;
        cursor_y += 14.0;
        let frame_rows = model.replay.frame_rows();
        let selected = model.replay.selected_frame();
        let mut row_y = cursor_y;
        let row_h = 14.0;
        // Reserve space for diff section at the bottom.
        let list_end = (content.min.y + 6.0 + (content.max.y - content.min.y - 12.0) * 0.68)
            .min(content.max.y - 80.0)
            .max(cursor_y + row_h);
        let mut shown = 0usize;
        for row in &frame_rows {
            if row_y + row_h > list_end {
                break;
            }
            let is_sel = row.index == selected;
            let color = if is_sel { accent } else { text_color };
            let line = format!(
                "#{:>3} dt={:.3} in={} {}",
                row.index, row.dt_seconds, row.input_count, row.preview
            );
            let row_rect = make_rect(
                left,
                row_y - 1.0,
                (mid - 8.0).max(left + 20.0),
                row_y + row_h - 1.0,
                content,
            );
            let row_id = format!("replay.frame.{}", row.index);
            if row_rect.width() > 0.0
                && ui_button(ui, text, ppp, &row_id, row_rect, &line, true, color)?
            {
                model.replay.select_frame(row.index);
            }
            row_y += row_h;
            shown += 1;
            if shown >= crate::replay_ui::MAX_VISIBLE_FRAME_ROWS {
                break;
            }
        }
        if frame_rows.is_empty() {
            draw_text(
                ui,
                text,
                ppp,
                strings.replay_no_selection,
                left,
                row_y,
                9.0,
                muted,
            )?;
        }

        // Frame details on right
        draw_text(
            ui,
            text,
            ppp,
            strings.replay_details,
            mid,
            content.min.y
                + 6.0
                + 18.0
                + button_h
                + 6.0
                + 13.0
                + 13.0
                + 13.0
                + 13.0
                + button_h
                + 6.0,
            9.5,
            accent,
        )?;
        let mut detail_y = content.min.y
            + 6.0
            + 18.0
            + button_h
            + 6.0
            + 13.0
            + 13.0
            + 13.0
            + 13.0
            + button_h
            + 6.0
            + 14.0;
        for line in model
            .replay
            .selected_frame_detail_lines()
            .into_iter()
            .take(10)
        {
            if detail_y + 12.0 > list_end {
                break;
            }
            draw_text(ui, text, ppp, &line, mid, detail_y, 9.0, text_color)?;
            detail_y += 12.0;
        }

        // Diff section
        let diff_y = list_end + 6.0;
        draw_text(
            ui,
            text,
            ppp,
            strings.replay_diff,
            left,
            diff_y,
            9.5,
            accent,
        )?;
        let mut dy = diff_y + 14.0;
        let diff_lines = model.replay.diff_detail_lines();
        for line in diff_lines.iter().take(8) {
            if dy + 12.0 > content.max.y - 4.0 {
                break;
            }
            let color = if line.contains("mismatch")
                || line.contains("error")
                || line.contains("missing")
            {
                err_color
            } else if line.contains("identical") {
                ok_color
            } else {
                muted
            };
            draw_text(ui, text, ppp, line, left, dy, 9.0, color)?;
            dy += 12.0;
        }

        // scroll hint
        let hint = "Wheel/??????: ????? ?????; Reload/Load ????? ????? ??????.";
        let _ = draw_text(ui, text, ppp, hint, left, content.max.y - 14.0, 8.5, muted);

        Ok(())
    })();

    let _ = ui.draw_list_mut().pop_clip();
    result?;
    Ok(())
}

fn draw_materials_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let lang = ctx.model.lang;
    let s = lang.s();
    let theme = ctx.theme.clone();
    let ppp = ctx.ppp;

    let mut x = content.min.x + 8.0;
    let y = content.min.y + 5.0;
    let btn_h = 22.0;
    let gap = 6.0;
    let buttons: [(&str, &str); 7] = [
        ("materials.new", s.materials_new),
        ("materials.save", s.materials_save),
        ("materials.load", s.materials_load),
        ("materials.delete", s.materials_delete),
        ("materials.duplicate", s.materials_duplicate),
        ("materials.validate", s.materials_validate),
        ("materials.refresh", s.assets_refresh),
    ];
    for (id, label) in buttons {
        let w = (approx_text_width(label, 10.5) + 16.0).max(58.0);
        let rect = make_rect(x, y, (x + w).min(content.max.x - 8.0), y + btn_h, content);
        if rect.width() > 0.0
            && ui_button(
                ctx.ui,
                ctx.text,
                ppp,
                id,
                rect,
                label,
                true,
                theme.colors.text,
            )?
        {
            match id {
                "materials.new" => crate::materials_ui::materials_new(ctx.model),
                "materials.save" => crate::materials_ui::materials_save(ctx.model),
                "materials.load" => crate::materials_ui::materials_load(ctx.model),
                "materials.delete" => crate::materials_ui::materials_delete(ctx.model),
                "materials.duplicate" => crate::materials_ui::materials_duplicate(ctx.model),
                "materials.validate" => crate::materials_ui::materials_validate(ctx.model),
                "materials.refresh" => crate::materials_ui::materials_refresh_files(ctx.model),
                _ => {}
            }
        }
        x += w + gap;
        if x > content.max.x - 80.0 {
            x = content.min.x + 8.0;
        }
    }

    let top = y + btn_h + 10.0;
    let left_w = ((content.width() * 0.28).clamp(180.0, 320.0)).min(content.width() - 120.0);
    let list_rect = make_rect(
        content.min.x + 8.0,
        top,
        content.min.x + 8.0 + left_w,
        content.max.y - 8.0,
        content,
    );
    let right_rect = make_rect(
        list_rect.max.x + 8.0,
        top,
        content.max.x - 8.0,
        content.max.y - 8.0,
        content,
    );
    fill_rect(ctx.ui, ppp, list_rect, Color::new(18, 21, 27, 255))?;
    fill_rect(ctx.ui, ppp, right_rect, Color::new(18, 21, 27, 255))?;

    // Materials list
    draw_text(
        ctx.ui,
        ctx.text,
        ppp,
        s.materials_title,
        list_rect.min.x + 8.0,
        list_rect.min.y + 6.0,
        12.0,
        theme.colors.accent,
    )?;
    let mut row_y = list_rect.min.y + 26.0;
    let row_h = 20.0;
    let mats_len = ctx.model.materials.materials.len();
    let selected = ctx.model.materials.selected;
    for i in 0..mats_len {
        if row_y + row_h > list_rect.max.y - 120.0 {
            break;
        }
        let row = make_rect(
            list_rect.min.x + 4.0,
            row_y,
            list_rect.max.x - 4.0,
            row_y + row_h,
            list_rect,
        );
        let is_sel = selected == Some(i);
        let bg = if is_sel {
            Color::new(52, 62, 82, 255)
        } else {
            Color::new(28, 32, 40, 255)
        };
        fill_rect(ctx.ui, ppp, row, bg)?;
        let (name, dirty) = {
            let Some(mat) = ctx.model.materials.materials.get(i) else {
                continue;
            };
            let mut n = mat.desc.name().to_owned();
            if mat.dirty {
                n.push('*');
            }
            (n, mat.dirty)
        };
        if ui_button(
            ctx.ui,
            ctx.text,
            ppp,
            &format!("materials.sel.{i}"),
            row,
            &name,
            true,
            if dirty {
                theme.colors.warning
            } else {
                theme.colors.text
            },
        )? {
            ctx.model.materials.select(i);
        }
        row_y += row_h + 2.0;
    }

    // Files list
    let files_top = (list_rect.max.y - 112.0).max(list_rect.min.y + 70.0);
    draw_text(
        ctx.ui,
        ctx.text,
        ppp,
        s.materials_files,
        list_rect.min.x + 8.0,
        files_top,
        11.0,
        theme.colors.text_muted,
    )?;
    let mut fy = files_top + 16.0;
    let files_len = ctx.model.materials.files.len();
    let selected_file = ctx.model.materials.selected_file;
    for i in 0..files_len {
        if fy + 18.0 > list_rect.max.y - 4.0 {
            break;
        }
        let row = make_rect(
            list_rect.min.x + 4.0,
            fy,
            list_rect.max.x - 4.0,
            fy + 18.0,
            list_rect,
        );
        let is_sel = selected_file == Some(i);
        let bg = if is_sel {
            Color::new(46, 56, 74, 255)
        } else {
            Color::new(24, 28, 36, 255)
        };
        fill_rect(ctx.ui, ppp, row, bg)?;
        let label = ctx
            .model
            .materials
            .files
            .get(i)
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("<invalid>")
            .to_owned();
        if ui_button(
            ctx.ui,
            ctx.text,
            ppp,
            &format!("materials.file.{i}"),
            row,
            &label,
            true,
            theme.colors.text,
        )? {
            ctx.model.materials.select_file(i);
        }
        fy += 20.0;
    }

    // Right side: selected material editor
    let Some(sel) = ctx.model.materials.selected else {
        draw_text(
            ctx.ui,
            ctx.text,
            ppp,
            s.materials_none,
            right_rect.min.x + 10.0,
            right_rect.min.y + 10.0,
            12.0,
            theme.colors.text_muted,
        )?;
        return Ok(());
    };
    let Some(mat) = ctx.model.materials.materials.get(sel).cloned() else {
        draw_text(
            ctx.ui,
            ctx.text,
            ppp,
            s.materials_none,
            right_rect.min.x + 10.0,
            right_rect.min.y + 10.0,
            12.0,
            theme.colors.text_muted,
        )?;
        return Ok(());
    };

    let mut ry = right_rect.min.y + 8.0;
    draw_text(
        ctx.ui,
        ctx.text,
        ppp,
        &format!("{}: {}", s.materials_name, mat.desc.name()),
        right_rect.min.x + 8.0,
        ry,
        12.0,
        theme.colors.text,
    )?;
    ry += 18.0;
    // Name edit / apply-pbr / add texture
    let name_btn = make_rect(
        right_rect.min.x + 8.0,
        ry,
        right_rect.min.x + 118.0,
        ry + 20.0,
        right_rect,
    );
    if ui_button(
        ctx.ui,
        ctx.text,
        ppp,
        "materials.edit_name",
        name_btn,
        s.materials_rename,
        true,
        theme.colors.text,
    )? {
        ctx.model.materials.begin_edit(
            crate::materials_ui::MaterialEditField::Name,
            mat.desc.name().to_owned(),
        );
    }
    let pbr_btn = make_rect(
        right_rect.min.x + 124.0,
        ry,
        right_rect.min.x + 234.0,
        ry + 20.0,
        right_rect,
    );
    if ui_button(
        ctx.ui,
        ctx.text,
        ppp,
        "materials.apply_pbr",
        pbr_btn,
        s.materials_apply_pbr,
        true,
        theme.colors.text,
    )? {
        crate::materials_ui::materials_apply_pbr(ctx.model);
    }
    let add_tex_btn = make_rect(
        right_rect.min.x + 240.0,
        ry,
        right_rect.min.x + 340.0,
        ry + 20.0,
        right_rect,
    );
    if ui_button(
        ctx.ui,
        ctx.text,
        ppp,
        "materials.add_tex",
        add_tex_btn,
        s.materials_add_texture,
        true,
        theme.colors.text,
    )? {
        crate::materials_ui::materials_add_texture(ctx.model);
    }
    let rem_tex_btn = make_rect(
        right_rect.min.x + 346.0,
        ry,
        right_rect.min.x + 456.0,
        ry + 20.0,
        right_rect,
    );
    if ui_button(
        ctx.ui,
        ctx.text,
        ppp,
        "materials.rem_tex",
        rem_tex_btn,
        s.materials_remove_texture,
        true,
        theme.colors.text,
    )? {
        crate::materials_ui::materials_remove_texture(ctx.model);
    }
    ry += 28.0;

    // Edit buffer display
    let edit_label = if let Some(field) = &ctx.model.materials.edit_field {
        format!("EDIT {:?}: {}", field, ctx.model.materials.edit_buffer)
    } else {
        format!("{}: {}", s.materials_status, ctx.model.materials.status)
    };
    let status_color = if ctx.model.materials.last_error.is_some() {
        theme.colors.danger
    } else {
        theme.colors.text_muted
    };
    draw_text(
        ctx.ui,
        ctx.text,
        ppp,
        &edit_label,
        right_rect.min.x + 8.0,
        ry,
        10.5,
        status_color,
    )?;
    ry += 18.0;

    // PBR preview swatches
    let albedo = mat.pbr.base_color;
    let emissive = mat.pbr.emissive;
    let swatch_w = 56.0;
    let swatch_h = 28.0;
    let albedo_rect = make_rect(
        right_rect.min.x + 8.0,
        ry,
        right_rect.min.x + 8.0 + swatch_w,
        ry + swatch_h,
        right_rect,
    );
    let emissive_rect = make_rect(
        right_rect.min.x + 72.0,
        ry,
        right_rect.min.x + 72.0 + swatch_w,
        ry + swatch_h,
        right_rect,
    );
    fill_rect(
        ctx.ui,
        ppp,
        albedo_rect,
        Color::new(
            (albedo[0].clamp(0.0, 1.0) * 255.0) as u8,
            (albedo[1].clamp(0.0, 1.0) * 255.0) as u8,
            (albedo[2].clamp(0.0, 1.0) * 255.0) as u8,
            255,
        ),
    )?;
    fill_rect(
        ctx.ui,
        ppp,
        emissive_rect,
        Color::new(
            (emissive[0].clamp(0.0, 1.0) * 255.0) as u8,
            (emissive[1].clamp(0.0, 1.0) * 255.0) as u8,
            (emissive[2].clamp(0.0, 1.0) * 255.0) as u8,
            255,
        ),
    )?;
    draw_text(
        ctx.ui,
        ctx.text,
        ppp,
        s.materials_albedo_swatch,
        albedo_rect.min.x + 2.0,
        albedo_rect.max.y + 2.0,
        9.0,
        theme.colors.text_muted,
    )?;
    draw_text(
        ctx.ui,
        ctx.text,
        ppp,
        s.materials_emissive_swatch,
        emissive_rect.min.x + 2.0,
        emissive_rect.max.y + 2.0,
        9.0,
        theme.colors.text_muted,
    )?;
    let info = format!(
        "{}  m={:.3} r={:.3}  {}={:.3},{:.3},{:.3}",
        s.materials_pbr,
        mat.pbr.metallic,
        mat.pbr.roughness,
        s.materials_emissive,
        mat.pbr.emissive[0],
        mat.pbr.emissive[1],
        mat.pbr.emissive[2]
    );
    draw_text(
        ctx.ui,
        ctx.text,
        ppp,
        &info,
        right_rect.min.x + 140.0,
        ry + 6.0,
        10.5,
        theme.colors.text,
    )?;
    ry += swatch_h + 22.0;

    // PBR numeric rows
    let rows: [(&str, crate::materials_ui::PbrComponent, f32); 9] = [
        (
            "albedo.r",
            crate::materials_ui::PbrComponent::AlbedoR,
            mat.pbr.base_color[0],
        ),
        (
            "albedo.g",
            crate::materials_ui::PbrComponent::AlbedoG,
            mat.pbr.base_color[1],
        ),
        (
            "albedo.b",
            crate::materials_ui::PbrComponent::AlbedoB,
            mat.pbr.base_color[2],
        ),
        (
            "albedo.a",
            crate::materials_ui::PbrComponent::AlbedoA,
            mat.pbr.base_color[3],
        ),
        (
            "metallic",
            crate::materials_ui::PbrComponent::Metallic,
            mat.pbr.metallic,
        ),
        (
            "roughness",
            crate::materials_ui::PbrComponent::Roughness,
            mat.pbr.roughness,
        ),
        (
            "emissive.r",
            crate::materials_ui::PbrComponent::EmissiveR,
            mat.pbr.emissive[0],
        ),
        (
            "emissive.g",
            crate::materials_ui::PbrComponent::EmissiveG,
            mat.pbr.emissive[1],
        ),
        (
            "emissive.b",
            crate::materials_ui::PbrComponent::EmissiveB,
            mat.pbr.emissive[2],
        ),
    ];
    for (label, component, value) in rows {
        if ry + 20.0 > right_rect.max.y - 120.0 {
            break;
        }
        draw_text(
            ctx.ui,
            ctx.text,
            ppp,
            label,
            right_rect.min.x + 8.0,
            ry + 3.0,
            10.0,
            theme.colors.text_muted,
        )?;
        let minus = make_rect(
            right_rect.min.x + 90.0,
            ry,
            right_rect.min.x + 112.0,
            ry + 18.0,
            right_rect,
        );
        let plus = make_rect(
            right_rect.min.x + 116.0,
            ry,
            right_rect.min.x + 138.0,
            ry + 18.0,
            right_rect,
        );
        let val_rect = make_rect(
            right_rect.min.x + 142.0,
            ry,
            right_rect.min.x + 220.0,
            ry + 18.0,
            right_rect,
        );
        if ui_button(
            ctx.ui,
            ctx.text,
            ppp,
            &format!("mat.{label}.-"),
            minus,
            "-",
            true,
            theme.colors.text,
        )? {
            let _ = ctx.model.materials.nudge_pbr(component, -0.05);
        }
        if ui_button(
            ctx.ui,
            ctx.text,
            ppp,
            &format!("mat.{label}.+"),
            plus,
            "+",
            true,
            theme.colors.text,
        )? {
            let _ = ctx.model.materials.nudge_pbr(component, 0.05);
        }
        let val_label = format!("{value:.3}");
        if ui_button(
            ctx.ui,
            ctx.text,
            ppp,
            &format!("mat.{label}.edit"),
            val_rect,
            &val_label,
            true,
            theme.colors.text,
        )? {
            let field = match component {
                crate::materials_ui::PbrComponent::AlbedoR => {
                    crate::materials_ui::MaterialEditField::AlbedoR
                }
                crate::materials_ui::PbrComponent::AlbedoG => {
                    crate::materials_ui::MaterialEditField::AlbedoG
                }
                crate::materials_ui::PbrComponent::AlbedoB => {
                    crate::materials_ui::MaterialEditField::AlbedoB
                }
                crate::materials_ui::PbrComponent::AlbedoA => {
                    crate::materials_ui::MaterialEditField::AlbedoA
                }
                crate::materials_ui::PbrComponent::Metallic => {
                    crate::materials_ui::MaterialEditField::Metallic
                }
                crate::materials_ui::PbrComponent::Roughness => {
                    crate::materials_ui::MaterialEditField::Roughness
                }
                crate::materials_ui::PbrComponent::EmissiveR => {
                    crate::materials_ui::MaterialEditField::EmissiveR
                }
                crate::materials_ui::PbrComponent::EmissiveG => {
                    crate::materials_ui::MaterialEditField::EmissiveG
                }
                crate::materials_ui::PbrComponent::EmissiveB => {
                    crate::materials_ui::MaterialEditField::EmissiveB
                }
            };
            ctx.model.materials.begin_edit(field, format!("{value:.3}"));
        }
        ry += 22.0;
    }

    // Texture slots
    ry += 4.0;
    draw_text(
        ctx.ui,
        ctx.text,
        ppp,
        s.materials_texture,
        right_rect.min.x + 8.0,
        ry,
        11.0,
        theme.colors.accent,
    )?;
    ry += 16.0;
    let textures: Vec<(String, String)> = mat
        .desc
        .textures()
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    for (i, (sampler, slot)) in textures.iter().enumerate() {
        if ry + 20.0 > right_rect.max.y - 40.0 {
            break;
        }
        let is_sel = ctx.model.materials.selected_texture == i;
        let row = make_rect(
            right_rect.min.x + 8.0,
            ry,
            right_rect.max.x - 8.0,
            ry + 18.0,
            right_rect,
        );
        fill_rect(
            ctx.ui,
            ppp,
            row,
            if is_sel {
                Color::new(46, 56, 74, 255)
            } else {
                Color::new(24, 28, 36, 255)
            },
        )?;
        let label = format!("{sampler} = {slot}");
        if ui_button(
            ctx.ui,
            ctx.text,
            ppp,
            &format!("materials.tex.{i}"),
            row,
            &label,
            true,
            theme.colors.text,
        )? {
            ctx.model.materials.select_texture(i);
        }
        let edit_s = make_rect(
            right_rect.max.x - 170.0,
            ry,
            right_rect.max.x - 92.0,
            ry + 18.0,
            right_rect,
        );
        let edit_v = make_rect(
            right_rect.max.x - 88.0,
            ry,
            right_rect.max.x - 10.0,
            ry + 18.0,
            right_rect,
        );
        if ui_button(
            ctx.ui,
            ctx.text,
            ppp,
            &format!("materials.texs.{i}"),
            edit_s,
            "sampler",
            true,
            theme.colors.text_muted,
        )? {
            ctx.model.materials.begin_edit(
                crate::materials_ui::MaterialEditField::TextureSampler(i),
                sampler.clone(),
            );
            ctx.model.materials.select_texture(i);
        }
        if ui_button(
            ctx.ui,
            ctx.text,
            ppp,
            &format!("materials.texv.{i}"),
            edit_v,
            "slot",
            true,
            theme.colors.text_muted,
        )? {
            ctx.model.materials.begin_edit(
                crate::materials_ui::MaterialEditField::TextureSlot(i),
                slot.clone(),
            );
            ctx.model.materials.select_texture(i);
        }
        ry += 20.0;
    }

    // Extra params (read-only list + remove/add)
    ry += 4.0;
    draw_text(
        ctx.ui,
        ctx.text,
        ppp,
        s.materials_params,
        right_rect.min.x + 8.0,
        ry,
        11.0,
        theme.colors.accent,
    )?;
    let add_p = make_rect(
        right_rect.min.x + 120.0,
        ry - 2.0,
        right_rect.min.x + 210.0,
        ry + 16.0,
        right_rect,
    );
    let rem_p = make_rect(
        right_rect.min.x + 214.0,
        ry - 2.0,
        right_rect.min.x + 304.0,
        ry + 16.0,
        right_rect,
    );
    let kind_p = make_rect(
        right_rect.min.x + 308.0,
        ry - 2.0,
        right_rect.min.x + 360.0,
        ry + 16.0,
        right_rect,
    );
    if ui_button(
        ctx.ui,
        ctx.text,
        ppp,
        "materials.add_param",
        add_p,
        s.materials_add_param,
        true,
        theme.colors.text,
    )? {
        crate::materials_ui::materials_add_param(ctx.model);
    }
    if ui_button(
        ctx.ui,
        ctx.text,
        ppp,
        "materials.rem_param",
        rem_p,
        s.materials_remove_param,
        true,
        theme.colors.text,
    )? {
        crate::materials_ui::materials_remove_param(ctx.model);
    }
    if ui_button(
        ctx.ui,
        ctx.text,
        ppp,
        "materials.param_kind",
        kind_p,
        ctx.model.materials.new_param_kind.label(),
        true,
        theme.colors.text,
    )? {
        ctx.model.materials.cycle_new_param_kind();
    }
    ry += 18.0;
    let name_rect = make_rect(
        right_rect.min.x + 8.0,
        ry,
        right_rect.min.x + 180.0,
        ry + 18.0,
        right_rect,
    );
    let val_rect = make_rect(
        right_rect.min.x + 184.0,
        ry,
        right_rect.min.x + 360.0,
        ry + 18.0,
        right_rect,
    );
    let np_name = if ctx.model.materials.new_param_name.is_empty() {
        s.materials_param_name.to_owned()
    } else {
        ctx.model.materials.new_param_name.clone()
    };
    let np_val = if ctx.model.materials.new_param_value.is_empty() {
        "0".to_owned()
    } else {
        ctx.model.materials.new_param_value.clone()
    };
    if ui_button(
        ctx.ui,
        ctx.text,
        ppp,
        "materials.new_param_name",
        name_rect,
        &np_name,
        true,
        theme.colors.text_muted,
    )? {
        let cur = ctx.model.materials.new_param_name.clone();
        ctx.model
            .materials
            .begin_edit(crate::materials_ui::MaterialEditField::NewParamName, cur);
    }
    if ui_button(
        ctx.ui,
        ctx.text,
        ppp,
        "materials.new_param_value",
        val_rect,
        &np_val,
        true,
        theme.colors.text_muted,
    )? {
        let cur = ctx.model.materials.new_param_value.clone();
        ctx.model
            .materials
            .begin_edit(crate::materials_ui::MaterialEditField::NewParamValue, cur);
    }
    ry += 22.0;

    let extras = crate::materials_ui::extra_params(&mat);
    for (i, (name, value)) in extras.iter().enumerate() {
        if ry + 18.0 > right_rect.max.y - 4.0 {
            break;
        }
        let row = make_rect(
            right_rect.min.x + 8.0,
            ry,
            right_rect.max.x - 8.0,
            ry + 18.0,
            right_rect,
        );
        let is_sel = ctx.model.materials.selected_param == i;
        fill_rect(
            ctx.ui,
            ppp,
            row,
            if is_sel {
                Color::new(46, 56, 74, 255)
            } else {
                Color::new(24, 28, 36, 255)
            },
        )?;
        let line = format!(
            "{name} = {} ({})",
            crate::materials_ui::format_material_value(value),
            value.kind().glsl_name()
        );
        if ui_button(
            ctx.ui,
            ctx.text,
            ppp,
            &format!("materials.param.{i}"),
            row,
            &line,
            true,
            theme.colors.text,
        )? {
            ctx.model.materials.select_param(i);
        }
        ry += 20.0;
    }

    Ok(())
}
fn draw_asset_manifest_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let lang = ctx.model.lang;
    let s = lang.s();
    let theme = ctx.theme.clone();
    let ppp = ctx.ppp;

    let mut x = content.min.x + 8.0;
    let y = content.min.y + 5.0;
    let btn_h = 22.0;
    let gap = 6.0;
    let buttons: [(&str, &str); 5] = [
        ("assets.refresh", s.assets_refresh),
        ("assets.validate", s.assets_validate),
        ("assets.save", s.assets_save),
        ("assets.reimport", s.assets_reimport),
        ("assets.import", s.assets_import),
    ];
    for (id, label) in buttons {
        let w = (approx_text_width(label, 10.5) + 16.0).max(72.0);
        let rect = make_rect(x, y, (x + w).min(content.max.x - 8.0), y + btn_h, content);
        if rect.width() > 0.0
            && ui_button(
                ctx.ui,
                ctx.text,
                ppp,
                id,
                rect,
                label,
                true,
                theme.colors.text,
            )?
        {
            match id {
                "assets.refresh" => crate::assets_ui::refresh_assets(ctx.model),
                "assets.validate" => crate::assets_ui::validate_assets(ctx.model),
                "assets.save" => crate::assets_ui::save_assets_manifest(ctx.model),
                "assets.reimport" => crate::assets_ui::reimport_assets(ctx.model),
                "assets.import" => crate::assets_ui::import_asset_source(ctx.model),
                _ => {}
            }
        }
        x += w + gap;
        if x > content.max.x - 120.0 {
            // wrap not needed usually; keep simple
        }
    }

    // Second row: source controls
    let y2 = y + btn_h + 6.0;
    let take_rect = make_rect(
        content.min.x + 8.0,
        y2,
        content.min.x + 146.0,
        y2 + btn_h,
        content,
    );
    let clear_rect = make_rect(
        content.min.x + 152.0,
        y2,
        content.min.x + 226.0,
        y2 + btn_h,
        content,
    );
    let over_rect = make_rect(
        content.min.x + 232.0,
        y2,
        content.min.x + 340.0,
        y2 + btn_h,
        content,
    );
    if ui_button(
        ctx.ui,
        ctx.text,
        ppp,
        "assets.take_source",
        take_rect,
        s.assets_take_source,
        true,
        theme.colors.text,
    )? {
        crate::assets_ui::use_selected_content_as_import_source(ctx.model);
    }
    if ui_button(
        ctx.ui,
        ctx.text,
        ppp,
        "assets.clear_source",
        clear_rect,
        s.assets_clear_source,
        true,
        theme.colors.text,
    )? {
        crate::assets_ui::clear_import_source(ctx.model);
    }
    let over_label = if ctx.model.asset_browser.import_overwrite {
        format!("{}: {}", s.assets_overwrite, s.yes)
    } else {
        format!("{}: {}", s.assets_overwrite, s.no)
    };
    if ui_button(
        ctx.ui,
        ctx.text,
        ppp,
        "assets.overwrite",
        over_rect,
        &over_label,
        true,
        theme.colors.text,
    )? {
        crate::assets_ui::toggle_import_overwrite(ctx.model);
    }

    let source_line = format!(
        "{}: {}",
        s.assets_source,
        if ctx.model.asset_browser.import_source.is_empty() {
            s.assets_no_source
        } else {
            ctx.model.asset_browser.import_source.as_str()
        }
    );
    draw_text(
        ctx.ui,
        ctx.text,
        ppp,
        &fit_text_with_ellipsis(&source_line, (content.width() - 360.0).max(40.0), 10.0),
        content.min.x + 348.0,
        y2 + 4.0,
        10.0,
        theme.colors.text_muted,
    )?;

    // Status / counters
    let y3 = y2 + btn_h + 6.0;
    let total_bytes = ctx.model.asset_browser.total_bytes();
    let counters = format!(
        "{}: {} · {}: {} · {}: {}",
        s.assets_entries,
        ctx.model.asset_browser.manifest.entries.len(),
        s.assets_bytes,
        total_bytes,
        s.assets_manifest_path,
        crate::assets_ui::AssetBrowserState::manifest_path(&ctx.model.project_dir).display()
    );
    draw_text(
        ctx.ui,
        ctx.text,
        ppp,
        &fit_text_with_ellipsis(&counters, content.width() - 16.0, 10.0),
        content.min.x + 8.0,
        y3,
        10.0,
        theme.colors.text_muted,
    )?;

    let status_color = if ctx.model.asset_browser.last_error.is_some() {
        theme.colors.danger
    } else {
        theme.colors.text_muted
    };
    let status_text = if ctx.model.asset_browser.status.is_empty() {
        s.status_ready.to_string()
    } else {
        ctx.model.asset_browser.status.clone()
    };
    draw_text(
        ctx.ui,
        ctx.text,
        ppp,
        &fit_text_with_ellipsis(&status_text, content.width() - 16.0, 10.0),
        content.min.x + 8.0,
        y3 + 14.0,
        10.0,
        status_color,
    )?;

    if let Some(plan) = ctx.model.asset_browser.last_reimport {
        let plan_line = format!(
            "{}: {}={}, {}={}, {}={}, {}={}",
            s.assets_reimport,
            s.assets_plan_changed,
            plan.changed,
            s.assets_plan_missing,
            plan.missing,
            s.assets_plan_added,
            plan.added,
            s.assets_plan_uptodate,
            plan.up_to_date
        );
        draw_text(
            ctx.ui,
            ctx.text,
            ppp,
            &fit_text_with_ellipsis(&plan_line, content.width() - 16.0, 10.0),
            content.min.x + 8.0,
            y3 + 28.0,
            10.0,
            theme.colors.text_muted,
        )?;
    }

    let list_top = y3 + 44.0;
    let list = make_rect(
        content.min.x + 6.0,
        list_top,
        content.max.x - 8.0,
        content.max.y - 6.0,
        content,
    );
    if list.height() <= 1.0 || list.width() <= 1.0 {
        return Ok(());
    }

    let entries: Vec<threetone::asset_pipeline::AssetEntry> = ctx
        .model
        .asset_browser
        .visible_entries()
        .into_iter()
        .cloned()
        .collect();
    let row_h = 20.0;
    let visible = ((list.height() / row_h).floor() as usize).max(1);
    let max_scroll = entries.len().saturating_sub(visible);
    if ctx.model.asset_browser.scroll > max_scroll {
        ctx.model.asset_browser.scroll = max_scroll;
    }
    *ctx.content_max_scroll = max_scroll;
    let start = ctx.model.asset_browser.scroll.min(entries.len());
    let end = (start + visible).min(entries.len());
    let selected = ctx.model.asset_browser.selected.clone();

    for (row, entry) in entries[start..end].iter().enumerate() {
        let row_rect = make_rect(
            list.min.x,
            list.min.y + row as f32 * row_h,
            list.max.x,
            list.min.y + (row as f32 + 1.0) * row_h - 1.0,
            list,
        );
        let key = format!("assets.row.{row}.{start}");
        let clicked = ui_button(
            ctx.ui,
            ctx.text,
            ppp,
            &key,
            row_rect,
            "",
            true,
            theme.colors.text,
        )?;
        let is_selected = selected.as_ref().is_some_and(|id| id == &entry.id);
        if is_selected {
            fill_rect(ctx.ui, ppp, row_rect, theme.colors.accent.with_alpha(56))?;
            outline_rect(ctx.ui, ppp, row_rect, 1.0, theme.colors.accent)?;
        }
        if clicked {
            crate::assets_ui::select_asset(ctx.model, Some(entry.id.clone()));
        }
        let hash = crate::assets_ui::short_hash(&entry.content_hash);
        let label = format!(
            "[{}] {}  {}  {}  d{}",
            entry.kind.as_str(),
            entry.path,
            crate::model::human_bytes(lang, entry.size),
            hash,
            entry.dependencies.len()
        );
        draw_text(
            ctx.ui,
            ctx.text,
            ppp,
            &fit_text_with_ellipsis(&label, row_rect.width() - 12.0, 10.5),
            row_rect.min.x + 6.0,
            row_rect.min.y + 3.0,
            10.5,
            theme.colors.text,
        )?;
    }

    if max_scroll > 0 {
        let track = make_rect(
            content.max.x - 6.0,
            list.min.y,
            content.max.x - 3.0,
            list.max.y,
            content,
        );
        fill_rect(ctx.ui, ppp, track, theme.colors.background)?;
        let fraction = (visible as f32 / entries.len().max(1) as f32).clamp(0.05, 1.0);
        let thumb_h = (track.height() * fraction).max(14.0).min(track.height());
        let position = if max_scroll == 0 {
            0.0
        } else {
            ctx.model.asset_browser.scroll as f32 / max_scroll as f32
        };
        let thumb_y = track.min.y + (track.height() - thumb_h) * position.clamp(0.0, 1.0);
        let thumb = make_rect(track.min.x, thumb_y, track.max.x, thumb_y + thumb_h, track);
        fill_rect(ctx.ui, ppp, thumb, theme.colors.accent)?;
    }

    // store visible rows for mouse wheel? content_max_scroll is used by app; good enough.
    let _ = start;
    let _ = end;
    Ok(())
}

fn draw_profiler_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        profiler,
        sparkline,
        ..
    } = ctx;
    let ppp = *ppp;
    let lang = model.lang;
    let s = lang.s();
    let summary: ProfileSummary = profiler.summary();
    let latest = profiler.latest();
    let fps = match latest {
        Some(sample) if sample.total_seconds > 0.0 => 1.0 / sample.total_seconds,
        Some(sample) if sample.delta_seconds > 0.0 => 1.0 / sample.delta_seconds,
        _ => 0.0,
    };
    let frame_ms = latest.map_or(0.0, |sample| sample.total_milliseconds());
    let x = content.min.x + 10.0;
    let mut y = content.min.y + 8.0;
    draw_text(
        ui,
        text,
        ppp,
        &format!(
            "КАДР/С {fps:6.1}  ·  {} {frame_ms:6.2} {}  ·  {} {}",
            s.profiler_frame, s.profiler_ms, s.profiler_frames, summary.samples
        ),
        x,
        y,
        12.0,
        theme.colors.accent,
    )?;
    y += 18.0;
    draw_text(
        ui,
        text,
        ppp,
        &format!(
            "{} {:.2} {}  {} {:.2} {}  {} {:.2} {}",
            s.profiler_total_avg,
            summary.total.average_milliseconds(),
            s.profiler_ms,
            s.profiler_min,
            summary.total.min_milliseconds(),
            s.profiler_ms,
            s.profiler_max,
            summary.total.max_milliseconds(),
            s.profiler_ms
        ),
        x,
        y,
        11.0,
        theme.colors.text,
    )?;
    y += 16.0;
    draw_text(
        ui,
        text,
        ppp,
        &format!(
            "{} {:.2}  {} {:.2}  {} {:.2}  {} {:.2} {} {}",
            s.profiler_input,
            summary.input.average_milliseconds(),
            s.profiler_update,
            summary.update.average_milliseconds(),
            s.profiler_render,
            summary.render.average_milliseconds(),
            s.profiler_present,
            summary.present.average_milliseconds(),
            s.profiler_ms,
            s.profiler_avg
        ),
        x,
        y,
        10.0,
        theme.colors.text_muted,
    )?;
    y += 18.0;
    fill_sparkline(profiler, sparkline, SPARKLINE_BARS);
    let graph = make_rect(x, y, content.max.x - 10.0, content.max.y - 8.0, content);
    if graph.height() < 10.0 {
        return Ok(());
    }
    fill_rect(ui, ppp, graph, theme.colors.background)?;
    outline_rect(ui, ppp, graph, 1.0, theme.colors.border)?;
    if !sparkline.is_empty() {
        let count = sparkline.len() as f32;
        let bar_width = graph.width() / count;
        for (index, value) in sparkline.iter().enumerate() {
            let bar_h = ((*value).clamp(0.0, 1.0) * (graph.height() - 4.0)).max(1.0);
            let x0 = graph.min.x + index as f32 * bar_width;
            let x1 = (x0 + (bar_width - 1.0).max(0.5)).min(graph.max.x);
            let bar = make_rect(x0, graph.max.y - bar_h, x1, graph.max.y, graph);
            fill_rect(ui, ppp, bar, theme.colors.accent.with_alpha(210))?;
        }
    }
    Ok(())
}

fn draw_status_bar(ctx: &mut FrameCtx<'_>) -> Result<(), String> {
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        profiler,
        window_size,
        ..
    } = ctx;
    let ppp = *ppp;
    let lang = model.lang;
    let s = lang.s();
    let top = window_size.y - STATUS_HEIGHT;
    let bar = make_rect(
        0.0,
        top,
        window_size.x,
        window_size.y,
        Rect::new(Vec2::ZERO, Vec2::new(1.0, 1.0)).unwrap_or_default(),
    );
    fill_rect(ui, ppp, bar, theme.colors.surface)?;
    fill_rect(
        ui,
        ppp,
        make_rect(0.0, top, window_size.x, top + 1.0, bar),
        theme.colors.border,
    )?;
    ui.draw_list_mut()
        .push_clip(ClipRect::from_logical(bar, ppp).map_err(|error| error.to_string())?)
        .map_err(|error| error.to_string())?;
    let result = (|| -> Result<(), String> {
        let summary = profiler.summary();
        let fps = match profiler.latest() {
            Some(sample) if sample.total_seconds > 0.0 => 1.0 / sample.total_seconds,
            Some(sample) if sample.delta_seconds > 0.0 => 1.0 / sample.delta_seconds,
            _ => 0.0,
        };
        let text_y = top + 4.0;
        let fps_label = format!(
            "КАДР/С {fps:5.1} · {:.2} {} · {} {}",
            summary.total.average_milliseconds(),
            s.profiler_ms,
            summary.samples,
            s.status_frames
        );
        let selection = match model.selection {
            SceneSelection::LocationObject(index) => model
                .location
                .scene()
                .and_then(|scene| scene.objects.get(index))
                .map_or_else(
                    || s.status_sel_object.to_string(),
                    |object| format!("{} {}", s.status_sel_object, object.id),
                ),
            SceneSelection::SandboxObject => format!(
                "{} {}",
                s.status_sel_object,
                model.viewport.mesh_shape.display_name(lang)
            ),
            SceneSelection::SandboxCamera => s.status_sel_camera.to_string(),
            SceneSelection::SandboxLight => s.status_sel_light.to_string(),
            SceneSelection::None => {
                if let Some(node) = model.graph.selected_nodes().iter().next() {
                    let title = model.node_data.get(node).map_or_else(
                        || {
                            model
                                .graph
                                .node(*node)
                                .map_or("?", |n| n.title())
                                .to_string()
                        },
                        |data| data.kind.title(lang).to_string(),
                    );
                    format!("{} #{} '{}'", s.status_sel_node, node.get(), title)
                } else if let Some(link) = model.graph.selected_links().iter().next() {
                    format!("{} #{}", s.status_sel_link, link.get())
                } else if matches!(model.workspace, Workspace::Rigging)
                    && model.rigging.selected_joint.is_some()
                {
                    format!(
                        "{} #{}",
                        s.status_sel_joint,
                        model.rigging.selected_joint.unwrap_or_default()
                    )
                } else if let Some(item) = model.content.selected_item() {
                    format!("{} {}", s.status_sel_content, item.name)
                } else {
                    s.status_sel_none.to_string()
                }
            }
        };
        let zoom_label = format!(
            "{} · {} {:.2} · {} {}",
            model.workspace.label(lang),
            s.status_graph_zoom,
            model.graph.camera().zoom(),
            s.status_theme,
            model.theme.display_name(lang)
        );
        let history_label = format!(
            "{} {}/{} · {} {}",
            s.status_history_undo,
            model.history_undo_depth(),
            model.history().max_entries(),
            s.status_history_redo,
            model.history_redo_depth()
        );
        let history_color = if model.history_can_undo() || model.history_can_redo() {
            theme.colors.text
        } else {
            theme.colors.text_muted
        };
        let notice_text = model
            .console
            .entries()
            .filter(|entry| entry.level == crate::model::LogLevel::Error)
            .last()
            .map(|notice| format!("{}: {}", s.status_last_error, notice.text));
        let file_name = model
            .project_dir
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(s.default_project_name);
        let dirty_mark = if model.dirty { " *" } else { "" };
        let right_label = format!("{} · {}{}", model.status, file_name, dirty_mark);
        let session_label = model.session_status_text(lang);
        let mut left_labels: Vec<&str> = vec![fps_label.as_str(), selection.as_str()];
        if let Some(label) = session_label.as_deref() {
            left_labels.push(label);
        }
        left_labels.push(zoom_label.as_str());
        left_labels.push(history_label.as_str());
        let layout = layout_status_bar(
            window_size.x,
            &right_label,
            &left_labels,
            notice_text.as_deref(),
        );
        let mut left_colors = vec![theme.colors.text_muted, theme.colors.text];
        if session_label.is_some() {
            left_colors.push(theme.colors.accent);
        }
        left_colors.push(theme.colors.text_muted);
        left_colors.push(history_color);
        for (segment, color) in layout.left.iter().zip(left_colors) {
            if let Some(segment) = segment {
                if !segment.text.is_empty() && segment.width > 1.0 {
                    let fitted = fit_text_wide(&segment.text, segment.width, STATUS_TEXT_SIZE);
                    if !fitted.is_empty() {
                        draw_text(
                            ui,
                            text,
                            ppp,
                            &fitted,
                            segment.x,
                            text_y,
                            STATUS_TEXT_SIZE,
                            color,
                        )?;
                    }
                }
            }
        }
        if let Some(segment) = &layout.error {
            if !segment.text.is_empty() && segment.width > 1.0 {
                let fitted = fit_text_wide(&segment.text, segment.width, STATUS_TEXT_SIZE);
                if !fitted.is_empty() {
                    draw_text(
                        ui,
                        text,
                        ppp,
                        &fitted,
                        segment.x,
                        text_y,
                        STATUS_TEXT_SIZE,
                        theme.colors.danger,
                    )?;
                }
            }
        }
        if !layout.right.text.is_empty() && layout.right.width > 1.0 {
            let fitted = fit_text_wide(&layout.right.text, layout.right.width, STATUS_TEXT_SIZE);
            if !fitted.is_empty() {
                draw_text(
                    ui,
                    text,
                    ppp,
                    &fitted,
                    layout.right.x,
                    text_y,
                    STATUS_TEXT_SIZE,
                    theme.colors.accent,
                )?;
            }
        }
        Ok(())
    })();
    let _ = ui.draw_list_mut().pop_clip();
    result
}

/// Resolve the editor content folder using relative paths first, then the crate
/// manifest directory as a compile-time fallback.
#[must_use]
pub fn resolve_content_dir() -> Option<PathBuf> {
    let relative = [
        PathBuf::from("examples/3d"),
        PathBuf::from("../examples/3d"),
    ];
    for candidate in relative {
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/3d");
    if manifest.is_dir() {
        Some(manifest)
    } else {
        None
    }
}

/// Default visible project directory for a first launch without a project.
#[must_use]
pub fn default_project_dir() -> PathBuf {
    crate::model::default_project_dir()
}

#[cfg(test)]
mod tests {
    use super::*;
    use threetone::input::{ButtonState, InputEvent, InputState};
    use threetone::ui_core::UiDrawList;

    const KEY_ESCAPE: i32 = 256;
    const KEY_F5: i32 = 294;
    const KEY_DELETE: i32 = 261;
    const KEY_A: i32 = 65;

    fn new_app() -> EditorApp {
        EditorApp::new(
            std::env::temp_dir().join(format!("3tone_app_test_{}.ogon", std::process::id())),
            None,
            [1280, 800],
        )
        .unwrap()
    }

    fn update_with(app: &mut EditorApp, events: impl IntoIterator<Item = InputEvent>, dt: f32) {
        let mut state = InputState::new();
        let snapshot = state.update(events);
        app.update(dt, &snapshot, [1280, 800]);
    }

    fn click_at(app: &mut EditorApp, input: &mut InputState, point: Vec2, size: [u32; 2]) {
        let press = input.update([
            InputEvent::Cursor {
                x: f64::from(point.x),
                y: f64::from(point.y),
            },
            InputEvent::MouseButton {
                code: MOUSE_LEFT,
                state: ButtonState::Pressed,
            },
        ]);
        app.update(0.016, &press, size);
        let release = input.update([InputEvent::MouseButton {
            code: MOUSE_LEFT,
            state: ButtonState::Released,
        }]);
        app.update(0.016, &release, size);
    }

    #[test]
    fn ui_input_maps_mouse_wheel_keys_and_modifiers() {
        let snapshot = InputSnapshot {
            keys_down: vec![KEY_CTRL_LEFT, KEY_SHIFT_LEFT],
            keys_pressed: vec![KEY_F5, KEY_DELETE, 65, 49],
            keys_released: vec![],
            mouse_buttons_down: vec![MOUSE_LEFT],
            mouse_buttons_pressed: vec![MOUSE_LEFT, MOUSE_RIGHT, MOUSE_MIDDLE],
            mouse_buttons_released: vec![],
            cursor: (120.0, 80.0),
            scroll_delta: (0.0, 1.5),
            focused: true,
        };
        let input = build_ui_input(&snapshot, 0.016, Vec2::new(1280.0, 800.0), 1.0).unwrap();
        assert!(input.event_count() >= 8);
        let bad = build_ui_input(&snapshot, 0.016, Vec2::new(0.0, 0.0), 1.0);
        assert!(bad.is_ok());
        let invalid_ppp = build_ui_input(&snapshot, 0.016, Vec2::new(10.0, 10.0), 0.0);
        assert!(invalid_ppp.is_err());
        assert_eq!(ui_key_code(KEY_F5), Some(KeyCode::F5));
        assert_eq!(ui_key_code(KEY_DELETE), Some(KeyCode::Delete));
        assert_eq!(ui_key_code(KEY_A), Some(KeyCode::KeyA));
        assert_eq!(ui_key_code(9999), None);
    }

    #[test]
    fn update_builds_non_empty_ui_draw_list_and_toolbar_clicks_work() {
        let mut app = new_app();
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        assert!(!app.ui.draw_list().is_empty());
        assert!(app.ui.draw_list().validate().is_ok());
        assert!(app.model.graph.node_count() >= 7);
        // Compact top bar: language button and workspace switcher work.
        let layout = layout_top_bar(1280.0, Lang::Ru);
        let lang_pos = layout.lang.center();
        let mut input = InputState::new();
        let press = input.update([
            InputEvent::Cursor {
                x: f64::from(lang_pos.x),
                y: f64::from(lang_pos.y),
            },
            InputEvent::MouseButton {
                code: MOUSE_LEFT,
                state: ButtonState::Pressed,
            },
        ]);
        app.update(0.016, &press, [1280, 800]);
        let release = input.update([InputEvent::MouseButton {
            code: MOUSE_LEFT,
            state: ButtonState::Released,
        }]);
        app.update(0.016, &release, [1280, 800]);
        assert_eq!(app.model.lang, Lang::En);
        let layout_en = layout_top_bar(1280.0, Lang::En);
        let nodes_pos = layout_en.workspaces[1].center();
        let press = input.update([
            InputEvent::Cursor {
                x: f64::from(nodes_pos.x),
                y: f64::from(nodes_pos.y),
            },
            InputEvent::MouseButton {
                code: MOUSE_LEFT,
                state: ButtonState::Pressed,
            },
        ]);
        app.update(0.016, &press, [1280, 800]);
        let release = input.update([InputEvent::MouseButton {
            code: MOUSE_LEFT,
            state: ButtonState::Released,
        }]);
        app.update(0.016, &release, [1280, 800]);
        assert_eq!(app.model.workspace, Workspace::Nodes);
        assert!(app.model.dock.layout().is_open(Panel::NodeGraph.id()));
        assert!(!app.ui.draw_list().is_empty());
    }

    #[test]
    fn graph_canvas_pointer_drag_and_viewport_orbit_work_through_app() {
        let mut app = new_app();
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let viewport_rect = app.find_panel_content(Panel::Viewport).unwrap();
        let mut input = InputState::new();

        // RMB drag in the viewport interior changes yaw (LMB is reserved for
        // selection/gizmo manipulation).
        let start = Vec2::new(viewport_rect.center().x, viewport_rect.center().y);
        let yaw_before = app.model.viewport.yaw;
        let snap = input.update([
            InputEvent::Cursor {
                x: f64::from(start.x),
                y: f64::from(start.y),
            },
            InputEvent::MouseButton {
                code: MOUSE_RIGHT,
                state: ButtonState::Pressed,
            },
        ]);
        app.update(0.016, &snap, [1280, 800]);
        let snap = input.update([InputEvent::Cursor {
            x: f64::from(start.x + 40.0),
            y: f64::from(start.y),
        }]);
        app.update(0.016, &snap, [1280, 800]);
        let snap = input.update([InputEvent::MouseButton {
            code: MOUSE_RIGHT,
            state: ButtonState::Released,
        }]);
        app.update(0.016, &snap, [1280, 800]);
        assert_ne!(app.model.viewport.yaw, yaw_before);

        // Switch to the Nodes workspace for graph canvas interactions.
        assert!(app.model.switch_workspace(Workspace::Nodes));
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let canvas = app.find_panel_content(Panel::NodeGraph).unwrap();

        // Empty-canvas marquee works; palette buttons are excluded from graph drags.
        let empty = (canvas.max.x - 14.0, canvas.max.y - 14.0);
        let snap = input.update([
            InputEvent::Cursor {
                x: f64::from(empty.0),
                y: f64::from(empty.1),
            },
            InputEvent::MouseButton {
                code: MOUSE_LEFT,
                state: ButtonState::Pressed,
            },
        ]);
        app.update(0.016, &snap, [1280, 800]);
        assert!(matches!(
            app.model.graph_interaction,
            GraphInteraction::Marquee
        ));
        let snap = input.update([InputEvent::Cursor {
            x: f64::from(canvas.min.x + 4.0),
            y: f64::from(canvas.min.y + 4.0),
        }]);
        app.update(0.016, &snap, [1280, 800]);
        let snap = input.update([InputEvent::MouseButton {
            code: MOUSE_LEFT,
            state: ButtonState::Released,
        }]);
        app.update(0.016, &snap, [1280, 800]);
        assert!(matches!(
            app.model.graph_interaction,
            GraphInteraction::None
        ));

        // Clicking the Add button adds a node via the UI widget.
        let buttons = graph_button_rects(canvas);
        let add = buttons[0].center();
        let before = app.model.graph.node_count();
        let snap = input.update([
            InputEvent::Cursor {
                x: f64::from(add.x),
                y: f64::from(add.y),
            },
            InputEvent::MouseButton {
                code: MOUSE_LEFT,
                state: ButtonState::Pressed,
            },
        ]);
        app.update(0.016, &snap, [1280, 800]);
        let snap = input.update([InputEvent::MouseButton {
            code: MOUSE_LEFT,
            state: ButtonState::Released,
        }]);
        app.update(0.016, &snap, [1280, 800]);
        assert_eq!(app.model.graph.node_count(), before + 1);
    }

    #[test]
    fn dock_tab_click_switch_theme_and_layout_rebuild_stay_valid() {
        let mut app = new_app();
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let dock_viewport = app.dock_viewport;
        let tabs = app.model.dock.tab_rects(dock_viewport).unwrap();
        let console_tab = tabs
            .iter()
            .find(|tab| tab.panel == Panel::Console.id())
            .unwrap();
        let point = console_tab.rect.center();
        update_with(
            &mut app,
            [
                InputEvent::Cursor {
                    x: f64::from(point.x),
                    y: f64::from(point.y),
                },
                InputEvent::MouseButton {
                    code: MOUSE_LEFT,
                    state: ButtonState::Pressed,
                },
                InputEvent::MouseButton {
                    code: MOUSE_LEFT,
                    state: ButtonState::Released,
                },
            ],
            0.016,
        );
        assert_eq!(app.model.dock.layout().focused(), Some(Panel::Console.id()));
        app.model.execute_command(EditorCommand::Theme);
        update_with(&mut app, [], 0.016);
        assert_eq!(app.model.theme, ThemeMode::Light);
        assert!(app.ui.draw_list().validate().is_ok());
        // Resize to a tiny window still renders without errors.
        app.update(0.016, &InputSnapshot::default(), [40, 30]);
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        assert!(app.ui.draw_list().validate().is_ok());
    }

    #[test]
    fn escape_and_quit_command_stop_update_cleanly() {
        let mut app = new_app();
        update_with(
            &mut app,
            [InputEvent::Key {
                code: KEY_ESCAPE,
                state: ButtonState::Pressed,
            }],
            0.016,
        );
        assert!(app.model.quit);
        let mut app = new_app();
        app.model.execute_command(EditorCommand::Quit);
        assert!(app.model.quit);
    }

    #[test]
    fn render_without_gl_uses_clear_and_handles_submit_ui_error() {
        struct FailUiRenderer {
            cleared: usize,
        }
        impl Renderer for FailUiRenderer {
            fn begin_frame(&mut self, _: [u32; 2]) -> Result<(), String> {
                Ok(())
            }
            fn submit(
                &mut self,
                commands: &[threetone::render::DrawCommand],
            ) -> Result<(), String> {
                self.cleared += commands.len();
                Ok(())
            }
            fn end_frame(&mut self) -> Result<(), String> {
                Ok(())
            }
            fn submit_ui(
                &mut self,
                _: &UiDrawList,
                _: &std::collections::BTreeMap<u32, threetone::assets::TextureAsset>,
                _: [u32; 2],
            ) -> Result<(), String> {
                Err("GL UI shader unavailable".to_string())
            }
        }
        let mut app = new_app();
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let mut renderer = FailUiRenderer { cleared: 0 };
        app.render(&mut renderer);
        assert!(renderer.cleared > 0);
        assert!(app
            .model
            .console
            .entries()
            .any(|entry| entry.text.contains("ошибка отправки UI")));
        app.render(&mut renderer);
        let count = app
            .model
            .console
            .entries()
            .filter(|entry| entry.text.contains("ошибка отправки UI"))
            .count();
        assert_eq!(count, 1);
    }

    #[test]
    fn ctrl_z_and_ctrl_y_undo_redo_through_the_app_input_loop() {
        const KEY_Z: i32 = 90;
        const KEY_Y: i32 = 89;
        let mut app = new_app();
        let before = app.model.graph.node_count();
        // Empty history: Ctrl+Z is a explicit no-op with a localized warning.
        update_with(
            &mut app,
            [
                InputEvent::Key {
                    code: KEY_CTRL_LEFT,
                    state: ButtonState::Pressed,
                },
                InputEvent::Key {
                    code: KEY_Z,
                    state: ButtonState::Pressed,
                },
            ],
            0.016,
        );
        assert_eq!(app.model.graph.node_count(), before);
        assert!(app.ui.draw_list().validate().is_ok());

        assert!(app.model.add_node(crate::model::NodeKind::Gain).is_some());
        assert_eq!(app.model.graph.node_count(), before + 1);
        update_with(
            &mut app,
            [
                InputEvent::Key {
                    code: KEY_CTRL_LEFT,
                    state: ButtonState::Pressed,
                },
                InputEvent::Key {
                    code: KEY_Z,
                    state: ButtonState::Pressed,
                },
            ],
            0.016,
        );
        assert_eq!(app.model.graph.node_count(), before);
        assert_eq!(app.model.history_redo_depth(), 1);
        update_with(
            &mut app,
            [
                InputEvent::Key {
                    code: KEY_CTRL_LEFT,
                    state: ButtonState::Pressed,
                },
                InputEvent::Key {
                    code: KEY_Y,
                    state: ButtonState::Pressed,
                },
            ],
            0.016,
        );
        assert_eq!(app.model.graph.node_count(), before + 1);
        assert_eq!(app.model.history_undo_depth(), 1);
        assert!(!app.ui.draw_list().is_empty());
        assert!(app.ui.draw_list().validate().is_ok());
    }

    #[test]
    fn content_dir_resolution_and_project_path_are_absolute_or_existing() {
        let dir = default_project_dir();
        let path = dir.join(crate::model::PROJECT_MANIFEST_NAME);
        assert_eq!(
            path.file_name().and_then(|name| name.to_str()),
            Some("project.ogon")
        );
        assert_eq!(path, dir.join("project.ogon"));
        assert!(!dir.to_string_lossy().to_lowercase().contains("opencode"));
        if let Some(content) = resolve_content_dir() {
            assert!(content.is_dir());
        }
    }

    #[test]
    fn editor_ui_draws_russian_and_english_labels_without_panicking() {
        let mut app = new_app();
        assert_eq!(app.model.lang, Lang::Ru);
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        assert!(app.ui.draw_list().validate().is_ok());
        assert!(app
            .model
            .console
            .entries()
            .any(|entry| entry.text.contains("Редактор 3Tone готов")));
        // Toggle language via the model command and rebuild both locales.
        app.model.execute_command(EditorCommand::Language);
        assert_eq!(app.model.lang, Lang::En);
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        assert!(app.ui.draw_list().validate().is_ok());
        assert!(app
            .model
            .console
            .entries()
            .any(|entry| entry.text.contains("UI language: English")));
        app.model.execute_command(EditorCommand::Language);
        assert_eq!(app.model.lang, Lang::Ru);
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        assert!(app.ui.draw_list().validate().is_ok());
    }

    struct LocationRenderer {
        commands: Vec<threetone::render::DrawCommand>,
        meshes: usize,
        textures: usize,
        materials: usize,
        released: usize,
        ui_ok: bool,
    }

    impl LocationRenderer {
        fn new() -> Self {
            Self {
                commands: Vec::new(),
                meshes: 0,
                textures: 0,
                materials: 0,
                released: 0,
                ui_ok: true,
            }
        }
    }

    impl threetone::render::Renderer for LocationRenderer {
        fn begin_frame(&mut self, _: [u32; 2]) -> Result<(), String> {
            Ok(())
        }
        fn submit(&mut self, commands: &[threetone::render::DrawCommand]) -> Result<(), String> {
            self.commands.extend_from_slice(commands);
            Ok(())
        }
        fn end_frame(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn submit_ui(
            &mut self,
            _: &threetone::ui_core::UiDrawList,
            _: &std::collections::BTreeMap<u32, threetone::assets::TextureAsset>,
            _: [u32; 2],
        ) -> Result<(), String> {
            if self.ui_ok {
                Ok(())
            } else {
                Err("no ui".into())
            }
        }
        fn upload_mesh(
            &mut self,
            _: threetone::resource::ResourceHandle,
            _: &threetone::assets::MeshAsset,
        ) -> Result<(), String> {
            self.meshes += 1;
            Ok(())
        }
        fn upload_texture(
            &mut self,
            _: threetone::resource::ResourceHandle,
            _: &threetone::assets::TextureAsset,
        ) -> Result<(), String> {
            self.textures += 1;
            Ok(())
        }
        fn upload_material(
            &mut self,
            _: threetone::resource::ResourceHandle,
            _: &threetone::render::Material,
        ) -> Result<(), String> {
            self.materials += 1;
            Ok(())
        }
        fn release_resource(
            &mut self,
            _: threetone::resource::ResourceHandle,
        ) -> Result<(), String> {
            self.released += 1;
            Ok(())
        }
    }

    #[test]
    fn location_panel_and_3d_preview_use_environment_kit() {
        let mut app = new_app();
        app.model.focus_panel(Panel::Location);
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        // Entering Location workspace automatically enables the NativeScene preview.
        assert!(app.model.location.active);
        assert!(matches!(
            app.model.selection,
            SceneSelection::LocationObject(_)
        ));
        assert!(app.model.location.object_count() >= 100);
        assert!(app.ui.draw_list().validate().is_ok());
        // Returning to World disables the location preview (explicit sandbox mode).
        assert!(app.model.switch_workspace(Workspace::World));
        assert!(!app.model.location.active);
        assert!(app.model.switch_workspace(Workspace::Location));
        assert!(app.model.location.active);
        // Panel controls are reachable through model commands.
        app.model.location_generate();
        app.model.location_cycle_preset();
        app.model.location_select_step(1);
        app.model
            .location_adjust_selected(LocationParamField::Moss, 0.65);
        app.model.location_toggle_active();
        app.model.location_toggle_active();
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        assert!(app.ui.draw_list().validate().is_ok());

        let mut renderer = LocationRenderer::new();
        app.render(&mut renderer);
        assert!(renderer.meshes >= 20, "location meshes should upload");
        assert!(renderer.materials >= 15);
        assert!(renderer.textures >= 12);
        let draw_count = renderer
            .commands
            .iter()
            .filter(|command| matches!(command, threetone::render::DrawCommand::DrawIndexed { .. }))
            .count();
        assert!(draw_count >= 20, "draws: {draw_count}");
        let lightning_count = renderer
            .commands
            .iter()
            .filter(|command| matches!(command, threetone::render::DrawCommand::SetLighting(_)))
            .count();
        assert!(lightning_count >= 2, "sky + scene lighting");
        let lighting = renderer
            .commands
            .iter()
            .rev()
            .find_map(|command| match command {
                threetone::render::DrawCommand::SetLighting(lighting) => Some(**lighting),
                _ => None,
            });
        let lighting = lighting.expect("location lighting");
        // ARTBOOK dusk: warm readable ambient and warm directional light.
        assert!(lighting.ambient[0] >= 0.3);
        assert!(lighting.ambient[0] >= lighting.ambient[2]);
        assert!(lighting.direction_color[0] > lighting.direction_color[1]);
        assert!(lighting.direction_color[1] > lighting.direction_color[2]);
        assert!(lighting.direction_color[0] > 0.5 && lighting.direction_color[0] < 0.8);
        // No scene failure should be logged for a supported renderer.
        assert!(!app
            .model
            .console
            .entries()
            .any(|entry| entry.text.contains("сборка environment kit")));
        // Shutdown releases preview handles.
        app.shutdown(&mut renderer);
        assert!(renderer.released > 0);
    }

    #[test]
    fn location_save_load_commands_round_trip_ogon() {
        let mut app = new_app();
        let path = std::env::temp_dir().join(format!(
            "3tone_editor_location_cmd_{}.native.ogon",
            std::process::id()
        ));
        app.model.location.path = path.clone();
        app.model.location_cycle_preset();
        app.model.location_save();
        assert!(path.exists());
        let saved_text = std::fs::read_to_string(&path).unwrap();
        assert!(saved_text.starts_with("#!ogon version 1.0\n"));
        assert!(saved_text.contains("#!format \"3tone.native_scene.ogon\""));
        assert!(threetone::native_scene::NativeScene::from_ogon_str(&saved_text).is_ok());
        let saved_name = app
            .model
            .location
            .scene()
            .map(|scene| scene.name.clone())
            .unwrap();
        app.model.location_cycle_preset();
        assert_ne!(
            app.model.location.scene().map(|scene| scene.name.clone()),
            Some(saved_name.clone())
        );
        app.model.location_load();
        assert_eq!(
            app.model.location.scene().map(|scene| scene.name.clone()),
            Some(saved_name)
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rigging_panel_buttons_drive_model_history_batches_and_preview() {
        let mut app = new_app();
        app.model.focus_panel(Panel::Rigging);
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let content = app.find_panel_content(Panel::Rigging).unwrap();
        let buttons = rigging_top_button_rects(content, Lang::Ru);
        let click = |app: &mut EditorApp, input: &mut InputState, point: Vec2| {
            let snap = input.update([
                InputEvent::Cursor {
                    x: f64::from(point.x),
                    y: f64::from(point.y),
                },
                InputEvent::MouseButton {
                    code: MOUSE_LEFT,
                    state: ButtonState::Pressed,
                },
                InputEvent::MouseButton {
                    code: MOUSE_LEFT,
                    state: ButtonState::Released,
                },
            ]);
            app.update(0.016, &snap, [1280, 800]);
        };
        let mut input = InputState::new();
        click(&mut app, &mut input, buttons[0].center());
        assert_eq!(app.model.rigging.skeleton.len(), 2);
        assert_eq!(app.model.history_undo_depth(), 1);
        assert!(app.ui.draw_list().validate().is_ok());

        // Scrolled or single update redraw keeps the Chain button clickable.
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        click(&mut app, &mut input, buttons[1].center());
        assert_eq!(app.model.rigging.skeleton.len(), 5);
        assert_eq!(app.model.history_undo_depth(), 2);
        assert_eq!(app.model.history_batch_depth(), 0);

        click(&mut app, &mut input, buttons[3].center());
        assert!(app.model.rigging_preview().is_some());
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        assert!(app.ui.draw_list().validate().is_ok());

        // Scroll wheel over the Rigging panel is bounded and the panel still draws.
        app.rigging_scroll = 400.0;
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        assert!(app.rigging_scroll <= app.rigging_max_scroll + 1e-3);
        assert!(app.ui.draw_list().validate().is_ok());

        app.model.execute_command(EditorCommand::Language);
        app.rigging_scroll = 0.0;
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        assert_eq!(app.model.lang, Lang::En);
        assert!(app.ui.draw_list().validate().is_ok());
        assert_eq!(Panel::Rigging.title(Lang::En), "Rigging");
    }

    #[test]
    fn rigging_native_asset_discovery_is_deterministic() {
        let dir = std::env::temp_dir().join(format!("3tone_rig_scan_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("b_rigged.native.json"), "{}").unwrap();
        std::fs::write(dir.join("a_rigged.native.json"), "{}").unwrap();
        std::fs::write(dir.join("plain.native.json"), "{}").unwrap();
        let found = find_native_rig_asset(&dir).unwrap();
        assert_eq!(
            found.file_name().and_then(|name| name.to_str()),
            Some("a_rigged.native.json")
        );
        assert!(find_native_rig_asset(&dir.join("missing")).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn status_bar_layout_truncates_without_overlap() {
        let window_width = 1280.0;
        let left = [
            "КАДР/С  60.0 · 16.67 мс · 120 кадров",
            "выбор: нет",
            "масштаб графа 1.00 · тема Тёмная",
            "отмена 2/128 · повтор 0",
        ];
        let right_long = "превью скиннинга собрано: синтетический скелет/меш (хеш 0123456789abcdef) · очень_длинное_имя_проекта_редактора.native.ogon *";
        let error_long =
            "последняя ошибка: очень длинное сообщение об ошибке native-ассета, не перекрывающее статус";
        let layout = layout_status_bar(window_width, right_long, &left, Some(error_long));
        assert!(layout.right.width <= window_width * STATUS_RIGHT_MAX_FRACTION + 1e-3);
        assert!(layout.right.text.ends_with('…'));
        assert!(layout.right.x + layout.right.width <= window_width - STATUS_PADDING_X + 0.01);
        let right_limit = layout.right.x - STATUS_RIGHT_GAP + 0.01;
        let mut previous_end = 0.0_f32;
        for segment in layout.left.iter().flatten() {
            assert!(segment.width > 0.0);
            assert!(segment.x >= previous_end - 0.01);
            assert!(segment.x + segment.width <= right_limit);
            previous_end = segment.x + segment.width;
        }
        if let Some(segment) = &layout.error {
            assert!(segment.x >= previous_end - 0.01);
            assert!(segment.x + segment.width <= right_limit);
            assert!(segment.text.ends_with('…'));
        }

        let short = layout_status_bar(
            window_width,
            "готов · project.ogon",
            &left,
            Some("последняя ошибка: короткая"),
        );
        assert_eq!(short.right.text, "готов · project.ogon");
        for segment in short.left.iter().flatten().chain(short.error.iter()) {
            assert!(segment.width > 0.0);
            assert!(segment.x + segment.width <= short.right.x - STATUS_RIGHT_GAP + 0.01);
        }

        assert_eq!(fit_text_with_ellipsis("abcdef", 0.0, 11.0), "");
        assert_eq!(fit_text_with_ellipsis("abc", 1000.0, 11.0), "abc");
        let fitted = fit_text_with_ellipsis("abcdefghij", ui_font_size(11.0) * 0.56 * 4.0, 11.0);
        assert_eq!(fitted.chars().count(), 4);
        assert!(fitted.ends_with('…'));

        for width in [0.0_f32, 10.0, 40.0, 120.0, 320.0] {
            let tiny = layout_status_bar(width, right_long, &left, Some(error_long));
            for segment in tiny
                .left
                .iter()
                .flatten()
                .chain(tiny.error.iter())
                .chain(std::iter::once(&tiny.right))
            {
                assert!(segment.x.is_finite() && segment.width.is_finite());
                assert!(segment.x >= -0.01);
                assert!(segment.width >= 0.0);
                assert!(segment.x + segment.width <= width + 0.01);
            }
        }
    }

    #[test]
    fn rigging_button_flow_wraps_within_narrow_panel() {
        let labels = [
            "Назначить",
            "Покрасить",
            "Нормализовать",
            "Авто-веса",
            "Очистить",
        ];
        let content = Rect::new(Vec2::new(0.0, 0.0), Vec2::new(160.0, 400.0)).unwrap();
        let (rects, next_y) =
            layout_button_flow(&labels, 8.0, 40.0, 152.0, content, 10.0, 14.0, 64.0, 19.0);
        assert_eq!(rects.len(), labels.len());
        assert!(
            next_y > 40.0 + 19.0,
            "buttons should wrap on a narrow panel"
        );
        let mut row_ys: Vec<i32> = Vec::new();
        for rect in &rects {
            assert!(rect.min.x >= 8.0 - 0.01);
            assert!(rect.max.x <= 152.0 + 0.01);
            assert!(rect.min.y >= 40.0 - 0.01);
            assert!(rect.max.y <= next_y + 0.01);
            let row = (rect.min.y * 10.0).round() as i32;
            if row_ys.last() != Some(&row) {
                assert!(!row_ys.contains(&row));
                row_ys.push(row);
            }
            if let Some(previous) = rects
                .iter()
                .find(|other| other.min.y == rect.min.y && other.min.x < rect.min.x)
            {
                assert!(previous.max.x <= rect.min.x + 0.01);
            } else {
                assert!((rect.min.x - 8.0).abs() <= 0.01);
            }
        }
        assert!(row_ys.len() > 1);

        let wide = Rect::new(Vec2::new(0.0, 0.0), Vec2::new(560.0, 400.0)).unwrap();
        let (wide_rects, _) =
            layout_button_flow(&labels, 8.0, 40.0, 552.0, wide, 10.0, 14.0, 64.0, 19.0);
        assert!(wide_rects.iter().all(|rect| rect.min.y == 40.0));
        assert!(wide_rects.iter().all(|rect| rect.max.x <= 552.0 + 0.01));

        for width in [40.0_f32, 80.0, 120.0] {
            let tiny = Rect::new(Vec2::new(0.0, 0.0), Vec2::new(width, 400.0)).unwrap();
            let (tiny_rects, tiny_next) = layout_button_flow(
                &labels,
                8.0,
                40.0,
                (width - 8.0).max(8.0),
                tiny,
                10.0,
                14.0,
                64.0,
                19.0,
            );
            assert_eq!(tiny_rects.len(), labels.len());
            for rect in &tiny_rects {
                assert!(rect.min.x >= 8.0 - 0.01);
                assert!(rect.max.x <= (width - 8.0).max(8.0) + 0.01);
                assert!(rect.max.y <= tiny_next + 0.01);
            }
        }
    }

    #[test]
    fn rigging_panel_renders_at_narrow_window_sizes() {
        let mut app = new_app();
        app.model.focus_panel(Panel::Rigging);
        for size in [[720, 480], [1024, 640], [1280, 800]] {
            app.update(0.016, &InputSnapshot::default(), size);
            assert!(app.ui.draw_list().validate().is_ok());
        }
        app.model.rigging_use_synthetic_preview().unwrap();
        app.update(0.016, &InputSnapshot::default(), [720, 480]);
        assert!(app.ui.draw_list().validate().is_ok());
    }

    fn assert_rects_do_not_overlap(rects: &[Rect], context: &str) {
        for (index, rect) in rects.iter().enumerate() {
            for other in rects.iter().skip(index + 1) {
                let overlap = rect.intersection(*other);
                assert!(
                    overlap.map_or(true, |intersection| {
                        intersection.width() <= 0.01 || intersection.height() <= 0.01
                    }),
                    "{context}: {rect:?} overlaps {other:?}"
                );
            }
        }
    }

    #[test]
    fn top_bar_and_menu_layouts_are_compact_and_non_overlapping() {
        assert!(TOOLBAR_HEIGHT <= 32.0);
        for width in [1024.0_f32, 1280.0] {
            let height = if width < 1100.0 { 640.0 } else { 800.0 };
            for lang in [Lang::Ru, Lang::En] {
                let layout = layout_top_bar(width, lang);
                assert_eq!(layout.brand.min.y, TOP_BAR_BUTTON_Y);
                assert_eq!(layout.project.min.y, TOP_BAR_BUTTON_Y);
                assert!(layout.project.width() > 0.0);
                assert!(layout.save.width() > 0.0);
                assert!(layout.undo.width() > 0.0);
                assert!(layout.redo.width() > 0.0);
                assert!(layout.run.width() > 0.0);
                assert!(layout.search.width() > 0.0);
                assert!(layout.commands.width() > 0.0);
                assert!(layout.lang.width() > 0.0);
                assert_eq!(layout.workspaces.len(), Workspace::ALL.len());
                assert!(layout.workspaces.iter().all(|rect| rect.width() > 0.0));
                let mut ordered = vec![
                    layout.brand,
                    layout.project,
                    layout.save,
                    layout.undo,
                    layout.redo,
                    layout.run,
                    layout.search,
                    layout.commands,
                ];
                ordered.extend_from_slice(&layout.workspaces);
                ordered.push(layout.lang);
                let mut previous_right = 0.0_f32;
                for rect in &ordered {
                    assert!(rect.min.is_finite() && rect.max.is_finite());
                    assert!(rect.min.x >= 0.0 && rect.max.x <= width + 0.01);
                    assert!(rect.min.y >= 0.0 && rect.max.y <= TOOLBAR_HEIGHT + 0.01);
                    assert!(
                        rect.min.x >= previous_right - 0.01,
                        "order overlap at width {width}: {rect:?}"
                    );
                    previous_right = rect.max.x;
                }
                assert!(previous_right <= width - 7.99);
                assert_rects_do_not_overlap(&ordered, "top bar");
                let window_size = Vec2::new(width, height);
                for (anchor, menu) in [
                    (
                        layout.project,
                        layout_project_menu(layout.project, window_size, lang),
                    ),
                    (
                        layout.commands,
                        layout_commands_menu(layout.commands, window_size, lang),
                    ),
                ] {
                    assert!(menu.rect.width() > 0.0 && menu.rect.height() > 0.0);
                    assert!(menu.rect.min.x >= 0.0 && menu.rect.max.x <= width + 0.01);
                    assert!(menu.rect.min.y >= TOOLBAR_HEIGHT);
                    assert!(menu.rect.max.y <= height - STATUS_HEIGHT + 0.01);
                    assert!(menu.rect.min.x <= anchor.max.x);
                    assert!(!menu.buttons.is_empty());
                    for button in &menu.buttons {
                        assert!(button.rect.width() > 0.0);
                        assert!(button.rect.min.x >= menu.rect.min.x - 0.01);
                        assert!(button.rect.max.x <= menu.rect.max.x + 0.01);
                        assert!(button.rect.min.y >= menu.rect.min.y - 0.01);
                        assert!(button.rect.max.y <= menu.rect.max.y + 0.01);
                    }
                    let rects: Vec<Rect> = menu.buttons.iter().map(|button| button.rect).collect();
                    assert_rects_do_not_overlap(&rects, "menu");
                }
                let palette = layout_search_palette(layout.search, window_size, lang, &[]);
                assert!(palette.rect.width() > 0.0 && palette.rect.height() > 0.0);
                assert!(palette.input.min.x >= palette.rect.min.x);
                assert!(palette.input.max.x <= palette.rect.max.x);
                assert!(palette.input.min.y >= palette.rect.min.y);
                assert!(palette.input.max.y <= palette.rect.max.y);
                assert!(palette.empty.is_some());
                assert!(palette.rect.min.y >= TOOLBAR_HEIGHT);
                assert!(palette.rect.max.y <= height - STATUS_HEIGHT + 0.01);
            }
        }
        let tiny = layout_top_bar(40.0, Lang::Ru);
        let mut tiny_rects = vec![
            tiny.brand,
            tiny.project,
            tiny.save,
            tiny.undo,
            tiny.redo,
            tiny.run,
            tiny.search,
            tiny.commands,
            tiny.lang,
        ];
        tiny_rects.extend_from_slice(&tiny.workspaces);
        for rect in tiny_rects {
            assert!(rect.min.is_finite() && rect.max.is_finite());
            assert!(rect.min.x >= 0.0 && rect.max.x <= 40.0 + 0.01);
        }
    }

    #[test]
    fn animation_workspace_renders_and_interacts_ru_en() {
        let path =
            std::env::temp_dir().join(format!("3tone_app_anim_ui_{}.ogon", std::process::id()));
        let mut app = EditorApp::new(path, None, [1280, 800]).unwrap();
        for lang in [crate::lang::Lang::Ru, crate::lang::Lang::En] {
            app.model.lang = lang;
            assert!(
                app.model.workspace == Workspace::Animation
                    || app.model.switch_workspace(Workspace::Animation)
            );
            for size in [[1024_u32, 640], [1280, 800]] {
                app.update(0.016, &InputSnapshot::default(), size);
                assert!(
                    app.ui.draw_list().validate().is_ok(),
                    "validate failed lang={:?} size={:?}",
                    lang,
                    size
                );
                assert!(!app.ui.draw_list().is_empty());
            }
            // Exercise interaction logic (model-level) and render again.
            app.model.animation.scrub_to(0.5);
            assert!((app.model.animation.playhead_s - 0.5).abs() < 1e-9);
            assert!(app.model.animation.select_key_by_time(0, 0.0, 0.1));
            let before = app.model.animation.tracks[0].key_count();
            app.model.animation.duplicate_selected_key_to_playhead(lang);
            assert!(app.model.animation.tracks[0].key_count() >= before);
            app.model.animation.cycle_selected_key_interpolation(lang);
            app.model.animation.nudge_selected_key_value(5.0, lang);
            app.model.animation.nudge_selected_key_time(0.01, lang);
            app.model.animation.jump_next_key(lang);
            app.model.animation.jump_prev_key(lang);
            app.model.animation.jump_start();
            app.model.animation.jump_end();
            app.model.animation.step_frame(-1);
            app.model.animation.step_frame(1);
            // events: ensure there is at least one and jump
            app.model.animation.add_event_at_playhead(lang);
            app.model.animation.jump_next_event(lang);
            app.model.animation.jump_prev_event(lang);
            app.update(0.016, &InputSnapshot::default(), [1024, 640]);
            assert!(app.ui.draw_list().validate().is_ok());
            app.update(0.016, &InputSnapshot::default(), [1280, 800]);
            assert!(app.ui.draw_list().validate().is_ok());
        }
    }

    #[test]
    fn workbench_renders_responsively_at_1024x640_and_1280x800() {
        let path =
            std::env::temp_dir().join(format!("3tone_app_responsive_{}.ogon", std::process::id()));
        let mut app = EditorApp::new(path, None, [1280, 800]).unwrap();
        for size in [[1024_u32, 640], [1280, 800]] {
            let width = size[0] as f32;
            let height = size[1] as f32;
            for workspace in Workspace::ALL {
                let _ = app.model.switch_workspace(workspace);
                app.update(0.016, &InputSnapshot::default(), size);
                assert!(app.ui.draw_list().validate().is_ok());
                assert!(!app.ui.draw_list().is_empty());
                assert_eq!(app.dock_viewport.min.y, TOOLBAR_HEIGHT);
                assert!((app.dock_viewport.max.y - (height - STATUS_HEIGHT)).abs() < 0.01);
                assert_eq!(app.dock_viewport.min.x, 0.0);
                assert!((app.dock_viewport.max.x - width).abs() < 0.01);
                assert!(app.dock_viewport.min.y >= TOOLBAR_HEIGHT);
                assert!(app.dock_viewport.max.y <= height - STATUS_HEIGHT + 0.01);
                let placements = app.model.dock.layout().layout(app.dock_viewport).unwrap();
                for (index, placement) in placements.iter().enumerate() {
                    assert!(
                        app.dock_viewport.contains_rect(placement.rect),
                        "placement {placement:?} outside dock viewport"
                    );
                    for other in placements.iter().skip(index + 1) {
                        let overlap = placement.rect.intersection(other.rect);
                        assert!(
                            overlap.map_or(true, |intersection| {
                                intersection.width() <= 0.01 || intersection.height() <= 0.01
                            }),
                            "overlapping placements {placement:?} and {other:?}"
                        );
                    }
                }
                if let Some(viewport) = app.viewport_content_rect {
                    assert!(app.dock_viewport.contains_rect(viewport));
                    if matches!(workspace, Workspace::World | Workspace::Location) {
                        assert!(
                            viewport.width() >= width * 0.55 - 0.01,
                            "viewport {} / {}",
                            viewport.width(),
                            width
                        );
                    }
                    assert!(viewport.max.y <= height - STATUS_HEIGHT + 0.01);
                }
            }
        }
        assert!(app.model.switch_workspace(Workspace::World));
        for size in [[1024_u32, 640], [1280, 800]] {
            app.update(0.016, &InputSnapshot::default(), size);
            let (control, collapsed) =
                bottom_control_rect(app.model.dock.layout(), app.dock_viewport, false).unwrap();
            assert!(!collapsed);
            assert!(app.dock_viewport.contains_rect(control));
            let open_viewport = app.viewport_content_rect.unwrap();
            assert!(app.model.toggle_bottom_panel());
            app.update(0.016, &InputSnapshot::default(), size);
            assert!(app.model.bottom_collapsed);
            let (expand, collapsed) = bottom_control_rect(
                app.model.dock.layout(),
                app.dock_viewport,
                app.model.bottom_collapsed,
            )
            .unwrap();
            assert!(collapsed);
            assert!(app.dock_viewport.contains_rect(expand));
            assert!(app.ui.draw_list().validate().is_ok());
            let collapsed_viewport = app.viewport_content_rect.unwrap();
            assert!(collapsed_viewport.height() > open_viewport.height());
            assert!(app.model.toggle_bottom_panel());
            app.update(0.016, &InputSnapshot::default(), size);
            assert!(!app.model.bottom_collapsed);
            assert!(app.ui.draw_list().validate().is_ok());
        }
    }

    #[test]
    fn outliner_viewport_chrome_and_top_menu_interactions_work_through_app() {
        let mut app = new_app();
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let mut input = InputState::new();
        let outliner = app.find_panel_content(Panel::Outliner).unwrap();
        let list = outliner_list_rect(outliner);
        // Second row is the first Outliner item below the group header.
        let row_point = Vec2::new(list.min.x + 40.0, list.min.y + OUTLINER_GROUP_HEIGHT + 10.0);
        click_at(&mut app, &mut input, row_point, [1280, 800]);
        assert_eq!(app.model.selection, SceneSelection::SandboxObject);
        assert_eq!(
            app.viewport_overlay_hook().selection,
            SceneSelection::SandboxObject
        );
        assert!(app.viewport_overlay_hook().content_rect.is_some());

        // Viewport tool strip updates the T-222 hook fields.
        let viewport = app.find_panel_content(Panel::Viewport).unwrap();
        let s = Lang::Ru.s();
        let chrome = layout_viewport_chrome(
            viewport,
            Lang::Ru,
            s.location_toggle_on,
            app.model.transform_space,
        );
        let move_point = chrome
            .tools
            .iter()
            .find(|button| button.control == ViewportControl::Tool(ViewportTool::Move))
            .map(|button| button.rect.center())
            .unwrap();
        click_at(&mut app, &mut input, move_point, [1280, 800]);
        assert_eq!(app.model.viewport_tool, ViewportTool::Move);
        assert_eq!(app.viewport_overlay_hook().tool, ViewportTool::Move);
        let chrome = layout_viewport_chrome(
            viewport,
            Lang::Ru,
            s.location_toggle_on,
            app.model.transform_space,
        );
        let space_point = chrome
            .tools
            .iter()
            .find(|button| button.control == ViewportControl::Space)
            .map(|button| button.rect.center())
            .unwrap();
        click_at(&mut app, &mut input, space_point, [1280, 800]);
        assert_eq!(app.model.transform_space, TransformSpace::Local);
        let chrome = layout_viewport_chrome(
            viewport,
            Lang::Ru,
            s.location_toggle_on,
            app.model.transform_space,
        );
        let snap_point = chrome
            .tools
            .iter()
            .find(|button| button.control == ViewportControl::Snap)
            .map(|button| button.rect.center())
            .unwrap();
        click_at(&mut app, &mut input, snap_point, [1280, 800]);
        assert!(app.model.snap_enabled);

        // Commands menu opens and executes secondary commands.
        let bar = layout_top_bar(1280.0, Lang::Ru);
        click_at(&mut app, &mut input, bar.commands.center(), [1280, 800]);
        assert_eq!(app.top_menu, TopMenuMode::Commands);
        assert!(app.ui.draw_list().validate().is_ok());
        let menu = layout_commands_menu(bar.commands, Vec2::new(1280.0, 800.0), Lang::Ru);
        let theme_point = menu
            .buttons
            .iter()
            .find(|button| button.action == TopMenuAction::Command(EditorCommand::Theme))
            .map(|button| button.rect.center())
            .unwrap();
        let before_theme = app.model.theme;
        click_at(&mut app, &mut input, theme_point, [1280, 800]);
        assert_ne!(app.model.theme, before_theme);
        assert_eq!(app.top_menu, TopMenuMode::Closed);
        assert!(app.ui.draw_list().validate().is_ok());
    }

    #[test]
    fn global_search_palette_navigates_across_workspaces_and_project_menu_resets_layout() {
        let mut app = new_app();
        app.model.set_language(Lang::En);
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let mut input = InputState::new();
        let bar = layout_top_bar(1280.0, Lang::En);
        click_at(&mut app, &mut input, bar.search.center(), [1280, 800]);
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        assert_eq!(app.top_menu, TopMenuMode::Search);
        assert!(app.model.global_search_active);
        assert!(app.ui.draw_list().validate().is_ok());
        // Type "cube" into the search palette.
        for code in [67, 85, 66, 69] {
            let snapshot = InputState::new().update([InputEvent::Key {
                code,
                state: ButtonState::Pressed,
            }]);
            app.update(0.016, &snapshot, [1280, 800]);
        }
        assert_eq!(app.model.global_search, "cube");
        assert!(app.ui.draw_list().validate().is_ok());
        let results = app.model.global_search_results(Lang::En);
        let palette =
            layout_search_palette(bar.search, Vec2::new(1280.0, 800.0), Lang::En, &results);
        let cube_index = app
            .model
            .content
            .items
            .iter()
            .position(|item| item.builtin == Some(crate::model::BuiltinAsset::CubeMesh))
            .unwrap();
        let palette_index = palette
            .results
            .iter()
            .position(|entry| entry.action == crate::model::SearchAction::SelectContent(cube_index))
            .unwrap();
        click_at(
            &mut app,
            &mut input,
            palette.results[palette_index].rect.center(),
            [1280, 800],
        );
        assert_eq!(app.model.workspace, Workspace::Assets);
        assert_eq!(app.model.content.selected, Some(cube_index));
        assert_eq!(app.top_menu, TopMenuMode::Closed);
        assert!(!app.model.global_search_active);
        assert!(app.ui.draw_list().validate().is_ok());

        // Project menu: reset layout restores the Assets workspace default.
        app.model.close_panel(Panel::Inspector);
        assert!(!app.model.dock.layout().is_open(Panel::Inspector.id()));
        let bar = layout_top_bar(1280.0, Lang::En);
        click_at(&mut app, &mut input, bar.project.center(), [1280, 800]);
        assert_eq!(app.top_menu, TopMenuMode::Project);
        let project_menu = layout_project_menu(bar.project, Vec2::new(1280.0, 800.0), Lang::En);
        let reset_point = project_menu
            .buttons
            .iter()
            .find(|button| button.action == TopMenuAction::ResetLayout)
            .map(|button| button.rect.center())
            .unwrap();
        click_at(&mut app, &mut input, reset_point, [1280, 800]);
        assert_eq!(app.top_menu, TopMenuMode::Closed);
        assert!(app.model.dock.layout().is_open(Panel::Inspector.id()));
        assert!(app.ui.draw_list().validate().is_ok());

        // Ctrl+F opens the palette and Escape closes it without quitting.
        let snapshot = InputState::new().update([
            InputEvent::Key {
                code: KEY_CTRL_LEFT,
                state: ButtonState::Pressed,
            },
            InputEvent::Key {
                code: 70,
                state: ButtonState::Pressed,
            },
        ]);
        app.update(0.016, &snapshot, [1280, 800]);
        assert_eq!(app.top_menu, TopMenuMode::Search);
        assert!(app.model.global_search_active);
        let snapshot = InputState::new().update([InputEvent::Key {
            code: 256,
            state: ButtonState::Pressed,
        }]);
        app.update(0.016, &snapshot, [1280, 800]);
        assert_eq!(app.top_menu, TopMenuMode::Closed);
        assert!(!app.model.global_search_active);
        assert!(!app.model.quit);
    }

    #[test]
    fn ellipsis_truncates_long_project_and_viewport_chrome_stays_inside() {
        let mut app = new_app();
        app.model.project_dir = std::env::temp_dir()
            .join("очень_длинное_название_проекта_редактора_3tone_workbench_redesign");
        app.model.dirty = true;
        app.update(0.016, &InputSnapshot::default(), [1024, 640]);
        assert!(app.ui.draw_list().validate().is_ok());
        let layout = layout_top_bar(1024.0, Lang::Ru);
        assert!(layout.project.width() > 0.0);
        let label = top_bar_project_label(&app.model, Lang::Ru);
        let fitted = fit_text_with_ellipsis(&label, layout.project.width() - 2.0, 11.0);
        assert!(fitted.ends_with('…'));
        assert!(approx_text_width(&fitted, 11.0) <= layout.project.width() - 2.0 + 0.01);
        assert_eq!(
            fit_text_with_ellipsis("abcdef", ui_font_size(11.0) * 0.56 * 4.0, 11.0),
            "abc…"
        );
        for content_rect in [
            Rect::new(Vec2::new(100.0, 100.0), Vec2::new(360.0, 220.0)).unwrap(),
            Rect::new(Vec2::new(0.0, 0.0), Vec2::new(735.0, 544.0)).unwrap(),
        ] {
            let chrome = layout_viewport_chrome(
                content_rect,
                Lang::Ru,
                "Показать локацию",
                TransformSpace::World,
            );
            let mut rects: Vec<Rect> = Vec::new();
            if let Some(rect) = chrome.scene_bar {
                assert!(content_rect.contains_rect(rect));
                rects.push(rect);
            }
            if let Some(rect) = chrome.location_toggle {
                assert!(content_rect.contains_rect(rect));
                rects.push(rect);
            }
            for tool in &chrome.tools {
                assert!(content_rect.contains_rect(tool.rect));
                rects.push(tool.rect);
            }
            for (index, rect) in rects.iter().enumerate() {
                for other in rects.iter().skip(index + 1) {
                    assert!(!rect.intersects(*other));
                }
            }
        }
        // Very narrow panels hide overlay controls instead of clipping.
        let tiny = Rect::new(Vec2::new(0.0, 0.0), Vec2::new(70.0, 40.0)).unwrap();
        let chrome =
            layout_viewport_chrome(tiny, Lang::Ru, "Показать локацию", TransformSpace::World);
        assert!(chrome.scene_bar.is_none());
        assert!(chrome.location_toggle.is_none());
        assert!(chrome.tools.is_empty());
    }

    #[test]
    fn bottom_tool_dock_click_collapses_expands_and_all_workspace_inspectors_draw() {
        let mut app = new_app();
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let mut input = InputState::new();
        let (collapse_rect, collapsed) =
            bottom_control_rect(app.model.dock.layout(), app.dock_viewport, false).unwrap();
        assert!(!collapsed);
        click_at(&mut app, &mut input, collapse_rect.center(), [1280, 800]);
        assert!(app.model.bottom_collapsed);
        for panel in Panel::BOTTOM_TABS {
            assert!(!app.model.dock.layout().is_open(panel.id()));
        }
        assert!(app.ui.draw_list().validate().is_ok());
        let (expand_rect, collapsed) = bottom_control_rect(
            app.model.dock.layout(),
            app.dock_viewport,
            app.model.bottom_collapsed,
        )
        .unwrap();
        assert!(collapsed);
        click_at(&mut app, &mut input, expand_rect.center(), [1280, 800]);
        assert!(!app.model.bottom_collapsed);
        for panel in Panel::BOTTOM_TABS {
            assert!(app.model.dock.layout().is_open(panel.id()));
        }
        assert!(app.ui.draw_list().validate().is_ok());

        // Every workspace inspector context renders at both reference sizes.
        for size in [[1024_u32, 640], [1280, 800]] {
            for workspace in Workspace::ALL {
                let _ = app.model.switch_workspace(workspace);
                app.update(0.016, &InputSnapshot::default(), size);
                assert!(
                    app.ui.draw_list().validate().is_ok(),
                    "draw invalid for {workspace:?} at {size:?}"
                );
                assert!(!app.ui.draw_list().is_empty());
            }
        }
    }

    #[test]
    fn resize_1280_to_1024_recomputes_geometry_top_bar_and_all_workspaces() {
        let mut app = new_app();
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let wide_viewport = app.find_panel_content(Panel::Viewport).unwrap();
        // Live resize down to 1024x640 must fit top bar, 3-column workbench and
        // status bar without stale 1280x800 coordinates.
        app.update(0.016, &InputSnapshot::default(), [1024, 640]);
        let bar = layout_top_bar(1024.0, Lang::Ru);
        assert!(bar.brand.width() > 0.0);
        assert!(bar.project.width() > 0.0);
        assert!(bar.save.width() > 0.0 && bar.search.width() > 0.0 && bar.commands.width() > 0.0);
        assert!(bar.workspaces.iter().all(|rect| rect.width() > 0.0));
        assert!(bar.workspaces.iter().all(|rect| rect.max.x <= 1024.01));
        assert!(app.dock_viewport.min.y >= TOOLBAR_HEIGHT);
        assert!(app.dock_viewport.max.y <= 640.0 - STATUS_HEIGHT + 0.01);
        let outliner = app.find_panel_content(Panel::Outliner).unwrap();
        let viewport = app.find_panel_content(Panel::Viewport).unwrap();
        let inspector = app.find_panel_content(Panel::Inspector).unwrap();
        assert!(outliner.width() >= 185.0);
        assert!(viewport.width() >= 1024.0 * 0.55 - 0.01);
        assert!(inspector.width() >= 245.0 && inspector.width() <= 310.0);
        assert!(viewport.width() < wide_viewport.width());
        assert!(app.ui.draw_list().validate().is_ok());

        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let restored_viewport = app.find_panel_content(Panel::Viewport).unwrap();
        assert!(restored_viewport.width() >= 1280.0 * 0.55 - 0.01);
        assert!(restored_viewport.width() > viewport.width());
        assert!(app.ui.draw_list().validate().is_ok());

        for size in [[1024_u32, 640], [1280, 800]] {
            for workspace in Workspace::ALL {
                let _ = app.model.switch_workspace(workspace);
                app.update(0.016, &InputSnapshot::default(), size);
                assert!(app.ui.draw_list().validate().is_ok());
                let placements = app.model.dock.layout().layout(app.dock_viewport).unwrap();
                assert!(!placements.is_empty());
                for (index, placement) in placements.iter().enumerate() {
                    assert!(placement.rect.width() > 1.0 && placement.rect.height() > 1.0);
                    assert!(
                        app.dock_viewport.contains_rect(placement.rect),
                        "{workspace:?} {size:?}: {placement:?} outside {:?}",
                        app.dock_viewport
                    );
                    for other in placements.iter().skip(index + 1) {
                        let overlap = placement.rect.intersection(other.rect);
                        assert!(overlap
                            .map_or(true, |hit| { hit.width() <= 0.01 || hit.height() <= 0.01 }));
                    }
                }
            }
        }
    }

    #[test]
    fn rigging_weight_and_top_labels_fit_without_ellipsis() {
        let s = Lang::Ru.s();
        let top_labels = [
            s.rigging_add_joint,
            s.rigging_add_chain,
            s.rigging_validate,
            s.rigging_synthetic,
            s.rigging_native,
        ];
        let weight_labels = [
            s.rigging_assign,
            s.rigging_paint,
            s.rigging_normalize,
            s.rigging_auto_weights,
            s.rigging_clear_weights,
        ];
        for size in [[1024_u32, 640], [1280, 800]] {
            let mut app = new_app();
            let _ = app.model.switch_workspace(Workspace::Rigging);
            app.update(0.016, &InputSnapshot::default(), size);
            let content = app.find_panel_content(Panel::Rigging).unwrap();
            assert!(content.width() >= 320.0);
            let x = content.min.x + 8.0;
            let right = (content.max.x - 8.0).max(x);
            let top = layout_rigging_top_buttons(content.min.y + 22.0, content, Lang::Ru).0;
            for (label, rect) in top_labels.iter().zip(top.iter()) {
                let fitted = fit_text_wide(label, (rect.width() - 4.0).max(0.0), 11.0);
                assert_eq!(fitted, *label, "top label truncated: {label} in {rect:?}");
            }
            let (weights, _) = layout_button_flow(
                &weight_labels,
                x,
                content.min.y + 160.0,
                right,
                content,
                11.0,
                16.0,
                64.0,
                20.0,
            );
            for (label, rect) in weight_labels.iter().zip(weights.iter()) {
                let fitted = fit_text_wide(label, (rect.width() - 4.0).max(0.0), 11.0);
                assert_eq!(
                    fitted, *label,
                    "weight label truncated: {label} in {rect:?}"
                );
            }
        }
    }

    #[test]
    fn outliner_ellipsis_and_repeated_selection_logging() {
        let mut app = new_app();
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let mut input = InputState::new();
        let outliner = app.find_panel_content(Panel::Outliner).unwrap();
        let list = outliner_list_rect(outliner);
        let row_point = Vec2::new(list.min.x + 40.0, list.min.y + OUTLINER_GROUP_HEIGHT + 10.0);
        click_at(&mut app, &mut input, row_point, [1280, 800]);
        let count_selection_logs = |app: &EditorApp| {
            app.model
                .console
                .entries()
                .filter(|entry| entry.text.contains("выбрано:"))
                .count()
        };
        assert_eq!(count_selection_logs(&app), 1);
        // Repeat click on the already selected row and resizes must not spam logs.
        click_at(&mut app, &mut input, row_point, [1280, 800]);
        assert_eq!(count_selection_logs(&app), 1);
        app.update(0.016, &InputSnapshot::default(), [1024, 640]);
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        assert_eq!(count_selection_logs(&app), 1);
        assert!(app.ui.draw_list().validate().is_ok());

        let long = "очень_длинный_идентификатор_объекта_локации_для_проверки_обрезки";
        let fitted = fit_text_wide(long, 120.0, 10.5);
        assert!(fitted.ends_with('…'));
        assert!(text_width_est(&fitted, 10.5) <= 120.0 + 0.01);
        if let Some(scene) = app.model.location.scene.as_mut() {
            if let Some(object) = scene.objects.first_mut() {
                object.id = long.to_string();
            }
        }
        let _ = app.model.switch_workspace(Workspace::Location);
        app.update(0.016, &InputSnapshot::default(), [1024, 640]);
        assert!(app.ui.draw_list().validate().is_ok());
    }

    fn install_app_synthetic_scene(app: &mut EditorApp) {
        use threetone::environment_kit::{KitParams, SceneLayer};
        let object = threetone::native_scene::NativeObject {
            id: "app_crate".to_string(),
            module: threetone::environment_kit::KitModuleId::ArdenCrate,
            material: None,
            transform: threetone::ga::Motor::translation(0.0, 0.0, 0.0).unwrap(),
            layer: SceneLayer::Props,
            collider: None,
            params: KitParams {
                seed: 7,
                scale: 1.0,
                variant: 0,
                moss: 0.0,
                glow: 1.0,
            },
        };
        let scene = threetone::native_scene::NativeScene {
            name: "App synthetic".to_string(),
            seed: 1,
            materials: Vec::new(),
            objects: vec![object],
            lights: Vec::new(),
            particles: Vec::new(),
            terrain: None,
            sky: None,
            lighting: None,
            waters: Vec::new(),
            dynamics: Vec::new(),
        };
        app.model.location.scene = Some(scene);
        app.model.location.selected = 0;
        app.model.location.revision = app.model.location.revision.wrapping_add(1).max(1);
        app.model.selection = SceneSelection::None;
        app.model.viewport.yaw = 0.0;
        app.model.viewport.pitch = 0.0;
        app.model.viewport.distance = 6.0;
        app.model.viewport.target = [0.0, 0.0, 0.0];
    }

    fn press_key(app: &mut EditorApp, code: i32, size: [u32; 2]) {
        let snapshot = InputState::new().update([InputEvent::Key {
            code,
            state: ButtonState::Pressed,
        }]);
        app.update(0.016, &snapshot, size);
    }

    #[test]
    fn viewport_direct_manipulation_pick_shortcuts_and_drag_cancel_work_through_app() {
        let mut app = new_app();
        install_app_synthetic_scene(&mut app);
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let viewport = app.find_panel_content(Panel::Viewport).unwrap();
        let projector = ViewProjector::new(viewport, &app.model.viewport).unwrap();
        let target = projector.project([0.0, 0.0, 0.0]).unwrap().screen;
        assert!(viewport.contains(target));
        let mut input = InputState::new();
        let yaw_before = app.model.viewport.yaw;
        click_at(&mut app, &mut input, target, [1280, 800]);
        assert_eq!(app.model.selection, SceneSelection::LocationObject(0));
        assert_eq!(app.model.selected_location_index(), Some(0));
        assert_eq!(app.model.viewport.yaw, yaw_before, "LMB must not orbit");
        assert!(app.ui.draw_list().validate().is_ok());
        // Hover highlight is tracked without changing selection.
        let hover_snapshot = InputState::new().update([InputEvent::Cursor {
            x: f64::from(target.x),
            y: f64::from(target.y),
        }]);
        app.update(0.016, &hover_snapshot, [1280, 800]);
        assert_eq!(app.model.hovered_object(), Some(0));

        // Q/W/E/R tool shortcuts and L local/global toggle.
        press_key(&mut app, 87, [1280, 800]);
        assert_eq!(app.model.viewport_tool, ViewportTool::Move);
        press_key(&mut app, 69, [1280, 800]);
        assert_eq!(app.model.viewport_tool, ViewportTool::Rotate);
        press_key(&mut app, 82, [1280, 800]);
        assert_eq!(app.model.viewport_tool, ViewportTool::Scale);
        press_key(&mut app, 81, [1280, 800]);
        assert_eq!(app.model.viewport_tool, ViewportTool::Select);
        press_key(&mut app, 76, [1280, 800]);
        assert_eq!(app.model.transform_space, TransformSpace::Local);
        press_key(&mut app, 76, [1280, 800]);
        assert_eq!(app.model.transform_space, TransformSpace::World);
        assert!(app.ui.draw_list().validate().is_ok());

        // App-level LMB gizmo drag updates live and Escape restores state.
        press_key(&mut app, 87, [1280, 800]);
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let viewport = app.find_panel_content(Panel::Viewport).unwrap();
        let frame = app.model.selected_gizmo_frame(viewport).unwrap();
        let tip = frame.axis_tips[GizmoAxis::X.index()];
        let (screen_axis, _) = frame.axis_screen(GizmoAxis::X).unwrap();
        let press = InputState::new().update([
            InputEvent::Cursor {
                x: f64::from(tip.x),
                y: f64::from(tip.y),
            },
            InputEvent::MouseButton {
                code: MOUSE_LEFT,
                state: ButtonState::Pressed,
            },
        ]);
        app.update(0.016, &press, [1280, 800]);
        assert!(app.model.viewport_drag_active());
        let moved_point = tip + screen_axis * 90.0;
        let moved = InputState::new().update([InputEvent::Cursor {
            x: f64::from(moved_point.x),
            y: f64::from(moved_point.y),
        }]);
        app.update(0.016, &moved, [1280, 800]);
        let live_position = app.model.selection_transform().unwrap().position;
        assert!(live_position[0] > 0.0);
        assert!(app.ui.draw_list().validate().is_ok());
        let escape = InputState::new().update([InputEvent::Key {
            code: KEY_ESCAPE,
            state: ButtonState::Pressed,
        }]);
        app.update(0.016, &escape, [1280, 800]);
        assert!(!app.model.quit);
        assert!(!app.model.viewport_drag_active());
        let restored = app.model.selection_transform().unwrap().position;
        assert!(restored[0].abs() < 1.0e-5);
        assert!(app.ui.draw_list().validate().is_ok());
    }

    #[test]
    fn inspector_transform_steppers_edit_selected_object_and_sync() {
        let mut app = new_app();
        install_app_synthetic_scene(&mut app);
        assert!(app
            .model
            .select_scene_selection(SceneSelection::LocationObject(0)));
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let content = app.find_panel_content(Panel::Inspector).unwrap();
        let row_base = content.min.y + 8.0 + 12.5 * 1.38 + 2.0 + 19.0;
        let right = content.max.x - 10.0;
        let plus = |row: usize| Vec2::new(right - 10.0, row_base + row as f32 * 21.0 + 9.0);
        let minus = |row: usize| Vec2::new(right - 32.0, row_base + row as f32 * 21.0 + 9.0);
        let mut input = InputState::new();
        let before = app.model.selection_transform().unwrap();
        // Row 0: position X (+0.25); row 3: rotation X (+15 deg);
        // row 6: uniform scale (+0.05).
        click_at(&mut app, &mut input, plus(0), [1280, 800]);
        let after_pos = app.model.selection_transform().unwrap();
        assert!((after_pos.position[0] - before.position[0] - 0.25).abs() < 1.0e-4);
        click_at(&mut app, &mut input, plus(3), [1280, 800]);
        let after_rot = app.model.selection_transform().unwrap();
        assert!((after_rot.rotation_deg[0] - before.rotation_deg[0] - 15.0).abs() < 0.2);
        click_at(&mut app, &mut input, plus(6), [1280, 800]);
        let after_scale = app.model.selection_transform().unwrap();
        assert!((after_scale.scale[0] - before.scale[0] - 0.05).abs() < 1.0e-4);
        assert_eq!(app.model.history_undo_depth(), 3);
        assert_eq!(app.model.selected_location_index(), Some(0));
        assert!(app
            .model
            .outliner_entries(Lang::Ru)
            .iter()
            .any(|entry| entry.kind == OutlinerEntryKind::LocationObject(0) && entry.selected));
        click_at(&mut app, &mut input, minus(0), [1280, 800]);
        let after_minus = app.model.selection_transform().unwrap();
        assert!((after_minus.position[0] - before.position[0]).abs() < 1.0e-4);
        assert_eq!(app.model.history_undo_depth(), 4);
        assert!(app.ui.draw_list().validate().is_ok());
    }

    #[test]
    fn viewport_direct_manipulation_chrome_and_overlays_fit_reference_sizes() {
        let mut app = new_app();
        for size in [[1024_u32, 640], [1280, 800]] {
            let width = size[0] as f32;
            let height = size[1] as f32;
            app.update(0.016, &InputSnapshot::default(), size);
            let content = app.find_panel_content(Panel::Viewport).unwrap();
            for lang in [Lang::Ru, Lang::En] {
                let s = lang.s();
                let chrome = layout_viewport_chrome(
                    content,
                    lang,
                    s.location_toggle_off,
                    TransformSpace::World,
                );
                let scene_bar = chrome.scene_bar.expect("scene bar");
                let toggle = chrome.location_toggle.expect("toggle");
                let info = chrome.info_bar.expect("info bar");
                let compass = chrome.compass.expect("compass");
                assert!(chrome.tools.len() >= 6, "tools must stay visible");
                let mut rects = vec![scene_bar, toggle, info, compass];
                rects.extend(chrome.tools.iter().map(|button| button.rect));
                for rect in &rects {
                    assert!(
                        content.contains_rect(*rect),
                        "{lang:?} {size:?}: {rect:?} outside {content:?}"
                    );
                }
                assert_rects_do_not_overlap(&rects, "viewport chrome");
                assert!(scene_bar.min.y < info.min.y);
                assert!(toggle.min.y < compass.min.y);
                assert!(info.max.x <= compass.min.x + 0.01);
            }
            // All manipulation tools + selection draw cleanly at both sizes.
            install_app_synthetic_scene(&mut app);
            app.model
                .select_scene_selection(SceneSelection::LocationObject(0));
            for tool in ViewportTool::ALL {
                app.model.set_viewport_tool(tool);
                app.update(0.016, &InputSnapshot::default(), size);
                assert!(app.ui.draw_list().validate().is_ok());
            }
            assert!(width >= 1024.0 && height >= 640.0);
            assert!(app.model.workspace == Workspace::World);
        }
    }

    #[test]
    fn project_manager_modal_renders_navigates_and_creates_project_through_app() {
        struct PmTempGuard {
            path: PathBuf,
        }
        impl PmTempGuard {
            fn new(label: &str) -> Self {
                let path = std::env::temp_dir().join(format!(
                    "3tone_app_pm_{}_{}",
                    std::process::id(),
                    label
                ));
                let _ = std::fs::remove_dir_all(&path);
                std::fs::create_dir_all(&path).unwrap();
                Self { path }
            }
        }
        impl Drop for PmTempGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.path);
            }
        }

        let guard = PmTempGuard::new("modal");
        let root = guard.path.join("root");
        std::fs::create_dir_all(&root).unwrap();
        for name in ["alpha", "beta"] {
            std::fs::create_dir_all(root.join(name)).unwrap();
        }
        std::fs::create_dir_all(root.join("project")).unwrap();
        let config = guard.path.join("cfg/editor_recent.ogon");
        let mut app = EditorApp::new(root.join("project"), None, [1280, 800]).unwrap();
        app.model.recent_path = config.clone();
        app.model.open_project_manager(ProjectManagerTab::New);
        for lang in [Lang::Ru, Lang::En] {
            app.model.lang = lang;
            app.update(0.016, &InputSnapshot::default(), [1280, 800]);
            assert!(app.ui.draw_list().validate().is_ok());
            let layout = layout_project_manager(app.window_size, &app.model);
            assert!(layout.rect.width() > 0.0 && layout.rect.height() > 0.0);
            assert!(layout.rect.contains_rect(layout.close));
            assert!(layout
                .tabs
                .iter()
                .all(|tab| layout.rect.contains_rect(*tab)));
            assert!(!layout.quick.is_empty());
            assert!(layout.rows.len() >= 2);
        }
        app.model.lang = Lang::Ru;
        for tab in [
            ProjectManagerTab::New,
            ProjectManagerTab::Open,
            ProjectManagerTab::SaveAs,
        ] {
            app.model.set_project_manager_tab(tab);
            for size in [[1024_u32, 640], [1280, 800]] {
                app.update(0.016, &InputSnapshot::default(), size);
                assert!(app.ui.draw_list().validate().is_ok());
                let layout = layout_project_manager(app.window_size, &app.model);
                assert!(layout.action_primary.is_some(), "{tab:?} {size:?}");
                if tab == ProjectManagerTab::New {
                    assert!(layout.action_secondary.is_some(), "{tab:?} {size:?}");
                } else {
                    assert!(layout.action_secondary.is_none(), "{tab:?} {size:?}");
                }
            }
        }
        app.model.set_project_manager_tab(ProjectManagerTab::New);
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let layout = layout_project_manager(app.window_size, &app.model);
        let row_rect = layout.rows[0].1;
        let mut input = InputState::new();
        click_at(&mut app, &mut input, row_rect.center(), [1280, 800]);
        assert_eq!(app.model.project_manager.browser_dir, root.join("alpha"));

        app.model.project_manager_navigate_to(&root).unwrap();
        app.model.set_project_manager_tab(ProjectManagerTab::New);
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let layout = layout_project_manager(app.window_size, &app.model);
        let primary = layout.action_primary.unwrap().center();
        click_at(&mut app, &mut input, primary, [1280, 800]);
        assert!(!app.model.project_manager.open);
        assert_eq!(app.model.project_dir, root.join("NewProject"));
        assert!(root.join("NewProject/project.ogon").is_file());
        assert!(root
            .join("NewProject/scenes/location.native.ogon")
            .is_file());
        assert!(app.ui.draw_list().validate().is_ok());
        assert!(crate::model::RecentProjects::load(&config)
            .entries()
            .iter()
            .any(|entry| entry == &root.join("NewProject")));

        // Close through the modal button.
        app.model.open_project_manager(ProjectManagerTab::Open);
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let layout = layout_project_manager(app.window_size, &app.model);
        click_at(&mut app, &mut input, layout.close.center(), [1280, 800]);
        assert!(!app.model.project_manager.open);
        assert!(app.ui.draw_list().validate().is_ok());

        // Project menu contains the Projects… item.
        let bar = layout_top_bar(1280.0, Lang::Ru);
        let menu = layout_project_menu(bar.project, Vec2::new(1280.0, 800.0), Lang::Ru);
        assert!(menu
            .buttons
            .iter()
            .any(|button| button.action == TopMenuAction::Command(EditorCommand::Projects)));
    }

    #[test]
    fn session_menu_status_bar_and_host_only_controls_render() {
        use threetone::net::InMemoryNetwork;
        let network = InMemoryNetwork::new();
        let mut app = new_app();
        let _ = app.model.switch_workspace(Workspace::Location);
        app.model
            .start_host_session_with_network(&network, 0, "host")
            .unwrap();
        let host_addr = app.model.session.as_ref().unwrap().host_addr();
        let guest_dir = std::env::temp_dir()
            .join("opencode")
            .join(format!("3tone_app_guest_session_{}", std::process::id()));
        let mut guest = EditorModel::new(guest_dir, None);
        guest
            .join_session_with_network(&network, host_addr, "guest")
            .unwrap();
        for _ in 0..12 {
            app.model.poll_session_at(100);
            guest.poll_session_at(100);
        }
        assert!(guest.select_scene_selection(SceneSelection::LocationObject(0)));
        for _ in 0..8 {
            app.model.poll_session_at(300);
            guest.poll_session_at(300);
        }
        for _ in 0..8 {
            app.model.poll_session_at(420);
            guest.poll_session_at(420);
        }
        assert!(!guest.session_host_only_allowed());
        assert!(guest
            .session_status_text(Lang::En)
            .unwrap()
            .contains("guest"));
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        assert!(app.ui.draw_list().validate().is_ok());
        assert!(app
            .model
            .session_status_text(Lang::Ru)
            .unwrap()
            .contains("хост"));
        let bar = layout_top_bar(1280.0, Lang::Ru);
        let menu = layout_project_menu(bar.project, Vec2::new(1280.0, 800.0), Lang::Ru);
        assert!(menu
            .buttons
            .iter()
            .any(|button| button.action == TopMenuAction::SessionHost));
        assert!(menu
            .buttons
            .iter()
            .any(|button| button.action == TopMenuAction::SessionStop));
        app.model.lang = Lang::En;
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        assert!(app.ui.draw_list().validate().is_ok());
        app.model.lang = Lang::Ru;
        app.model.stop_session();
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        assert!(app.ui.draw_list().validate().is_ok());
        assert!(app.model.session.is_none());
    }

    #[test]
    fn session_topbar_button_is_visible_and_modal_layout_safe_at_both_sizes() {
        for size in [[1024_u32, 640_u32], [1280, 800]] {
            for lang in [Lang::Ru, Lang::En] {
                let bar = layout_top_bar(size[0] as f32, lang);
                assert!(
                    bar.session.width() > 0.0,
                    "{lang:?} {size:?}: session topbar button must be visible"
                );
                assert!(bar.session.min.x >= 0.0 && bar.session.max.x <= size[0] as f32 + 0.01);
                let mut app = new_app();
                app.model.lang = lang;
                app.model.open_session_panel();
                let first = crate::session::DiscoveryBeacon::new(
                    "Long-Host-Name-For-Ellipsis-Check-0123456789-abcdef",
                    crate::session::DEFAULT_SESSION_PORT,
                )
                .unwrap();
                let second = crate::session::DiscoveryBeacon::new(
                    "Designer-PC",
                    crate::session::DEFAULT_SESSION_PORT,
                )
                .unwrap();
                app.model
                    .session_panel
                    .discovery
                    .observe_datagram(
                        "192.168.10.20:5555".parse().unwrap(),
                        &first.encode().unwrap(),
                        0,
                    )
                    .unwrap();
                app.model
                    .session_panel
                    .discovery
                    .observe_datagram(
                        "192.168.10.21:5555".parse().unwrap(),
                        &second.encode().unwrap(),
                        0,
                    )
                    .unwrap();
                app.model.session_panel.message = Some("проверка сообщения".to_owned());
                app.update(0.016, &InputSnapshot::default(), size);
                assert!(app.ui.draw_list().validate().is_ok());
                let layout = layout_session_modal(app.window_size, &app.model);
                assert!(layout.rect.width() > 0.0 && layout.rect.height() > 0.0);
                let window_rect =
                    Rect::new(Vec2::ZERO, Vec2::new(size[0] as f32, size[1] as f32)).unwrap();
                assert!(window_rect.contains_rect(layout.rect));
                assert!(layout.rect.contains_rect(layout.host_list));
                let mut rects = vec![
                    layout.close,
                    layout.status,
                    layout.hosts_header.unwrap(),
                    layout.peers_header.unwrap(),
                    layout.leases_header.unwrap(),
                ];
                rects.extend(layout.actions.iter().copied());
                rects.extend(layout.host_rows.iter().map(|(_, rect)| *rect));
                rects.extend(layout.peer_rows.iter().copied());
                rects.extend(layout.lease_rows.iter().copied());
                if let Some(message) = layout.message {
                    rects.push(message);
                }
                for (_, row) in &layout.host_rows {
                    assert!(layout.host_list.contains_rect(*row));
                }
                for rect in &rects {
                    assert!(
                        layout.rect.contains_rect(*rect),
                        "{lang:?} {size:?}: {rect:?} outside modal {:?}",
                        layout.rect
                    );
                    assert!(rect.width() > 0.0 && rect.height() > 0.0);
                }
                assert_rects_do_not_overlap(&rects, "session modal");
                assert_eq!(layout.host_rows.len(), 2);
                assert!(app.model.session_panel.selected_host.is_none());
            }
        }
    }

    #[test]
    fn session_modal_opens_closes_and_does_not_intercept_input_after_close() {
        let mut app = new_app();
        let size = [1280_u32, 800];
        let mut input = InputState::new();
        let bar = layout_top_bar(size[0] as f32, Lang::Ru);
        click_at(&mut app, &mut input, bar.session.center(), size);
        assert!(app.model.session_panel_is_open());
        app.update(0.016, &InputSnapshot::default(), size);
        assert!(app.ui.draw_list().validate().is_ok());
        let layout = layout_session_modal(app.window_size, &app.model);
        click_at(&mut app, &mut input, layout.close.center(), size);
        assert!(!app.model.session_panel_is_open());
        assert!(!app.model.session_panel.is_listening());
        app.update(0.016, &InputSnapshot::default(), size);
        assert!(app.ui.draw_list().validate().is_ok());
        let bar_en = layout_top_bar(size[0] as f32, Lang::Ru);
        click_at(&mut app, &mut input, bar_en.lang.center(), size);
        assert_eq!(app.model.lang, Lang::En);
        app.update(0.016, &InputSnapshot::default(), size);
        assert!(app.ui.draw_list().validate().is_ok());
    }

    #[test]
    fn session_one_click_host_and_guest_flow_in_memory_through_ui() {
        use crate::session::{DiscoveryBeacon, DEFAULT_SESSION_PORT};
        use threetone::net::InMemoryNetwork;

        let network = InMemoryNetwork::new();
        let size = [1280_u32, 800];
        let mut input = InputState::new();

        let mut host_app = new_app();
        install_app_synthetic_scene(&mut host_app);
        host_app.model.session_test_network = Some(network.clone());
        let bar = layout_top_bar(size[0] as f32, Lang::Ru);
        click_at(&mut host_app, &mut input, bar.session.center(), size);
        assert!(host_app.model.session_panel_is_open());
        host_app.update(0.016, &InputSnapshot::default(), size);
        let host_layout = layout_session_modal(host_app.window_size, &host_app.model);
        assert!(host_app.model.session_panel_create_enabled());
        click_at(
            &mut host_app,
            &mut input,
            host_layout.actions[0].center(),
            size,
        );
        assert!(host_app.model.session.is_some());
        let host_session = host_app.model.session.as_ref().unwrap();
        assert!(host_session.is_host());
        assert_eq!(host_session.port(), DEFAULT_SESSION_PORT);
        let host_addr = host_session.host_addr();
        assert_eq!(host_addr.port(), DEFAULT_SESSION_PORT);
        assert!(host_app.model.status.contains("Сессия открыта"));
        assert!(host_app.model.status.contains("47800"));
        let host_lines = host_app.model.session_panel_status_lines(Lang::Ru);
        assert!(host_lines.iter().any(|line| line.contains("Сессия открыта")
            && line.contains("LAN:")
            && line.contains("47800")
            && line.contains("ожидание гостя")));
        assert!(host_lines
            .iter()
            .any(|line| line.contains("брандмауэр") || line.contains("Firewall")));

        let mut guest_app = new_app();
        install_app_synthetic_scene(&mut guest_app);
        guest_app.model.session_test_network = Some(network.clone());
        let bar = layout_top_bar(size[0] as f32, Lang::Ru);
        click_at(&mut guest_app, &mut input, bar.session.center(), size);
        assert!(guest_app.model.session_panel_is_open());
        let beacon = DiscoveryBeacon::new("Хост", host_addr.port()).unwrap();
        guest_app
            .model
            .session_panel
            .discovery
            .observe_datagram(
                "127.0.0.1:5555".parse().unwrap(),
                &beacon.encode().unwrap(),
                0,
            )
            .unwrap();
        guest_app.update(0.016, &InputSnapshot::default(), size);
        let guest_layout = layout_session_modal(guest_app.window_size, &guest_app.model);
        assert_eq!(guest_layout.host_rows.len(), 1);
        assert!(guest_app.model.session_panel.selected_host.is_none());
        // One click on a discovered host row selects and connects immediately.
        click_at(
            &mut guest_app,
            &mut input,
            guest_layout.host_rows[0].1.center(),
            size,
        );
        assert!(guest_app.model.session.is_some());
        assert!(!guest_app.model.session.as_ref().unwrap().is_host());
        for step in 0..12_u64 {
            let now_ms = 100 + step;
            host_app.model.poll_session_at(now_ms);
            guest_app.model.poll_session_at(now_ms);
        }
        assert!(guest_app.model.session.as_ref().unwrap().is_connected());
        assert!(!guest_app.model.session_panel_create_enabled());
        assert!(!guest_app.model.session_panel_find_enabled());
        assert!(!guest_app.model.session_panel_connect_enabled());
        assert!(guest_app.model.session_panel_stop_enabled());
        let guest_lines = guest_app.model.session_panel_status_lines(Lang::Ru);
        assert!(guest_lines
            .iter()
            .any(|line| line.contains("только у хоста") || line.contains("только хосту")));
        let peer_lines = guest_app.model.session_panel_peer_lines(Lang::Ru);
        assert!(peer_lines.len() >= 2);
        assert!(peer_lines
            .iter()
            .any(|(label, _)| label.contains("хост") && label.contains("пространство: world")));

        for size_ok in [[1024_u32, 640_u32], [1280, 800]] {
            guest_app.update(0.016, &InputSnapshot::default(), size_ok);
            assert!(guest_app.ui.draw_list().validate().is_ok());
            let layout = layout_session_modal(guest_app.window_size, &guest_app.model);
            assert!(layout.actions[3].width() > 0.0);
            assert!(layout.rect.contains_rect(layout.actions[3]));
        }

        // Peer presence renders colored viewport/Outliner markers and fit
        // labels at both reference window sizes.
        let _ = host_app.model.switch_workspace(Workspace::Location);
        let _ = guest_app.model.switch_workspace(Workspace::Location);
        assert!(host_app
            .model
            .select_scene_selection(SceneSelection::LocationObject(0)));
        assert!(guest_app
            .model
            .select_scene_selection(SceneSelection::LocationObject(0)));
        for step in 0..8_u64 {
            let now_ms = 400 + step * 100;
            host_app.model.poll_session_at(now_ms);
            guest_app.model.poll_session_at(now_ms);
        }
        let overlays = guest_app.model.session_peer_selections();
        assert!(overlays
            .iter()
            .any(|overlay| !overlay.name.is_empty() && overlay.object_indices.contains(&0)));
        assert!(host_app
            .model
            .session_panel_peer_lines(Lang::Ru)
            .iter()
            .any(|(label, _)| label.contains("выбран: app_crate")));
        guest_app.model.close_session_panel();
        for size_ok in [[1024_u32, 640_u32], [1280, 800]] {
            guest_app.model.lang = Lang::Ru;
            guest_app.update(0.016, &InputSnapshot::default(), size_ok);
            assert!(guest_app.ui.draw_list().validate().is_ok());
        }
        guest_app.model.lang = Lang::Ru;
        guest_app.model.open_session_panel();

        // Stop the guest from the Session modal (one button).
        guest_app.update(0.016, &InputSnapshot::default(), size);
        let guest_layout = layout_session_modal(guest_app.window_size, &guest_app.model);
        click_at(
            &mut guest_app,
            &mut input,
            guest_layout.actions[3].center(),
            size,
        );
        assert!(guest_app.model.session.is_none());
        assert!(guest_app.model.session_panel_hosts().is_empty());
        assert!(guest_app.model.session_panel.selected_host.is_none());
        assert!(guest_app
            .model
            .console
            .entries()
            .any(|entry| entry.text.contains("Leave")));

        // Host processes Leave and drops the guest peer.
        for step in 0..8_u64 {
            host_app.model.poll_session_at(200 + step);
        }
        let host_session = host_app.model.session.as_ref().unwrap();
        assert!(host_session
            .peers()
            .iter()
            .all(|peer| peer.name != "Гость" && peer.name != "Guest"));
        assert!(host_session.leases(210).is_empty());

        // Stop the host from the same modal (one button) and clear UI state.
        host_app.update(0.016, &InputSnapshot::default(), size);
        let host_layout = layout_session_modal(host_app.window_size, &host_app.model);
        click_at(
            &mut host_app,
            &mut input,
            host_layout.actions[3].center(),
            size,
        );
        assert!(host_app.model.session.is_none());
        assert!(host_app.model.session_panel_hosts().is_empty());
        assert!(host_app.model.session_panel.selected_host.is_none());
        host_app.update(0.016, &InputSnapshot::default(), size);
        assert!(host_app.ui.draw_list().validate().is_ok());
    }
}

fn draw_animation_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        cursor,
        ..
    } = ctx;
    let ppp = *ppp;
    let cursor = *cursor;
    let lang = model.lang;
    let strings = lang.s();
    let left = content.min.x + 8.0;
    let right = content.max.x - 8.0;
    let mut cursor_y = content.min.y + 6.0;
    let accent = theme.colors.accent;
    let text_color = theme.colors.text;
    let muted = theme.colors.text_muted;
    let err_color = Color::new(255, 120, 120, 255);
    let button_h = 20.0;

    draw_text(
        ui,
        text,
        ppp,
        strings.anim_title,
        left,
        cursor_y,
        12.0,
        accent,
    )?;
    let dirty = if model.animation.dirty { "*" } else { "" };
    let clip_label = format!(
        "{}: {}{}  {:.2}s",
        strings.anim_clip, model.animation.clip_name, dirty, model.animation.duration_s
    );
    draw_text(
        ui,
        text,
        ppp,
        &clip_label,
        left + 86.0,
        cursor_y + 1.0,
        10.0,
        muted,
    )?;
    cursor_y += 18.0;

    // Transport / file row
    let mut bx = left;
    let play_label = if model.animation.playing {
        strings.anim_pause
    } else {
        strings.anim_play
    };
    let actions: [(&str, &str); 7] = [
        ("anim.play", play_label),
        ("anim.stop", strings.anim_stop),
        ("anim.loop", strings.anim_loop),
        ("anim.add_track", strings.anim_add_track),
        ("anim.add_scalar", strings.anim_add_scalar),
        ("anim.save", strings.anim_save),
        ("anim.load", strings.anim_load),
    ];
    for (key, label) in actions {
        let w = (approx_text_width(label, 10.0) + 16.0).max(52.0);
        if bx + w > right {
            bx = left;
            cursor_y += button_h + 4.0;
        }
        let rect = make_rect(bx, cursor_y, bx + w, cursor_y + button_h, content);
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "anim.play" => model.animation.toggle_play(),
                "anim.stop" => model.animation.stop(),
                "anim.loop" => model.animation.set_loop_mode_next(),
                "anim.add_track" => model.animation.add_motor_track(lang),
                "anim.add_scalar" => model.animation.add_scalar_track(lang),
                "anim.save" => match model.animation.save_to_project(&model.project_dir, lang) {
                    Ok(()) => {
                        model.log_info(model.animation.last_status.clone());
                        model.status.clone_from(&model.animation.last_status);
                        model.dirty = true;
                    }
                    Err(err) => {
                        model.log_error(err.clone());
                        model.status = err;
                    }
                },
                "anim.load" => match model.animation.load_from_project(&model.project_dir, lang) {
                    Ok(_) => {
                        model.log_info(model.animation.last_status.clone());
                        model.status.clone_from(&model.animation.last_status);
                    }
                    Err(err) => {
                        model.log_error(err.clone());
                        model.status = err;
                    }
                },
                _ => {}
            }
        }
        bx += w + 4.0;
    }
    cursor_y += button_h + 6.0;

    // Tracks / keys / events controls
    bx = left;
    let actions2: [(&str, &str); 5] = [
        ("anim.remove_track", strings.anim_remove_track),
        ("anim.add_key", strings.anim_add_key),
        ("anim.remove_key", strings.anim_remove_key),
        ("anim.add_event", strings.anim_add_event),
        ("anim.remove_event", strings.anim_remove_event),
    ];
    for (key, label) in actions2 {
        let w = (approx_text_width(label, 10.0) + 16.0).max(52.0);
        if bx + w > right {
            bx = left;
            cursor_y += button_h + 4.0;
        }
        let rect = make_rect(bx, cursor_y, bx + w, cursor_y + button_h, content);
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "anim.remove_track" => model.animation.remove_track(lang),
                "anim.add_key" => model.animation.add_key_at_playhead(lang),
                "anim.remove_key" => model.animation.remove_selected_key(lang),
                "anim.add_event" => model.animation.add_event_at_playhead(lang),
                "anim.remove_event" => model.animation.remove_selected_event(lang),
                _ => {}
            }
        }
        bx += w + 4.0;
    }
    cursor_y += button_h + 8.0;

    // Tracks list
    draw_text(
        ui,
        text,
        ppp,
        strings.anim_tracks,
        left,
        cursor_y,
        10.0,
        muted,
    )?;
    cursor_y += 14.0;
    if model.animation.tracks.is_empty() {
        draw_text(ui, text, ppp, "-", left, cursor_y, 10.0, muted)?;
        cursor_y += 14.0;
    } else {
        let max_rows = 4usize;
        let start = model
            .animation
            .selected_track
            .saturating_sub(max_rows.saturating_sub(1));
        let mut clicked_track: Option<usize> = None;
        let rows: Vec<(usize, String, bool)> = model
            .animation
            .tracks
            .iter()
            .enumerate()
            .skip(start)
            .take(max_rows)
            .map(|(idx, track)| {
                let selected = idx == model.animation.selected_track;
                let label = format!(
                    "{} #{} {}={} keys={}",
                    if selected { ">" } else { " " },
                    idx,
                    track.kind_label(lang),
                    track.target(),
                    track.key_count()
                );
                (idx, label, selected)
            })
            .collect();
        for (idx, label, selected) in rows {
            let row_rect = make_rect(left, cursor_y - 1.0, right, cursor_y + 13.0, content);
            let key = format!("anim.track.{idx}");
            if ui_button(
                ui,
                text,
                ppp,
                &key,
                row_rect,
                &label,
                true,
                if selected { accent } else { text_color },
            )? {
                clicked_track = Some(idx);
            }
            cursor_y += 14.0;
        }
        if let Some(idx) = clicked_track {
            model.animation.selected_track = idx;
            model.animation.clamp_selection();
        }
    }

    // Keys / events summary
    cursor_y += 4.0;
    let key_info = if let Some(track) = model.animation.current_track() {
        let k = track.key_count();
        let sel = model.animation.selected_key.min(k.saturating_sub(1));
        let mut detail = String::new();
        match track {
            crate::anim_ui::EditableTrack::Motor { keys, .. } => {
                if let Some(key) = keys.get(sel) {
                    detail = format!(
                        "t={:.3} pos=[{:.2},{:.2},{:.2}] ang={:.1} {:?}",
                        key.time,
                        key.translation[0],
                        key.translation[1],
                        key.translation[2],
                        key.angle_deg,
                        key.interpolation
                    );
                }
            }
            crate::anim_ui::EditableTrack::Scalar { keys, .. } => {
                if let Some(key) = keys.get(sel) {
                    detail = format!(
                        "t={:.3} v={:.3} {:?}",
                        key.time, key.value, key.interpolation
                    );
                }
            }
        }
        format!(
            "{}: {}/{}  {}",
            strings.anim_keys,
            if k == 0 { 0 } else { sel + 1 },
            k,
            detail
        )
    } else {
        format!("{}: 0/0", strings.anim_keys)
    };
    draw_text(ui, text, ppp, &key_info, left, cursor_y, 9.0, muted)?;
    cursor_y += 14.0;
    let selected_ev = model
        .animation
        .events
        .get(model.animation.selected_event)
        .map_or_else(
            || " sel=-".to_string(),
            |e| {
                format!(
                    " sel=#{} t={:.3} id={} {}",
                    model.animation.selected_event, e.time, e.id, e.name
                )
            },
        );
    let ev = format!(
        "{}: {}{}  {}: {:.3}/{:.3}  {}: {:.2}  loop={:?}",
        strings.anim_events,
        model.animation.events.len(),
        selected_ev,
        strings.anim_playhead,
        model.animation.playhead_s,
        model.animation.duration_s,
        strings.anim_speed,
        model.animation.speed,
        model.animation.loop_mode
    );
    draw_text(ui, text, ppp, &ev, left, cursor_y, 9.0, muted)?;
    cursor_y += 16.0;

    // Selection / edit controls
    draw_text(
        ui,
        text,
        ppp,
        strings.anim_timeline,
        left,
        cursor_y,
        10.0,
        muted,
    )?;
    cursor_y += 14.0;
    let mut ex = left;
    let edit_actions: [(&str, &str); 12] = [
        ("anim.dup_key", strings.anim_duplicate_key),
        ("anim.interp", strings.anim_interp),
        ("anim.key_prev", strings.anim_prev_key),
        ("anim.key_next", strings.anim_next_key),
        ("anim.ev_prev", strings.anim_prev_event),
        ("anim.ev_next", strings.anim_next_event),
        ("anim.jump_start", strings.anim_jump_start),
        ("anim.jump_end", strings.anim_jump_end),
        ("anim.frame_prev", strings.anim_frame_prev),
        ("anim.frame_next", strings.anim_frame_next),
        ("anim.val_minus", strings.anim_value_minus),
        ("anim.val_plus", strings.anim_value_plus),
    ];
    for (key, label) in edit_actions {
        let w = (approx_text_width(label, 10.0) + 14.0).max(40.0);
        if ex + w > right {
            ex = left;
            cursor_y += button_h + 4.0;
        }
        let rect = make_rect(ex, cursor_y, ex + w, cursor_y + button_h, content);
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "anim.dup_key" => model.animation.duplicate_selected_key_to_playhead(lang),
                "anim.interp" => model.animation.cycle_selected_key_interpolation(lang),
                "anim.key_prev" => model.animation.jump_prev_key(lang),
                "anim.key_next" => model.animation.jump_next_key(lang),
                "anim.ev_prev" => model.animation.jump_prev_event(lang),
                "anim.ev_next" => model.animation.jump_next_event(lang),
                "anim.jump_start" => model.animation.jump_start(),
                "anim.jump_end" => model.animation.jump_end(),
                "anim.frame_prev" => model.animation.step_frame(-1),
                "anim.frame_next" => model.animation.step_frame(1),
                "anim.val_minus" => model.animation.nudge_selected_key_value(-1.0, lang),
                "anim.val_plus" => model.animation.nudge_selected_key_value(1.0, lang),
                _ => {}
            }
        }
        ex += w + 4.0;
    }
    cursor_y += button_h + 4.0;

    // Time nudge row
    let mut tx = left;
    let time_actions: [(&str, &str); 4] = [
        ("anim.time_minus_big", "-0.1s"),
        ("anim.time_minus", strings.anim_time_minus),
        ("anim.time_plus", strings.anim_time_plus),
        ("anim.time_plus_big", "+0.1s"),
    ];
    for (key, label) in time_actions {
        let w = (approx_text_width(label, 10.0) + 14.0).max(40.0);
        let rect = make_rect(tx, cursor_y, tx + w, cursor_y + button_h, content);
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "anim.time_minus_big" => model.animation.nudge_selected_key_time(-0.1, lang),
                "anim.time_minus" => model.animation.nudge_selected_key_time(-1.0 / 30.0, lang),
                "anim.time_plus" => model.animation.nudge_selected_key_time(1.0 / 30.0, lang),
                "anim.time_plus_big" => model.animation.nudge_selected_key_time(0.1, lang),
                _ => {}
            }
        }
        tx += w + 4.0;
    }
    cursor_y += button_h + 6.0;

    let timeline_h = 64.0_f32;
    let timeline_rect = make_rect(
        left,
        cursor_y,
        right.max(left + 1.0),
        (cursor_y + timeline_h).min(content.max.y - 40.0),
        content,
    );
    fill_rect(ui, ppp, timeline_rect, Color::new(24, 28, 36, 255))?;
    let tl = crate::anim_ui::timeline_layout(
        timeline_rect.min.x + 2.0,
        timeline_rect.min.y + 2.0,
        (timeline_rect.width() - 4.0).max(1.0),
        (timeline_rect.height() - 4.0).max(1.0),
        model.animation.duration_s,
    );

    // Timeline scrub hit area (button behind markers). Pressed/clicked => scrub/select.
    let scrub_resp = ui
        .button("anim.timeline.scrub", timeline_rect, true)
        .map_err(|e| e.to_string())?;
    let timeline_pick_t = tl.x_to_time(cursor.x);
    let timeline_tol_s = {
        let px_tol = 6.0_f32;
        let sec_per_px = if tl.width > 0.0 {
            model.animation.duration_s / f64::from(tl.width)
        } else {
            model.animation.duration_s
        };
        (sec_per_px * f64::from(px_tol)).max(0.01)
    };
    if scrub_resp.pressed() {
        model.animation.scrub_to(timeline_pick_t);
    } else if scrub_resp.clicked() {
        // Deterministic selection: event first, then key in selected track, then any track.
        let selected_event = model
            .animation
            .select_event_by_time(timeline_pick_t, timeline_tol_s);
        let selected_key = !selected_event
            && model.animation.select_key_by_time(
                model.animation.selected_track,
                timeline_pick_t,
                timeline_tol_s,
            );
        if !(selected_event || selected_key) {
            let mut picked: Option<(usize, usize)> = None;
            for (track_index, _track) in model.animation.tracks.iter().enumerate() {
                if let Some(key_index) =
                    model
                        .animation
                        .pick_key_nearest(track_index, timeline_pick_t, timeline_tol_s)
                {
                    picked = Some((track_index, key_index));
                    break;
                }
            }
            if let Some((track_index, key_index)) = picked {
                model.animation.select_track(track_index);
                model.animation.select_key(key_index);
                if let Some(t) = model.animation.selected_key_time() {
                    model.animation.scrub_to(t);
                } else {
                    model.animation.scrub_to(timeline_pick_t);
                }
            } else {
                model.animation.scrub_to(timeline_pick_t);
            }
        }
    }

    // Track lanes and key markers
    let lane_count = model.animation.tracks.len().max(1);
    let lane_h = (tl.height / lane_count as f32).clamp(8.0, 18.0);
    let mut clicked_key: Option<(usize, usize, f64)> = None;
    for (track_index, track) in model.animation.tracks.iter().enumerate() {
        let y = tl.y + track_index as f32 * lane_h;
        if y > tl.y + tl.height {
            break;
        }
        let lane_color = if track_index == model.animation.selected_track {
            Color::new(60, 90, 140, 90)
        } else {
            Color::new(40, 44, 54, 70)
        };
        let lane_rect = make_rect(
            tl.x,
            y,
            tl.x + tl.width,
            (y + lane_h - 1.0).min(tl.y + tl.height),
            timeline_rect,
        );
        fill_rect(ui, ppp, lane_rect, lane_color)?;
        let key_times: Vec<f64> = match track {
            crate::anim_ui::EditableTrack::Motor { keys, .. } => {
                keys.iter().map(|k| k.time).collect()
            }
            crate::anim_ui::EditableTrack::Scalar { keys, .. } => {
                keys.iter().map(|k| k.time).collect()
            }
        };
        for (key_index, key_time) in key_times.iter().enumerate() {
            let x = tl.time_to_x(*key_time);
            let selected = track_index == model.animation.selected_track
                && key_index == model.animation.selected_key;
            let color = if selected {
                Color::new(255, 220, 120, 255)
            } else {
                Color::new(120, 200, 255, 255)
            };
            let kr = make_rect(
                (x - 3.0).max(tl.x),
                y + 1.0,
                (x + 3.0).min(tl.x + tl.width),
                (y + lane_h - 2.0).min(tl.y + tl.height),
                timeline_rect,
            );
            // Clickable marker (small hit rect). Draw marker on top.
            let key_id = format!("anim.key.{track_index}.{key_index}");
            let resp = ui.button(&key_id, kr, true).map_err(|e| e.to_string())?;
            fill_rect(ui, ppp, kr, color)?;
            if resp.clicked() {
                clicked_key = Some((track_index, key_index, *key_time));
            }
        }
    }
    if let Some((track_index, key_index, key_time)) = clicked_key {
        model.animation.select_track(track_index);
        model.animation.select_key(key_index);
        model.animation.scrub_to(key_time);
    }

    // Event markers (clickable)
    let mut clicked_event: Option<(usize, f64)> = None;
    for (event_index, event) in model.animation.events.iter().enumerate() {
        let x = tl.time_to_x(event.time);
        let color = if event_index == model.animation.selected_event {
            Color::new(255, 160, 120, 255)
        } else {
            Color::new(200, 140, 255, 220)
        };
        let er = make_rect(
            (x - 3.0).max(tl.x),
            tl.y,
            (x + 3.0).min(tl.x + tl.width),
            tl.y + tl.height,
            timeline_rect,
        );
        let ev_id = format!("anim.ev.{event_index}");
        let resp = ui.button(&ev_id, er, true).map_err(|e| e.to_string())?;
        fill_rect(ui, ppp, er, color)?;
        if resp.clicked() {
            clicked_event = Some((event_index, event.time));
        }
    }
    if let Some((event_index, event_time)) = clicked_event {
        model.animation.select_event(event_index);
        model.animation.scrub_to(event_time);
    }

    // Playhead
    let pxh = tl.time_to_x(model.animation.playhead_s);
    let playhead_rect = make_rect(pxh - 1.0, tl.y, pxh + 1.0, tl.y + tl.height, timeline_rect);
    fill_rect(ui, ppp, playhead_rect, Color::new(255, 90, 90, 255))?;

    cursor_y += timeline_h + 4.0;
    // Scrub controls (buttons)
    let mut sx = left;
    let scrub_actions: [(&str, &str); 4] = [
        ("anim.scrub0", "|<"),
        ("anim.scrub_prev", "-0.1s"),
        ("anim.scrub_next", "+0.1s"),
        ("anim.scrub_end", ">|"),
    ];
    for (key, label) in scrub_actions {
        let w = 44.0f32;
        let rect = make_rect(sx, cursor_y, sx + w, cursor_y + button_h, content);
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "anim.scrub0" => model.animation.scrub_to(0.0),
                "anim.scrub_prev" => model.animation.scrub_to(model.animation.playhead_s - 0.1),
                "anim.scrub_next" => model.animation.scrub_to(model.animation.playhead_s + 0.1),
                "anim.scrub_end" => model.animation.scrub_to(model.animation.duration_s),
                _ => {}
            }
        }
        sx += w + 4.0;
    }
    cursor_y += button_h + 6.0;

    // Preview stats
    let stats = model.animation.preview_stats();
    let preview = format!(
        "{}: tracks={} keys={} events={} motors={} scalars={}",
        strings.anim_preview,
        stats.track_count,
        stats.key_count,
        stats.event_count,
        stats.sampled_motors.len(),
        stats.sampled_scalars.len()
    );
    draw_text(ui, text, ppp, &preview, left, cursor_y, 9.0, muted)?;
    cursor_y += 14.0;
    if let Some(first) = stats.sampled_scalars.first() {
        let line = format!("scalar[{}] = {:.3}", first.0, first.1);
        draw_text(ui, text, ppp, &line, left, cursor_y, 9.0, muted)?;
        cursor_y += 14.0;
    } else if let Some(first) = stats.sampled_motors.first() {
        let line = format!("motor joint {} key@{:.3} {:?}", first.0, first.1, first.2);
        draw_text(ui, text, ppp, &line, left, cursor_y, 9.0, muted)?;
        cursor_y += 14.0;
    }
    if let Some(err) = stats.error {
        draw_text(ui, text, ppp, &err, left, cursor_y, 9.0, err_color)?;
        cursor_y += 14.0;
    }

    // Status / error
    if let Some(err) = &model.animation.last_error {
        draw_text(ui, text, ppp, err, left, cursor_y, 9.0, err_color)?;
    } else {
        draw_text(
            ui,
            text,
            ppp,
            &model.animation.last_status,
            left,
            cursor_y,
            9.0,
            muted,
        )?;
    }
    let _ = cursor_y;
    Ok(())
}
fn draw_dcc_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        ..
    } = ctx;
    let ppp = *ppp;
    let lang = model.lang;
    let strings = lang.s();
    let left = content.min.x + 8.0;
    let right = content.max.x - 8.0;
    let mut cursor_y = content.min.y + 6.0;
    let accent = theme.colors.accent;
    let text_color = theme.colors.text;
    let muted = theme.colors.text_muted;
    let err_color = Color::new(255, 120, 120, 255);
    let button_h = 20.0;

    draw_text(
        ui,
        text,
        ppp,
        strings.dcc_title,
        left,
        cursor_y,
        12.0,
        accent,
    )?;
    cursor_y += 18.0;

    // Primitive selector
    draw_text(
        ui,
        text,
        ppp,
        strings.dcc_primitive,
        left,
        cursor_y + 2.0,
        10.0,
        muted,
    )?;
    let mut px = left + 72.0;
    for kind in crate::dcc::DccPrimitiveKind::ALL {
        let label = kind.label(lang);
        let w = (approx_text_width(label, 10.0) + 14.0).max(44.0);
        if px + w > right {
            px = left + 72.0;
            cursor_y += button_h + 4.0;
        }
        let rect = make_rect(px, cursor_y, px + w, cursor_y + button_h, content);
        let active = model.dcc.primitive == kind;
        let key = format!("dcc.prim.{}", kind.id());
        if ui_tinted_button(
            ui,
            text,
            ppp,
            &key,
            rect,
            label,
            active,
            accent.with_alpha(60),
            text_color,
            10.0,
        )?
        .0
        {
            model.dcc.primitive = kind;
        }
        px += w + 4.0;
    }
    cursor_y += button_h + 6.0;

    // Create/Add/Save/Open row
    let mut bx = left;
    let actions: [(&str, &str); 4] = [
        ("dcc.create", strings.dcc_create),
        ("dcc.add", strings.dcc_add),
        ("dcc.save", strings.dcc_save),
        ("dcc.open", strings.dcc_open),
    ];
    for (key, label) in actions {
        let w = (approx_text_width(label, 10.0) + 16.0).max(56.0);
        if bx + w > right {
            bx = left;
            cursor_y += button_h + 4.0;
        }
        let rect = make_rect(bx, cursor_y, bx + w, cursor_y + button_h, content);
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "dcc.create" => match model.dcc.create_primitive(true, lang) {
                    Ok(()) => {
                        model.log_info(model.dcc.last_status.clone());
                        model.status.clone_from(&model.dcc.last_status);
                    }
                    Err(err) => {
                        model.log_error(err.clone());
                        model.status = err;
                    }
                },
                "dcc.add" => match model.dcc.create_primitive(false, lang) {
                    Ok(()) => {
                        model.log_info(model.dcc.last_status.clone());
                        model.status.clone_from(&model.dcc.last_status);
                    }
                    Err(err) => {
                        model.log_error(err.clone());
                        model.status = err;
                    }
                },
                "dcc.save" => match model.dcc.save_to_project(&model.project_dir, lang) {
                    Ok(()) => {
                        model.log_info(model.dcc.last_status.clone());
                        model.status.clone_from(&model.dcc.last_status);
                        model.dirty = true;
                    }
                    Err(err) => {
                        model.log_error(err.clone());
                        model.status = err;
                    }
                },
                "dcc.open" => match model.dcc.load_from_project(&model.project_dir, lang) {
                    Ok(_) => {
                        model.log_info(model.dcc.last_status.clone());
                        model.status.clone_from(&model.dcc.last_status);
                    }
                    Err(err) => {
                        model.log_error(err.clone());
                        model.status = err;
                    }
                },
                _ => {}
            }
        }
        bx += w + 4.0;
    }
    cursor_y += button_h + 6.0;

    // Edit ops row
    let mut bx = left;
    let ops: [(&str, &str); 7] = [
        ("dcc.extrude", strings.dcc_extrude),
        ("dcc.inset", strings.dcc_inset),
        ("dcc.bevel", strings.dcc_bevel),
        ("dcc.loop", strings.dcc_loop_cut),
        ("dcc.weld", strings.dcc_weld),
        ("dcc.flip", strings.dcc_flip),
        ("dcc.normals", strings.dcc_normals),
    ];
    for (key, label) in ops {
        let w = (approx_text_width(label, 10.0) + 14.0).max(48.0);
        if bx + w > right {
            bx = left;
            cursor_y += button_h + 4.0;
        }
        let rect = make_rect(bx, cursor_y, bx + w, cursor_y + button_h, content);
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            let result = match key {
                "dcc.extrude" => model.dcc.extrude_selected(lang),
                "dcc.inset" => model.dcc.inset_selected(lang),
                "dcc.bevel" => model.dcc.bevel_selected(lang),
                "dcc.loop" => model.dcc.loop_cut_selected(lang),
                "dcc.weld" => model.dcc.weld_selected(lang),
                "dcc.flip" => model.dcc.flip_selected(lang),
                "dcc.normals" => model.dcc.recalculate_normals(lang),
                _ => Ok(()),
            };
            match result {
                Ok(()) => {
                    model.status.clone_from(&model.dcc.last_status);
                }
                Err(err) => {
                    model.log_error(err.clone());
                    model.status = err;
                }
            }
        }
        bx += w + 4.0;
    }
    cursor_y += button_h + 6.0;

    // Undo/Redo/Validate row
    let mut bx = left;
    let ops2: [(&str, &str); 3] = [
        ("dcc.undo", strings.dcc_undo),
        ("dcc.redo", strings.dcc_redo),
        ("dcc.validate", strings.dcc_validate),
    ];
    for (key, label) in ops2 {
        let w = (approx_text_width(label, 10.0) + 16.0).max(56.0);
        if bx + w > right {
            bx = left;
            cursor_y += button_h + 4.0;
        }
        let rect = make_rect(bx, cursor_y, bx + w, cursor_y + button_h, content);
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            let result = match key {
                "dcc.undo" => model.dcc.undo(lang),
                "dcc.redo" => model.dcc.redo(lang),
                "dcc.validate" => model.dcc.validate(lang),
                _ => Ok(()),
            };
            match result {
                Ok(()) => {
                    model.log_info(model.dcc.last_status.clone());
                    model.status.clone_from(&model.dcc.last_status);
                }
                Err(err) => {
                    model.log_error(err.clone());
                    model.status = err;
                }
            }
        }
        bx += w + 4.0;
    }
    cursor_y += button_h + 8.0;

    // Stats
    let stats_line = match model.dcc.stats() {
        Some(stats) => {
            let bounds = match (stats.bounds_min, stats.bounds_max) {
                (Some(a), Some(b)) => format!(
                    "[{:.2},{:.2},{:.2}]..[{:.2},{:.2},{:.2}]",
                    a[0], a[1], a[2], b[0], b[1], b[2]
                ),
                _ => "-".to_owned(),
            };
            let centroid = match stats.centroid {
                Some(c) => format!("[{:.2},{:.2},{:.2}]", c[0], c[1], c[2]),
                None => "-".to_owned(),
            };
            format!(
                "{}: {}={} {}={} {}={} | {}: {} | {}: {}",
                strings.dcc_stats,
                strings.dcc_vertices,
                stats.vertex_count,
                strings.dcc_edges,
                stats.edge_count,
                strings.dcc_faces,
                stats.face_count,
                strings.dcc_bounds,
                bounds,
                strings.dcc_centroid,
                centroid,
            )
        }
        None => format!("{}: {}", strings.dcc_stats, strings.dcc_no_mesh),
    };
    draw_text(ui, text, ppp, &stats_line, left, cursor_y, 10.0, muted)?;
    cursor_y += 16.0;

    // Status / error
    let status_color = if model.dcc.last_error.is_some() {
        err_color
    } else {
        text_color
    };
    let status = if model.dcc.last_status.is_empty() {
        strings.dcc_ready
    } else {
        model.dcc.last_status.as_str()
    };
    draw_text(ui, text, ppp, status, left, cursor_y, 10.0, status_color)?;
    cursor_y += 18.0;

    // UV / Bake section
    draw_text(
        ui,
        text,
        ppp,
        strings.dcc_uv_title,
        left,
        cursor_y,
        11.0,
        accent,
    )?;
    cursor_y += 16.0;

    // Projection kind
    draw_text(
        ui,
        text,
        ppp,
        strings.dcc_uv_projection,
        left,
        cursor_y + 2.0,
        9.0,
        muted,
    )?;
    let mut px = left + 72.0;
    for kind in crate::dcc::DccUvProjectionKind::ALL {
        let label = kind.label(lang);
        let w = (approx_text_width(label, 9.0) + 12.0).max(40.0);
        if px + w > right {
            px = left + 72.0;
            cursor_y += button_h + 2.0;
        }
        let rect = make_rect(px, cursor_y, px + w, cursor_y + button_h, content);
        let active = model.dcc.uv_projection == kind;
        let key = format!("dcc.uv.proj.{}", kind.id());
        if ui_tinted_button(
            ui,
            text,
            ppp,
            &key,
            rect,
            label,
            active,
            accent.with_alpha(60),
            text_color,
            9.0,
        )?
        .0
        {
            model.dcc.uv_projection = kind;
        }
        px += w + 4.0;
    }
    cursor_y += button_h + 4.0;

    // Axis
    if model.dcc.uv_projection.uses_axis() {
        draw_text(
            ui,
            text,
            ppp,
            strings.dcc_uv_axis,
            left,
            cursor_y + 2.0,
            9.0,
            muted,
        )?;
        let mut ax = left + 72.0;
        for axis in crate::dcc::DccUvAxisKind::ALL {
            let label = axis.label();
            let w = 28.0;
            let rect = make_rect(ax, cursor_y, ax + w, cursor_y + button_h, content);
            let active = model.dcc.uv_axis == axis;
            let key = format!("dcc.uv.axis.{}", axis.id());
            if ui_tinted_button(
                ui,
                text,
                ppp,
                &key,
                rect,
                label,
                active,
                accent.with_alpha(60),
                text_color,
                9.0,
            )?
            .0
            {
                model.dcc.uv_axis = axis;
            }
            ax += w + 4.0;
        }
        cursor_y += button_h + 4.0;
    }

    // UV actions
    let mut bx = left;
    let uv_actions: [(&str, &str); 3] = [
        ("dcc.uv.project", strings.dcc_uv_project),
        ("dcc.uv.validate", strings.dcc_uv_validate),
        ("dcc.uv.pack", strings.dcc_uv_pack),
    ];
    for (key, label) in uv_actions {
        let w = (approx_text_width(label, 9.0) + 14.0).max(56.0);
        if bx + w > right {
            bx = left;
            cursor_y += button_h + 2.0;
        }
        let rect = make_rect(bx, cursor_y, bx + w, cursor_y + button_h, content);
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            let result = match key {
                "dcc.uv.project" => model.dcc.project_uvs(lang),
                "dcc.uv.validate" => model.dcc.validate_uv(lang),
                "dcc.uv.pack" => model.dcc.pack_uvs(lang),
                _ => Ok(()),
            };
            match result {
                Ok(()) => {
                    model.status.clone_from(&model.dcc.last_status);
                }
                Err(err) => {
                    model.log_error(err.clone());
                    model.status = err;
                }
            }
        }
        bx += w + 4.0;
    }
    cursor_y += button_h + 4.0;

    // Bake source
    draw_text(
        ui,
        text,
        ppp,
        strings.dcc_bake_source,
        left,
        cursor_y + 2.0,
        9.0,
        muted,
    )?;
    let mut sx = left + 72.0;
    for src in crate::dcc::DccBakeSourceKind::ALL {
        let label = src.label(lang);
        let w = (approx_text_width(label, 9.0) + 12.0).max(44.0);
        if sx + w > right {
            sx = left + 72.0;
            cursor_y += button_h + 2.0;
        }
        let rect = make_rect(sx, cursor_y, sx + w, cursor_y + button_h, content);
        let active = model.dcc.bake_source == src;
        let key = format!("dcc.bake.src.{}", src.id());
        if ui_tinted_button(
            ui,
            text,
            ppp,
            &key,
            rect,
            label,
            active,
            accent.with_alpha(60),
            text_color,
            9.0,
        )?
        .0
        {
            model.dcc.bake_source = src;
        }
        sx += w + 4.0;
    }
    cursor_y += button_h + 4.0;

    // Bake size + padding + bake action
    draw_text(
        ui,
        text,
        ppp,
        strings.dcc_bake_size,
        left,
        cursor_y + 2.0,
        9.0,
        muted,
    )?;
    let mut bx2 = left + 72.0;
    for size in crate::dcc::DccBakeSizeKind::ALL {
        let label = size.label();
        let w = 40.0;
        let rect = make_rect(bx2, cursor_y, bx2 + w, cursor_y + button_h, content);
        let active = model.dcc.bake_size == size;
        let key = format!("dcc.bake.size.{}", size.id());
        if ui_tinted_button(
            ui,
            text,
            ppp,
            &key,
            rect,
            label,
            active,
            accent.with_alpha(60),
            text_color,
            9.0,
        )?
        .0
        {
            model.dcc.bake_size = size;
        }
        bx2 += w + 4.0;
    }
    let pad_label = format!("{}:{}", strings.dcc_bake_padding, model.dcc.bake_padding_px);
    let pw = (approx_text_width(&pad_label, 9.0) + 12.0).max(56.0);
    let prect = make_rect(bx2, cursor_y, bx2 + pw, cursor_y + button_h, content);
    if ui_button(
        ui,
        text,
        ppp,
        "dcc.bake.pad",
        prect,
        &pad_label,
        true,
        text_color,
    )? {
        model.dcc.bake_padding_px = match model.dcc.bake_padding_px {
            0 => 2,
            2 => 4,
            4 => 8,
            _ => 0,
        };
    }
    bx2 += pw + 4.0;
    let palette_button_label = format!("P{}", model.dcc.bake_palette_preset + 1);
    let pal_rect = make_rect(bx2, cursor_y, bx2 + 34.0, cursor_y + button_h, content);
    if ui_button(
        ui,
        text,
        ppp,
        "dcc.bake.palette",
        pal_rect,
        &palette_button_label,
        true,
        text_color,
    )? {
        model.dcc.bake_palette_preset = (model.dcc.bake_palette_preset + 1) % 3;
    }
    bx2 += 38.0;
    let bw = (approx_text_width(strings.dcc_bake, 9.0) + 16.0).max(56.0);
    if bx2 + bw > right {
        bx2 = left;
        cursor_y += button_h + 2.0;
    }
    let brect = make_rect(bx2, cursor_y, bx2 + bw, cursor_y + button_h, content);
    if ui_button(
        ui,
        text,
        ppp,
        "dcc.bake.run",
        brect,
        strings.dcc_bake,
        true,
        text_color,
    )? {
        match model.dcc.bake_texture_to_project(&model.project_dir, lang) {
            Ok(path) => {
                model.log_info(model.dcc.last_status.clone());
                model.status = format!("Bake: {}", path.display());
                model.dirty = true;
            }
            Err(err) => {
                model.log_error(err.clone());
                model.status = err;
            }
        }
    }
    cursor_y += button_h + 4.0;

    // UV/bake report
    let report = if model.dcc.last_bake_report.is_empty() {
        model.dcc.last_uv_report.as_str()
    } else {
        model.dcc.last_bake_report.as_str()
    };
    if !report.is_empty() {
        draw_text(ui, text, ppp, report, left, cursor_y, 9.0, muted)?;
        cursor_y += 14.0;
    }

    // Rig / Skin section
    draw_text(
        ui,
        text,
        ppp,
        strings.dcc_rig_title,
        left,
        cursor_y,
        11.0,
        accent,
    )?;
    cursor_y += 16.0;

    let mut rx = left;
    let rig_buttons: [(&str, &str); 3] = [
        ("dcc.rig.bind", strings.dcc_rig_bind),
        ("dcc.rig.demo", strings.dcc_rig_bind_demo),
        ("dcc.rig.reset", strings.dcc_rig_reset),
    ];
    for (key, label) in rig_buttons {
        let w = (approx_text_width(label, 9.0) + 14.0).max(56.0);
        if rx + w > right {
            rx = left;
            cursor_y += button_h + 2.0;
        }
        let rect = make_rect(rx, cursor_y, rx + w, cursor_y + button_h, content);
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "dcc.rig.bind" => {
                    let bind_result =
                        match crate::rigging::skeleton_from_editor(&model.rigging.skeleton) {
                            Ok(skeleton) => model.dcc.rig_bind_auto(skeleton, lang),
                            Err(_) => model.dcc.rig_bind_auto_demo(lang),
                        };
                    match bind_result {
                        Ok(()) => {
                            model.log_info(model.dcc.rig_status_line(lang));
                            model.status.clone_from(&model.dcc.last_status);
                        }
                        Err(err) => {
                            model.log_error(err.clone());
                            model.status = err;
                        }
                    }
                }
                "dcc.rig.demo" => match model.dcc.rig_bind_auto_demo(lang) {
                    Ok(()) => {
                        model.log_info(model.dcc.rig_status_line(lang));
                        model.status.clone_from(&model.dcc.last_status);
                    }
                    Err(err) => {
                        model.log_error(err.clone());
                        model.status = err;
                    }
                },
                "dcc.rig.reset" => match model.dcc.rig_reset_pose(lang) {
                    Ok(()) => {
                        model.log_info(model.dcc.last_status.clone());
                        model.status.clone_from(&model.dcc.last_status);
                    }
                    Err(err) => {
                        model.log_error(err.clone());
                        model.status = err;
                    }
                },
                _ => {}
            }
        }
        rx += w + 4.0;
    }
    cursor_y += button_h + 4.0;

    // Rig save/load
    let mut srx = left;
    let rig_io_buttons: [(&str, &str); 2] = [
        ("dcc.rig.save", strings.dcc_rig_save),
        ("dcc.rig.load", strings.dcc_rig_load),
    ];
    for (key, label) in rig_io_buttons {
        let w = (approx_text_width(label, 9.0) + 14.0).max(72.0);
        if srx + w > right {
            srx = left;
            cursor_y += button_h + 2.0;
        }
        let rect = make_rect(srx, cursor_y, srx + w, cursor_y + button_h, content);
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "dcc.rig.save" => match model.dcc.save_rig_to_project(&model.project_dir, lang) {
                    Ok(()) => {
                        model.log_info(model.dcc.last_status.clone());
                        model.status.clone_from(&model.dcc.last_status);
                    }
                    Err(err) => {
                        model.log_error(err.clone());
                        model.status = err;
                    }
                },
                "dcc.rig.load" => match model.dcc.load_rig_from_project(&model.project_dir, lang) {
                    Ok(_) => {
                        model.log_info(model.dcc.last_status.clone());
                        model.status.clone_from(&model.dcc.last_status);
                    }
                    Err(err) => {
                        model.log_error(err.clone());
                        model.status = err;
                    }
                },
                _ => {}
            }
        }
        srx += w + 4.0;
    }
    cursor_y += button_h + 4.0;

    // Joint selection + angle controls
    let joint_count = model
        .dcc
        .rig_skeleton
        .as_ref()
        .map_or(0, threetone::skeleton::SkeletonAsset::len);
    let joint_label = if joint_count == 0 {
        format!("{}: {}", strings.dcc_rig_joint, strings.dcc_rig_no_skeleton)
    } else {
        let selected = model.dcc.rig_joint.min(joint_count.saturating_sub(1));
        format!(
            "{}: {}/{}",
            strings.dcc_rig_joint,
            selected + 1,
            joint_count
        )
    };
    draw_text(
        ui,
        text,
        ppp,
        &joint_label,
        left,
        cursor_y + 2.0,
        9.0,
        muted,
    )?;
    let mut jx = left + 110.0;
    let joint_controls: [(&str, &str); 6] = [
        ("dcc.rig.jprev", "<"),
        ("dcc.rig.jnext", ">"),
        ("dcc.rig.a-15", "-15"),
        ("dcc.rig.a-5", "-5"),
        ("dcc.rig.a+5", "+5"),
        ("dcc.rig.a+15", "+15"),
    ];
    for (key, label) in joint_controls {
        let w = (approx_text_width(label, 9.0) + 10.0).max(28.0);
        if jx + w > right {
            jx = left + 110.0;
            cursor_y += button_h + 2.0;
        }
        let rect = make_rect(jx, cursor_y, jx + w, cursor_y + button_h, content);
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "dcc.rig.jprev" if joint_count > 0 => {
                    let cur = model.dcc.rig_joint.min(joint_count - 1);
                    let next = if cur == 0 { joint_count - 1 } else { cur - 1 };
                    model.dcc.rig_select_joint(next);
                }
                "dcc.rig.jnext" if joint_count > 0 => {
                    let cur = model.dcc.rig_joint.min(joint_count - 1);
                    let next = (cur + 1) % joint_count;
                    model.dcc.rig_select_joint(next);
                }
                "dcc.rig.a-15" => {
                    if let Err(err) = model.dcc.rig_step_angle(-15.0, lang) {
                        model.log_error(err.clone());
                        model.status = err;
                    } else {
                        model.status.clone_from(&model.dcc.last_status);
                    }
                }
                "dcc.rig.a-5" => {
                    if let Err(err) = model.dcc.rig_step_angle(-5.0, lang) {
                        model.log_error(err.clone());
                        model.status = err;
                    } else {
                        model.status.clone_from(&model.dcc.last_status);
                    }
                }
                "dcc.rig.a+5" => {
                    if let Err(err) = model.dcc.rig_step_angle(5.0, lang) {
                        model.log_error(err.clone());
                        model.status = err;
                    } else {
                        model.status.clone_from(&model.dcc.last_status);
                    }
                }
                "dcc.rig.a+15" => {
                    if let Err(err) = model.dcc.rig_step_angle(15.0, lang) {
                        model.log_error(err.clone());
                        model.status = err;
                    } else {
                        model.status.clone_from(&model.dcc.last_status);
                    }
                }
                _ => {}
            }
        }
        jx += w + 2.0;
    }
    cursor_y += button_h + 4.0;

    // Axis / mode / angle readout
    draw_text(
        ui,
        text,
        ppp,
        strings.dcc_rig_axis,
        left,
        cursor_y + 2.0,
        9.0,
        muted,
    )?;
    let mut ax = left + 72.0;
    for axis in crate::dcc::DccRigAxis::ALL {
        let label = axis.label();
        let w = 28.0;
        let rect = make_rect(ax, cursor_y, ax + w, cursor_y + button_h, content);
        let active = model.dcc.rig_axis == axis;
        let key = format!("dcc.rig.axis.{}", axis.id());
        if ui_tinted_button(
            ui,
            text,
            ppp,
            &key,
            rect,
            label,
            active,
            accent.with_alpha(60),
            text_color,
            9.0,
        )?
        .0
        {
            if let Err(err) = model.dcc.rig_set_axis(axis, lang) {
                model.log_error(err.clone());
                model.status = err;
            }
        }
        ax += w + 4.0;
    }

    let mode_label = format!("{}:", strings.dcc_rig_mode);
    draw_text(
        ui,
        text,
        ppp,
        &mode_label,
        ax + 8.0,
        cursor_y + 2.0,
        9.0,
        muted,
    )?;
    let mut mx = ax + 8.0 + approx_text_width(&mode_label, 9.0) + 6.0;
    let modes: [(&str, &str, threetone::skinning::SkinningMode); 2] = [
        (
            "dcc.rig.lbs",
            strings.dcc_rig_lbs,
            threetone::skinning::SkinningMode::Lbs,
        ),
        (
            "dcc.rig.dqs",
            strings.dcc_rig_dqs,
            threetone::skinning::SkinningMode::DualQuaternion,
        ),
    ];
    for (key, label, mode) in modes {
        let w = 40.0;
        let rect = make_rect(mx, cursor_y, mx + w, cursor_y + button_h, content);
        let active = model.dcc.rig_mode == mode;
        if ui_tinted_button(
            ui,
            text,
            ppp,
            key,
            rect,
            label,
            active,
            accent.with_alpha(60),
            text_color,
            9.0,
        )?
        .0
        {
            model.dcc.rig_set_mode(mode, lang);
        }
        mx += w + 4.0;
    }
    let angle_text = format!("{}: {:.1}°", strings.dcc_rig_angle, model.dcc.rig_angle_deg);
    draw_text(
        ui,
        text,
        ppp,
        &angle_text,
        mx + 8.0,
        cursor_y + 2.0,
        9.0,
        muted,
    )?;
    cursor_y += button_h + 4.0;

    // IK controls
    let ik_chain = model.dcc.rig_ik_chain();
    let ik_chain_text = if let Some(chain) = &ik_chain {
        let parts: Vec<String> = chain.iter().map(|i| (i + 1).to_string()).collect();
        format!("{}: [{}]", strings.dcc_rig_ik_chain, parts.join("-"))
    } else {
        format!("{}: -", strings.dcc_rig_ik_chain)
    };
    let ik_target = model.dcc.ik_target_offset;
    let ik_line = format!(
        "{}  {}: ({:+.2},{:+.2},{:+.2})",
        ik_chain_text, strings.dcc_rig_ik_target, ik_target[0], ik_target[1], ik_target[2]
    );
    draw_text(ui, text, ppp, &ik_line, left, cursor_y, 9.0, muted)?;
    cursor_y += 14.0;

    let mut ikx = left;
    let ik_buttons: [(&str, &str); 2] = [
        ("dcc.rig.ik.solve", strings.dcc_rig_ik_solve),
        ("dcc.rig.ik.reset", strings.dcc_rig_ik_reset),
    ];
    for (key, label) in ik_buttons {
        let w = (approx_text_width(label, 9.0) + 14.0).max(64.0);
        if ikx + w > right {
            ikx = left;
            cursor_y += button_h + 2.0;
        }
        let rect = make_rect(ikx, cursor_y, ikx + w, cursor_y + button_h, content);
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "dcc.rig.ik.solve" => match model.dcc.rig_solve_ik(lang) {
                    Ok(()) => {
                        model.log_info(model.dcc.last_status.clone());
                        model.status.clone_from(&model.dcc.last_status);
                    }
                    Err(err) => {
                        model.log_error(err.clone());
                        model.status = err;
                    }
                },
                "dcc.rig.ik.reset" => match model.dcc.rig_reset_ik_pose(lang) {
                    Ok(()) => {
                        model.log_info(model.dcc.last_status.clone());
                        model.status.clone_from(&model.dcc.last_status);
                    }
                    Err(err) => {
                        model.log_error(err.clone());
                        model.status = err;
                    }
                },
                _ => {}
            }
        }
        ikx += w + 4.0;
    }
    cursor_y += button_h + 4.0;

    // IK target offset controls (±0.05 / ±0.1 per axis)
    let mut tx = left;
    let target_controls: [(&str, &str, usize, f32); 12] = [
        ("dcc.rig.ik.x-01", "X-0.1", 0, -0.1),
        ("dcc.rig.ik.x-005", "X-.05", 0, -0.05),
        ("dcc.rig.ik.x+005", "X+.05", 0, 0.05),
        ("dcc.rig.ik.x+01", "X+.1", 0, 0.1),
        ("dcc.rig.ik.y-01", "Y-0.1", 1, -0.1),
        ("dcc.rig.ik.y-005", "Y-.05", 1, -0.05),
        ("dcc.rig.ik.y+005", "Y+.05", 1, 0.05),
        ("dcc.rig.ik.y+01", "Y+.1", 1, 0.1),
        ("dcc.rig.ik.z-01", "Z-0.1", 2, -0.1),
        ("dcc.rig.ik.z-005", "Z-.05", 2, -0.05),
        ("dcc.rig.ik.z+005", "Z+.05", 2, 0.05),
        ("dcc.rig.ik.z+01", "Z+.1", 2, 0.1),
    ];
    for (key, label, axis, delta) in target_controls {
        let w = (approx_text_width(label, 8.5) + 8.0).max(38.0);
        if tx + w > right {
            tx = left;
            cursor_y += button_h + 2.0;
        }
        let rect = make_rect(tx, cursor_y, tx + w, cursor_y + button_h, content);
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            model.dcc.rig_adjust_ik_target_offset(axis, delta);
        }
        tx += w + 2.0;
    }
    cursor_y += button_h + 4.0;

    if !model.dcc.ik_last_status.is_empty() {
        draw_text(
            ui,
            text,
            ppp,
            &model.dcc.ik_last_status,
            left,
            cursor_y,
            9.0,
            muted,
        )?;
        cursor_y += 14.0;
    }

    let rig_status = model.dcc.rig_status_line(lang);
    let rig_color = if model.dcc.rig_error.is_some() {
        err_color
    } else {
        muted
    };
    draw_text(ui, text, ppp, &rig_status, left, cursor_y, 9.0, rig_color)?;
    cursor_y += 14.0;

    // Preview area
    let preview_top = cursor_y;
    let preview_bottom = content.max.y - 8.0;
    let preview_left = left;
    let preview_right = right;
    if preview_bottom - preview_top > 40.0 && preview_right - preview_left > 40.0 {
        let preview_rect = make_rect(
            preview_left,
            preview_top,
            preview_right,
            preview_bottom,
            content,
        );
        fill_rect(ui, ppp, preview_rect, Color::new(18, 22, 28, 255))?;
        // Border
        draw_line_segment(
            ui,
            ppp,
            Vec2::new(preview_rect.min.x, preview_rect.min.y),
            Vec2::new(preview_rect.max.x, preview_rect.min.y),
            1.0,
            theme.colors.border,
        )?;
        draw_line_segment(
            ui,
            ppp,
            Vec2::new(preview_rect.max.x, preview_rect.min.y),
            Vec2::new(preview_rect.max.x, preview_rect.max.y),
            1.0,
            theme.colors.border,
        )?;
        draw_line_segment(
            ui,
            ppp,
            Vec2::new(preview_rect.max.x, preview_rect.max.y),
            Vec2::new(preview_rect.min.x, preview_rect.max.y),
            1.0,
            theme.colors.border,
        )?;
        draw_line_segment(
            ui,
            ppp,
            Vec2::new(preview_rect.min.x, preview_rect.max.y),
            Vec2::new(preview_rect.min.x, preview_rect.min.y),
            1.0,
            theme.colors.border,
        )?;

        // Simple preview controls (rotate/zoom) via buttons in corner
        let small_h = 18.0;
        let mut cx = preview_left + 6.0;
        let cy = preview_top + 6.0;
        let ctrl_buttons: [(&str, &str); 5] = [
            ("dcc.rot_l", "<"),
            ("dcc.rot_r", ">"),
            ("dcc.rot_u", "^"),
            ("dcc.rot_d", "v"),
            ("dcc.zoom_in", "+"),
        ];
        for (key, label) in ctrl_buttons {
            let w = 22.0;
            let r = make_rect(cx, cy, cx + w, cy + small_h, preview_rect);
            if ui_button(ui, text, ppp, key, r, label, true, text_color)? {
                match key {
                    "dcc.rot_l" => model.dcc.rotate_preview(-0.2, 0.0),
                    "dcc.rot_r" => model.dcc.rotate_preview(0.2, 0.0),
                    "dcc.rot_u" => model.dcc.rotate_preview(0.0, -0.15),
                    "dcc.rot_d" => model.dcc.rotate_preview(0.0, 0.15),
                    "dcc.zoom_in" => model.dcc.zoom_preview(1.1),
                    _ => {}
                }
            }
            cx += w + 2.0;
        }
        // zoom out
        let r = make_rect(cx, cy, cx + 22.0, cy + small_h, preview_rect);
        if ui_button(ui, text, ppp, "dcc.zoom_out", r, "-", true, text_color)? {
            model.dcc.zoom_preview(1.0 / 1.1);
        }

        let preview = if let Some(deformed_mesh) = model.dcc.rig_preview_document_checked(lang) {
            crate::dcc::build_mesh_preview_mesh(
                &deformed_mesh,
                model.dcc.preview_yaw,
                model.dcc.preview_pitch,
                model.dcc.preview_zoom,
            )
        } else {
            crate::dcc::build_mesh_preview(
                &model.dcc.document,
                model.dcc.preview_yaw,
                model.dcc.preview_pitch,
                model.dcc.preview_zoom,
            )
        };
        let cxp = (preview_left + preview_right) * 0.5;
        let cyp = (preview_top + preview_bottom) * 0.5 + 8.0;
        let scale =
            ((preview_right - preview_left).min(preview_bottom - preview_top) * 0.38).max(10.0);

        // Wireframe preview (edges + points)

        // Draw edges
        let edge_color = Color::new(180, 210, 255, 220);
        for (a, b) in &preview.edges {
            if *a >= preview.points.len() || *b >= preview.points.len() {
                continue;
            }
            let pa = preview.points[*a];
            let pb = preview.points[*b];
            let p0 = Vec2::new(cxp + pa.x * scale, cyp + pa.y * scale);
            let p1 = Vec2::new(cxp + pb.x * scale, cyp + pb.y * scale);
            draw_line_segment(ui, ppp, p0, p1, 1.0, edge_color)?;
        }

        // Draw vertex points
        for p in &preview.points {
            let shade = ((0.7 + p.depth * 0.25).clamp(0.2, 1.0) * 255.0) as u8;
            let pt_color = Color::new(shade, (u16::from(shade) * 220 / 255) as u8, 120, 230);
            let pxp = cxp + p.x * scale;
            let pyp = cyp + p.y * scale;
            let r = make_rect(pxp - 1.5, pyp - 1.5, pxp + 1.5, pyp + 1.5, preview_rect);
            fill_rect(ui, ppp, r, pt_color)?;
        }

        // Label
        draw_text(
            ui,
            text,
            ppp,
            strings.dcc_preview,
            preview_left + 6.0,
            preview_bottom - 18.0,
            10.0,
            muted,
        )?;
    }

    Ok(())
}
fn draw_story_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        ..
    } = ctx;
    let ppp = *ppp;
    let clip =
        threetone::ui_core::ClipRect::from_logical(content, ppp).map_err(|e| e.to_string())?;
    ui.draw_list_mut()
        .push_clip(clip)
        .map_err(|e| e.to_string())?;
    let lang = model.lang;
    let strings = lang.s();
    let left = content.min.x + 8.0;
    let right = content.max.x - 8.0;
    let mut cursor_y = content.min.y + 6.0;
    let accent = theme.colors.accent;
    let text_color = theme.colors.text;
    let muted = theme.colors.text_muted;
    let err_color = Color::new(255, 120, 120, 255);
    let button_h = 20.0;

    draw_text(
        ui,
        text,
        ppp,
        strings.story_title,
        left,
        cursor_y,
        12.0,
        accent,
    )?;
    cursor_y += 18.0;

    // top actions
    let mut button_x = left;
    let buttons: [(&str, &str); 6] = [
        ("story.new", strings.story_new),
        ("story.open", strings.story_open),
        ("story.save", strings.story_save),
        ("story.validate", strings.story_validate),
        ("story.preview_reset", strings.story_preview),
        ("story.preview_step", strings.story_step),
    ];
    for (key, label) in buttons {
        let w = (approx_text_width(label, 11.0) + 16.0).max(54.0);
        if button_x + w > right {
            button_x = left;
            cursor_y += button_h + 4.0;
        }
        let rect = make_rect(
            button_x,
            cursor_y,
            button_x + w,
            cursor_y + button_h,
            content,
        );
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "story.new" => {
                    model.story.reset_default();
                    model.story.set_project_dir(&model.project_dir);
                    model.status = "Новый сценарий".to_string();
                }
                "story.open" => match model.story.load_from_project(&model.project_dir) {
                    Ok(_) => model.status.clone_from(&model.story.last_status),
                    Err(e) => {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                        model.status = "Ошибка загрузки сценария".to_string();
                    }
                },
                "story.save" => match model.story.save_to_project(&model.project_dir) {
                    Ok(()) => model.status.clone_from(&model.story.last_status),
                    Err(e) => {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                        model.status = "Ошибка сохранения сценария".to_string();
                    }
                },
                "story.validate" => {
                    let report = model.story.validate();
                    if report.ok {
                        model.log_info(report.message.clone());
                    } else {
                        model.log_error(report.message.clone());
                    }
                    model.status = report.message;
                }
                "story.preview_reset" => match model.story.preview_reset() {
                    Ok(()) => model.status = "Предпросмотр сценария запущен".to_string(),
                    Err(e) => {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                        model.status = "Ошибка предпросмотра".to_string();
                    }
                },
                "story.preview_step" => match model.story.preview_step() {
                    Ok(()) => model.status = "Шаг предпросмотра".to_string(),
                    Err(e) => {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                        model.status = "Ошибка шага предпросмотра".to_string();
                    }
                },
                _ => {}
            }
        }
        button_x += w + 4.0;
    }
    cursor_y += button_h + 6.0;

    // status / error
    let status_line = if let Some(err) = &model.story.last_error {
        err.clone()
    } else {
        model.story.last_status.clone()
    };
    let status_color = if model.story.last_error.is_some() {
        err_color
    } else {
        muted
    };
    draw_text(
        ui,
        text,
        ppp,
        &fit_text_wide(&status_line, (right - left).max(40.0), 10.0),
        left,
        cursor_y,
        10.0,
        status_color,
    )?;
    cursor_y += 16.0;

    // selection controls
    let chapter_count = model.story.document.chapters.len();
    let scene_count = model.story.current_chapter().map_or(0, |c| c.scenes.len());
    let dialogue_count = model
        .story
        .current_scene()
        .map_or(0, |strings| strings.dialogues.len());
    let node_count = model
        .story
        .current_dialogue()
        .map_or(0, |d| d.graph.nodes.len());

    // Chapter row
    draw_text(
        ui,
        text,
        ppp,
        &format!(
            "{}: {}/{}",
            strings.story_chapters,
            if chapter_count == 0 {
                0
            } else {
                model.story.selected_chapter + 1
            },
            chapter_count
        ),
        left,
        cursor_y,
        10.0,
        text_color,
    )?;
    let mut chapter_x = left + 140.0;
    for (key, label) in [
        ("story.ch_prev", "<"),
        ("story.ch_next", ">"),
        ("story.ch_add", "+"),
        ("story.ch_del", "-"),
    ] {
        let rect = make_rect(
            chapter_x,
            cursor_y - 2.0,
            chapter_x + 22.0,
            cursor_y + button_h - 2.0,
            content,
        );
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "story.ch_prev" if model.story.selected_chapter > 0 => {
                    model.story.selected_chapter -= 1;
                    model.story.clamp_selection();
                }
                "story.ch_next" => {
                    model.story.selected_chapter += 1;
                    model.story.clamp_selection();
                }
                "story.ch_add" => {
                    if let Err(e) = model.story.add_chapter() {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                    }
                }
                "story.ch_del" => {
                    if let Err(e) = model.story.remove_chapter() {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                    }
                }
                _ => {}
            }
        }
        chapter_x += 26.0;
    }
    cursor_y += 22.0;
    if let Some(ch) = model.story.current_chapter() {
        draw_text(
            ui,
            text,
            ppp,
            &fit_text_wide(
                &format!("{}: {} / {}", ch.id, ch.title.ru, ch.title.en),
                (right - left).max(40.0),
                10.0,
            ),
            left,
            cursor_y,
            10.0,
            muted,
        )?;
        cursor_y += 14.0;
    }

    // Scene row
    draw_text(
        ui,
        text,
        ppp,
        &format!(
            "{}: {}/{}",
            strings.story_scenes,
            if scene_count == 0 {
                0
            } else {
                model.story.selected_scene + 1
            },
            scene_count
        ),
        left,
        cursor_y,
        10.0,
        text_color,
    )?;
    let mut scene_x = left + 140.0;
    for (key, label) in [
        ("story.sc_prev", "<"),
        ("story.sc_next", ">"),
        ("story.sc_add", "+"),
        ("story.sc_del", "-"),
        ("story.sc_up", "^"),
        ("story.sc_down", "v"),
    ] {
        let rect = make_rect(
            scene_x,
            cursor_y - 2.0,
            scene_x + 22.0,
            cursor_y + button_h - 2.0,
            content,
        );
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "story.sc_prev" if model.story.selected_scene > 0 => {
                    model.story.selected_scene -= 1;
                    model.story.clamp_selection();
                }
                "story.sc_next" => {
                    model.story.selected_scene += 1;
                    model.story.clamp_selection();
                }
                "story.sc_add" => {
                    if let Err(e) = model.story.add_scene() {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                    }
                }
                "story.sc_del" => {
                    if let Err(e) = model.story.remove_scene() {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                    }
                }
                "story.sc_up" => {
                    if let Err(e) = model.story.move_scene_up() {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                    }
                }
                "story.sc_down" => {
                    if let Err(e) = model.story.move_scene_down() {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                    }
                }
                _ => {}
            }
        }
        scene_x += 26.0;
    }
    cursor_y += 22.0;
    if let Some(scene) = model.story.current_scene() {
        let scene_id = scene.id.clone();
        let scene_ru = scene.title.ru.clone();
        let scene_en = scene.title.en.clone();
        let scene_summary = scene.summary.clone().unwrap_or_default();
        draw_text(
            ui,
            text,
            ppp,
            &fit_text_wide(
                &format!("{scene_id}: {scene_ru} / {scene_en}"),
                (right - left).max(40.0),
                10.0,
            ),
            left,
            cursor_y,
            10.0,
            muted,
        )?;
        cursor_y += 14.0;
        draw_text(
            ui,
            text,
            ppp,
            &fit_text_wide(
                &format!(
                    "summary: {}",
                    if scene_summary.is_empty() {
                        "-".to_string()
                    } else {
                        scene_summary.clone()
                    }
                ),
                (right - left).max(40.0),
                10.0,
            ),
            left,
            cursor_y,
            10.0,
            muted,
        )?;
        cursor_y += 14.0;
        let mut exs = left;
        for (key, label) in [
            ("story.sc_edit_ru", "Scene RU"),
            ("story.sc_edit_en", "Scene EN"),
            ("story.sc_edit_sum", "Summary"),
            ("story.ch_edit_ru", "Chapter RU"),
            ("story.ch_edit_en", "Chapter EN"),
        ] {
            let w = (approx_text_width(label, 10.0) + 12.0).max(40.0);
            if exs + w > right {
                break;
            }
            let rect = make_rect(
                exs,
                cursor_y - 2.0,
                exs + w,
                cursor_y + button_h - 2.0,
                content,
            );
            if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
                match key {
                    "story.sc_edit_ru" => model
                        .story
                        .begin_edit(crate::story::StoryEditField::SceneTitleRu, scene_ru.clone()),
                    "story.sc_edit_en" => model
                        .story
                        .begin_edit(crate::story::StoryEditField::SceneTitleEn, scene_en.clone()),
                    "story.sc_edit_sum" => model.story.begin_edit(
                        crate::story::StoryEditField::SceneSummary,
                        scene_summary.clone(),
                    ),
                    "story.ch_edit_ru" => {
                        let cur = model
                            .story
                            .current_chapter()
                            .map(|c| c.title.ru.clone())
                            .unwrap_or_default();
                        model
                            .story
                            .begin_edit(crate::story::StoryEditField::ChapterTitleRu, cur);
                    }
                    "story.ch_edit_en" => {
                        let cur = model
                            .story
                            .current_chapter()
                            .map(|c| c.title.en.clone())
                            .unwrap_or_default();
                        model
                            .story
                            .begin_edit(crate::story::StoryEditField::ChapterTitleEn, cur);
                    }
                    _ => {}
                }
            }
            exs += w + 4.0;
        }
        cursor_y += 22.0;
    }

    // Objectives
    let obj_count = model
        .story
        .current_scene()
        .map_or(0, |sc| sc.objectives.len());
    draw_text(
        ui,
        text,
        ppp,
        &format!(
            "{}: {}/{}",
            strings.story_objectives,
            if obj_count == 0 {
                0
            } else {
                model.story.selected_objective + 1
            },
            obj_count
        ),
        left,
        cursor_y,
        10.0,
        text_color,
    )?;
    let mut objective_x = left + 140.0;
    for (key, label) in [
        ("story.obj_prev", "<"),
        ("story.obj_next", ">"),
        ("story.obj_add", "+"),
        ("story.obj_del", "-"),
        ("story.obj_edit_ru", "RU"),
        ("story.obj_edit_en", "EN"),
    ] {
        let w = (approx_text_width(label, 10.0) + 12.0).max(22.0);
        let rect = make_rect(
            objective_x,
            cursor_y - 2.0,
            objective_x + w,
            cursor_y + button_h - 2.0,
            content,
        );
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "story.obj_prev" if model.story.selected_objective > 0 => {
                    model.story.selected_objective -= 1;
                    model.story.clamp_selection();
                }
                "story.obj_next" => {
                    model.story.selected_objective += 1;
                    model.story.clamp_selection();
                }
                "story.obj_add" => {
                    if let Err(e) = model.story.add_objective() {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                    }
                }
                "story.obj_del" => {
                    if let Err(e) = model.story.remove_objective() {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                    }
                }
                "story.obj_edit_ru" => {
                    let cur = model
                        .story
                        .current_scene()
                        .and_then(|sc| sc.objectives.get(model.story.selected_objective))
                        .map(|o| o.text.ru.clone())
                        .unwrap_or_default();
                    model
                        .story
                        .begin_edit(crate::story::StoryEditField::ObjectiveRu, cur);
                }
                "story.obj_edit_en" => {
                    let cur = model
                        .story
                        .current_scene()
                        .and_then(|sc| sc.objectives.get(model.story.selected_objective))
                        .map(|o| o.text.en.clone())
                        .unwrap_or_default();
                    model
                        .story
                        .begin_edit(crate::story::StoryEditField::ObjectiveEn, cur);
                }
                _ => {}
            }
        }
        objective_x += w + 4.0;
        if objective_x > right - 30.0 {
            break;
        }
    }
    cursor_y += 22.0;
    if let Some(scene) = model.story.current_scene() {
        if let Some(obj) = scene.objectives.get(model.story.selected_objective) {
            draw_text(
                ui,
                text,
                ppp,
                &fit_text_wide(
                    &format!("{}: {} / {}", obj.id, obj.text.ru, obj.text.en),
                    (right - left).max(40.0),
                    10.0,
                ),
                left,
                cursor_y,
                10.0,
                muted,
            )?;
            cursor_y += 14.0;
        }
    }

    // Dialogue row
    draw_text(
        ui,
        text,
        ppp,
        &format!(
            "{}: {}/{}",
            strings.story_dialogues,
            if dialogue_count == 0 {
                0
            } else {
                model.story.selected_dialogue + 1
            },
            dialogue_count
        ),
        left,
        cursor_y,
        10.0,
        text_color,
    )?;
    let mut dialogue_x = left + 140.0;
    for (key, label) in [
        ("story.dlg_prev", "<"),
        ("story.dlg_next", ">"),
        ("story.dlg_add", "+"),
        ("story.dlg_del", "-"),
    ] {
        let rect = make_rect(
            dialogue_x,
            cursor_y - 2.0,
            dialogue_x + 22.0,
            cursor_y + button_h - 2.0,
            content,
        );
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "story.dlg_prev" if model.story.selected_dialogue > 0 => {
                    model.story.selected_dialogue -= 1;
                    model.story.clamp_selection();
                }
                "story.dlg_next" => {
                    model.story.selected_dialogue += 1;
                    model.story.clamp_selection();
                }
                "story.dlg_add" => {
                    if let Err(e) = model.story.add_dialogue() {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                    }
                }
                "story.dlg_del" => {
                    if let Err(e) = model.story.remove_dialogue() {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                    }
                }
                _ => {}
            }
        }
        dialogue_x += 26.0;
    }
    cursor_y += 22.0;

    // Node row
    draw_text(
        ui,
        text,
        ppp,
        &format!(
            "{}: {}/{}",
            strings.story_nodes,
            if node_count == 0 {
                0
            } else {
                model.story.selected_node + 1
            },
            node_count
        ),
        left,
        cursor_y,
        10.0,
        text_color,
    )?;
    let mut node_x = left + 140.0;
    for (key, label) in [
        ("story.nd_prev", "<"),
        ("story.nd_next", ">"),
        ("story.nd_add", "+"),
        ("story.nd_del", "-"),
        ("story.nd_start", "S"),
    ] {
        let rect = make_rect(
            node_x,
            cursor_y - 2.0,
            node_x + 22.0,
            cursor_y + button_h - 2.0,
            content,
        );
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "story.nd_prev" if model.story.selected_node > 0 => {
                    model.story.selected_node -= 1;
                    model.story.clamp_selection();
                }
                "story.nd_next" => {
                    model.story.selected_node += 1;
                    model.story.clamp_selection();
                }
                "story.nd_add" => {
                    if let Err(e) = model.story.add_node() {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                    }
                }
                "story.nd_del" => {
                    if let Err(e) = model.story.remove_node() {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                    }
                }
                "story.nd_start" => {
                    if let Err(e) = model.story.set_start_node() {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                    }
                }
                _ => {}
            }
        }
        node_x += 26.0;
    }
    cursor_y += 22.0;
    // Node details
    let (node_id, speaker, lines, choices_len, node_next) =
        if let Some(dialogue) = model.story.current_dialogue() {
            if let Some(node) = dialogue.graph.nodes.get(model.story.selected_node) {
                (
                    node.id.clone(),
                    node.speaker.clone(),
                    node.lines.clone(),
                    node.choices.len(),
                    node.next.clone().unwrap_or_default(),
                )
            } else {
                (String::new(), String::new(), Vec::new(), 0, String::new())
            }
        } else {
            (String::new(), String::new(), Vec::new(), 0, String::new())
        };

    draw_text(
        ui,
        text,
        ppp,
        &fit_text_wide(
            &format!(
                "node: {}  speaker: {}  next: {}",
                node_id,
                speaker,
                if node_next.is_empty() {
                    "-"
                } else {
                    &node_next
                }
            ),
            (right - left).max(40.0),
            10.0,
        ),
        left,
        cursor_y,
        10.0,
        muted,
    )?;
    cursor_y += 14.0;
    // edit buttons
    let mut ex = left;
    for (key, label) in [
        ("story.edit_speaker", "Edit speaker"),
        ("story.edit_next", "Edit next"),
        ("story.add_line", "+Line"),
        ("story.del_line", "-Line"),
    ] {
        let w = (approx_text_width(label, 10.0) + 14.0).max(48.0);
        let rect = make_rect(
            ex,
            cursor_y - 2.0,
            ex + w,
            cursor_y + button_h - 2.0,
            content,
        );
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "story.edit_speaker" => model
                    .story
                    .begin_edit(crate::story::StoryEditField::NodeSpeaker, speaker.clone()),
                "story.edit_next" => model
                    .story
                    .begin_edit(crate::story::StoryEditField::NodeNext, node_next.clone()),
                "story.add_line" => {
                    if let Err(e) = model.story.add_line() {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                    }
                }
                "story.del_line" => {
                    let idx = lines.len().saturating_sub(1);
                    if let Err(e) = model.story.remove_line(idx) {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                    }
                }
                _ => {}
            }
        }
        ex += w + 4.0;
    }
    cursor_y += 22.0;

    // lines
    let max_lines = 3usize;
    for (i, line) in lines.iter().take(max_lines).enumerate() {
        draw_text(
            ui,
            text,
            ppp,
            &fit_text_wide(
                &format!("{}: {}", i + 1, line),
                (right - left - 70.0).max(40.0),
                10.0,
            ),
            left,
            cursor_y,
            10.0,
            text_color,
        )?;
        let rect = make_rect(
            right - 60.0,
            cursor_y - 2.0,
            right - 8.0,
            cursor_y + button_h - 2.0,
            content,
        );
        let key = format!("story.edit_line_{i}");
        if ui_button(ui, text, ppp, &key, rect, "Edit", true, muted)? {
            model
                .story
                .begin_edit(crate::story::StoryEditField::NodeLine(i), line.clone());
        }
        cursor_y += 20.0;
    }
    if lines.len() > max_lines {
        draw_text(
            ui,
            text,
            ppp,
            &format!("... +{} lines", lines.len() - max_lines),
            left,
            cursor_y,
            10.0,
            muted,
        )?;
        cursor_y += 14.0;
    }

    // choices
    draw_text(
        ui,
        text,
        ppp,
        &format!("{}: {}", strings.story_choices, choices_len),
        left,
        cursor_y,
        10.0,
        text_color,
    )?;
    let mut choice_x = left + 120.0;
    for (key, label) in [
        ("story.chc_prev", "<"),
        ("story.chc_next", ">"),
        ("story.chc_add", "+"),
        ("story.chc_del", "-"),
        ("story.chc_edit", "Edit"),
        ("story.chc_nextnode", "Next"),
    ] {
        let w = (approx_text_width(label, 10.0) + 12.0).max(22.0);
        let rect = make_rect(
            choice_x,
            cursor_y - 2.0,
            choice_x + w,
            cursor_y + button_h - 2.0,
            content,
        );
        if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
            match key {
                "story.chc_prev" if model.story.selected_choice > 0 => {
                    model.story.selected_choice -= 1;
                    model.story.clamp_selection();
                }
                "story.chc_next" => {
                    model.story.selected_choice += 1;
                    model.story.clamp_selection();
                }
                "story.chc_add" => {
                    if let Err(e) = model.story.add_choice() {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                    }
                }
                "story.chc_del" => {
                    if let Err(e) = model.story.remove_choice() {
                        model.story.last_error = Some(e.clone());
                        model.log_error(e.clone());
                    }
                }
                "story.chc_edit" => {
                    let cur = model
                        .story
                        .current_dialogue()
                        .and_then(|d| d.graph.nodes.get(model.story.selected_node))
                        .and_then(|n| n.choices.get(model.story.selected_choice))
                        .map(|c| c.text.clone())
                        .unwrap_or_default();
                    model
                        .story
                        .begin_edit(crate::story::StoryEditField::ChoiceText, cur);
                }
                "story.chc_nextnode" => {
                    let cur = model
                        .story
                        .current_dialogue()
                        .and_then(|d| d.graph.nodes.get(model.story.selected_node))
                        .and_then(|n| n.choices.get(model.story.selected_choice))
                        .and_then(|c| c.next.clone())
                        .unwrap_or_default();
                    model
                        .story
                        .begin_edit(crate::story::StoryEditField::ChoiceNext, cur);
                }
                _ => {}
            }
        }
        choice_x += w + 4.0;
        if choice_x > right - 40.0 {
            break;
        }
    }
    cursor_y += 22.0;

    // show selected choice
    if let Some(dialogue) = model.story.current_dialogue() {
        if let Some(node) = dialogue.graph.nodes.get(model.story.selected_node) {
            if let Some(choice) = node.choices.get(model.story.selected_choice) {
                draw_text(
                    ui,
                    text,
                    ppp,
                    &fit_text_wide(
                        &format!(
                            "choice {}: {} -> {}",
                            choice.text,
                            choice.next.clone().unwrap_or_else(|| "(end)".to_string()),
                            if choice.condition.is_some() {
                                "[cond]"
                            } else {
                                ""
                            }
                        ),
                        (right - left).max(40.0),
                        10.0,
                    ),
                    left,
                    cursor_y,
                    10.0,
                    muted,
                )?;
                cursor_y += 14.0;
            }
        }
    }

    // edit buffer
    if let Some(field) = &model.story.edit_field {
        draw_text(
            ui,
            text,
            ppp,
            &fit_text_wide(
                &format!(
                    "EDIT {:?}: {} (Enter=apply Esc=cancel)",
                    field, model.story.edit_buffer
                ),
                (right - left).max(40.0),
                10.0,
            ),
            left,
            cursor_y,
            10.0,
            accent,
        )?;
        cursor_y += 16.0;
    }

    // preview
    cursor_y += 4.0;
    draw_text(
        ui,
        text,
        ppp,
        &format!("{}:", strings.story_preview),
        left,
        cursor_y,
        11.0,
        accent,
    )?;
    cursor_y += 16.0;
    draw_text(
        ui,
        text,
        ppp,
        &fit_text_wide(
            &format!(
                "node={} speaker={} ended={} wait={}",
                model
                    .story
                    .preview
                    .active_node_id
                    .clone()
                    .unwrap_or_else(|| "-".to_string()),
                model.story.preview.active_speaker,
                model.story.preview.ended,
                model.story.preview.awaiting_choice
            ),
            (right - left).max(40.0),
            10.0,
        ),
        left,
        cursor_y,
        10.0,
        muted,
    )?;
    cursor_y += 14.0;
    draw_text(
        ui,
        text,
        ppp,
        &fit_text_wide(
            &format!("text: {}", model.story.preview.active_text),
            (right - left).max(40.0),
            10.0,
        ),
        left,
        cursor_y,
        10.0,
        text_color,
    )?;
    cursor_y += 14.0;
    let preview_choices: Vec<(usize, String, bool)> = model
        .story
        .preview
        .choices
        .iter()
        .take(4)
        .map(|c| (c.index, c.text.clone(), c.available))
        .collect();
    for (choice_index, choice_text, choice_available) in preview_choices {
        let label = format!(
            "[{}] {}{}",
            choice_index,
            if choice_available { "" } else { "(x) " },
            choice_text
        );
        let key = format!("story.pick_{choice_index}");
        let w = (approx_text_width(&label, 10.0) + 14.0).min((right - left).max(40.0));
        let rect = make_rect(
            left,
            cursor_y - 2.0,
            left + w,
            cursor_y + button_h - 2.0,
            content,
        );
        if ui_button(
            ui,
            text,
            ppp,
            &key,
            rect,
            &fit_text_wide(&label, w - 8.0, 10.0),
            choice_available,
            text_color,
        )? {
            if let Err(e) = model.story.preview_choose(choice_index) {
                model.story.last_error = Some(e.clone());
                model.log_error(e.clone());
            }
        }
        cursor_y += 20.0;
        if cursor_y > content.max.y - 20.0 {
            break;
        }
    }
    // preview log tail
    let max_log = 4usize;
    let log_start = model.story.preview.log.len().saturating_sub(max_log);
    for line in model.story.preview.log.iter().skip(log_start) {
        if cursor_y > content.max.y - 14.0 {
            break;
        }
        draw_text(
            ui,
            text,
            ppp,
            &fit_text_wide(line, (right - left).max(40.0), 9.0),
            left,
            cursor_y,
            9.0,
            muted,
        )?;
        cursor_y += 12.0;
    }

    // Runtime play/preview section (StoryRuntime)
    cursor_y += 6.0;
    if cursor_y <= content.max.y - 20.0 {
        draw_text(
            ui,
            text,
            ppp,
            &format!("{}:", strings.story_runtime),
            left,
            cursor_y,
            11.0,
            accent,
        )?;
        cursor_y += 16.0;

        let mut rx = left;
        let runtime_buttons: [(&str, &str); 6] = [
            ("story.rt_start", strings.story_runtime_start),
            ("story.rt_stop", strings.story_runtime_stop),
            ("story.rt_reset", strings.story_runtime_reset),
            ("story.rt_save", strings.story_runtime_save_state),
            ("story.rt_load", strings.story_runtime_load_state),
            ("story.rt_adv_scene", strings.story_runtime_advance),
        ];
        for (key, label) in runtime_buttons {
            let w = (approx_text_width(label, 10.0) + 14.0).max(44.0);
            if rx + w > right {
                rx = left;
                cursor_y += button_h + 4.0;
            }
            if cursor_y > content.max.y - 20.0 {
                break;
            }
            let rect = make_rect(rx, cursor_y, rx + w, cursor_y + button_h, content);
            if ui_button(ui, text, ppp, key, rect, label, true, text_color)? {
                match key {
                    "story.rt_start" => {
                        if let Err(e) = model.story.runtime_preview_start() {
                            model.log_error(e.clone());
                            model.status = "Ошибка запуска runtime предпросмотра".to_string();
                        } else {
                            model.status.clone_from(&model.story.runtime_preview.status);
                        }
                    }
                    "story.rt_stop" => {
                        model.story.runtime_preview_stop();
                        model.status.clone_from(&model.story.runtime_preview.status);
                    }
                    "story.rt_reset" => {
                        if let Err(e) = model.story.runtime_preview_reset() {
                            model.log_error(e.clone());
                            model.status = "Ошибка сброса runtime предпросмотра".to_string();
                        } else {
                            model.status.clone_from(&model.story.runtime_preview.status);
                        }
                    }
                    "story.rt_save" => match model.story.runtime_preview_save(&model.project_dir) {
                        Ok(()) => {
                            model.status = "Runtime state сохранён".to_string();
                            model.story.runtime_preview.status.clone_from(&model.status);
                            model.story.runtime_preview.error = None;
                        }
                        Err(e) => {
                            model.story.runtime_preview_sync_error(e.clone());
                            model.log_error(e);
                            model.status = "Ошибка сохранения runtime state".to_string();
                        }
                    },
                    "story.rt_load" => match model.story.runtime_preview_load(&model.project_dir) {
                        Ok(()) => {
                            model.status.clone_from(&model.story.runtime_preview.status);
                        }
                        Err(e) => {
                            model.story.runtime_preview_sync_error(e.clone());
                            model.log_error(e);
                            model.status = "Ошибка загрузки runtime state".to_string();
                        }
                    },
                    "story.rt_adv_scene" => {
                        if let Err(e) = model.story.runtime_preview_advance_scene() {
                            model.log_error(e.clone());
                            model.status = "Ошибка перехода сцены runtime".to_string();
                        } else {
                            model.status.clone_from(&model.story.runtime_preview.status);
                        }
                    }
                    _ => {}
                }
            }
            rx += w + 4.0;
        }
        cursor_y += button_h + 6.0;

        // runtime status
        let rt_status = if let Some(err) = &model.story.runtime_preview.error {
            err.clone()
        } else if model.story.runtime_preview.status.is_empty() {
            strings.story_runtime_no_active.to_string()
        } else {
            model.story.runtime_preview.status.clone()
        };
        let rt_status_color = if model.story.runtime_preview.error.is_some() {
            err_color
        } else {
            muted
        };
        draw_text(
            ui,
            text,
            ppp,
            &fit_text_wide(&rt_status, (right - left).max(40.0), 10.0),
            left,
            cursor_y,
            10.0,
            rt_status_color,
        )?;
        cursor_y += 14.0;

        if model.story.runtime_preview.runtime.is_some() {
            let scene_id = model
                .story
                .runtime_preview
                .runtime
                .as_ref()
                .unwrap()
                .current_scene()
                .to_string();
            let chapter_id = model
                .story
                .runtime_preview
                .runtime
                .as_ref()
                .unwrap()
                .current_chapter()
                .to_string();
            let objective_id = model
                .story
                .runtime_preview
                .runtime
                .as_ref()
                .unwrap()
                .current_objective()
                .unwrap_or("-")
                .to_string();
            let active_dialogue = model
                .story
                .runtime_preview
                .runtime
                .as_ref()
                .unwrap()
                .active_dialogue()
                .map_or_else(|| "-".to_string(), |(scene, dlg)| format!("{scene}:{dlg}"));
            draw_text(
                ui,
                text,
                ppp,
                &fit_text_wide(
                    &format!(
                        "{}: chapter={} scene={} objective={} dialog={}",
                        strings.story_runtime_state,
                        chapter_id,
                        scene_id,
                        objective_id,
                        active_dialogue
                    ),
                    (right - left).max(40.0),
                    9.0,
                ),
                left,
                cursor_y,
                9.0,
                text_color,
            )?;
            cursor_y += 13.0;

            // Next scene selector
            let next_scenes: Vec<String> = model
                .story
                .runtime_preview
                .runtime
                .as_ref()
                .unwrap()
                .next_scenes()
                .to_vec();
            if !next_scenes.is_empty() {
                let idx = model
                    .story
                    .runtime_preview
                    .selected_next_scene
                    .min(next_scenes.len().saturating_sub(1));
                model.story.runtime_preview.selected_next_scene = idx;
                let label = format!(
                    "next: {}/{} {}",
                    idx + 1,
                    next_scenes.len(),
                    next_scenes[idx]
                );
                draw_text(
                    ui,
                    text,
                    ppp,
                    &fit_text_wide(&label, (right - 90.0 - left).max(40.0), 9.0),
                    left,
                    cursor_y,
                    9.0,
                    muted,
                )?;
                let mut nx = right - 52.0;
                for (key, lab) in [("story.rt_ns_prev", "<"), ("story.rt_ns_next", ">")] {
                    let rect = make_rect(nx, cursor_y - 2.0, nx + 22.0, cursor_y + 16.0, content);
                    if ui_button(ui, text, ppp, key, rect, lab, true, text_color)? {
                        let max = next_scenes.len().saturating_sub(1);
                        let cur = model.story.runtime_preview.selected_next_scene;
                        model.story.runtime_preview.selected_next_scene = match key {
                            "story.rt_ns_prev" => cur.saturating_sub(1),
                            "story.rt_ns_next" => (cur + 1).min(max),
                            _ => cur,
                        };
                    }
                    nx += 26.0;
                }
                cursor_y += 18.0;
            }

            // Objectives list + actions
            let scene_opt = model
                .story
                .runtime_preview
                .runtime
                .as_ref()
                .unwrap()
                .scenario()
                .scene(&scene_id)
                .cloned();
            if let Some(scene) = scene_opt {
                let objectives = scene.objectives.clone();
                if !objectives.is_empty() {
                    let idx = model
                        .story
                        .runtime_preview
                        .selected_objective
                        .min(objectives.len().saturating_sub(1));
                    model.story.runtime_preview.selected_objective = idx;
                    let obj = &objectives[idx];
                    let status = model
                        .story
                        .runtime_preview
                        .runtime
                        .as_ref()
                        .unwrap()
                        .objective_status(&scene_id, &obj.id)
                        .unwrap_or(threetone::scenario_runtime::ObjectiveStatus::Pending);
                    let is_current = model
                        .story
                        .runtime_preview
                        .runtime
                        .as_ref()
                        .unwrap()
                        .current_objective()
                        == Some(obj.id.as_str());
                    let line = format!(
                        "{}: {}/{} {} [{}]{}",
                        strings.story_objectives,
                        idx + 1,
                        objectives.len(),
                        obj.id,
                        status.as_str(),
                        if is_current { " *" } else { "" }
                    );
                    draw_text(
                        ui,
                        text,
                        ppp,
                        &fit_text_wide(&line, (right - left).max(40.0), 9.0),
                        left,
                        cursor_y,
                        9.0,
                        text_color,
                    )?;
                    cursor_y += 13.0;
                    let mut ox = left;
                    let obj_buttons: [(&str, &str); 6] = [
                        ("story.rt_obj_prev", "<"),
                        ("story.rt_obj_next", ">"),
                        ("story.rt_obj_complete", strings.story_runtime_complete),
                        ("story.rt_obj_active", strings.story_runtime_active),
                        ("story.rt_obj_fail", strings.story_runtime_fail),
                        ("story.rt_obj_pending", strings.story_runtime_pending),
                    ];
                    for (key, lab) in obj_buttons {
                        let w = (approx_text_width(lab, 9.0) + 12.0).max(22.0);
                        if ox + w > right {
                            ox = left;
                            cursor_y += 18.0;
                        }
                        if cursor_y > content.max.y - 18.0 {
                            break;
                        }
                        let rect = make_rect(ox, cursor_y - 2.0, ox + w, cursor_y + 16.0, content);
                        if ui_button(ui, text, ppp, key, rect, lab, true, text_color)? {
                            match key {
                                "story.rt_obj_prev" => {
                                    model.story.runtime_preview.selected_objective =
                                        idx.saturating_sub(1);
                                }
                                "story.rt_obj_next" => {
                                    model.story.runtime_preview.selected_objective =
                                        (idx + 1).min(objectives.len().saturating_sub(1));
                                }
                                "story.rt_obj_complete" => {
                                    if let Err(e) = model.story.runtime_preview_complete_objective()
                                    {
                                        model.log_error(e.clone());
                                        model.status = "Ошибка завершения цели runtime".to_string();
                                    } else {
                                        model
                                            .status
                                            .clone_from(&model.story.runtime_preview.status);
                                    }
                                }
                                "story.rt_obj_active" => {
                                    if let Err(e) =
                                        model.story.runtime_preview_set_objective_status(
                                            threetone::scenario_runtime::ObjectiveStatus::Active,
                                        )
                                    {
                                        model.log_error(e.clone());
                                        model.status = "Ошибка статуса цели runtime".to_string();
                                    } else {
                                        model
                                            .status
                                            .clone_from(&model.story.runtime_preview.status);
                                    }
                                }
                                "story.rt_obj_fail" => {
                                    if let Err(e) =
                                        model.story.runtime_preview_set_objective_status(
                                            threetone::scenario_runtime::ObjectiveStatus::Failed,
                                        )
                                    {
                                        model.log_error(e.clone());
                                        model.status = "Ошибка статуса цели runtime".to_string();
                                    } else {
                                        model
                                            .status
                                            .clone_from(&model.story.runtime_preview.status);
                                    }
                                }
                                "story.rt_obj_pending" => {
                                    if let Err(e) =
                                        model.story.runtime_preview_set_objective_status(
                                            threetone::scenario_runtime::ObjectiveStatus::Pending,
                                        )
                                    {
                                        model.log_error(e.clone());
                                        model.status = "Ошибка статуса цели runtime".to_string();
                                    } else {
                                        model
                                            .status
                                            .clone_from(&model.story.runtime_preview.status);
                                    }
                                }
                                _ => {}
                            }
                        }
                        ox += w + 4.0;
                    }
                    cursor_y += 18.0;
                }

                // Variables (compact: show selected + set)
                let vars: Vec<(
                    String,
                    threetone::scenario::ScenarioVariableKind,
                    threetone::scenario::ScenarioValue,
                )> = {
                    let rt = model.story.runtime_preview.runtime.as_ref().unwrap();
                    rt.scenario()
                        .variables
                        .iter()
                        .map(|(name, var)| {
                            (
                                name.clone(),
                                var.kind,
                                rt.get_variable(name)
                                    .cloned()
                                    .unwrap_or(var.initial.clone()),
                            )
                        })
                        .collect()
                };
                if !vars.is_empty() {
                    let vidx = model
                        .story
                        .runtime_preview
                        .selected_variable
                        .min(vars.len().saturating_sub(1));
                    model.story.runtime_preview.selected_variable = vidx;
                    let (vname, vkind, vval) = &vars[vidx];
                    let kind_name = match vkind {
                        threetone::scenario::ScenarioVariableKind::Bool => "bool",
                        threetone::scenario::ScenarioVariableKind::Int => "int",
                        threetone::scenario::ScenarioVariableKind::Text => "text",
                    };
                    draw_text(
                        ui,
                        text,
                        ppp,
                        &fit_text_wide(
                            &format!(
                                "{}: {}/{} {}:{} = {}",
                                strings.story_runtime_vars,
                                vidx + 1,
                                vars.len(),
                                vname,
                                kind_name,
                                crate::story::scenario_value_display(vval)
                            ),
                            (right - left).max(40.0),
                            9.0,
                        ),
                        left,
                        cursor_y,
                        9.0,
                        muted,
                    )?;
                    cursor_y += 13.0;
                    let mut vx = left;
                    for (key, lab) in [("story.rt_var_prev", "<"), ("story.rt_var_next", ">")] {
                        let rect =
                            make_rect(vx, cursor_y - 2.0, vx + 22.0, cursor_y + 16.0, content);
                        if ui_button(ui, text, ppp, key, rect, lab, true, text_color)? {
                            let max = vars.len().saturating_sub(1);
                            let cur = model.story.runtime_preview.selected_variable;
                            model.story.runtime_preview.selected_variable = match key {
                                "story.rt_var_prev" => cur.saturating_sub(1),
                                "story.rt_var_next" => (cur + 1).min(max),
                                _ => cur,
                            };
                            if let Some((name, _, value)) =
                                vars.get(model.story.runtime_preview.selected_variable)
                            {
                                model.story.runtime_preview.variable_input =
                                    crate::story::scenario_value_display(value);
                                let _ = name;
                            }
                        }
                        vx += 26.0;
                    }
                    let input_w = (right - vx - 90.0).clamp(60.0, 220.0);
                    let input_rect =
                        make_rect(vx, cursor_y - 2.0, vx + input_w, cursor_y + 16.0, content);
                    let input_label = if model.story.runtime_preview.variable_input.is_empty() {
                        crate::story::scenario_value_display(vval)
                    } else {
                        model.story.runtime_preview.variable_input.clone()
                    };
                    // show as button-like field; clicking cycles simple bool or sets from selected? We'll use edit buffer via a simple toggle for bool.
                    if ui_button(
                        ui,
                        text,
                        ppp,
                        "story.rt_var_input",
                        input_rect,
                        &fit_text_wide(&input_label, input_w - 8.0, 9.0),
                        true,
                        text_color,
                    )? {
                        // For bool, toggle directly. For others, preload current value and use edit buffer.
                        match vkind {
                            threetone::scenario::ScenarioVariableKind::Bool => {
                                let new_val = match vval {
                                    threetone::scenario::ScenarioValue::Bool(true) => "false",
                                    _ => "true",
                                };
                                model.story.runtime_preview.variable_input = new_val.to_string();
                                if let Err(e) = model.story.runtime_preview_set_variable() {
                                    model.log_error(e.clone());
                                    model.status =
                                        "Ошибка установки переменной runtime".to_string();
                                } else {
                                    model.status.clone_from(&model.story.runtime_preview.status);
                                }
                            }
                            threetone::scenario::ScenarioVariableKind::Int => {
                                // cycle +1 as a simple UI affordance without text input plumbing
                                let next = match vval {
                                    threetone::scenario::ScenarioValue::Int(n) => {
                                        n.saturating_add(1).to_string()
                                    }
                                    _ => "0".to_string(),
                                };
                                model.story.runtime_preview.variable_input = next;
                                if let Err(e) = model.story.runtime_preview_set_variable() {
                                    model.log_error(e.clone());
                                    model.status =
                                        "Ошибка установки переменной runtime".to_string();
                                } else {
                                    model.status.clone_from(&model.story.runtime_preview.status);
                                }
                            }
                            threetone::scenario::ScenarioVariableKind::Text => {
                                // load current into edit buffer; user can type using normal edit flow not available here.
                                // Provide a minimal deterministic toggle between known values is not possible; keep as display.
                                model.story.runtime_preview.variable_input =
                                    crate::story::scenario_value_display(vval);
                                model.story.runtime_preview.status = "Текстовую переменную задайте через OGON/код (UI без ввода строки)".to_string();
                            }
                        }
                    }
                    let set_rect = make_rect(
                        vx + input_w + 4.0,
                        cursor_y - 2.0,
                        vx + input_w + 58.0,
                        cursor_y + 16.0,
                        content,
                    );
                    if ui_button(
                        ui,
                        text,
                        ppp,
                        "story.rt_var_set",
                        set_rect,
                        strings.story_runtime_set_var,
                        true,
                        text_color,
                    )? {
                        if model.story.runtime_preview.variable_input.trim().is_empty() {
                            model.story.runtime_preview.variable_input =
                                crate::story::scenario_value_display(vval);
                        }
                        if let Err(e) = model.story.runtime_preview_set_variable() {
                            model.log_error(e.clone());
                            model.status = "Ошибка установки переменной runtime".to_string();
                        } else {
                            model.status.clone_from(&model.story.runtime_preview.status);
                        }
                    }
                    cursor_y += 18.0;
                }

                // Runtime dialogue controls
                let dialogues = scene.dialogues.clone();
                if !dialogues.is_empty() {
                    let didx = model
                        .story
                        .runtime_preview
                        .selected_dialogue
                        .min(dialogues.len().saturating_sub(1));
                    model.story.runtime_preview.selected_dialogue = didx;
                    let dlg = &dialogues[didx];
                    draw_text(
                        ui,
                        text,
                        ppp,
                        &fit_text_wide(
                            &format!(
                                "{}: {}/{} {}",
                                strings.story_runtime_dialogue,
                                didx + 1,
                                dialogues.len(),
                                dlg.id
                            ),
                            (right - left).max(40.0),
                            9.0,
                        ),
                        left,
                        cursor_y,
                        9.0,
                        text_color,
                    )?;
                    cursor_y += 13.0;
                    let mut dx = left;
                    for (key, lab) in [
                        ("story.rt_dlg_prev", "<"),
                        ("story.rt_dlg_next", ">"),
                        ("story.rt_dlg_start", strings.story_runtime_start_dialogue),
                        ("story.rt_dlg_step", strings.story_runtime_dialogue_step),
                    ] {
                        let w = (approx_text_width(lab, 9.0) + 12.0).max(22.0);
                        if dx + w > right {
                            dx = left;
                            cursor_y += 18.0;
                        }
                        if cursor_y > content.max.y - 18.0 {
                            break;
                        }
                        let rect = make_rect(dx, cursor_y - 2.0, dx + w, cursor_y + 16.0, content);
                        if ui_button(ui, text, ppp, key, rect, lab, true, text_color)? {
                            match key {
                                "story.rt_dlg_prev" => {
                                    model.story.runtime_preview.selected_dialogue =
                                        didx.saturating_sub(1);
                                }
                                "story.rt_dlg_next" => {
                                    model.story.runtime_preview.selected_dialogue =
                                        (didx + 1).min(dialogues.len().saturating_sub(1));
                                }
                                "story.rt_dlg_start" => {
                                    if let Err(e) = model.story.runtime_preview_start_dialogue() {
                                        model.log_error(e.clone());
                                        model.status = "Ошибка запуска диалога runtime".to_string();
                                    } else {
                                        model
                                            .status
                                            .clone_from(&model.story.runtime_preview.status);
                                    }
                                }
                                "story.rt_dlg_step" => {
                                    if let Err(e) = model.story.runtime_preview_advance_dialogue() {
                                        model.log_error(e.clone());
                                        model.status = "Ошибка шага диалога runtime".to_string();
                                    } else {
                                        model
                                            .status
                                            .clone_from(&model.story.runtime_preview.status);
                                    }
                                }
                                _ => {}
                            }
                        }
                        dx += w + 4.0;
                    }
                    cursor_y += 18.0;
                }
            }

            // Active dialogue view
            let view_opt = model
                .story
                .runtime_preview
                .runtime
                .as_ref()
                .unwrap()
                .dialogue_view()
                .cloned();
            if let Some(view) = view_opt {
                draw_text(
                    ui,
                    text,
                    ppp,
                    &fit_text_wide(
                        &format!("{}: {} / {}", view.node_id, view.speaker, view.text),
                        (right - left).max(40.0),
                        9.0,
                    ),
                    left,
                    cursor_y,
                    9.0,
                    text_color,
                )?;
                cursor_y += 13.0;
                for choice in view.choices.iter().take(4) {
                    if cursor_y > content.max.y - 16.0 {
                        break;
                    }
                    let label = format!(
                        "[{}] {}{}",
                        choice.index,
                        if choice.available { "" } else { "(x) " },
                        choice.text
                    );
                    let key = format!("story.rt_choice_{}", choice.index);
                    let w = (approx_text_width(&label, 9.0) + 12.0).min((right - left).max(40.0));
                    let rect = make_rect(left, cursor_y - 2.0, left + w, cursor_y + 16.0, content);
                    if ui_button(
                        ui,
                        text,
                        ppp,
                        &key,
                        rect,
                        &fit_text_wide(&label, w - 8.0, 9.0),
                        choice.available,
                        text_color,
                    )? {
                        if let Err(e) = model.story.runtime_preview_choose_dialogue(choice.index) {
                            model.log_error(e.clone());
                            model.status = "Ошибка выбора runtime".to_string();
                        } else {
                            model.status.clone_from(&model.story.runtime_preview.status);
                        }
                    }
                    cursor_y += 18.0;
                }
            }
        }

        // runtime log
        draw_text(
            ui,
            text,
            ppp,
            &format!("{}:", strings.story_runtime_log),
            left,
            cursor_y,
            10.0,
            accent,
        )?;
        cursor_y += 14.0;
        let rt_lines = model.story.runtime_preview_log_lines();
        let max_rt = 6usize;
        let start = rt_lines.len().saturating_sub(max_rt);
        for line in rt_lines.iter().skip(start) {
            if cursor_y > content.max.y - 12.0 {
                break;
            }
            draw_text(
                ui,
                text,
                ppp,
                &fit_text_wide(line, (right - left).max(40.0), 9.0),
                left,
                cursor_y,
                9.0,
                muted,
            )?;
            cursor_y += 12.0;
        }
    }

    let _ = ui.draw_list_mut().pop_clip();
    Ok(())
}
