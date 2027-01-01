//! Interactive editor frontend: input routing, dock rendering, panels, toolbar,
//! status bar, and viewport 3D submission.
//!
//! This module is pure UI composition over [`EditorModel`]: it feeds normalized
//! input into the immediate-mode widgets and dock state, draws every panel into a
//! single [`UiDrawList`], and records the 3D viewport pass through [`ViewportScene`].

use std::path::{Path, PathBuf};

use threetone::input::InputSnapshot;
use threetone::profile::{FrameProfiler, ProfileSummary};
use threetone::render::Renderer;
use threetone::ui_core::{
    ClipRect, Color, KeyCode, Modifiers, PointerButton, PointerId, Rect, UiEvent, UiInput,
    UiShader, UiTheme, Vec2,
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
    ContentKind, EditorCommand, EditorModel, GraphInteraction, Panel, ParamControl, ParamValue,
    ThemeMode, CONSOLE_CAPACITY, DOCK_TAB_BAR_HEIGHT, SPARKLINE_BARS,
};
use crate::scene::{SceneFrame, ViewportScene};
use crate::text::TextPainter;

/// Toolbar height in logical pixels.
pub const TOOLBAR_HEIGHT: f32 = 34.0;
/// Status bar height in logical pixels.
pub const STATUS_HEIGHT: f32 = 22.0;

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
    Pan,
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
    console_max_scroll: &'a mut usize,
    content_max_scroll: &'a mut usize,
    inspector_max_scroll: &'a mut f32,
    inspector_scroll: &'a mut f32,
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
    viewport_drag: Option<ViewportDrag>,
    node_canvas_rect: Option<Rect>,
    viewport_content_rect: Option<Rect>,
    console_max_scroll: usize,
    content_max_scroll: usize,
    inspector_max_scroll: f32,
    inspector_scroll: f32,
    ui_submit_error: Option<String>,
}

impl EditorApp {
    /// Create the editor application at the given logical window size.
    pub fn new(
        project_path: PathBuf,
        content_dir: Option<PathBuf>,
        window_size: [u32; 2],
    ) -> Result<Self, String> {
        let mut model = EditorModel::new(project_path, content_dir.as_deref());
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
            viewport_drag: None,
            node_canvas_rect: None,
            viewport_content_rect: None,
            console_max_scroll: 0,
            content_max_scroll: 0,
            inspector_max_scroll: 0.0,
            inspector_scroll: 0.0,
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
        Ok(())
    }

    /// Process one frame of input and rebuild the UI draw list.
    pub fn update(&mut self, dt: f32, snapshot: &InputSnapshot, window_size: [u32; 2]) {
        if let Err(error) = self.update_geometry(window_size) {
            self.model.log_error(error);
            return;
        }
        self.model.begin_frame(dt);
        self.model.apply_navigation_keys(snapshot, dt);
        self.model.handle_shortcuts(snapshot);
        if self.model.quit {
            return;
        }
        self.text.set_lang(self.model.lang);
        if let Some(scene) = self.scene.as_mut() {
            scene.set_lang(self.model.lang);
        }
        let pointer = self.pointer_frame(snapshot);
        self.dispatch_pointer(&pointer);
        self.update_panel_geometry();
        let lang = self.model.lang;
        let ui_input = match build_ui_input(snapshot, dt, self.window_size, self.ppp) {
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
        }
    }

    fn find_panel_content(&self, panel: Panel) -> Option<Rect> {
        find_panel_content(self.model.dock.layout(), self.dock_viewport, panel)
    }

    fn update_panel_geometry(&mut self) {
        self.viewport_content_rect = self.find_panel_content(Panel::Viewport);
        self.node_canvas_rect = self.find_panel_content(Panel::NodeGraph);
    }

    fn dispatch_pointer(&mut self, frame: &PointerFrame) {
        let dock_viewport = self.dock_viewport;
        let cursor = frame.cursor;
        let mut dock_consumed = false;

        if frame.primary_pressed && dock_viewport.contains(cursor) {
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
                        self.viewport_drag = Some(ViewportDrag::Orbit);
                    }
                    Panel::NodeGraph => {
                        let buttons = graph_button_rects(hit.content);
                        if !buttons.iter().any(|rect| rect.contains(cursor)) {
                            let local = Vec2::new(
                                cursor.x - hit.content.min.x,
                                cursor.y - hit.content.min.y,
                            );
                            self.model.graph_pointer_press(local, frame.shift);
                            if !self.model.graph.selected_nodes().is_empty()
                                || !self.model.graph.selected_links().is_empty()
                            {
                                self.model.content.select(None);
                            }
                        }
                    }
                    Panel::Inspector
                    | Panel::Console
                    | Panel::Content
                    | Panel::Profiler
                    | Panel::Location => {}
                }
            }
        }
        if content_allowed && (frame.secondary_pressed || frame.middle_pressed) {
            if let Some(hit) = hovered {
                match hit.panel {
                    Panel::Viewport => self.viewport_drag = Some(ViewportDrag::Pan),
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
                    | Panel::Location => {}
                }
            }
        }

        if let Some(drag) = self.viewport_drag {
            match drag {
                ViewportDrag::Orbit => self.model.viewport.orbit(frame.delta.x, frame.delta.y),
                ViewportDrag::Pan => self.model.viewport.pan(frame.delta.x, frame.delta.y),
            }
            if matches!(drag, ViewportDrag::Orbit) && frame.primary_released {
                self.viewport_drag = None;
            }
            if matches!(drag, ViewportDrag::Pan)
                && (frame.secondary_released || frame.middle_released)
            {
                self.viewport_drag = None;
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

        if frame.wheel != 0.0 && !self.model.dock.is_dragging() {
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
                    Panel::Console => {
                        let lines = (frame.wheel * 3.0).round() as i64;
                        self.model.console.scroll_by(lines, self.console_max_scroll);
                    }
                    Panel::Content => {
                        let lines = (frame.wheel * 3.0).round() as i32;
                        if lines > 0 {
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
                    Panel::Profiler | Panel::Location => {}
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

    fn build_frame(&mut self) -> Result<(), String> {
        let theme = ui_theme(self.model.theme);
        let scene_error = self.scene.as_ref().and_then(|scene| scene.error());
        let content_dir = self.content_dir.as_deref();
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
            console_max_scroll: &mut self.console_max_scroll,
            content_max_scroll: &mut self.content_max_scroll,
            inspector_max_scroll: &mut self.inspector_max_scroll,
            inspector_scroll: &mut self.inspector_scroll,
        };
        build_frame(&mut ctx)
    }

    /// Submit the 3D viewport pass and the UI draw list for the current frame.
    pub fn render(&mut self, renderer: &mut dyn Renderer) {
        let [width, height] = self.framebuffer;
        if width == 0 || height == 0 {
            return;
        }
        let location_active = self.model.location.active;
        let background = if location_active {
            [0.032, 0.042, 0.068, 1.0]
        } else {
            scene_background(self.model.theme)
        };
        let viewport_rect = self.viewport_content_rect;
        let (log_message, scene_failed) = if let Some(scene) = self.scene.as_mut() {
            let location = if location_active {
                self.model
                    .location
                    .scene
                    .as_ref()
                    .map(|scene| LocationPreviewFrame {
                        scene,
                        revision: self.model.location.revision,
                        time: self.model.sim_time,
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

fn build_ui_input(
    snapshot: &InputSnapshot,
    dt: f32,
    window_size: Vec2,
    ppp: f32,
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

fn approx_text_width(text: &str, size: f32) -> f32 {
    text.chars().count() as f32 * size * 0.56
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
    let list = ui.draw_list_mut();
    text.draw(list, value, x, y, size, rgba(color), ppp)?;
    Ok(())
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
    let response = ui
        .button(key, rect, enabled)
        .map_err(|error| error.to_string())?;
    if !label.is_empty() {
        let width = approx_text_width(label, 12.0);
        let x = rect.min.x + ((rect.width() - width) * 0.5).max(2.0);
        let y = rect.min.y + (rect.height() - 15.0) * 0.5;
        draw_text(ui, text, ppp, label, x, y, 12.0, fg)?;
    }
    Ok(response.clicked())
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
    let line_height = size * 1.38;
    let mut cursor_y = y;
    for line in lines {
        draw_text(ui, text, ppp, &line, x, cursor_y, size, color)?;
        cursor_y += line_height;
    }
    Ok(cursor_y)
}

fn build_frame(ctx: &mut FrameCtx<'_>) -> Result<(), String> {
    // 1. Dock chrome (leaf tab bars, tabs, close buttons, splitters, floating frames).
    let lang = ctx.model.lang;
    let dock_list = ctx
        .model
        .dock
        .build_draw_list(ctx.dock_viewport, ctx.ppp)
        .map_err(|error| lang::msg_with_error(lang, lang.s().err_dock_draw, &error.to_string()))?;
    ctx.ui.draw_list_mut().batches.extend(dock_list.batches);

    // 2. Toolbar.
    draw_toolbar(ctx)?;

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

    // 5. Status bar.
    draw_status_bar(ctx)?;
    Ok(())
}

fn draw_panel(
    ctx: &mut FrameCtx<'_>,
    panel: Panel,
    content: Rect,
    leaf: Rect,
    floating: bool,
) -> Result<(), String> {
    if content.is_empty() {
        return Ok(());
    }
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

fn toolbar_button_width(label: &str) -> f32 {
    (approx_text_width(label, 12.0) + 14.0).max(44.0)
}

fn draw_toolbar(ctx: &mut FrameCtx<'_>) -> Result<(), String> {
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        window_size,
        ..
    } = ctx;
    let ppp = *ppp;
    let lang = model.lang;
    let s = lang.s();
    let full = make_rect(
        0.0,
        0.0,
        window_size.x,
        TOOLBAR_HEIGHT,
        Rect::new(Vec2::ZERO, Vec2::new(1.0, 1.0)).unwrap_or_default(),
    );
    fill_rect(ui, ppp, full, theme.colors.surface_alt)?;
    let border = make_rect(
        0.0,
        TOOLBAR_HEIGHT - 1.0,
        window_size.x,
        TOOLBAR_HEIGHT,
        full,
    );
    fill_rect(ui, ppp, border, theme.colors.border)?;
    if let Err(error) = ui
        .draw_list_mut()
        .push_clip(ClipRect::from_logical(full, ppp).map_err(|e| e.to_string())?)
    {
        return Err(error.to_string());
    }
    let result = (|| -> Result<(), String> {
        draw_text(
            ui,
            text,
            ppp,
            s.win_title,
            10.0,
            8.0,
            14.0,
            theme.colors.accent,
        )?;
        let mut x = 10.0 + approx_text_width(s.win_title, 14.0) + 16.0;
        let button_y = 5.0;
        let button_h = 24.0;
        let run_label = if model.viewport.running {
            s.cmd_stop
        } else {
            s.cmd_run
        };
        let pause_label = if model.viewport.paused {
            s.cmd_resume
        } else {
            s.cmd_pause
        };
        let commands: [(EditorCommand, &str); 9] = [
            (EditorCommand::New, s.cmd_new),
            (EditorCommand::Open, s.cmd_open),
            (EditorCommand::Save, s.cmd_save),
            (EditorCommand::Validate, s.cmd_validate),
            (EditorCommand::RunStop, run_label),
            (EditorCommand::Pause, pause_label),
            (EditorCommand::Step, s.cmd_step),
            (EditorCommand::Theme, s.cmd_theme),
            (EditorCommand::Quit, s.cmd_quit),
        ];
        for (command, label) in commands {
            let width = toolbar_button_width(label);
            if x + width > window_size.x - 4.0 {
                break;
            }
            let rect = make_rect(x, button_y, x + width, button_y + button_h, full);
            let key = format!("toolbar.cmd.{command:?}");
            if ui_button(ui, text, ppp, &key, rect, label, true, theme.colors.text)? {
                model.execute_command(command);
            }
            x += width + 4.0;
        }
        x += 8.0;
        for panel in Panel::ALL {
            let label = panel.toggle_label(lang);
            let width = (approx_text_width(label, 11.0) + 16.0).max(38.0);
            if x + width > window_size.x - 4.0 {
                break;
            }
            let rect = make_rect(x, button_y, x + width, button_y + button_h, full);
            let key = format!("toolbar.panel.{}", panel.persisted_name());
            let is_open = model.dock.layout().is_open(panel.id());
            let fg = if is_open {
                theme.colors.accent
            } else {
                theme.colors.text_muted
            };
            if ui_button(ui, text, ppp, &key, rect, label, true, fg)? {
                model.toggle_panel(panel);
            }
            x += width + 3.0;
        }
        let lang_label = if lang == Lang::Ru {
            s.lang_button_ru
        } else {
            s.lang_button_en
        };
        let lang_width = toolbar_button_width(lang_label);
        if x + lang_width <= window_size.x - 4.0 {
            let rect = make_rect(x, button_y, x + lang_width, button_y + button_h, full);
            if ui_button(
                ui,
                text,
                ppp,
                "toolbar.lang",
                rect,
                lang_label,
                true,
                theme.colors.text,
            )? {
                model.execute_command(EditorCommand::Language);
            }
        }
        Ok(())
    })();
    let _ = ui.draw_list_mut().pop_clip();
    result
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
        let _ = draw_text(
            ui,
            text,
            ppp,
            panel.title(lang),
            tab.rect.min.x + 8.0,
            tab.rect.min.y + 7.0,
            12.0,
            color,
        );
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
        let _ = draw_text(
            ui,
            text,
            ppp,
            panel.title(lang),
            floating.title_rect.min.x + 8.0,
            floating.title_rect.min.y + 7.0,
            12.0,
            theme.colors.text,
        );
        let _ = ui.draw_list_mut().pop_clip();
    }
    Ok(())
}

fn draw_viewport_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        scene_error,
        ..
    } = ctx;
    let ppp = *ppp;
    let lang = model.lang;
    let s = lang.s();
    if let Some(error) = *scene_error {
        fill_rect(ui, ppp, content, theme.colors.surface)?;
        draw_text(
            ui,
            text,
            ppp,
            s.viewport_unavailable,
            content.min.x + 12.0,
            content.min.y + 12.0,
            14.0,
            theme.colors.danger,
        )?;
        let _ = draw_wrapped(
            ui,
            text,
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
    let strip_width = (content.width() - 16.0).clamp(80.0, 430.0);
    let strip = make_rect(
        content.min.x + 8.0,
        content.min.y + 8.0,
        content.min.x + 8.0 + strip_width,
        content.min.y + 8.0 + 68.0,
        content,
    );
    fill_rect(ui, ppp, strip, Color::new(10, 13, 18, 190))?;
    outline_rect(ui, ppp, strip, 1.0, Color::new(60, 72, 90, 220))?;
    draw_text(
        ui,
        text,
        ppp,
        s.viewport_header,
        strip.min.x + 8.0,
        strip.min.y + 6.0,
        12.0,
        Color::new(140, 200, 255, 255),
    )?;
    draw_text(
        ui,
        text,
        ppp,
        s.viewport_controls,
        strip.min.x + 8.0,
        strip.min.y + 24.0,
        10.0,
        Color::new(200, 212, 228, 240),
    )?;
    let visible_text = if model.viewport.applied.visible {
        s.viewport_yes
    } else {
        s.viewport_no
    };
    let location_name = model.location.scene().map_or_else(
        || s.location_no_scene.to_string(),
        |scene| scene.name.clone(),
    );
    let state_line = if model.location.active {
        format!(
            "{}: {} · {} {} · {} {}",
            s.location_active_tag,
            location_name,
            model.location.object_count(),
            s.location_objects,
            model
                .location
                .scene()
                .map_or(0, |scene| scene.materials.len()),
            s.location_materials
        )
    } else {
        format!(
            "{} {} · {} {} · {} {:.2} · {} {} · {} {:.2} {}",
            s.viewport_mesh,
            model.viewport.mesh_shape.display_name(lang),
            s.viewport_tex,
            model.viewport.texture_preview.display_name(lang),
            s.viewport_speed,
            model.viewport.applied.speed,
            s.viewport_visible,
            visible_text,
            s.viewport_phase,
            model.viewport.phase,
            s.unit_rad
        )
    };
    draw_text(
        ui,
        text,
        ppp,
        &state_line,
        strip.min.x + 8.0,
        strip.min.y + 42.0,
        10.0,
        Color::new(178, 192, 210, 235),
    )?;
    let hint = if model.viewport.running && !model.viewport.paused {
        s.playback_running
    } else if model.viewport.running {
        s.playback_paused
    } else {
        s.playback_stopped
    };
    draw_text(
        ui,
        text,
        ppp,
        hint,
        strip.min.x + 8.0,
        strip.min.y + 56.0,
        10.0,
        Color::new(150, 210, 170, 235),
    )?;
    // Location mode button in the top-right corner of the 3D viewport.
    let toggle_label = if model.location.active {
        s.location_toggle_off
    } else {
        s.location_toggle_on
    };
    let button_w = approx_text_width(toggle_label, 12.0) + 24.0;
    if content.width() > button_w + 24.0 {
        let toggle_rect = make_rect(
            content.max.x - button_w - 8.0,
            content.min.y + 8.0,
            content.max.x - 8.0,
            content.min.y + 32.0,
            content,
        );
        if ui_button(
            ui,
            text,
            ppp,
            "viewport.location.toggle",
            toggle_rect,
            toggle_label,
            true,
            Color::new(180, 225, 255, 255),
        )? {
            model.location_toggle_active();
        }
    }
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

    // Minimap caption.
    let minimap_width = (content.width() * 0.22).clamp(90.0, 160.0);
    let minimap_height = minimap_width * 0.62;
    if content.width() >= 220.0 && content.height() >= 160.0 {
        let mapping = make_rect(
            content.max.x - 10.0 - minimap_width,
            content.max.y - 10.0 - minimap_height,
            content.max.x - 10.0,
            content.max.y - 10.0,
            content,
        );
        let _ = draw_text(
            ui,
            text,
            ppp,
            s.minimap,
            mapping.min.x + 5.0,
            mapping.min.y + 3.0,
            9.0,
            Color::new(150, 170, 196, 230),
        );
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

fn draw_inspector_panel(ctx: &mut FrameCtx<'_>, content: Rect) -> Result<(), String> {
    let FrameCtx {
        ui,
        text,
        model,
        theme,
        ppp,
        inspector_scroll,
        inspector_max_scroll,
        content_dir,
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
    } else if let Some(item) = model.content.selected_item().cloned() {
        y += draw_wrapped(
            ui,
            text,
            ppp,
            &format!("{}: {}", s.inspector_content, item.name),
            x,
            y,
            right - x,
            14.0,
            accent,
        )?;
        draw_text(
            ui,
            text,
            ppp,
            &format!(
                "{}: {} ({})",
                s.inspector_kind,
                item.kind.label(lang),
                item.kind.display_name(lang)
            ),
            x,
            y,
            11.0,
            text_color,
        )?;
        y += 17.0;
        y = draw_wrapped(
            ui,
            text,
            ppp,
            &item.detail,
            x,
            y,
            (right - x).max(40.0),
            11.0,
            muted,
        )?;
        let source_line = match &item.source {
            crate::model::ContentSource::Builtin => s.inspector_source_builtin.to_string(),
            crate::model::ContentSource::File(path) => {
                format!("{}: {}", s.inspector_source_file, path.display())
            }
        };
        y = draw_wrapped(
            ui,
            text,
            ppp,
            &source_line,
            x,
            y,
            (right - x).max(40.0),
            10.0,
            muted,
        )?;
        y += 8.0;
        let apply_rect = make_rect(x, y, x + 118.0, y + 24.0, content);
        let refresh_rect = make_rect(x + 124.0, y, x + 206.0, y + 24.0, content);
        if ui_button(
            ui,
            text,
            ppp,
            "insp.content_apply",
            apply_rect,
            s.inspector_content_apply,
            true,
            text_color,
        )? {
            let _ = model.apply_selected_content();
        }
        if ui_button(
            ui,
            text,
            ppp,
            "insp.content_refresh",
            refresh_rect,
            s.inspector_content_refresh,
            true,
            text_color,
        )? {
            model.refresh_content(*content_dir);
        }
        y += 32.0;
    } else {
        draw_text(ui, text, ppp, s.panel_inspector, x, y, 14.0, accent)?;
        y += 22.0;
        y = draw_wrapped(
            ui,
            text,
            ppp,
            s.inspector_help,
            x,
            y,
            (right - x).max(40.0),
            11.0,
            muted,
        )?;
        y += 10.0;
        let project_line = format!(
            "{}: {}",
            s.inspector_project_file,
            model.project_path.display()
        );
        y = draw_wrapped(
            ui,
            text,
            ppp,
            &project_line,
            x,
            y,
            (right - x).max(40.0),
            10.0,
            muted,
        )?;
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
        ..
    } = ctx;
    let ppp = *ppp;
    let lang = model.lang;
    let s = lang.s();
    let x = content.min.x + 8.0;
    let right = content.max.x - 8.0;
    let mut y = content.min.y + 6.0;
    let accent = theme.colors.accent;
    let text_color = theme.colors.text;
    let muted = theme.colors.text_muted;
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
            true,
            text_color,
        )? {
            model.location_generate();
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
            true,
            text_color,
        )? {
            model.location_cycle_preset();
        }
    }
    y += button_h + 4.0;

    // Row 2: save/load JSON, seed controls, object selection.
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
            true,
            text_color,
        )? {
            model.location_nudge_seed(-1);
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
            true,
            text_color,
        )? {
            model.location_nudge_seed(1);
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
        if clicked {
            model.graph.clear_selection();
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
        let mut x = 8.0;
        let text_y = top + 4.0;
        let fps_label = format!(
            "КАДР/С {fps:5.1} · {:.2} {} · {} {}",
            summary.total.average_milliseconds(),
            s.profiler_ms,
            summary.samples,
            s.status_frames
        );
        draw_text(
            ui,
            text,
            ppp,
            &fps_label,
            x,
            text_y,
            11.0,
            theme.colors.text_muted,
        )?;
        x += approx_text_width(&fps_label, 11.0) + 14.0;

        let selection = if let Some(node) = model.graph.selected_nodes().iter().next() {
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
        } else if let Some(item) = model.content.selected_item() {
            format!("{} {}", s.status_sel_content, item.name)
        } else {
            s.status_sel_none.to_string()
        };
        draw_text(
            ui,
            text,
            ppp,
            &selection,
            x,
            text_y,
            11.0,
            theme.colors.text,
        )?;
        x += approx_text_width(&selection, 11.0) + 14.0;

        let zoom_label = format!(
            "{} {:.2} · {} {}",
            s.status_graph_zoom,
            model.graph.camera().zoom(),
            s.status_theme,
            model.theme.display_name(lang)
        );
        draw_text(
            ui,
            text,
            ppp,
            &zoom_label,
            x,
            text_y,
            11.0,
            theme.colors.text_muted,
        )?;
        x += approx_text_width(&zoom_label, 11.0) + 14.0;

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
        draw_text(
            ui,
            text,
            ppp,
            &history_label,
            x,
            text_y,
            11.0,
            history_color,
        )?;
        x += approx_text_width(&history_label, 11.0) + 14.0;

        if let Some(notice) = model
            .console
            .entries()
            .filter(|entry| entry.level == crate::model::LogLevel::Error)
            .last()
        {
            let notice_text = format!("{}: {}", s.status_last_error, notice.text);
            let max_width = (window_size.x - x - 280.0).max(0.0);
            if max_width > 80.0 {
                let clipped: String = notice_text
                    .chars()
                    .take((max_width / (11.0 * 0.56)) as usize)
                    .collect();
                draw_text(
                    ui,
                    text,
                    ppp,
                    &clipped,
                    x,
                    text_y,
                    11.0,
                    theme.colors.danger,
                )?;
            }
        }

        let file_name = model
            .project_path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(s.default_project_name);
        let dirty_mark = if model.dirty { " *" } else { "" };
        let right_label = format!("{} · {}{}", model.status, file_name, dirty_mark);
        let right_width = approx_text_width(&right_label, 11.0);
        let right_x = (window_size.x - right_width - 10.0).max(0.0);
        draw_text(
            ui,
            text,
            ppp,
            &right_label,
            right_x,
            text_y,
            11.0,
            theme.colors.accent,
        )?;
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

/// Default project path under the system temp folder.
#[must_use]
pub fn default_project_path() -> PathBuf {
    let base = std::env::temp_dir();
    let opencode = base.join("opencode");
    if opencode.is_dir() {
        opencode.join("3tone_editor_project.json")
    } else {
        base.join("3tone_editor_project.json")
    }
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
            std::env::temp_dir().join(format!("3tone_app_test_{}.json", std::process::id())),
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
        // Click the Theme toolbar button (open dock layout, toolbar coordinates).
        let s = Lang::Ru.s();
        let mut theme_x = 10.0 + approx_text_width(s.win_title, 14.0) + 16.0;
        for label in [
            s.cmd_new,
            s.cmd_open,
            s.cmd_save,
            s.cmd_validate,
            s.cmd_run,
            s.cmd_pause,
            s.cmd_step,
        ] {
            theme_x += toolbar_button_width(label) + 4.0;
        }
        theme_x += toolbar_button_width(s.cmd_theme) * 0.5;
        let theme_pos = (theme_x, 16.0);
        let before = app.model.theme;
        let mut input = InputState::new();
        let press = input.update([
            InputEvent::Cursor {
                x: theme_pos.0 as f64,
                y: theme_pos.1 as f64,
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
        assert_ne!(app.model.theme, before);
        assert!(!app.ui.draw_list().is_empty());
    }

    #[test]
    fn graph_canvas_pointer_drag_and_viewport_orbit_work_through_app() {
        let mut app = new_app();
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        let canvas = app.find_panel_content(Panel::NodeGraph).unwrap();
        let viewport_rect = app.find_panel_content(Panel::Viewport).unwrap();
        let mut input = InputState::new();

        // Drag in the viewport interior changes yaw.
        let start = Vec2::new(viewport_rect.center().x, viewport_rect.center().y);
        let yaw_before = app.model.viewport.yaw;
        let snap = input.update([
            InputEvent::Cursor {
                x: f64::from(start.x),
                y: f64::from(start.y),
            },
            InputEvent::MouseButton {
                code: MOUSE_LEFT,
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
            code: MOUSE_LEFT,
            state: ButtonState::Released,
        }]);
        app.update(0.016, &snap, [1280, 800]);
        assert_ne!(app.model.viewport.yaw, yaw_before);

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
        let path = default_project_path();
        assert!(path.file_name().is_some());
        if let Some(dir) = resolve_content_dir() {
            assert!(dir.is_dir());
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
        app.model.location_toggle_active();
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        assert!(app.model.location.active);
        assert!(app.model.location.object_count() >= 100);
        assert!(app.ui.draw_list().validate().is_ok());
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
                threetone::render::DrawCommand::SetLighting(lighting) => Some(*lighting),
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
    fn location_save_load_commands_round_trip_json() {
        let mut app = new_app();
        let path = std::env::temp_dir().join(format!(
            "3tone_editor_location_cmd_{}.native.json",
            std::process::id()
        ));
        app.model.location.path = path.clone();
        app.model.location_cycle_preset();
        app.model.location_save();
        assert!(path.exists());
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
}
