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

use crate::model::{
    fill_sparkline, leaf_content_rect, panel_at_point, panel_from_id, ui_theme, ContentKind,
    EditorCommand, EditorModel, GraphInteraction, Panel, ParamControl, ParamValue, ThemeMode,
    CONSOLE_CAPACITY, DOCK_TAB_BAR_HEIGHT, SPARKLINE_BARS,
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
        let (text, font_message) = TextPainter::load_best();
        if text.has_font() {
            model.log_info(&font_message);
        } else {
            model.log_warn(&font_message);
        }
        model.log_info(format!("theme: {}", model.theme.as_str()));
        let ui =
            Ui::new(ui_theme(model.theme)).map_err(|error| format!("UI theme invalid: {error}"))?;
        let scene = match ViewportScene::new() {
            Ok(scene) => Some(scene),
            Err(error) => {
                model.log_error(format!("3D scene init failed: {error}"));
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
        .map_err(|error| format!("invalid window size: {error}"))?;
        model.begin_frame(0.0);
        model.log_info(format!(
            "3Tone Editor ready: {}x{} · dock panels: {} · font: {}",
            width,
            height,
            model.dock.layout().panel_count(),
            text.label()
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
        .map_err(|error| format!("invalid dock viewport: {error}"))?;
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
        let pointer = self.pointer_frame(snapshot);
        self.dispatch_pointer(&pointer);
        self.update_panel_geometry();
        let ui_input = match build_ui_input(snapshot, dt, self.window_size, self.ppp) {
            Ok(input) => input,
            Err(error) => {
                self.model.log_warn(format!("UI input rejected: {error}"));
                return;
            }
        };
        self.text.begin_frame();
        if let Err(error) = self.ui.begin_frame(&ui_input) {
            self.model
                .log_warn(format!("UI frame begin failed: {error}"));
            return;
        }
        let result = self.build_frame();
        if let Err(error) = result {
            self.model.log_error(format!("UI build error: {error}"));
        }
        if let Err(error) = self.ui.end_frame() {
            self.model.log_warn(format!("UI frame end failed: {error}"));
        }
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
                        let title = panel_from_id(*panel)
                            .map_or("panel".to_string(), |p| p.title().to_string());
                        self.model.log_info(format!("closed panel '{title}'"));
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
                    self.model
                        .log_warn(format!("dock interaction rejected: {error}"));
                }
            }
        }
        if self.model.dock.is_dragging() {
            match self.model.dock.pointer_move(dock_viewport, cursor) {
                Ok(event) => self.log_dock_drag_event(&event),
                Err(error) => self.model.log_warn(format!("dock drag rejected: {error}")),
            }
        }
        if frame.primary_released && self.model.dock.is_dragging() {
            match self.model.dock.pointer_up(dock_viewport, cursor) {
                Ok(event) => self.log_dock_drag_event(&event),
                Err(error) => self.model.log_warn(format!("dock drop rejected: {error}")),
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
                    Panel::Inspector | Panel::Console | Panel::Content | Panel::Profiler => {}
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
                    Panel::Inspector | Panel::Console | Panel::Content | Panel::Profiler => {}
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
                    Panel::Profiler => {}
                }
            }
        }
    }

    fn log_dock_drag_event(&mut self, event: &DockUiEvent) {
        match event {
            DockUiEvent::MovedTab {
                panel,
                target_panel,
            } => {
                let name =
                    panel_from_id(*panel).map_or("panel".to_string(), |p| p.title().to_string());
                let target = panel_from_id(*target_panel)
                    .map_or("panel".to_string(), |p| p.title().to_string());
                self.model
                    .log_info(format!("moved tab '{name}' into '{target}'"));
            }
            DockUiEvent::Floated { panel, .. } => {
                let name =
                    panel_from_id(*panel).map_or("panel".to_string(), |p| p.title().to_string());
                self.model.log_info(format!("floated panel '{name}'"));
            }
            DockUiEvent::Docked {
                panel,
                target_panel,
            } => {
                let name =
                    panel_from_id(*panel).map_or("panel".to_string(), |p| p.title().to_string());
                let target = panel_from_id(*target_panel)
                    .map_or("panel".to_string(), |p| p.title().to_string());
                self.model
                    .log_info(format!("docked panel '{name}' into '{target}'"));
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
        let background = scene_background(self.model.theme);
        let viewport_rect = self.viewport_content_rect;
        let (log_message, scene_failed) = if let Some(scene) = self.scene.as_mut() {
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
            ("3D scene is unavailable".to_string().into(), true)
        };
        if let Some(message) = log_message {
            self.model.log_error(message);
        }
        if scene_failed {
            self.model.status = "3D viewport unavailable".to_string();
        }
        match renderer.submit_ui(self.ui.draw_list(), self.text.atlases(), [width, height]) {
            Ok(()) => {
                self.ui_submit_error = None;
            }
            Err(error) => {
                if self.ui_submit_error.as_deref() != Some(error.as_str()) {
                    self.model.log_error(format!(
                        "UI submission failed: {error} (close the window to exit)"
                    ));
                    self.model.status = "UI unavailable".to_string();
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
    [make(x, 108.0), make(x + 114.0, 88.0), make(x + 208.0, 88.0)]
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
    let dock_list = ctx
        .model
        .dock
        .build_draw_list(ctx.dock_viewport, ctx.ppp)
        .map_err(|error| format!("dock draw failed: {error}"))?;
    ctx.ui.draw_list_mut().batches.extend(dock_list.batches);

    // 2. Toolbar.
    draw_toolbar(ctx)?;

    // 3. Panel content in z-order: docked leaves, then floating windows.
    let placements = ctx
        .model
        .dock
        .layout()
        .layout(ctx.dock_viewport)
        .map_err(|error| format!("dock layout failed: {error}"))?;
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

fn panel_toggle_label(panel: Panel) -> &'static str {
    match panel {
        Panel::Viewport => "View",
        Panel::NodeGraph => "Graph",
        Panel::Inspector => "Insp",
        Panel::Console => "Cons",
        Panel::Content => "Cont",
        Panel::Profiler => "Prof",
    }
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
            "3Tone Editor",
            10.0,
            8.0,
            14.0,
            theme.colors.accent,
        )?;
        let mut x = 10.0 + approx_text_width("3Tone Editor", 14.0) + 16.0;
        let button_y = 5.0;
        let button_h = 24.0;
        let run_label = if model.viewport.running {
            "Stop"
        } else {
            "Run"
        };
        let pause_label = if model.viewport.paused {
            "Resume"
        } else {
            "Pause"
        };
        let commands: [(EditorCommand, &str, f32); 9] = [
            (EditorCommand::New, "New", 48.0),
            (EditorCommand::Open, "Open", 54.0),
            (EditorCommand::Save, "Save", 52.0),
            (EditorCommand::Validate, "Validate", 70.0),
            (EditorCommand::RunStop, run_label, 56.0),
            (EditorCommand::Pause, pause_label, 66.0),
            (EditorCommand::Step, "Step", 50.0),
            (EditorCommand::Theme, "Theme", 60.0),
            (EditorCommand::Quit, "Quit", 50.0),
        ];
        for (command, label, width) in commands {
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
            let label = panel_toggle_label(panel);
            let width = approx_text_width(label, 11.0) + 16.0;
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
            panel.title(),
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
            panel.title(),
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
    if let Some(error) = *scene_error {
        fill_rect(ui, ppp, content, theme.colors.surface)?;
        draw_text(
            ui,
            text,
            ppp,
            "3D Viewport unavailable",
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
        "3D Viewport · lit GL · Renderer",
        strip.min.x + 8.0,
        strip.min.y + 6.0,
        12.0,
        Color::new(140, 200, 255, 255),
    )?;
    draw_text(
        ui,
        text,
        ppp,
        "LMB orbit · RMB/MMB pan · wheel zoom · WASD/arrows",
        strip.min.x + 8.0,
        strip.min.y + 24.0,
        10.0,
        Color::new(200, 212, 228, 240),
    )?;
    let state_line = format!(
        "mesh {} · tex {} · speed {:.2} · visible {} · phase {:.2} rad",
        model.viewport.mesh_shape.as_str(),
        model.viewport.texture_preview.as_str(),
        model.viewport.applied.speed,
        model.viewport.applied.visible,
        model.viewport.phase
    );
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
        "playback: running"
    } else if model.viewport.running {
        "playback: paused (step advances)"
    } else {
        "playback: stopped"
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
        if zoom >= 0.2 {
            let _ = draw_text(
                ui,
                text,
                ppp,
                node.title(),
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
                            &spec.name,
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
                        let width = approx_text_width(&spec.name, port_size);
                        let _ = draw_text(
                            ui,
                            text,
                            ppp,
                            &spec.name,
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
            "MINIMAP",
            mapping.min.x + 5.0,
            mapping.min.y + 3.0,
            9.0,
            Color::new(150, 170, 196, 230),
        );
    }

    let buttons = graph_button_rects(content);
    let next_kind =
        crate::model::NodeKind::ALL[model.palette_index % crate::model::NodeKind::ALL.len()];
    let add_label = format!("+ Add {}", next_kind.title());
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
        "Auto Layout",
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
        "Reset Graph",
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
            (
                node.title().to_string(),
                format!("position: ({:.1}, {:.1})", position[0], position[1]),
                node.inputs()
                    .iter()
                    .map(|spec| format!("{}: {}", spec.name, spec.data_type))
                    .collect::<Vec<_>>(),
                node.outputs()
                    .iter()
                    .map(|spec| format!("{}: {}", spec.name, spec.data_type))
                    .collect::<Vec<_>>(),
                data.map(|d| (d.kind, d.params.clone())),
            )
        });
        if let Some((title, position_text, inputs, outputs, data)) = info {
            y += draw_wrapped(
                ui,
                text,
                ppp,
                &format!("Node #{} '{title}'", node_id.get()),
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
                    &format!("kind: {} ({})", kind.title(), kind.core_name()),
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
                    &format!("links: {in_count} in / {out_count} out"),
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
                        "inputs: {}",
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
                        "outputs: {}",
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
                draw_text(ui, text, ppp, "Parameters:", x, y, 12.0, text_color)?;
                y += 20.0;

                for spec in kind.param_specs() {
                    let current = params
                        .get(spec.name)
                        .cloned()
                        .unwrap_or_else(|| spec.default.value());
                    let key_prefix = format!("insp.{}.{}", node_id.get(), spec.name);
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
                            draw_text(ui, text, ppp, spec.name, x, y + 1.0, 11.0, text_color)?;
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
                            draw_text(ui, text, ppp, spec.name, x, y + 1.0, 11.0, text_color)?;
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
                                &format!("{} (RGB)", spec.name),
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
                            draw_text(ui, text, ppp, spec.name, x, y + 2.0, 11.0, text_color)?;
                            let check_rect =
                                make_rect(x + 96.0, y + 2.0, x + 112.0, y + 18.0, content);
                            let response = ui
                                .checkbox(&key_prefix, check_rect, &mut value, true)
                                .map_err(|error| error.to_string())?;
                            draw_text(
                                ui,
                                text,
                                ppp,
                                if value { "true" } else { "false" },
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
                            draw_text(ui, text, ppp, spec.name, x, y + 2.0, 11.0, text_color)?;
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
                draw_text(ui, text, ppp, "Last result:", x, y, 11.0, text_color)?;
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
                    draw_text(ui, text, ppp, "not run yet", x, y, 10.0, muted)?;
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
                    "Reset Params",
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
                    "Delete",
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
                    "Add Node",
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
            let headline = format!("Link #{}", link_id.get());
            let from_line = format!(
                "from: node #{} '{}' port {} ({})",
                link.from().node.get(),
                from_node.map_or("?", |node| node.title()),
                link.from().port,
                from_spec.map_or("?", |spec| spec.data_type.as_str())
            );
            let to_line = format!(
                "to: node #{} '{}' port {} ({})",
                link.to().node.get(),
                to_node.map_or("?", |node| node.title()),
                link.to().port,
                to_spec.map_or("?", |spec| spec.data_type.as_str())
            );
            let type_line = format!(
                "data type: {} -> {}",
                from_spec.map_or("?", |spec| spec.data_type.as_str()),
                to_spec.map_or("?", |spec| spec.data_type.as_str())
            );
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
                "Delete Link",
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
            &format!("Content: {}", item.name),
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
                "kind: {} ({})",
                item.kind.label(),
                content_kind_name(item.kind)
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
            crate::model::ContentSource::Builtin => "source: built-in procedural asset".to_string(),
            crate::model::ContentSource::File(path) => format!("source: {}", path.display()),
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
            "Apply / Preview",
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
            "Refresh",
            true,
            text_color,
        )? {
            model.refresh_content(*content_dir);
        }
        y += 32.0;
    } else {
        draw_text(ui, text, ppp, "Inspector", x, y, 14.0, accent)?;
        y += 22.0;
        let help = concat!(
            "Select a node or link in the Node Graph, or an item in Content. ",
            "Toolbar: New/Open/Save, Validate, Run/Stop, Pause, Step, Theme, Quit. ",
            "Keys: Ctrl+S save, Ctrl+L load, Ctrl+N new, F5 validate+run, Space pause, ",
            "Delete remove selection, Tab/1..6 focus panels, 7 theme, Esc cancel/quit. ",
            "Graph: LMB select/drag, marquee on empty canvas, drag output port to input port, ",
            "RMB/MMB pan, wheel zoom. Viewport: LMB orbit, RMB/MMB pan, wheel zoom, WASD/arrows."
        );
        y = draw_wrapped(
            ui,
            text,
            ppp,
            help,
            x,
            y,
            (right - x).max(40.0),
            11.0,
            muted,
        )?;
        y += 10.0;
        let project_line = format!("project file: {}", model.project_path.display());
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

fn content_kind_name(kind: ContentKind) -> &'static str {
    match kind {
        ContentKind::Texture => "texture",
        ContentKind::Mesh => "mesh",
        ContentKind::Material => "material",
        ContentKind::Graph => "graph",
        ContentKind::Layout => "layout",
        ContentKind::Image => "image file",
        ContentKind::Font => "font file",
        ContentKind::Data => "data file",
        ContentKind::File => "file",
        ContentKind::Folder => "folder",
    }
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
    let header_height = 30.0;
    let title = format!(
        "Console — {} entries (cap {})",
        model.console.len(),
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
        content.max.x - 8.0 - 62.0,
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
        "Clear",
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
            let line = format!("{:7.2}s {} {}", entry.time, entry.level.tag(), entry.text);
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
    let refresh_rect = make_rect(
        content.min.x + 8.0,
        content.min.y + 5.0,
        content.min.x + 74.0,
        content.min.y + 27.0,
        content,
    );
    let apply_rect = make_rect(
        content.min.x + 80.0,
        content.min.y + 5.0,
        content.min.x + 164.0,
        content.min.y + 27.0,
        content,
    );
    if ui_button(
        ui,
        text,
        ppp,
        "content.refresh",
        refresh_rect,
        "Refresh",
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
        "Apply",
        true,
        theme.colors.text,
    )? {
        let _ = model.apply_selected_content();
    }
    let info = format!(
        "{} items · {} scanned",
        model.content.items.len(),
        model.content.scanned_count()
    );
    draw_text(
        ui,
        text,
        ppp,
        &info,
        content.min.x + 174.0,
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
            let label = format!("[{}] {}", item.kind.label(), item.name);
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
                    .detail
                    .split(" bytes")
                    .next()
                    .map_or(String::new(), |value| {
                        crate::model::human_bytes(value.parse::<u64>().unwrap_or(0))
                    });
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
        theme,
        ppp,
        profiler,
        sparkline,
        ..
    } = ctx;
    let ppp = *ppp;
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
            "FPS {fps:6.1}  ·  frame {frame_ms:6.2} ms  ·  frames {}",
            summary.samples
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
            "total avg {:.2} ms  min {:.2} ms  max {:.2} ms",
            summary.total.average_milliseconds(),
            summary.total.min_milliseconds(),
            summary.total.max_milliseconds()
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
            "input {:.2}  update {:.2}  render {:.2}  present {:.2} ms (avg)",
            summary.input.average_milliseconds(),
            summary.update.average_milliseconds(),
            summary.render.average_milliseconds(),
            summary.present.average_milliseconds()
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
            "FPS {fps:5.1} · {:.2} ms · {} frames",
            summary.total.average_milliseconds(),
            summary.samples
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
            format!(
                "sel: node #{} '{}'",
                node.get(),
                model.graph.node(*node).map_or("?", |n| n.title())
            )
        } else if let Some(link) = model.graph.selected_links().iter().next() {
            format!("sel: link #{}", link.get())
        } else if let Some(item) = model.content.selected_item() {
            format!("sel: content {}", item.name)
        } else {
            "sel: none".to_string()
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
            "graph zoom {:.2} · theme {}",
            model.graph.camera().zoom(),
            model.theme.as_str()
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

        if let Some(notice) = model
            .console
            .entries()
            .filter(|entry| entry.level == crate::model::LogLevel::Error)
            .last()
        {
            let notice_text = format!("last error: {}", notice.text);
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
            .unwrap_or("project.json");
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
        let theme_x = 10.0
            + approx_text_width("3Tone Editor", 14.0)
            + 16.0
            + (48.0 + 4.0)
            + (54.0 + 4.0)
            + (52.0 + 4.0)
            + (70.0 + 4.0)
            + (56.0 + 4.0)
            + (66.0 + 4.0)
            + (50.0 + 4.0)
            + 30.0;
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
            .any(|entry| entry.text.contains("UI submission failed")));
        app.render(&mut renderer);
        let count = app
            .model
            .console
            .entries()
            .filter(|entry| entry.text.contains("UI submission failed"))
            .count();
        assert_eq!(count, 1);
    }

    #[test]
    fn content_dir_resolution_and_project_path_are_absolute_or_existing() {
        let path = default_project_path();
        assert!(path.file_name().is_some());
        if let Some(dir) = resolve_content_dir() {
            assert!(dir.is_dir());
        }
    }
}
