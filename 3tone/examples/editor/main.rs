//! EDITOR-001: universal 3Tone GUI editor with real engine tooling.
//!
//! Run with:
//!
//! ```text
//! cd 3tone
//! cargo run --example editor
//! ```
//!
//! # What is inside
//! - Native Win32/WGL (or X11/GLX) window loop with a dark-theme immediate UI:
//!   toolbar (New/Open/Save, Validate, Run/Stop, Pause, Step, Theme, Quit and
//!   panel toggles) and a status bar (FPS, frame ms, selection, graph zoom,
//!   project status).
//! - Dockable panels through `ui_dock`/`ui_dock_ui`: Viewport, Node Graph,
//!   Inspector, Console, Content, Profiler, Location, Rigging. Tabs activate on
//!   click, drag tabs to move or float them, drag splitters to resize, close with
//!   the tab `x`, reopen through the toolbar panel toggles or keys `1..6`/`F6`/`F7`.
//! - Rigging panel: skeleton hierarchy, joint rest/bind/limits, assign/paint/
//!   normalize/max influences, validation, atomic batch gestures and a skinning
//!   preview built on real engine `SkeletonAsset`/`MeshAsset` (synthetic or
//!   native-asset source), rendered in the 3D viewport. Undo/redo/batch/cancel
//!   use the shared bounded `CommandHistory` (Ctrl+Z/Ctrl+Y/Ctrl+Shift+Z).
//! - Real 3D Viewport rendered through the engine renderer (editable native
//!   location scene in World/Location plus sandbox fallback, perspective
//!   camera, scissored viewport region) with grid/axes, camera ray picking,
//!   hover/selection overlay, Move/Rotate/Scale gizmos with snapping,
//!   Local/Global space, undoable transforms and orbit/pan/zoom controls.
//! - Real node graph on `ui_node_editor::NodeEditor`: 8 typed nodes / 6 links
//!   executed through the engine `Graph`/`Executor`/`Value` runtime (`Gain`,
//!   `ConstantFloat`, `ConstantVec3`, `CheckerTexture`, `NoiseTexture` kernels
//!   plus the editor `SceneOutput` kernel). Validate/Run results go to the
//!   Console and Inspector.
//! - Console ring log, Content Browser (built-in procedural assets + real
//!   `examples/3d` folder scan), Profiler (`FrameProfiler` summary + sparkline),
//!   Inspector parameter editing, and Save/Load of dock layout + graph +
//!   parameters + viewport to `%TEMP%/opencode/3tone_editor_project.json` using
//!   the engine's own strict `json` module.
//!
//! # Controls
//! - Toolbar: New, Open, Save, Validate, Run/Stop, Pause/Resume, Step, Theme,
//!   Quit, and panel toggles.
//! - Keys: `Ctrl+S` save, `Ctrl+L` load, `Ctrl+N` new sample project,
//!   `Ctrl+Z` undo, `Ctrl+Y`/`Ctrl+Shift+Z` redo, `F5`
//!   validate + run, `Space` pause/resume, `Delete` delete selected graph
//!   element, `Tab`/`Shift+Tab` cycle open panels, `1..6` focus panels
//!   (Viewport, Graph, Inspector, Console, Content, Profiler), `F6` Location,
//!   `F7` Rigging, `7` toggle theme, `Esc` cancel active drag/open batch or
//!   quit, `A`/`D` and arrows rotate/pan the viewport camera; `Q`/`W`/`E`/`R`
//!   select the viewport tool, `L` toggles Local/Global, `F` focuses the
//!   selected object and `Home` resets the camera.
//! - Node Graph: LMB select/drag node, LMB empty canvas marquee, drag output
//!   port to input port to connect (type mismatches log errors), RMB/MMB pan,
//!   wheel zoom around cursor. Buttons add palette nodes, auto-layout, or reset
//!   the sample graph.
//! - Viewport: LMB selects scene objects / drags the active gizmo (empty click
//!   clears the selection, Esc cancels a drag), RMB orbits, MMB or Shift+RMB
//!   pans, wheel zooms, Ctrl or the Snap toggle snaps moves (0.25 m), rotations
//!   (15 deg) and uniform scale (0.05); the selection and edits stay synced
//!   with the Outliner and contextual Inspector.
//! - Dock: click tab to activate, drag tab to move/float, drag splitter to
//!   resize, click `x` to close; reopen from toolbar toggles.
//!
//! Set `THREETONE_EDITOR_MAX_FRAMES=<n>` to bound the loop for smoke runs (the
//! window closes cleanly and resources are released after `n` frames).
//!
//! When the platform cannot create a window/GL context, `main` prints a clear
//! error and exits with status 1 instead of panicking. Runtime 3D/UI submission
//! failures are shown in the Console and viewport overlay while the rest of the
//! editor stays responsive.

#![warn(clippy::all, clippy::pedantic)]
// The editor is a large immediate-mode UI frontend. These pedantic allowances
// mirror the engine library's crate-level allowances (see rust/src/lib.rs):
// pixel/unit conversions are intentional, input snapshots naturally group
// boolean edges, and panel draw functions are long by widget-construction nature.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools
)]

mod app;
mod command_history;
mod lang;
mod location;
mod location_scene;
mod model;
mod rigging;
mod scene;
mod text;
mod viewport;

use std::time::Instant;

use threetone::input::{InputEvent, InputState};
use threetone::native::with_context_renderer;
use threetone::platform::{platform, Platform};

use app::{default_project_path, resolve_content_dir, EditorApp};

const WINDOW_TITLE: &str = "3Tone Редактор — EDITOR-001";
const WIDTH: u32 = 1280;
const HEIGHT: u32 = 800;

fn run_editor() -> Result<(), String> {
    let native = platform();
    let (mut window, mut graphics) = native
        .create_render_target(WINDOW_TITLE, WIDTH, HEIGHT)
        .map_err(|error| format!("не удалось создать окно/GL-контекст: {error}"))?;
    let content_dir = resolve_content_dir();
    let mut app = EditorApp::new(default_project_path(), content_dir, window.size())?;
    if std::env::var("THREETONE_EDITOR_LOCATION")
        .is_ok_and(|value| value == "1" || value.eq_ignore_ascii_case("true"))
    {
        app.model.location_toggle_active();
    }
    let max_frames: Option<usize> = std::env::var("THREETONE_EDITOR_MAX_FRAMES")
        .ok()
        .and_then(|value| value.parse().ok());
    let mut input = InputState::new();
    let mut previous = Instant::now();
    let mut frames = 0_usize;
    while window.is_open() && !app.model.quit {
        if max_frames.is_some_and(|limit| frames >= limit) {
            break;
        }
        let frame_start = Instant::now();
        let events: Vec<InputEvent> = window
            .poll_events()
            .map_err(|error| format!("ошибка опроса событий окна: {error}"))?;
        let snapshot = input.update(events);
        let now = Instant::now();
        let mut dt = now.duration_since(previous).as_secs_f32();
        previous = now;
        if !dt.is_finite() || dt < 0.0 {
            dt = 0.0;
        }
        dt = dt.min(0.25);
        let size = window.size();
        let update_start = Instant::now();
        app.update(dt, &snapshot, size);
        let update_seconds = update_start.elapsed().as_secs_f32();
        if app.model.quit {
            break;
        }
        let render_start = Instant::now();
        graphics
            .begin_frame([size[0].max(1), size[1].max(1)])
            .map_err(|error| format!("ошибка begin_frame: {error}"))?;
        with_context_renderer(&mut *graphics, false, |renderer| {
            app.render(renderer);
        });
        let end_result = graphics
            .end_frame()
            .map_err(|error| format!("ошибка end_frame: {error}"));
        let render_seconds = render_start.elapsed().as_secs_f32();
        end_result?;
        let present_start = Instant::now();
        graphics
            .swap_buffers()
            .map_err(|error| format!("ошибка swap_buffers: {error}"))?;
        let present_seconds = present_start.elapsed().as_secs_f32();
        app.profiler.record(
            dt,
            0.0,
            update_seconds,
            render_seconds,
            present_seconds,
            frame_start.elapsed().as_secs_f32(),
        );
        frames += 1;
    }
    with_context_renderer(&mut *graphics, false, |renderer| {
        app.shutdown(renderer);
    });
    if let Err(error) = graphics.release_all() {
        eprintln!("3Tone Редактор: рендерер сообщил при освобождении: {error}");
    }
    Ok(())
}

fn main() {
    if let Err(error) = run_editor() {
        eprintln!("Ошибка 3Tone Редактор: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_dimensions_and_title_are_consistent() {
        assert_eq!(WIDTH, 1280);
        assert_eq!(HEIGHT, 800);
        assert!(WINDOW_TITLE.contains("3Tone"));
        assert!(WINDOW_TITLE.contains("Редактор"));
        assert!(WINDOW_TITLE.contains("EDITOR-001"));
    }
}
