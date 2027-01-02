//! EDITOR-001: universal 3Tone GUI editor with real engine tooling.
//!
//! Run with:
//!
//! ```text
//! cd 3tone
//! cargo run --example editor
//! cargo run --example editor -- --project <project-dir-or-project.ogon>
//! ```
//!
//! # What is inside
//! - Native Win32/WGL (or X11/GLX) window loop with a dark-theme immediate UI:
//!   toolbar (New/Open/Save, Validate, Run/Stop, Pause, Step, Theme, Quit and
//!   panel toggles) and a status bar (FPS, frame ms, selection, graph zoom,
//!   project status).
//! - Project lifecycle with a visible user project directory: a project is a
//!   directory with manifest `project.ogon`, editable scene
//!   `scenes/location.native.ogon`, and `scenes/`/`assets/`/`scripts/`/`saves/`
//!   folders created on New/Save. The first launch defaults to
//!   `%USERPROFILE%/Documents/3ToneProjects/Untitled` (or
//!   `$HOME/3ToneProjects/Untitled`, fallback current directory) and creates it
//!   only on New/Save. The in-editor Project Manager (`Проекты…` in the Project
//!   menu, `Ctrl+N` New tab, `Ctrl+L` Open tab) provides a directory browser
//!   with Home/Documents/Desktop/Current/Drives quick buttons, New Project
//!   (`NewProject`, `NewProject2`, ...), Open Project (directory or
//!   `project.ogon`), Save As, and a bounded recent-projects list stored under
//!   `%APPDATA%/3tone/editor_recent.ogon` (or `$HOME/.config/3tone/...`).
//!   `--project <dir-or-project.ogon>` opens a specific project at startup.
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
//!   parameters + viewport to `<project_dir>/project.ogon` in the canonical
//!   OGON project format (`threetone::ogon`) together with
//!   `<project_dir>/scenes/location.native.ogon`. The editor reads and writes
//!   only OGON (`.ogon`/`#!ogon`); JSON is an external format and `.json` files
//!   are rejected with a hint to convert them externally through the CLI
//!   (`convert-graph` for projects, `convert-scene` for scenes).
//!
//! # Controls
//! - Toolbar: New, Open, Save, Validate, Run/Stop, Pause/Resume, Step, Theme,
//!   Quit, panel toggles and the «Сессия» LAN button. The Session panel
//!   creates a host on UDP 47800 in one click, lists discovered LAN hosts
//!   (name — ip:port) with automatic TTL cleanup, connects with one click and
//!   stops the session; `--session-host`, `--session-join` and
//!   `--session-name` remain available for automation. Project menu: New,
//!   Open, Save, Projects…, Save As…, Validate, Session, Reset layout.
//! - Keys: `Ctrl+S` save into the current project directory, `Ctrl+L` open the
//!   Project Manager (Open tab), `Ctrl+N` open the Project Manager (New tab),
//!   `Esc` closes the Project Manager; `Ctrl+Z` undo, `Ctrl+Y`/`Ctrl+Shift+Z` redo, `F5`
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

mod anim_ui;
mod app;
mod assets_ui;
mod command_history;
mod dcc;
mod lang;
mod localization_ui;
mod location;
mod location_scene;
mod materials_ui;
mod model;
mod playtest_ui;
mod replay_ui;
mod rigging;
mod scene;
mod session;
mod story;
mod text;
mod viewport;

use std::path::PathBuf;
use std::time::Instant;

use threetone::collab::{SessionInvite, SessionToken};
use threetone::input::{InputEvent, InputState};
use threetone::native::with_context_renderer;
use threetone::platform::{platform, Platform};

use app::{default_project_dir, resolve_content_dir, EditorApp};
use session::{
    validate_host_addr, validate_host_port, validate_session_name, SessionArgs, SessionError,
    SessionLaunch, DEFAULT_SESSION_PORT,
};

const WINDOW_TITLE: &str = "3Tone Редактор — EDITOR-001";
const WIDTH: u32 = 1280;
const HEIGHT: u32 = 800;

/// Parsed editor CLI arguments for project and LAN session options.
#[derive(Clone, Debug, Default, PartialEq)]
struct EditorArgs {
    project: Option<PathBuf>,
    session: SessionArgs,
}

fn parse_session_port(text: &str) -> Result<u16, String> {
    let port: u16 = text
        .parse()
        .map_err(|_| format!("некорректный порт сессии: {text}"))?;
    validate_host_port(port).map_err(|error| error.localized(lang::Lang::Ru))
}

fn parse_session_token(text: &str) -> Result<SessionToken, String> {
    if text.is_empty() {
        return Err("Аргумент --session-token пуст".to_string());
    }
    text.parse::<SessionToken>()
        .map_err(|error| SessionError::from(error).localized(lang::Lang::Ru))
}

fn parse_session_join(
    text: &str,
    existing_token: Option<SessionToken>,
) -> Result<(std::net::SocketAddr, Option<SessionToken>), String> {
    if text.is_empty() {
        return Err("Аргумент --session-join пуст".to_string());
    }
    if text.contains('#') {
        let invite = SessionInvite::parse(text)
            .map_err(|error| SessionError::from(error).localized(lang::Lang::Ru))?;
        validate_host_addr(invite.addr).map_err(|error| error.localized(lang::Lang::Ru))?;
        if let Some(existing) = existing_token {
            if existing != invite.token {
                return Err(
                    "Конфликт токенов сессии: --session-join содержит invite-токен, но уже задан другой --session-token"
                        .to_string(),
                );
            }
        }
        return Ok((invite.addr, Some(invite.token)));
    }
    let addr: std::net::SocketAddr = text
        .parse()
        .map_err(|_| format!("Некорректный адрес хоста сессии: {text}"))?;
    validate_host_addr(addr).map_err(|error| error.localized(lang::Lang::Ru))?;
    Ok((addr, None))
}

/// Parse editor CLI arguments: `--project`, `--session-host [port]`,
/// `--session-join <ip:port|invite>`, `--session-name <name>`,
/// `--session-token <32-hex>`.
fn parse_editor_args(
    args: impl IntoIterator<Item = std::ffi::OsString>,
) -> Result<EditorArgs, String> {
    let mut parsed = EditorArgs::default();
    let mut host_port: Option<u16> = None;
    let mut join_addr: Option<std::net::SocketAddr> = None;
    let mut iter = args.into_iter().peekable();
    while let Some(arg) = iter.next() {
        let text = arg.to_string_lossy().into_owned();
        if text == "--project" {
            if parsed.project.is_some() {
                return Err("Аргумент --project указан больше одного раза".to_string());
            }
            let Some(value) = iter.next() else {
                return Err(
                    "Аргумент --project требует путь к директории или project.ogon".to_string(),
                );
            };
            if value.is_empty() {
                return Err("Путь проекта в --project пуст".to_string());
            }
            parsed.project = Some(PathBuf::from(value));
        } else if let Some(value) = text.strip_prefix("--project=") {
            if parsed.project.is_some() {
                return Err("Аргумент --project указан больше одного раза".to_string());
            }
            if value.is_empty() {
                return Err("Путь проекта в --project пуст".to_string());
            }
            parsed.project = Some(PathBuf::from(value));
        } else if text == "--session-host" {
            if host_port.is_some() || join_addr.is_some() {
                return Err(
                    "Аргументы --session-host и --session-join взаимоисключающи".to_string()
                );
            }
            let mut port = DEFAULT_SESSION_PORT;
            if let Some(next) = iter.peek() {
                let next_text = next.to_string_lossy();
                if !next_text.starts_with("--") {
                    let next_value = iter
                        .next()
                        .map(|value| value.to_string_lossy().into_owned());
                    let Some(next_value) = next_value else {
                        return Err("Не удалось прочитать порт --session-host".to_string());
                    };
                    port = parse_session_port(&next_value)?;
                }
            }
            host_port = Some(port);
        } else if let Some(value) = text.strip_prefix("--session-host=") {
            if host_port.is_some() || join_addr.is_some() {
                return Err(
                    "Аргументы --session-host и --session-join взаимоисключающи".to_string()
                );
            }
            if value.is_empty() {
                return Err("Порт --session-host пуст".to_string());
            }
            host_port = Some(parse_session_port(value)?);
        } else if text == "--session-join" {
            if host_port.is_some() || join_addr.is_some() {
                return Err(
                    "Аргументы --session-host и --session-join взаимоисключающи".to_string()
                );
            }
            let Some(value) = iter.next() else {
                return Err("Аргумент --session-join требует адрес <ip:port>".to_string());
            };
            let value_text = value.to_string_lossy().into_owned();
            let (addr, token) = parse_session_join(&value_text, parsed.session.session_token)?;
            join_addr = Some(addr);
            if let Some(token) = token {
                parsed.session.session_token = Some(token);
            }
        } else if let Some(value) = text.strip_prefix("--session-join=") {
            if host_port.is_some() || join_addr.is_some() {
                return Err(
                    "Аргументы --session-host и --session-join взаимоисключающи".to_string()
                );
            }
            let (addr, token) = parse_session_join(value, parsed.session.session_token)?;
            join_addr = Some(addr);
            if let Some(token) = token {
                parsed.session.session_token = Some(token);
            }
        } else if text == "--session-token" {
            let Some(value) = iter.next() else {
                return Err("Аргумент --session-token требует 32-символьный hex-токен".to_string());
            };
            let value_text = value.to_string_lossy().into_owned();
            let token = parse_session_token(&value_text)?;
            if let Some(existing) = parsed.session.session_token {
                if existing != token {
                    return Err(
                        "Конфликт токенов сессии: --session-token не совпадает с invite"
                            .to_string(),
                    );
                }
            } else {
                parsed.session.session_token = Some(token);
            }
        } else if let Some(value) = text.strip_prefix("--session-token=") {
            let token = parse_session_token(value)?;
            if let Some(existing) = parsed.session.session_token {
                if existing != token {
                    return Err(
                        "Конфликт токенов сессии: --session-token не совпадает с invite"
                            .to_string(),
                    );
                }
            } else {
                parsed.session.session_token = Some(token);
            }
        } else if text == "--session-name" {
            if parsed.session.name.is_some() {
                return Err("Аргумент --session-name указан больше одного раза".to_string());
            }
            let Some(value) = iter.next() else {
                return Err("Аргумент --session-name требует имя участника".to_string());
            };
            let value_text = value.to_string_lossy().into_owned();
            let name = validate_session_name(&value_text, lang::Lang::Ru)
                .map_err(|error| error.localized(lang::Lang::Ru))?;
            parsed.session.name = Some(name);
        } else if let Some(value) = text.strip_prefix("--session-name=") {
            if parsed.session.name.is_some() {
                return Err("Аргумент --session-name указан больше одного раза".to_string());
            }
            let name = validate_session_name(value, lang::Lang::Ru)
                .map_err(|error| error.localized(lang::Lang::Ru))?;
            parsed.session.name = Some(name);
        } else {
            return Err(format!("Неизвестный аргумент редактора: {text}"));
        }
    }
    if host_port.is_some() && join_addr.is_some() {
        return Err("Аргументы --session-host и --session-join взаимоисключающи".to_string());
    }
    if let Some(port) = host_port {
        parsed.session.launch = Some(SessionLaunch::Host { port });
    } else if let Some(host) = join_addr {
        parsed.session.launch = Some(SessionLaunch::Join { host });
    }
    Ok(parsed)
}
fn window_title_for_session(base: &str, session: &SessionArgs) -> String {
    match session.launch {
        Some(SessionLaunch::Host { port }) => {
            format!("{base} — сессия: хост :{port}")
        }
        Some(SessionLaunch::Join { host }) => {
            format!("{base} — сессия: гость {host}")
        }
        Some(SessionLaunch::None) | None => base.to_string(),
    }
}

fn run_editor() -> Result<(), String> {
    let parsed = parse_editor_args(std::env::args_os().skip(1))?;
    let project_arg = parsed.project.clone();
    let project_dir = project_arg.clone().unwrap_or_else(default_project_dir);
    let title = window_title_for_session(WINDOW_TITLE, &parsed.session);
    let native = platform();
    let (mut window, mut graphics) = native
        .create_render_target(&title, WIDTH, HEIGHT)
        .map_err(|error| format!("не удалось создать окно/GL-контекст: {error}"))?;
    let content_dir = resolve_content_dir();
    let mut app = EditorApp::new(project_dir, content_dir, window.size())?;
    if let Some(project) = project_arg {
        if let Err(error) = app.model.open_project_at(&project) {
            return Err(format!("не удалось открыть проект: {error}"));
        }
    }
    if std::env::var("THREETONE_EDITOR_LOCATION")
        .is_ok_and(|value| value == "1" || value.eq_ignore_ascii_case("true"))
    {
        app.model.location_toggle_active();
    }
    if let Err(error) = app.model.apply_session_args(&parsed.session) {
        eprintln!("3Tone Редактор: {error}");
    }
    let max_frames: Option<usize> = std::env::var("THREETONE_EDITOR_MAX_FRAMES")
        .ok()
        .and_then(|value| value.parse().ok());
    let mut input = InputState::new();
    let mut previous = Instant::now();
    let session_start = Instant::now();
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
        let session_now_ms = u64::try_from(session_start.elapsed().as_millis()).unwrap_or(u64::MAX);
        let update_start = Instant::now();
        app.update_with_now(dt, &snapshot, size, Some(session_now_ms));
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

    #[test]
    fn project_argument_accepts_separate_and_equals_forms() {
        use std::ffi::OsString;
        let separate = parse_editor_args([
            OsString::from("--project"),
            OsString::from("D:/Projects/MyProject"),
        ])
        .unwrap();
        assert_eq!(
            separate.project,
            Some(PathBuf::from("D:/Projects/MyProject"))
        );
        let equals =
            parse_editor_args([OsString::from("--project=D:/Projects/Other/project.ogon")])
                .unwrap();
        assert_eq!(
            equals.project,
            Some(PathBuf::from("D:/Projects/Other/project.ogon"))
        );
        assert_eq!(
            parse_editor_args(Vec::<OsString>::new()).unwrap().project,
            None
        );
        assert!(parse_editor_args([OsString::from("--project")]).is_err());
        assert!(parse_editor_args([OsString::from("--project=")]).is_err());
        assert!(parse_editor_args([
            OsString::from("--project"),
            OsString::from("a"),
            OsString::from("--project"),
            OsString::from("b"),
        ])
        .is_err());
        assert!(parse_editor_args([OsString::from("--unknown")]).is_err());
    }

    #[test]
    fn session_arguments_parse_validate_and_are_mutually_exclusive() {
        use std::ffi::OsString;
        let host = parse_editor_args([OsString::from("--session-host")]).unwrap();
        assert_eq!(
            host.session.launch,
            Some(SessionLaunch::Host {
                port: DEFAULT_SESSION_PORT
            })
        );
        let host_port = parse_editor_args([
            OsString::from("--session-host"),
            OsString::from("47900"),
            OsString::from("--session-name"),
            OsString::from("Owner"),
        ])
        .unwrap();
        assert_eq!(
            host_port.session.launch,
            Some(SessionLaunch::Host { port: 47900 })
        );
        assert_eq!(host_port.session.name.as_deref(), Some("Owner"));
        let join = parse_editor_args([OsString::from("--session-join=192.168.1.5:47800")]).unwrap();
        assert_eq!(
            join.session.launch,
            Some(SessionLaunch::Join {
                host: "192.168.1.5:47800".parse().unwrap()
            })
        );
        assert!(parse_editor_args([
            OsString::from("--session-host"),
            OsString::from("--session-join"),
            OsString::from("127.0.0.1:47800"),
        ])
        .is_err());
        assert!(
            parse_editor_args([OsString::from("--session-host"), OsString::from("0"),]).is_err()
        );
        assert!(parse_editor_args([
            OsString::from("--session-join"),
            OsString::from("0.0.0.0:47800"),
        ])
        .is_err());
        assert!(
            parse_editor_args([OsString::from("--session-name"), OsString::from(""),]).is_err()
        );
        let title = window_title_for_session(WINDOW_TITLE, &host_port.session);
        assert!(title.contains("3Tone") && title.contains("47900"));
    }

    #[test]
    fn session_token_and_invite_arguments_parse_and_validate() {
        use std::ffi::OsString;
        let token = "0123456789abcdef0123456789abcdef"
            .parse::<SessionToken>()
            .unwrap();
        let other = "ffffffffffffffffffffffffffffffff"
            .parse::<SessionToken>()
            .unwrap();

        let host = parse_editor_args([
            OsString::from("--session-host"),
            OsString::from("47900"),
            OsString::from("--session-token"),
            OsString::from("0123456789abcdef0123456789abcdef"),
        ])
        .unwrap();
        assert_eq!(
            host.session.launch,
            Some(SessionLaunch::Host { port: 47900 })
        );
        assert_eq!(host.session.session_token, Some(token));

        let host_eq = parse_editor_args([
            OsString::from("--session-host=47901"),
            OsString::from("--session-token=0123456789abcdef0123456789abcdef"),
        ])
        .unwrap();
        assert_eq!(
            host_eq.session.launch,
            Some(SessionLaunch::Host { port: 47901 })
        );
        assert_eq!(host_eq.session.session_token, Some(token));

        let join = parse_editor_args([
            OsString::from("--session-join"),
            OsString::from("192.168.1.5:47800"),
            OsString::from("--session-token"),
            OsString::from("0123456789abcdef0123456789abcdef"),
        ])
        .unwrap();
        assert_eq!(
            join.session.launch,
            Some(SessionLaunch::Join {
                host: "192.168.1.5:47800".parse().unwrap()
            })
        );
        assert_eq!(join.session.session_token, Some(token));

        let invite = parse_editor_args([OsString::from(
            "--session-join=192.168.1.5:47800#0123456789abcdef0123456789abcdef",
        )])
        .unwrap();
        assert_eq!(
            invite.session.launch,
            Some(SessionLaunch::Join {
                host: "192.168.1.5:47800".parse().unwrap()
            })
        );
        assert_eq!(invite.session.session_token, Some(token));

        let invite_then_same_token = parse_editor_args([
            OsString::from("--session-join=192.168.1.5:47800#0123456789abcdef0123456789abcdef"),
            OsString::from("--session-token=0123456789abcdef0123456789abcdef"),
        ])
        .unwrap();
        assert_eq!(invite_then_same_token.session.session_token, Some(token));

        let token_then_same_invite = parse_editor_args([
            OsString::from("--session-token=0123456789abcdef0123456789abcdef"),
            OsString::from("--session-join=192.168.1.5:47800#0123456789abcdef0123456789abcdef"),
        ])
        .unwrap();
        assert_eq!(token_then_same_invite.session.session_token, Some(token));

        let conflict = parse_editor_args([
            OsString::from("--session-join=192.168.1.5:47800#0123456789abcdef0123456789abcdef"),
            OsString::from("--session-token=ffffffffffffffffffffffffffffffff"),
        ])
        .unwrap_err();
        assert!(conflict.contains("Конфликт токенов"));

        let conflict2 = parse_editor_args([
            OsString::from("--session-token=ffffffffffffffffffffffffffffffff"),
            OsString::from("--session-join=192.168.1.5:47800#0123456789abcdef0123456789abcdef"),
        ])
        .unwrap_err();
        assert!(conflict2.contains("Конфликт токенов"));
        assert_ne!(token, other);

        assert!(
            parse_editor_args([OsString::from("--session-token"), OsString::from("not-hex"),])
                .is_err()
        );
        assert!(parse_editor_args([OsString::from("--session-token=")]).is_err());
        assert!(parse_editor_args([OsString::from("--session-token=abc")]).is_err());
        assert!(
            parse_editor_args([OsString::from("--session-join=192.168.1.5:47800#bad-token")])
                .is_err()
        );
    }

    #[test]
    fn default_project_dir_is_visible_and_does_not_require_opencode() {
        let dir = default_project_dir();
        let text = dir.to_string_lossy().to_lowercase();
        assert!(!text.contains("opencode"), "default dir: {text}");
        assert_eq!(
            dir.file_name().and_then(|name| name.to_str()),
            Some("Untitled")
        );
    }
}
