#![warn(clippy::all, clippy::pedantic)]
#![warn(unsafe_code)]

use std::env;
use std::fs;
use std::process::ExitCode;

use threetone::audio::AudioSpec;
use threetone::audio_nodes::SineOscillator;
use threetone::game::GameApplication;
use threetone::headless::HeadlessPlatform;
use threetone::native::{with_context_renderer, NativeHost, SceneApp};
use threetone::platform::{platform, Platform};
use threetone::profile::FrameProfiler;
use threetone::render::{DrawCommand, Renderer};
use threetone::resource::ResourceArena;
use threetone::{nodes::register_core_kernels, Executor, Graph};

fn main() -> ExitCode {
    match run(&env::args().skip(1).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("threetone: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    match args {
        [flag] if flag == "--version" => {
            println!("threetone {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        [command, path] if command == "validate-graph" => {
            let graph = load_graph(path)?;
            println!(
                "valid graph: {} nodes, {} connections",
                graph.nodes().count(),
                graph.connections().count()
            );
            Ok(())
        }
        [command, path] if command == "run-graph" => {
            let graph = load_graph(path)?;
            let mut executor = Executor::new(&graph);
            register_core_kernels(&mut executor);
            for (id, outputs) in executor.run().map_err(|error| error.to_string())? {
                println!("node {}: {outputs:?}", id.get());
            }
            Ok(())
        }
        [command, frames] if command == "native-smoke" => {
            let frames = parse_frames(frames)?;
            run_smoke(&platform(), frames, SmokeAudio::Native, false)
        }
        [command, frames] if command == "native-smoke-no-audio" => {
            let frames = parse_frames(frames)?;
            run_smoke(&platform(), frames, SmokeAudio::Disabled, false)
        }
        [command, frames] if command == "native-profile" => {
            let frames = parse_frames(frames)?;
            run_smoke(&platform(), frames, SmokeAudio::Native, true)
        }
        [command, frames] if command == "headless-smoke" => {
            let frames = parse_frames(frames)?;
            let platform = HeadlessPlatform::new(frames)?;
            run_smoke(&platform, frames, SmokeAudio::Native, false)
        }
        [command, frames] if command == "headless-smoke-no-audio" => {
            let frames = parse_frames(frames)?;
            let platform = HeadlessPlatform::new(frames)?;
            run_smoke(&platform, frames, SmokeAudio::Disabled, false)
        }
        [command, frames] if command == "headless-profile" => {
            let frames = parse_frames(frames)?;
            let platform = HeadlessPlatform::new(frames)?;
            run_smoke(&platform, frames, SmokeAudio::Disabled, true)
        }
        [command] if command == "native-render-check" => run_render_check(&platform()),
        _ => Err(
            "usage: threetone --version | validate-graph <file.json> | run-graph <file.json> | native-smoke <frames> | native-smoke-no-audio <frames> | native-profile <frames> | headless-smoke <frames> | headless-smoke-no-audio <frames> | headless-profile <frames> | native-render-check"
                .into(),
        ),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SmokeAudio {
    Native,
    Disabled,
}

fn parse_frames(text: &str) -> Result<usize, String> {
    text.parse::<usize>()
        .map_err(|error| format!("invalid frame count: {error}"))
}

/// Runs the full host stack for a bounded number of frames. The same code path works for
/// real native backends and for the dependency-free headless platform used in CI.
/// Audio errors are fatal unless the explicit `*-no-audio` command disables audio.
fn run_smoke<P: Platform>(
    platform: &P,
    frames: usize,
    audio_mode: SmokeAudio,
    profile: bool,
) -> Result<(), String> {
    let (window, graphics) = platform
        .create_render_target("3Tone smoke", 640, 480)
        .map_err(|error| error.to_string())?;

    let mut audio = match audio_mode {
        SmokeAudio::Disabled => None,
        SmokeAudio::Native => {
            let spec = AudioSpec {
                sample_rate: 48_000,
                channels: 2,
                block_size: 256,
            };
            let oscillator = SineOscillator::new(220.0, 0.05).map_err(|error| error.to_string())?;
            let mut output = platform
                .create_audio_output(spec, Box::new(oscillator))
                .map_err(|error| error.to_string())?;
            output.start().map_err(|error| error.to_string())?;
            Some(output)
        }
    };

    let mut host = NativeHost::new(window, graphics).map_err(|error| error.to_string())?;
    host.set_max_frames(frames)
        .map_err(|error| error.to_string())?;
    let mut app = SceneApp::new()?;
    let mut profiler = if profile {
        Some(FrameProfiler::new())
    } else {
        None
    };
    let result = host.run_profiled(&mut app, profiler.as_mut());

    let mut audio_error = None;
    let mut device_error = None;
    let mut callback_stats = None;
    if let Some(output) = audio.as_mut() {
        audio_error = output.stop().err().map(|error| error.to_string());
        device_error = output.last_error();
        callback_stats = output.stats();
    }

    result.map_err(|error| error.to_string())?;
    if let Some(error) = audio_error {
        return Err(error);
    }
    if let Some(message) = device_error {
        return Err(format!("audio device reported an error: {message}"));
    }

    let audio_status = if audio.is_some() { "audio" } else { "no-audio" };
    println!(
        "smoke: presented {frames} frames on {} ({audio_status})",
        platform.name()
    );
    if let Some(profiler) = profiler.as_ref() {
        let summary = profiler.summary();
        println!(
            "profile: {} samples, avg {:.3} ms (input {:.3}, update {:.3}, render {:.3}, present {:.3}), max {:.3} ms",
            summary.samples,
            summary.total.average_milliseconds(),
            summary.input.average_milliseconds(),
            summary.update.average_milliseconds(),
            summary.render.average_milliseconds(),
            summary.present.average_milliseconds(),
            summary.total.max_milliseconds(),
        );
        if let Some(stats) = callback_stats {
            println!(
                "audio profile: {} callbacks, {} frames, avg {:.1} us, max {:.3} ms",
                stats.callbacks,
                stats.rendered_frames,
                stats.average_callback_microseconds(),
                stats.max_callback_milliseconds(),
            );
        }
    }
    Ok(())
}

/// Verify the rendered scene: the centre pixel must sample the textured triangle and the
/// bottom-left corner must remain the clear colour.
fn check_scene_pixels(
    pixels: &[u8],
    width: u32,
    height: u32,
) -> Result<([u8; 4], [u8; 4]), String> {
    let width_usize = usize::try_from(width).map_err(|_| "render check width overflow")?;
    let height_usize = usize::try_from(height).map_err(|_| "render check height overflow")?;
    let row_stride = width_usize
        .checked_mul(4)
        .ok_or("render check row stride overflow")?;
    let center_x = width_usize / 2;
    let center_y = height_usize / 2;
    let center_index = center_y
        .checked_mul(row_stride)
        .and_then(|offset| offset.checked_add(center_x.checked_mul(4)?))
        .ok_or("render check center offset overflow")?;
    let center_end = center_index
        .checked_add(4)
        .ok_or("render check center offset overflow")?;
    let center_slice = pixels
        .get(center_index..center_end)
        .ok_or("render check readback is too small")?;
    let corner_slice = pixels.get(0..4).ok_or("render check readback is empty")?;
    let center = [
        center_slice[0],
        center_slice[1],
        center_slice[2],
        center_slice[3],
    ];
    let corner = [
        corner_slice[0],
        corner_slice[1],
        corner_slice[2],
        corner_slice[3],
    ];
    let center_max = center[0].max(center[1]).max(center[2]);
    let center_min = center[0].min(center[1]).min(center[2]);
    let corner_max = corner[0].max(corner[1]).max(corner[2]);
    if center_max < 200 || center_min > 160 || corner_max > 32 {
        return Err(format!(
            "render check failed: center rgba={center:?} corner rgba={corner:?}"
        ));
    }
    Ok((center, corner))
}

/// Render the resource-backed scene through a real native context, verify the back-buffer
/// pixels, then render the same scene into an offscreen framebuffer and verify its pixels.
fn run_render_check<P: Platform>(platform: &P) -> Result<(), String> {
    const WIDTH: u32 = 320;
    const HEIGHT: u32 = 240;
    const OFF_WIDTH: u32 = 128;
    const OFF_HEIGHT: u32 = 96;
    let (mut window, mut graphics) = platform
        .create_render_target("3Tone render check", WIDTH, HEIGHT)
        .map_err(|error| error.to_string())?;
    window.poll_events().map_err(|error| error.to_string())?;
    let size = window.size();
    let mut app = SceneApp::new()?;
    app.on_init()?;
    graphics.begin_frame(size)?;
    with_context_renderer(&mut *graphics, false, |renderer| app.on_render(renderer))?;
    let pixels = graphics.read_pixels(size[0], size[1])?;
    graphics.end_frame()?;
    graphics.swap_buffers().map_err(|error| error.to_string())?;

    let mut targets = ResourceArena::new();
    let offscreen = targets.insert(()).map_err(|error| error.to_string())?;
    graphics.upload_render_target(offscreen, OFF_WIDTH, OFF_HEIGHT)?;
    graphics.begin_frame([OFF_WIDTH, OFF_HEIGHT])?;
    with_context_renderer(&mut *graphics, false, |renderer| {
        app.render_to_target(renderer, offscreen, [OFF_WIDTH, OFF_HEIGHT])
    })?;
    let off_pixels = graphics.read_pixels(OFF_WIDTH, OFF_HEIGHT)?;
    graphics.submit(&[DrawCommand::SetRenderTarget(None)])?;
    graphics.end_frame()?;
    graphics.release_resource(offscreen)?;
    graphics.release_all()?;

    let (center, corner) = check_scene_pixels(&pixels, size[0], size[1])?;
    let (off_center, off_corner) = check_scene_pixels(&off_pixels, OFF_WIDTH, OFF_HEIGHT)?;
    println!(
        "render-check: {} default center=rgba({},{},{},{}) corner=rgba({},{},{},{}) offscreen center=rgba({},{},{},{}) corner=rgba({},{},{},{})",
        platform.name(),
        center[0],
        center[1],
        center[2],
        center[3],
        corner[0],
        corner[1],
        corner[2],
        corner[3],
        off_center[0],
        off_center[1],
        off_center[2],
        off_center[3],
        off_corner[0],
        off_corner[1],
        off_corner[2],
        off_corner[3]
    );
    Ok(())
}

fn load_graph(path: &str) -> Result<Graph, String> {
    let contents =
        fs::read_to_string(path).map_err(|error| format!("cannot read {path}: {error}"))?;
    Graph::from_json(&contents).map_err(|error| format!("invalid graph {path}: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unknown_cli_command_returns_usage_error() {
        assert!(run(&["nonsense".to_string()])
            .unwrap_err()
            .contains("usage:"));
    }

    #[test]
    fn headless_smoke_runs_the_full_stack_without_an_os() {
        assert!(run(&["headless-smoke".into(), "3".into()]).is_ok());
        assert!(run(&["headless-smoke".into(), "0".into()]).is_err());
    }

    #[test]
    fn headless_smoke_can_run_without_audio() {
        assert!(run(&["headless-smoke-no-audio".into(), "2".into()]).is_ok());
    }
}
