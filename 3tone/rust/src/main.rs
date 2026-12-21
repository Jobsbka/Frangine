use std::env;
use std::fs;
use std::process::ExitCode;

use threetone::audio::AudioSpec;
use threetone::audio_nodes::SineOscillator;
use threetone::headless::HeadlessPlatform;
use threetone::native::{ClearApp, NativeHost};
use threetone::platform::{platform, Platform};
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
            run_smoke(&platform(), frames, SmokeAudio::Native)
        }
        [command, frames] if command == "native-smoke-no-audio" => {
            let frames = parse_frames(frames)?;
            run_smoke(&platform(), frames, SmokeAudio::Disabled)
        }
        [command, frames] if command == "headless-smoke" => {
            let frames = parse_frames(frames)?;
            let platform = HeadlessPlatform::new(frames)?;
            run_smoke(&platform, frames, SmokeAudio::Native)
        }
        [command, frames] if command == "headless-smoke-no-audio" => {
            let frames = parse_frames(frames)?;
            let platform = HeadlessPlatform::new(frames)?;
            run_smoke(&platform, frames, SmokeAudio::Disabled)
        }
        _ => Err(
            "usage: threetone --version | validate-graph <file.json> | run-graph <file.json> | native-smoke <frames> | native-smoke-no-audio <frames> | headless-smoke <frames> | headless-smoke-no-audio <frames>"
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
/// Audio is optional so native window/render smoke can still run on machines without a
/// working audio endpoint (or in minimal CI images); `native-smoke` reports that case.
fn run_smoke<P: Platform>(
    platform: &P,
    frames: usize,
    audio_mode: SmokeAudio,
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
            match platform.create_audio_output(spec, Box::new(oscillator)) {
                Ok(mut output) => match output.start() {
                    Ok(()) => Some(output),
                    Err(error) => {
                        eprintln!(
                            "threetone: audio unavailable on {} ({}); continuing without audio",
                            platform.name(),
                            error
                        );
                        None
                    }
                },
                Err(error) => {
                    eprintln!(
                        "threetone: audio unavailable on {} ({}); continuing without audio",
                        platform.name(),
                        error
                    );
                    None
                }
            }
        }
    };

    let mut host = NativeHost::new(window, graphics).map_err(|error| error.to_string())?;
    host.set_max_frames(frames)
        .map_err(|error| error.to_string())?;
    let mut app = ClearApp::default();
    let result = host.run(&mut app);

    let mut audio_error = None;
    let mut device_error = None;
    if let Some(output) = audio.as_mut() {
        audio_error = output.stop().err().map(|error| error.to_string());
        device_error = output.last_error();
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
