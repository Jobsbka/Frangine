use std::env;
use std::fs;
use std::process::ExitCode;

use threetone::audio::AudioSpec;
use threetone::audio_nodes::SineOscillator;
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
            let frames = frames
                .parse::<usize>()
                .map_err(|error| format!("invalid frame count: {error}"))?;
            run_native_smoke(frames)
        }
        _ => Err(
            "usage: threetone --version | validate-graph <file.json> | run-graph <file.json> | native-smoke <frames>"
                .into(),
        ),
    }
}

/// Opens the native window/render/audio stack for a bounded number of frames. This is
/// the smallest end-to-end check that all platform adapters are wired correctly.
fn run_native_smoke(frames: usize) -> Result<(), String> {
    let platform = platform();
    let (window, graphics) = platform
        .create_render_target("3Tone smoke", 640, 480)
        .map_err(|error| error.to_string())?;
    let spec = AudioSpec {
        sample_rate: 48_000,
        channels: 2,
        block_size: 256,
    };
    let oscillator = SineOscillator::new(220.0, 0.05).map_err(|error| error.to_string())?;
    let mut audio = platform
        .create_audio_output(spec, Box::new(oscillator))
        .map_err(|error| error.to_string())?;
    audio.start().map_err(|error| error.to_string())?;

    let mut host = NativeHost::new(window, graphics).map_err(|error| error.to_string())?;
    host.set_max_frames(frames)
        .map_err(|error| error.to_string())?;
    let mut app = ClearApp::default();
    let result = host.run(&mut app);
    let audio_error = audio.stop().map_err(|error| error.to_string());
    result.map_err(|error| error.to_string())?;
    audio_error?;
    println!(
        "native smoke: presented {frames} frames on {}",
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
}
