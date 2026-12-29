#![warn(clippy::all, clippy::pedantic)]
#![warn(unsafe_code)]

use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use threetone::assets::MeshAsset;
use threetone::audio::AudioSpec;
use threetone::audio_graph::AudioPreset;
use threetone::audio_nodes::SineOscillator;
use threetone::game::GameApplication;
use threetone::headless::HeadlessPlatform;
use threetone::image;
use threetone::native::{with_context_renderer, NativeHost, SceneApp};
use threetone::pack::{PackKind, PackReader, PackWriter};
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
        [command, input, output] if command == "import-texture" => {
            run_import_texture(input, output)
        }
        [command, input, output] if command == "import-mesh" => run_import_mesh(input, output),
        [command, input, output] if command == "export-texture" => {
            run_export_texture(input, output)
        }
        [command, output, entries @ ..] if command == "pack" => run_pack(output, entries),
        [command, path] if command == "inspect-pack" => run_inspect_pack(path),
        [command, pack, directory] if command == "unpack" => run_unpack(pack, directory),
        [command, preset, output, duration] if command == "render-audio" => {
            run_render_audio(preset, output, duration)
        }
        [command, path] if command == "validate-audio-preset" => run_validate_audio_preset(path),
        _ => Err(
            "usage: threetone --version | validate-graph <file.json> | run-graph <file.json> | native-smoke <frames> | native-smoke-no-audio <frames> | native-profile <frames> | headless-smoke <frames> | headless-smoke-no-audio <frames> | headless-profile <frames> | native-render-check | import-texture <image> <out.3tex> | export-texture <in.3tex> <out.png> | import-mesh <mesh.obj> <out.3msh> | pack <out.3pak> [name=path ...] | inspect-pack <pack.3pak> | unpack <pack.3pak> <dir> | render-audio <preset.json> <out.wav> <seconds> | validate-audio-preset <preset.json>"
                .into(),
        ),
    }
}

fn run_import_texture(input: &str, output: &str) -> Result<(), String> {
    let texture = image::load_image(input)
        .map_err(|error| format!("cannot import texture {input}: {error}"))?;
    fs::write(output, texture.to_bytes())
        .map_err(|error| format!("cannot write texture {output}: {error}"))?;
    println!(
        "imported texture: {}x{} -> {output}",
        texture.width, texture.height
    );
    Ok(())
}

fn run_import_mesh(input: &str, output: &str) -> Result<(), String> {
    let text =
        fs::read_to_string(input).map_err(|error| format!("cannot read mesh {input}: {error}"))?;
    let mesh = MeshAsset::from_obj(&text)
        .map_err(|error| format!("cannot import mesh {input}: {error}"))?;
    let bytes = mesh
        .to_bytes()
        .map_err(|error| format!("cannot encode mesh: {error}"))?;
    fs::write(output, bytes).map_err(|error| format!("cannot write mesh {output}: {error}"))?;
    println!(
        "imported mesh: {} vertices, {} indices -> {output}",
        mesh.vertices.len(),
        mesh.indices.len()
    );
    Ok(())
}

fn run_export_texture(input: &str, output: &str) -> Result<(), String> {
    let bytes = fs::read(input).map_err(|error| format!("cannot read texture {input}: {error}"))?;
    let texture = threetone::assets::TextureAsset::from_bytes(&bytes)
        .map_err(|error| format!("cannot decode texture {input}: {error}"))?;
    image::save_png(output, &texture)
        .map_err(|error| format!("cannot write PNG {output}: {error}"))?;
    println!(
        "exported texture: {}x{} -> {output}",
        texture.width, texture.height
    );
    Ok(())
}

fn run_render_audio(preset: &str, output: &str, duration: &str) -> Result<(), String> {
    let preset = AudioPreset::from_file(preset)
        .map_err(|error| format!("cannot load audio preset {preset}: {error}"))?;
    let seconds: f64 = duration
        .parse()
        .map_err(|error| format!("invalid duration {duration}: {error}"))?;
    let mut graph = preset
        .build()
        .map_err(|error| format!("cannot build audio preset: {error}"))?;
    graph
        .render_to_wav(output, seconds)
        .map_err(|error| format!("cannot render audio {output}: {error}"))?;
    println!("rendered {seconds}s audio -> {output}");
    Ok(())
}

fn run_validate_audio_preset(path: &str) -> Result<(), String> {
    let preset = AudioPreset::from_file(path)
        .map_err(|error| format!("invalid audio preset {path}: {error}"))?;
    let graph = preset
        .build()
        .map_err(|error| format!("cannot build audio preset {path}: {error}"))?;
    println!(
        "valid audio preset: {} stages, {} Hz, {} channels -> {} prepared stages",
        preset.stages.len(),
        preset.spec.sample_rate,
        preset.spec.channels,
        graph.len()
    );
    Ok(())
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

fn run_pack(output: &str, entries: &[String]) -> Result<(), String> {
    let mut writer = PackWriter::new();
    for entry in entries {
        let (name, path) = entry
            .split_once('=')
            .ok_or_else(|| format!("pack entry must be name=path: {entry}"))?;
        let extension = Path::new(path)
            .extension()
            .and_then(|value| value.to_str())
            .map(str::to_ascii_lowercase);
        match extension.as_deref() {
            Some("png" | "bmp" | "tga") => {
                let texture = image::load_image(path)
                    .map_err(|error| format!("cannot import texture {path}: {error}"))?;
                writer
                    .add_texture(name, &texture)
                    .map_err(|error| format!("cannot pack texture {name}: {error}"))?;
            }
            Some("obj") => {
                let text = fs::read_to_string(path)
                    .map_err(|error| format!("cannot read mesh {path}: {error}"))?;
                let mesh = MeshAsset::from_obj(&text)
                    .map_err(|error| format!("cannot import mesh {path}: {error}"))?;
                writer
                    .add_mesh(name, &mesh)
                    .map_err(|error| format!("cannot pack mesh {name}: {error}"))?;
            }
            _ => {
                let data =
                    fs::read(path).map_err(|error| format!("cannot read blob {path}: {error}"))?;
                writer
                    .add_blob(name, data)
                    .map_err(|error| format!("cannot pack blob {name}: {error}"))?;
            }
        }
    }
    let count = writer.len();
    let bytes = writer
        .build()
        .map_err(|error| format!("cannot build pack: {error}"))?;
    fs::write(output, &bytes).map_err(|error| format!("cannot write pack {output}: {error}"))?;
    println!("packed {count} entries, {} bytes -> {output}", bytes.len());
    Ok(())
}

fn run_inspect_pack(path: &str) -> Result<(), String> {
    let reader = PackReader::load_from_file(path)
        .map_err(|error| format!("cannot read pack {path}: {error}"))?;
    println!("pack: {} entries", reader.len());
    for name in reader.names() {
        let kind = reader.kind(name).unwrap_or(PackKind::Blob);
        let size = reader.size(name).unwrap_or(0);
        println!("{name}\t{}\t{size}", kind_name(kind));
    }
    Ok(())
}

fn run_unpack(pack: &str, directory: &str) -> Result<(), String> {
    let reader = PackReader::load_from_file(pack)
        .map_err(|error| format!("cannot read pack {pack}: {error}"))?;
    let root = Path::new(directory);
    let mut written = 0;
    for name in reader.names() {
        let relative = safe_relative_path(name)?;
        let kind = reader.kind(name).unwrap_or(PackKind::Blob);
        let destination = match kind {
            PackKind::Blob => root.join(relative),
            PackKind::Texture => root.join(relative).with_extension("3tex"),
            PackKind::Mesh => root.join(relative).with_extension("3msh"),
        };
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| format!("cannot create {}: {error}", parent.display()))?;
        }
        let bytes: Vec<u8> = match kind {
            PackKind::Blob => reader
                .read_blob(name)
                .map_err(|error| error.to_string())?
                .to_vec(),
            PackKind::Texture => reader
                .read_texture(name)
                .map_err(|error| error.to_string())?
                .to_bytes(),
            PackKind::Mesh => reader
                .read_mesh(name)
                .map_err(|error| error.to_string())?
                .to_bytes()
                .map_err(|error| error.to_string())?,
        };
        fs::write(&destination, bytes)
            .map_err(|error| format!("cannot write {}: {error}", destination.display()))?;
        written += 1;
    }
    println!("unpacked {written} entries -> {directory}");
    Ok(())
}

fn safe_relative_path(name: &str) -> Result<std::path::PathBuf, String> {
    use std::path::Component;
    let path = Path::new(name);
    if path.is_absolute() || name.is_empty() {
        return Err(format!("unsafe pack entry path: {name}"));
    }
    let mut safe = std::path::PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => safe.push(part),
            _ => return Err(format!("unsafe pack entry path: {name}")),
        }
    }
    if safe.as_os_str().is_empty() {
        return Err(format!("unsafe pack entry path: {name}"));
    }
    Ok(safe)
}

fn kind_name(kind: PackKind) -> &'static str {
    match kind {
        PackKind::Blob => "blob",
        PackKind::Texture => "texture",
        PackKind::Mesh => "mesh",
    }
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

    fn temp_path(label: &str) -> String {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir()
            .join(format!("threetone-cli-{}-{id}-{label}", std::process::id()))
            .to_string_lossy()
            .into_owned()
    }

    fn tiny_tga() -> Vec<u8> {
        let mut bytes = vec![0_u8; 21];
        bytes[2] = 2; // uncompressed true-color
        bytes[12..14].copy_from_slice(&1_u16.to_le_bytes());
        bytes[14..16].copy_from_slice(&1_u16.to_le_bytes());
        bytes[16] = 24;
        bytes[17] = 0x20; // top origin
        bytes[18..21].copy_from_slice(&[10, 20, 30]); // BGR
        bytes
    }

    #[test]
    fn imports_texture_and_mesh_through_cli() {
        let tga_path = temp_path("in.tga");
        let texture_path = temp_path("out.3tex");
        fs::write(&tga_path, tiny_tga()).unwrap();
        assert!(run(&[
            "import-texture".into(),
            tga_path.clone(),
            texture_path.clone()
        ])
        .is_ok());
        let texture =
            threetone::assets::TextureAsset::from_bytes(&fs::read(&texture_path).unwrap()).unwrap();
        assert_eq!((texture.width, texture.height), (1, 1));
        assert_eq!(texture.rgba8, vec![30, 20, 10, 255]);
        let png_path = temp_path("out.png");
        assert!(run(&[
            "export-texture".into(),
            texture_path.clone(),
            png_path.clone()
        ])
        .is_ok());
        let exported = image::load_image(&png_path).unwrap();
        assert_eq!(exported, texture);
        let _ = fs::remove_file(&png_path);
        let _ = fs::remove_file(&tga_path);
        let _ = fs::remove_file(&texture_path);

        let obj_path = temp_path("in.obj");
        let mesh_path = temp_path("out.3msh");
        fs::write(
            &obj_path,
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n",
        )
        .unwrap();
        assert!(run(&["import-mesh".into(), obj_path.clone(), mesh_path.clone()]).is_ok());
        let mesh = MeshAsset::from_bytes(&fs::read(&mesh_path).unwrap()).unwrap();
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.indices, vec![0, 1, 2]);
        let _ = fs::remove_file(&obj_path);
        let _ = fs::remove_file(&mesh_path);
    }

    #[test]
    fn renders_and_validates_audio_presets_through_cli() {
        use threetone::audio_asset::AudioAsset;
        use threetone::audio_graph::AudioStage;
        let preset_path = temp_path("preset.json");
        let wav_path = temp_path("out.wav");
        let preset = AudioPreset {
            spec: AudioSpec {
                sample_rate: 8_000,
                channels: 2,
                block_size: 16,
            },
            stages: vec![
                AudioStage::Sine {
                    frequency: 100.0,
                    amplitude: 0.5,
                },
                AudioStage::Gain { gain: 0.5 },
            ],
        };
        preset.to_file(&preset_path).unwrap();
        assert!(run(&["validate-audio-preset".into(), preset_path.clone()]).is_ok());
        assert!(run(&[
            "render-audio".into(),
            preset_path.clone(),
            wav_path.clone(),
            "0.01".into()
        ])
        .is_ok());
        let asset = AudioAsset::load_wav(&wav_path).unwrap();
        assert_eq!(asset.buffer().frames(), 80);
        assert!(run(&[
            "render-audio".into(),
            preset_path.clone(),
            wav_path.clone(),
            "bad".into()
        ])
        .is_err());
        let _ = fs::remove_file(&preset_path);
        let _ = fs::remove_file(&wav_path);
    }

    #[test]
    fn packs_and_inspects_asset_archive_through_cli() {
        let tga_path = temp_path("pack.tga");
        let obj_path = temp_path("pack.obj");
        let pack_path = temp_path("out.3pak");
        fs::write(&tga_path, tiny_tga()).unwrap();
        fs::write(&obj_path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        assert!(run(&[
            "pack".into(),
            pack_path.clone(),
            format!("tex/one={tga_path}"),
            format!("mesh/tri={obj_path}"),
        ])
        .is_ok());
        let reader = PackReader::load_from_file(&pack_path).unwrap();
        assert_eq!(reader.len(), 2);
        assert_eq!(reader.kind("tex/one"), Some(PackKind::Texture));
        assert_eq!(reader.kind("mesh/tri"), Some(PackKind::Mesh));
        assert!(run(&["inspect-pack".into(), pack_path.clone()]).is_ok());
        let directory = temp_path("unpacked");
        assert!(run(&["unpack".into(), pack_path.clone(), directory.clone()]).is_ok());
        let unpacked = Path::new(&directory);
        let texture = threetone::assets::TextureAsset::from_bytes(
            &fs::read(unpacked.join("tex").join("one.3tex")).unwrap(),
        )
        .unwrap();
        assert_eq!(texture.rgba8, vec![30, 20, 10, 255]);
        let mesh =
            MeshAsset::from_bytes(&fs::read(unpacked.join("mesh").join("tri.3msh")).unwrap())
                .unwrap();
        assert_eq!(mesh.indices, vec![0, 1, 2]);
        assert!(run(&["pack".into(), pack_path.clone(), "broken".into()]).is_err());
        let _ = fs::remove_dir_all(&directory);
        let _ = fs::remove_file(&tga_path);
        let _ = fs::remove_file(&obj_path);
        let _ = fs::remove_file(&pack_path);
    }
}
