#![warn(clippy::all, clippy::pedantic)]
#![warn(unsafe_code)]

use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use threetone::animation::LoopMode;
use threetone::asset_lint;
use threetone::assets::MeshAsset;
use threetone::audio::AudioSpec;
use threetone::audio_graph::AudioPreset;
use threetone::audio_nodes::SineOscillator;
use threetone::game::GameApplication;
use threetone::headless::HeadlessPlatform;
use threetone::image;
use threetone::mesh_import::MeshImportOptions;
use threetone::native::{with_context_renderer, NativeHost, SceneApp};
use threetone::native_asset::NativeAsset;
use threetone::pack::{PackKind, PackReader, PackWriter};
use threetone::platform::{platform, Platform};
use threetone::profile::FrameProfiler;
use threetone::render::{DrawCommand, Renderer};
use threetone::resource::ResourceArena;
use threetone::{nodes::register_core_kernels, Executor, Graph};

/// Outcome of a CLI command that completed without usage/IO errors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CliExit {
    /// Command succeeded; process exits with code 0.
    Success,
    /// Lint/validation errors were found and reported; process exits with code 1.
    LintErrors,
}

fn main() -> ExitCode {
    let result = run(&env::args().skip(1).collect::<Vec<_>>());
    if let Err(message) = &result {
        eprintln!("3Tone: {message}");
    }
    ExitCode::from(exit_code_for(&result))
}

fn exit_code_for(result: &Result<CliExit, String>) -> u8 {
    match result {
        Ok(CliExit::Success) => 0,
        Ok(CliExit::LintErrors) => 1,
        Err(_) => 2,
    }
}

fn help_text() -> String {
    format!(
        r"3Tone — консольный инструмент движка (версия {})

Использование: threetone <команда> [аргументы]

Команды:
  --help, -h                                     показать эту справку
  --version                                      показать версию
  validate-graph <file.json>                     проверить граф узлов
  validate-scene <file.native.json> [--json]     проверить native-сцену (отчёт в stdout)
  lint-native <asset.json> [--json]              проверить native-ассет (mesh/skeleton/skin/animation)
  inspect-native <asset.json> [--json]           сводка native-ассета (меши/скелет/skin/анимации/материалы)
  inspect-scene <scene.native.json> [--json]     сводка native-сцены (объекты/слои/коллайдеры/триггеры/якоря)
  run-graph <file.json>                          выполнить граф узлов
  native-smoke <frames>                          запустить окно и звук на заданном числе кадров
  native-smoke-no-audio <frames>                 то же без звука
  native-profile <frames>                        запустить и вывести профиль кадров
  headless-smoke <frames>                        headless-запуск со звуком
  headless-smoke-no-audio <frames>               headless-запуск без звука
  headless-profile <frames>                      headless-запуск с профилем кадров
  native-render-check                            проверить рендер в окне и закадровом буфере
  import-texture <image> <out.3tex>              импортировать PNG/BMP/TGA в .3tex
  export-texture <in.3tex> <out.png>             экспортировать .3tex в PNG
  import-mesh <mesh.obj> <out.3msh>              импортировать OBJ в .3msh
  import-fbx <model.fbx> <out.native.json|.3pak> импортировать FBX в native-ассет (офлайн)
  pack <out.3pak> [name=path ...]                упаковать ассеты в .3pak
  inspect-pack <pack.3pak>                       показать содержимое .3pak
  unpack <pack.3pak> <dir>                       распаковать .3pak в каталог
  bake <config.json> <output.3pak> [--report <report.json>]
                          детерминированная упаковка native/OBJ/texture/graph/blob в 3PAK + JSON-отчёт
  render-audio <preset.json> <out.wav> <seconds> отрендерить аудиопресет в WAV
  validate-audio-preset <preset.json>            проверить аудиопресет

Коды выхода: 0 — успех; 1 — найдены ошибки валидации/линта; 2 — ошибка использования или ввода-вывода.",
        env!("CARGO_PKG_VERSION")
    )
}

fn run(args: &[String]) -> Result<CliExit, String> {
    match args {
        [flag] if flag == "--help" || flag == "-h" => {
            println!("{}", help_text());
            Ok(CliExit::Success)
        }
        [flag] if flag == "--version" => {
            println!("threetone {}", env!("CARGO_PKG_VERSION"));
            Ok(CliExit::Success)
        }
        [command, path] if command == "validate-graph" => {
            let graph = load_graph(path)?;
            println!(
                "граф корректен: узлов — {}, связей — {}",
                graph.nodes().count(),
                graph.connections().count()
            );
            Ok(CliExit::Success)
        }
        [command, rest @ ..]
            if command == "validate-scene"
                || command == "lint-native"
                || command == "inspect-native"
                || command == "inspect-scene" =>
        {
            run_lint_command(command, rest)
        }
        [command, path] if command == "run-graph" => {
            let graph = load_graph(path)?;
            let mut executor = Executor::new(&graph);
            register_core_kernels(&mut executor);
            for (id, outputs) in executor.run().map_err(|error| error.to_string())? {
                println!("узел {}: {outputs:?}", id.get());
            }
            Ok(CliExit::Success)
        }
        [command, frames] if is_smoke_command(command) => run_smoke_command(command, frames),
        [command] if command == "native-render-check" => {
            run_render_check(&platform()).map(|()| CliExit::Success)
        }
        [command, input, output] if command == "import-texture" => {
            run_import_texture(input, output).map(|()| CliExit::Success)
        }
        [command, input, output] if command == "import-mesh" => {
            run_import_mesh(input, output).map(|()| CliExit::Success)
        }
        [command, input, output] if command == "import-fbx" => {
            run_import_fbx(input, output).map(|()| CliExit::Success)
        }
        [command, input, output] if command == "export-texture" => {
            run_export_texture(input, output).map(|()| CliExit::Success)
        }
        [command, config, output] if command == "bake" => {
            run_bake(config, output, None).map(|()| CliExit::Success)
        }
        [command, config, output, flag, report] if command == "bake" && flag == "--report" => {
            run_bake(config, output, Some(report.as_str())).map(|()| CliExit::Success)
        }
        [command, output, entries @ ..] if command == "pack" => {
            run_pack(output, entries).map(|()| CliExit::Success)
        }
        [command, path] if command == "inspect-pack" => {
            run_inspect_pack(path).map(|()| CliExit::Success)
        }
        [command, pack, directory] if command == "unpack" => {
            run_unpack(pack, directory).map(|()| CliExit::Success)
        }
        [command, preset, output, duration] if command == "render-audio" => {
            run_render_audio(preset, output, duration).map(|()| CliExit::Success)
        }
        [command, path] if command == "validate-audio-preset" => {
            run_validate_audio_preset(path).map(|()| CliExit::Success)
        }
        _ => Err(format!(
            "неизвестная команда или неверные аргументы\n\n{}",
            help_text()
        )),
    }
}

fn is_smoke_command(command: &str) -> bool {
    matches!(
        command,
        "native-smoke"
            | "native-smoke-no-audio"
            | "native-profile"
            | "headless-smoke"
            | "headless-smoke-no-audio"
            | "headless-profile"
    )
}

fn run_smoke_command(command: &str, frames: &str) -> Result<CliExit, String> {
    let frames = parse_frames(frames)?;
    match command {
        "native-smoke" => run_smoke(&platform(), frames, SmokeAudio::Native, false),
        "native-smoke-no-audio" => run_smoke(&platform(), frames, SmokeAudio::Disabled, false),
        "native-profile" => run_smoke(&platform(), frames, SmokeAudio::Native, true),
        "headless-smoke" => {
            let platform = HeadlessPlatform::new(frames)?;
            run_smoke(&platform, frames, SmokeAudio::Native, false)
        }
        "headless-smoke-no-audio" => {
            let platform = HeadlessPlatform::new(frames)?;
            run_smoke(&platform, frames, SmokeAudio::Disabled, false)
        }
        "headless-profile" => {
            let platform = HeadlessPlatform::new(frames)?;
            run_smoke(&platform, frames, SmokeAudio::Disabled, true)
        }
        _ => Err(format!(
            "неизвестная команда или неверные аргументы\n\n{}",
            help_text()
        )),
    }
    .map(|()| CliExit::Success)
}

fn run_lint_command(command: &str, rest: &[String]) -> Result<CliExit, String> {
    match (command, rest) {
        ("validate-scene", [path]) => run_validate_scene(path, false),
        ("validate-scene", [path, flag]) if flag == "--json" => run_validate_scene(path, true),
        ("lint-native", [path]) => run_lint_native(path, false),
        ("lint-native", [path, flag]) if flag == "--json" => run_lint_native(path, true),
        ("inspect-native", [path]) => run_inspect_native(path, false),
        ("inspect-native", [path, flag]) if flag == "--json" => run_inspect_native(path, true),
        ("inspect-scene", [path]) => run_inspect_scene(path, false),
        ("inspect-scene", [path, flag]) if flag == "--json" => run_inspect_scene(path, true),
        _ => Err(format!(
            "неизвестная команда или неверные аргументы\n\n{}",
            help_text()
        )),
    }
}

fn run_validate_scene(path: &str, as_json: bool) -> Result<CliExit, String> {
    let report = asset_lint::lint_scene_file(Path::new(path))
        .map_err(|error| format!("не удалось проверить сцену {path}: {error}"))?;
    emit_lint_report(&report, as_json)?;
    Ok(if report.ok {
        CliExit::Success
    } else {
        CliExit::LintErrors
    })
}

fn run_lint_native(path: &str, as_json: bool) -> Result<CliExit, String> {
    let report = asset_lint::lint_native_file(Path::new(path))
        .map_err(|error| format!("не удалось проверить native-ассет {path}: {error}"))?;
    emit_lint_report(&report, as_json)?;
    Ok(if report.ok {
        CliExit::Success
    } else {
        CliExit::LintErrors
    })
}

fn emit_lint_report(report: &asset_lint::Report, as_json: bool) -> Result<(), String> {
    if as_json {
        let text = report
            .to_json_string()
            .map_err(|error| format!("не удалось сформировать JSON-отчёт проверки: {error}"))?;
        println!("{text}");
    } else {
        println!("{}", report.human_summary());
    }
    Ok(())
}

fn run_inspect_native(path: &str, as_json: bool) -> Result<CliExit, String> {
    let report = asset_lint::inspect_native_file(Path::new(path))
        .map_err(|error| format!("не удалось проинспектировать native-ассет {path}: {error}"))?;
    emit_inspect_report(&report, as_json)?;
    Ok(if report.ok {
        CliExit::Success
    } else {
        CliExit::LintErrors
    })
}

fn run_inspect_scene(path: &str, as_json: bool) -> Result<CliExit, String> {
    let report = asset_lint::inspect_scene_file(Path::new(path))
        .map_err(|error| format!("не удалось проинспектировать сцену {path}: {error}"))?;
    emit_inspect_report(&report, as_json)?;
    Ok(if report.ok {
        CliExit::Success
    } else {
        CliExit::LintErrors
    })
}

fn emit_inspect_report(report: &asset_lint::InspectReport, as_json: bool) -> Result<(), String> {
    if as_json {
        let text = report
            .to_json_string()
            .map_err(|error| format!("не удалось сформировать JSON-отчёт инспекции: {error}"))?;
        println!("{text}");
    } else {
        println!("{}", report.human_summary());
    }
    Ok(())
}

fn run_import_texture(input: &str, output: &str) -> Result<(), String> {
    let texture = image::load_image(input)
        .map_err(|error| format!("не удалось импортировать текстуру {input}: {error}"))?;
    fs::write(output, texture.to_bytes())
        .map_err(|error| format!("не удалось записать текстуру {output}: {error}"))?;
    println!(
        "текстура импортирована: {}x{} -> {output}",
        texture.width, texture.height
    );
    Ok(())
}

fn run_import_mesh(input: &str, output: &str) -> Result<(), String> {
    let text = fs::read_to_string(input)
        .map_err(|error| format!("не удалось прочитать меш {input}: {error}"))?;
    let mesh = MeshAsset::from_obj(&text)
        .map_err(|error| format!("не удалось импортировать меш {input}: {error}"))?;
    let bytes = mesh
        .to_bytes()
        .map_err(|error| format!("не удалось закодировать меш: {error}"))?;
    fs::write(output, bytes)
        .map_err(|error| format!("не удалось записать меш {output}: {error}"))?;
    println!(
        "меш импортирован: {} вершин, {} индексов -> {output}",
        mesh.vertices.len(),
        mesh.indices.len()
    );
    Ok(())
}

fn run_import_fbx(input: &str, output: &str) -> Result<(), String> {
    let data =
        fs::read(input).map_err(|error| format!("не удалось прочитать FBX {input}: {error}"))?;
    let stem = Path::new(input)
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("fbx_asset");
    let asset_id: String = stem
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    let asset_id = if asset_id.is_empty() {
        "fbx_asset".to_owned()
    } else {
        asset_id
    };
    let asset = NativeAsset::from_fbx_bytes(
        &data,
        MeshImportOptions::identity(),
        asset_id,
        format!("Импорт FBX: {stem}"),
        LoopMode::Loop,
    )
    .map_err(|error| format!("не удалось импортировать FBX {input}: {error}"))?;
    let json = threetone::json::to_string(
        &asset
            .to_json_value()
            .map_err(|error| format!("не удалось сериализовать native-ассет: {error}"))?,
    )
    .map_err(|error| format!("не удалось сериализовать native-ассет: {error}"))?;
    let is_pack = Path::new(output)
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("3pak"));
    if is_pack {
        let mut writer = PackWriter::new();
        writer
            .add_blob("native.json", json.into_bytes())
            .map_err(|error| format!("не удалось добавить native-ассет в архив: {error}"))?;
        writer
            .write_to_file(output)
            .map_err(|error| format!("не удалось записать архив {output}: {error}"))?;
    } else {
        fs::write(output, json)
            .map_err(|error| format!("не удалось записать native-ассет {output}: {error}"))?;
    }
    println!(
        "FBX импортирован в native-ассет: анимаций — {}, -> {output}",
        asset.animations.len()
    );
    Ok(())
}

fn run_export_texture(input: &str, output: &str) -> Result<(), String> {
    let bytes = fs::read(input)
        .map_err(|error| format!("не удалось прочитать текстуру {input}: {error}"))?;
    let texture = threetone::assets::TextureAsset::from_bytes(&bytes)
        .map_err(|error| format!("не удалось декодировать текстуру {input}: {error}"))?;
    image::save_png(output, &texture)
        .map_err(|error| format!("не удалось записать PNG {output}: {error}"))?;
    println!(
        "текстура экспортирована: {}x{} -> {output}",
        texture.width, texture.height
    );
    Ok(())
}

fn run_render_audio(preset: &str, output: &str, duration: &str) -> Result<(), String> {
    let preset = AudioPreset::from_file(preset)
        .map_err(|error| format!("не удалось загрузить аудиопресет {preset}: {error}"))?;
    let seconds: f64 = duration
        .parse()
        .map_err(|error| format!("некорректная длительность «{duration}»: {error}"))?;
    let mut graph = preset
        .build()
        .map_err(|error| format!("не удалось собрать аудиопресет: {error}"))?;
    graph
        .render_to_wav(output, seconds)
        .map_err(|error| format!("не удалось отрендерить аудио {output}: {error}"))?;
    println!("аудио отрендерено: {seconds} с -> {output}");
    Ok(())
}

fn run_validate_audio_preset(path: &str) -> Result<(), String> {
    let preset = AudioPreset::from_file(path)
        .map_err(|error| format!("некорректный аудиопресет {path}: {error}"))?;
    let graph = preset
        .build()
        .map_err(|error| format!("не удалось собрать аудиопресет {path}: {error}"))?;
    println!(
        "аудиопресет корректен: {} стадий, {} Гц, {} каналов -> {} подготовленных стадий",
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
        .map_err(|error| format!("некорректное число кадров «{text}»: {error}"))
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
        .create_render_target("3Tone — smoke-проверка", 640, 480)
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
        return Err(format!("аудиоустройство сообщило об ошибке: {message}"));
    }

    let audio_status = if audio.is_some() {
        "со звуком"
    } else {
        "без звука"
    };
    println!(
        "smoke-проверка: представлено {frames} кадров на платформе {} ({audio_status})",
        platform.name()
    );
    if let Some(profiler) = profiler.as_ref() {
        let summary = profiler.summary();
        println!(
            "профиль: {} выборок, среднее {:.3} мс (ввод {:.3}, обновление {:.3}, отрисовка {:.3}, показ {:.3}), максимум {:.3} мс",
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
                "профиль звука: {} обратных вызовов, {} кадров, среднее {:.1} мкс, максимум {:.3} мс",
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
    let width_usize =
        usize::try_from(width).map_err(|_| "переполнение ширины при проверке рендера")?;
    let height_usize =
        usize::try_from(height).map_err(|_| "переполнение высоты при проверке рендера")?;
    let row_stride = width_usize
        .checked_mul(4)
        .ok_or("переполнение шага строки при проверке рендера")?;
    let center_x = width_usize / 2;
    let center_y = height_usize / 2;
    let center_index = center_y
        .checked_mul(row_stride)
        .and_then(|offset| offset.checked_add(center_x.checked_mul(4)?))
        .ok_or("переполнение смещения центра при проверке рендера")?;
    let center_end = center_index
        .checked_add(4)
        .ok_or("переполнение конца центра при проверке рендера")?;
    let center_slice = pixels
        .get(center_index..center_end)
        .ok_or("буфер чтения кадров слишком мал для проверки рендера")?;
    let corner_slice = pixels
        .get(0..4)
        .ok_or("буфер чтения кадров пуст при проверке рендера")?;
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
            "проверка рендера не пройдена: центр rgba={center:?}, угол rgba={corner:?}"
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
        .create_render_target("3Tone — проверка рендера", WIDTH, HEIGHT)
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
        "проверка рендера: {} основной центр=rgba({},{},{},{}) угол=rgba({},{},{},{}) закадровый центр=rgba({},{},{},{}) угол=rgba({},{},{},{})",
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

fn run_bake(config: &str, output: &str, report_path: Option<&str>) -> Result<(), String> {
    let report = threetone::baking::bake_pack_from_config(Path::new(config), Path::new(output))
        .map_err(|error| format!("ошибка bake: {error}"))?;
    let json = report
        .to_json_string()
        .map_err(|error| format!("ошибка формирования отчёта bake: {error}"))?;
    if let Some(path) = report_path {
        fs::write(path, &json)
            .map_err(|error| format!("не удалось записать отчёт bake {path}: {error}"))?;
    }
    println!(
        "Bake готов: {} записей, {} байт -> {}",
        report.entry_count, report.total_logical_bytes, report.output_pack
    );
    println!("{json}");
    Ok(())
}

fn run_pack(output: &str, entries: &[String]) -> Result<(), String> {
    let mut writer = PackWriter::new();
    for entry in entries {
        let (name, path) = entry
            .split_once('=')
            .ok_or_else(|| format!("элемент архива должен быть в формате имя=путь: {entry}"))?;
        let extension = Path::new(path)
            .extension()
            .and_then(|value| value.to_str())
            .map(str::to_ascii_lowercase);
        match extension.as_deref() {
            Some("png" | "bmp" | "tga") => {
                let texture = image::load_image(path).map_err(|error| {
                    format!("не удалось импортировать текстуру {path}: {error}")
                })?;
                writer
                    .add_texture(name, &texture)
                    .map_err(|error| format!("не удалось упаковать текстуру {name}: {error}"))?;
            }
            Some("obj") => {
                let text = fs::read_to_string(path)
                    .map_err(|error| format!("не удалось прочитать меш {path}: {error}"))?;
                let mesh = MeshAsset::from_obj(&text)
                    .map_err(|error| format!("не удалось импортировать меш {path}: {error}"))?;
                writer
                    .add_mesh(name, &mesh)
                    .map_err(|error| format!("не удалось упаковать меш {name}: {error}"))?;
            }
            _ => {
                let data = fs::read(path)
                    .map_err(|error| format!("не удалось прочитать данные {path}: {error}"))?;
                writer
                    .add_blob(name, data)
                    .map_err(|error| format!("не удалось упаковать данные {name}: {error}"))?;
            }
        }
    }
    let count = writer.len();
    let bytes = writer
        .build()
        .map_err(|error| format!("не удалось собрать архив: {error}"))?;
    fs::write(output, &bytes)
        .map_err(|error| format!("не удалось записать архив {output}: {error}"))?;
    println!(
        "упаковано записей: {count}, {} байт -> {output}",
        bytes.len()
    );
    Ok(())
}

fn run_inspect_pack(path: &str) -> Result<(), String> {
    let reader = PackReader::load_from_file(path)
        .map_err(|error| format!("не удалось прочитать архив {path}: {error}"))?;
    println!("архив: записей — {}", reader.len());
    for name in reader.names() {
        let kind = reader.kind(name).unwrap_or(PackKind::Blob);
        let size = reader.size(name).unwrap_or(0);
        println!("{name}\t{}\t{size}", kind_name(kind));
    }
    Ok(())
}

fn run_unpack(pack: &str, directory: &str) -> Result<(), String> {
    let reader = PackReader::load_from_file(pack)
        .map_err(|error| format!("не удалось прочитать архив {pack}: {error}"))?;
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
                .map_err(|error| format!("не удалось создать {}: {error}", parent.display()))?;
        }
        let bytes: Vec<u8> = match kind {
            PackKind::Blob => reader
                .read_blob(name)
                .map_err(|error| {
                    format!("не удалось прочитать запись «{name}» из архива: {error}")
                })?
                .to_vec(),
            PackKind::Texture => reader
                .read_texture(name)
                .map_err(|error| {
                    format!("не удалось прочитать запись «{name}» из архива: {error}")
                })?
                .to_bytes(),
            PackKind::Mesh => reader
                .read_mesh(name)
                .map_err(|error| {
                    format!("не удалось прочитать запись «{name}» из архива: {error}")
                })?
                .to_bytes()
                .map_err(|error| format!("не удалось закодировать меш «{name}»: {error}"))?,
        };
        fs::write(&destination, bytes)
            .map_err(|error| format!("не удалось записать {}: {error}", destination.display()))?;
        written += 1;
    }
    println!("распаковано записей: {written} -> {directory}");
    Ok(())
}

fn safe_relative_path(name: &str) -> Result<std::path::PathBuf, String> {
    use std::path::Component;
    let path = Path::new(name);
    if path.is_absolute() || name.is_empty() {
        return Err(format!("небезопасный путь записи архива: {name}"));
    }
    let mut safe = std::path::PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => safe.push(part),
            _ => return Err(format!("небезопасный путь записи архива: {name}")),
        }
    }
    if safe.as_os_str().is_empty() {
        return Err(format!("небезопасный путь записи архива: {name}"));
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
    let contents = fs::read_to_string(path)
        .map_err(|error| format!("не удалось прочитать {path}: {error}"))?;
    Graph::from_json(&contents).map_err(|error| format!("некорректный граф {path}: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contains_cyrillic(text: &str) -> bool {
        text.chars()
            .any(|ch| matches!(ch, 'А'..='Я' | 'а'..='я' | 'Ё' | 'ё'))
    }

    #[test]
    fn unknown_cli_command_returns_russian_usage_error() {
        let error = run(&["nonsense".to_string()]).unwrap_err();
        assert!(error.contains("неизвестная команда"));
        assert!(error.contains("Использование:"));
        assert!(error.contains("--help"));
        assert!(error.contains(&help_text()));
        assert!(contains_cyrillic(&error));
    }

    #[test]
    fn help_flag_prints_russian_help_for_all_commands() {
        assert!(run(&["--help".to_string()]).is_ok());
        assert!(run(&["-h".to_string()]).is_ok());
        let help = help_text();
        assert!(help.contains("Использование: threetone <команда>"));
        assert!(help.contains("Команды:"));
        assert!(contains_cyrillic(&help));
        for command in [
            "--help",
            "-h",
            "--version",
            "validate-graph",
            "validate-scene",
            "lint-native",
            "inspect-native",
            "inspect-scene",
            "run-graph",
            "native-smoke",
            "native-smoke-no-audio",
            "native-profile",
            "headless-smoke",
            "headless-smoke-no-audio",
            "headless-profile",
            "native-render-check",
            "import-texture",
            "export-texture",
            "import-mesh",
            "import-fbx",
            "pack",
            "inspect-pack",
            "unpack",
            "render-audio",
            "validate-audio-preset",
        ] {
            assert!(help.contains(command), "help missing command {command}");
        }
    }

    #[test]
    fn cli_argument_and_file_errors_are_russian() {
        let frames = parse_frames("abc").unwrap_err();
        assert!(frames.contains("некорректное число кадров"));
        assert!(frames.contains("abc"));
        assert!(contains_cyrillic(&frames));

        let missing = temp_path("missing.json");
        let error = run(&["validate-graph".to_string(), missing]).unwrap_err();
        assert!(error.contains("не удалось прочитать"));
        assert!(contains_cyrillic(&error));

        let error = safe_relative_path("../evil").unwrap_err();
        assert!(error.contains("небезопасный путь записи архива"));
        assert!(contains_cyrillic(&error));

        let error = run(&[
            "render-audio".to_string(),
            temp_path("p.json"),
            temp_path("o.wav"),
            "bad".to_string(),
        ])
        .unwrap_err();
        assert!(contains_cyrillic(&error));
        assert!(error.contains("аудиопресет"));
    }

    #[test]
    fn version_flag_is_stable() {
        assert!(run(&["--version".to_string()]).is_ok());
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

    #[test]
    fn bakes_config_to_pack_with_report_and_validates_errors() {
        let tga_path = temp_path("bake.tga");
        let obj_path = temp_path("bake.obj");
        let native_path = temp_path("bake.3nasset");
        let graph_path = temp_path("bake.graph.json");
        let config_path = temp_path("bake.config.json");
        let pack_path = temp_path("bake.out.3pak");
        let report_path = temp_path("bake.report.json");
        fs::write(&tga_path, tiny_tga()).unwrap();
        fs::write(&obj_path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();

        let mesh = MeshAsset::from_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        let native =
            threetone::native_asset::NativeAsset::from_mesh(&mesh, "demo", "Demo").unwrap();
        let native_json = threetone::json::to_string(&native.to_json_value().unwrap()).unwrap();
        fs::write(&native_path, native_json).unwrap();

        let mut graph = Graph::new();
        let _ = graph
            .add_node(threetone::Node::new(
                "ProceduralTexture",
                vec![],
                vec!["texture".into()],
            ))
            .unwrap();
        let graph_json = graph.to_json().unwrap();
        fs::write(&graph_path, graph_json).unwrap();
        let config = format!(
            "{{\n  \"version\": 1,\n  \"entries\": [\n    {{\"name\": \"tex/one\", \"kind\": \"texture\", \"source\": \"{}\"}},\n    {{\"name\": \"mesh/tri\", \"kind\": \"mesh\", \"source\": \"{}\"}},\n    {{\"name\": \"native/demo\", \"kind\": \"native\", \"source\": \"{}\"}},\n    {{\"name\": \"graph/main\", \"kind\": \"graph\", \"source\": \"{}\"}}\n  ]\n}}\n",
            tga_path.replace('\\', "/"),
            obj_path.replace('\\', "/"),
            native_path.replace('\\', "/"),
            graph_path.replace('\\', "/")
        );
        fs::write(&config_path, config).unwrap();

        assert!(run(&[
            "bake".into(),
            config_path.clone(),
            pack_path.clone(),
            "--report".into(),
            report_path.clone(),
        ])
        .is_ok());

        let report_text = fs::read_to_string(&report_path).unwrap();
        assert!(report_text.contains("\"entry_count\": 4"));
        assert!(report_text.contains("\"name\": \"graph/main\""));
        let reader = PackReader::load_from_file(&pack_path).unwrap();
        assert_eq!(reader.len(), 4);
        assert_eq!(reader.kind("tex/one"), Some(PackKind::Texture));
        assert_eq!(reader.kind("mesh/tri"), Some(PackKind::Mesh));
        assert_eq!(reader.kind("native/demo"), Some(PackKind::Blob));
        assert_eq!(reader.kind("graph/main"), Some(PackKind::Blob));

        // Determinism: same config produces identical pack bytes.
        let bytes1 = fs::read(&pack_path).unwrap();
        assert!(run(&["bake".into(), config_path.clone(), pack_path.clone()]).is_ok());
        let bytes2 = fs::read(&pack_path).unwrap();
        assert_eq!(bytes1, bytes2);

        // Failure: missing source.
        let bad_config = temp_path("bake.bad.json");
        fs::write(
            &bad_config,
            "{\n  \"version\": 1,\n  \"entries\": [{\"name\":\"x\", \"kind\":\"blob\", \"source\":\"nope.bin\"}]\n}\n",
        )
        .unwrap();
        let err = run(&["bake".into(), bad_config.clone(), pack_path.clone()]).unwrap_err();
        assert!(err.contains("bake") || err.contains("не найден") || err.contains("исход"));

        // Failure: invalid config (duplicate names).
        let dup_config = temp_path("bake.dup.json");
        fs::write(
            &dup_config,
            format!(
                "{{\"version\":1,\"entries\":[{{\"name\":\"a\",\"kind\":\"mesh\",\"source\":\"{}\"}},{{\"name\":\"a\",\"kind\":\"mesh\",\"source\":\"{}\"}}]}}",
                obj_path.replace('\\', "/"),
                obj_path.replace('\\', "/")
            ),
        )
        .unwrap();
        assert!(run(&["bake".into(), dup_config.clone(), pack_path.clone()]).is_err());

        let _ = fs::remove_file(&tga_path);
        let _ = fs::remove_file(&obj_path);
        let _ = fs::remove_file(&native_path);
        let _ = fs::remove_file(&graph_path);
        let _ = fs::remove_file(&config_path);
        let _ = fs::remove_file(&report_path);
        let _ = fs::remove_file(&bad_config);
        let _ = fs::remove_file(&dup_config);
        let _ = fs::remove_file(&pack_path);
    }

    #[test]
    fn validates_scene_and_lints_native_through_cli_with_exit_codes() {
        let scene_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples")
            .join("editor")
            .join("locations")
            .join("dvor_u_prohoda.native.json");
        let scene = scene_path.to_string_lossy().into_owned();
        let ok_run = run(&["validate-scene".into(), scene.clone()]);
        assert_eq!(exit_code_for(&ok_run), 0);
        assert_eq!(ok_run.unwrap(), CliExit::Success);
        assert_eq!(
            run(&["validate-scene".into(), scene.clone(), "--json".into()]).unwrap(),
            CliExit::Success
        );

        let bad_scene = temp_path("bad-scene.json");
        fs::write(&bad_scene, "{ \"format\": ").unwrap();
        let lint_run = run(&["validate-scene".into(), bad_scene.clone()]);
        assert_eq!(exit_code_for(&lint_run), 1);
        assert_eq!(lint_run.unwrap(), CliExit::LintErrors);
        assert_eq!(
            run(&["validate-scene".into(), bad_scene.clone(), "--json".into()]).unwrap(),
            CliExit::LintErrors
        );
        let missing_scene = temp_path("missing-scene.json");
        let missing_run = run(&["validate-scene".into(), missing_scene]);
        assert_eq!(exit_code_for(&missing_run), 2);
        let error = missing_run.unwrap_err();
        assert!(error.contains("не удалось проверить сцену"));
        assert!(contains_cyrillic(&error));
        assert!(run(&["validate-scene".into(), bad_scene.clone(), "--bogus".into()]).is_err());
        let usage_run = run(&["validate-scene".into()]);
        assert_eq!(exit_code_for(&usage_run), 2);
        let usage = usage_run.unwrap_err();
        assert!(usage.contains("неизвестная команда"));
        assert!(contains_cyrillic(&usage));

        let mesh = MeshAsset::from_obj(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n",
        )
        .unwrap();
        let asset = NativeAsset::from_mesh(&mesh, "demo", "Demo").unwrap();
        let native_path = temp_path("native.json");
        fs::write(&native_path, asset.to_json_str().unwrap()).unwrap();
        assert_eq!(
            run(&["lint-native".into(), native_path.clone()]).unwrap(),
            CliExit::Success
        );
        assert_eq!(
            run(&["lint-native".into(), native_path.clone(), "--json".into()]).unwrap(),
            CliExit::Success
        );

        let bad_native = temp_path("bad-native.json");
        fs::write(&bad_native, "{}").unwrap();
        assert_eq!(
            run(&["lint-native".into(), bad_native.clone()]).unwrap(),
            CliExit::LintErrors
        );
        assert_eq!(
            run(&["lint-native".into(), bad_native.clone(), "--json".into()]).unwrap(),
            CliExit::LintErrors
        );
        let missing_native = temp_path("missing-native.json");
        let error = run(&["lint-native".into(), missing_native]).unwrap_err();
        assert!(error.contains("не удалось проверить native-ассет"));
        assert!(contains_cyrillic(&error));

        let _ = fs::remove_file(&bad_scene);
        let _ = fs::remove_file(&native_path);
        let _ = fs::remove_file(&bad_native);
    }

    #[test]
    fn help_documents_lint_exit_codes() {
        let help = help_text();
        assert!(help.contains("Коды выхода: 0 — успех; 1 — найдены ошибки валидации/линта; 2 — ошибка использования или ввода-вывода."));
        assert!(help.contains("validate-scene <file.native.json> [--json]"));
        assert!(help.contains("lint-native <asset.json> [--json]"));
        assert!(help.contains("inspect-native <asset.json> [--json]"));
        assert!(help.contains("inspect-scene <scene.native.json> [--json]"));
    }

    #[test]
    fn inspect_commands_report_summaries_errors_and_usage_codes() {
        let mesh = MeshAsset::from_obj(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n",
        )
        .unwrap();
        let asset = NativeAsset::from_mesh(&mesh, "demo", "Demo").unwrap();
        let native_path = temp_path("inspect-native.json");
        fs::write(&native_path, asset.to_json_str().unwrap()).unwrap();

        let ok = run(&["inspect-native".into(), native_path.clone()]);
        assert_eq!(exit_code_for(&ok), 0);
        assert_eq!(ok.unwrap(), CliExit::Success);
        let ok_json = run(&[
            "inspect-native".into(),
            native_path.clone(),
            "--json".into(),
        ]);
        assert_eq!(exit_code_for(&ok_json), 0);

        let first_json = asset_lint::inspect_native_file(Path::new(&native_path))
            .unwrap()
            .to_json_string()
            .unwrap();
        let second_json = asset_lint::inspect_native_file(Path::new(&native_path))
            .unwrap()
            .to_json_string()
            .unwrap();
        assert_eq!(first_json, second_json);
        assert!(first_json.contains("\"schema\":\"native_asset\""));
        assert!(first_json.contains("\"vertices\":3"));

        let bad_native = temp_path("inspect-bad-native.json");
        fs::write(&bad_native, "{}").unwrap();
        let invalid = run(&["inspect-native".into(), bad_native.clone()]);
        assert_eq!(exit_code_for(&invalid), 1);
        assert_eq!(invalid.unwrap(), CliExit::LintErrors);
        let invalid_json = run(&["inspect-native".into(), bad_native.clone(), "--json".into()]);
        assert_eq!(exit_code_for(&invalid_json), 1);

        let missing_native = temp_path("inspect-missing-native.json");
        let missing = run(&["inspect-native".into(), missing_native]);
        assert_eq!(exit_code_for(&missing), 2);
        let error = missing.unwrap_err();
        assert!(error.contains("не удалось проинспектировать native-ассет"));
        assert!(contains_cyrillic(&error));

        let scene_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples")
            .join("editor")
            .join("locations")
            .join("dvor_u_prohoda.native.json");
        let scene = scene_path.to_string_lossy().into_owned();
        let scene_ok = run(&["inspect-scene".into(), scene.clone()]);
        assert_eq!(exit_code_for(&scene_ok), 0);
        assert_eq!(scene_ok.unwrap(), CliExit::Success);
        let scene_json = run(&["inspect-scene".into(), scene.clone(), "--json".into()]);
        assert_eq!(exit_code_for(&scene_json), 0);
        let scene_first = asset_lint::inspect_scene_file(&scene_path)
            .unwrap()
            .to_json_string()
            .unwrap();
        let scene_second = asset_lint::inspect_scene_file(&scene_path)
            .unwrap()
            .to_json_string()
            .unwrap();
        assert_eq!(scene_first, scene_second);
        assert!(scene_first.contains("\"schema\":\"3tone.native_scene\""));
        assert!(scene_first.contains("\"objects\":102"));

        let bad_scene = temp_path("inspect-bad-scene.json");
        fs::write(&bad_scene, "{ \"format\": ").unwrap();
        let invalid_scene = run(&["inspect-scene".into(), bad_scene.clone()]);
        assert_eq!(exit_code_for(&invalid_scene), 1);
        let missing_scene = temp_path("inspect-missing-scene.json");
        let missing_scene_run = run(&["inspect-scene".into(), missing_scene]);
        assert_eq!(exit_code_for(&missing_scene_run), 2);
        let error = missing_scene_run.unwrap_err();
        assert!(error.contains("не удалось проинспектировать сцену"));
        assert!(contains_cyrillic(&error));

        for args in [
            vec!["inspect-native".to_string()],
            vec!["inspect-scene".to_string()],
            vec![
                "inspect-native".to_string(),
                native_path.clone(),
                "--bogus".to_string(),
            ],
            vec![
                "inspect-scene".to_string(),
                scene.clone(),
                "--bogus".to_string(),
            ],
        ] {
            let usage = run(&args);
            assert_eq!(exit_code_for(&usage), 2);
            let error = usage.unwrap_err();
            assert!(error.contains("неизвестная команда"));
            assert!(contains_cyrillic(&error));
        }

        let _ = fs::remove_file(&native_path);
        let _ = fs::remove_file(&bad_native);
        let _ = fs::remove_file(&bad_scene);
    }
}
