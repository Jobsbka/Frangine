#![warn(clippy::all, clippy::pedantic)]
#![warn(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use threetone::animation::LoopMode;
use threetone::asset_lint;
use threetone::assets::MeshAsset;
use threetone::audio::AudioSpec;
use threetone::audio_graph::AudioPreset;
use threetone::audio_nodes::SineOscillator;
use threetone::ga_backend::{
    lower_ga_ops, ogon_to_module, BackendLocale, CpuRuntime, ExecutionResult, GaRuntime, GaType,
    GpuRuntime, Inst, LowerError, Module, RuntimeError, Signature,
};
use threetone::game::GameApplication;
use threetone::headless::HeadlessPlatform;
use threetone::image;
use threetone::mesh_import::MeshImportOptions;
use threetone::native::{with_context_renderer, NativeHost, SceneApp};
use threetone::native_asset::NativeAsset;
use threetone::native_scene::NativeScene;
use threetone::ogon::OgonDocument;
use threetone::ogon_graph;
use threetone::pack::{cook_project, PackKind, PackReader, PackWriter};
use threetone::platform::{platform, Platform};
use threetone::profile::FrameProfiler;
use threetone::render::{DrawCommand, Renderer};
use threetone::replay::{ReplayError, ReplayRecording, MAX_REPLAY_SOURCE_BYTES};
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
  validate-graph <file.ogon>                     проверить граф узлов (только OGON; JSON — через convert-graph)
  validate-scene <file.native.ogon> [--json]     проверить native-сцену (только OGON; отчёт в stdout; JSON — через convert-scene)
  lint-native <asset.json> [--json]              проверить native-ассет (mesh/skeleton/skin/animation)
  inspect-native <asset.json> [--json]           сводка native-ассета (меши/скелет/skin/анимации/материалы)
  inspect-scene <scene.native.ogon> [--json]     сводка native-сцены (только OGON; JSON — через convert-scene)
  inspect-ogon <file.ogon>                       сводка OGON-документа (версия/метаданные/узлы/рёбра/типы/теги)
  inspect-ga <module.ogon>                       сводка GA-модуля OGON IR (функции/типы/маски/инструкции)
  run-ga <module.ogon> [--entry <???>] [--backend auto|cpu|nvptx|amdgpu] [--gpu] [?????...]
                          ????????? GA-?????? OGON IR. --backend: auto (GPU ??? ????????? CUDA, ????? CPU), cpu, nvptx (???????? GPU/CUDA), amdgpu (??????? ?????????????). --gpu = nvptx; ?????????????? --gpu+--backend -> ??????
  replay-inspect <file.ogon>                     сводка записи реплея (кадры/события/длительность/хеш/окно/валидация)
  replay-verify <file.ogon>                      проверить запись реплея (OGON/лимиты/воспроизведение/хеш)
  convert-graph <in.graph.json|in.graph.ogon> <out.graph.ogon|out.graph.json>
                          детерминированная конвертация графа JSON↔OGON (явный внешний конвертер)
  convert-scene <in.native.json|in.native.ogon> <out.native.ogon|out.native.json>
                          детерминированная конвертация native-сцены JSON↔OGON (явный внешний конвертер)
  run-graph <file.ogon>                          выполнить граф узлов (только OGON; JSON — через convert-graph)
  native-smoke <frames>                          запустить окно и звук на заданном числе кадров
  native-smoke-no-audio <frames>                 то же без звука
  native-profile <frames>                        запустить и вывести профиль кадров
  headless-smoke <frames>                        headless-запуск со звуком
  headless-smoke-no-audio <frames>               headless-запуск без звука
  headless-profile <frames>                      headless-запуск с профилем кадров
  native-render-check                            проверить рендер в окне и закадровом буфере
  pbr-render-check                               проверить PBR и skinned PBR на реальном GL
  import-texture <image> <out.3tex>              импортировать PNG/BMP/TGA в .3tex
  export-texture <in.3tex> <out.png>             экспортировать .3tex в PNG
  import-mesh <mesh.obj> <out.3msh>              импортировать OBJ в .3msh
  import-fbx <model.fbx> <out.native.json|.3pak> импортировать FBX в native-ассет (офлайн)
  pack <out.3pak> [name=path ...]                упаковать ассеты в .3pak
  cook <project_dir> <out.3pak>                  собрать проект (project.ogon, assets/, scenes/, scripts/) в .3pak
  inspect-pack <pack.3pak>                       показать содержимое .3pak
  unpack <pack.3pak> <dir>                       распаковать .3pak в каталог
  bake <config.json> <output.3pak> [--report <report.json>]
                          детерминированная упаковка native/OBJ/texture/graph/blob в 3PAK + JSON-отчёт
  render-audio <preset.json> <out.wav> <seconds> отрендерить аудиопресет в WAV
  validate-audio-preset <preset.json>            проверить аудиопресет

JSON для graph/scene принимается только командами convert-graph/convert-scene.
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
        [command, path] if command == "inspect-ogon" => run_inspect_ogon(path),
        [command, path] if command == "inspect-ga" => run_inspect_ga(path),
        [command, rest @ ..] if command == "run-ga" => run_run_ga(rest),
        [command, path] if command == "replay-inspect" => run_replay_inspect(path),
        [command, path] if command == "replay-verify" => run_replay_verify(path),
        [command, input, output] if command == "convert-graph" => {
            run_convert_graph(input, output)?;
            Ok(CliExit::Success)
        }
        [command, input, output] if command == "convert-scene" => {
            run_convert_scene(input, output)?;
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
        [command] if command == "pbr-render-check" => {
            run_pbr_render_check(&platform()).map(|()| CliExit::Success)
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
        [command, project_dir, output] if command == "cook" => {
            run_cook(project_dir, output).map(|()| CliExit::Success)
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
    let contents =
        read_text(path).map_err(|error| format!("не удалось проверить сцену {path}: {error}"))?;
    if is_json_scene_input(path, &contents) {
        return Err(reject_json_scene_input(path, "проверить сцену"));
    }
    let header = trimmed_header(&contents);
    let has_ogon_ext = scene_format_from_extension(path) == Some(SceneFormat::Ogon);
    if !header.starts_with("#!ogon") && !has_ogon_ext {
        return Err(format!(
            "не удалось определить формат сцены {path}: ожидается OGON-сцена (.ogon или заголовок #!ogon). JSON-сцены конвертируются командой: convert-scene \"{path}\" \"<output.native.ogon>\""
        ));
    }
    let scene = NativeScene::from_ogon_str(&contents).map_err(|error| {
        format!("не удалось проверить сцену {path}: некорректный OGON: {error}")
    })?;
    let json = scene.to_json_string().map_err(|error| {
        format!("не удалось проверить сцену {path}: сериализация OGON-сцены: {error}")
    })?;
    let report = asset_lint::lint_scene_text(path, &json);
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
    let contents = read_text(path)
        .map_err(|error| format!("не удалось проинспектировать сцену {path}: {error}"))?;
    if is_json_scene_input(path, &contents) {
        return Err(reject_json_scene_input(path, "проинспектировать сцену"));
    }
    let header = trimmed_header(&contents);
    let has_ogon_ext = scene_format_from_extension(path) == Some(SceneFormat::Ogon);
    if !header.starts_with("#!ogon") && !has_ogon_ext {
        return Err(format!(
            "не удалось определить формат сцены {path}: ожидается OGON-сцена (.ogon или заголовок #!ogon). JSON-сцены конвертируются командой: convert-scene \"{path}\" \"<output.native.ogon>\""
        ));
    }
    let scene = NativeScene::from_ogon_str(&contents).map_err(|error| {
        format!("не удалось проинспектировать сцену {path}: некорректный OGON: {error}")
    })?;
    let json = scene.to_json_string().map_err(|error| {
        format!("не удалось проинспектировать сцену {path}: сериализация OGON-сцены: {error}")
    })?;
    let report = asset_lint::inspect_scene_text(path, &json);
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
fn build_pbr_check_mesh() -> Result<threetone::assets::MeshAsset, String> {
    use threetone::assets::Vertex3;
    threetone::assets::MeshAsset::new(
        vec![
            Vertex3::new([-0.7, -0.7, 0.0], [0.0, 0.0]),
            Vertex3::new([0.7, -0.7, 0.0], [1.0, 0.0]),
            Vertex3::new([0.0, 0.7, 0.0], [0.5, 1.0]),
        ],
        vec![0, 1, 2],
    )
    .map_err(|e| e.to_string())?
    .with_normals(vec![[0.0, 0.0, 1.0]; 3])
    .map_err(|e| e.to_string())
}

fn build_pbr_check_materials(
) -> Result<(threetone::render::Material, threetone::render::Material), String> {
    use threetone::material::PbrMaterialParams;
    use threetone::render::Material;
    let material = Material::pbr(PbrMaterialParams {
        base_color: [1.0, 1.0, 1.0, 1.0],
        metallic: 0.1,
        roughness: 0.45,
        emissive: [0.0, 0.75, 0.2],
        normal_scale: None,
        occlusion_strength: None,
    })?;
    let skinned = Material::pbr(PbrMaterialParams {
        base_color: [0.9, 0.9, 1.0, 1.0],
        metallic: 0.0,
        roughness: 0.6,
        emissive: [0.7, 0.15, 0.0],
        normal_scale: None,
        occlusion_strength: None,
    })?;
    Ok((material, skinned))
}

fn check_pbr_pixels(
    pixels: &[u8],
    width: u32,
    height: u32,
    label: &str,
) -> Result<[u8; 4], String> {
    let center_x = width / 2;
    let center_y = height / 2;
    let center_index = ((center_y * width + center_x) * 4) as usize;
    let center_slice = pixels
        .get(center_index..center_index + 4)
        .ok_or_else(|| format!("{label}: буфер пикселей слишком мал"))?;
    let center = [
        center_slice[0],
        center_slice[1],
        center_slice[2],
        center_slice[3],
    ];
    // Background is cleared to near-black; a rendered PBR surface must be visibly non-black.
    let center_max = center[0].max(center[1]).max(center[2]);
    if center_max < 24 {
        return Err(format!(
            "{label}: ожидается видимый PBR-пиксель, но центр слишком тёмный: rgba={center:?}"
        ));
    }
    Ok(center)
}

/// Real GL PBR check: compiles/links PBR and skinned-PBR programs, renders a small mesh,
/// and verifies pixels are not background. Returns a clear error when GL is unavailable.
fn run_pbr_render_check<P: Platform>(platform: &P) -> Result<(), String> {
    use threetone::ga::Motor;
    use threetone::render::{identity, DrawCommand};
    use threetone::skinning::SkinWeights;

    const WIDTH: u32 = 128;
    const HEIGHT: u32 = 128;
    let (mut window, mut graphics) = platform
        .create_render_target("3Tone - проверка PBR", WIDTH, HEIGHT)
        .map_err(|error| error.to_string())?;
    window.poll_events().map_err(|error| error.to_string())?;

    let mesh_data = build_pbr_check_mesh()?;
    let (material_data, skinned_material_data) = build_pbr_check_materials()?;
    let mut resources = ResourceArena::new();
    let mesh = resources.insert(()).map_err(|error| error.to_string())?;
    let material = resources.insert(()).map_err(|error| error.to_string())?;
    let skinned_mesh = resources.insert(()).map_err(|error| error.to_string())?;
    let skinned_material = resources.insert(()).map_err(|error| error.to_string())?;
    let palette = resources.insert(()).map_err(|error| error.to_string())?;

    graphics.begin_frame([WIDTH, HEIGHT])?;
    with_context_renderer(&mut *graphics, false, |renderer| {
        renderer.upload_mesh(mesh, &mesh_data)?;
        renderer.upload_material(material, &material_data)?;
        renderer.submit(&[
            DrawCommand::SetViewport {
                x: 0,
                y: 0,
                width: WIDTH,
                height: HEIGHT,
            },
            DrawCommand::SetCamera {
                view: identity(),
                projection: identity(),
            },
            DrawCommand::Clear {
                color: [0.0, 0.0, 0.0, 1.0],
                depth: 1.0,
            },
            DrawCommand::DrawIndexed {
                mesh,
                material,
                model: identity(),
                index_count: 3,
            },
        ])
    })?;
    let non_skinned_pixels = graphics.read_pixels(WIDTH, HEIGHT)?;
    let non_skinned_center = check_pbr_pixels(&non_skinned_pixels, WIDTH, HEIGHT, "PBR")?;

    with_context_renderer(&mut *graphics, false, |renderer| {
        let skinned_weights = vec![SkinWeights::rigid(0); 3];
        renderer.upload_skinned_mesh(skinned_mesh, &mesh_data, &skinned_weights)?;
        renderer.upload_skinned_palette(palette, &[Motor::identity()])?;
        renderer.upload_material(skinned_material, &skinned_material_data)?;
        renderer.submit(&[
            DrawCommand::SetViewport {
                x: 0,
                y: 0,
                width: WIDTH,
                height: HEIGHT,
            },
            DrawCommand::SetCamera {
                view: identity(),
                projection: identity(),
            },
            DrawCommand::Clear {
                color: [0.0, 0.0, 0.0, 1.0],
                depth: 1.0,
            },
            DrawCommand::DrawSkinned {
                mesh: skinned_mesh,
                material: skinned_material,
                model: identity(),
                index_count: 3,
                palette,
            },
        ])
    })?;
    let skinned_pixels = graphics.read_pixels(WIDTH, HEIGHT)?;
    let skinned_center = check_pbr_pixels(&skinned_pixels, WIDTH, HEIGHT, "skinned PBR")?;
    graphics.end_frame()?;
    graphics.release_all()?;
    println!(
        "PBR-проверка: {} PBR центр=rgba({},{},{},{}) skinned PBR центр=rgba({},{},{},{})",
        platform.name(),
        non_skinned_center[0],
        non_skinned_center[1],
        non_skinned_center[2],
        non_skinned_center[3],
        skinned_center[0],
        skinned_center[1],
        skinned_center[2],
        skinned_center[3]
    );
    Ok(())
}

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

fn run_cook(project_dir: &str, output: &str) -> Result<(), String> {
    let report = cook_project(Path::new(project_dir), Path::new(output))
        .map_err(|error| format!("ошибка cook: {error}"))?;
    println!(
        "Cook готов: файлов — {}, записей — {}, {} байт (пак {} байт) -> {}",
        report.files.len(),
        report.entries,
        report.bytes,
        report.pack_bytes,
        output
    );
    println!(
        "манифест: {} (fnv1a64 {})",
        report.manifest_name,
        report.manifest_hash_hex()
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GraphFormat {
    Json,
    Ogon,
}

fn trimmed_header(contents: &str) -> &str {
    let text = contents.strip_prefix('\u{feff}').unwrap_or(contents);
    text.trim_start()
}

fn graph_format_from_extension(path: &str) -> Option<GraphFormat> {
    let extension = Path::new(path).extension().and_then(|value| value.to_str());
    match extension {
        Some(ext) if ext.eq_ignore_ascii_case("json") => Some(GraphFormat::Json),
        Some(ext) if ext.eq_ignore_ascii_case("ogon") => Some(GraphFormat::Ogon),
        _ => None,
    }
}

fn detect_graph_format(path: &str, contents: &str) -> Result<GraphFormat, String> {
    let header = trimmed_header(contents);
    let ogon_header = header.starts_with("#!ogon");
    let json_content = header.starts_with('{') || header.starts_with('[');
    match graph_format_from_extension(path) {
        Some(GraphFormat::Json) => {
            if ogon_header {
                return Err(format!(
                    "формат графа {path} не соответствует расширению: файл .json содержит заголовок #!ogon"
                ));
            }
            Ok(GraphFormat::Json)
        }
        Some(GraphFormat::Ogon) => {
            if json_content {
                return Err(format!(
                    "формат графа {path} не соответствует расширению: файл .ogon содержит JSON"
                ));
            }
            Ok(GraphFormat::Ogon)
        }
        None => {
            if ogon_header {
                Ok(GraphFormat::Ogon)
            } else if json_content {
                Ok(GraphFormat::Json)
            } else {
                Err(format!(
                    "не удалось определить формат графа {path}: ожидалось расширение .json/.ogon или заголовок #!ogon"
                ))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SceneFormat {
    Json,
    Ogon,
}

fn scene_format_from_extension(path: &str) -> Option<SceneFormat> {
    let extension = Path::new(path).extension().and_then(|value| value.to_str());
    match extension {
        Some(ext) if ext.eq_ignore_ascii_case("json") => Some(SceneFormat::Json),
        Some(ext) if ext.eq_ignore_ascii_case("ogon") => Some(SceneFormat::Ogon),
        _ => None,
    }
}

fn detect_scene_format(path: &str, contents: &str) -> Result<SceneFormat, String> {
    let header = trimmed_header(contents);
    let ogon_header = header.starts_with("#!ogon");
    let json_content = header.starts_with('{') || header.starts_with('[');
    match scene_format_from_extension(path) {
        Some(SceneFormat::Json) => {
            if ogon_header {
                return Err(format!(
                    "формат сцены {path} не соответствует расширению: файл .json содержит заголовок #!ogon"
                ));
            }
            Ok(SceneFormat::Json)
        }
        Some(SceneFormat::Ogon) => {
            if json_content {
                return Err(format!(
                    "формат сцены {path} не соответствует расширению: файл .ogon содержит JSON"
                ));
            }
            Ok(SceneFormat::Ogon)
        }
        None => {
            if ogon_header {
                Ok(SceneFormat::Ogon)
            } else if json_content {
                Ok(SceneFormat::Json)
            } else {
                Err(format!(
                    "не удалось определить формат сцены {path}: ожидалось расширение .json/.ogon или заголовок #!ogon"
                ))
            }
        }
    }
}

fn read_text(path: &str) -> Result<String, String> {
    fs::read_to_string(path).map_err(|error| format!("не удалось прочитать {path}: {error}"))
}

fn is_json_graph_input(path: &str, contents: &str) -> bool {
    let header = trimmed_header(contents);
    let ogon_header = header.starts_with("#!ogon");
    let json_content = header.starts_with('{') || header.starts_with('[');
    match graph_format_from_extension(path) {
        Some(GraphFormat::Json) => true,
        Some(GraphFormat::Ogon) => json_content,
        None => !ogon_header && json_content,
    }
}

fn is_json_scene_input(path: &str, contents: &str) -> bool {
    let header = trimmed_header(contents);
    let ogon_header = header.starts_with("#!ogon");
    let json_content = header.starts_with('{') || header.starts_with('[');
    match scene_format_from_extension(path) {
        Some(SceneFormat::Json) => true,
        Some(SceneFormat::Ogon) => json_content,
        None => !ogon_header && json_content,
    }
}

fn reject_json_graph_input(path: &str, action: &str) -> String {
    format!(
        "не удалось {action} {path}: формат JSON этой командой больше не поддерживается. Используйте OGON-граф (.ogon или заголовок #!ogon). Для конвертации выполните: convert-graph \"{path}\" \"<output.graph.ogon>\""
    )
}

fn reject_json_scene_input(path: &str, action: &str) -> String {
    format!(
        "не удалось {action} {path}: формат JSON этой командой больше не поддерживается. Используйте OGON-сцену (.ogon или заголовок #!ogon). Для конвертации выполните: convert-scene \"{path}\" \"<output.native.ogon>\""
    )
}

fn replay_hash_hex(hash: u64) -> String {
    format!("{hash:016x}")
}

fn replay_window_summary(recording: &ReplayRecording) -> String {
    match recording.metadata().window_size {
        Some(window) => format!("{}x{}", window.width, window.height),
        None => "не указано".to_owned(),
    }
}

fn read_replay_source(path: &str) -> Result<String, String> {
    let metadata = fs::metadata(path)
        .map_err(|error| format!("не удалось прочитать файл реплея {path}: {error}"))?;
    let len = metadata.len();
    let max = MAX_REPLAY_SOURCE_BYTES as u64;
    if len > max {
        return Err(format!(
            "не удалось прочитать файл реплея {path}: размер файла {len} байт превышает лимит {MAX_REPLAY_SOURCE_BYTES} байт"
        ));
    }
    fs::read_to_string(path)
        .map_err(|error| format!("не удалось прочитать файл реплея {path}: {error}"))
}

fn load_replay_recording(path: &str) -> Result<ReplayRecording, String> {
    let contents = read_replay_source(path)?;
    ReplayRecording::from_ogon_str(&contents).map_err(|error| format_replay_error(path, &error))
}

fn format_replay_error(path: &str, error: &ReplayError) -> String {
    match error {
        ReplayError::JsonNotAllowed => format!(
            "не удалось разобрать реплей {path}: формат JSON не поддерживается, ожидается строгий OGON (.ogon)"
        ),
        ReplayError::Ogon(source) => {
            format!("не удалось разобрать реплей {path}: некорректный OGON: {source}")
        }
        ReplayError::InvalidOgon(message) => {
            format!("не удалось разобрать реплей {path}: некорректный OGON реплея: {message}")
        }
        ReplayError::InvalidVersion { found, expected } => format!(
            "не удалось разобрать реплей {path}: неподдерживаемая версия реплея: {found} (ожидается {expected})"
        ),
        ReplayError::InvalidFrame { index, message } => {
            format!("не удалось разобрать реплей {path}: ошибка кадра #{index}: {message}")
        }
        ReplayError::LimitExceeded { kind, detail } => format!(
            "не удалось разобрать реплей {path}: превышен лимит ({kind}): {detail}"
        ),
        ReplayError::NonFinite { field } => format!(
            "не удалось разобрать реплей {path}: недопустимое нечисловое значение: {field}"
        ),
        ReplayError::InvalidInput(message) => {
            format!("не удалось разобрать реплей {path}: некорректные данные реплея: {message}")
        }
        ReplayError::UnexpectedEof => {
            format!("не удалось разобрать реплей {path}: неожиданный конец данных реплея")
        }
        ReplayError::SeekOutOfBounds { index, frame_count } => format!(
            "не удалось проверить реплей {path}: позиция кадра {index} вне диапазона (всего кадров: {frame_count})"
        ),
        ReplayError::PlaybackMismatch { frame_index } => format!(
            "не удалось проверить реплей {path}: воспроизведение расходится с записью в кадре {frame_index}"
        ),
    }
}

fn run_replay_inspect(path: &str) -> Result<CliExit, String> {
    let recording = load_replay_recording(path)?;
    recording
        .validate()
        .map_err(|error| format!("реплей не прошёл валидацию {path}: {error}"))?;
    let hash = replay_hash_hex(recording.determinism_hash());
    println!("реплей: {path}");
    println!("  кадров: {}", recording.len());
    println!("  событий/вводов: {}", recording.total_inputs());
    println!(
        "  длительность (с): {:.6}",
        recording.total_duration_seconds()
    );
    println!("  хеш детерминизма: {hash}");
    println!("  окно: {}", replay_window_summary(&recording));
    println!("  валидация: ok");
    Ok(CliExit::Success)
}

fn run_replay_verify(path: &str) -> Result<CliExit, String> {
    let recording = load_replay_recording(path)?;
    recording
        .validate()
        .map_err(|error| format!("реплей не прошёл валидацию {path}: {error}"))?;
    recording
        .verify_playback()
        .map_err(|error| format_replay_error(path, &error))?;
    let hash = replay_hash_hex(recording.determinism_hash());
    println!(
        "Реплей корректен: {} (кадров: {}, событий/вводов: {}, длительность: {:.6} с, хеш: {})",
        path,
        recording.len(),
        recording.total_inputs(),
        recording.total_duration_seconds(),
        hash
    );
    Ok(CliExit::Success)
}

fn load_graph(path: &str) -> Result<Graph, String> {
    let contents = read_text(path)?;
    if is_json_graph_input(path, &contents) {
        return Err(reject_json_graph_input(path, "прочитать граф"));
    }
    let header = trimmed_header(&contents);
    let has_ogon_ext = graph_format_from_extension(path) == Some(GraphFormat::Ogon);
    if !header.starts_with("#!ogon") && !has_ogon_ext {
        return Err(format!(
            "не удалось определить формат графа {path}: ожидается OGON-граф (.ogon или заголовок #!ogon). JSON-графы конвертируются командой: convert-graph \"{path}\" \"<output.graph.ogon>\""
        ));
    }
    ogon_graph::graph_from_ogon(&contents)
        .map_err(|error| format!("некорректный OGON-граф {path}: {error}"))
}

fn run_inspect_ogon(path: &str) -> Result<CliExit, String> {
    let contents = read_text(path)
        .map_err(|error| format!("не удалось проинспектировать OGON {path}: {error}"))?;
    if is_json_graph_input(path, &contents) {
        return Err(format!(
            "не удалось проинспектировать OGON {path}: формат JSON этой командой не поддерживается. Ожидается OGON-граф (.ogon или заголовок #!ogon). Для конвертации выполните: convert-graph \"{path}\" \"<output.graph.ogon>\""
        ));
    }
    let header = trimmed_header(&contents);
    let has_ogon_ext = graph_format_from_extension(path) == Some(GraphFormat::Ogon);
    if !header.starts_with("#!ogon") && !has_ogon_ext {
        return Err(format!(
            "не удалось проинспектировать OGON {path}: ожидается OGON-граф (.ogon или заголовок #!ogon)"
        ));
    }
    let document = OgonDocument::parse(&contents)
        .map_err(|error| format!("не удалось проинспектировать OGON {path}: {error}"))?;
    let summary = ogon_graph::inspect_document(&document);
    print!("{}", ogon_graph::format_inspection(&summary, path));
    Ok(CliExit::Success)
}

fn load_ga_module(path: &str) -> Result<Module, String> {
    let contents = fs::read_to_string(path)
        .map_err(|error| format!("не удалось прочитать OGON-модуль GA {path}: {error}"))?;
    ogon_to_module(&contents)
        .map_err(|error| format!("некорректный OGON-модуль GA {path}: {error}"))
}

fn ga_usage_error(message: &str) -> String {
    format!("{message}\n\n{}", help_text())
}

fn run_inspect_ga(path: &str) -> Result<CliExit, String> {
    let module = load_ga_module(path)?;
    print!("{}", format_ga_summary(&module));
    Ok(CliExit::Success)
}

fn ga_signature_label(sig: Signature) -> String {
    format!("Cl({},{},{})", sig.p(), sig.q(), sig.r())
}

fn ga_inst_type(inst: &Inst) -> Option<&GaType> {
    match inst {
        Inst::GeomMul { ty, .. }
        | Inst::Sandwich { ty, .. }
        | Inst::Exp { ty, .. }
        | Inst::GaAdd { ty, .. }
        | Inst::GaSub { ty, .. }
        | Inst::GaScale { ty, .. }
        | Inst::Reverse { ty, .. }
        | Inst::GradeProject { ty, .. }
        | Inst::Wedge { ty, .. }
        | Inst::LeftContraction { ty, .. } => Some(ty),
        _ => None,
    }
}

fn format_ga_type(ty: &GaType) -> String {
    format!(
        "тип={}, маска=0x{:016x} (активно блейдов: {}, в алгебре: {})",
        ga_signature_label(ty.sig),
        ty.mask.bits(),
        ty.mask.count(),
        ty.blade_count()
    )
}

fn format_ga_inst(inst: &Inst) -> String {
    let op = format!(
        "{} ({})",
        inst.localized_name(BackendLocale::Ru),
        inst.canonical_name()
    );
    match inst {
        Inst::Const { dst, value } => format!("{op}: dst={}, значение={value}", dst.0),
        Inst::FAdd { dst, lhs, rhs }
        | Inst::FMul { dst, lhs, rhs }
        | Inst::FDiv { dst, lhs, rhs } => {
            format!("{op}: dst={}, lhs={}, rhs={}", dst.0, lhs.0, rhs.0)
        }
        Inst::FSqrt { dst, src } | Inst::FSin { dst, src } | Inst::FCos { dst, src } => {
            format!("{op}: dst={}, src={}", dst.0, src.0)
        }
        Inst::Load { dst, slot } => format!("{op}: dst={}, слот={slot}", dst.0),
        Inst::Store { src, slot } => format!("{op}: src={}, слот={slot}", src.0),
        Inst::GeomMul { dst, ty, lhs, rhs }
        | Inst::GaAdd { dst, ty, lhs, rhs }
        | Inst::GaSub { dst, ty, lhs, rhs }
        | Inst::Wedge { dst, ty, lhs, rhs }
        | Inst::LeftContraction { dst, ty, lhs, rhs } => format!(
            "{op}: dst={}, lhs={}, rhs={}, {}",
            dst.0,
            lhs.0,
            rhs.0,
            format_ga_type(ty)
        ),
        Inst::Sandwich { dst, ty, m, a } => format!(
            "{op}: dst={}, m={}, a={}, {}",
            dst.0,
            m.0,
            a.0,
            format_ga_type(ty)
        ),
        Inst::Exp { dst, ty, src } | Inst::Reverse { dst, ty, src } => {
            format!("{op}: dst={}, src={}, {}", dst.0, src.0, format_ga_type(ty))
        }
        Inst::GaScale {
            dst,
            ty,
            src,
            scalar,
        } => format!(
            "{op}: dst={}, src={}, scalar={}, {}",
            dst.0,
            src.0,
            scalar.0,
            format_ga_type(ty)
        ),
        Inst::GradeProject {
            dst,
            ty,
            src,
            grade,
        } => format!(
            "{op}: dst={}, src={}, grade={}, {}",
            dst.0,
            src.0,
            grade,
            format_ga_type(ty)
        ),
    }
}

fn format_ga_summary(module: &Module) -> String {
    let mut signatures: BTreeMap<(u8, u8, u8), Signature> = BTreeMap::new();
    let mut types: BTreeMap<(u8, u8, u8, u64), GaType> = BTreeMap::new();
    let mut total_insts = 0usize;
    let mut total_ga = 0usize;
    for func in &module.functions {
        for inst in &func.insts {
            total_insts += 1;
            if inst.is_ga() {
                total_ga += 1;
            }
            if let Some(ty) = ga_inst_type(inst) {
                signatures
                    .entry((ty.sig.p(), ty.sig.q(), ty.sig.r()))
                    .or_insert(ty.sig);
                types
                    .entry((ty.sig.p(), ty.sig.q(), ty.sig.r(), ty.mask.bits()))
                    .or_insert(*ty);
            }
        }
    }
    let total_scalar = total_insts.saturating_sub(total_ga);
    let mut out = String::new();
    let _ = writeln!(
        out,
        "GA-модуль: функций — {}, инструкций — {total_insts} (GA — {total_ga}, скалярных — {total_scalar}), сигнатур — {}, GA-типов — {}",
        module.functions.len(),
        signatures.len(),
        types.len()
    );
    if signatures.is_empty() {
        let _ = writeln!(out, "Сигнатуры: нет");
    } else {
        let _ = writeln!(out, "Сигнатуры:");
        for sig in signatures.values() {
            let _ = writeln!(
                out,
                "  {}: p={}, q={}, r={}, размерность={}, блейдов={}",
                ga_signature_label(*sig),
                sig.p(),
                sig.q(),
                sig.r(),
                sig.dimension(),
                sig.blade_count()
            );
        }
    }
    if types.is_empty() {
        let _ = writeln!(out, "GA-типы: нет");
    } else {
        let _ = writeln!(out, "GA-типы:");
        for ty in types.values() {
            let _ = writeln!(out, "  {}", format_ga_type(ty));
        }
    }
    for (index, func) in module.functions.iter().enumerate() {
        let ga_count = func.insts.iter().filter(|inst| inst.is_ga()).count();
        let scalar_count = func.insts.len().saturating_sub(ga_count);
        let _ = writeln!(out, "Функция {index}: {}", func.name);
        if func.params.is_empty() {
            let _ = writeln!(out, "  параметры: нет");
        } else {
            let params: Vec<String> = func
                .params
                .iter()
                .map(|value| value.0.to_string())
                .collect();
            let _ = writeln!(
                out,
                "  параметры ({}): {}",
                func.params.len(),
                params.join(", ")
            );
        }
        let _ = writeln!(
            out,
            "  инструкций — {}, GA — {ga_count}, скалярных — {scalar_count}",
            func.insts.len()
        );
        match func.ret {
            Some(value) => {
                let _ = writeln!(out, "  ret — значение {}", value.0);
            }
            None => {
                let _ = writeln!(out, "  ret — нет");
            }
        }
        if func.insts.is_empty() {
            let _ = writeln!(out, "  инструкции: нет");
        } else {
            let _ = writeln!(out, "  инструкции:");
            for (inst_index, inst) in func.insts.iter().enumerate() {
                let _ = writeln!(out, "    [{inst_index}] {}", format_ga_inst(inst));
            }
        }
    }
    out
}

fn parse_ga_input(text: &str) -> Result<f32, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("некорректное входное значение «»: пустое значение".to_string());
    }
    trimmed.parse::<f32>().map_err(|_| {
        format!(
            "некорректное входное значение «{text}»: ожидалось число f32 (например, 1.5, nan, inf)"
        )
    })
}

fn default_ga_entry(module: &Module) -> Option<String> {
    module
        .functions
        .iter()
        .find(|func| func.name == "main")
        .or_else(|| module.functions.first())
        .map(|func| func.name.clone())
}

fn format_ga_runtime_error(error: &RuntimeError) -> String {
    format!(
        "ошибка выполнения GA-модуля: {} ({}): {}",
        error.localized_kind(BackendLocale::Ru),
        error.variant_key(),
        error.localized(BackendLocale::Ru)
    )
}

fn format_ga_lower_error(error: &LowerError) -> String {
    format!(
        "ошибка понижения GA-модуля: {} ({}): {error}",
        error.localized_kind(BackendLocale::Ru),
        error.variant_key()
    )
}

fn format_ga_execution(result: &ExecutionResult) -> String {
    let mut out = String::new();
    match result.return_value {
        Some(value) => {
            let _ = writeln!(out, "результат: {value}");
        }
        None => {
            let _ = writeln!(out, "результат: нет (функция не возвращает значение)");
        }
    }
    if !result.slots.is_empty() {
        let _ = write!(out, "слоты памяти ({}):", result.slots.len());
        for (index, value) in result.slots.iter().enumerate() {
            let _ = write!(out, " [{index}]={value}");
        }
        out.push('\n');
    }
    out
}

fn parse_run_ga_backend(
    name: &str,
) -> Result<threetone::ga_backend::registry::BackendRequest, String> {
    match name {
        "auto" => Ok(threetone::ga_backend::registry::BackendRequest::Auto),
        "cpu" => Ok(threetone::ga_backend::registry::BackendRequest::Cpu),
        "nvptx" => Ok(threetone::ga_backend::registry::BackendRequest::Nvptx),
        "amdgpu" => Ok(threetone::ga_backend::registry::BackendRequest::Amdgpu),
        _ => Err(ga_usage_error(&format!(
            "??????????? backend ??? run-ga: {name} (????????? auto|cpu|nvptx|amdgpu)"
        ))),
    }
}

fn resolve_run_ga_backend_request(
    request: threetone::ga_backend::registry::BackendRequest,
) -> Result<
    threetone::ga_backend::registry::BackendId,
    threetone::ga_backend::registry::RegistryError,
> {
    use threetone::ga_backend::registry::{
        gpu_runtime_status, BackendId, BackendRequest, RegistryError,
    };
    match request {
        BackendRequest::Auto => {
            if gpu_runtime_status().is_some() {
                Ok(BackendId::Nvptx)
            } else {
                Ok(BackendId::CpuSimd)
            }
        }
        BackendRequest::Cpu => Ok(BackendId::CpuSimd),
        BackendRequest::Nvptx => {
            if gpu_runtime_status().is_some() {
                Ok(BackendId::Nvptx)
            } else {
                Err(RegistryError::DriverUnavailable {
                    backend: BackendId::Nvptx,
                })
            }
        }
        BackendRequest::Amdgpu => Err(RegistryError::DriverUnavailable {
            backend: BackendId::Amdgpu,
        }),
    }
}

fn run_run_ga(args: &[String]) -> Result<CliExit, String> {
    let Some((path, rest)) = args.split_first() else {
        return Err(ga_usage_error(
            "??????? run-ga ????????? ???? ? OGON-??????",
        ));
    };
    let mut entry: Option<String> = None;
    let mut use_gpu = false;
    let mut backend_request: Option<threetone::ga_backend::registry::BackendRequest> = None;
    let mut raw_inputs: Vec<&str> = Vec::new();
    let mut index = 0usize;
    while index < rest.len() {
        let arg = rest[index].as_str();
        match arg {
            "--entry" => {
                if entry.is_some() {
                    return Err(ga_usage_error("????? --entry ??????? ????? ?????? ????"));
                }
                let Some(value) = rest.get(index + 1) else {
                    return Err(ga_usage_error("????? --entry ????????? ??? ???????"));
                };
                if value.is_empty() || value.starts_with("--") {
                    return Err(ga_usage_error(
                        "????? --entry ????????? ???????? ??? ???????",
                    ));
                }
                entry = Some(value.clone());
                index += 2;
            }
            "--gpu" => {
                if use_gpu {
                    return Err(ga_usage_error("????? --gpu ??????? ????? ?????? ????"));
                }
                use_gpu = true;
                index += 1;
            }
            "--backend" => {
                if backend_request.is_some() {
                    return Err(ga_usage_error("????? --backend ??????? ????? ?????? ????"));
                }
                let Some(value) = rest.get(index + 1) else {
                    return Err(ga_usage_error(
                        "????? --backend ????????? ????????: auto|cpu|nvptx|amdgpu",
                    ));
                };
                if value.is_empty() || value.starts_with("--") {
                    return Err(ga_usage_error(
                        "????? --backend ????????? ???????? ????????: auto|cpu|nvptx|amdgpu",
                    ));
                }
                backend_request = Some(parse_run_ga_backend(value)?);
                index += 2;
            }
            other if other.starts_with("--") => {
                return Err(ga_usage_error(&format!(
                    "??????????? ????? ??????? run-ga: {other}"
                )));
            }
            other => {
                raw_inputs.push(other);
                index += 1;
            }
        }
    }
    validate_run_ga_flags(use_gpu, backend_request)?;
    let request = if use_gpu {
        threetone::ga_backend::registry::BackendRequest::Nvptx
    } else {
        backend_request.unwrap_or(threetone::ga_backend::registry::BackendRequest::Auto)
    };
    let module = load_ga_module(path)?;
    let entry_name = resolve_ga_entry(entry, &module, path)?;
    let mut inputs = Vec::with_capacity(raw_inputs.len());
    for raw in raw_inputs {
        inputs.push(parse_ga_input(raw)?);
    }
    let backend_id = resolve_run_ga_backend_request(request).map_err(|error| error.to_string())?;
    let result = match backend_id {
        threetone::ga_backend::registry::BackendId::CpuSimd => {
            let lowered = lower_ga_ops(&module).map_err(|error| format_ga_lower_error(&error))?;
            CpuRuntime
                .execute(&lowered, &entry_name, &inputs)
                .map_err(|error| format_ga_runtime_error(&error))?
        }
        threetone::ga_backend::registry::BackendId::Nvptx => GpuRuntime
            .execute(&module, &entry_name, &inputs)
            .map_err(|error| format_ga_runtime_error(&error))?,
        threetone::ga_backend::registry::BackendId::Amdgpu => {
            return Err(
                threetone::ga_backend::registry::RegistryError::DriverUnavailable {
                    backend: threetone::ga_backend::registry::BackendId::Amdgpu,
                }
                .to_string(),
            );
        }
    };
    print!("{}", format_ga_execution(&result));
    Ok(CliExit::Success)
}

fn resolve_ga_entry(entry: Option<String>, module: &Module, path: &str) -> Result<String, String> {
    match entry {
        Some(name) => Ok(name),
        None => {
            default_ga_entry(module).ok_or_else(|| format!("GA-модуль {path} не содержит функций"))
        }
    }
}

fn validate_run_ga_flags(
    use_gpu: bool,
    backend_request: Option<threetone::ga_backend::registry::BackendRequest>,
) -> Result<(), String> {
    if !use_gpu {
        return Ok(());
    }
    match backend_request {
        None | Some(threetone::ga_backend::registry::BackendRequest::Nvptx) => Ok(()),
        Some(
            threetone::ga_backend::registry::BackendRequest::Cpu
            | threetone::ga_backend::registry::BackendRequest::Auto
            | threetone::ga_backend::registry::BackendRequest::Amdgpu,
        ) => Err(ga_usage_error(
            "флаги --gpu и --backend несовместимы: --gpu включает NVPTX; используйте --backend nvptx или --gpu, либо --backend cpu/auto/amdgpu без --gpu",
        )),
    }
}

fn run_convert_graph(input: &str, output: &str) -> Result<(), String> {
    let contents = read_text(input)?;
    let input_format = detect_graph_format(input, &contents)?;
    let output_format = graph_format_from_extension(output).ok_or_else(|| {
        format!(
            "не удалось определить формат выходного файла {output}: ожидалось расширение .json или .ogon"
        )
    })?;
    let graph = match input_format {
        GraphFormat::Json => Graph::from_json(&contents)
            .map_err(|error| format!("некорректный граф {input}: {error}"))?,
        GraphFormat::Ogon => ogon_graph::graph_from_ogon(&contents)
            .map_err(|error| format!("некорректный OGON-граф {input}: {error}"))?,
    };
    let serialized = match output_format {
        GraphFormat::Json => graph
            .to_json()
            .map_err(|error| format!("не удалось сериализовать граф {output}: {error}"))?,
        GraphFormat::Ogon => ogon_graph::graph_to_ogon(&graph)
            .map_err(|error| format!("не удалось сериализовать граф {output}: {error}"))?,
    };
    fs::write(output, serialized).map_err(|error| format!("не удалось записать {output}: {error}"))
}

fn run_convert_scene(input: &str, output: &str) -> Result<(), String> {
    let contents = read_text(input)?;
    let input_format = detect_scene_format(input, &contents)?;
    let output_format = scene_format_from_extension(output).ok_or_else(|| {
        format!(
            "не удалось определить формат выходного файла {output}: ожидалось расширение .json или .ogon"
        )
    })?;
    let scene = match input_format {
        SceneFormat::Json => NativeScene::from_json_str(&contents)
            .map_err(|error| format!("некорректная native-сцена {input}: {error}"))?,
        SceneFormat::Ogon => NativeScene::from_ogon_str(&contents)
            .map_err(|error| format!("некорректная OGON-сцена {input}: {error}"))?,
    };
    let serialized = match output_format {
        SceneFormat::Json => scene
            .to_json_string()
            .map_err(|error| format!("не удалось сериализовать сцену {output}: {error}"))?,
        SceneFormat::Ogon => scene
            .to_ogon_string()
            .map_err(|error| format!("не удалось сериализовать сцену {output}: {error}"))?,
    };
    fs::write(output, serialized).map_err(|error| format!("не удалось записать {output}: {error}"))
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
        assert!(help.contains("???????? GPU/CUDA"));
        assert!(help.contains("--backend auto|cpu|nvptx|amdgpu"));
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
            "inspect-ogon",
            "inspect-ga",
            "run-ga",
            "replay-inspect",
            "replay-verify",
            "convert-graph",
            "convert-scene",
            "run-graph",
            "native-smoke",
            "native-smoke-no-audio",
            "native-profile",
            "headless-smoke",
            "headless-smoke-no-audio",
            "headless-profile",
            "native-render-check",
            "pbr-render-check",
            "import-texture",
            "export-texture",
            "import-mesh",
            "import-fbx",
            "pack",
            "cook",
            "inspect-pack",
            "unpack",
            "render-audio",
            "validate-audio-preset",
        ] {
            assert!(help.contains(command), "help missing command {command}");
        }
    }

    #[test]
    fn build_pbr_check_mesh_has_positions_normals_and_triangle() {
        let mesh = build_pbr_check_mesh().expect("pbr check mesh must build");
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.indices, vec![0, 1, 2]);
        let normals = mesh.normals().expect("pbr check mesh must have normals");
        assert_eq!(normals.len(), 3);
        for normal in normals {
            assert!(normal
                .iter()
                .zip([0.0_f32, 0.0, 1.0])
                .all(|(actual, expected)| (actual - expected).abs() <= 1e-6));
        }
    }

    #[test]
    fn check_pbr_pixels_accepts_visible_center_and_rejects_dark_center() {
        let mut pixels = vec![0_u8; 4 * 4 * 4];
        // center of 4x4 is (2,2)
        let center = ((2 * 4 + 2) * 4) as usize;
        pixels[center] = 10;
        pixels[center + 1] = 200;
        pixels[center + 2] = 30;
        pixels[center + 3] = 255;
        let ok = check_pbr_pixels(&pixels, 4, 4, "PBR").expect("visible pixel must pass");
        assert_eq!(ok, [10, 200, 30, 255]);

        let dark = vec![0_u8; 4 * 4 * 4];
        let err = check_pbr_pixels(&dark, 4, 4, "PBR").expect_err("dark pixel must fail");
        assert!(err.contains("PBR"));
        assert!(err.contains("rgba"));
    }

    #[test]
    fn pbr_render_check_reports_unavailable_context_as_error() {
        // No real GL window is available in this unit-test context; the command must
        // return a clear error rather than panic or silently succeed.
        let platform = HeadlessPlatform::new(1).expect("headless platform");
        let err = run_pbr_render_check(&platform)
            .expect_err("headless platform must not provide a native GL context");
        assert!(!err.trim().is_empty());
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
        let scene_json_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples")
            .join("editor")
            .join("locations")
            .join("dvor_u_prohoda.native.json");
        let scene_json = scene_json_path.to_string_lossy().into_owned();
        let scene_ogon = temp_path("dvor-u-prohoda.native.ogon");
        assert_eq!(
            run(&[
                "convert-scene".into(),
                scene_json.clone(),
                scene_ogon.clone(),
            ]),
            Ok(CliExit::Success)
        );

        let ok_run = run(&["validate-scene".into(), scene_ogon.clone()]);
        assert_eq!(exit_code_for(&ok_run), 0);
        assert_eq!(ok_run.unwrap(), CliExit::Success);
        assert_eq!(
            run(&["validate-scene".into(), scene_ogon.clone(), "--json".into()]).unwrap(),
            CliExit::Success
        );

        let json_input = run(&["validate-scene".into(), scene_json.clone()]);
        assert_eq!(exit_code_for(&json_input), 2);
        let error = json_input.unwrap_err();
        assert!(error.contains("JSON"));
        assert!(error.contains("convert-scene"));
        assert!(contains_cyrillic(&error));

        let broken_ogon = temp_path("broken-scene.native.ogon");
        fs::write(&broken_ogon, "это не OGON-сцена\n").unwrap();
        let broken_run = run(&["validate-scene".into(), broken_ogon.clone()]);
        assert_eq!(exit_code_for(&broken_run), 2);
        let error = broken_run.unwrap_err();
        assert!(error.contains("некорректный OGON"));
        assert!(contains_cyrillic(&error));

        let missing_scene = temp_path("missing-scene.native.ogon");
        let missing_run = run(&["validate-scene".into(), missing_scene]);
        assert_eq!(exit_code_for(&missing_run), 2);
        let error = missing_run.unwrap_err();
        assert!(error.contains("не удалось проверить сцену"));
        assert!(contains_cyrillic(&error));
        assert!(run(&[
            "validate-scene".into(),
            broken_ogon.clone(),
            "--bogus".into()
        ])
        .is_err());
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

        let _ = fs::remove_file(&scene_ogon);
        let _ = fs::remove_file(&broken_ogon);
        let _ = fs::remove_file(&native_path);
        let _ = fs::remove_file(&bad_native);
    }

    #[test]
    fn help_documents_lint_exit_codes() {
        let help = help_text();
        assert!(help.contains("Коды выхода: 0 — успех; 1 — найдены ошибки валидации/линта; 2 — ошибка использования или ввода-вывода."));
        assert!(help.contains("validate-scene <file.native.ogon> [--json]"));
        assert!(help.contains("lint-native <asset.json> [--json]"));
        assert!(help.contains("inspect-native <asset.json> [--json]"));
        assert!(help.contains("inspect-scene <scene.native.ogon> [--json]"));
        assert!(help.contains("validate-graph <file.ogon>"));
        assert!(help.contains("run-graph <file.ogon>"));
        assert!(help.contains("inspect-ogon <file.ogon>"));
        assert!(help.contains("inspect-ga <module.ogon>"));
        assert!(help.contains("run-ga <module.ogon> [--entry <???>] [--backend auto|cpu|nvptx|amdgpu] [--gpu] [?????...]"));
        assert!(help.contains("replay-inspect <file.ogon>"));
        assert!(help.contains("replay-verify <file.ogon>"));
        assert!(help.contains("--backend auto|cpu|nvptx|amdgpu"));
        assert!(help.contains("только OGON"));
        assert!(help.contains("JSON — через convert-graph"));
        assert!(help.contains("JSON — через convert-scene"));
        assert!(help.contains(
            "JSON для graph/scene принимается только командами convert-graph/convert-scene."
        ));
        assert!(help.contains(
            "convert-graph <in.graph.json|in.graph.ogon> <out.graph.ogon|out.graph.json>"
        ));
        assert!(help.contains(
            "convert-scene <in.native.json|in.native.ogon> <out.native.ogon|out.native.json>"
        ));
    }

    #[test]
    fn convert_and_validate_ogon_graph_through_cli() {
        let mut graph = Graph::new();
        let constant = graph
            .add_node(threetone::Node::new(
                "ConstantFloat",
                vec![],
                vec!["number".into()],
            ))
            .unwrap();
        graph
            .node_mut(constant)
            .unwrap()
            .try_set_parameter("value", threetone::Value::Number(2.5))
            .unwrap();
        let json_path = temp_path("graph-in.json");
        let ogon_path = temp_path("graph-out.ogon");
        let back_path = temp_path("graph-back.json");
        let repeat_path = temp_path("graph-repeat.ogon");
        let json_text = graph.to_json().unwrap();
        fs::write(&json_path, &json_text).unwrap();

        assert_eq!(
            run(&["convert-graph".into(), json_path.clone(), ogon_path.clone()]),
            Ok(CliExit::Success)
        );
        let ogon_text = fs::read_to_string(&ogon_path).unwrap();
        assert!(ogon_text.starts_with("#!ogon version 1.0\n"));
        assert!(ogon_text.contains("#!format \"3tone.graph\""));
        assert!(ogon_text.contains("#!schema \"3tone.graph.v1\""));
        assert_eq!(
            run(&[
                "convert-graph".into(),
                json_path.clone(),
                repeat_path.clone()
            ]),
            Ok(CliExit::Success)
        );
        assert_eq!(ogon_text, fs::read_to_string(&repeat_path).unwrap());

        for path in [&ogon_path, &repeat_path] {
            assert_eq!(
                run(&["validate-graph".into(), path.clone()]),
                Ok(CliExit::Success)
            );
            assert_eq!(
                run(&["run-graph".into(), path.clone()]),
                Ok(CliExit::Success)
            );
        }

        for command in ["validate-graph", "run-graph"] {
            let result = run(&[command.into(), json_path.clone()]);
            assert_eq!(exit_code_for(&result), 2, "expected exit 2 for {command}");
            let error = result.unwrap_err();
            assert!(error.contains("JSON"), "missing JSON mention: {error}");
            assert!(
                error.contains("convert-graph"),
                "missing convert-graph hint: {error}"
            );
            assert!(contains_cyrillic(&error));
        }

        assert_eq!(
            run(&["inspect-ogon".into(), ogon_path.clone()]),
            Ok(CliExit::Success)
        );
        assert_eq!(
            run(&["convert-graph".into(), ogon_path.clone(), back_path.clone()]),
            Ok(CliExit::Success)
        );
        assert_eq!(fs::read_to_string(&back_path).unwrap(), json_text);

        for path in [json_path, ogon_path, back_path, repeat_path] {
            let _ = fs::remove_file(path);
        }
    }

    #[test]
    fn inspect_ogon_reports_errors_and_usage() {
        let valid_ogon = "#!ogon version 1.0\n#!format \"3tone.graph\"\n#!schema \"3tone.graph.v1\"\n#!next_id \"2\"\n@Node 1 (kind=\"A\", inputs=[], outputs=[], params=[])\n";
        let ogon_path = temp_path("inspect-valid.ogon");
        fs::write(&ogon_path, valid_ogon).unwrap();
        assert_eq!(
            run(&["inspect-ogon".into(), ogon_path.clone()]),
            Ok(CliExit::Success)
        );

        let mismatch_path = temp_path("graph-mismatch.json");
        fs::write(&mismatch_path, valid_ogon).unwrap();
        let mismatch = run(&["validate-graph".into(), mismatch_path.clone()]).unwrap_err();
        assert!(mismatch.contains("JSON"));
        assert!(mismatch.contains("convert-graph"));
        assert!(contains_cyrillic(&mismatch));

        let bad_path = temp_path("graph-bad.ogon");
        fs::write(
            &bad_path,
            "#!ogon version 1.0\n#!format \"3tone.graph\"\n#!schema \"3tone.graph.v1\"\n#!next_id \"2\"\n@Node 1 (kind=\"A\", inputs=[], outputs=[], params=[])\n# 1 connection> 99\n",
        )
        .unwrap();
        let bad = run(&["validate-graph".into(), bad_path.clone()]).unwrap_err();
        assert!(bad.contains("некорректный OGON-граф"));
        assert!(bad.contains("несуществующий узел"));
        assert!(contains_cyrillic(&bad));

        let missing_path = temp_path("graph-missing.ogon");
        let missing = run(&["inspect-ogon".into(), missing_path.clone()]);
        assert_eq!(exit_code_for(&missing), 2);
        let missing_error = missing.unwrap_err();
        assert!(missing_error.contains("не удалось проинспектировать OGON"));
        assert!(contains_cyrillic(&missing_error));

        let json_path = temp_path("graph-in.json");
        fs::write(
            &json_path,
            "{\"schema_version\":1,\"next_id\":1,\"nodes\":[],\"connections\":[]}",
        )
        .unwrap();
        let inspect_json = run(&["inspect-ogon".into(), json_path.clone()]);
        assert_eq!(exit_code_for(&inspect_json), 2);
        assert!(inspect_json.unwrap_err().contains(".ogon"));

        let bad_output = temp_path("graph-out.txt");
        let output_error =
            run(&["convert-graph".into(), json_path.clone(), bad_output]).unwrap_err();
        assert!(output_error.contains("выходного файла"));
        assert!(contains_cyrillic(&output_error));

        for args in [
            vec!["inspect-ogon".to_string()],
            vec!["convert-graph".to_string(), json_path.clone()],
        ] {
            let usage = run(&args);
            assert_eq!(exit_code_for(&usage), 2);
            let error = usage.unwrap_err();
            assert!(error.contains("неизвестная команда"));
            assert!(contains_cyrillic(&error));
        }

        for path in [ogon_path, mismatch_path, bad_path, json_path] {
            let _ = fs::remove_file(path);
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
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
        let scene_json_source = scene_path.to_string_lossy().into_owned();
        let scene_ogon = temp_path("inspect-dvor.native.ogon");
        assert_eq!(
            run(&[
                "convert-scene".into(),
                scene_json_source.clone(),
                scene_ogon.clone(),
            ]),
            Ok(CliExit::Success)
        );

        let scene_ok = run(&["inspect-scene".into(), scene_ogon.clone()]);
        assert_eq!(exit_code_for(&scene_ok), 0);
        assert_eq!(scene_ok.unwrap(), CliExit::Success);
        let scene_json = run(&["inspect-scene".into(), scene_ogon.clone(), "--json".into()]);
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

        let json_scene_input = run(&["inspect-scene".into(), scene_json_source.clone()]);
        assert_eq!(exit_code_for(&json_scene_input), 2);
        let error = json_scene_input.unwrap_err();
        assert!(error.contains("JSON"));
        assert!(error.contains("convert-scene"));
        assert!(contains_cyrillic(&error));

        let bad_scene = temp_path("inspect-bad-scene.native.ogon");
        fs::write(&bad_scene, "это не OGON-сцена\n").unwrap();
        let invalid_scene = run(&["inspect-scene".into(), bad_scene.clone()]);
        assert_eq!(exit_code_for(&invalid_scene), 2);
        let invalid_scene_error = invalid_scene.unwrap_err();
        assert!(invalid_scene_error.contains("некорректный OGON"));
        assert!(contains_cyrillic(&invalid_scene_error));

        let missing_scene = temp_path("inspect-missing-scene.native.ogon");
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
                scene_ogon.clone(),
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
        let _ = fs::remove_file(&scene_ogon);
    }

    use threetone::ga_backend::{module_to_ogon, BladeMask, Function, Value};

    struct GaTempFile {
        path: String,
    }

    impl GaTempFile {
        fn new(label: &str, contents: &str) -> Self {
            let path = temp_path(label);
            fs::write(&path, contents).unwrap();
            Self { path }
        }

        fn path(&self) -> &str {
            &self.path
        }
    }

    impl Drop for GaTempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    fn sample_ga_module() -> Module {
        let ty = GaType {
            sig: Signature::PGA3D,
            mask: BladeMask::full(4).unwrap(),
        };
        let main_fn = Function::new(
            "main",
            vec![Value(0), Value(1)],
            vec![
                Inst::FMul {
                    dst: Value(2),
                    lhs: Value(0),
                    rhs: Value(1),
                },
                Inst::FAdd {
                    dst: Value(3),
                    lhs: Value(2),
                    rhs: Value(0),
                },
            ],
            Some(Value(3)),
        );
        let ga_fn = Function::new(
            "ga_prod",
            vec![Value(0), Value(1)],
            vec![Inst::GeomMul {
                dst: Value(2),
                ty,
                lhs: Value(0),
                rhs: Value(1),
            }],
            Some(Value(2)),
        );
        Module::new(vec![main_fn, ga_fn])
    }

    #[test]
    fn inspect_ga_prints_deterministic_russian_summary() {
        let module = sample_ga_module();
        let ogon = module_to_ogon(&module).unwrap();
        let file = GaTempFile::new("ga-inspect.ogon", &ogon);

        let first = run(&["inspect-ga".into(), file.path().into()]);
        assert_eq!(exit_code_for(&first), 0);
        assert_eq!(first.unwrap(), CliExit::Success);
        let second = run(&["inspect-ga".into(), file.path().into()]);
        assert_eq!(exit_code_for(&second), 0);
        assert_eq!(second.unwrap(), CliExit::Success);

        let parsed = ogon_to_module(&ogon).unwrap();
        let summary = format_ga_summary(&parsed);
        assert_eq!(summary, format_ga_summary(&parsed));
        assert_eq!(summary, format_ga_summary(&module));
        assert!(contains_cyrillic(&summary));
        assert!(summary.contains("GA-модуль: функций — 2, инструкций — 3 (GA — 1, скалярных — 2), сигнатур — 1, GA-типов — 1"));
        assert!(summary.contains("Сигнатуры:"));
        assert!(summary.contains("Cl(3,0,1): p=3, q=0, r=1, размерность=4, блейдов=16"));
        assert!(summary.contains("GA-типы:"));
        assert!(summary.contains(
            "тип=Cl(3,0,1), маска=0x000000000000ffff (активно блейдов: 16, в алгебре: 16)"
        ));
        assert!(summary.contains("Функция 0: main"));
        assert!(summary.contains("параметры (2): 0, 1"));
        assert!(summary.contains("инструкций — 2, GA — 0, скалярных — 2"));
        assert!(summary.contains("ret — значение 3"));
        assert!(summary.contains("Умн (FMul)"));
        assert!(summary.contains("Слож (FAdd)"));
        assert!(summary.contains("Функция 1: ga_prod"));
        assert!(summary.contains("инструкций — 1, GA — 1, скалярных — 0"));
        assert!(summary.contains("ГеомУмн (GeomMul)"));
        assert!(summary.contains("dst=2, lhs=0, rhs=1"));
    }

    #[test]
    fn run_ga_executes_cpu_path_and_is_deterministic() {
        let module = sample_ga_module();
        let ogon = module_to_ogon(&module).unwrap();
        let file = GaTempFile::new("ga-run.ogon", &ogon);

        let first = run(&["run-ga".into(), file.path().into(), "2".into(), "3".into()]);
        assert_eq!(exit_code_for(&first), 0);
        assert_eq!(first.unwrap(), CliExit::Success);
        let repeated = run(&["run-ga".into(), file.path().into(), "2".into(), "3".into()]);
        assert_eq!(repeated.unwrap(), CliExit::Success);

        let lowered = lower_ga_ops(&module).unwrap();
        let main_result = CpuRuntime.execute(&lowered, "main", &[2.0, 3.0]).unwrap();
        assert_eq!(main_result.return_value, Some(8.0));
        assert_eq!(
            main_result,
            threetone::ga_backend::execute_module(&lowered, "main", &[2.0, 3.0]).unwrap()
        );
        let main_output = format_ga_execution(&main_result);
        assert_eq!(main_output, "результат: 8\nслоты памяти (1): [0]=0\n");
        assert_eq!(
            main_output,
            format_ga_execution(
                &threetone::ga_backend::execute_module(&lowered, "main", &[2.0, 3.0]).unwrap()
            )
        );

        // Options may appear after positional inputs.
        let reordered = run(&[
            "run-ga".into(),
            file.path().into(),
            "4".into(),
            "--entry".into(),
            "ga_prod".into(),
            "5".into(),
        ]);
        assert_eq!(exit_code_for(&reordered), 0);
        assert_eq!(reordered.unwrap(), CliExit::Success);

        let ga_run = run(&[
            "run-ga".into(),
            file.path().into(),
            "--entry".into(),
            "ga_prod".into(),
            "4".into(),
            "5".into(),
        ]);
        assert_eq!(exit_code_for(&ga_run), 0);
        assert_eq!(ga_run.unwrap(), CliExit::Success);
        let ga_result = CpuRuntime
            .execute(&lowered, "ga_prod", &[4.0, 5.0])
            .unwrap();
        assert_eq!(ga_result.return_value, Some(20.0));

        // First function is used when there is no `main` entry point.
        let single = Module::new(vec![Function::new(
            "only_fn",
            vec![],
            vec![Inst::Const {
                dst: Value(0),
                value: 7.0,
            }],
            Some(Value(0)),
        )]);
        let single_ogon = module_to_ogon(&single).unwrap();
        let single_file = GaTempFile::new("ga-single.ogon", &single_ogon);
        let single_run = run(&["run-ga".into(), single_file.path().into()]);
        assert_eq!(exit_code_for(&single_run), 0);
        assert_eq!(single_run.unwrap(), CliExit::Success);
        assert_eq!(
            CpuRuntime
                .execute(&lower_ga_ops(&single).unwrap(), "only_fn", &[])
                .unwrap()
                .return_value,
            Some(7.0)
        );
    }

    fn gpu_test_skipped() -> bool {
        match threetone::platform_cuda::cuda_probe() {
            Ok(devices) => devices.is_empty(),
            Err(threetone::platform_cuda::CudaError::NotAvailable(_)) => true,
            Err(_) => false,
        }
    }

    fn gpu_cli_module() -> Module {
        let add = Function::new(
            "add",
            vec![Value(0), Value(1)],
            vec![Inst::FAdd {
                dst: Value(2),
                lhs: Value(0),
                rhs: Value(1),
            }],
            Some(Value(2)),
        );
        let mul_add = Function::new(
            "mul_add",
            vec![Value(0), Value(1), Value(2)],
            vec![
                Inst::FMul {
                    dst: Value(3),
                    lhs: Value(0),
                    rhs: Value(1),
                },
                Inst::FAdd {
                    dst: Value(4),
                    lhs: Value(3),
                    rhs: Value(2),
                },
            ],
            Some(Value(4)),
        );
        let slots = Function::new(
            "slots",
            vec![Value(0)],
            vec![
                Inst::Store {
                    src: Value(0),
                    slot: 2,
                },
                Inst::Load {
                    dst: Value(1),
                    slot: 2,
                },
            ],
            Some(Value(1)),
        );
        Module::new(vec![add, mul_add, slots])
    }

    fn lowering_error_module() -> Module {
        let pga = GaType {
            sig: Signature::PGA3D,
            mask: BladeMask::full(4).unwrap(),
        };
        let small = GaType {
            sig: Signature::new(1, 0, 0).unwrap(),
            mask: BladeMask::full(1).unwrap(),
        };
        let f = Function::new(
            "main",
            vec![Value(0), Value(1)],
            vec![
                Inst::GeomMul {
                    dst: Value(2),
                    ty: pga,
                    lhs: Value(0),
                    rhs: Value(1),
                },
                Inst::GeomMul {
                    dst: Value(3),
                    ty: small,
                    lhs: Value(2),
                    rhs: Value(0),
                },
            ],
            Some(Value(3)),
        );
        Module::new(vec![f])
    }

    #[test]
    fn run_ga_gpu_executes_on_cuda_and_matches_cpu_reference() {
        if gpu_test_skipped() {
            return;
        }
        let module = gpu_cli_module();
        let lowered = lower_ga_ops(&module).unwrap();
        let ogon = module_to_ogon(&module).unwrap();
        let file = GaTempFile::new("ga-gpu.ogon", &ogon);

        let cases: [(&str, &[f32], f32); 3] = [
            ("add", &[1.25, -2.5], -1.25),
            ("mul_add", &[3.5, 2.0, 1.0], 8.0),
            ("slots", &[4.5], 4.5),
        ];
        for (entry, inputs, expected) in cases {
            let cpu = CpuRuntime.execute(&lowered, entry, inputs).unwrap();
            assert_eq!(cpu.return_value, Some(expected));

            let gpu_first = GpuRuntime.execute(&module, entry, inputs).unwrap();
            let gpu_second = GpuRuntime.execute(&module, entry, inputs).unwrap();
            assert_eq!(gpu_first, cpu, "GPU result must equal CPU for {entry}");
            assert_eq!(gpu_second, gpu_first, "GPU result must be deterministic");
            assert_eq!(
                format_ga_execution(&gpu_first),
                format_ga_execution(&cpu),
                "GPU CLI output must equal CPU output for {entry}"
            );

            let mut args = vec![
                "run-ga".to_string(),
                file.path().to_string(),
                "--gpu".to_string(),
                "--entry".to_string(),
                entry.to_string(),
            ];
            args.extend(inputs.iter().map(std::string::ToString::to_string));
            let first = run(&args);
            assert_eq!(exit_code_for(&first), 0, "GPU CLI failed for {entry}");
            assert_eq!(first.unwrap(), CliExit::Success);
            let repeated = run(&args);
            assert_eq!(exit_code_for(&repeated), 0);
            assert_eq!(repeated.unwrap(), CliExit::Success);
        }
        assert_eq!(
            format_ga_execution(&GpuRuntime.execute(&module, "slots", &[4.5]).unwrap()),
            "результат: 4.5\nслоты памяти (3): [0]=0 [1]=0 [2]=4.5\n"
        );

        // Default entry resolution also works on the GPU path (first function).
        let default_entry = run(&[
            "run-ga".into(),
            file.path().into(),
            "--gpu".into(),
            "2".into(),
            "3".into(),
        ]);
        assert_eq!(exit_code_for(&default_entry), 0);
        assert_eq!(default_entry.unwrap(), CliExit::Success);
    }

    #[test]
    fn run_ga_reports_errors_with_exit_code_2() {
        let module = sample_ga_module();
        let ogon = module_to_ogon(&module).unwrap();
        let file = GaTempFile::new("ga-errors.ogon", &ogon);

        let driver_error = format_ga_runtime_error(&RuntimeError::DriverUnavailable);
        assert!(driver_error.contains("DriverUnavailable"));
        assert!(driver_error.contains("драйвер"));
        assert!(contains_cyrillic(&driver_error));

        let cuda_error = format_ga_runtime_error(&RuntimeError::GpuLaunch("проба".to_string()));
        assert!(cuda_error.contains("GpuLaunch"));
        assert!(cuda_error.contains("ошибка запуска GPU-ядра"));
        assert!(contains_cyrillic(&cuda_error));

        for gpu_args in [false, true] {
            let mut base = vec!["run-ga".to_string(), file.path().to_string()];
            if gpu_args {
                base.push("--gpu".to_string());
            }

            let mut bad_entry_args = base.clone();
            bad_entry_args.extend(["--entry".to_string(), "nope".to_string()]);
            let bad_entry = run(&bad_entry_args);
            assert_eq!(exit_code_for(&bad_entry), 2, "gpu={gpu_args}");
            let error = bad_entry.unwrap_err();
            assert!(error.contains("UnknownFunction"), "error: {error}");
            assert!(error.contains("неизвестная функция: nope"));
            assert!(contains_cyrillic(&error));

            let mut bad_input_args = base.clone();
            bad_input_args.extend(["abc".to_string(), "1".to_string()]);
            let bad_input = run(&bad_input_args);
            assert_eq!(exit_code_for(&bad_input), 2, "gpu={gpu_args}");
            let error = bad_input.unwrap_err();
            assert!(error.contains("некорректное входное значение"));
            assert!(error.contains("abc"));
            assert!(contains_cyrillic(&error));

            for non_finite in ["nan", "inf", "-inf"] {
                let mut args = base.clone();
                args.extend([non_finite.to_string(), "1".to_string()]);
                let result = run(&args);
                assert_eq!(exit_code_for(&result), 2, "gpu={gpu_args}");
                let error = result.unwrap_err();
                assert!(error.contains("NonFinite"), "unexpected error: {error}");
                assert!(error.contains("недопустимое не конечное значение"));
                assert!(contains_cyrillic(&error));
            }

            let mut arity_args = base.clone();
            arity_args.push("2".to_string());
            let arity = run(&arity_args);
            assert_eq!(exit_code_for(&arity), 2, "gpu={gpu_args}");
            let error = arity.unwrap_err();
            assert!(error.contains("ArityMismatch"), "error: {error}");
            assert!(contains_cyrillic(&error));
        }

        let lowering_module = lowering_error_module();
        if lowering_module.validate().is_ok() {
            let lowering_ogon = module_to_ogon(&lowering_module).unwrap();
            let lowering_file = GaTempFile::new("ga-lowering.ogon", &lowering_ogon);
            let cpu_lowering = run(&["run-ga".into(), lowering_file.path().into()]);
            assert_eq!(exit_code_for(&cpu_lowering), 2);
            let error = cpu_lowering.unwrap_err();
            assert!(error.contains("DimensionMismatch"), "error: {error}");
            assert!(error.contains("несовпадение размерности"));
            assert!(contains_cyrillic(&error));

            let gpu_lowering = run(&["run-ga".into(), lowering_file.path().into(), "--gpu".into()]);
            assert_eq!(exit_code_for(&gpu_lowering), 2);
            let error = gpu_lowering.unwrap_err();
            assert!(error.contains("LoweringFailed"), "error: {error}");
            assert!(error.contains("несовпадение размерности"));
            assert!(contains_cyrillic(&error));
        } else {
            // IR validation may reject the malformed module before lowering (stricter
            // validation added by concurrent GA backend work). The CLI must still report
            // a clear Russian error with exit code 2 on both CPU and GPU paths.
            let validation_error = lowering_module.validate().unwrap_err();
            let message = validation_error.to_string();
            assert!(
                !message.is_empty(),
                "validation error must not be empty: {message}"
            );

            let broken = GaTempFile::new("ga-broken-lowering.ogon", "не модуль\n");
            for gpu in [false, true] {
                let mut args = vec!["run-ga".into(), broken.path().into()];
                if gpu {
                    args.push("--gpu".into());
                }
                let result = run(&args);
                assert_eq!(exit_code_for(&result), 2, "gpu={gpu}");
                let error = result.unwrap_err();
                assert!(!error.is_empty(), "gpu={gpu}: error must not be empty");
                assert!(
                    contains_cyrillic(&error),
                    "gpu={gpu}: error must be localized: {error}"
                );
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn convert_scene_round_trips_json_ogon_preserving_scene_fields() {
        let scene_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples")
            .join("editor")
            .join("locations")
            .join("dvor_u_prohoda.native.json");
        let example_json = fs::read_to_string(&scene_path).unwrap();
        let mut original = NativeScene::from_json_str(&example_json).unwrap();
        original.lights.push(threetone::native_scene::NativeLight {
            id: "test_lamp".into(),
            position: [1.0, 2.0, 3.0],
            color: [0.9, 0.8, 0.7],
            range: 12.5,
            intensity: 1.25,
        });
        original.validate().unwrap();
        let json_text = original.to_json_string().unwrap();
        assert!(original.objects.len() >= 100);
        assert!(!original.materials.is_empty());
        assert!(!original.lights.is_empty());
        assert!(!original.particles.is_empty());
        assert!(original.terrain.is_some());
        assert!(original.sky.is_some());
        assert!(original.lighting.is_some());

        let source_json = temp_path("scene-in.native.json");
        let ogon_path = temp_path("scene-out.native.ogon");
        let repeat_path = temp_path("scene-repeat.native.ogon");
        let back_path = temp_path("scene-back.native.json");
        fs::write(&source_json, &json_text).unwrap();

        assert_eq!(
            run(&[
                "convert-scene".into(),
                source_json.clone(),
                ogon_path.clone()
            ]),
            Ok(CliExit::Success)
        );
        let ogon_text = fs::read_to_string(&ogon_path).unwrap();
        assert!(ogon_text.starts_with("#!ogon version 1.0\n"));
        assert!(ogon_text.contains("#!format \"3tone.native_scene.ogon\""));
        assert!(ogon_text.contains("#!schema \"3tone.native_scene.ogon\""));
        assert!(!ogon_text.contains("\"objects\":["));

        assert_eq!(
            run(&[
                "convert-scene".into(),
                source_json.clone(),
                repeat_path.clone()
            ]),
            Ok(CliExit::Success)
        );
        assert_eq!(ogon_text, fs::read_to_string(&repeat_path).unwrap());

        assert_eq!(
            run(&["convert-scene".into(), ogon_path.clone(), back_path.clone()]),
            Ok(CliExit::Success)
        );
        let back_text = fs::read_to_string(&back_path).unwrap();
        assert!(back_text.starts_with('{'));
        let round_trip = NativeScene::from_json_str(&back_text).unwrap();
        assert_eq!(round_trip, original);
        assert_eq!(
            round_trip.objects[0]
                .transform
                .coefficients()
                .map(f32::to_bits),
            original.objects[0]
                .transform
                .coefficients()
                .map(f32::to_bits)
        );
        assert_eq!(round_trip.seed, original.seed);
        assert_eq!(round_trip.name, original.name);

        for path in [&ogon_path, &repeat_path] {
            assert_eq!(
                run(&["validate-scene".into(), path.clone()]),
                Ok(CliExit::Success)
            );
            assert_eq!(
                run(&["validate-scene".into(), path.clone(), "--json".into()]),
                Ok(CliExit::Success)
            );
            assert_eq!(
                run(&["inspect-scene".into(), path.clone()]),
                Ok(CliExit::Success)
            );
            assert_eq!(
                run(&["inspect-scene".into(), path.clone(), "--json".into()]),
                Ok(CliExit::Success)
            );
        }

        for command in ["validate-scene", "inspect-scene"] {
            let result = run(&[command.into(), back_path.clone()]);
            assert_eq!(exit_code_for(&result), 2, "expected exit 2 for {command}");
            let error = result.unwrap_err();
            assert!(error.contains("JSON"), "missing JSON mention: {error}");
            assert!(
                error.contains("convert-scene"),
                "missing convert-scene hint: {error}"
            );
            assert!(contains_cyrillic(&error));
        }

        for path in [source_json, ogon_path, repeat_path, back_path] {
            let _ = fs::remove_file(path);
        }
    }

    #[test]
    fn scene_commands_reject_broken_inputs_and_format_mismatch_with_exit_2() {
        let ogon_scene = "#!ogon version 1.0\n#!format \"3tone.native_scene.ogon\"\n#!schema \"3tone.native_scene.ogon\"\n#!schema_version \"1\"\n@Scene scene (name=\"Test\", seed=1)\n";
        let json_scene = "{\"format\":\"3tone.native_scene\",\"version\":1}";

        let json_in_ogon = temp_path("mismatch-json-in-ogon.native.ogon");
        fs::write(&json_in_ogon, json_scene).unwrap();
        let ogon_in_json = temp_path("mismatch-ogon-in-json.native.json");
        fs::write(&ogon_in_json, ogon_scene).unwrap();
        let broken_ogon = temp_path("broken.native.ogon");
        fs::write(&broken_ogon, "это не OGON-сцена\n").unwrap();
        let broken_json = temp_path("broken.native.json");
        fs::write(&broken_json, "{ \"format\": ").unwrap();
        let output_ogon = temp_path("converted.native.ogon");
        let bad_output = temp_path("converted.native.txt");

        for (command, path) in [
            ("validate-scene", &json_in_ogon),
            ("inspect-scene", &json_in_ogon),
            ("validate-scene", &ogon_in_json),
            ("inspect-scene", &ogon_in_json),
        ] {
            let result = run(&[command.into(), path.clone()]);
            assert_eq!(exit_code_for(&result), 2, "expected exit 2 for {command}");
            let error = result.unwrap_err();
            assert!(error.contains("JSON"), "missing JSON mention: {error}");
            assert!(
                error.contains("convert-scene"),
                "missing convert-scene hint: {error}"
            );
            assert!(contains_cyrillic(&error));
        }

        for (command, path) in [
            ("validate-scene", &broken_ogon),
            ("inspect-scene", &broken_ogon),
        ] {
            let result = run(&[command.into(), path.clone()]);
            assert_eq!(exit_code_for(&result), 2, "expected exit 2 for {command}");
            let error = result.unwrap_err();
            assert!(error.contains("некорректный OGON"));
            assert!(contains_cyrillic(&error));
        }

        let mismatch_convert = run(&[
            "convert-scene".into(),
            json_in_ogon.clone(),
            output_ogon.clone(),
        ]);
        assert_eq!(exit_code_for(&mismatch_convert), 2);
        assert!(mismatch_convert
            .unwrap_err()
            .contains("не соответствует расширению"));
        let broken_convert = run(&[
            "convert-scene".into(),
            broken_json.clone(),
            output_ogon.clone(),
        ]);
        assert_eq!(exit_code_for(&broken_convert), 2);
        assert!(broken_convert
            .unwrap_err()
            .contains("некорректная native-сцена"));
        let bad_output_convert = run(&[
            "convert-scene".into(),
            broken_json.clone(),
            bad_output.clone(),
        ]);
        assert_eq!(exit_code_for(&bad_output_convert), 2);
        assert!(bad_output_convert.unwrap_err().contains("выходного файла"));

        for args in [
            vec!["convert-scene".to_string()],
            vec!["convert-scene".to_string(), broken_json.clone()],
        ] {
            let usage = run(&args);
            assert_eq!(exit_code_for(&usage), 2);
            assert!(usage.unwrap_err().contains("неизвестная команда"));
        }

        for path in [
            json_in_ogon,
            ogon_in_json,
            broken_ogon,
            broken_json,
            output_ogon,
            bad_output,
        ] {
            let _ = fs::remove_file(path);
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn cli_rejects_json_for_graph_and_scene_commands_but_keeps_converters() {
        let mut graph = Graph::new();
        let constant = graph
            .add_node(threetone::Node::new(
                "ConstantFloat",
                vec![],
                vec!["number".into()],
            ))
            .unwrap();
        graph
            .node_mut(constant)
            .unwrap()
            .try_set_parameter("value", threetone::Value::Number(7.0))
            .unwrap();
        let graph_json = temp_path("t302a-graph.json");
        let graph_ogon = temp_path("t302a-graph.ogon");
        let graph_ogon_repeat = temp_path("t302a-graph-repeat.ogon");
        let graph_back = temp_path("t302a-graph-back.json");
        let graph_json_text = graph.to_json().unwrap();
        fs::write(&graph_json, &graph_json_text).unwrap();

        assert_eq!(
            run(&[
                "convert-graph".into(),
                graph_json.clone(),
                graph_ogon.clone()
            ]),
            Ok(CliExit::Success)
        );
        assert_eq!(
            run(&[
                "convert-graph".into(),
                graph_json.clone(),
                graph_ogon_repeat.clone()
            ]),
            Ok(CliExit::Success)
        );
        let ogon_text = fs::read_to_string(&graph_ogon).unwrap();
        assert_eq!(ogon_text, fs::read_to_string(&graph_ogon_repeat).unwrap());
        assert_eq!(
            run(&[
                "convert-graph".into(),
                graph_ogon.clone(),
                graph_back.clone()
            ]),
            Ok(CliExit::Success)
        );
        assert_eq!(fs::read_to_string(&graph_back).unwrap(), graph_json_text);
        assert_eq!(
            run(&["validate-graph".into(), graph_ogon.clone()]),
            Ok(CliExit::Success)
        );
        assert_eq!(
            run(&["run-graph".into(), graph_ogon.clone()]),
            Ok(CliExit::Success)
        );

        for command in ["validate-graph", "run-graph"] {
            let result = run(&[command.into(), graph_json.clone()]);
            assert_eq!(exit_code_for(&result), 2, "expected exit 2 for {command}");
            let error = result.unwrap_err();
            assert!(error.contains("JSON"), "missing JSON mention: {error}");
            assert!(
                error.contains("convert-graph"),
                "missing convert-graph hint: {error}"
            );
            assert!(contains_cyrillic(&error));
        }

        let scene_source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples")
            .join("editor")
            .join("locations")
            .join("dvor_u_prohoda.native.json");
        let scene_json = scene_source.to_string_lossy().into_owned();
        let scene_ogon = temp_path("t302a-scene.native.ogon");
        let scene_ogon_repeat = temp_path("t302a-scene-repeat.native.ogon");
        let scene_back = temp_path("t302a-scene-back.native.json");

        assert_eq!(
            run(&[
                "convert-scene".into(),
                scene_json.clone(),
                scene_ogon.clone()
            ]),
            Ok(CliExit::Success)
        );
        assert_eq!(
            run(&[
                "convert-scene".into(),
                scene_json.clone(),
                scene_ogon_repeat.clone()
            ]),
            Ok(CliExit::Success)
        );
        let scene_ogon_text = fs::read_to_string(&scene_ogon).unwrap();
        assert_eq!(
            scene_ogon_text,
            fs::read_to_string(&scene_ogon_repeat).unwrap()
        );
        assert_eq!(
            run(&[
                "convert-scene".into(),
                scene_ogon.clone(),
                scene_back.clone()
            ]),
            Ok(CliExit::Success)
        );
        let scene_roundtrip =
            NativeScene::from_json_str(&fs::read_to_string(&scene_back).unwrap()).unwrap();
        let scene_original =
            NativeScene::from_json_str(&fs::read_to_string(&scene_json).unwrap()).unwrap();
        assert_eq!(scene_roundtrip, scene_original);

        for (command, args) in [
            (
                "validate-scene",
                vec!["validate-scene".into(), scene_ogon.clone()],
            ),
            (
                "validate-scene-json",
                vec!["validate-scene".into(), scene_ogon.clone(), "--json".into()],
            ),
            (
                "inspect-scene",
                vec!["inspect-scene".into(), scene_ogon.clone()],
            ),
            (
                "inspect-scene-json",
                vec!["inspect-scene".into(), scene_ogon.clone(), "--json".into()],
            ),
        ] {
            let result = run(&args);
            assert_eq!(exit_code_for(&result), 0, "expected success for {command}");
            assert_eq!(result.unwrap(), CliExit::Success);
        }

        for command in ["validate-scene", "inspect-scene"] {
            let result = run(&[command.into(), scene_json.clone()]);
            assert_eq!(exit_code_for(&result), 2, "expected exit 2 for {command}");
            let error = result.unwrap_err();
            assert!(error.contains("JSON"), "missing JSON mention: {error}");
            assert!(
                error.contains("convert-scene"),
                "missing convert-scene hint: {error}"
            );
            assert!(contains_cyrillic(&error));
        }

        for path in [
            graph_json,
            graph_ogon,
            graph_ogon_repeat,
            graph_back,
            scene_ogon,
            scene_ogon_repeat,
            scene_back,
        ] {
            let _ = fs::remove_file(path);
        }
    }

    #[test]
    fn run_ga_backend_flag_cpu_auto_and_conflicts() {
        let module = sample_ga_module();
        let ogon = module_to_ogon(&module).unwrap();
        let file = GaTempFile::new("ga_cli_backend", &ogon);

        let cpu = run(&[
            "run-ga".into(),
            file.path().into(),
            "--backend".into(),
            "cpu".into(),
            "2".into(),
            "3".into(),
        ]);
        assert!(cpu.is_ok());

        let auto_selected = run(&[
            "run-ga".into(),
            file.path().into(),
            "--backend".into(),
            "auto".into(),
            "2".into(),
            "3".into(),
        ]);
        // auto ???????? GPU ??? ????????? CUDA, ????? CPU; ???????? ?????? ?????? ???????????.
        assert!(auto_selected.is_ok());

        let conflict = run(&[
            "run-ga".into(),
            file.path().into(),
            "--gpu".into(),
            "--backend".into(),
            "cpu".into(),
            "2".into(),
            "3".into(),
        ])
        .unwrap_err();
        assert!(conflict.contains("????????????"));
        assert_eq!(exit_code_for(&Err(conflict.clone())), 2);

        let bad_backend = run(&[
            "run-ga".into(),
            file.path().into(),
            "--backend".into(),
            "wat".into(),
        ])
        .unwrap_err();
        assert!(bad_backend.contains("??????????? backend"));
        assert_eq!(exit_code_for(&Err(bad_backend.clone())), 2);

        let missing_backend =
            run(&["run-ga".into(), file.path().into(), "--backend".into()]).unwrap_err();
        assert!(missing_backend.contains("--backend"));
        assert_eq!(exit_code_for(&Err(missing_backend)), 2);

        // --gpu + --backend nvptx ????????? (?????????? ?????).
        let nvptx_via_flag = run(&[
            "run-ga".into(),
            file.path().into(),
            "--gpu".into(),
            "--backend".into(),
            "nvptx".into(),
            "2".into(),
            "3".into(),
        ]);
        match nvptx_via_flag {
            Ok(_) => {}
            Err(err) => {
                let lower = err.to_lowercase();
                assert!(
                    lower.contains("???????")
                        || lower.contains("cuda")
                        || lower.contains("gpu")
                        || lower.contains("????????")
                );
                assert_eq!(exit_code_for(&Err(err)), 2);
            }
        }

        let amdgpu = run(&[
            "run-ga".into(),
            file.path().into(),
            "--backend".into(),
            "amdgpu".into(),
            "2".into(),
            "3".into(),
        ])
        .unwrap_err();
        let amdgpu_lower = amdgpu.to_lowercase();
        assert!(
            amdgpu_lower.contains("amdgpu")
                || amdgpu_lower.contains("???????")
                || amdgpu_lower.contains("????????")
        );
        assert_eq!(exit_code_for(&Err(amdgpu)), 2);
    }

    #[test]
    fn run_ga_reports_bad_module_and_usage_errors_with_exit_code_2() {
        let module = sample_ga_module();
        let ogon = module_to_ogon(&module).unwrap();
        let file = GaTempFile::new("ga-usage.ogon", &ogon);

        for args in [
            vec![
                "run-ga".to_string(),
                file.path().to_string(),
                "--bogus".to_string(),
            ],
            vec![
                "run-ga".to_string(),
                file.path().to_string(),
                "--entry".to_string(),
            ],
            vec![
                "run-ga".to_string(),
                file.path().to_string(),
                "--entry".to_string(),
                "--gpu".to_string(),
            ],
            vec![
                "run-ga".to_string(),
                file.path().to_string(),
                "--entry".to_string(),
                "main".to_string(),
                "--entry".to_string(),
                "main".to_string(),
            ],
            vec!["run-ga".to_string()],
            vec!["inspect-ga".to_string()],
        ] {
            let usage = run(&args);
            assert_eq!(exit_code_for(&usage), 2);
            assert!(contains_cyrillic(&usage.unwrap_err()));
        }

        let bad_ogon = GaTempFile::new("ga-bad.ogon", "это не OGON-документ\n");
        let bad_inspect = run(&["inspect-ga".into(), bad_ogon.path().into()]);
        assert_eq!(exit_code_for(&bad_inspect), 2);
        let error = bad_inspect.unwrap_err();
        assert!(error.contains("некорректный OGON-модуль GA"));
        assert!(contains_cyrillic(&error));
        let bad_run = run(&["run-ga".into(), bad_ogon.path().into()]);
        assert_eq!(exit_code_for(&bad_run), 2);
        assert!(bad_run.unwrap_err().contains("некорректный OGON-модуль GA"));

        let missing = temp_path("ga-missing.ogon");
        let missing_inspect = run(&["inspect-ga".into(), missing.clone()]);
        assert_eq!(exit_code_for(&missing_inspect), 2);
        assert!(missing_inspect
            .unwrap_err()
            .contains("не удалось прочитать OGON-модуль GA"));
        let missing_run = run(&["run-ga".into(), missing]);
        assert_eq!(exit_code_for(&missing_run), 2);
        assert!(missing_run
            .unwrap_err()
            .contains("не удалось прочитать OGON-модуль GA"));
    }

    struct CookTempDir {
        path: std::path::PathBuf,
    }

    impl CookTempDir {
        fn new(label: &str) -> Self {
            let path = std::path::PathBuf::from(temp_path(label));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for CookTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn cook_project_manifest_text() -> String {
        use std::collections::BTreeMap as Map;
        use threetone::ogon::{
            OgonDocument, OgonGraph, OgonMetadata, OgonNode, OgonValue, OGON_VERSION,
        };
        let mut custom = Map::new();
        custom.insert("format".to_string(), "3tone.editor.project".to_string());
        custom.insert("schema".to_string(), "3tone.editor.project.v1".to_string());
        let metadata = OgonMetadata {
            version: Some(OGON_VERSION.to_string()),
            author: None,
            description: None,
            custom,
        };
        let mut node = OgonNode::new("Project", "project");
        node.attributes
            .insert("schema".to_string(), OgonValue::Int(1));
        node.attributes
            .insert("language".to_string(), OgonValue::String("ru".to_string()));
        node.attributes
            .insert("theme".to_string(), OgonValue::String("dark".to_string()));
        node.attributes.insert(
            "workspace".to_string(),
            OgonValue::String("scene".to_string()),
        );
        node.attributes
            .insert("bottom_collapsed".to_string(), OgonValue::Bool(false));
        node.attributes
            .insert("dock".to_string(), OgonValue::Object(Map::new()));
        node.attributes
            .insert("workspaces".to_string(), OgonValue::Object(Map::new()));
        node.attributes
            .insert("viewport".to_string(), OgonValue::Object(Map::new()));
        let mut graph = OgonGraph::new();
        graph.add_node(node).unwrap();
        OgonDocument::from_graph(graph, metadata).to_ogon().unwrap()
    }

    fn write_cook_project(project: &Path) {
        fs::write(project.join("project.ogon"), cook_project_manifest_text()).unwrap();
        fs::create_dir_all(project.join("assets")).unwrap();
        fs::write(project.join("assets").join("data.bin"), b"payload").unwrap();
        fs::create_dir_all(project.join("scenes")).unwrap();
        fs::write(
            project.join("scenes").join("level.native.ogon"),
            b"#!ogon version 1.0\n",
        )
        .unwrap();
    }

    fn cook_temp_files(dir: &Path) -> Vec<String> {
        let mut found = Vec::new();
        let Ok(read_dir) = fs::read_dir(dir) else {
            return found;
        };
        for entry in read_dir.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.contains(".tmp-") || name.contains(".bak-") {
                found.push(name);
            }
        }
        found
    }

    #[cfg(unix)]
    fn cli_create_file_symlink(target: &Path, link: &Path) -> std::io::Result<()> {
        std::os::unix::fs::symlink(target, link)
    }

    #[cfg(windows)]
    fn cli_create_file_symlink(target: &Path, link: &Path) -> std::io::Result<()> {
        std::os::windows::fs::symlink_file(target, link)
    }

    #[cfg(not(any(unix, windows)))]
    fn cli_create_file_symlink(_target: &Path, _link: &Path) -> std::io::Result<()> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "symlinks unsupported",
        ))
    }

    fn sample_replay_recording() -> threetone::replay::ReplayRecording {
        let mut recording = threetone::replay::ReplayRecording::new();
        let metadata = threetone::replay::ReplayMetadata::new("CLI replay test".to_owned())
            .unwrap()
            .with_window_size(threetone::replay::ReplayWindowSize::new(800, 600).unwrap())
            .unwrap();
        recording.set_metadata(metadata).unwrap();
        let mut state = threetone::input::InputState::new();
        let snapshot = state
            .update_checked([
                threetone::input::InputEvent::Cursor { x: 10.0, y: 20.0 },
                threetone::input::InputEvent::Key {
                    code: 65,
                    state: threetone::input::ButtonState::Pressed,
                },
            ])
            .unwrap();
        recording.record_frame(0.016, &snapshot).unwrap();
        let snapshot = state
            .update_checked([threetone::input::InputEvent::Key {
                code: 65,
                state: threetone::input::ButtonState::Released,
            }])
            .unwrap();
        recording.record_frame(0.016, &snapshot).unwrap();
        recording
    }

    fn write_sample_replay_file(label: &str) -> (String, threetone::replay::ReplayRecording) {
        let path = temp_path(label);
        let recording = sample_replay_recording();
        let text = recording.to_ogon_string().unwrap();
        fs::write(&path, text).unwrap();
        (path, recording)
    }

    #[test]
    fn replay_inspect_reports_summary_for_valid_recording() {
        let (path, recording) = write_sample_replay_file("replay-inspect-ok.ogon");
        let result = run(&["replay-inspect".into(), path.clone()]);
        assert_eq!(exit_code_for(&result), 0);
        assert_eq!(result.unwrap(), CliExit::Success);
        // Summary is printed to stdout; command success + deterministic hash/validation path is exercised.
        assert_eq!(recording.len(), 2);
        assert!(recording.total_inputs() > 0);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn replay_verify_accepts_valid_recording() {
        let (path, _recording) = write_sample_replay_file("replay-verify-ok.ogon");
        let result = run(&["replay-verify".into(), path.clone()]);
        assert_eq!(exit_code_for(&result), 0);
        assert_eq!(result.unwrap(), CliExit::Success);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn replay_commands_reject_broken_ogon_json_missing_and_oversized_files() {
        let broken_path = temp_path("replay-broken.ogon");
        fs::write(&broken_path, "#!ogon version 1.0\n@data \"replay\" {").unwrap();
        for command in ["replay-inspect", "replay-verify"] {
            let result = run(&[command.into(), broken_path.clone()]);
            assert_eq!(exit_code_for(&result), 2, "{command} broken ogon");
            let error = result.unwrap_err();
            assert!(contains_cyrillic(&error), "{command}: {error}");
            assert!(
                error.contains("OGON") || error.contains("репле"),
                "{command}: {error}"
            );
        }
        let _ = fs::remove_file(&broken_path);

        let json_path = temp_path("replay.json.ogon");
        fs::write(&json_path, "{\"format\":\"3tone.qa.replay\"}").unwrap();
        for command in ["replay-inspect", "replay-verify"] {
            let result = run(&[command.into(), json_path.clone()]);
            assert_eq!(exit_code_for(&result), 2, "{command} json");
            let error = result.unwrap_err();
            assert!(contains_cyrillic(&error), "{command}: {error}");
            assert!(error.contains("JSON"), "{command}: {error}");
            assert!(error.contains("OGON"), "{command}: {error}");
        }
        let _ = fs::remove_file(&json_path);

        let missing_path = temp_path("replay-missing.ogon");
        for command in ["replay-inspect", "replay-verify"] {
            let result = run(&[command.into(), missing_path.clone()]);
            assert_eq!(exit_code_for(&result), 2, "{command} missing");
            let error = result.unwrap_err();
            assert!(contains_cyrillic(&error), "{command}: {error}");
            assert!(
                error.contains("не удалось прочитать файл реплея"),
                "{command}: {error}"
            );
        }

        let oversized_path = temp_path("replay-oversized.ogon");
        let file = fs::File::create(&oversized_path).unwrap();
        file.set_len((threetone::replay::MAX_REPLAY_SOURCE_BYTES as u64) + 1)
            .unwrap();
        drop(file);
        for command in ["replay-inspect", "replay-verify"] {
            let result = run(&[command.into(), oversized_path.clone()]);
            assert_eq!(exit_code_for(&result), 2, "{command} oversized");
            let error = result.unwrap_err();
            assert!(contains_cyrillic(&error), "{command}: {error}");
            assert!(error.contains("превышает лимит"), "{command}: {error}");
        }
        let _ = fs::remove_file(&oversized_path);
    }

    #[test]
    fn replay_commands_report_usage_for_wrong_arguments() {
        for args in [
            vec!["replay-inspect".to_string()],
            vec![
                "replay-inspect".to_string(),
                "a.ogon".to_string(),
                "b.ogon".to_string(),
            ],
            vec!["replay-verify".to_string()],
            vec![
                "replay-verify".to_string(),
                "a.ogon".to_string(),
                "b.ogon".to_string(),
            ],
        ] {
            let result = run(&args);
            assert_eq!(exit_code_for(&result), 2, "usage: {args:?}");
            let error = result.unwrap_err();
            assert!(error.contains("неизвестная команда") || error.contains("Использование"));
            assert!(contains_cyrillic(&error));
        }
    }

    #[test]
    fn cooks_project_through_cli_and_overwrites_atomically() {
        let project = CookTempDir::new("cli-cook-project");
        let out_dir = CookTempDir::new("cli-cook-out");
        write_cook_project(project.path());
        let output = out_dir.path().join("game.3pak");
        let args = vec![
            "cook".to_string(),
            project.path().display().to_string(),
            output.display().to_string(),
        ];
        assert_eq!(run(&args), Ok(CliExit::Success));
        let reader = PackReader::load_from_file(&output).unwrap();
        assert_eq!(reader.len(), 4);
        assert_eq!(reader.read_blob("assets/data.bin").unwrap(), b"payload");
        assert!(reader.contains("cook/manifest.ogon"));
        assert_eq!(
            reader.read_blob("project.ogon").unwrap(),
            cook_project_manifest_text().as_bytes()
        );
        let first = fs::read(&output).unwrap();
        assert!(cook_temp_files(out_dir.path()).is_empty());

        fs::write(
            project.path().join("assets").join("data.bin"),
            b"payload-updated",
        )
        .unwrap();
        assert_eq!(run(&args), Ok(CliExit::Success));
        let second = fs::read(&output).unwrap();
        assert_ne!(first, second);
        let reader = PackReader::load_from_file(&output).unwrap();
        assert_eq!(
            reader.read_blob("assets/data.bin").unwrap(),
            b"payload-updated"
        );
        assert_eq!(reader.len(), 4);
        assert!(cook_temp_files(out_dir.path()).is_empty());
    }

    #[test]
    fn cook_cli_reports_usage_and_project_errors() {
        for args in [
            vec!["cook".to_string()],
            vec!["cook".to_string(), temp_path("only-project")],
            vec![
                "cook".to_string(),
                "a".to_string(),
                "b".to_string(),
                "c".to_string(),
            ],
        ] {
            let result = run(&args);
            assert_eq!(exit_code_for(&result), 2);
            let error = result.unwrap_err();
            assert!(contains_cyrillic(&error));
        }

        let missing = CookTempDir::new("cli-cook-missing");
        let out_dir = CookTempDir::new("cli-cook-err-out");
        let output = out_dir.path().join("err.3pak");
        let result = run(&[
            "cook".into(),
            missing.path().display().to_string(),
            output.display().to_string(),
        ]);
        assert_eq!(exit_code_for(&result), 2);
        let error = result.unwrap_err();
        assert!(error.contains("cook"));
        assert!(error.contains("project.ogon"));
        assert!(contains_cyrillic(&error));
        assert!(!output.exists());
        assert!(cook_temp_files(out_dir.path()).is_empty());

        let json = CookTempDir::new("cli-cook-json");
        fs::write(
            json.path().join("project.ogon"),
            br#"{"format":"3tone.editor.project"}"#,
        )
        .unwrap();
        let result = run(&[
            "cook".into(),
            json.path().display().to_string(),
            output.display().to_string(),
        ]);
        assert_eq!(exit_code_for(&result), 2);
        let error = result.unwrap_err();
        assert!(error.contains("JSON"));
        assert!(error.contains("project.ogon"));
        assert!(contains_cyrillic(&error));
        assert!(!output.exists());
        assert!(cook_temp_files(out_dir.path()).is_empty());
    }

    #[test]
    fn cook_cli_rejects_symlink_escaping_project() {
        let project = CookTempDir::new("cli-cook-escape-project");
        let outside = CookTempDir::new("cli-cook-escape-outside");
        let out_dir = CookTempDir::new("cli-cook-escape-result");
        write_cook_project(project.path());
        let outside_file = outside.path().join("secret.txt");
        fs::write(&outside_file, b"secret").unwrap();
        let link = project.path().join("assets").join("escape.txt");
        if cli_create_file_symlink(&outside_file, &link).is_err() {
            // Symlink creation may require privileges on Windows; skip gracefully.
            return;
        }
        let output = out_dir.path().join("escape.3pak");
        let result = run(&[
            "cook".into(),
            project.path().display().to_string(),
            output.display().to_string(),
        ]);
        assert_eq!(exit_code_for(&result), 2);
        let error = result.unwrap_err();
        assert!(error.contains("небезопасный путь") || error.contains("симлинк"));
        assert!(contains_cyrillic(&error));
        assert!(!output.exists());
        assert!(cook_temp_files(out_dir.path()).is_empty());
    }
}
