//! CGA beer showcase: deterministic carbonated bubbles (CGA sphere primitives,
//! collisions + merging) rendered analytically on NVIDIA CUDA/PTX.
//!
//! Usage:
//!   cargo run --example cga_beer -- [--out <png>] [--width <n>] [--height <n>]
//!       [--frames <n>] [--out-dir <dir>] [--warm <steps>] [--seed <n>] [--help]

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use threetone::cga_beer::{
    render_animation, render_frame_png, BeerConfig, BeerRenderConfig, BeerSim, MAX_DIMENSION,
};

struct Args {
    out: PathBuf,
    out_dir: PathBuf,
    width: u32,
    height: u32,
    frames: u32,
    warm: u32,
    seed: u64,
}

fn print_usage() {
    println!(
        "Использование: cargo run --example cga_beer -- [опции]\n\
         \n\
         Опции:\n\
         \x20 --out <png>         путь PNG для одиночного кадра (по умолчанию %TEMP%/opencode/cga_beer.png)\n\
         \x20 --width <n>         ширина кадра (по умолчанию 1280)\n\
         \x20 --height <n>        высота кадра (по умолчанию 720)\n\
         \x20 --frames <n>        число кадров анимации (>1 включает режим серии PNG)\n\
         \x20 --out-dir <dir>     каталог для кадров (по умолчанию %TEMP%/opencode/cga_beer_frames)\n\
         \x20 --warm <steps>      предварительная прокрутка симуляции (по умолчанию 40 шагов)\n\
         \x20 --seed <n>          зерно симуляции (по умолчанию 0xBEE72027)\n\
         \x20 --help              показать эту справку"
    );
}

fn parse_args() -> Result<Args, String> {
    let temp = env::temp_dir().join("opencode");
    let mut args = Args {
        out: temp.join("cga_beer.png"),
        out_dir: temp.join("cga_beer_frames"),
        width: 1280,
        height: 720,
        frames: 1,
        warm: 40,
        seed: 0xBEE7_2027,
    };
    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                print_usage();
                return Err(String::new());
            }
            "--out" => {
                let value = it.next().ok_or("аргумент --out требует путь")?;
                if value.is_empty() {
                    return Err("аргумент --out требует непустой путь".to_owned());
                }
                args.out = PathBuf::from(value);
            }
            "--out-dir" => {
                let value = it.next().ok_or("аргумент --out-dir требует путь")?;
                if value.is_empty() {
                    return Err("аргумент --out-dir требует непустой путь".to_owned());
                }
                args.out_dir = PathBuf::from(value);
            }
            "--width" => args.width = parse_u32(it.next(), "--width")?,
            "--height" => args.height = parse_u32(it.next(), "--height")?,
            "--frames" => args.frames = parse_u32(it.next(), "--frames")?,
            "--warm" => args.warm = parse_u32(it.next(), "--warm")?,
            "--seed" => {
                let value = it.next().ok_or("аргумент --seed требует число")?;
                args.seed = value
                    .parse::<u64>()
                    .map_err(|e| format!("некорректное значение --seed '{value}': {e}"))?;
            }
            other => return Err(format!("неизвестный аргумент: {other}")),
        }
    }
    if args.width == 0
        || args.height == 0
        || args.width > MAX_DIMENSION
        || args.height > MAX_DIMENSION
    {
        return Err(format!(
            "размеры должны быть в диапазоне [1, {MAX_DIMENSION}]"
        ));
    }
    Ok(args)
}

fn parse_u32(value: Option<String>, name: &str) -> Result<u32, String> {
    let raw = value.ok_or_else(|| format!("аргумент {name} требует число"))?;
    raw.parse::<u32>()
        .map_err(|e| format!("некорректное значение {name} '{raw}': {e}"))
}

fn run() -> Result<(), String> {
    let args = match parse_args() {
        Ok(args) => args,
        Err(msg) => {
            if msg.is_empty() {
                return Ok(());
            }
            return Err(msg);
        }
    };
    let sim_cfg = BeerConfig {
        seed: args.seed,
        ..BeerConfig::default()
    };
    let mut sim = BeerSim::new(sim_cfg).map_err(|e| e.to_string())?;
    for _ in 0..args.warm {
        let _ = sim.step().map_err(|e| e.to_string())?;
    }
    let render_cfg = BeerRenderConfig {
        width: args.width,
        height: args.height,
        ..BeerRenderConfig::default()
    };
    if args.frames > 1 {
        let (records, summary) =
            render_animation(&mut sim, &render_cfg, args.frames, &args.out_dir)
                .map_err(|e| e.to_string())?;
        let first = records
            .first()
            .map(|r| r.report.clone())
            .ok_or("нет отрендеренных кадров")?;
        println!(
            "GPU: {} (драйвер {})",
            first.device_name, first.driver_version
        );
        println!(
            "Анимация пива: {}x{}, кадров={}, каталог={}",
            summary.width,
            summary.height,
            summary.frames,
            args.out_dir.display()
        );
        println!(
            "Метрики: avg_kernel_ms={:.3} min={:.3} max={:.3} fps_экв={:.1} total_wall_ms={:.1}",
            summary.avg_kernel_ms,
            summary.min_kernel_ms,
            summary.max_kernel_ms,
            summary.fps_equivalent,
            summary.total_wall_ms
        );
        println!(
            "Симуляция: avg_spheres={:.1}, слияний={}, лопнуло={}, пузырьков сейчас={}",
            summary.avg_spheres,
            summary.merges_total,
            summary.pops_total,
            sim.bubbles().len()
        );
        println!("Кадры: {}", records.len());
    } else {
        let report = render_frame_png(&sim, &render_cfg, &args.out).map_err(|e| e.to_string())?;
        let size = std::fs::metadata(&args.out).map(|m| m.len()).unwrap_or(0);
        println!(
            "GPU: {} (драйвер {})",
            report.device_name, report.driver_version
        );
        println!(
            "Кадр: {}x{}, пикселей={}, сфер={} (пузырьков={}, пены={})",
            report.width,
            report.height,
            report.pixels,
            report.sphere_count,
            report.bubble_count,
            report.foam_count
        );
        println!(
            "Метрики: kernel={:.3} ms, total={:.3} ms, {:.2} MPix/s, sphere-tests/s={:.0}, buffers={} B",
            report.gpu_kernel_ms,
            report.gpu_total_ms,
            report.mpix_per_sec,
            report.sphere_tests_per_sec,
            report.buffer_bytes
        );
        println!(
            "Симуляция: пузырьков={}, слияний={}, лопнуло={}",
            sim.bubbles().len(),
            sim.total_merges(),
            sim.total_pops()
        );
        println!("PNG: {}", args.out.display());
        println!("Размер файла: {size} байт");
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("Ошибка: {msg}");
            ExitCode::from(2)
        }
    }
}
