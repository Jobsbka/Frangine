use std::env;
use std::time::Instant;

use threetone::cga_tissue::{
    build_grid_tissue, build_uv_sphere_tissue, dilator_deformer, rotator_deformer, TissueError,
};

struct Args {
    mode: String,
    steps: u32,
    nodes_per_side: usize,
    help: bool,
}

fn print_help() {
    println!("cga_tissue - R&D прототип CGA ткани/soft-body (T-088)");
    println!();
    println!("Использование:");
    println!(
        "  cargo run --example cga_tissue -- [--mode grid|sphere] [--steps N] [--nodes N] [--help]"
    );
    println!();
    println!("Опции:");
    println!("  --mode   grid или sphere (по умолчанию: grid)");
    println!("  --steps  Количество шагов симуляции (по умолчанию: 240)");
    println!("  --nodes  Размер сетки N x N или детализация сферы (по умолчанию: 10)");
    println!("  --help   Показать эту справку");
}

fn parse_u32(name: &str, value: &str) -> Result<u32, String> {
    value
        .parse::<u32>()
        .map_err(|_| format!("Некорректное значение для {name}: '{value}'"))
}

fn parse_usize(name: &str, value: &str) -> Result<usize, String> {
    value
        .parse::<usize>()
        .map_err(|_| format!("Некорректное значение для {name}: '{value}'"))
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        mode: "grid".to_string(),
        steps: 240,
        nodes_per_side: 10,
        help: false,
    };
    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                args.help = true;
            }
            "--mode" => {
                let value = it
                    .next()
                    .ok_or_else(|| "Отсутствует значение для --mode".to_string())?;
                args.mode = value;
            }
            "--steps" => {
                let value = it
                    .next()
                    .ok_or_else(|| "Отсутствует значение для --steps".to_string())?;
                args.steps = parse_u32("--steps", &value)?;
            }
            "--nodes" => {
                let value = it
                    .next()
                    .ok_or_else(|| "Отсутствует значение для --nodes".to_string())?;
                args.nodes_per_side = parse_usize("--nodes", &value)?;
            }
            _ => {
                return Err(format!("Неизвестный аргумент: {arg}"));
            }
        }
    }
    Ok(args)
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    if args.help {
        print_help();
        return Ok(());
    }
    if args.steps == 0 {
        return Err("Число шагов должно быть > 0".to_string());
    }
    if args.nodes_per_side < 3 {
        return Err("Число узлов/размер должен быть >= 3".to_string());
    }

    let dt = 1.0_f32 / 120.0;
    let iterations = 8_u32;
    let mut sim = match args.mode.as_str() {
        "grid" => build_grid_tissue(
            args.nodes_per_side,
            args.nodes_per_side,
            0.1,
            1.0,
            true,
            [0.0, -9.81, 0.0],
            dt,
            iterations,
        )
        .map_err(format_tissue_error)?,
        "sphere" => {
            let segments = args.nodes_per_side.max(6);
            let rings = (args.nodes_per_side / 2).max(3);
            build_uv_sphere_tissue(segments, rings, 1.0, 1.0, [0.0, -2.0, 0.0], dt, iterations)
                .map_err(format_tissue_error)?
        }
        other => {
            return Err(format!(
                "Неизвестный режим '{other}'. Ожидается grid или sphere"
            ));
        }
    };

    let start = Instant::now();
    for step in 0..args.steps {
        sim.step().map_err(format_tissue_error)?;

        // Animated local CGA deformers (deterministic function of step index).
        let t = step as f32;
        let phase = (t * 0.05).sin();
        let center = [0.45 + phase * 0.1, -0.35, 0.0];
        let angle = 0.03 * (t * 0.03).cos();
        let rot = rotator_deformer(center, [0.0, 1.0, 0.0], angle, 0.35, 0.35, 0.02)
            .map_err(format_tissue_error)?;
        sim.apply_cga_deformer(&rot).map_err(format_tissue_error)?;

        let pulse = 1.0 + 0.03 * (t * 0.04).sin();
        let dil =
            dilator_deformer(center, pulse, 0.25, 0.25, 0.015).map_err(format_tissue_error)?;
        sim.apply_cga_deformer(&dil).map_err(format_tissue_error)?;
    }
    let elapsed = start.elapsed();
    let total_ms = elapsed.as_secs_f64() * 1000.0;
    let ms_per_step = if args.steps == 0 {
        0.0
    } else {
        total_ms / f64::from(args.steps)
    };

    let stats = sim.stats();
    let energies = sim.energies().map_err(format_tissue_error)?;
    let hash = sim.determinism_hash();

    println!("T-088 CGA tissue prototype (R&D)");
    println!("mode={}", args.mode);
    println!("steps={}", stats.step_count);
    println!("nodes={}", stats.node_count);
    println!("links={}", stats.link_count);
    println!("triangles={}", stats.triangle_count);
    println!("ms_total={:.3}", total_ms);
    println!("ms_per_step={:.4}", ms_per_step);
    println!("max_stretch={:.6}", stats.max_stretch);
    println!("max_area_error={:.6}", stats.max_area_error);
    println!("kinetic={:.6}", energies.kinetic);
    println!("spring_potential={:.6}", energies.spring_potential);
    println!("total_mechanical={:.6}", energies.total_mechanical);
    println!("total_area={:.6}", energies.total_area);
    println!("signed_volume={:.6}", energies.signed_volume);
    println!("determinism_hash={:016x}", hash);

    Ok(())
}

fn format_tissue_error(err: TissueError) -> String {
    format!("Ошибка симуляции ткани: {err}")
}

fn main() {
    match run() {
        Ok(()) => {}
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(2);
        }
    }
}
