use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

use threetone::cga_showcase::{
    render_animation, render_frame_png, Camera, ShowcaseConfig, DEFAULT_SPHERES,
};
use threetone::platform_cuda;

struct Args {
    width: u32,
    height: u32,
    spheres: usize,
    frames: u32,
    fps: u32,
    repeat: u32,
    out: PathBuf,
    out_dir: PathBuf,
}

fn print_usage() {
    eprintln!("Использование: cargo run --example cga_showcase -- [опции]");
    eprintln!("  --out <путь.png>      PNG для одиночного кадра (по умолчанию %TEMP%/opencode/cga_showcase.png)");
    eprintln!("  --out-dir <каталог>   Каталог кадров для анимации (по умолчанию %TEMP%/opencode/cga_showcase_frames)");
    eprintln!("  --width <n>           Ширина (по умолчанию 1920)");
    eprintln!("  --height <n>          Высота (по умолчанию 1080)");
    eprintln!("  --spheres <n>         Число сфер (по умолчанию {DEFAULT_SPHERES})");
    eprintln!("  --frames <n>          Число кадров анимации; >1 включает режим анимации");
    eprintln!("  --fps <n>             FPS для отчёта анимации (по умолчанию 60)");
    eprintln!("  --repeat <n>          Повторы одиночного рендера для замера (по умолчанию 1)");
    eprintln!("  --help                Показать справку");
}

fn default_out() -> PathBuf {
    let mut p = env::temp_dir();
    p.push("opencode");
    p.push("cga_showcase.png");
    p
}

fn default_out_dir() -> PathBuf {
    let mut p = env::temp_dir();
    p.push("opencode");
    p.push("cga_showcase_frames");
    p
}

fn parse_u32(name: &str, value: &str) -> Result<u32, String> {
    value
        .parse::<u32>()
        .map_err(|_| format!("некорректное значение для {name}: {value}"))
}

fn parse_usize(name: &str, value: &str) -> Result<usize, String> {
    value
        .parse::<usize>()
        .map_err(|_| format!("некорректное значение для {name}: {value}"))
}

fn parse_args() -> Result<Args, String> {
    let mut args = env::args().skip(1);
    let mut out = default_out();
    let mut out_dir = default_out_dir();
    let mut width: u32 = 1920;
    let mut height: u32 = 1080;
    let mut spheres: usize = DEFAULT_SPHERES;
    let mut frames: u32 = 1;
    let mut fps: u32 = 60;
    let mut repeat: u32 = 1;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => {
                let v = args
                    .next()
                    .ok_or_else(|| "аргумент --out требует путь".to_owned())?;
                out = PathBuf::from(v);
            }
            "--out-dir" => {
                let v = args
                    .next()
                    .ok_or_else(|| "аргумент --out-dir требует путь".to_owned())?;
                out_dir = PathBuf::from(v);
            }
            "--width" => {
                let v = args
                    .next()
                    .ok_or_else(|| "аргумент --width требует число".to_owned())?;
                width = parse_u32("--width", &v)?;
            }
            "--height" => {
                let v = args
                    .next()
                    .ok_or_else(|| "аргумент --height требует число".to_owned())?;
                height = parse_u32("--height", &v)?;
            }
            "--spheres" => {
                let v = args
                    .next()
                    .ok_or_else(|| "аргумент --spheres требует число".to_owned())?;
                spheres = parse_usize("--spheres", &v)?;
            }
            "--frames" => {
                let v = args
                    .next()
                    .ok_or_else(|| "аргумент --frames требует число".to_owned())?;
                frames = parse_u32("--frames", &v)?;
            }
            "--fps" => {
                let v = args
                    .next()
                    .ok_or_else(|| "аргумент --fps требует число".to_owned())?;
                fps = parse_u32("--fps", &v)?;
            }
            "--repeat" => {
                let v = args
                    .next()
                    .ok_or_else(|| "аргумент --repeat требует число".to_owned())?;
                repeat = parse_u32("--repeat", &v)?;
            }
            "--help" | "-h" => {
                print_usage();
                process::exit(0);
            }
            other => return Err(format!("неизвестный аргумент: {other}")),
        }
    }

    if repeat == 0 {
        return Err("аргумент --repeat должен быть >= 1".to_owned());
    }
    if fps == 0 {
        return Err("аргумент --fps должен быть >= 1".to_owned());
    }

    Ok(Args {
        width,
        height,
        spheres,
        frames,
        fps,
        repeat,
        out,
        out_dir,
    })
}

fn main() {
    let args = match parse_args() {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("Ошибка аргументов: {msg}");
            print_usage();
            process::exit(2);
        }
    };

    match platform_cuda::cuda_probe() {
        Ok(devices) => {
            if devices.is_empty() {
                eprintln!("Ошибка: CUDA-устройство не найдено (RTX 3060 недоступна).");
                process::exit(2);
            }
            let d = &devices[0];
            let driver = platform_cuda::cuda_driver_version().unwrap_or(-1);
            println!(
                "GPU: {} (sm_{}{}, драйвер {})",
                d.name, d.major, d.minor, driver
            );
        }
        Err(err) => {
            eprintln!("Ошибка: CUDA недоступна: {err}");
            process::exit(2);
        }
    }

    let cfg = ShowcaseConfig {
        width: args.width,
        height: args.height,
        sphere_count: args.spheres,
        frame_index: 0,
        frame_count: if args.frames == 0 { 1 } else { args.frames },
        camera: Camera {
            origin: [0.0, 0.85, 4.6],
            target: [0.0, -0.05, 0.0],
            up: [0.0, 1.0, 0.0],
            vfov_degrees: 42.0,
        },
        background: [0.03, 0.05, 0.09],
        light_dir: [-0.45, -1.0, -0.35],
    };

    if args.frames > 1 {
        println!(
            "Режим анимации: {}x{}, сфер={}, кадров={}, fps(отчёт)={}, каталог={}",
            cfg.width,
            cfg.height,
            cfg.sphere_count,
            args.frames,
            args.fps,
            args.out_dir.display()
        );
        let (records, summary) = match render_animation(&cfg, args.frames, &args.out_dir) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("Ошибка рендера анимации CGA: {err}");
                process::exit(2);
            }
        };
        println!("Кадры: {}", records.len());
        println!(
            "Итог: avg_kernel_ms={:.3} min_kernel_ms={:.3} max_kernel_ms={:.3} fps_экв={:.2} total_wall_ms={:.3}",
            summary.avg_kernel_ms,
            summary.min_kernel_ms,
            summary.max_kernel_ms,
            summary.fps_equivalent,
            summary.total_wall_ms
        );
        println!(
            "Пиксели/кадр={}, сфер(последний кадр)={}, sphere_tests/s(avg)={:.0}",
            summary.pixels, summary.spheres, summary.sphere_tests_per_sec_avg
        );
        if let Some(first) = records.first() {
            println!("Первый кадр: {}", first.path.display());
        }
        if let Some(last) = records.last() {
            println!("Последний кадр: {}", last.path.display());
            println!(
                "Последний кадр метрики: gpu_kernel_ms={:.3} gpu_total_ms={:.3} wall_ms={:.3} MPix/s={:.3} rays/s={:.0} tests/s={:.0} buffers={}B",
                last.report.gpu_kernel_ms,
                last.report.gpu_total_ms,
                last.report.wall_ms,
                last.report.mpix_per_sec,
                last.report.rays_per_sec,
                last.report.sphere_tests_per_sec,
                last.report.buffer_bytes
            );
        }
        println!("Примечание: MP4 не кодируется (ffmpeg не вызывается). Используйте PNG-последовательность frame_%05d.png.");
        return;
    }

    // Still mode
    if let Some(parent) = args.out.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = fs::create_dir_all(parent) {
                eprintln!("Ошибка создания каталога {}: {e}", parent.display());
                process::exit(2);
            }
        }
    }

    let mut last_report = None;
    let mut last_spheres = 0usize;
    for i in 0..args.repeat {
        let mut run_cfg = cfg.clone();
        run_cfg.frame_index = 0;
        run_cfg.frame_count = 1;
        let (report, spheres) = match render_frame_png(&run_cfg, &args.out) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("Ошибка рендера CGA-витрины: {err}");
                process::exit(2);
            }
        };
        last_spheres = spheres.len();
        println!(
            "Повтор {}/{}: gpu_kernel_ms={:.3} gpu_total_ms={:.3} wall_ms={:.3} MPix/s={:.3} rays/s={:.0} sphere_tests/s={:.0}",
            i + 1,
            args.repeat,
            report.gpu_kernel_ms,
            report.gpu_total_ms,
            report.wall_ms,
            report.mpix_per_sec,
            report.rays_per_sec,
            report.sphere_tests_per_sec
        );
        last_report = Some(report);
    }

    let report = match last_report {
        Some(r) => r,
        None => {
            eprintln!("Ошибка: рендер не выполнен");
            process::exit(2);
        }
    };
    let size = fs::metadata(&args.out).map(|m| m.len()).unwrap_or(0);
    println!("PNG: {}", args.out.display());
    println!("Размер файла: {} байт", size);
    println!(
        "Разрешение: {}x{} ({} пикселей), сфер: {}",
        report.width, report.height, report.pixels, last_spheres
    );
    println!(
        "GPU: {}, driver {}, buffers={}B",
        report.device_name, report.driver_version, report.buffer_bytes
    );
    println!(
        "Метрики: kernel={:.3} ms, total={:.3} ms, wall={:.3} ms, {:.3} MPix/s, {:.0} rays/s, {:.0} sphere_tests/s",
        report.gpu_kernel_ms,
        report.gpu_total_ms,
        report.wall_ms,
        report.mpix_per_sec,
        report.rays_per_sec,
        report.sphere_tests_per_sec
    );
}
