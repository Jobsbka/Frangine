use std::env;
use std::fs;
use std::path::PathBuf;

use threetone::cga;
use threetone::cga_gpu::{
    render_png, CgaGpuCamera, CgaGpuMaterial, CgaGpuPlane, CgaGpuScene, CgaGpuSphere,
};
use threetone::platform_cuda;

fn print_usage() {
    eprintln!("Использование: cargo run --example cga_sphere_gpu -- [--out <путь_к_png>]");
}

fn parse_out_arg() -> Result<PathBuf, String> {
    let mut args = env::args().skip(1);
    let mut out: Option<PathBuf> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => {
                let value = args
                    .next()
                    .ok_or_else(|| "аргумент --out требует путь к PNG".to_owned())?;
                out = Some(PathBuf::from(value));
            }
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            other => {
                return Err(format!("неизвестный аргумент: {other}"));
            }
        }
    }
    if let Some(path) = out {
        return Ok(path);
    }
    let mut p = env::temp_dir();
    p.push("opencode");
    p.push("cga_sphere_gpu.png");
    Ok(p)
}

fn main() {
    let out_path = match parse_out_arg() {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("Ошибка аргументов: {msg}");
            print_usage();
            std::process::exit(2);
        }
    };

    match platform_cuda::cuda_probe() {
        Ok(devices) => {
            if devices.is_empty() {
                eprintln!("Ошибка: CUDA-устройство не найдено (RTX 3060 недоступна).");
                std::process::exit(2);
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
            std::process::exit(2);
        }
    }

    let mat_red = CgaGpuMaterial {
        color: [0.86, 0.18, 0.16],
        ambient: 0.08,
        diffuse: 0.78,
        specular: 0.30,
        shininess: 48.0,
    };
    let mat_green = CgaGpuMaterial {
        color: [0.18, 0.78, 0.32],
        ambient: 0.08,
        diffuse: 0.75,
        specular: 0.22,
        shininess: 36.0,
    };
    let mat_blue = CgaGpuMaterial {
        color: [0.20, 0.42, 0.92],
        ambient: 0.08,
        diffuse: 0.72,
        specular: 0.35,
        shininess: 64.0,
    };
    let mat_floor = CgaGpuMaterial {
        color: [0.72, 0.72, 0.74],
        ambient: 0.10,
        diffuse: 0.72,
        specular: 0.08,
        shininess: 16.0,
    };

    let s1 = match CgaGpuSphere::from_center_radius([-0.9, 0.6, 0.0], 0.6, mat_red) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Ошибка сцены: {e}");
            std::process::exit(2);
        }
    };

    // Вторая сфера: создана через embed_sphere и трансформирована CGA-версором (трансляция).
    let base = match CgaGpuSphere::from_embedded_point([0.0, 0.5, 0.0], 0.5, mat_green) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Ошибка сцены: {e}");
            std::process::exit(2);
        }
    };
    let translator = match cga::translator(1.1, 0.0, -0.4) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Ошибка CGA: {e}");
            std::process::exit(2);
        }
    };
    let s2 = match base.transformed(&translator) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Ошибка CGA-трансформации: {e}");
            std::process::exit(2);
        }
    };

    // Третья сфера: дилатация (CGA versor).
    let s3_base = match CgaGpuSphere::from_center_radius([0.1, 0.35, 1.2], 0.28, mat_blue) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Ошибка сцены: {e}");
            std::process::exit(2);
        }
    };
    let dilator = match cga::dilator(1.25) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Ошибка CGA: {e}");
            std::process::exit(2);
        }
    };
    let s3 = match s3_base.transformed(&dilator) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Ошибка CGA-трансформации: {e}");
            std::process::exit(2);
        }
    };

    let floor = match CgaGpuPlane::new([0.0, 1.0, 0.0], 0.0, mat_floor) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Ошибка сцены: {e}");
            std::process::exit(2);
        }
    };

    let scene = CgaGpuScene {
        camera: CgaGpuCamera {
            origin: [0.0, 1.2, 4.8],
            target: [0.0, 0.45, 0.0],
            up: [0.0, 1.0, 0.0],
            vfov_degrees: 42.0,
        },
        spheres: vec![s1, s2, s3],
        plane: Some(floor),
        light_dir: [-0.45, -1.0, -0.35],
        background: [0.07, 0.09, 0.13],
    };

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = fs::create_dir_all(parent) {
                eprintln!("Ошибка создания каталога {}: {e}", parent.display());
                std::process::exit(2);
            }
        }
    }

    let render = match render_png(960, 540, &scene, &out_path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Ошибка рендера CGA GPU: {e}");
            std::process::exit(2);
        }
    };

    let size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    println!("PNG: {}", out_path.display());
    println!("Размер: {}x{}, {} байт", render.width, render.height, size);
    println!("GPU: {}, driver {}", render.gpu_name, render.driver_version);
}
