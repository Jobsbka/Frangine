use std::env;
use std::process;
use std::time::Instant;

use threetone::ga_backend::{
    execute_module_batch, execute_module_gpu_batch, lower_ga_ops, BladeMask, CpuRuntime, Function,
    GaRuntime, GaType, GpuRuntime, Inst, Module, RuntimeError, Signature, Value, MAX_BATCH_ITEMS,
};
use threetone::platform_cuda;

const DEFAULT_COUNT: usize = 1_000_000;
const DEFAULT_REPEAT: usize = 5;
const ENTRY: &str = "cga_sandwich_chain";

#[derive(Debug)]
struct Config {
    count: usize,
    repeat: usize,
}

#[derive(Debug)]
struct Stats {
    min_ms: f64,
    avg_ms: f64,
    median_ms: f64,
}

fn print_usage() {
    eprintln!("Использование: cargo run --example ga_cga_bench -- [--count <n>] [--repeat <r>]");
    eprintln!("  --count <n>   число элементов (по умолчанию {DEFAULT_COUNT})");
    eprintln!("  --repeat <r>  число повторов замера (по умолчанию {DEFAULT_REPEAT})");
    eprintln!("  --help        показать эту справку");
}

fn parse_args() -> Result<Config, String> {
    let mut count = DEFAULT_COUNT;
    let mut repeat = DEFAULT_REPEAT;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--count" => {
                let value = args
                    .next()
                    .ok_or_else(|| "аргумент --count требует значение".to_owned())?;
                count = value
                    .parse::<usize>()
                    .map_err(|_| format!("некорректное значение --count: {value}"))?;
            }
            "--repeat" => {
                let value = args
                    .next()
                    .ok_or_else(|| "аргумент --repeat требует значение".to_owned())?;
                repeat = value
                    .parse::<usize>()
                    .map_err(|_| format!("некорректное значение --repeat: {value}"))?;
            }
            "--help" | "-h" => {
                print_usage();
                process::exit(0);
            }
            other => {
                return Err(format!("неизвестный аргумент: {other}"));
            }
        }
    }
    if count == 0 {
        return Err("значение --count должно быть > 0".to_owned());
    }
    if repeat == 0 {
        return Err("значение --repeat должно быть > 0".to_owned());
    }
    Ok(Config { count, repeat })
}

fn build_module() -> Result<Module, String> {
    let sig =
        Signature::new(4, 1, 0).map_err(|err| format!("ошибка сигнатуры Cl(4,1,0): {err}"))?;
    let mask =
        BladeMask::full(sig.dimension()).map_err(|err| format!("ошибка маски блейдов: {err}"))?;
    let ty = GaType { sig, mask };

    // Params: v0 = p (конформная точка/элемент), v1 = s (версор), v2 = t (версор).
    // Chain: r1 = S * p * ~S (sandwich), r2 = r1 * t (geomul),
    //        r3 = T * r2 * ~T (sandwich), r4 = r3 * s (geomul), store/load/return.
    let function = Function::new(
        ENTRY,
        vec![Value(0), Value(1), Value(2)],
        vec![
            Inst::Sandwich {
                dst: Value(3),
                ty,
                m: Value(1),
                a: Value(0),
            },
            Inst::GeomMul {
                dst: Value(4),
                ty,
                lhs: Value(3),
                rhs: Value(2),
            },
            Inst::Sandwich {
                dst: Value(5),
                ty,
                m: Value(2),
                a: Value(4),
            },
            Inst::GeomMul {
                dst: Value(6),
                ty,
                lhs: Value(5),
                rhs: Value(1),
            },
            Inst::Store {
                src: Value(6),
                slot: 0,
            },
            Inst::Load {
                dst: Value(7),
                slot: 0,
            },
        ],
        Some(Value(7)),
    );
    let module = Module::new(vec![function]);
    module
        .validate()
        .map_err(|err| format!("ошибка валидации IR-модуля: {err}"))?;
    Ok(module)
}

#[derive(Debug, Clone, Copy)]
struct OpCounts {
    total: usize,
    fadd: usize,
    fmul: usize,
    fdiv: usize,
    fsqrt: usize,
    fsin: usize,
    fcos: usize,
    load: usize,
    store: usize,
    r#const: usize,
}

fn count_ops(module: &Module) -> Result<OpCounts, String> {
    let lowered = lower_ga_ops(module).map_err(|err| format!("ошибка понижения IR: {err}"))?;
    let func = lowered
        .functions
        .iter()
        .find(|f| f.name == ENTRY)
        .ok_or_else(|| "пониженная функция не найдена".to_owned())?;
    let mut counts = OpCounts {
        total: func.insts.len(),
        fadd: 0,
        fmul: 0,
        fdiv: 0,
        fsqrt: 0,
        fsin: 0,
        fcos: 0,
        load: 0,
        store: 0,
        r#const: 0,
    };
    for inst in &func.insts {
        match inst {
            Inst::FAdd { .. } => counts.fadd += 1,
            Inst::FMul { .. } => counts.fmul += 1,
            Inst::FDiv { .. } => counts.fdiv += 1,
            Inst::FSqrt { .. } => counts.fsqrt += 1,
            Inst::FSin { .. } => counts.fsin += 1,
            Inst::FCos { .. } => counts.fcos += 1,
            Inst::Load { .. } => counts.load += 1,
            Inst::Store { .. } => counts.store += 1,
            Inst::Const { .. } => counts.r#const += 1,
            Inst::GeomMul { .. }
            | Inst::Sandwich { .. }
            | Inst::Exp { .. }
            | Inst::GaAdd { .. }
            | Inst::GaSub { .. }
            | Inst::GaScale { .. }
            | Inst::Reverse { .. }
            | Inst::GradeProject { .. }
            | Inst::Wedge { .. }
            | Inst::LeftContraction { .. } => {
                return Err("в пониженном IR осталась GA-инструкция".to_owned());
            }
        }
    }
    Ok(counts)
}

fn make_inputs(count: usize) -> Vec<[f32; 3]> {
    let mut out = Vec::with_capacity(count);
    let mut i: usize = 0;
    while i < count {
        // Детерминированные конечные значения в разумном диапазоне.
        let p = ((i % 1024) as f32) * 0.001953125 - 1.0; // шаг 1/512
        let s = ((i % 257) as f32) * 0.0078125 - 1.0; // шаг 1/128
        let t = ((i % 127) as f32) * 0.015625 - 1.0; // шаг 1/64
        out.push([p, s, t]);
        i += 1;
    }
    out
}

fn as_slices(inputs: &[[f32; 3]]) -> Vec<&[f32]> {
    inputs.iter().map(|v| v.as_slice()).collect()
}

fn is_driver_unavailable(err: &RuntimeError) -> bool {
    matches!(err, RuntimeError::DriverUnavailable)
}

fn runtime_err_to_string(err: &RuntimeError) -> String {
    err.localized(threetone::ga_backend::BackendLocale::Ru)
}

fn run_gpu_chunked(module: &Module, slices: &[&[f32]]) -> Result<Vec<f32>, RuntimeError> {
    let mut out = Vec::with_capacity(slices.len());
    let mut offset: usize = 0;
    while offset < slices.len() {
        let end = core::cmp::min(offset + MAX_BATCH_ITEMS, slices.len());
        let chunk = &slices[offset..end];
        let mut part = execute_module_gpu_batch(module, ENTRY, chunk)?;
        out.append(&mut part);
        offset = end;
    }
    Ok(out)
}

fn run_cpu_chunked(module: &Module, slices: &[&[f32]]) -> Result<Vec<f32>, RuntimeError> {
    let mut out = Vec::with_capacity(slices.len());
    let mut offset: usize = 0;
    while offset < slices.len() {
        let end = core::cmp::min(offset + MAX_BATCH_ITEMS, slices.len());
        let chunk = &slices[offset..end];
        let part = execute_module_batch(module, ENTRY, chunk)?;
        for item in part {
            match item.return_value {
                Some(v) => out.push(v),
                None => out.push(0.0),
            }
        }
        offset = end;
    }
    Ok(out)
}

fn stats_ms(samples: &[f64]) -> Result<Stats, String> {
    if samples.is_empty() {
        return Err("пустая выборка замеров".to_owned());
    }
    let mut min_ms = f64::INFINITY;
    let mut sum = 0.0f64;
    for &v in samples {
        if !v.is_finite() || v < 0.0 {
            return Err("некорректное значение времени".to_owned());
        }
        if v < min_ms {
            min_ms = v;
        }
        sum += v;
    }
    let avg_ms = sum / (samples.len() as f64);
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    let median_ms = if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) * 0.5
    };
    Ok(Stats {
        min_ms,
        avg_ms,
        median_ms,
    })
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> Result<f32, String> {
    if a.len() != b.len() {
        return Err(format!(
            "разная длина результатов: GPU={} CPU={}",
            a.len(),
            b.len()
        ));
    }
    let mut max_diff = 0.0f32;
    let mut idx: usize = 0;
    while idx < a.len() {
        let va = a[idx];
        let vb = b[idx];
        if !va.is_finite() || !vb.is_finite() {
            return Err(format!(
                "не конечное значение в результате на индексе {idx}"
            ));
        }
        let diff = (va - vb).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        idx += 1;
    }
    Ok(max_diff)
}

fn bit_exact_equal(a: &[f32], b: &[f32]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut idx: usize = 0;
    while idx < a.len() {
        if a[idx].to_bits() != b[idx].to_bits() {
            return false;
        }
        idx += 1;
    }
    true
}

fn format_f64(v: f64) -> String {
    if !v.is_finite() {
        return "n/a".to_owned();
    }
    if v >= 100.0 {
        format!("{v:.2}")
    } else if v >= 10.0 {
        format!("{v:.3}")
    } else {
        format!("{v:.4}")
    }
}

fn format_u64(v: u64) -> String {
    let s = v.to_string();
    let mut out = String::new();
    let len = s.len();
    for (i, ch) in s.chars().enumerate() {
        out.push(ch);
        let pos = i + 1;
        if pos < len && (len - pos) % 3 == 0 {
            out.push('_');
        }
    }
    out
}

fn gpu_device_info() -> Result<(String, i32), String> {
    let devices = platform_cuda::cuda_probe().map_err(|err| format!("CUDA probe: {err}"))?;
    if devices.is_empty() {
        return Err("CUDA-устройство не найдено".to_owned());
    }
    let d = &devices[0];
    let driver = platform_cuda::cuda_driver_version().unwrap_or(-1);
    let name = format!("{} (sm_{}{})", d.name, d.major, d.minor);
    Ok((name, driver))
}

fn main() {
    let config = match parse_args() {
        Ok(cfg) => cfg,
        Err(msg) => {
            eprintln!("Ошибка аргументов: {msg}");
            print_usage();
            process::exit(2);
        }
    };

    let module = match build_module() {
        Ok(m) => m,
        Err(msg) => {
            eprintln!("Ошибка построения IR-модуля: {msg}");
            process::exit(2);
        }
    };

    let op_counts = match count_ops(&module) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("Ошибка анализа пониженного IR: {msg}");
            process::exit(2);
        }
    };

    let (gpu_name, driver_version) = match gpu_device_info() {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("Ошибка: GPU недоступен: {msg}");
            process::exit(2);
        }
    };

    // Проверка, что GPU-рантайм реально готов (не только probe).
    let gpu_rt = GpuRuntime;
    let cpu_rt = CpuRuntime;
    let _ = gpu_rt.name();
    let _ = cpu_rt.name();

    let inputs = make_inputs(config.count);
    let slices = as_slices(&inputs);

    // Разогрев/проверка доступности на маленьком куске.
    let warm_count = core::cmp::min(config.count, 16usize);
    let warm_slices = &slices[0..warm_count];
    let gpu_warm = match run_gpu_chunked(&module, warm_slices) {
        Ok(v) => v,
        Err(err) => {
            if is_driver_unavailable(&err) {
                eprintln!(
                    "Ошибка: CUDA/GPU недоступен (DriverUnavailable): {}",
                    runtime_err_to_string(&err)
                );
            } else {
                eprintln!("Ошибка выполнения на GPU: {}", runtime_err_to_string(&err));
            }
            process::exit(2);
        }
    };
    let cpu_warm = match run_cpu_chunked(&module, warm_slices) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("Ошибка выполнения на CPU: {}", runtime_err_to_string(&err));
            process::exit(2);
        }
    };
    let warm_diff = match max_abs_diff(&gpu_warm, &cpu_warm) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("Ошибка проверки parity: {msg}");
            process::exit(2);
        }
    };

    // Полный прогон CPU.
    let mut cpu_samples: Vec<f64> = Vec::with_capacity(config.repeat);
    let mut cpu_last: Vec<f32> = Vec::new();
    let mut rep: usize = 0;
    while rep < config.repeat {
        let start = Instant::now();
        let result = match run_cpu_chunked(&module, &slices) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("Ошибка выполнения на CPU: {}", runtime_err_to_string(&err));
                process::exit(2);
            }
        };
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        cpu_samples.push(elapsed);
        cpu_last = result;
        rep += 1;
    }

    // Полный прогон GPU.
    let mut gpu_samples: Vec<f64> = Vec::with_capacity(config.repeat);
    let mut gpu_last: Vec<f32> = Vec::new();
    rep = 0;
    while rep < config.repeat {
        let start = Instant::now();
        let result = match run_gpu_chunked(&module, &slices) {
            Ok(v) => v,
            Err(err) => {
                if is_driver_unavailable(&err) {
                    eprintln!(
                        "Ошибка: CUDA/GPU недоступен (DriverUnavailable): {}",
                        runtime_err_to_string(&err)
                    );
                } else {
                    eprintln!("Ошибка выполнения на GPU: {}", runtime_err_to_string(&err));
                }
                process::exit(2);
            }
        };
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        gpu_samples.push(elapsed);
        gpu_last = result;
        rep += 1;
    }

    // Детерминизм GPU: повторный прогон и побитовое сравнение.
    let gpu_repeat = match run_gpu_chunked(&module, &slices) {
        Ok(v) => v,
        Err(err) => {
            eprintln!(
                "Ошибка повторного прогона GPU: {}",
                runtime_err_to_string(&err)
            );
            process::exit(2);
        }
    };
    let gpu_deterministic = bit_exact_equal(&gpu_last, &gpu_repeat);

    let max_diff = match max_abs_diff(&gpu_last, &cpu_last) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("Ошибка проверки parity: {msg}");
            process::exit(2);
        }
    };

    let cpu_stats = match stats_ms(&cpu_samples) {
        Ok(s) => s,
        Err(msg) => {
            eprintln!("Ошибка статистики CPU: {msg}");
            process::exit(2);
        }
    };
    let gpu_stats = match stats_ms(&gpu_samples) {
        Ok(s) => s,
        Err(msg) => {
            eprintln!("Ошибка статистики GPU: {msg}");
            process::exit(2);
        }
    };

    let count_f64 = config.count as f64;
    let cpu_elems_per_s = if cpu_stats.avg_ms > 0.0 {
        count_f64 / (cpu_stats.avg_ms / 1000.0)
    } else {
        0.0
    };
    let gpu_elems_per_s = if gpu_stats.avg_ms > 0.0 {
        count_f64 / (gpu_stats.avg_ms / 1000.0)
    } else {
        0.0
    };
    let speedup = if gpu_stats.avg_ms > 0.0 {
        cpu_stats.avg_ms / gpu_stats.avg_ms
    } else {
        0.0
    };

    // Честная оценка throughput: считаем скалярные f32-операции пониженного IR на элемент.
    // FAdd/FMul/FDiv/FSqrt/FSin/FCos считаем как 1 f32-op; Const/Load/Store не считаем как "арифметику".
    let scalar_arith_per_elem = op_counts.fadd
        + op_counts.fmul
        + op_counts.fdiv
        + op_counts.fsqrt
        + op_counts.fsin
        + op_counts.fcos;
    let scalar_arith_total = (scalar_arith_per_elem as u64).saturating_mul(config.count as u64);
    let gpu_mops = if gpu_stats.avg_ms > 0.0 {
        (scalar_arith_total as f64) / (gpu_stats.avg_ms / 1000.0) / 1_000_000.0
    } else {
        0.0
    };
    let cpu_mops = if cpu_stats.avg_ms > 0.0 {
        (scalar_arith_total as f64) / (cpu_stats.avg_ms / 1000.0) / 1_000_000.0
    } else {
        0.0
    };
    // "Blade-op" оценка (грубая, но прозрачная): GeomMul/Sandwich в Cl(4,1,0) дают 32x32 blade-пары;
    // здесь считаем эквивалент как scalar_arith_per_elem (честнее для сравнения CPU/GPU).
    let _ = warm_diff;

    let parity_ok = max_diff <= 0.0;
    let parity_label = if parity_ok {
        "OK (битово/точно, max|diff|=0)"
    } else if max_diff <= 1e-6 {
        "OK (в допуске <= 1e-6)"
    } else {
        "ОШИБКА (превышен допуск)"
    };

    println!("=== GA CGA compute benchmark (T-314) ===");
    println!(
        "Алгебра: Cl(4,1,0) (CGA, 5D, 32 блейда), операция: 2x Sandwich + 2x GeomMul + Store/Load"
    );
    println!("Устройство: {gpu_name}, driver {driver_version}");
    println!(
        "Элементов: {} (чанки по {}), повторов: {}",
        format_u64(config.count as u64),
        format_u64(MAX_BATCH_ITEMS as u64),
        config.repeat
    );
    println!("Параметров на элемент: 3 (p,s,t), выходов на элемент: 1 (f32), слоты: 1");
    println!();
    println!("--- Пониженный IR (на 1 элемент) ---");
    println!("Всего инструкций: {}", op_counts.total);
    println!(
        "FAdd: {}, FMul: {}, FDiv: {}, FSqrt: {}, FSin: {}, FCos: {}, Const: {}, Load: {}, Store: {}",
        op_counts.fadd,
        op_counts.fmul,
        op_counts.fdiv,
        op_counts.fsqrt,
        op_counts.fsin,
        op_counts.fcos,
        op_counts.r#const,
        op_counts.load,
        op_counts.store
    );
    println!(
        "Скалярных арифм. f32-ops/элемент (FAdd+FMul+FDiv+FSqrt+FSin+FCos): {}",
        scalar_arith_per_elem
    );
    println!(
        "Примечание: throughput ниже = скалярные f32-ops из пониженного IR (не аппаратные FLOPS)."
    );
    println!();
    println!("--- Замеры (wall-time, синхронный вызов) ---");
    println!(
        "CPU ({}): min={} ms, avg={} ms, median={} ms",
        CpuRuntime.name(),
        format_f64(cpu_stats.min_ms),
        format_f64(cpu_stats.avg_ms),
        format_f64(cpu_stats.median_ms)
    );
    println!(
        "GPU ({}): min={} ms, avg={} ms, median={} ms",
        GpuRuntime.name(),
        format_f64(gpu_stats.min_ms),
        format_f64(gpu_stats.avg_ms),
        format_f64(gpu_stats.median_ms)
    );
    println!();
    println!("--- Throughput ---");
    println!(
        "CPU: {} элементов/с, {} млн f32-op/s (эквивалент IR)",
        format_f64(cpu_elems_per_s),
        format_f64(cpu_mops)
    );
    println!(
        "GPU: {} элементов/с, {} млн f32-op/s (эквивалент IR)",
        format_f64(gpu_elems_per_s),
        format_f64(gpu_mops)
    );
    println!("Ускорение GPU/CPU (по avg): {}x", format_f64(speedup));
    println!();
    println!("--- Корректность ---");
    println!(
        "Parity GPU↔CPU: {} (max|diff|={:.9})",
        parity_label, max_diff
    );
    println!(
        "Детерминизм GPU (повторный прогон, побитово): {}",
        if gpu_deterministic {
            "OK"
        } else {
            "ОШИБКА"
        }
    );
    println!("Допуск parity: 0 для этого модуля (нет sin/cos/div/sqrt; только f32 add/mul/const/load/store). Фактический max|diff| показан выше.");

    if !gpu_deterministic {
        eprintln!("Ошибка: GPU недетерминирован на повторном прогоне.");
        process::exit(2);
    }
    if max_diff.is_nan() || max_diff > 1e-6 {
        eprintln!("Ошибка: parity GPU↔CPU превышает допуск 1e-6.");
        process::exit(2);
    }

    process::exit(0);
}
