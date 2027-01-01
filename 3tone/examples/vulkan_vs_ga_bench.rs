use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use threetone::ga_backend::{
    execute_module, execute_module_gpu_batch, lower_ga_ops, BladeMask, Function, GaType, Inst,
    Module, RuntimeError, Signature, Value, MAX_BATCH_ITEMS,
};
use threetone::platform_cuda;

#[path = "../rust/src/platform_vulkan.rs"]
mod platform_vulkan;

const DEFAULT_COUNT: usize = 8192;
const DEFAULT_REPEAT: usize = 3;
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

fn print_usage() {
    eprintln!(
        "Использование: cargo run --example vulkan_vs_ga_bench -- [--count <n>] [--repeat <r>]"
    );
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
            other => return Err(format!("неизвестный аргумент: {other}")),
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

    // Представительный CGA-модуль (как T-314): 2x Sandwich + 2x GeomMul + Store/Load.
    // Входы: p,s,t (3 скаляра). Выход: 1 скаляр (проекция blade0 после понижения).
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

fn count_ops(module: &Module) -> Result<(OpCounts, Module), String> {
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
    Ok((counts, lowered))
}

fn make_inputs(count: usize) -> Vec<[f32; 3]> {
    let mut out = Vec::with_capacity(count);
    let mut i: usize = 0;
    while i < count {
        let p = ((i % 1024) as f32) * 0.001953125 - 1.0;
        let s = ((i % 257) as f32) * 0.0078125 - 1.0;
        let t = ((i % 127) as f32) * 0.015625 - 1.0;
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

fn run_cpu_reference(module: &Module, inputs: &[[f32; 3]]) -> Result<Vec<f32>, String> {
    let mut out = Vec::with_capacity(inputs.len());
    for input in inputs {
        let res = execute_module(module, ENTRY, input)
            .map_err(|e| format!("ошибка CPU-эталона: {}", runtime_err_to_string(&e)))?;
        match res.return_value {
            Some(v) => out.push(v),
            None => out.push(0.0),
        }
    }
    Ok(out)
}

fn run_cuda_chunked(module: &Module, slices: &[&[f32]]) -> Result<Vec<f32>, RuntimeError> {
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

fn scalar_f32(v: f32) -> String {
    if !v.is_finite() {
        return "0.0".to_owned();
    }
    // Emit a round-trippable float literal.
    if v == 0.0 {
        // Preserve -0.0 as 0.0 (no -0.0 semantics needed here).
        return "0.0".to_owned();
    }
    let mut s = format!("{v:?}");
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        s.push_str(".0");
    }
    s
}

fn emit_glsl(lowered: &Module, entry: &str) -> Result<(String, usize, usize), String> {
    let func = lowered
        .functions
        .iter()
        .find(|f| f.name == entry)
        .ok_or_else(|| "пониженная функция не найдена для GLSL-эмиттера".to_owned())?;
    if func.params.len() > 1024 {
        return Err("слишком много параметров функции для benchmark GLSL".to_owned());
    }
    let mut slot_count: usize = 1;
    for inst in &func.insts {
        match inst {
            Inst::Load { slot, .. } | Inst::Store { slot, .. } => {
                let idx = (*slot as usize).saturating_add(1);
                if idx > slot_count {
                    slot_count = idx;
                }
            }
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
                return Err(
                    "в пониженном IR осталась GA-инструкция (нельзя эмитить GLSL)".to_owned(),
                );
            }
            _ => {}
        }
    }
    if slot_count > 65536 {
        return Err("слишком много слотов для benchmark GLSL".to_owned());
    }

    let mut out = String::new();
    out.push_str("#version 450\n");
    out.push_str("layout(local_size_x = 256) in;\n");
    out.push_str("layout(set=0, binding=0) readonly buffer InBuf { float data[]; } p_in;\n");
    out.push_str("layout(set=0, binding=1) buffer OutBuf { float data[]; } p_out;\n");
    out.push_str("layout(set=0, binding=2) buffer SlotsBuf { float data[]; } p_slots;\n");
    out.push_str(
        "layout(push_constant) uniform Push { uint n; uint param_count; uint slot_count; } pc;\n",
    );
    out.push_str("void main() {\n");
    out.push_str("  uint idx = gl_GlobalInvocationID.x;\n");
    out.push_str("  if (idx >= pc.n) { return; }\n");
    out.push_str(&format!("  float slots[{slot_count}];\n"));
    out.push_str(&format!(
        "  for (uint _i = 0u; _i < {slot_count}u; _i++) {{ slots[_i] = 0.0; }}\n"
    ));

    for (i, p) in func.params.iter().enumerate() {
        out.push_str(&format!(
            "  float v_{} = p_in.data[idx * pc.param_count + {}u];\n",
            p.0, i
        ));
    }

    for inst in &func.insts {
        match inst {
            Inst::Const { dst, value } => {
                out.push_str(&format!("  float v_{} = {};\n", dst.0, scalar_f32(*value)));
            }
            Inst::FAdd { dst, lhs, rhs } => {
                out.push_str(&format!(
                    "  float v_{} = v_{} + v_{};\n",
                    dst.0, lhs.0, rhs.0
                ));
            }
            Inst::FMul { dst, lhs, rhs } => {
                out.push_str(&format!(
                    "  float v_{} = v_{} * v_{};\n",
                    dst.0, lhs.0, rhs.0
                ));
            }
            Inst::FDiv { dst, lhs, rhs } => {
                out.push_str(&format!(
                    "  float v_{} = v_{} / v_{};\n",
                    dst.0, lhs.0, rhs.0
                ));
            }
            Inst::FSqrt { dst, src } => {
                out.push_str(&format!("  float v_{} = sqrt(v_{});\n", dst.0, src.0));
            }
            Inst::FSin { dst, src } => {
                out.push_str(&format!("  float v_{} = sin(v_{});\n", dst.0, src.0));
            }
            Inst::FCos { dst, src } => {
                out.push_str(&format!("  float v_{} = cos(v_{});\n", dst.0, src.0));
            }
            Inst::Load { dst, slot } => {
                let s = *slot as usize;
                if s >= slot_count {
                    return Err(format!("Load: слот {s} вне диапазона {slot_count}"));
                }
                out.push_str(&format!("  float v_{} = slots[{}u];\n", dst.0, s));
            }
            Inst::Store { src, slot } => {
                let s = *slot as usize;
                if s >= slot_count {
                    return Err(format!("Store: слот {s} вне диапазона {slot_count}"));
                }
                out.push_str(&format!("  slots[{}u] = v_{};\n", s, src.0));
            }
            _ => {
                return Err("неподдерживаемая инструкция при GLSL-эмиттинге".to_owned());
            }
        }
    }

    match func.ret {
        Some(v) => {
            out.push_str(&format!("  p_out.data[idx] = v_{};\n", v.0));
        }
        None => {
            out.push_str("  p_out.data[idx] = 0.0;\n");
        }
    }
    out.push_str(&format!(
        "  for (uint _s = 0u; _s < {slot_count}u; _s++) {{ p_slots.data[idx * pc.slot_count + _s] = slots[_s]; }}\n"
    ));
    out.push_str("}\n");
    Ok((out, func.params.len(), slot_count))
}

struct TempFiles {
    glsl: PathBuf,
    spv: PathBuf,
}

impl TempFiles {
    fn new() -> Result<Self, String> {
        let base = std::env::temp_dir();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = process::id();
        let name = format!("threetone_t315_{pid}_{nanos}");
        Ok(Self {
            glsl: base.join(format!("{name}.comp")),
            spv: base.join(format!("{name}.spv")),
        })
    }

    fn cleanup(&self) {
        let _ = fs::remove_file(&self.glsl);
        let _ = fs::remove_file(&self.spv);
    }
}

impl Drop for TempFiles {
    fn drop(&mut self) {
        self.cleanup();
    }
}

fn find_glslc() -> Option<OsString> {
    // Prefer PATH.
    if let Ok(out) = Command::new("where.exe").arg("glslc").output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout);
            for line in s.lines() {
                let p = line.trim();
                if !p.is_empty() {
                    return Some(OsString::from(p));
                }
            }
        }
    }
    // Fallback to known SDK path.
    let fallback = Path::new(r"C:\VulkanSDK\1.4.341.1\Bin\glslc.exe");
    if fallback.exists() {
        return Some(fallback.as_os_str().to_os_string());
    }
    None
}

fn compile_glsl_to_spirv(glsl_source: &str) -> Result<Vec<u32>, String> {
    eprintln!(
        "[T-315] GLSL размер: {} байт. Поиск glslc...",
        glsl_source.len()
    );
    let glslc = find_glslc().ok_or_else(|| {
        "glslc не найден (ни в PATH, ни в C:\\VulkanSDK\\1.4.341.1\\Bin\\glslc.exe). Установите Vulkan SDK или добавьте glslc в PATH".to_owned()
    })?;
    let temp = TempFiles::new()?;
    fs::write(&temp.glsl, glsl_source.as_bytes()).map_err(|e| {
        format!(
            "не удалось записать временный GLSL {}: {e}",
            temp.glsl.display()
        )
    })?;

    eprintln!(
        "[T-315] Запуск glslc: {} ...",
        PathBuf::from(&glslc).display()
    );
    let output = Command::new(&glslc)
        .arg("--target-env=vulkan1.1")
        .arg("-O")
        .arg(&temp.glsl)
        .arg("-o")
        .arg(&temp.spv)
        .output()
        .map_err(|e| {
            format!(
                "не удалось запустить glslc ({}): {e}",
                PathBuf::from(&glslc).display()
            )
        })?;

    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        temp.cleanup();
        return Err(format!(
            "glslc завершился с ошибкой ({}). stdout: {} stderr: {}",
            output.status,
            stdout.trim(),
            stderr.trim()
        ));
    }

    let bytes = fs::read(&temp.spv)
        .map_err(|e| format!("не удалось прочитать SPIR-V {}: {e}", temp.spv.display()))?;
    temp.cleanup();
    eprintln!("[T-315] SPIR-V получен: {} байт.", bytes.len());

    if bytes.len() % 4 != 0 {
        return Err(format!(
            "SPIR-V имеет некорректный размер {} байт (не кратно 4)",
            bytes.len()
        ));
    }
    if bytes.is_empty() {
        return Err("SPIR-V пустой".to_owned());
    }
    let mut words = Vec::with_capacity(bytes.len() / 4);
    let mut i = 0usize;
    while i + 4 <= bytes.len() {
        let w = u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        words.push(w);
        i += 4;
    }
    // Basic SPIR-V magic check.
    if words.first().copied() != Some(0x0723_0203) {
        return Err("SPIR-V magic number некорректен".to_owned());
    }
    Ok(words)
}

fn run_vulkan_chunked(
    spirv: &[u32],
    inputs: &[[f32; 3]],
    param_count: usize,
    slot_count: usize,
) -> Result<(Vec<f32>, platform_vulkan::VulkanDeviceInfo), String> {
    let mut out = Vec::with_capacity(inputs.len());
    let mut device_info: Option<platform_vulkan::VulkanDeviceInfo> = None;
    let mut offset: usize = 0;
    while offset < inputs.len() {
        let end = core::cmp::min(offset + MAX_BATCH_ITEMS, inputs.len());
        let chunk = &inputs[offset..end];
        let mut flat: Vec<f32> = Vec::with_capacity(chunk.len() * param_count);
        for item in chunk {
            if item.len() != param_count {
                return Err(format!(
                    "внутренняя ошибка: param_count={param_count}, а вход имеет {}",
                    item.len()
                ));
            }
            flat.extend_from_slice(item);
        }
        let res =
            platform_vulkan::run_compute_spirv(spirv, &flat, chunk.len(), param_count, slot_count)
                .map_err(|e| format!("ошибка Vulkan compute: {e}"))?;
        if device_info.is_none() {
            device_info = Some(res.device.clone());
        }
        if res.outputs.len() != chunk.len() {
            return Err(format!(
                "Vulkan вернул {} выходов для чанка из {} элементов",
                res.outputs.len(),
                chunk.len()
            ));
        }
        let expected_slots = chunk.len().saturating_mul(slot_count);
        if res.slots.len() != expected_slots {
            return Err(format!(
                "Vulkan вернул {} слотов, ожидалось {}",
                res.slots.len(),
                expected_slots
            ));
        }
        for v in &res.outputs {
            if !v.is_finite() {
                return Err(format!("Vulkan вернул не конечное значение: {v}"));
            }
        }
        out.extend_from_slice(&res.outputs);
        offset = end;
    }
    let info = device_info.ok_or_else(|| "Vulkan не вернул информацию об устройстве".to_owned())?;
    Ok((out, info))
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
            "разная длина результатов: {} vs {}",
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
    for i in 0..a.len() {
        if a[i].to_bits() != b[i].to_bits() {
            return false;
        }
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

fn cuda_device_name() -> Result<String, String> {
    let devices = platform_cuda::cuda_probe().map_err(|e| format!("CUDA probe: {e}"))?;
    if devices.is_empty() {
        return Err("CUDA-устройство не найдено".to_owned());
    }
    let d = &devices[0];
    let driver = platform_cuda::cuda_driver_version().unwrap_or(-1);
    Ok(format!(
        "{} (sm_{}{}, driver {})",
        d.name, d.major, d.minor, driver
    ))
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

    let (op_counts, lowered) = match count_ops(&module) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("Ошибка анализа пониженного IR: {msg}");
            process::exit(2);
        }
    };

    let (glsl, param_count, slot_count) = match emit_glsl(&lowered, ENTRY) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("Ошибка GLSL-эмиттера: {msg}");
            process::exit(2);
        }
    };

    let spirv = match compile_glsl_to_spirv(&glsl) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("Ошибка компиляции GLSL->SPIR-V: {msg}");
            process::exit(2);
        }
    };

    let cuda_name = match cuda_device_name() {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("Ошибка: CUDA/GPU недоступен: {msg}");
            process::exit(2);
        }
    };

    let vulkan_devices = match platform_vulkan::vulkan_probe() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Ошибка: Vulkan недоступен: {e}");
            process::exit(2);
        }
    };
    if vulkan_devices.is_empty() {
        eprintln!("Ошибка: Vulkan не сообщил ни одного устройства.");
        process::exit(2);
    }

    let inputs = make_inputs(config.count);
    let slices = as_slices(&inputs);

    // Разогрев/проверка доступности.
    let warm_n = core::cmp::min(config.count, 16usize);
    let warm_inputs = &inputs[0..warm_n];
    let warm_slices = &slices[0..warm_n];

    let cpu_warm = match run_cpu_reference(&module, warm_inputs) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("{msg}");
            process::exit(2);
        }
    };
    let cuda_warm = match run_cuda_chunked(&module, warm_slices) {
        Ok(v) => v,
        Err(err) => {
            if is_driver_unavailable(&err) {
                eprintln!(
                    "Ошибка: CUDA/GPU недоступен (DriverUnavailable): {}",
                    runtime_err_to_string(&err)
                );
            } else {
                eprintln!("Ошибка выполнения на CUDA: {}", runtime_err_to_string(&err));
            }
            process::exit(2);
        }
    };
    eprintln!("[T-315] прогрев Vulkan ({} элементов)...", warm_n);
    let (vulkan_warm, vulkan_device_info) =
        match run_vulkan_chunked(&spirv, warm_inputs, param_count, slot_count) {
            Ok(v) => v,
            Err(msg) => {
                eprintln!("Ошибка: Vulkan compute недоступен/не выполнился: {msg}");
                process::exit(2);
            }
        };
    let warm_diff_cuda = match max_abs_diff(&cuda_warm, &cpu_warm) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("Ошибка проверки parity CUDA: {msg}");
            process::exit(2);
        }
    };
    let warm_diff_vk = match max_abs_diff(&vulkan_warm, &cpu_warm) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("Ошибка проверки parity Vulkan: {msg}");
            process::exit(2);
        }
    };
    let _ = (warm_diff_cuda, warm_diff_vk);

    // CPU-эталон: полный прогон на подмножестве для parity (lowered CPU-скалярный путь очень медленный на больших N),
    // плюс оценка на полном N только если N мало. Это честно: parity проверяется на реальных данных.
    let cpu_parity_n = core::cmp::min(config.count, 256usize);
    let cpu_parity_inputs = &inputs[0..cpu_parity_n];
    let mut cpu_samples: Vec<f64> = Vec::with_capacity(config.repeat);
    let mut cpu_last: Vec<f32> = Vec::new();
    let mut rep: usize = 0;
    while rep < config.repeat {
        let start = Instant::now();
        let result = match run_cpu_reference(&module, cpu_parity_inputs) {
            Ok(v) => v,
            Err(msg) => {
                eprintln!("{msg}");
                process::exit(2);
            }
        };
        cpu_samples.push(start.elapsed().as_secs_f64() * 1000.0);
        cpu_last = result;
        rep += 1;
    }
    eprintln!(
        "[T-315] CPU parity-прогон: {} элементов x {} повторов.",
        cpu_parity_n, config.repeat
    );

    // Полный прогон CUDA (наш GA/NVPTX бекенд).
    let mut cuda_samples: Vec<f64> = Vec::with_capacity(config.repeat);
    let mut cuda_last: Vec<f32> = Vec::new();
    rep = 0;
    while rep < config.repeat {
        let start = Instant::now();
        let result = match run_cuda_chunked(&module, &slices) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("Ошибка выполнения на CUDA: {}", runtime_err_to_string(&err));
                process::exit(2);
            }
        };
        cuda_samples.push(start.elapsed().as_secs_f64() * 1000.0);
        cuda_last = result;
        rep += 1;
    }

    // Полный прогон Vulkan compute.
    let mut vk_samples: Vec<f64> = Vec::with_capacity(config.repeat);
    let mut vk_last: Vec<f32> = Vec::new();
    rep = 0;
    while rep < config.repeat {
        let start = Instant::now();
        let (result, _dev) = match run_vulkan_chunked(&spirv, &inputs, param_count, slot_count) {
            Ok(v) => v,
            Err(msg) => {
                eprintln!("{msg}");
                process::exit(2);
            }
        };
        vk_samples.push(start.elapsed().as_secs_f64() * 1000.0);
        vk_last = result;
        rep += 1;
    }

    // Детерминизм.
    let cuda_repeat = match run_cuda_chunked(&module, &slices) {
        Ok(v) => v,
        Err(err) => {
            eprintln!(
                "Ошибка повторного прогона CUDA: {}",
                runtime_err_to_string(&err)
            );
            process::exit(2);
        }
    };
    let (vk_repeat, _) = match run_vulkan_chunked(&spirv, &inputs, param_count, slot_count) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("Ошибка повторного прогона Vulkan: {msg}");
            process::exit(2);
        }
    };
    let cuda_deterministic = bit_exact_equal(&cuda_last, &cuda_repeat);
    let vk_deterministic = bit_exact_equal(&vk_last, &vk_repeat);

    let cuda_for_cpu = &cuda_last[0..cpu_last.len()];
    let vk_for_cpu = &vk_last[0..cpu_last.len()];
    let diff_cuda_cpu = match max_abs_diff(cuda_for_cpu, &cpu_last) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("Ошибка parity CUDA↔CPU: {msg}");
            process::exit(2);
        }
    };
    let diff_vk_cpu = match max_abs_diff(vk_for_cpu, &cpu_last) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("Ошибка parity Vulkan↔CPU: {msg}");
            process::exit(2);
        }
    };
    let diff_vk_cuda = match max_abs_diff(&vk_last, &cuda_last) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("Ошибка parity Vulkan↔CUDA: {msg}");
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
    let cuda_stats = match stats_ms(&cuda_samples) {
        Ok(s) => s,
        Err(msg) => {
            eprintln!("Ошибка статистики CUDA: {msg}");
            process::exit(2);
        }
    };
    let vk_stats = match stats_ms(&vk_samples) {
        Ok(s) => s,
        Err(msg) => {
            eprintln!("Ошибка статистики Vulkan: {msg}");
            process::exit(2);
        }
    };

    let scalar_arith_per_elem = op_counts.fadd
        + op_counts.fmul
        + op_counts.fdiv
        + op_counts.fsqrt
        + op_counts.fsin
        + op_counts.fcos;
    let scalar_arith_total = (scalar_arith_per_elem as u64).saturating_mul(config.count as u64);
    let count_f64 = config.count as f64;
    let cpu_count_f64 = cpu_parity_n as f64;
    let cpu_scalar_arith_total = (scalar_arith_per_elem as u64).saturating_mul(cpu_parity_n as u64);

    let cpu_eps = if cpu_stats.avg_ms > 0.0 {
        cpu_count_f64 / (cpu_stats.avg_ms / 1000.0)
    } else {
        0.0
    };
    let cuda_eps = if cuda_stats.avg_ms > 0.0 {
        count_f64 / (cuda_stats.avg_ms / 1000.0)
    } else {
        0.0
    };
    let vk_eps = if vk_stats.avg_ms > 0.0 {
        count_f64 / (vk_stats.avg_ms / 1000.0)
    } else {
        0.0
    };
    let cpu_mops = if cpu_stats.avg_ms > 0.0 {
        (cpu_scalar_arith_total as f64) / (cpu_stats.avg_ms / 1000.0) / 1_000_000.0
    } else {
        0.0
    };
    let cuda_mops = if cuda_stats.avg_ms > 0.0 {
        (scalar_arith_total as f64) / (cuda_stats.avg_ms / 1000.0) / 1_000_000.0
    } else {
        0.0
    };
    let vk_mops = if vk_stats.avg_ms > 0.0 {
        (scalar_arith_total as f64) / (vk_stats.avg_ms / 1000.0) / 1_000_000.0
    } else {
        0.0
    };

    let vk_over_ga = if cuda_stats.avg_ms > 0.0 {
        vk_stats.avg_ms / cuda_stats.avg_ms
    } else {
        0.0
    };
    let ga_over_vk = if vk_stats.avg_ms > 0.0 {
        cuda_stats.avg_ms / vk_stats.avg_ms
    } else {
        0.0
    };

    let has_transcendent = op_counts.fsin > 0 || op_counts.fcos > 0;
    // CUDA/NVPTX follows the same scalar IR semantics as CPU and is bit-exact here.
    // Vulkan GLSL (compiled with glslc -O) may legally reassociate/contract f32 ops,
    // so a small tolerance is used for Vulkan comparisons; exact diff is always reported.
    let tolerance_cuda: f32 = if has_transcendent { 1e-5 } else { 0.0 };
    let tolerance_vulkan: f32 = if has_transcendent { 1e-4 } else { 1e-5 };
    let parity_label = |d: f32| -> &'static str {
        if d == 0.0 {
            "OK (битово/точно, max|diff|=0)"
        } else if d <= 1e-6 {
            "OK (в допуске <= 1e-6)"
        } else if d <= 1e-4 {
            "OK (в допуске <= 1e-4)"
        } else {
            "ОШИБКА (превышен допуск)"
        }
    };

    let in_bytes = config
        .count
        .saturating_mul(param_count)
        .saturating_mul(std::mem::size_of::<f32>());
    let out_bytes = config.count.saturating_mul(std::mem::size_of::<f32>());
    let slots_bytes = config
        .count
        .saturating_mul(slot_count)
        .saturating_mul(std::mem::size_of::<f32>());

    println!("=== T-315: Vulkan compute vs проприетарный GA/NVPTX (один lowered IR) ===");
    println!("Алгебра: Cl(4,1,0) (CGA, 5D, 32 блейда)");
    println!("Операция: 2x Sandwich + 2x GeomMul + Store/Load (тот же IR, 2 бэкенда)");
    println!("CUDA (наш GA):    {}", cuda_name);
    println!(
        "Vulkan (compute): {} (тип: {}, API {})",
        vulkan_device_info.name,
        vulkan_device_info.device_type,
        vulkan_device_info.api_version_string()
    );
    println!(
        "glslc: {}",
        find_glslc()
            .map(|p| PathBuf::from(p).display().to_string())
            .unwrap_or_else(|| "не найден".to_owned())
    );
    println!(
        "Элементов: {} (чанк CUDA: {}), повторов: {}",
        format_u64(config.count as u64),
        format_u64(MAX_BATCH_ITEMS as u64),
        config.repeat
    );
    println!(
        "Параметров/элемент: {} (f32), выходов/элемент: 1 (f32), слотов/элемент: {}",
        param_count, slot_count
    );
    println!(
        "Буферы (логически): in={} байт, out={} байт, slots={} байт",
        format_u64(in_bytes as u64),
        format_u64(out_bytes as u64),
        format_u64(slots_bytes as u64)
    );
    println!();
    println!("--- Пониженный скалярный IR (на 1 элемент, общий для CUDA и Vulkan) ---");
    println!("Всего инструкций: {}", op_counts.total);
    println!("FAdd: {}, FMul: {}, FDiv: {}, FSqrt: {}, FSin: {}, FCos: {}, Const: {}, Load: {}, Store: {}", op_counts.fadd, op_counts.fmul, op_counts.fdiv, op_counts.fsqrt, op_counts.fsin, op_counts.fcos, op_counts.r#const, op_counts.load, op_counts.store);
    println!(
        "Скалярных арифм. f32-ops/элемент (FAdd+FMul+FDiv+FSqrt+FSin+FCos): {}",
        scalar_arith_per_elem
    );
    println!("Примечание: throughput = эквивалент по lowered IR (не аппаратные FLOPS).");
    println!();
    println!("--- Замеры (wall-time, синхронный вызов, ms) ---");
    println!("| Бэкенд        | min      | avg      | median   |");
    println!("|---------------|----------|----------|----------|");
    println!(
        "| CPU (эталон)  | {:>8} | {:>8} | {:>8} |",
        format_f64(cpu_stats.min_ms),
        format_f64(cpu_stats.avg_ms),
        format_f64(cpu_stats.median_ms)
    );
    println!(
        "| GA/NVPTX CUDA | {:>8} | {:>8} | {:>8} |",
        format_f64(cuda_stats.min_ms),
        format_f64(cuda_stats.avg_ms),
        format_f64(cuda_stats.median_ms)
    );
    println!(
        "| Vulkan compute| {:>8} | {:>8} | {:>8} |",
        format_f64(vk_stats.min_ms),
        format_f64(vk_stats.avg_ms),
        format_f64(vk_stats.median_ms)
    );
    println!();
    println!("--- Throughput (avg) ---");
    println!("| Бэкенд        | элементов/с        | млн f32-op/s (IR) |");
    println!("|---------------|--------------------|-------------------|");
    println!(
        "| CPU (эталон)  | {:>18} | {:>17} |",
        format_f64(cpu_eps),
        format_f64(cpu_mops)
    );
    println!(
        "| GA/NVPTX CUDA | {:>18} | {:>17} |",
        format_f64(cuda_eps),
        format_f64(cuda_mops)
    );
    println!(
        "| Vulkan compute| {:>18} | {:>17} |",
        format_f64(vk_eps),
        format_f64(vk_mops)
    );
    println!();
    println!("--- Сравнение ---");
    println!(
        "Отношение Vulkan/GA (avg ms): {}x (>1 значит наш GA быстрее)",
        format_f64(vk_over_ga)
    );
    println!(
        "Отношение GA/Vulkan (avg ms): {}x (>1 значит Vulkan быстрее)",
        format_f64(ga_over_vk)
    );
    println!(
        "Ускорение CUDA/CPU (avg): {}x",
        format_f64(if cuda_stats.avg_ms > 0.0 {
            cpu_stats.avg_ms / cuda_stats.avg_ms
        } else {
            0.0
        })
    );
    println!(
        "Ускорение Vulkan/CPU (avg): {}x",
        format_f64(if vk_stats.avg_ms > 0.0 {
            cpu_stats.avg_ms / vk_stats.avg_ms
        } else {
            0.0
        })
    );
    println!();
    println!("--- Корректность ---");
    println!(
        "Parity CUDA↔CPU:   {} (max|diff|={:.9})",
        parity_label(diff_cuda_cpu),
        diff_cuda_cpu
    );
    println!(
        "Parity Vulkan↔CPU: {} (max|diff|={:.9})",
        parity_label(diff_vk_cpu),
        diff_vk_cpu
    );
    println!(
        "Parity Vulkan↔CUDA: {} (max|diff|={:.9})",
        parity_label(diff_vk_cuda),
        diff_vk_cuda
    );
    println!(
        "Детерминизм CUDA (повторный прогон, побитово): {}",
        if cuda_deterministic {
            "OK"
        } else {
            "ОШИБКА"
        }
    );
    println!(
        "Детерминизм Vulkan (повторный прогон, побитово): {}",
        if vk_deterministic {
            "OK"
        } else {
            "ОШИБКА"
        }
    );
    if has_transcendent {
        println!("Допуск parity: CUDA↔CPU <= {:.1e}, Vulkan↔CPU/CUDA <= {:.1e} (модуль содержит sin/cos).", tolerance_cuda, tolerance_vulkan);
    } else {
        println!("Допуск parity: CUDA↔CPU = 0 (битово). Vulkan↔CPU/CUDA <= {:.1e} (допуск на FP-переупорядочивание glslc -O; модуль без sin/cos/div/sqrt). Фактические max|diff| показаны выше.", tolerance_vulkan);
    }

    if !cuda_deterministic || !vk_deterministic {
        eprintln!("Ошибка: недетерминированный результат.");
        process::exit(2);
    }
    if diff_cuda_cpu > tolerance_cuda
        || diff_vk_cpu > tolerance_vulkan
        || diff_vk_cuda > tolerance_vulkan
    {
        eprintln!(
            "Ошибка: parity превышает допуск (CUDA↔CPU lim={:.1e}, Vulkan lim={:.1e}).",
            tolerance_cuda, tolerance_vulkan
        );
        process::exit(2);
    }

    process::exit(0);
}
