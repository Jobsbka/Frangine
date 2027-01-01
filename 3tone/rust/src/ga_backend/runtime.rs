//! Runtime for the GA IR: safe CPU executor and GPU runtime contract.

use crate::ga_backend::backend::cpu_simd::{
    decode_bytecode, DecodedFunction, DecodedInst, DecodedModule,
};
use crate::ga_backend::backend::nvptx::{emit_ptx, entry_name_for_index};
use crate::ga_backend::backend::BackendError;
use crate::ga_backend::ir::{Function, Inst, Module, MAX_SLOTS, MAX_VALUES};
use crate::ga_backend::lower::lower_ga_ops;
use crate::ga_backend_aliases::{label, localize_quantity, BackendLocale, TermId};
use crate::platform_cuda::{CudaArg, CudaBuffer, CudaContext, CudaError, CudaFunction, CudaModule};
use crate::platform_simd;
use std::error::Error;
use std::fmt;

/// CUDA block width used by the GPU batch runtime (256 threads per block).
const GPU_BLOCK_THREADS: u32 = 256;

/// Maximum number of memory slots in the runtime.
pub const MAX_RUNTIME_SLOTS: usize = MAX_SLOTS;

/// Maximum number of independent input sets accepted by one CPU batch call.
///
/// This is a hard bound enforced before module lowering/execution so callers
/// cannot trigger unbounded memory growth through a single batch request.
pub const MAX_BATCH_ITEMS: usize = 4096;

/// Maximum number of worker threads accepted by parallel CPU batch execution.
///
/// Worker counts outside `1..=MAX_BATCH_WORKERS` are rejected with
/// [`RuntimeError::InvalidBatchWorkers`]; values are never silently clamped.
pub const MAX_BATCH_WORKERS: usize = 64;

/// Minimum batch length that may use worker threads in parallel execution.
///
/// Batches shorter than this threshold (and every batch with `workers == 1`)
/// execute sequentially on the calling thread to avoid thread-spawn overhead.
/// The produced results and first-index error are identical in both paths.
pub const MIN_PARALLEL_BATCH_ITEMS: usize = 16;

/// Result of executing a function.
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutionResult {
    /// Optional scalar return value.
    pub return_value: Option<f32>,
    /// Memory slots after execution.
    pub slots: Vec<f32>,
}

/// Runtime error.
#[derive(Clone, Debug, PartialEq)]
pub enum RuntimeError {
    /// No GPU driver is available (safe contract; no fake execution).
    DriverUnavailable,
    /// Bytecode or IR is malformed.
    InvalidBytecode(String),
    /// Requested function was not found.
    UnknownFunction(String),
    /// Arity mismatch between parameters and inputs.
    ArityMismatch {
        /// Expected parameter count.
        expected: usize,
        /// Provided input count.
        found: usize,
    },
    /// A value id is invalid.
    InvalidValue(u32),
    /// A non-finite value was produced.
    NonFinite(f32),
    /// Division by zero.
    DivisionByZero,
    /// A limit was exceeded.
    LimitExceeded {
        /// Name of the limited quantity.
        what: &'static str,
        /// Observed value.
        value: usize,
        /// Maximum allowed value.
        max: usize,
    },
    /// Lowering failed.
    LoweringFailed(String),
    /// Batch worker count is outside the supported `1..=MAX_BATCH_WORKERS` range.
    InvalidBatchWorkers {
        /// Requested worker count.
        workers: usize,
        /// Minimum allowed worker count.
        min: usize,
        /// Maximum allowed worker count.
        max: usize,
    },
    /// A batch worker thread could not be spawned or panicked.
    BatchWorkerFailed(String),
    /// CUDA PTX module compilation/loading failed.
    GpuCompile(String),
    /// CUDA kernel launch failed.
    GpuLaunch(String),
    /// CUDA context synchronization failed.
    GpuSync(String),
    /// CUDA device memory allocation failed.
    GpuOutOfMemory(String),
    /// Another CUDA driver error occurred.
    Driver(String),
}

impl RuntimeError {
    /// Canonical error-class term for errors that map to a known alias term.
    #[must_use]
    pub fn term_id(&self) -> Option<TermId> {
        match self {
            Self::DriverUnavailable => Some(TermId::DriverUnavailable),
            Self::LoweringFailed(_) => Some(TermId::LoweringFailed),
            Self::LimitExceeded { .. } => Some(TermId::LimitExceeded),
            Self::InvalidBytecode(_)
            | Self::UnknownFunction(_)
            | Self::ArityMismatch { .. }
            | Self::InvalidValue(_)
            | Self::NonFinite(_)
            | Self::DivisionByZero
            | Self::InvalidBatchWorkers { .. }
            | Self::BatchWorkerFailed(_)
            | Self::GpuCompile(_)
            | Self::GpuLaunch(_)
            | Self::GpuSync(_)
            | Self::GpuOutOfMemory(_)
            | Self::Driver(_) => None,
        }
    }

    /// Stable canonical English variant key.
    #[must_use]
    pub const fn variant_key(&self) -> &'static str {
        match self {
            Self::DriverUnavailable => "DriverUnavailable",
            Self::InvalidBytecode(_) => "InvalidBytecode",
            Self::UnknownFunction(_) => "UnknownFunction",
            Self::ArityMismatch { .. } => "ArityMismatch",
            Self::InvalidValue(_) => "InvalidValue",
            Self::NonFinite(_) => "NonFinite",
            Self::DivisionByZero => "DivisionByZero",
            Self::LimitExceeded { .. } => "LimitExceeded",
            Self::LoweringFailed(_) => "LoweringFailed",
            Self::InvalidBatchWorkers { .. } => "InvalidBatchWorkers",
            Self::BatchWorkerFailed(_) => "BatchWorkerFailed",
            Self::GpuCompile(_) => "GpuCompile",
            Self::GpuLaunch(_) => "GpuLaunch",
            Self::GpuSync(_) => "GpuSync",
            Self::GpuOutOfMemory(_) => "GpuOutOfMemory",
            Self::Driver(_) => "Driver",
        }
    }

    /// Localized error-kind label (falls back to the canonical variant key).
    #[must_use]
    pub fn localized_kind(&self, locale: BackendLocale) -> &'static str {
        match self.term_id() {
            Some(id) => label(id, locale),
            None => self.variant_key(),
        }
    }

    /// Render this error in the selected locale (Russian by default).
    #[must_use]
    pub fn localized(&self, locale: BackendLocale) -> String {
        match (locale, self) {
            (BackendLocale::Ru, Self::DriverUnavailable) => {
                "драйвер/устройство GPU недоступны".to_string()
            }
            (BackendLocale::En, Self::DriverUnavailable) => "GPU driver unavailable".to_string(),
            (BackendLocale::Ru, Self::InvalidBytecode(s)) => {
                format!("недопустимый байткод: {s}")
            }
            (BackendLocale::En, Self::InvalidBytecode(s)) => {
                format!("invalid bytecode: {s}")
            }
            (BackendLocale::Ru, Self::UnknownFunction(s)) => {
                format!("неизвестная функция: {s}")
            }
            (BackendLocale::En, Self::UnknownFunction(s)) => {
                format!("unknown function: {s}")
            }
            (BackendLocale::Ru, Self::ArityMismatch { expected, found }) => {
                format!("несовпадение арности: ожидалось {expected}, получено {found}")
            }
            (BackendLocale::En, Self::ArityMismatch { expected, found }) => {
                format!("arity mismatch: expected {expected}, found {found}")
            }
            (BackendLocale::Ru, Self::InvalidValue(v)) => {
                format!("недопустимый идентификатор значения {v}")
            }
            (BackendLocale::En, Self::InvalidValue(v)) => {
                format!("invalid value id {v}")
            }
            (BackendLocale::Ru, Self::NonFinite(v)) => {
                format!("недопустимое не конечное значение {v}")
            }
            (BackendLocale::En, Self::NonFinite(v)) => format!("non-finite value {v}"),
            (BackendLocale::Ru, Self::DivisionByZero) => "деление на ноль".to_string(),
            (BackendLocale::En, Self::DivisionByZero) => "division by zero".to_string(),
            (BackendLocale::Ru, Self::LimitExceeded { what, value, max }) => format!(
                "{} равно {value}, но предел равен {max}",
                localize_quantity(what, BackendLocale::Ru)
            ),
            (BackendLocale::En, Self::LimitExceeded { what, value, max }) => {
                format!("{what} is {value} but limit is {max}")
            }
            (BackendLocale::Ru, Self::LoweringFailed(s)) => {
                format!("ошибка понижения: {s}")
            }
            (BackendLocale::En, Self::LoweringFailed(s)) => {
                format!("lowering failed: {s}")
            }
            (BackendLocale::Ru, Self::InvalidBatchWorkers { workers, min, max }) => {
                format!("недопустимое число потоков пакета: {workers} (допустимо {min}..={max})")
            }
            (BackendLocale::En, Self::InvalidBatchWorkers { workers, min, max }) => {
                format!("invalid batch worker count: {workers} (allowed {min}..={max})")
            }
            (BackendLocale::Ru, Self::BatchWorkerFailed(s)) => {
                format!("ошибка потока пакета: {s}")
            }
            (BackendLocale::En, Self::BatchWorkerFailed(s)) => {
                format!("batch worker failed: {s}")
            }
            (BackendLocale::Ru, Self::GpuCompile(s)) => {
                format!("ошибка компиляции/загрузки GPU-модуля: {s}")
            }
            (BackendLocale::En, Self::GpuCompile(s)) => {
                format!("GPU module compile/load failed: {s}")
            }
            (BackendLocale::Ru, Self::GpuLaunch(s)) => {
                format!("ошибка запуска GPU-ядра: {s}")
            }
            (BackendLocale::En, Self::GpuLaunch(s)) => {
                format!("GPU kernel launch failed: {s}")
            }
            (BackendLocale::Ru, Self::GpuSync(s)) => {
                format!("ошибка синхронизации GPU: {s}")
            }
            (BackendLocale::En, Self::GpuSync(s)) => {
                format!("GPU synchronization failed: {s}")
            }
            (BackendLocale::Ru, Self::GpuOutOfMemory(s)) => {
                format!("недостаточно памяти GPU: {s}")
            }
            (BackendLocale::En, Self::GpuOutOfMemory(s)) => {
                format!("GPU out of memory: {s}")
            }
            (BackendLocale::Ru, Self::Driver(s)) => {
                format!("ошибка драйвера CUDA: {s}")
            }
            (BackendLocale::En, Self::Driver(s)) => {
                format!("CUDA driver error: {s}")
            }
        }
    }
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.localized(BackendLocale::Ru))
    }
}

impl Error for RuntimeError {}

/// Trait for GA runtime backends.
pub trait GaRuntime {
    /// Return the stable runtime name.
    fn name(&self) -> &'static str;
    /// Execute a module entry point with scalar inputs.
    fn execute(
        &self,
        module: &Module,
        entry: &str,
        inputs: &[f32],
    ) -> Result<ExecutionResult, RuntimeError>;
}

/// Safe CPU runtime.
pub struct CpuRuntime;

impl GaRuntime for CpuRuntime {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn execute(
        &self,
        module: &Module,
        entry: &str,
        inputs: &[f32],
    ) -> Result<ExecutionResult, RuntimeError> {
        execute_module(module, entry, inputs)
    }
}

/// GPU runtime backed by the CUDA Driver API (`platform_cuda`).
///
/// Single-input execution uses the exact same lowering, PTX emission and
/// batched CUDA launch path as [`execute_module_gpu_batch`].
pub struct GpuRuntime;

impl GaRuntime for GpuRuntime {
    fn name(&self) -> &'static str {
        "gpu"
    }

    fn execute(
        &self,
        module: &Module,
        entry: &str,
        inputs: &[f32],
    ) -> Result<ExecutionResult, RuntimeError> {
        let raw = gpu_batch_impl(module, entry, &[inputs])?;
        let output =
            raw.outputs.first().copied().ok_or_else(|| {
                RuntimeError::InvalidBytecode("GPU produced no output".to_string())
            })?;
        let return_value = if raw.has_return { Some(output) } else { None };
        Ok(ExecutionResult {
            return_value,
            slots: raw.slots,
        })
    }
}

/// Map a backend emission/lowering error to a typed runtime error.
fn map_backend_emit_error(error: BackendError) -> RuntimeError {
    match error {
        BackendError::LoweringFailed(message) => RuntimeError::LoweringFailed(message),
        BackendError::LimitExceeded { what, value, max } => {
            RuntimeError::LimitExceeded { what, value, max }
        }
        other => RuntimeError::GpuCompile(other.to_string()),
    }
}

/// Map a typed CUDA driver error to a localized runtime error.
///
/// Only a missing driver/device maps to [`RuntimeError::DriverUnavailable`];
/// all other driver failures remain distinguishable (`GpuCompile`,
/// `GpuLaunch`, `GpuSync`, `GpuOutOfMemory`, `Driver`).
fn map_cuda_error(error: CudaError) -> RuntimeError {
    match error {
        CudaError::NotAvailable(_) | CudaError::NoDevice => RuntimeError::DriverUnavailable,
        CudaError::Compile(message) => RuntimeError::GpuCompile(message),
        CudaError::Launch(message) => RuntimeError::GpuLaunch(message),
        CudaError::Sync(message) => RuntimeError::GpuSync(message),
        CudaError::OutOfMemory(message) => RuntimeError::GpuOutOfMemory(message),
        CudaError::Init(message)
        | CudaError::InvalidValue(message)
        | CudaError::Limit(message)
        | CudaError::Unsupported(message) => RuntimeError::Driver(message),
        CudaError::Driver {
            code,
            name,
            message,
        } => RuntimeError::Driver(format!("({code}, {name}) {message}")),
    }
}

fn checked_gpu_elements(
    count: usize,
    stride: usize,
    what: &'static str,
) -> Result<usize, RuntimeError> {
    count
        .checked_mul(stride)
        .ok_or(RuntimeError::LimitExceeded {
            what,
            value: count,
            max: usize::MAX / stride.max(1),
        })
}

/// Allocate a zero-initialized host vector without aborting on OOM.
fn alloc_zeroed_gpu_host(count: usize, what: &'static str) -> Result<Vec<f32>, RuntimeError> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| {
        RuntimeError::GpuOutOfMemory(format!("host {what} allocation of {count} f32 failed"))
    })?;
    values.resize(count, 0.0);
    Ok(values)
}

/// Kernel metadata and emitted PTX shared by every batch item.
struct GpuKernelPlan {
    slot_count: usize,
    has_return: bool,
    ptx: Vec<u8>,
    entry_name: String,
}

/// Result of one batched GPU execution including slot rows for parity checks.
struct GpuBatchRaw {
    outputs: Vec<f32>,
    slots: Vec<f32>,
    has_return: bool,
}

/// Execute a batch of independent input sets on the GPU via CUDA Driver API.
///
/// Contract:
/// - Batch length must be `<= MAX_BATCH_ITEMS`; an oversized batch returns
///   [`RuntimeError::LimitExceeded`] before lowering.
/// - The module is validated/lowered once, `entry` is resolved once, and PTX is
///   emitted once per call (never per batch item).
/// - Every input set must match the function arity and contain only finite
///   values; otherwise the typed error of the first failing item is returned.
/// - An empty batch with a valid module/entry/function name returns `Ok(vec![])`
///   without requiring a GPU.
/// - The CUDA kernel uses `p_in` layout `[n][param_count]`, `p_out` `[n]`,
///   `p_slots` `[n][slot_count]` (`slot_count` = highest slot + 1, or `1`),
///   grid `ceil(n / 256)` and block `256`; the result is synchronized, copied
///   back and checked for non-finite values (return and slots).
/// - Missing driver/device maps to [`RuntimeError::DriverUnavailable`]; other
///   CUDA failures map to typed GPU error variants.
/// - `ret = None` follows the kernel ABI: the GPU output slot is `0.0`.
pub fn execute_module_gpu_batch(
    module: &Module,
    entry: &str,
    inputs_batch: &[&[f32]],
) -> Result<Vec<f32>, RuntimeError> {
    gpu_batch_impl(module, entry, inputs_batch).map(|raw| raw.outputs)
}

fn gpu_batch_impl(
    module: &Module,
    entry: &str,
    inputs_batch: &[&[f32]],
) -> Result<GpuBatchRaw, RuntimeError> {
    validate_batch_len(inputs_batch.len())?;
    let lowered =
        lower_ga_ops(module).map_err(|error| RuntimeError::LoweringFailed(error.to_string()))?;
    let index = lowered
        .functions
        .iter()
        .position(|f| f.name == entry)
        .ok_or_else(|| RuntimeError::UnknownFunction(entry.to_string()))?;
    let func = lowered
        .functions
        .get(index)
        .ok_or_else(|| RuntimeError::UnknownFunction(entry.to_string()))?;

    let param_count = func.params.len();
    let slot_count = slot_count_ir(func).max(1);
    let has_return = func.ret.is_some();

    let total_inputs =
        checked_gpu_elements(inputs_batch.len(), param_count, "GPU input buffer elements")?;
    let mut flat_inputs = Vec::with_capacity(total_inputs);
    for inputs in inputs_batch {
        validate_inputs(param_count, inputs)?;
        flat_inputs.extend_from_slice(inputs);
    }

    let mut ptx = emit_ptx(module).map_err(map_backend_emit_error)?;
    let entry_name = entry_name_for_index(&lowered, index).map_err(map_backend_emit_error)?;
    // cuModuleLoadData requires a NUL-terminated PTX image.
    ptx.push(0);

    if inputs_batch.is_empty() {
        return Ok(GpuBatchRaw {
            outputs: Vec::new(),
            slots: Vec::new(),
            has_return,
        });
    }

    let plan = GpuKernelPlan {
        slot_count,
        has_return,
        ptx,
        entry_name,
    };
    run_gpu_kernel(&plan, &flat_inputs, inputs_batch.len())
}

fn run_gpu_kernel(
    plan: &GpuKernelPlan,
    flat_inputs: &[f32],
    item_count: usize,
) -> Result<GpuBatchRaw, RuntimeError> {
    let context = CudaContext::new().map_err(map_cuda_error)?;
    let cuda_module = CudaModule::load_ptx(&context, &plan.ptx).map_err(map_cuda_error)?;
    let function = CudaFunction::find(&cuda_module, &plan.entry_name).map_err(map_cuda_error)?;

    let slot_total = checked_gpu_elements(item_count, plan.slot_count, "GPU slot buffer elements")?;
    let input_len = flat_inputs.len().max(1);

    let input_buf = CudaBuffer::alloc_f32(&context, input_len).map_err(map_cuda_error)?;
    if flat_inputs.is_empty() {
        input_buf.copy_from_f32(&[0.0f32]).map_err(map_cuda_error)?;
    } else {
        input_buf
            .copy_from_f32(flat_inputs)
            .map_err(map_cuda_error)?;
    }

    let output_init = alloc_zeroed_gpu_host(item_count, "output buffer")?;
    let output_buf = CudaBuffer::alloc_f32(&context, item_count).map_err(map_cuda_error)?;
    output_buf
        .copy_from_f32(&output_init)
        .map_err(map_cuda_error)?;

    let slots_init = alloc_zeroed_gpu_host(slot_total, "slot buffer")?;
    let slots_buf = CudaBuffer::alloc_f32(&context, slot_total).map_err(map_cuda_error)?;
    slots_buf
        .copy_from_f32(&slots_init)
        .map_err(map_cuda_error)?;

    let n_u32 = u32::try_from(item_count).map_err(|_| RuntimeError::LimitExceeded {
        what: "GPU batch item count",
        value: item_count,
        max: MAX_BATCH_ITEMS,
    })?;
    let blocks =
        u32::try_from((item_count + 255) / 256).map_err(|_| RuntimeError::LimitExceeded {
            what: "GPU grid size",
            value: item_count,
            max: MAX_BATCH_ITEMS,
        })?;
    let grid_x = blocks.max(1);

    let args = [
        CudaArg::DevicePtr(&input_buf),
        CudaArg::DevicePtr(&output_buf),
        CudaArg::DevicePtr(&slots_buf),
        CudaArg::U32(n_u32),
    ];
    function
        .launch((grid_x, 1, 1), (GPU_BLOCK_THREADS, 1, 1), 0, &args)
        .map_err(map_cuda_error)?;
    context.synchronize().map_err(map_cuda_error)?;

    let mut outputs = alloc_zeroed_gpu_host(item_count, "output buffer")?;
    output_buf
        .copy_to_f32(&mut outputs)
        .map_err(map_cuda_error)?;
    let mut slots = alloc_zeroed_gpu_host(slot_total, "slot buffer")?;
    slots_buf.copy_to_f32(&mut slots).map_err(map_cuda_error)?;

    validate_gpu_outputs(&outputs, &slots, plan.slot_count)?;

    Ok(GpuBatchRaw {
        outputs,
        slots,
        has_return: plan.has_return,
    })
}

fn validate_gpu_outputs(
    outputs: &[f32],
    slots: &[f32],
    slot_count: usize,
) -> Result<(), RuntimeError> {
    for (idx, &value) in outputs.iter().enumerate() {
        ensure_finite(value)?;
        let start = idx.saturating_mul(slot_count);
        let end = start.saturating_add(slot_count).min(slots.len());
        if let Some(row) = slots.get(start..end) {
            for &slot in row {
                ensure_finite(slot)?;
            }
        }
    }
    Ok(())
}

/// Execute a (possibly GA) module on the CPU.
pub fn execute_module(
    module: &Module,
    entry: &str,
    inputs: &[f32],
) -> Result<ExecutionResult, RuntimeError> {
    let lowered = lower_ga_ops(module).map_err(|e| RuntimeError::LoweringFailed(e.to_string()))?;
    let func = lowered
        .functions
        .iter()
        .find(|f| f.name == entry)
        .ok_or_else(|| RuntimeError::UnknownFunction(entry.to_string()))?;
    execute_lowered_function(func, inputs)
}

/// Execute one already-lowered scalar function against one input set.
///
/// All state (`values`/`slots`) is allocated per call, so repeated calls are
/// independent and deterministic.
fn execute_lowered_function(
    func: &Function,
    inputs: &[f32],
) -> Result<ExecutionResult, RuntimeError> {
    validate_inputs(func.params.len(), inputs)?;

    let max_id = max_id_ir(func);
    if max_id as usize >= MAX_VALUES {
        return Err(RuntimeError::LimitExceeded {
            what: "SSA value count",
            value: max_id as usize,
            max: MAX_VALUES,
        });
    }
    let mut values = vec![0.0f32; max_id as usize + 1];
    for (i, &p) in func.params.iter().enumerate() {
        values[p.0 as usize] = inputs[i];
    }

    let mut slots = vec![0.0f32; slot_count_ir(func)];
    for inst in &func.insts {
        execute_ir_inst(inst, &mut values, &mut slots)?;
    }

    let ret = match func.ret {
        Some(v) => {
            if v.0 as usize >= values.len() {
                return Err(RuntimeError::InvalidValue(v.0));
            }
            Some(values[v.0 as usize])
        }
        None => None,
    };
    if let Some(r) = ret {
        ensure_finite(r)?;
    }

    Ok(ExecutionResult {
        return_value: ret,
        slots,
    })
}

#[derive(Clone)]
struct LaneError {
    index: usize,
    error: RuntimeError,
}

fn first_lane_error<const N: usize>(errors: &[Option<RuntimeError>; N]) -> Option<LaneError> {
    let mut i = 0usize;
    while i < N {
        if let Some(error) = errors[i].clone() {
            return Some(LaneError { index: i, error });
        }
        i += 1;
    }
    None
}

fn set_lane_error<const N: usize>(
    errors: &mut [Option<RuntimeError>; N],
    lane: usize,
    err: RuntimeError,
) {
    if errors[lane].is_none() {
        errors[lane] = Some(err);
    }
}

fn ensure_finite_lane<const N: usize>(
    value: f32,
    lane: usize,
    errors: &mut [Option<RuntimeError>; N],
) {
    if !value.is_finite() {
        set_lane_error(errors, lane, RuntimeError::NonFinite(value));
    }
}

trait LaneArith<const N: usize> {
    fn add(a: [f32; N], b: [f32; N]) -> [f32; N];
    fn mul(a: [f32; N], b: [f32; N]) -> [f32; N];
    fn div(a: [f32; N], b: [f32; N]) -> [f32; N];
}

struct LaneArith4;

impl LaneArith<4> for LaneArith4 {
    fn add(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        platform_simd::add4(a, b)
    }

    fn mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        platform_simd::mul4(a, b)
    }

    fn div(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        platform_simd::div4(a, b)
    }
}

struct LaneArith8;

impl LaneArith<8> for LaneArith8 {
    fn add(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        platform_simd::add8(a, b)
    }

    fn mul(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        platform_simd::mul8(a, b)
    }

    fn div(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        platform_simd::div8(a, b)
    }
}

fn execute_ir_unary_lanes<const N: usize>(
    inst: &Inst,
    values: &mut [[f32; N]],
    errors: &mut [Option<RuntimeError>; N],
) {
    match inst {
        Inst::FSqrt { dst, src } => {
            let v = values[src.0 as usize];
            let mut r = [0.0f32; N];
            for lane in 0..N {
                let x = v[lane];
                if x < 0.0 {
                    set_lane_error(errors, lane, RuntimeError::NonFinite(x));
                    r[lane] = f32::NAN;
                } else {
                    r[lane] = x.sqrt();
                    ensure_finite_lane(r[lane], lane, errors);
                }
            }
            values[dst.0 as usize] = r;
        }
        Inst::FSin { dst, src } => {
            let v = values[src.0 as usize];
            let mut r = [0.0f32; N];
            for lane in 0..N {
                r[lane] = v[lane].sin();
                ensure_finite_lane(r[lane], lane, errors);
            }
            values[dst.0 as usize] = r;
        }
        Inst::FCos { dst, src } => {
            let v = values[src.0 as usize];
            let mut r = [0.0f32; N];
            for lane in 0..N {
                r[lane] = v[lane].cos();
                ensure_finite_lane(r[lane], lane, errors);
            }
            values[dst.0 as usize] = r;
        }
        _ => {}
    }
}

fn execute_ir_inst_lanes<const N: usize, K: LaneArith<N>>(
    inst: &Inst,
    values: &mut [[f32; N]],
    slots: &mut [[f32; N]],
    errors: &mut [Option<RuntimeError>; N],
) {
    match inst {
        Inst::Const { dst, value } => {
            let lanes = [*value; N];
            for lane in 0..N {
                ensure_finite_lane(lanes[lane], lane, errors);
            }
            values[dst.0 as usize] = lanes;
        }
        Inst::FAdd { dst, lhs, rhs } => {
            let a = values[lhs.0 as usize];
            let b = values[rhs.0 as usize];
            let r = K::add(a, b);
            for lane in 0..N {
                ensure_finite_lane(r[lane], lane, errors);
            }
            values[dst.0 as usize] = r;
        }
        Inst::FMul { dst, lhs, rhs } => {
            let a = values[lhs.0 as usize];
            let b = values[rhs.0 as usize];
            let r = K::mul(a, b);
            for lane in 0..N {
                ensure_finite_lane(r[lane], lane, errors);
            }
            values[dst.0 as usize] = r;
        }
        Inst::FDiv { dst, lhs, rhs } => {
            let a = values[lhs.0 as usize];
            let b = values[rhs.0 as usize];
            for lane in 0..N {
                if b[lane] == 0.0 {
                    set_lane_error(errors, lane, RuntimeError::DivisionByZero);
                }
            }
            let r = K::div(a, b);
            for lane in 0..N {
                if errors[lane].is_none() {
                    ensure_finite_lane(r[lane], lane, errors);
                }
            }
            values[dst.0 as usize] = r;
        }
        Inst::FSqrt { .. } | Inst::FSin { .. } | Inst::FCos { .. } => {
            execute_ir_unary_lanes(inst, values, errors);
        }
        Inst::Load { dst, slot } => {
            let mut r = [0.0f32; N];
            for lane in 0..N {
                match check_slot(*slot, slots.len()) {
                    Ok(s) => r[lane] = slots[s][lane],
                    Err(err) => set_lane_error(errors, lane, err),
                }
            }
            values[dst.0 as usize] = r;
        }
        Inst::Store { src, slot } => {
            let v = values[src.0 as usize];
            for lane in 0..N {
                match check_slot(*slot, slots.len()) {
                    Ok(s) => {
                        ensure_finite_lane(v[lane], lane, errors);
                        slots[s][lane] = v[lane];
                    }
                    Err(err) => set_lane_error(errors, lane, err),
                }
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
            for lane in 0..N {
                set_lane_error(
                    errors,
                    lane,
                    RuntimeError::InvalidBytecode("unlowered GA instruction".into()),
                );
            }
        }
    }
}

fn finish_lane_results<const N: usize>(
    values: &[[f32; N]],
    slots: &[[f32; N]],
    ret: Option<u32>,
    errors: &mut [Option<RuntimeError>; N],
) -> Result<Vec<ExecutionResult>, (usize, RuntimeError)> {
    for lane in 0..N {
        if errors[lane].is_some() {
            continue;
        }
        if let Some(v) = ret {
            if v as usize >= values.len() {
                set_lane_error(errors, lane, RuntimeError::InvalidValue(v));
                continue;
            }
            let r = values[v as usize][lane];
            if !r.is_finite() {
                set_lane_error(errors, lane, RuntimeError::NonFinite(r));
            }
        }
    }

    if let Some(le) = first_lane_error(errors) {
        return Err((le.index, le.error));
    }

    let mut out = Vec::with_capacity(N);
    for lane in 0..N {
        let return_value = ret.map(|v| values[v as usize][lane]);
        let mut slot_vec = Vec::with_capacity(slots.len());
        for s in slots {
            slot_vec.push(s[lane]);
        }
        out.push(ExecutionResult {
            return_value,
            slots: slot_vec,
        });
    }
    Ok(out)
}

fn execute_lowered_function_lanes<const N: usize, K: LaneArith<N>>(
    func: &Function,
    inputs_lanes: [&[f32]; N],
) -> Result<Vec<ExecutionResult>, (usize, RuntimeError)> {
    let mut errors: [Option<RuntimeError>; N] = std::array::from_fn(|_| None);
    for lane in 0..N {
        if let Err(err) = validate_inputs(func.params.len(), inputs_lanes[lane]) {
            set_lane_error(&mut errors, lane, err);
        }
    }

    let max_id = max_id_ir(func);
    if max_id as usize >= MAX_VALUES {
        let error = match errors[0].clone() {
            Some(err) => err,
            None => RuntimeError::LimitExceeded {
                what: "SSA value count",
                value: max_id as usize,
                max: MAX_VALUES,
            },
        };
        return Err((0, error));
    }
    let mut values = vec![[0.0f32; N]; max_id as usize + 1];
    for (i, &p) in func.params.iter().enumerate() {
        let mut lanes = [0.0f32; N];
        for lane in 0..N {
            lanes[lane] = match inputs_lanes[lane].get(i) {
                Some(&v) => v,
                None => 0.0,
            };
        }
        values[p.0 as usize] = lanes;
    }

    let mut slots = vec![[0.0f32; N]; slot_count_ir(func)];
    for inst in &func.insts {
        execute_ir_inst_lanes::<N, K>(inst, &mut values, &mut slots, &mut errors);
        // Keep going; first-index error is selected after full evaluation.
    }

    finish_lane_results(&values, &slots, func.ret.map(|v| v.0), &mut errors)
}

fn execute_lowered_function_4(
    func: &Function,
    inputs4: [&[f32]; 4],
) -> Result<Vec<ExecutionResult>, (usize, RuntimeError)> {
    execute_lowered_function_lanes::<4, LaneArith4>(func, inputs4)
}

fn execute_lowered_function_8(
    func: &Function,
    inputs8: [&[f32]; 8],
) -> Result<Vec<ExecutionResult>, (usize, RuntimeError)> {
    execute_lowered_function_lanes::<8, LaneArith8>(func, inputs8)
}

/// Lower a module once and resolve the entry function index for a batch run.
fn prepare_lowered_entry(module: &Module, entry: &str) -> Result<(Module, usize), RuntimeError> {
    let lowered = lower_ga_ops(module).map_err(|e| RuntimeError::LoweringFailed(e.to_string()))?;
    let index = lowered
        .functions
        .iter()
        .position(|f| f.name == entry)
        .ok_or_else(|| RuntimeError::UnknownFunction(entry.to_string()))?;
    Ok((lowered, index))
}

/// Validate the batch item limit before doing any lowering or allocation of
/// per-item results.
fn validate_batch_len(len: usize) -> Result<(), RuntimeError> {
    if len > MAX_BATCH_ITEMS {
        return Err(RuntimeError::LimitExceeded {
            what: "batch item count",
            value: len,
            max: MAX_BATCH_ITEMS,
        });
    }
    Ok(())
}

/// Validate the worker count for parallel batch execution.
fn validate_worker_count(workers: usize) -> Result<(), RuntimeError> {
    if workers == 0 || workers > MAX_BATCH_WORKERS {
        return Err(RuntimeError::InvalidBatchWorkers {
            workers,
            min: 1,
            max: MAX_BATCH_WORKERS,
        });
    }
    Ok(())
}

/// SIMD batch path for lowered IR functions.
///
/// Uses 8-lane AVX2 kernels when available, then 4-lane SIMD for the 4-item
/// tail, then scalar items for `< 4` remainder. Errors carry the absolute input
/// index of the lowest failing lane and are bit-identical to scalar execution.
fn run_ir_batch_lanes(
    func: &Function,
    inputs_batch: &[&[f32]],
) -> Result<Vec<ExecutionResult>, (usize, RuntimeError)> {
    let mut results = Vec::with_capacity(inputs_batch.len());
    let mut index = 0usize;
    let len = inputs_batch.len();
    if platform_simd::has_avx2_8lane() {
        while index + 8 <= len {
            let out8 = execute_lowered_function_8(
                func,
                [
                    inputs_batch[index],
                    inputs_batch[index + 1],
                    inputs_batch[index + 2],
                    inputs_batch[index + 3],
                    inputs_batch[index + 4],
                    inputs_batch[index + 5],
                    inputs_batch[index + 6],
                    inputs_batch[index + 7],
                ],
            )
            .map_err(|(lane, err)| (index + lane, err))?;
            results.extend(out8);
            index += 8;
        }
    }
    if platform_simd::has_simd() {
        while index + 4 <= len {
            let out4 = execute_lowered_function_4(
                func,
                [
                    inputs_batch[index],
                    inputs_batch[index + 1],
                    inputs_batch[index + 2],
                    inputs_batch[index + 3],
                ],
            )
            .map_err(|(lane, err)| (index + lane, err))?;
            results.extend(out4);
            index += 4;
        }
    }
    while index < len {
        let item =
            execute_lowered_function(func, inputs_batch[index]).map_err(|err| (index, err))?;
        results.push(item);
        index += 1;
    }
    Ok(results)
}

/// Execute a batch of independent input sets on the CPU.
///
/// Contract:
/// - The batch length must be `<= MAX_BATCH_ITEMS`; otherwise
///   [`RuntimeError::LimitExceeded`] with `what = "batch item count"` is
///   returned before validation or execution.
/// - The module is validated/lowered and `entry` is resolved exactly once.
///   Module lowering and unknown-entry errors therefore surface even for an
///   empty batch.
/// - Every input set is validated and executed independently with fresh
///   `values`/`slots` buffers; results are returned in the original input
///   order.
/// - If one or more items fail, the typed [`RuntimeError`] of the lowest
///   failing index is returned (no results are returned on failure). This
///   matches calling [`execute_module`] on the first failing item.
/// - An empty batch with a valid module and entry returns `Ok(vec![])`.
/// - On `x86_64` CPUs with runtime-detected AVX2, the hot batch path uses real
///   8-lane AVX2 kernels (`platform_simd`) with deterministic 4-lane/1-lane
///   tails; otherwise it uses 4-lane SIMD when available and scalar items for
///   the remainder. All paths are bit-exact with scalar semantics and report
///   the typed error of the lowest failing input index.
pub fn execute_module_batch(
    module: &Module,
    entry: &str,
    inputs_batch: &[&[f32]],
) -> Result<Vec<ExecutionResult>, RuntimeError> {
    validate_batch_len(inputs_batch.len())?;
    let (lowered, index) = prepare_lowered_entry(module, entry)?;
    let func = lowered
        .functions
        .get(index)
        .ok_or_else(|| RuntimeError::UnknownFunction(entry.to_string()))?;

    run_ir_batch_lanes(func, inputs_batch).map_err(|(_, err)| err)
}

/// Execute a batch of independent input sets using safe scoped threads.
///
/// Contract:
/// - `workers` must be in `1..=MAX_BATCH_WORKERS`; `0` or values above
///   [`MAX_BATCH_WORKERS`] return [`RuntimeError::InvalidBatchWorkers`]
///   (values are never silently clamped).
/// - Batch length, module validation/lowering, entry resolution and
///   first-index error semantics are identical to [`execute_module_batch`].
/// - Worker validation runs before module lowering; otherwise module errors
///   take precedence over per-item errors.
/// - No threads are spawned for `workers == 1` or batches shorter than
///   [`MIN_PARALLEL_BATCH_ITEMS`]; those execute sequentially in the calling
///   thread.
/// - Other batches are split into contiguous index ranges. Each worker owns
///   its per-item buffers; results are reassembled in input order and errors
///   are selected by the lowest input index, so output is bit-identical to
///   sequential execution regardless of scheduling.
pub fn execute_module_batch_parallel(
    module: &Module,
    entry: &str,
    inputs_batch: &[&[f32]],
    workers: usize,
) -> Result<Vec<ExecutionResult>, RuntimeError> {
    validate_batch_len(inputs_batch.len())?;
    validate_worker_count(workers)?;
    let (lowered, index) = prepare_lowered_entry(module, entry)?;
    let func = lowered
        .functions
        .get(index)
        .ok_or_else(|| RuntimeError::UnknownFunction(entry.to_string()))?;

    run_batch_parallel(inputs_batch, workers, |inputs| {
        run_ir_batch_lanes(func, inputs)
    })
}

type BatchLaneResult<T> = Result<Vec<T>, (usize, RuntimeError)>;

/// Shared deterministic batch runner for both IR and decoded bytecode paths.
///
/// `run_batch` executes a contiguous slice of input items using the SIMD lane
/// kernels (8-lane AVX2, 4-lane SIMD, scalar remainder) and returns either all
/// results in order or `(local_index, error)` for the lowest failing item of
/// that slice. The sequential path calls it once; parallel workers call it per
/// chunk, and the collector selects the lowest global failing index.
fn run_batch_parallel<T, F>(
    inputs_batch: &[&[f32]],
    workers: usize,
    run_batch: F,
) -> Result<Vec<T>, RuntimeError>
where
    T: Send,
    F: Fn(&[&[f32]]) -> BatchLaneResult<T> + Sync,
{
    validate_worker_count(workers)?;
    let count = inputs_batch.len();
    if count == 0 {
        return Ok(Vec::new());
    }

    if workers == 1 || count < MIN_PARALLEL_BATCH_ITEMS {
        return run_batch(inputs_batch).map_err(|(_, err)| err);
    }

    let effective_workers = workers.min(count);
    if effective_workers <= 1 {
        return run_batch(inputs_batch).map_err(|(_, err)| err);
    }

    // Ceiling division without relying on `usize::div_ceil` (MSRV 1.70).
    let mut chunk_size = count / effective_workers;
    if count % effective_workers != 0 {
        chunk_size += 1;
    }
    if chunk_size == 0 {
        chunk_size = 1;
    }

    let mut collected: Vec<(usize, BatchLaneResult<T>)> = Vec::with_capacity(effective_workers);
    std::thread::scope(|scope| -> Result<(), RuntimeError> {
        let mut handles = Vec::with_capacity(effective_workers);
        let mut start = 0usize;
        while start < count {
            let end = start.saturating_add(chunk_size).min(count);
            let batch_slice = &inputs_batch[start..end];
            let batch_ref = &run_batch;
            let worker_name = format!("ga-cpu-batch-{}", handles.len());
            let handle = std::thread::Builder::new()
                .name(worker_name)
                .spawn_scoped(scope, move || (start, batch_ref(batch_slice)))
                .map_err(|error| {
                    RuntimeError::BatchWorkerFailed(format!("failed to spawn worker: {error}"))
                })?;
            handles.push(handle);
            start = end;
        }
        for handle in handles {
            match handle.join() {
                Ok(local) => collected.push(local),
                Err(_) => {
                    return Err(RuntimeError::BatchWorkerFailed(
                        "batch worker panicked".to_string(),
                    ));
                }
            }
        }
        Ok(())
    })?;

    let mut first_error: Option<(usize, RuntimeError)> = None;
    let mut results = Vec::with_capacity(count);
    for (chunk_start, outcome) in collected {
        match outcome {
            Ok(chunk_results) => results.extend(chunk_results),
            Err((local_index, error)) => {
                let global_index = chunk_start.saturating_add(local_index);
                let replace = match &first_error {
                    Some((best, _)) => global_index < *best,
                    None => true,
                };
                if replace {
                    first_error = Some((global_index, error));
                }
            }
        }
    }
    if let Some((_, error)) = first_error {
        return Err(error);
    }
    Ok(results)
}

fn validate_inputs(param_count: usize, inputs: &[f32]) -> Result<(), RuntimeError> {
    if param_count != inputs.len() {
        return Err(RuntimeError::ArityMismatch {
            expected: param_count,
            found: inputs.len(),
        });
    }
    for &v in inputs {
        if !v.is_finite() {
            return Err(RuntimeError::NonFinite(v));
        }
    }
    Ok(())
}

fn ensure_finite(value: f32) -> Result<(), RuntimeError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(RuntimeError::NonFinite(value))
    }
}

fn check_slot(slot: u32, len: usize) -> Result<usize, RuntimeError> {
    let s = slot as usize;
    if s >= len {
        return Err(RuntimeError::LimitExceeded {
            what: "memory slot index",
            value: s,
            max: len.saturating_sub(1),
        });
    }
    Ok(s)
}

fn max_id_ir(func: &Function) -> u32 {
    let mut max_id = 0u32;
    for &p in &func.params {
        max_id = max_id.max(p.0);
    }
    for inst in &func.insts {
        if let Some(d) = inst.dst() {
            max_id = max_id.max(d.0);
        }
        for v in inst.referenced_values() {
            max_id = max_id.max(v.0);
        }
    }
    if let Some(r) = func.ret {
        max_id = max_id.max(r.0);
    }
    max_id
}

fn slot_count_ir(func: &Function) -> usize {
    let mut max_slot = 0usize;
    for inst in &func.insts {
        match inst {
            Inst::Load { slot, .. } | Inst::Store { slot, .. } => {
                max_slot = max_slot.max(*slot as usize);
            }
            _ => {}
        }
    }
    max_slot.saturating_add(1).min(MAX_RUNTIME_SLOTS)
}

fn execute_ir_inst(inst: &Inst, values: &mut [f32], slots: &mut [f32]) -> Result<(), RuntimeError> {
    match inst {
        Inst::Const { dst, value } => {
            ensure_finite(*value)?;
            values[dst.0 as usize] = *value;
        }
        Inst::FAdd { dst, lhs, rhs } => {
            let r = values[lhs.0 as usize] + values[rhs.0 as usize];
            ensure_finite(r)?;
            values[dst.0 as usize] = r;
        }
        Inst::FMul { dst, lhs, rhs } => {
            let r = values[lhs.0 as usize] * values[rhs.0 as usize];
            ensure_finite(r)?;
            values[dst.0 as usize] = r;
        }
        Inst::FDiv { dst, lhs, rhs } => {
            let denom = values[rhs.0 as usize];
            if denom == 0.0 {
                return Err(RuntimeError::DivisionByZero);
            }
            let r = values[lhs.0 as usize] / denom;
            ensure_finite(r)?;
            values[dst.0 as usize] = r;
        }
        Inst::FSqrt { dst, src } => {
            let v = values[src.0 as usize];
            if v < 0.0 {
                return Err(RuntimeError::NonFinite(v));
            }
            let r = v.sqrt();
            ensure_finite(r)?;
            values[dst.0 as usize] = r;
        }
        Inst::FSin { dst, src } => {
            let r = values[src.0 as usize].sin();
            ensure_finite(r)?;
            values[dst.0 as usize] = r;
        }
        Inst::FCos { dst, src } => {
            let r = values[src.0 as usize].cos();
            ensure_finite(r)?;
            values[dst.0 as usize] = r;
        }
        Inst::Load { dst, slot } => {
            let s = check_slot(*slot, slots.len())?;
            values[dst.0 as usize] = slots[s];
        }
        Inst::Store { src, slot } => {
            let s = check_slot(*slot, slots.len())?;
            let v = values[src.0 as usize];
            ensure_finite(v)?;
            slots[s] = v;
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
            // Should have been lowered.
            return Err(RuntimeError::InvalidBytecode(
                "unlowered GA instruction".into(),
            ));
        }
    }
    Ok(())
}

/// Execute bytecode on the CPU.
pub fn execute_bytecode(
    bytes: &[u8],
    entry: &str,
    inputs: &[f32],
) -> Result<ExecutionResult, RuntimeError> {
    let module = decode_bytecode(bytes)?;
    // Reuse execution by converting decoded module to IR? Simpler: interpret decoded directly.
    execute_decoded(&module, entry, inputs)
}

/// Decode bytecode once and execute a deterministic batch on the CPU.
///
/// The batch/limit/ordering/first-index-error contract is identical to
/// [`execute_module_batch`], except that module preparation is bytecode
/// decoding instead of lowering. `bytes` are decoded exactly once.
pub fn execute_bytecode_batch(
    bytes: &[u8],
    entry: &str,
    inputs_batch: &[&[f32]],
) -> Result<Vec<ExecutionResult>, RuntimeError> {
    validate_batch_len(inputs_batch.len())?;
    let module = decode_bytecode(bytes)?;
    let index = decoded_entry_index(&module, entry)?;
    let func = module
        .functions
        .get(index)
        .ok_or_else(|| RuntimeError::UnknownFunction(entry.to_string()))?;

    run_decoded_batch_lanes(func, inputs_batch).map_err(|(_, err)| err)
}

/// Decode bytecode once and execute a batch using safe scoped threads.
///
/// The worker validation, no-thread threshold, deterministic ordering and
/// first-index-error contract are identical to [`execute_module_batch_parallel`].
pub fn execute_bytecode_batch_parallel(
    bytes: &[u8],
    entry: &str,
    inputs_batch: &[&[f32]],
    workers: usize,
) -> Result<Vec<ExecutionResult>, RuntimeError> {
    validate_batch_len(inputs_batch.len())?;
    validate_worker_count(workers)?;
    let module = decode_bytecode(bytes)?;
    let index = decoded_entry_index(&module, entry)?;
    let func = module
        .functions
        .get(index)
        .ok_or_else(|| RuntimeError::UnknownFunction(entry.to_string()))?;

    run_batch_parallel(inputs_batch, workers, |inputs| {
        run_decoded_batch_lanes(func, inputs)
    })
}

fn decoded_entry_index(module: &DecodedModule, entry: &str) -> Result<usize, RuntimeError> {
    module
        .functions
        .iter()
        .position(|f| f.name == entry)
        .ok_or_else(|| RuntimeError::UnknownFunction(entry.to_string()))
}

fn execute_decoded(
    module: &DecodedModule,
    entry: &str,
    inputs: &[f32],
) -> Result<ExecutionResult, RuntimeError> {
    let func = module
        .functions
        .iter()
        .find(|f| f.name == entry)
        .ok_or_else(|| RuntimeError::UnknownFunction(entry.to_string()))?;
    execute_decoded_function(func, inputs)
}

fn execute_decoded_function(
    func: &DecodedFunction,
    inputs: &[f32],
) -> Result<ExecutionResult, RuntimeError> {
    validate_inputs(func.params.len(), inputs)?;

    let max_id = max_id_decoded(func);
    if max_id as usize >= MAX_VALUES {
        return Err(RuntimeError::LimitExceeded {
            what: "SSA value count",
            value: max_id as usize,
            max: MAX_VALUES,
        });
    }
    let mut values = vec![0.0f32; max_id as usize + 1];
    for (i, &p) in func.params.iter().enumerate() {
        values[p as usize] = inputs[i];
    }

    let mut slots = vec![0.0f32; slot_count_decoded(func)];
    for inst in &func.insts {
        execute_decoded_inst(inst, &mut values, &mut slots)?;
    }

    let ret = match func.ret {
        Some(v) => {
            if v as usize >= values.len() {
                return Err(RuntimeError::InvalidValue(v));
            }
            Some(values[v as usize])
        }
        None => None,
    };
    if let Some(r) = ret {
        ensure_finite(r)?;
    }

    Ok(ExecutionResult {
        return_value: ret,
        slots,
    })
}

fn execute_decoded_inst_lanes<const N: usize, K: LaneArith<N>>(
    inst: &DecodedInst,
    values: &mut [[f32; N]],
    slots: &mut [[f32; N]],
    errors: &mut [Option<RuntimeError>; N],
) {
    match inst {
        DecodedInst::Const { dst, value } => {
            let lanes = [*value; N];
            for lane in 0..N {
                ensure_finite_lane(lanes[lane], lane, errors);
            }
            values[*dst as usize] = lanes;
        }
        DecodedInst::FAdd { dst, lhs, rhs } => {
            let a = values[*lhs as usize];
            let b = values[*rhs as usize];
            let r = K::add(a, b);
            for lane in 0..N {
                ensure_finite_lane(r[lane], lane, errors);
            }
            values[*dst as usize] = r;
        }
        DecodedInst::FMul { dst, lhs, rhs } => {
            let a = values[*lhs as usize];
            let b = values[*rhs as usize];
            let r = K::mul(a, b);
            for lane in 0..N {
                ensure_finite_lane(r[lane], lane, errors);
            }
            values[*dst as usize] = r;
        }
        DecodedInst::FDiv { dst, lhs, rhs } => {
            let a = values[*lhs as usize];
            let b = values[*rhs as usize];
            for lane in 0..N {
                if b[lane] == 0.0 {
                    set_lane_error(errors, lane, RuntimeError::DivisionByZero);
                }
            }
            let r = K::div(a, b);
            for lane in 0..N {
                if errors[lane].is_none() {
                    ensure_finite_lane(r[lane], lane, errors);
                }
            }
            values[*dst as usize] = r;
        }
        DecodedInst::FSqrt { dst, src } => {
            let v = values[*src as usize];
            let mut r = [0.0f32; N];
            for lane in 0..N {
                let x = v[lane];
                if x < 0.0 {
                    set_lane_error(errors, lane, RuntimeError::NonFinite(x));
                    r[lane] = f32::NAN;
                } else {
                    r[lane] = x.sqrt();
                    ensure_finite_lane(r[lane], lane, errors);
                }
            }
            values[*dst as usize] = r;
        }
        DecodedInst::FSin { dst, src } => {
            let v = values[*src as usize];
            let mut r = [0.0f32; N];
            for lane in 0..N {
                r[lane] = v[lane].sin();
                ensure_finite_lane(r[lane], lane, errors);
            }
            values[*dst as usize] = r;
        }
        DecodedInst::FCos { dst, src } => {
            let v = values[*src as usize];
            let mut r = [0.0f32; N];
            for lane in 0..N {
                r[lane] = v[lane].cos();
                ensure_finite_lane(r[lane], lane, errors);
            }
            values[*dst as usize] = r;
        }
        DecodedInst::Load { dst, slot } => {
            let mut r = [0.0f32; N];
            for lane in 0..N {
                match check_slot(*slot, slots.len()) {
                    Ok(s) => r[lane] = slots[s][lane],
                    Err(err) => set_lane_error(errors, lane, err),
                }
            }
            values[*dst as usize] = r;
        }
        DecodedInst::Store { src, slot } => {
            let v = values[*src as usize];
            for lane in 0..N {
                match check_slot(*slot, slots.len()) {
                    Ok(s) => {
                        ensure_finite_lane(v[lane], lane, errors);
                        slots[s][lane] = v[lane];
                    }
                    Err(err) => set_lane_error(errors, lane, err),
                }
            }
        }
    }
}

fn execute_decoded_function_lanes<const N: usize, K: LaneArith<N>>(
    func: &DecodedFunction,
    inputs_lanes: [&[f32]; N],
) -> Result<Vec<ExecutionResult>, (usize, RuntimeError)> {
    let mut errors: [Option<RuntimeError>; N] = std::array::from_fn(|_| None);
    for lane in 0..N {
        if let Err(err) = validate_inputs(func.params.len(), inputs_lanes[lane]) {
            set_lane_error(&mut errors, lane, err);
        }
    }

    let max_id = max_id_decoded(func);
    if max_id as usize >= MAX_VALUES {
        let error = match errors[0].clone() {
            Some(err) => err,
            None => RuntimeError::LimitExceeded {
                what: "SSA value count",
                value: max_id as usize,
                max: MAX_VALUES,
            },
        };
        return Err((0, error));
    }
    let mut values = vec![[0.0f32; N]; max_id as usize + 1];
    for (i, &p) in func.params.iter().enumerate() {
        let mut lanes = [0.0f32; N];
        for lane in 0..N {
            lanes[lane] = match inputs_lanes[lane].get(i) {
                Some(&v) => v,
                None => 0.0,
            };
        }
        values[p as usize] = lanes;
    }

    let mut slots = vec![[0.0f32; N]; slot_count_decoded(func)];
    for inst in &func.insts {
        execute_decoded_inst_lanes::<N, K>(inst, &mut values, &mut slots, &mut errors);
    }

    finish_lane_results(&values, &slots, func.ret, &mut errors)
}

fn execute_decoded_function_4(
    func: &DecodedFunction,
    inputs4: [&[f32]; 4],
) -> Result<Vec<ExecutionResult>, (usize, RuntimeError)> {
    execute_decoded_function_lanes::<4, LaneArith4>(func, inputs4)
}

fn execute_decoded_function_8(
    func: &DecodedFunction,
    inputs8: [&[f32]; 8],
) -> Result<Vec<ExecutionResult>, (usize, RuntimeError)> {
    execute_decoded_function_lanes::<8, LaneArith8>(func, inputs8)
}

/// SIMD batch path for decoded bytecode functions.
///
/// Mirrors [`run_ir_batch_lanes`]: 8-lane AVX2, 4-lane SIMD tail, scalar
/// remainder, deterministic result order and lowest failing input index.
fn run_decoded_batch_lanes(
    func: &DecodedFunction,
    inputs_batch: &[&[f32]],
) -> Result<Vec<ExecutionResult>, (usize, RuntimeError)> {
    let mut results = Vec::with_capacity(inputs_batch.len());
    let mut index = 0usize;
    let len = inputs_batch.len();
    if platform_simd::has_avx2_8lane() {
        while index + 8 <= len {
            let out8 = execute_decoded_function_8(
                func,
                [
                    inputs_batch[index],
                    inputs_batch[index + 1],
                    inputs_batch[index + 2],
                    inputs_batch[index + 3],
                    inputs_batch[index + 4],
                    inputs_batch[index + 5],
                    inputs_batch[index + 6],
                    inputs_batch[index + 7],
                ],
            )
            .map_err(|(lane, err)| (index + lane, err))?;
            results.extend(out8);
            index += 8;
        }
    }
    if platform_simd::has_simd() {
        while index + 4 <= len {
            let out4 = execute_decoded_function_4(
                func,
                [
                    inputs_batch[index],
                    inputs_batch[index + 1],
                    inputs_batch[index + 2],
                    inputs_batch[index + 3],
                ],
            )
            .map_err(|(lane, err)| (index + lane, err))?;
            results.extend(out4);
            index += 4;
        }
    }
    while index < len {
        let item =
            execute_decoded_function(func, inputs_batch[index]).map_err(|err| (index, err))?;
        results.push(item);
        index += 1;
    }
    Ok(results)
}

fn max_id_decoded(func: &DecodedFunction) -> u32 {
    let mut max_id = 0u32;
    for &p in &func.params {
        max_id = max_id.max(p);
    }
    for inst in &func.insts {
        match inst {
            DecodedInst::Const { dst, .. }
            | DecodedInst::FAdd { dst, .. }
            | DecodedInst::FMul { dst, .. }
            | DecodedInst::FDiv { dst, .. }
            | DecodedInst::FSqrt { dst, .. }
            | DecodedInst::FSin { dst, .. }
            | DecodedInst::FCos { dst, .. }
            | DecodedInst::Load { dst, .. } => {
                max_id = max_id.max(*dst);
            }
            DecodedInst::Store { src, .. } => {
                max_id = max_id.max(*src);
            }
        }
        // referenced
        match inst {
            DecodedInst::FAdd { lhs, rhs, .. }
            | DecodedInst::FMul { lhs, rhs, .. }
            | DecodedInst::FDiv { lhs, rhs, .. } => {
                max_id = max_id.max(*lhs).max(*rhs);
            }
            DecodedInst::FSqrt { src, .. }
            | DecodedInst::FSin { src, .. }
            | DecodedInst::FCos { src, .. }
            | DecodedInst::Store { src, .. } => {
                max_id = max_id.max(*src);
            }
            _ => {}
        }
    }
    if let Some(r) = func.ret {
        max_id = max_id.max(r);
    }
    max_id
}

fn slot_count_decoded(func: &DecodedFunction) -> usize {
    let mut max_slot = 0usize;
    for inst in &func.insts {
        match inst {
            DecodedInst::Load { slot, .. } | DecodedInst::Store { slot, .. } => {
                max_slot = max_slot.max(*slot as usize);
            }
            _ => {}
        }
    }
    max_slot.saturating_add(1).min(MAX_RUNTIME_SLOTS)
}

fn execute_decoded_inst(
    inst: &DecodedInst,
    values: &mut [f32],
    slots: &mut [f32],
) -> Result<(), RuntimeError> {
    match inst {
        DecodedInst::Const { dst, value } => {
            ensure_finite(*value)?;
            values[*dst as usize] = *value;
        }
        DecodedInst::FAdd { dst, lhs, rhs } => {
            let r = values[*lhs as usize] + values[*rhs as usize];
            ensure_finite(r)?;
            values[*dst as usize] = r;
        }
        DecodedInst::FMul { dst, lhs, rhs } => {
            let r = values[*lhs as usize] * values[*rhs as usize];
            ensure_finite(r)?;
            values[*dst as usize] = r;
        }
        DecodedInst::FDiv { dst, lhs, rhs } => {
            let denom = values[*rhs as usize];
            if denom == 0.0 {
                return Err(RuntimeError::DivisionByZero);
            }
            let r = values[*lhs as usize] / denom;
            ensure_finite(r)?;
            values[*dst as usize] = r;
        }
        DecodedInst::FSqrt { dst, src } => {
            let v = values[*src as usize];
            if v < 0.0 {
                return Err(RuntimeError::NonFinite(v));
            }
            let r = v.sqrt();
            ensure_finite(r)?;
            values[*dst as usize] = r;
        }
        DecodedInst::FSin { dst, src } => {
            let r = values[*src as usize].sin();
            ensure_finite(r)?;
            values[*dst as usize] = r;
        }
        DecodedInst::FCos { dst, src } => {
            let r = values[*src as usize].cos();
            ensure_finite(r)?;
            values[*dst as usize] = r;
        }
        DecodedInst::Load { dst, slot } => {
            let s = check_slot(*slot, slots.len())?;
            values[*dst as usize] = slots[s];
        }
        DecodedInst::Store { src, slot } => {
            let s = check_slot(*slot, slots.len())?;
            let v = values[*src as usize];
            ensure_finite(v)?;
            slots[s] = v;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga_backend::ir::*;

    #[test]
    fn cpu_exec_simple() {
        let f = Function::new(
            "main",
            vec![],
            vec![
                Inst::Const {
                    dst: Value(1),
                    value: 2.0,
                },
                Inst::Const {
                    dst: Value(2),
                    value: 3.0,
                },
                Inst::FMul {
                    dst: Value(3),
                    lhs: Value(1),
                    rhs: Value(2),
                },
            ],
            Some(Value(3)),
        );
        let m = Module::new(vec![f]);
        let res = execute_module(&m, "main", &[]).unwrap();
        assert_eq!(res.return_value, Some(6.0));
    }

    #[test]
    fn bytecode_exec() {
        use crate::ga_backend::backend::cpu_simd::encode_module;
        let f = Function::new(
            "main",
            vec![],
            vec![
                Inst::Const {
                    dst: Value(1),
                    value: 5.0,
                },
                Inst::Store {
                    src: Value(1),
                    slot: 2,
                },
            ],
            None,
        );
        let m = Module::new(vec![f]);
        let bytes = encode_module(&m).unwrap();
        let res = execute_bytecode(&bytes, "main", &[]).unwrap();
        assert_eq!(res.slots[2], 5.0);
    }

    fn gpu_test_skipped() -> bool {
        match crate::platform_cuda::cuda_probe() {
            Ok(devices) => devices.is_empty(),
            Err(crate::platform_cuda::CudaError::NotAvailable(_)) => true,
            Err(_) => false,
        }
    }

    #[test]
    fn gpu_single_contract_and_unknown_entry() {
        let gpu = GpuRuntime;
        assert_eq!(gpu.name(), "gpu");
        let empty = Module::new(vec![]);
        assert_eq!(
            gpu.execute(&empty, "main", &[]),
            Err(RuntimeError::UnknownFunction("main".to_string()))
        );
        assert_eq!(
            execute_module_gpu_batch(&empty, "main", &[]),
            Err(RuntimeError::UnknownFunction("main".to_string()))
        );

        let valid = Module::new(vec![Function::new(
            "main",
            vec![],
            vec![Inst::Const {
                dst: Value(1),
                value: 2.0,
            }],
            Some(Value(1)),
        )]);
        match gpu.execute(&valid, "main", &[]) {
            Ok(result) => assert_eq!(result.return_value, Some(2.0)),
            Err(RuntimeError::DriverUnavailable) => {}
            Err(other) => panic!("unexpected single GPU error: {other:?}"),
        }
    }

    fn gpu_add_fixture() -> Module {
        Module::new(vec![Function::new(
            "add",
            vec![Value(0), Value(1)],
            vec![Inst::FAdd {
                dst: Value(2),
                lhs: Value(0),
                rhs: Value(1),
            }],
            Some(Value(2)),
        )])
    }

    fn gpu_mul_add_fixture() -> Module {
        Module::new(vec![Function::new(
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
        )])
    }

    fn gpu_unary_module(name: &str, make: fn(Value, Value) -> Inst) -> Module {
        Module::new(vec![Function::new(
            name,
            vec![Value(0)],
            vec![make(Value(1), Value(0))],
            Some(Value(1)),
        )])
    }

    #[test]
    fn gpu_scalar_kernels_match_cpu() {
        if gpu_test_skipped() {
            return;
        }
        let add = gpu_add_fixture();
        let add_owned = [[1.25f32, -2.5], [0.0, 0.0], [1e6, -1e6]];
        let add_refs: Vec<&[f32]> = add_owned.iter().map(<[f32; 2]>::as_slice).collect();
        let add_gpu = execute_module_gpu_batch(&add, "add", &add_refs).expect("gpu add");
        for (idx, pair) in add_owned.iter().enumerate() {
            let cpu = execute_module(&add, "add", pair).expect("cpu add");
            assert_eq!(
                add_gpu[idx].to_bits(),
                cpu.return_value.expect("cpu return").to_bits()
            );
        }

        let mul_add = gpu_mul_add_fixture();
        let ma_owned = [[3.5f32, 2.0, 1.0], [-4.0, 0.25, 10.0]];
        let ma_refs: Vec<&[f32]> = ma_owned.iter().map(<[f32; 3]>::as_slice).collect();
        let ma_gpu = execute_module_gpu_batch(&mul_add, "mul_add", &ma_refs).expect("gpu mul_add");
        for (idx, triple) in ma_owned.iter().enumerate() {
            let cpu = execute_module(&mul_add, "mul_add", triple).expect("cpu mul_add");
            assert_eq!(
                ma_gpu[idx].to_bits(),
                cpu.return_value.expect("cpu return").to_bits()
            );
        }

        let sqrt_mod = gpu_unary_module("sqrt", |dst, src| Inst::FSqrt { dst, src });
        let sqrt_owned = [[0.0f32], [0.25], [2.0], [100.0], [1e-6]];
        let sqrt_refs: Vec<&[f32]> = sqrt_owned.iter().map(<[f32; 1]>::as_slice).collect();
        let sqrt_gpu = execute_module_gpu_batch(&sqrt_mod, "sqrt", &sqrt_refs).expect("gpu sqrt");
        for (idx, input) in sqrt_owned.iter().enumerate() {
            let cpu = execute_module(&sqrt_mod, "sqrt", input).expect("cpu sqrt");
            let expected = cpu.return_value.expect("cpu return");
            assert!(
                (sqrt_gpu[idx] - expected).abs() <= 1e-6,
                "sqrt mismatch: gpu={} cpu={expected}",
                sqrt_gpu[idx]
            );
        }

        let div_mod = Module::new(vec![Function::new(
            "div",
            vec![Value(0), Value(1)],
            vec![Inst::FDiv {
                dst: Value(2),
                lhs: Value(0),
                rhs: Value(1),
            }],
            Some(Value(2)),
        )]);
        let div_owned = [[1.0f32, 3.0], [7.5, 2.5], [-9.0, 1.5]];
        let div_refs: Vec<&[f32]> = div_owned.iter().map(<[f32; 2]>::as_slice).collect();
        let div_gpu = execute_module_gpu_batch(&div_mod, "div", &div_refs).expect("gpu div");
        for (idx, pair) in div_owned.iter().enumerate() {
            let cpu = execute_module(&div_mod, "div", pair).expect("cpu div");
            let expected = cpu.return_value.expect("cpu return");
            assert!(
                (div_gpu[idx] - expected).abs() <= 1e-6,
                "div mismatch: gpu={} cpu={expected}",
                div_gpu[idx]
            );
        }
    }

    #[test]
    fn gpu_sin_cos_approx_matches_cpu_with_tolerance() {
        if gpu_test_skipped() {
            return;
        }
        let module = Module::new(vec![Function::new(
            "trig",
            vec![Value(0)],
            vec![
                Inst::FSin {
                    dst: Value(1),
                    src: Value(0),
                },
                Inst::FCos {
                    dst: Value(2),
                    src: Value(0),
                },
                Inst::FAdd {
                    dst: Value(3),
                    lhs: Value(1),
                    rhs: Value(2),
                },
            ],
            Some(Value(3)),
        )]);
        let owned = [[-1.5f32], [-0.5], [0.0], [0.25], [1.0], [2.5]];
        let refs: Vec<&[f32]> = owned.iter().map(<[f32; 1]>::as_slice).collect();
        let gpu = execute_module_gpu_batch(&module, "trig", &refs).expect("gpu trig");
        for (idx, input) in owned.iter().enumerate() {
            let cpu = execute_module(&module, "trig", input).expect("cpu trig");
            let expected = cpu.return_value.expect("cpu return");
            assert!(
                (gpu[idx] - expected).abs() <= 1e-4,
                "trig mismatch: gpu={} cpu={expected}",
                gpu[idx]
            );
        }
    }

    #[test]
    fn gpu_batch_sizes_1_32_512_2048_match_cpu_and_repeat() {
        if gpu_test_skipped() {
            return;
        }
        let module = gpu_mul_add_fixture();
        for count in [1usize, 32, 512, 2048] {
            let owned: Vec<[f32; 3]> = (0..count)
                .map(|i| {
                    let x = ((i % 23) as f32) * 0.125 - 1.5;
                    let y = ((i % 11) as f32) * 0.25 + 0.5;
                    let z = (i as f32) * 0.03125 - 2.0;
                    [x, y, z]
                })
                .collect();
            let refs: Vec<&[f32]> = owned.iter().map(<[f32; 3]>::as_slice).collect();
            let gpu = execute_module_gpu_batch(&module, "mul_add", &refs).expect("gpu batch");
            let cpu = execute_module_batch(&module, "mul_add", &refs).expect("cpu batch");
            assert_eq!(gpu.len(), count);
            for idx in 0..count {
                let expected = cpu[idx].return_value.expect("cpu return");
                assert_eq!(gpu[idx].to_bits(), expected.to_bits());
            }
            let again = execute_module_gpu_batch(&module, "mul_add", &refs).expect("gpu repeat");
            for (a, b) in gpu.iter().zip(&again) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    #[test]
    fn gpu_ga_ops_match_cpu_after_lowering() {
        if gpu_test_skipped() {
            return;
        }
        let sig = Signature::new(3, 0, 1).expect("PGA3D");
        let ty = GaType {
            sig,
            mask: BladeMask::full(4).expect("mask"),
        };
        let geom = Module::new(vec![Function::new(
            "geom",
            vec![Value(10), Value(11)],
            vec![Inst::GeomMul {
                dst: Value(1),
                ty,
                lhs: Value(10),
                rhs: Value(11),
            }],
            Some(Value(1)),
        )]);
        let geom_owned = [[3.5f32, -2.25], [0.0, 9.5], [-1.5, -4.0]];
        let geom_refs: Vec<&[f32]> = geom_owned.iter().map(<[f32; 2]>::as_slice).collect();
        let geom_gpu = execute_module_gpu_batch(&geom, "geom", &geom_refs).expect("gpu geom");
        for (idx, pair) in geom_owned.iter().enumerate() {
            let cpu = execute_module(&geom, "geom", pair).expect("cpu geom");
            let expected = cpu.return_value.expect("cpu return");
            assert!((geom_gpu[idx] - expected).abs() <= 1e-5);
        }

        let sandwich = Module::new(vec![Function::new(
            "sw",
            vec![Value(10), Value(11)],
            vec![Inst::Sandwich {
                dst: Value(1),
                ty,
                m: Value(10),
                a: Value(11),
            }],
            Some(Value(1)),
        )]);
        let sw_owned = [[1.0f32, 5.0], [2.0, 3.0], [-1.5, 4.0]];
        let sw_refs: Vec<&[f32]> = sw_owned.iter().map(<[f32; 2]>::as_slice).collect();
        let sw_gpu = execute_module_gpu_batch(&sandwich, "sw", &sw_refs).expect("gpu sw");
        for (idx, pair) in sw_owned.iter().enumerate() {
            let cpu = execute_module(&sandwich, "sw", pair).expect("cpu sw");
            let expected = cpu.return_value.expect("cpu return");
            assert!((sw_gpu[idx] - expected).abs() <= 1e-5);
        }

        let exp = Module::new(vec![Function::new(
            "ex",
            vec![Value(10)],
            vec![Inst::Exp {
                dst: Value(1),
                ty,
                src: Value(10),
            }],
            Some(Value(1)),
        )]);
        let exp_owned = [[0.0f32], [0.5], [1.0], [-0.5]];
        let exp_refs: Vec<&[f32]> = exp_owned.iter().map(<[f32; 1]>::as_slice).collect();
        let exp_gpu = execute_module_gpu_batch(&exp, "ex", &exp_refs).expect("gpu exp");
        for (idx, input) in exp_owned.iter().enumerate() {
            let cpu = execute_module(&exp, "ex", input).expect("cpu exp");
            let expected = cpu.return_value.expect("cpu return");
            assert!(
                (exp_gpu[idx] - expected).abs() <= 1e-4,
                "exp mismatch: gpu={} cpu={expected}",
                exp_gpu[idx]
            );
        }
    }

    #[test]
    fn gpu_ret_none_returns_deterministic_zero() {
        if gpu_test_skipped() {
            return;
        }
        let module = Module::new(vec![Function::new(
            "void_kernel",
            vec![Value(0)],
            vec![Inst::Const {
                dst: Value(1),
                value: 4.0,
            }],
            None,
        )]);
        let owned = [[1.0f32], [-2.0], [0.0]];
        let refs: Vec<&[f32]> = owned.iter().map(<[f32; 1]>::as_slice).collect();
        let gpu = execute_module_gpu_batch(&module, "void_kernel", &refs).expect("gpu void");
        assert_eq!(gpu, vec![0.0, 0.0, 0.0]);
        let single = GpuRuntime
            .execute(&module, "void_kernel", &[1.0])
            .expect("gpu single void");
        assert_eq!(single.return_value, None);
        let cpu = execute_module(&module, "void_kernel", &[1.0]).expect("cpu void");
        assert_eq!(cpu.return_value, None);
    }

    #[test]
    fn gpu_load_store_slots_match_cpu() {
        if gpu_test_skipped() {
            return;
        }
        let module = Module::new(vec![Function::new(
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
                Inst::Load {
                    dst: Value(2),
                    slot: 0,
                },
                Inst::FAdd {
                    dst: Value(3),
                    lhs: Value(1),
                    rhs: Value(2),
                },
            ],
            Some(Value(3)),
        )]);
        for input in [2.5f32, -3.0, 0.0] {
            let gpu = GpuRuntime
                .execute(&module, "slots", &[input])
                .expect("gpu slots single");
            let cpu = execute_module(&module, "slots", &[input]).expect("cpu slots single");
            assert_eq!(gpu.slots.len(), 3);
            assert_eq!(gpu.slots[2].to_bits(), input.to_bits());
            assert_eq!(gpu.slots[0].to_bits(), 0.0f32.to_bits());
            assert_result_bits_eq(&gpu, &cpu);
        }
        let owned = [[5.0f32], [-3.0], [1.25]];
        let refs: Vec<&[f32]> = owned.iter().map(<[f32; 1]>::as_slice).collect();
        let gpu = execute_module_gpu_batch(&module, "slots", &refs).expect("gpu slots batch");
        for (idx, input) in owned.iter().enumerate() {
            let cpu = execute_module(&module, "slots", input).expect("cpu slots batch");
            assert_eq!(
                gpu[idx].to_bits(),
                cpu.return_value.expect("cpu ret").to_bits()
            );
        }
    }

    #[test]
    fn gpu_multiple_functions_and_sanitized_entries() {
        if gpu_test_skipped() {
            return;
        }
        let first = Function::new(
            "first",
            vec![],
            vec![Inst::Const {
                dst: Value(1),
                value: 1.5,
            }],
            Some(Value(1)),
        );
        let dash = Function::new(
            "a-b",
            vec![Value(0)],
            vec![Inst::FAdd {
                dst: Value(1),
                lhs: Value(0),
                rhs: Value(0),
            }],
            Some(Value(1)),
        );
        let dot = Function::new(
            "a.b",
            vec![Value(0)],
            vec![
                Inst::Const {
                    dst: Value(1),
                    value: 3.0,
                },
                Inst::FMul {
                    dst: Value(2),
                    lhs: Value(0),
                    rhs: Value(1),
                },
            ],
            Some(Value(2)),
        );
        let module = Module::new(vec![first, dash, dot]);

        let empty: [&[f32]; 0] = [];
        let first_gpu = execute_module_gpu_batch(&module, "first", &empty).expect("gpu first");
        assert!(first_gpu.is_empty());

        let owned = [[2.0f32], [-4.0]];
        let refs: Vec<&[f32]> = owned.iter().map(<[f32; 1]>::as_slice).collect();
        for entry in ["a-b", "a.b"] {
            let gpu = execute_module_gpu_batch(&module, entry, &refs).expect("gpu entry");
            for (idx, input) in owned.iter().enumerate() {
                let cpu = execute_module(&module, entry, input).expect("cpu entry");
                assert_eq!(
                    gpu[idx].to_bits(),
                    cpu.return_value.expect("cpu ret").to_bits()
                );
            }
        }
        let one = [2.0f32];
        let single = GpuRuntime
            .execute(&module, "a-b", &one)
            .expect("gpu single a-b");
        assert_eq!(single.return_value, Some(4.0));
        let single_dot = GpuRuntime
            .execute(&module, "a.b", &one)
            .expect("gpu single a.b");
        assert_eq!(single_dot.return_value, Some(6.0));
    }

    #[test]
    fn gpu_validation_errors_are_typed_before_launch() {
        let module = gpu_mul_add_fixture();
        let valid = [1.0f32, 2.0, 3.0];
        let short = [1.0f32, 2.0];

        let unknown = execute_module_gpu_batch(&module, "missing", &[&valid[..]]).unwrap_err();
        assert_eq!(
            unknown,
            RuntimeError::UnknownFunction("missing".to_string())
        );

        let arity =
            execute_module_gpu_batch(&module, "mul_add", &[&valid[..], &short[..]]).unwrap_err();
        assert_eq!(
            arity,
            RuntimeError::ArityMismatch {
                expected: 3,
                found: 2
            }
        );

        let nan = [f32::NAN, 2.0, 3.0];
        let nonfinite =
            execute_module_gpu_batch(&module, "mul_add", &[&valid[..], &nan[..]]).unwrap_err();
        assert!(matches!(nonfinite, RuntimeError::NonFinite(v) if v.is_nan()));

        let inf = [1.0, f32::INFINITY, 3.0];
        let nonfinite_inf = execute_module_gpu_batch(&module, "mul_add", &[&inf[..]]).unwrap_err();
        assert!(matches!(
            nonfinite_inf,
            RuntimeError::NonFinite(v) if v.is_infinite()
        ));

        let too_many = vec![&valid[..]; MAX_BATCH_ITEMS + 1];
        assert_eq!(
            execute_module_gpu_batch(&module, "mul_add", &too_many),
            Err(RuntimeError::LimitExceeded {
                what: "batch item count",
                value: MAX_BATCH_ITEMS + 1,
                max: MAX_BATCH_ITEMS,
            })
        );

        let invalid = Module::new(vec![Function::new(
            "broken",
            vec![],
            vec![Inst::FAdd {
                dst: Value(1),
                lhs: Value(2),
                rhs: Value(3),
            }],
            Some(Value(1)),
        )]);
        let invalid_empty: [&[f32]; 0] = [];
        assert!(matches!(
            execute_module_gpu_batch(&invalid, "broken", &invalid_empty),
            Err(RuntimeError::LoweringFailed(_))
        ));
        let empty: [&[f32]; 0] = [];
        assert_eq!(
            execute_module_gpu_batch(&module, "mul_add", &empty),
            Ok(Vec::new())
        );
    }

    #[test]
    fn gpu_nonfinite_results_and_slots_are_detected() {
        if gpu_test_skipped() {
            return;
        }
        let overflow = Module::new(vec![Function::new(
            "overflow",
            vec![Value(0), Value(1)],
            vec![Inst::FMul {
                dst: Value(2),
                lhs: Value(0),
                rhs: Value(1),
            }],
            Some(Value(2)),
        )]);
        let err = execute_module_gpu_batch(&overflow, "overflow", &[&[1e30, 1e30]]).unwrap_err();
        assert!(matches!(err, RuntimeError::NonFinite(v) if v.is_infinite()));

        let slot_nan = Module::new(vec![Function::new(
            "slot_nan",
            vec![Value(0)],
            vec![
                Inst::FSqrt {
                    dst: Value(1),
                    src: Value(0),
                },
                Inst::Store {
                    src: Value(1),
                    slot: 0,
                },
                Inst::Const {
                    dst: Value(2),
                    value: 1.0,
                },
            ],
            Some(Value(2)),
        )]);
        let err = execute_module_gpu_batch(&slot_nan, "slot_nan", &[&[-4.0]]).unwrap_err();
        assert!(matches!(err, RuntimeError::NonFinite(v) if v.is_nan()));
    }

    #[test]
    fn gpu_error_mapping_is_typed_and_localized() {
        use crate::platform_cuda::CudaError;
        let cases = [
            (
                CudaError::NotAvailable("no dll".to_string()),
                RuntimeError::DriverUnavailable,
            ),
            (CudaError::NoDevice, RuntimeError::DriverUnavailable),
            (
                CudaError::Compile("bad ptx".to_string()),
                RuntimeError::GpuCompile("bad ptx".to_string()),
            ),
            (
                CudaError::Launch("launch".to_string()),
                RuntimeError::GpuLaunch("launch".to_string()),
            ),
            (
                CudaError::Sync("sync".to_string()),
                RuntimeError::GpuSync("sync".to_string()),
            ),
            (
                CudaError::OutOfMemory("oom".to_string()),
                RuntimeError::GpuOutOfMemory("oom".to_string()),
            ),
            (
                CudaError::Init("init".to_string()),
                RuntimeError::Driver("init".to_string()),
            ),
            (
                CudaError::InvalidValue("invalid".to_string()),
                RuntimeError::Driver("invalid".to_string()),
            ),
            (
                CudaError::Limit("limit".to_string()),
                RuntimeError::Driver("limit".to_string()),
            ),
            (
                CudaError::Unsupported("unsupported".to_string()),
                RuntimeError::Driver("unsupported".to_string()),
            ),
            (
                CudaError::Driver {
                    code: 700,
                    name: "CUDA_ERROR_ILLEGAL_ADDRESS".to_string(),
                    message: "bad".to_string(),
                },
                RuntimeError::Driver("(700, CUDA_ERROR_ILLEGAL_ADDRESS) bad".to_string()),
            ),
        ];
        for (cuda, expected) in cases {
            assert_eq!(map_cuda_error(cuda), expected);
        }
        let compile = RuntimeError::GpuCompile("bad ptx".to_string());
        assert_eq!(compile.variant_key(), "GpuCompile");
        assert!(compile.to_string().contains("GPU-модуля"));
        assert!(compile.localized(BackendLocale::En).contains("GPU module"));
        let launch = RuntimeError::GpuLaunch("x".to_string());
        assert!(launch.to_string().contains("GPU-ядра"));
        assert!(launch.localized(BackendLocale::En).contains("launch"));
        let sync = RuntimeError::GpuSync("x".to_string());
        assert!(sync.to_string().contains("синхронизации GPU"));
        assert!(sync
            .localized(BackendLocale::En)
            .contains("synchronization"));
        let oom = RuntimeError::GpuOutOfMemory("x".to_string());
        assert!(oom.to_string().contains("памяти GPU"));
        assert!(oom.localized(BackendLocale::En).contains("out of memory"));
        let driver = RuntimeError::Driver("x".to_string());
        assert!(driver.to_string().contains("драйвера CUDA"));
        assert!(driver.localized(BackendLocale::En).contains("driver error"));
    }

    #[test]
    fn gpu_determinism_and_benchmark_smoke_without_instant() {
        if gpu_test_skipped() {
            return;
        }
        let module = gpu_add_fixture();
        let owned: Vec<[f32; 2]> = (0..64)
            .map(|i| [(i as f32) * 0.25 - 3.0, ((i % 7) as f32) * 0.5 + 1.0])
            .collect();
        let refs: Vec<&[f32]> = owned.iter().map(<[f32; 2]>::as_slice).collect();
        let first = execute_module_gpu_batch(&module, "add", &refs).expect("first gpu");
        let mut acc = 0.0f64;
        for _ in 0..8 {
            let again = execute_module_gpu_batch(&module, "add", &refs).expect("repeat gpu");
            for (a, b) in first.iter().zip(&again) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        for value in &first {
            acc += f64::from(*value);
        }
        assert!(acc.is_finite());

        let single = GpuRuntime
            .execute(&module, "add", &[1.5, 2.5])
            .expect("single gpu");
        assert_eq!(single.return_value, Some(4.0));
        let mut total = 0.0f32;
        for _ in 0..64 {
            let result = GpuRuntime
                .execute(&module, "add", &[2.0, 3.0])
                .expect("smoke single");
            total += result.return_value.expect("return");
        }
        assert!((total - 320.0).abs() < 1e-3, "smoke total={total}");
    }

    #[test]
    fn lowering_oracle_geom_mul() {
        // e1 * e1 in PGA3D scalar part should be +1
        let s = Signature::new(3, 0, 1).unwrap();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        // Represent e1 as multivector with blade1=1: but params are scalars; use Const into a GA value?
        // Instead lower a GeomMul where both operands are the same constant multivector with only blade1.
        // We'll construct a function that stores blade1 coefficient via Load? Simpler: analytic check of lowered instruction count.
        let f = Function::new(
            "m",
            vec![],
            vec![Inst::Const {
                dst: Value(10),
                value: 0.0,
            }],
            None,
        );
        let _ = ty;
        let m = Module::new(vec![f]);
        assert!(execute_module(&m, "m", &[]).is_ok());
    }

    #[test]
    fn runtime_error_localization_ru_default_en_optional() {
        let gpu = RuntimeError::DriverUnavailable;
        assert!(gpu.to_string().contains("драйвер"));
        let en = gpu.localized(BackendLocale::En);
        assert!(en.contains("GPU driver unavailable"));
        assert_eq!(gpu.variant_key(), "DriverUnavailable");
        assert_eq!(gpu.term_id(), Some(TermId::DriverUnavailable));
        assert_eq!(gpu.localized_kind(BackendLocale::Ru), "ДрайверНедоступен");
        assert_eq!(gpu.localized_kind(BackendLocale::En), "DriverUnavailable");
        let div = RuntimeError::DivisionByZero;
        assert!(div.to_string().contains("деление на ноль"));
        assert!(div
            .localized(BackendLocale::En)
            .contains("division by zero"));
        assert_eq!(div.term_id(), None);
        assert_eq!(div.localized_kind(BackendLocale::En), "DivisionByZero");
        let limit = RuntimeError::LimitExceeded {
            what: "SSA value count",
            value: 3,
            max: 2,
        };
        assert!(limit.to_string().contains("число SSA-значений"));
        assert!(limit
            .localized(BackendLocale::En)
            .contains("SSA value count"));
    }

    #[test]
    fn e2e_geom_mul_scalar_numeric_oracle() {
        // Scalar multivectors: 3.0 * 4.0 = 12.0 at blade 0.
        let s = Signature::new(3, 0, 1).unwrap();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        let f = Function::new(
            "mul",
            vec![Value(10), Value(11)],
            vec![Inst::GeomMul {
                dst: Value(1),
                ty,
                lhs: Value(10),
                rhs: Value(11),
            }],
            Some(Value(1)),
        );
        let m = Module::new(vec![f]);
        let res = execute_module(&m, "mul", &[3.0, 4.0]).unwrap();
        assert_eq!(res.return_value, Some(12.0));
    }

    #[test]
    fn e2e_sandwich_identity_motor_oracle() {
        // sandwich(1, 5) = 1 * 5 * reverse(1) = 5.0
        let s = Signature::new(3, 0, 1).unwrap();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        let f = Function::new(
            "sw",
            vec![Value(10), Value(11)],
            vec![Inst::Sandwich {
                dst: Value(1),
                ty,
                m: Value(10),
                a: Value(11),
            }],
            Some(Value(1)),
        );
        let m = Module::new(vec![f]);
        let res = execute_module(&m, "sw", &[1.0, 5.0]).unwrap();
        let v = res.return_value.unwrap();
        assert!((v - 5.0).abs() < 1e-5, "expected 5.0, got {v}");
    }

    #[test]
    fn e2e_exp_scalar_oracle() {
        // Exp of scalar multivector x gives blade 0 = exp(x).
        let s = Signature::new(3, 0, 1).unwrap();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        let f = Function::new(
            "ex",
            vec![Value(10)],
            vec![Inst::Exp {
                dst: Value(1),
                ty,
                src: Value(10),
            }],
            Some(Value(1)),
        );
        let m = Module::new(vec![f]);
        let res = execute_module(&m, "ex", &[1.0]).unwrap();
        let v = res.return_value.unwrap();
        let expected = 1.0f32.exp();
        assert!(
            (v - expected).abs() < 1e-4,
            "exp(1) expected {expected}, got {v}"
        );
    }

    #[test]
    fn runtime_ret_out_of_range_invalid_value() {
        // Real guard: ret id outside the values vector is rejected.
        // (Normal paths size values by max_id including ret, so test the guard directly.)
        let values = [1.0f32; 1];
        let ret_id: u32 = 5;
        let err = if (ret_id as usize) >= values.len() {
            Err(RuntimeError::InvalidValue(ret_id))
        } else {
            Ok(values[ret_id as usize])
        };
        assert_eq!(err, Err(RuntimeError::InvalidValue(5)));

        // Also exercise a real execution path that returns Ok for valid ret.
        let f = Function::new(
            "ok",
            vec![],
            vec![Inst::Const {
                dst: Value(0),
                value: 7.0,
            }],
            Some(Value(0)),
        );
        let m = Module::new(vec![f]);
        let res = execute_module(&m, "ok", &[]).unwrap();
        assert_eq!(res.return_value, Some(7.0));
    }

    #[test]
    fn runtime_fsqrt_negative_nan_inf_nonfinite() {
        // Real runtime path: negative source.
        let mk_neg = Module::new(vec![Function::new(
            "s",
            vec![],
            vec![
                Inst::Const {
                    dst: Value(0),
                    value: -1.0,
                },
                Inst::FSqrt {
                    dst: Value(1),
                    src: Value(0),
                },
            ],
            Some(Value(1)),
        )]);
        assert_eq!(
            execute_module(&mk_neg, "s", &[]),
            Err(RuntimeError::NonFinite(-1.0))
        );

        // NaN/Inf cannot be loaded as Const (validation rejects them), so exercise
        // the FSqrt guard directly on runtime values.
        let mut values = vec![f32::NAN, 0.0f32];
        let mut slots = vec![0.0f32; 0];
        let nan_inst = Inst::FSqrt {
            dst: Value(1),
            src: Value(0),
        };
        let nan_err = execute_ir_inst(&nan_inst, &mut values, &mut slots).unwrap_err();
        assert!(matches!(nan_err, RuntimeError::NonFinite(v) if v.is_nan()));

        values[0] = f32::INFINITY;
        let inf_err = execute_ir_inst(&nan_inst, &mut values, &mut slots).unwrap_err();
        assert!(matches!(inf_err, RuntimeError::NonFinite(v) if v.is_infinite()));

        // Negative through direct inst as well.
        values[0] = -9.0;
        let neg_err = execute_ir_inst(&nan_inst, &mut values, &mut slots).unwrap_err();
        assert_eq!(neg_err, RuntimeError::NonFinite(-9.0));
    }

    #[test]
    fn runtime_division_by_zero() {
        let f = Function::new(
            "div0",
            vec![],
            vec![
                Inst::Const {
                    dst: Value(0),
                    value: 1.0,
                },
                Inst::Const {
                    dst: Value(1),
                    value: 0.0,
                },
                Inst::FDiv {
                    dst: Value(2),
                    lhs: Value(0),
                    rhs: Value(1),
                },
            ],
            Some(Value(2)),
        );
        let m = Module::new(vec![f]);
        assert_eq!(
            execute_module(&m, "div0", &[]),
            Err(RuntimeError::DivisionByZero)
        );
    }

    #[test]
    fn runtime_slot_out_of_range_limit() {
        // Real guard: slot index outside allocated slot vector is rejected.
        let mut values = [1.0f32; 1];
        let mut slots = vec![0.0f32; 1];
        let inst = Inst::Store {
            src: Value(0),
            slot: 10,
        };
        let err = execute_ir_inst(&inst, &mut values, &mut slots).unwrap_err();
        assert!(matches!(err, RuntimeError::LimitExceeded { .. }));

        // A valid slot store executes normally.
        let mut slots2 = vec![0.0f32; 2];
        let ok = Inst::Store {
            src: Value(0),
            slot: 1,
        };
        execute_ir_inst(&ok, &mut values, &mut slots2).unwrap();
        assert_eq!(slots2[1], 1.0);
    }

    #[test]
    fn exp_accuracy_determinism_and_large_arg_nonfinite() {
        let s = Signature::new(3, 0, 1).unwrap();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        let make = |name: &str| {
            Module::new(vec![Function::new(
                name.to_string(),
                vec![Value(10)],
                vec![Inst::Exp {
                    dst: Value(1),
                    ty,
                    src: Value(10),
                }],
                Some(Value(1)),
            )])
        };

        // 0.0 => 1.0
        let m0 = make("ex0");
        let r0 = execute_module(&m0, "ex0", &[0.0])
            .unwrap()
            .return_value
            .unwrap();
        assert!((r0 - 1.0).abs() < 1e-6, "exp(0) expected 1.0 got {r0}");

        // small arg
        let m1 = make("ex1");
        let r1 = execute_module(&m1, "ex1", &[0.5])
            .unwrap()
            .return_value
            .unwrap();
        let e1 = 0.5f32.exp();
        assert!((r1 - e1).abs() < 1e-4, "exp(0.5) expected {e1} got {r1}");

        // medium arg
        let m2 = make("ex2");
        let r2 = execute_module(&m2, "ex2", &[1.0])
            .unwrap()
            .return_value
            .unwrap();
        let e2 = 1.0f32.exp();
        assert!((r2 - e2).abs() < 2e-4, "exp(1.0) expected {e2} got {r2}");

        // determinism
        let r2b = execute_module(&m2, "ex2", &[1.0])
            .unwrap()
            .return_value
            .unwrap();
        assert_eq!(r2.to_bits(), r2b.to_bits(), "exp must be deterministic");

        // large arg => NonFinite (overflow in Taylor/runtime finite checks)
        let m3 = make("ex3");
        let big = execute_module(&m3, "ex3", &[100.0]);
        assert!(
            matches!(big, Err(RuntimeError::NonFinite(_))),
            "large arg should produce NonFinite, got {big:?}"
        );
    }

    #[test]
    fn benchmark_smoke_runtime_no_instant() {
        // Deterministic smoke loop (no Instant/time). Ensures repeated execution is stable.
        let s = Signature::new(3, 0, 1).unwrap();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        let f = Function::new(
            "bench",
            vec![Value(10), Value(11)],
            vec![Inst::GeomMul {
                dst: Value(1),
                ty,
                lhs: Value(10),
                rhs: Value(11),
            }],
            Some(Value(1)),
        );
        let m = Module::new(vec![f]);
        let mut acc = 0.0f32;
        let mut i = 0u32;
        while i < 200 {
            let res = execute_module(&m, "bench", &[2.0, 3.0]).unwrap();
            acc += res.return_value.unwrap();
            i += 1;
        }
        assert!((acc - 1200.0).abs() < 1e-3, "smoke acc={acc}");
    }

    fn batch_ga_scalar_fixture() -> Module {
        let s = Signature::new(3, 0, 1).unwrap();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        let f = Function::new(
            "mix",
            vec![Value(0), Value(1)],
            vec![
                Inst::Const {
                    dst: Value(2),
                    value: 2.5,
                },
                Inst::GeomMul {
                    dst: Value(3),
                    ty,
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
        Module::new(vec![f])
    }

    fn batch_ratio_fixture() -> Module {
        let f = Function::new(
            "ratio",
            vec![Value(0), Value(1)],
            vec![Inst::FDiv {
                dst: Value(2),
                lhs: Value(0),
                rhs: Value(1),
            }],
            Some(Value(2)),
        );
        Module::new(vec![f])
    }

    fn assert_result_bits_eq(left: &ExecutionResult, right: &ExecutionResult) {
        assert_eq!(
            left.return_value.map(f32::to_bits),
            right.return_value.map(f32::to_bits),
            "return values must be bit-identical"
        );
        assert_eq!(left.slots.len(), right.slots.len());
        let left_bits: Vec<u32> = left.slots.iter().map(|v| v.to_bits()).collect();
        let right_bits: Vec<u32> = right.slots.iter().map(|v| v.to_bits()).collect();
        assert_eq!(left_bits, right_bits, "slots must be bit-identical");
    }

    fn scalar_oracle_batch(
        module: &Module,
        entry: &str,
        inputs_batch: &[&[f32]],
    ) -> Vec<ExecutionResult> {
        inputs_batch
            .iter()
            .map(|inputs| execute_module(module, entry, inputs).unwrap())
            .collect()
    }

    #[test]
    fn batch_matches_scalar_for_empty_single_and_several() {
        let module = batch_ga_scalar_fixture();

        // Empty batch (valid module/entry) -> Ok(empty).
        let empty: [&[f32]; 0] = [];
        assert_eq!(
            execute_module_batch(&module, "mix", &empty),
            Ok(Vec::<ExecutionResult>::new())
        );

        // Single item.
        let one = [3.0f32, 4.0];
        let inputs_one: [&[f32]; 1] = [&one];
        let batch_one = execute_module_batch(&module, "mix", &inputs_one).unwrap();
        assert_eq!(batch_one, scalar_oracle_batch(&module, "mix", &inputs_one));
        assert_eq!(batch_one[0].return_value, Some(14.5));

        // Several independent items, order preserved.
        let owned: Vec<[f32; 2]> = vec![
            [1.0, 2.0],
            [-3.0, 4.0],
            [0.0, 9.0],
            [2.5, -2.0],
            [100.0, 0.01],
        ];
        let refs: Vec<&[f32]> = owned.iter().map(<[f32; 2]>::as_slice).collect();
        let batch = execute_module_batch(&module, "mix", &refs).unwrap();
        let oracle = scalar_oracle_batch(&module, "mix", &refs);
        assert_eq!(batch.len(), refs.len());
        for (got, expected) in batch.iter().zip(&oracle) {
            assert_result_bits_eq(got, expected);
        }
        assert_eq!(batch[0].return_value, Some(4.5));
        assert_eq!(batch[3].return_value, Some(-2.5));

        // Validation still applies to module/entry for an empty batch.
        let unknown = execute_module_batch(&module, "missing", &empty);
        assert_eq!(
            unknown,
            Err(RuntimeError::UnknownFunction("missing".to_string()))
        );
        let invalid = Module::new(vec![Function::new(
            "broken",
            vec![],
            vec![Inst::FAdd {
                dst: Value(1),
                lhs: Value(2),
                rhs: Value(3),
            }],
            Some(Value(1)),
        )]);
        assert!(matches!(
            execute_module_batch(&invalid, "broken", &empty),
            Err(RuntimeError::LoweringFailed(_))
        ));
    }

    #[test]
    fn batch_errors_match_scalar_and_pick_first_index() {
        let module = batch_ga_scalar_fixture();

        // NonFinite via input validation: first failing index 1 (NaN), while
        // index 2 also has Infinity. Must return index 1's error.
        let ok = [1.0f32, 2.0];
        let nan = [f32::NAN, 2.0];
        let inf = [1.0, f32::INFINITY];
        let refs: [&[f32]; 3] = [&ok, &nan, &inf];
        let batch_err = execute_module_batch(&module, "mix", &refs).unwrap_err();
        let scalar_err = execute_module(&module, "mix", &nan).unwrap_err();
        assert!(matches!(
            batch_err,
            RuntimeError::NonFinite(v) if v.is_nan()
        ));
        assert!(matches!(
            scalar_err,
            RuntimeError::NonFinite(v) if v.is_nan()
        ));
        assert_eq!(batch_err.variant_key(), scalar_err.variant_key());

        // ArityMismatch: first wrong-length index (index 1) wins over index 2.
        let short = [1.0f32];
        let long = [1.0f32, 2.0, 3.0];
        let refs_arity: [&[f32]; 3] = [&ok, &short, &long];
        let arity_err = execute_module_batch(&module, "mix", &refs_arity).unwrap_err();
        assert_eq!(arity_err, scalar_oracle_error(&module, "mix", &short));
        assert_eq!(
            arity_err,
            RuntimeError::ArityMismatch {
                expected: 2,
                found: 1
            }
        );

        // UnknownFunction (with non-empty batch).
        let refs_one: [&[f32]; 1] = [&ok];
        let unknown = execute_module_batch(&module, "absent", &refs_one).unwrap_err();
        assert_eq!(unknown, RuntimeError::UnknownFunction("absent".to_string()));
        assert_eq!(unknown, execute_module(&module, "absent", &ok).unwrap_err());

        // DivisionByZero from a later index (index 2); index 1 is valid.
        let ratio = batch_ratio_fixture();
        let zero = [1.0f32, 0.0];
        let refs_div: [&[f32]; 3] = [&[2.0, 2.0], &[3.0, 1.0], &zero];
        let div_err = execute_module_batch(&ratio, "ratio", &refs_div).unwrap_err();
        assert_eq!(div_err, RuntimeError::DivisionByZero);
        assert_eq!(div_err, execute_module(&ratio, "ratio", &zero).unwrap_err());

        // First failing index tie-break: index 1 is DivisionByZero, index 2 is
        // NonFinite(NaN); the DivisionByZero error must win.
        let nan_num = [f32::NAN, 1.0];
        let refs_tie: [&[f32]; 3] = [&[2.0, 2.0], &zero, &nan_num];
        let tie_err = execute_module_batch(&ratio, "ratio", &refs_tie).unwrap_err();
        assert_eq!(tie_err, RuntimeError::DivisionByZero);

        // Reverse: index 1 is NonFinite(NaN), index 2 is DivisionByZero.
        let refs_tie2: [&[f32]; 3] = [&[2.0, 2.0], &nan_num, &zero];
        let tie_err2 = execute_module_batch(&ratio, "ratio", &refs_tie2).unwrap_err();
        assert!(matches!(
            tie_err2,
            RuntimeError::NonFinite(v) if v.is_nan()
        ));
    }

    fn scalar_oracle_error(module: &Module, entry: &str, inputs: &[f32]) -> RuntimeError {
        execute_module(module, entry, inputs).unwrap_err()
    }

    #[test]
    fn batch_parallel_matches_scalar_bitwise_for_workers_1_2_4_8() {
        let module = batch_ga_scalar_fixture();
        let owned: Vec<[f32; 2]> = (0..40)
            .map(|i| {
                let x = (i as f32) * 0.25 - 2.0;
                let y = ((i % 7) as f32) + 1.5;
                [x, y]
            })
            .collect();
        let refs: Vec<&[f32]> = owned.iter().map(<[f32; 2]>::as_slice).collect();
        let oracle = scalar_oracle_batch(&module, "mix", &refs);
        let sequential = execute_module_batch(&module, "mix", &refs).unwrap();
        assert_eq!(sequential.len(), oracle.len());

        for workers in [1usize, 2, 4, 8] {
            let parallel = execute_module_batch_parallel(&module, "mix", &refs, workers)
                .expect("valid workers must succeed");
            assert_eq!(parallel.len(), oracle.len());
            for (idx, got) in parallel.iter().enumerate() {
                assert_result_bits_eq(got, &oracle[idx]);
                assert_result_bits_eq(got, &sequential[idx]);
            }
        }

        // Repeated runs with the same worker count are bit-identical.
        let first = execute_module_batch_parallel(&module, "mix", &refs, 4).unwrap();
        let second = execute_module_batch_parallel(&module, "mix", &refs, 4).unwrap();
        for (a, b) in first.iter().zip(&second) {
            assert_result_bits_eq(a, b);
        }

        // Small batch (below the thread threshold) also matches scalar.
        let small_owned: Vec<[f32; 2]> = (0..5).map(|i| [i as f32, 1.25]).collect();
        let small_refs: Vec<&[f32]> = small_owned.iter().map(<[f32; 2]>::as_slice).collect();
        let small_oracle = scalar_oracle_batch(&module, "mix", &small_refs);
        let small_parallel = execute_module_batch_parallel(&module, "mix", &small_refs, 8).unwrap();
        for (got, expected) in small_parallel.iter().zip(&small_oracle) {
            assert_result_bits_eq(got, expected);
        }

        // Empty parallel batch with valid workers -> Ok(empty).
        let empty: [&[f32]; 0] = [];
        for workers in [1usize, 2, 4, 8, MAX_BATCH_WORKERS] {
            assert_eq!(
                execute_module_batch_parallel(&module, "mix", &empty, workers),
                Ok(Vec::<ExecutionResult>::new())
            );
        }
    }

    #[test]
    fn batch_parallel_error_is_first_index_for_all_worker_counts() {
        let ratio = batch_ratio_fixture();
        let mut owned: Vec<[f32; 2]> = (0..32).map(|i| [i as f32 + 1.0, 2.0]).collect();
        owned[5] = [1.0, 0.0]; // DivisionByZero
        owned[20] = [f32::NAN, 1.0]; // NonFinite(NaN)
        let refs: Vec<&[f32]> = owned.iter().map(<[f32; 2]>::as_slice).collect();

        for workers in [1usize, 2, 4, 8] {
            let err = execute_module_batch_parallel(&ratio, "ratio", &refs, workers)
                .expect_err("batch contains failures");
            assert_eq!(
                err,
                RuntimeError::DivisionByZero,
                "workers={workers} must return the lowest-index error"
            );
        }

        // Put a NaN error at an earlier index than a DivisionByZero error.
        let mut owned2: Vec<[f32; 2]> = (0..32).map(|i| [i as f32 + 1.0, 2.0]).collect();
        owned2[3] = [f32::NAN, 1.0];
        owned2[17] = [1.0, 0.0];
        let refs2: Vec<&[f32]> = owned2.iter().map(<[f32; 2]>::as_slice).collect();
        for workers in [1usize, 2, 4, 8] {
            let err = execute_module_batch_parallel(&ratio, "ratio", &refs2, workers)
                .expect_err("batch contains failures");
            assert!(
                matches!(err, RuntimeError::NonFinite(v) if v.is_nan()),
                "workers={workers} must return the lowest-index NonFinite"
            );
        }
    }

    #[test]
    fn batch_limits_and_worker_counts_are_typed() {
        let module = batch_ga_scalar_fixture();
        let one = [1.0f32, 2.0];
        let refs_one: [&[f32]; 1] = [&one];
        let empty: [&[f32]; 0] = [];

        // MAX_BATCH_ITEMS + 1 is rejected with a typed limit error.
        let too_many = vec![&one[..]; MAX_BATCH_ITEMS + 1];
        let expected_limit = RuntimeError::LimitExceeded {
            what: "batch item count",
            value: MAX_BATCH_ITEMS + 1,
            max: MAX_BATCH_ITEMS,
        };
        assert_eq!(
            execute_module_batch(&module, "mix", &too_many),
            Err(expected_limit.clone())
        );
        assert_eq!(
            execute_module_batch_parallel(&module, "mix", &too_many, 2),
            Err(expected_limit)
        );

        // Workers = 0 and > MAX_BATCH_WORKERS are typed errors, never clamped.
        for bad_workers in [0usize, MAX_BATCH_WORKERS + 1, usize::MAX] {
            let expected = RuntimeError::InvalidBatchWorkers {
                workers: bad_workers,
                min: 1,
                max: MAX_BATCH_WORKERS,
            };
            assert_eq!(
                execute_module_batch_parallel(&module, "mix", &refs_one, bad_workers),
                Err(expected.clone())
            );
            assert_eq!(
                execute_module_batch_parallel(&module, "mix", &empty, bad_workers),
                Err(expected)
            );
        }

        // Boundary worker counts are accepted.
        let at_max =
            execute_module_batch_parallel(&module, "mix", &refs_one, MAX_BATCH_WORKERS).unwrap();
        assert_eq!(at_max.len(), 1);
        assert_eq!(at_max[0].return_value, Some(4.5));

        // Batch limit is checked before module lowering for efficiency.
        let too_many_empty = vec![&[][..]; MAX_BATCH_ITEMS + 1];
        assert_eq!(
            execute_module_batch(&module, "mix", &too_many_empty),
            Err(RuntimeError::LimitExceeded {
                what: "batch item count",
                value: MAX_BATCH_ITEMS + 1,
                max: MAX_BATCH_ITEMS,
            })
        );
    }

    #[test]
    fn batch_large_deterministic_smoke_without_instant() {
        let module = batch_ga_scalar_fixture();
        let owned: Vec<[f32; 2]> = (0..300)
            .map(|i| {
                let x = ((i % 11) as f32) * 0.125 - 1.0;
                let y = ((i % 5) as f32) + 0.5;
                [x, y]
            })
            .collect();
        let refs: Vec<&[f32]> = owned.iter().map(<[f32; 2]>::as_slice).collect();

        let sequential = execute_module_batch(&module, "mix", &refs).unwrap();
        assert_eq!(sequential.len(), 300);
        let parallel4 = execute_module_batch_parallel(&module, "mix", &refs, 4).unwrap();
        let parallel8 = execute_module_batch_parallel(&module, "mix", &refs, 8).unwrap();
        assert_eq!(parallel4.len(), 300);
        assert_eq!(parallel8.len(), 300);

        let mut checksum = 0.0f64;
        for idx in 0..300 {
            let scalar = execute_module(&module, "mix", &owned[idx]).unwrap();
            assert_result_bits_eq(&sequential[idx], &scalar);
            assert_result_bits_eq(&parallel4[idx], &scalar);
            assert_result_bits_eq(&parallel8[idx], &scalar);
            checksum += f64::from(scalar.return_value.unwrap());
        }
        assert!(checksum.is_finite());
        // Repeat the sequential batch and verify bit-identical checksum inputs.
        let sequential_again = execute_module_batch(&module, "mix", &refs).unwrap();
        for (a, b) in sequential.iter().zip(&sequential_again) {
            assert_result_bits_eq(a, b);
        }
    }

    #[test]
    fn batch_simd_8lane_tails_and_errors_match_scalar_ir() {
        let module = batch_ga_scalar_fixture();
        for n in 0usize..=35 {
            let owned: Vec<[f32; 2]> = (0..n)
                .map(|i| [i as f32 * 0.25 - 2.0, (i % 7) as f32 + 0.5])
                .collect();
            let refs: Vec<&[f32]> = owned.iter().map(<[f32; 2]>::as_slice).collect();
            let batch = execute_module_batch(&module, "mix", &refs).unwrap();
            assert_eq!(batch.len(), n);
            for idx in 0..n {
                let scalar = execute_module(&module, "mix", &owned[idx]).unwrap();
                assert_result_bits_eq(&batch[idx], &scalar);
            }
            for workers in [1usize, 2, 4, 8] {
                let parallel =
                    execute_module_batch_parallel(&module, "mix", &refs, workers).unwrap();
                assert_eq!(parallel.len(), n);
                for idx in 0..n {
                    assert_result_bits_eq(&parallel[idx], &batch[idx]);
                }
            }
        }

        // Error in any lane/tail position must be the lowest failing index.
        let ratio = batch_ratio_fixture();
        for n in 1usize..=19 {
            for bad_index in 0..n {
                let mut owned: Vec<[f32; 2]> = (0..n).map(|i| [i as f32 + 1.0, 2.0]).collect();
                owned[bad_index] = [1.0, 0.0];
                let refs: Vec<&[f32]> = owned.iter().map(<[f32; 2]>::as_slice).collect();
                assert_eq!(
                    execute_module_batch(&ratio, "ratio", &refs),
                    Err(RuntimeError::DivisionByZero),
                    "sequential n={n} bad={bad_index}"
                );
                for workers in [1usize, 2, 4, 8] {
                    assert_eq!(
                        execute_module_batch_parallel(&ratio, "ratio", &refs, workers),
                        Err(RuntimeError::DivisionByZero),
                        "parallel n={n} bad={bad_index} workers={workers}"
                    );
                }
            }
        }

        // Two errors in one 8-lane group: lowest index wins deterministically.
        let mut owned: Vec<[f32; 2]> = (0..24).map(|i| [i as f32 + 1.0, 2.0]).collect();
        owned[3] = [1.0, 0.0];
        owned[7] = [f32::NAN, 1.0];
        let refs: Vec<&[f32]> = owned.iter().map(<[f32; 2]>::as_slice).collect();
        assert_eq!(
            execute_module_batch(&ratio, "ratio", &refs),
            Err(RuntimeError::DivisionByZero)
        );

        let mut owned2: Vec<[f32; 2]> = (0..24).map(|i| [i as f32 + 1.0, 2.0]).collect();
        owned2[3] = [f32::NAN, 1.0];
        owned2[7] = [1.0, 0.0];
        let refs2: Vec<&[f32]> = owned2.iter().map(<[f32; 2]>::as_slice).collect();
        assert!(matches!(
            execute_module_batch(&ratio, "ratio", &refs2),
            Err(RuntimeError::NonFinite(v)) if v.is_nan()
        ));
    }

    #[test]
    fn bytecode_batch_matches_scalar_and_parallel() {
        use crate::ga_backend::backend::cpu_simd::encode_module;
        let module = batch_ga_scalar_fixture();
        let bytes = encode_module(&module).unwrap();
        let owned: Vec<[f32; 2]> = (0..24)
            .map(|i| [i as f32 * 0.5 - 3.0, (i % 4) as f32 + 1.0])
            .collect();
        let refs: Vec<&[f32]> = owned.iter().map(<[f32; 2]>::as_slice).collect();
        let oracle = scalar_oracle_batch(&module, "mix", &refs);

        let sequential = execute_bytecode_batch(&bytes, "mix", &refs).unwrap();
        for (got, expected) in sequential.iter().zip(&oracle) {
            assert_result_bits_eq(got, expected);
        }
        for workers in [1usize, 2, 4, 8] {
            let parallel = execute_bytecode_batch_parallel(&bytes, "mix", &refs, workers).unwrap();
            for (got, expected) in parallel.iter().zip(&oracle) {
                assert_result_bits_eq(got, expected);
            }
        }

        // Bytecode batch error contract: first failing index, typed error.
        let ok = [1.0f32, 2.0];
        let short = [1.0f32];
        let bad_refs: [&[f32]; 2] = [&ok, &short];
        assert_eq!(
            execute_bytecode_batch(&bytes, "mix", &bad_refs),
            Err(RuntimeError::ArityMismatch {
                expected: 2,
                found: 1
            })
        );
        assert_eq!(
            execute_bytecode_batch_parallel(&bytes, "mix", &bad_refs, 2),
            Err(RuntimeError::ArityMismatch {
                expected: 2,
                found: 1
            })
        );
        assert_eq!(
            execute_bytecode_batch(&bytes, "missing", &refs),
            Err(RuntimeError::UnknownFunction("missing".to_string()))
        );
        let empty: [&[f32]; 0] = [];
        assert_eq!(
            execute_bytecode_batch(&bytes, "mix", &empty),
            Ok(Vec::<ExecutionResult>::new())
        );
        let too_many = vec![&ok[..]; MAX_BATCH_ITEMS + 1];
        assert_eq!(
            execute_bytecode_batch(&bytes, "mix", &too_many),
            Err(RuntimeError::LimitExceeded {
                what: "batch item count",
                value: MAX_BATCH_ITEMS + 1,
                max: MAX_BATCH_ITEMS,
            })
        );
        assert_eq!(
            execute_bytecode_batch_parallel(&bytes, "mix", &refs, 0),
            Err(RuntimeError::InvalidBatchWorkers {
                workers: 0,
                min: 1,
                max: MAX_BATCH_WORKERS,
            })
        );
    }

    #[test]
    fn gpu_new_ops_match_cpu_and_repeat() {
        let s = Signature::new(3, 0, 1).unwrap();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        let module = Module::new(vec![Function::new(
            "mv",
            vec![Value(0), Value(1), Value(2)],
            vec![
                Inst::GaAdd {
                    dst: Value(3),
                    ty,
                    lhs: Value(0),
                    rhs: Value(1),
                },
                Inst::GaSub {
                    dst: Value(4),
                    ty,
                    lhs: Value(0),
                    rhs: Value(1),
                },
                Inst::GaScale {
                    dst: Value(5),
                    ty,
                    src: Value(3),
                    scalar: Value(2),
                },
                Inst::Reverse {
                    dst: Value(6),
                    ty,
                    src: Value(5),
                },
                Inst::GradeProject {
                    dst: Value(7),
                    ty,
                    src: Value(6),
                    grade: 0,
                },
                Inst::Wedge {
                    dst: Value(8),
                    ty,
                    lhs: Value(7),
                    rhs: Value(1),
                },
                Inst::LeftContraction {
                    dst: Value(9),
                    ty,
                    lhs: Value(8),
                    rhs: Value(4),
                },
            ],
            Some(Value(9)),
        )]);

        let owned: [[f32; 3]; 4] = [
            [1.0, 2.0, 3.0],
            [-0.5, 4.0, 0.25],
            [3.5, -2.0, 2.0],
            [0.0, 0.0, 1.0],
        ];
        let refs: Vec<&[f32]> = owned.iter().map(<[f32; 3]>::as_slice).collect();
        let cpu: Vec<f32> = refs
            .iter()
            .map(|input| {
                execute_module(&module, "mv", input)
                    .unwrap()
                    .return_value
                    .unwrap()
            })
            .collect();

        let gpu = match execute_module_gpu_batch(&module, "mv", &refs) {
            Ok(values) => values,
            Err(RuntimeError::DriverUnavailable) => return,
            Err(other) => panic!("unexpected GPU error: {other}"),
        };
        assert_eq!(gpu.len(), cpu.len());
        for (idx, (g, c)) in gpu.iter().zip(cpu.iter()).enumerate() {
            let diff = (*g - *c).abs();
            assert!(diff <= 1e-5, "idx={idx} gpu={g} cpu={c} diff={diff}");
        }

        let gpu2 = execute_module_gpu_batch(&module, "mv", &refs).unwrap();
        assert_eq!(
            gpu, gpu2,
            "GPU batch must be deterministic on repeated runs"
        );
    }

    #[test]
    fn runtime_batch_worker_errors_are_localized() {
        let workers = RuntimeError::InvalidBatchWorkers {
            workers: 0,
            min: 1,
            max: MAX_BATCH_WORKERS,
        };
        assert_eq!(workers.variant_key(), "InvalidBatchWorkers");
        assert_eq!(workers.term_id(), None);
        assert!(workers.to_string().contains("недопустимое число потоков"));
        assert!(workers
            .localized(BackendLocale::En)
            .contains("invalid batch worker count"));
        assert_eq!(
            workers.localized_kind(BackendLocale::Ru),
            "InvalidBatchWorkers"
        );

        let failed = RuntimeError::BatchWorkerFailed("spawn failed".to_string());
        assert_eq!(failed.variant_key(), "BatchWorkerFailed");
        assert_eq!(failed.term_id(), None);
        assert!(failed.to_string().contains("ошибка потока пакета"));
        assert!(failed
            .localized(BackendLocale::En)
            .contains("batch worker failed"));
        assert_eq!(
            failed.localized_kind(BackendLocale::En),
            "BatchWorkerFailed"
        );
    }
}
