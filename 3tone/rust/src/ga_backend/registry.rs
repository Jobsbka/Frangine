//! Deterministic GA backend registry, selection and CPU compile-run facade.
//!
//! The registry is the single deterministic source of truth for which backends
//! exist, which ones are actually usable today, and how a user request maps to
//! a concrete backend. It is intentionally honest:
//!
//! - `CpuSimd` is available and emits compact `3TBC` bytecode executed by a
//!   safe CPU interpreter with deterministic batch execution, runtime SIMD lane
//!   kernels (AVX2 8-lane when detected, SSE2/NEON 4-lane, scalar fallback) and
//!   safe scoped-thread parallelism over independent input sets.
//! - `Nvptx` is an emitter only: it deterministically produces PTX 8.0 text
//!   for `sm_80`, but execution requires a GPU driver that is not available.
//!   Selecting it returns a typed [`RegistryError::DriverUnavailable`]; no
//!   fake GPU execution is performed anywhere in this module.
//!
//! Canonical Rust/wire identifiers stay English; user-facing names are taken
//! from the RU/EN alias catalog in `ga_backend_aliases`. Registry-specific
//! capability descriptions are deliberately honest about the CPU interpreter
//! SIMD availability and the absent GPU driver.

use crate::ga_backend::backend::cpu_simd;
use crate::ga_backend::backend::{
    AmdgpuBackend, Backend, BackendError, CpuSimdBackend, NvptxBackend,
};
use crate::ga_backend::ir::Module;
use crate::ga_backend::runtime::{
    execute_bytecode, execute_bytecode_batch, execute_bytecode_batch_parallel,
    execute_module_gpu_batch, ExecutionResult, GaRuntime, GpuRuntime, RuntimeError,
};
use crate::ga_backend_aliases::{label, BackendLocale, TermId};
use crate::platform_cuda::{cuda_driver_version, cuda_probe};
use std::error::Error;
use std::fmt;
use std::fmt::Write as _;
use std::sync::OnceLock;

/// Stable identifier of a registered GA backend.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum BackendId {
    /// Safe CPU backend emitting `3TBC` bytecode (SIMD batch kernels when
    /// available, deterministic scalar fallback otherwise).
    CpuSimd,
    /// Deterministic PTX 8.0 emitter without a GPU execution driver yet.
    Nvptx,
    /// AMDGPU/HSA contract backend (no fake GPU execution; unavailable unless
    /// a real HSA runtime/device is probed in a future build).
    Amdgpu,
}

impl BackendId {
    /// Deterministic catalog order: CPU, then `NVPTX`, then `AMDGPU`.
    pub const ALL: [Self; 3] = [Self::CpuSimd, Self::Nvptx, Self::Amdgpu];

    /// Stable canonical English identifier used by wire formats and the CLI.
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::CpuSimd => "cpu-simd",
            Self::Nvptx => "nvptx",
            Self::Amdgpu => "amdgpu",
        }
    }

    /// Canonical alias term for this backend.
    #[must_use]
    pub const fn term_id(self) -> TermId {
        match self {
            Self::CpuSimd => TermId::CpuSimd,
            Self::Nvptx => TermId::Nvptx,
            Self::Amdgpu => TermId::AmdGpu,
        }
    }

    /// Localized backend label from the RU/EN alias catalog.
    #[must_use]
    pub fn localized_name(self, locale: BackendLocale) -> &'static str {
        label(self.term_id(), locale)
    }

    /// Whether the backend has a working execution path today.
    ///
    /// `CpuSimd` is always available. `Nvptx` is available when the cached
    /// CUDA probe found at least one device (driver and device usable).
    /// `Amdgpu` is unavailable in this build (honest HSA skeleton, no execution).
    #[must_use]
    pub fn is_available(self) -> bool {
        match self {
            Self::CpuSimd => true,
            Self::Nvptx => cached_gpu_status().is_some(),
            Self::Amdgpu => false,
        }
    }
}

/// Cached GPU device/driver details reported by the CUDA probe.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GpuDeviceStatus {
    /// Device name reported for device ordinal 0.
    pub device_name: String,
    /// Compute capability major version.
    pub major: i32,
    /// Compute capability minor version.
    pub minor: i32,
    /// CUDA driver version reported by `cuDriverGetVersion`, when available.
    pub driver_version: Option<i32>,
}

impl GpuDeviceStatus {
    /// Compute capability as `(major, minor)`.
    #[must_use]
    pub const fn compute_capability(&self) -> (i32, i32) {
        (self.major, self.minor)
    }

    /// Standard `sm_XY` label derived from the compute capability.
    #[must_use]
    pub fn sm_label(&self) -> String {
        format!(
            "sm_{}",
            self.major.saturating_mul(10).saturating_add(self.minor)
        )
    }
}

/// Probe CUDA once and cache device 0 name, compute capability and driver version.
///
/// Returns `None` when the driver is unavailable, no device is found, or the
/// driver probe fails; callers then treat the GPU backend as unavailable.
#[must_use]
pub fn gpu_runtime_status() -> Option<GpuDeviceStatus> {
    cached_gpu_status()
}

fn cached_gpu_status() -> Option<GpuDeviceStatus> {
    static CACHE: OnceLock<Option<GpuDeviceStatus>> = OnceLock::new();
    CACHE
        .get_or_init(|| match cuda_probe() {
            Ok(devices) => devices.first().map(|device| GpuDeviceStatus {
                device_name: device.name.clone(),
                major: device.major,
                minor: device.minor,
                driver_version: cuda_driver_version().ok(),
            }),
            Err(_) => None,
        })
        .clone()
}

/// User-facing backend selection request.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum BackendRequest {
    /// Automatically select the first available backend (GPU when available, else CPU).
    #[default]
    Auto,
    /// Explicitly request the CPU backend.
    Cpu,
    /// Explicitly request the `NVPTX` backend.
    Nvptx,
    /// Explicitly request the AMDGPU/HSA backend.
    Amdgpu,
}

/// How a backend can execute modules today.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BackendExecution {
    /// Executes on the CPU via a safe `3TBC` bytecode interpreter (SIMD batch
    /// kernels when available, scalar fallback otherwise).
    CpuScalarBytecode,
    /// Executes PTX kernels on the GPU through the CUDA Driver API.
    GpuCudaKernel,
    /// Artifact emission only: GPU execution needs a driver that is unavailable.
    GpuDriverUnavailable,
}

impl BackendExecution {
    /// Whether the backend can execute modules on the CPU today.
    #[must_use]
    pub const fn executes_on_cpu(self) -> bool {
        matches!(self, Self::CpuScalarBytecode)
    }

    /// Whether the backend can execute modules on a GPU today.
    #[must_use]
    pub const fn executes_on_gpu(self) -> bool {
        matches!(self, Self::GpuCudaKernel)
    }

    /// Whether the backend uses real SIMD vectorization today.
    ///
    /// True for the CPU bytecode backend when the platform exposes a usable
    /// SIMD path (AVX2 8-lane or SSE2/NEON 4-lane); false on scalar-only
    /// targets and for GPU contract backends.
    #[must_use]
    pub fn uses_simd(self) -> bool {
        matches!(self, Self::CpuScalarBytecode) && crate::platform_simd::has_simd()
    }

    /// Whether the backend requires a platform GPU driver to execute.
    #[must_use]
    pub const fn requires_gpu_driver(self) -> bool {
        matches!(self, Self::GpuDriverUnavailable | Self::GpuCudaKernel)
    }
}

/// Honest capability flags for a registered backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BackendCapabilities {
    /// Artifact format emitted by the backend.
    pub code_format: &'static str,
    /// Backend can emit an artifact for a module.
    pub emits_code: bool,
    /// Execution capability today.
    pub execution: BackendExecution,
    /// Backend can execute multiple independent input sets in one call.
    pub supports_batch: bool,
    /// Backend can execute a batch across safe worker threads.
    pub parallel_threads: bool,
}

impl BackendCapabilities {
    /// Whether the backend can execute modules on the CPU today.
    #[must_use]
    pub const fn executes_on_cpu(self) -> bool {
        self.execution.executes_on_cpu()
    }

    /// Whether the backend can execute modules on a GPU today.
    #[must_use]
    pub const fn executes_on_gpu(self) -> bool {
        self.execution.executes_on_gpu()
    }

    /// Whether the backend uses SIMD vectorization today.
    #[must_use]
    pub fn uses_simd(self) -> bool {
        self.execution.uses_simd()
    }

    /// Whether the backend requires a platform GPU driver to execute.
    #[must_use]
    pub const fn requires_gpu_driver(self) -> bool {
        self.execution.requires_gpu_driver()
    }

    /// Whether the backend can execute batched independent input sets.
    #[must_use]
    pub const fn supports_batching(self) -> bool {
        self.supports_batch
    }

    /// Whether the backend can execute a batch on safe worker threads.
    #[must_use]
    pub const fn supports_parallel_threads(self) -> bool {
        self.parallel_threads
    }
}

/// Static descriptor of a registered backend.
#[derive(Clone, Debug, PartialEq)]
pub struct BackendDescriptor {
    /// Stable backend identifier.
    pub id: BackendId,
    /// Stable canonical English name.
    pub canonical_name: &'static str,
    /// Whether the backend is usable today.
    pub available: bool,
    /// Typed reason why the backend is unavailable, if any.
    pub unavailable_reason: Option<RegistryError>,
    /// Honest capability flags of the backend.
    pub capabilities: BackendCapabilities,
    /// GPU device name reported by the CUDA probe when the GPU backend is usable.
    pub gpu_device: Option<String>,
    /// GPU compute capability `(major, minor)` when the GPU backend is usable.
    pub gpu_compute_capability: Option<(i32, i32)>,
    /// CUDA driver version reported when the GPU backend is usable.
    pub gpu_driver_version: Option<i32>,
}

impl BackendDescriptor {
    /// Localized backend name from the RU/EN alias catalog.
    #[must_use]
    pub fn localized_name(&self, locale: BackendLocale) -> &'static str {
        self.id.localized_name(locale)
    }

    /// Localized honest description of what the backend actually does today.
    #[must_use]
    pub fn localized_description(&self, locale: BackendLocale) -> &'static str {
        backend_description(self.id, locale)
    }

    /// Localized typed unavailability reason, when the backend is unavailable.
    #[must_use]
    pub fn localized_unavailable_reason(&self, locale: BackendLocale) -> Option<String> {
        self.unavailable_reason
            .as_ref()
            .map(|reason| reason.localized(locale))
    }
}

/// Typed error produced by backend selection and the registry facade.
#[derive(Clone, Debug, PartialEq)]
pub enum RegistryError {
    /// The selected backend requires a GPU driver/device that is unavailable.
    DriverUnavailable {
        /// The backend that cannot execute without a driver.
        backend: BackendId,
    },
    /// Backend validation, lowering or artifact emission failed.
    Backend(BackendError),
    /// Bytecode decoding or runtime execution failed.
    Runtime(RuntimeError),
}

impl RegistryError {
    /// Stable canonical English variant key.
    #[must_use]
    pub const fn variant_key(&self) -> &'static str {
        match self {
            Self::DriverUnavailable { .. } => "DriverUnavailable",
            Self::Backend(_) => "Backend",
            Self::Runtime(_) => "Runtime",
        }
    }

    /// Canonical alias error term, when one applies.
    #[must_use]
    pub fn term_id(&self) -> Option<TermId> {
        match self {
            Self::DriverUnavailable { .. } => Some(TermId::DriverUnavailable),
            Self::Backend(error) => Some(error.term_id()),
            Self::Runtime(error) => error.term_id(),
        }
    }

    /// Localized error-class label (falls back to the canonical variant key).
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
            (BackendLocale::Ru, Self::DriverUnavailable { backend }) => format!(
                "драйвер/устройство GPU недоступны для бекенда {}",
                backend.canonical_name()
            ),
            (BackendLocale::En, Self::DriverUnavailable { backend }) => format!(
                "GPU driver/device unavailable for backend {}",
                backend.canonical_name()
            ),
            (BackendLocale::Ru, Self::Backend(error)) => {
                format!("ошибка бекенда: {}", error.localized(locale))
            }
            (BackendLocale::En, Self::Backend(error)) => {
                format!("backend error: {}", error.localized(locale))
            }
            (BackendLocale::Ru, Self::Runtime(error)) => {
                format!("ошибка выполнения: {}", error.localized(locale))
            }
            (BackendLocale::En, Self::Runtime(error)) => {
                format!("runtime error: {}", error.localized(locale))
            }
        }
    }
}

impl From<BackendError> for RegistryError {
    fn from(value: BackendError) -> Self {
        Self::Backend(value)
    }
}

impl From<RuntimeError> for RegistryError {
    fn from(value: RuntimeError) -> Self {
        Self::Runtime(value)
    }
}

impl fmt::Display for RegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.localized(BackendLocale::Ru))
    }
}

impl Error for RegistryError {}

/// Result of running a module through a selected backend.
#[derive(Clone, Debug, PartialEq)]
pub enum BackendRunOutput {
    /// The CPU backend compiled to `3TBC` bytecode and executed it.
    Executed {
        /// Backend that executed the module.
        backend: BackendId,
        /// Execution result.
        result: ExecutionResult,
    },
    /// The backend only emitted an artifact; no execution was performed.
    ///
    /// Currently this is used by `Nvptx` (PTX 8.0 text) and never reports a
    /// result or pretends that GPU execution happened.
    ArtifactOnly {
        /// Backend that emitted the artifact.
        backend: BackendId,
        /// Emitted artifact bytes (PTX text for `Nvptx`).
        artifact: Vec<u8>,
    },
}

impl BackendRunOutput {
    /// Backend that produced this output.
    #[must_use]
    pub const fn backend(&self) -> BackendId {
        match self {
            Self::Executed { backend, .. } | Self::ArtifactOnly { backend, .. } => *backend,
        }
    }

    /// Whether the module was actually executed.
    #[must_use]
    pub const fn is_executed(&self) -> bool {
        matches!(self, Self::Executed { .. })
    }

    /// Execution result when the module was executed.
    #[must_use]
    pub fn executed_result(&self) -> Option<&ExecutionResult> {
        match self {
            Self::Executed { result, .. } => Some(result),
            Self::ArtifactOnly { .. } => None,
        }
    }

    /// Emitted artifact bytes when only an artifact was produced.
    #[must_use]
    pub fn artifact(&self) -> Option<&[u8]> {
        match self {
            Self::Executed { .. } => None,
            Self::ArtifactOnly { artifact, .. } => Some(artifact),
        }
    }
}

fn backend_description(id: BackendId, locale: BackendLocale) -> &'static str {
    match (id, locale) {
        (BackendId::CpuSimd, BackendLocale::Ru) => {
            if crate::platform_simd::has_simd() {
                "безопасный байткод 3TBC, интерпретатор CPU с SIMD-ядрами (AVX2 8-lane при поддержке CPU; SSE2/NEON 4-lane) для пакетных операций и потоками std::thread::scope"
            } else {
                "безопасный байткод 3TBC, скалярный интерпретатор CPU с детерминированным батчем и потоками std::thread::scope (SIMD недоступен, scalar fallback)"
            }
        }
        (BackendId::CpuSimd, BackendLocale::En) => {
            if crate::platform_simd::has_simd() {
                "safe 3TBC bytecode, CPU interpreter with SIMD kernels (AVX2 8-lane when supported by the CPU; SSE2/NEON 4-lane) for batch operations and std::thread::scope parallel workers"
            } else {
                "safe 3TBC bytecode, scalar CPU interpreter with deterministic batch and std::thread::scope parallel workers (SIMD unavailable, scalar fallback)"
            }
        }
        (BackendId::Nvptx, BackendLocale::Ru) => {
            "детерминированный эмиттер PTX 8.0 для sm_80; CUDA-ядро исполняется на GPU через platform_cuda при наличии драйвера и устройства, иначе typed DriverUnavailable"
        }
        (BackendId::Nvptx, BackendLocale::En) => {
            "deterministic PTX 8.0 emitter for sm_80; CUDA kernels execute on the GPU via platform_cuda when a driver/device is available, otherwise typed DriverUnavailable"
        }
        (BackendId::Amdgpu, BackendLocale::Ru) => {
            "контракт AMDGPU/HSA (ROCm/kfd): безопасный каркас platform_hsa, без AMD ISA codegen и без GPU-исполнения; на этой машине/платформе недоступен (typed DriverUnavailable)"
        }
        (BackendId::Amdgpu, BackendLocale::En) => {
            "AMDGPU/HSA contract (ROCm/kfd): safe platform_hsa skeleton, no AMD ISA codegen and no GPU execution; unavailable on this machine/platform (typed DriverUnavailable)"
        }
    }
}

/// Return the deterministic backend catalog in canonical order.
///
/// Order is always `CpuSimd`, then `Nvptx`, then `Amdgpu`. `Nvptx` is reported
/// available only when the cached CUDA probe found a usable device; its
/// descriptor carries the device name, compute capability and driver version.
/// `Amdgpu` is an honest HSA/AMDGPU skeleton and is reported unavailable on
/// this build/machine (typed `DriverUnavailable`, no fake execution).
#[must_use]
pub fn backend_catalog() -> Vec<BackendDescriptor> {
    let gpu = cached_gpu_status();
    let gpu_available = gpu.is_some();
    let (execution, batch, device, capability, driver) = match &gpu {
        Some(info) => (
            BackendExecution::GpuCudaKernel,
            true,
            Some(info.device_name.clone()),
            Some(info.compute_capability()),
            info.driver_version,
        ),
        None => (
            BackendExecution::GpuDriverUnavailable,
            false,
            None,
            None,
            None,
        ),
    };
    let unavailable_reason = if gpu_available {
        None
    } else {
        Some(RegistryError::DriverUnavailable {
            backend: BackendId::Nvptx,
        })
    };
    vec![
        BackendDescriptor {
            id: BackendId::CpuSimd,
            canonical_name: BackendId::CpuSimd.canonical_name(),
            available: true,
            unavailable_reason: None,
            capabilities: BackendCapabilities {
                code_format: "3TBC",
                emits_code: true,
                execution: BackendExecution::CpuScalarBytecode,
                supports_batch: true,
                parallel_threads: true,
            },
            gpu_device: None,
            gpu_compute_capability: None,
            gpu_driver_version: None,
        },
        BackendDescriptor {
            id: BackendId::Nvptx,
            canonical_name: BackendId::Nvptx.canonical_name(),
            available: gpu_available,
            unavailable_reason,
            capabilities: BackendCapabilities {
                code_format: "PTX 8.0",
                emits_code: true,
                execution,
                supports_batch: batch,
                parallel_threads: false,
            },
            gpu_device: device,
            gpu_compute_capability: capability,
            gpu_driver_version: driver,
        },
        BackendDescriptor {
            id: BackendId::Amdgpu,
            canonical_name: BackendId::Amdgpu.canonical_name(),
            available: false,
            unavailable_reason: Some(RegistryError::DriverUnavailable {
                backend: BackendId::Amdgpu,
            }),
            capabilities: BackendCapabilities {
                code_format: "AMDGCN/HSACO (planned)",
                emits_code: false,
                execution: BackendExecution::GpuDriverUnavailable,
                supports_batch: false,
                parallel_threads: false,
            },
            gpu_device: None,
            gpu_compute_capability: None,
            gpu_driver_version: None,
        },
    ]
}

/// Select a backend request assuming the supplied CUDA GPU availability flag.
///
/// Pure deterministic helper used by [`select_backend`] and by fallback tests:
/// - `Auto` selects `Nvptx` when `gpu_available`, otherwise falls back to
///   `CpuSimd` (AMDGPU is never auto-selected by this CUDA-oriented helper);
/// - `Cpu` always selects `CpuSimd`;
/// - `Nvptx` returns typed [`RegistryError::DriverUnavailable`] when
///   `gpu_available` is false;
/// - `Amdgpu` returns typed [`RegistryError::DriverUnavailable`] because this
///   helper has no AMDGPU/HSA availability signal (no fake selection).
pub fn select_backend_with_availability(
    request: BackendRequest,
    gpu_available: bool,
) -> Result<Box<dyn Backend>, RegistryError> {
    let selected = match request {
        BackendRequest::Auto => {
            if gpu_available {
                BackendId::Nvptx
            } else {
                BackendId::CpuSimd
            }
        }
        BackendRequest::Cpu => BackendId::CpuSimd,
        BackendRequest::Nvptx => {
            if gpu_available {
                BackendId::Nvptx
            } else {
                return Err(RegistryError::DriverUnavailable {
                    backend: BackendId::Nvptx,
                });
            }
        }
        BackendRequest::Amdgpu => {
            return Err(RegistryError::DriverUnavailable {
                backend: BackendId::Amdgpu,
            });
        }
    };
    match selected {
        BackendId::CpuSimd => Ok(Box::new(CpuSimdBackend)),
        BackendId::Nvptx => Ok(Box::new(NvptxBackend)),
        BackendId::Amdgpu => Ok(Box::new(AmdgpuBackend)),
    }
}

/// Select a backend for the given request.
///
/// `Auto` prefers the CUDA GPU backend (`Nvptx`) when a CUDA device is available
/// and falls back to `CpuSimd` otherwise. `Amdgpu` is never auto-selected.
/// `Cpu` selects `CpuSimdBackend`. `Nvptx` returns a typed
/// [`RegistryError::DriverUnavailable`] when no CUDA driver/device is usable.
/// `Amdgpu` returns a typed [`RegistryError::DriverUnavailable`] on this
/// build/machine (honest HSA skeleton, no fake execution).
///
/// This function never panics and never silently substitutes a fake GPU path.
pub fn select_backend(request: BackendRequest) -> Result<Box<dyn Backend>, RegistryError> {
    select_backend_with_availability(request, cached_gpu_status().is_some())
}

/// Compile a module through the CPU path into `3TBC` bytecode.
///
/// Pipeline: module validation and GA lowering (inside the CPU emitter) ->
/// `CpuSimdBackend::emit` -> compact `3TBC` bytecode. The emitted header is
/// checked defensively so callers always receive bytecode with the expected
/// magic.
pub fn compile_cpu_bytecode(module: &Module) -> Result<Vec<u8>, RegistryError> {
    let backend = CpuSimdBackend;
    let bytes = backend.emit(module).map_err(RegistryError::Backend)?;
    if !bytes.starts_with(&cpu_simd::MAGIC) {
        return Err(RegistryError::Runtime(RuntimeError::InvalidBytecode(
            "CPU backend emitted bytecode without 3TBC magic".to_string(),
        )));
    }
    Ok(bytes)
}

/// Compile a module to CPU bytecode and execute it on the safe CPU runtime.
///
/// Pipeline: lowering -> `CpuSimdBackend::emit` (`3TBC` bytes) -> decode and
/// execute via [`execute_bytecode`]. Because the bytecode is produced by
/// lowering the same IR, results match [`execute_module`] (the direct IR
/// executor) for valid modules; this is verified by tests.
///
/// Error mapping is typed:
/// - IR validation / lowering / emission failures -> [`RegistryError::Backend`];
/// - decode, entry lookup, input arity, non-finite inputs and runtime guards
///   -> [`RegistryError::Runtime`].
///
/// [`execute_module`]: crate::ga_backend::runtime::execute_module
pub fn compile_and_run_cpu(
    module: &Module,
    entry: &str,
    inputs: &[f32],
) -> Result<ExecutionResult, RegistryError> {
    let bytes = compile_cpu_bytecode(module)?;
    execute_bytecode(&bytes, entry, inputs).map_err(RegistryError::Runtime)
}

/// Compile a module once to `3TBC` bytecode and execute a deterministic batch.
///
/// Pipeline: validation/lowering and `CpuSimdBackend::emit` happen once ->
/// the emitted bytes are decoded once -> all independent input sets are
/// executed against the decoded function. Results are bit-identical to
/// [`execute_module`](crate::ga_backend::runtime::execute_module) per item and
/// follow the batch contract of [`execute_bytecode_batch`]:
/// ordered results, empty batch `Ok(vec![])` for a valid module/entry,
/// `MAX_BATCH_ITEMS` enforced, and the typed error of the lowest failing
/// index returned.
///
/// Error mapping:
/// - compile/validation/lowering/emission -> [`RegistryError::Backend`];
/// - batch limit, decode, entry lookup, input and runtime guards ->
///   [`RegistryError::Runtime`].
pub fn compile_and_run_cpu_batch(
    module: &Module,
    entry: &str,
    inputs_batch: &[&[f32]],
) -> Result<Vec<ExecutionResult>, RegistryError> {
    let bytes = compile_cpu_bytecode(module)?;
    execute_bytecode_batch(&bytes, entry, inputs_batch).map_err(RegistryError::Runtime)
}

/// Compile once and execute a batch using safe scoped worker threads.
///
/// Identical to [`compile_and_run_cpu_batch`] plus the worker contract of
/// [`execute_bytecode_batch_parallel`]:
/// `workers` must be in `1..=64` (typed
/// [`RuntimeError::InvalidBatchWorkers`] otherwise, never clamped), small or
/// single-worker batches run without spawning threads, and results/errors are
/// deterministic and bit-identical to sequential execution.
pub fn compile_and_run_cpu_batch_parallel(
    module: &Module,
    entry: &str,
    inputs_batch: &[&[f32]],
    workers: usize,
) -> Result<Vec<ExecutionResult>, RegistryError> {
    let bytes = compile_cpu_bytecode(module)?;
    execute_bytecode_batch_parallel(&bytes, entry, inputs_batch, workers)
        .map_err(RegistryError::Runtime)
}

fn map_gpu_registry_error(error: RuntimeError) -> RegistryError {
    match error {
        RuntimeError::DriverUnavailable => RegistryError::DriverUnavailable {
            backend: BackendId::Nvptx,
        },
        other => RegistryError::Runtime(other),
    }
}

/// Compile the module once and execute a batch on the GPU through `Nvptx`.
///
/// Pipeline: validation/lowering once -> PTX emission once -> CUDA module load
/// and one batched kernel launch (`p_in`/`p_out`/`p_slots`, grid
/// `ceil(n/256)`, block `256`). Returns one `f32` per input item in order.
/// Runtime errors are mapped to [`RegistryError::Runtime`], except a missing
/// driver/device which maps to typed
/// [`RegistryError::DriverUnavailable`] for `Nvptx`.
pub fn compile_and_run_gpu_batch(
    module: &Module,
    entry: &str,
    inputs_batch: &[&[f32]],
) -> Result<Vec<f32>, RegistryError> {
    execute_module_gpu_batch(module, entry, inputs_batch).map_err(map_gpu_registry_error)
}

/// Run a module with a concrete backend id.
///
/// - `CpuSimd`: compiles to `3TBC` bytecode and executes it, returning
///   [`BackendRunOutput::Executed`].
/// - `Nvptx`: when a CUDA device is available, executes the module on the GPU
///   through the CUDA Driver API and returns [`BackendRunOutput::Executed`];
///   without a driver/device returns typed
///   [`RegistryError::DriverUnavailable`].
/// - `Amdgpu`: returns typed [`RegistryError::DriverUnavailable`] (honest HSA
///   skeleton; no fake GPU execution).
pub fn run_with_backend(
    backend: BackendId,
    module: &Module,
    entry: &str,
    inputs: &[f32],
) -> Result<BackendRunOutput, RegistryError> {
    match backend {
        BackendId::CpuSimd => {
            let result = compile_and_run_cpu(module, entry, inputs)?;
            Ok(BackendRunOutput::Executed { backend, result })
        }
        BackendId::Nvptx => {
            if cached_gpu_status().is_none() {
                return Err(RegistryError::DriverUnavailable {
                    backend: BackendId::Nvptx,
                });
            }
            let result = GpuRuntime
                .execute(module, entry, inputs)
                .map_err(map_gpu_registry_error)?;
            Ok(BackendRunOutput::Executed { backend, result })
        }
        BackendId::Amdgpu => Err(RegistryError::DriverUnavailable {
            backend: BackendId::Amdgpu,
        }),
    }
}

/// Deterministic localized status summary of the backend registry.
///
/// The output lists every catalog entry in canonical order with its localized
/// name, availability, honest description and (when unavailable) localized
/// typed reason. Useful for CLI help, UI and documentation without exposing
/// internal state.
#[must_use]
pub fn backend_status_summary(locale: BackendLocale) -> String {
    let mut out = String::new();
    match locale {
        BackendLocale::Ru => out.push_str("Реестр бекендов GA (ru):\n"),
        BackendLocale::En => out.push_str("GA backend registry (en):\n"),
    }
    for descriptor in backend_catalog() {
        let status = match (locale, descriptor.available) {
            (BackendLocale::Ru, true) => "доступен",
            (BackendLocale::Ru, false) => "недоступен",
            (BackendLocale::En, true) => "available",
            (BackendLocale::En, false) => "unavailable",
        };
        out.push_str("- ");
        out.push_str(descriptor.canonical_name);
        out.push_str(" (");
        out.push_str(descriptor.localized_name(locale));
        out.push_str("): ");
        out.push_str(status);
        out.push_str("; ");
        out.push_str(descriptor.localized_description(locale));
        let capabilities = descriptor.capabilities;
        match locale {
            BackendLocale::Ru => {
                out.push_str("; батч: ");
                out.push_str(if capabilities.supports_batch {
                    "да"
                } else {
                    "нет"
                });
                out.push_str(", потоки: ");
                out.push_str(if capabilities.parallel_threads {
                    "да"
                } else {
                    "нет"
                });
                out.push_str(", SIMD: ");
                out.push_str(if capabilities.uses_simd() {
                    "да"
                } else {
                    "нет"
                });
            }
            BackendLocale::En => {
                out.push_str("; batch: ");
                out.push_str(if capabilities.supports_batch {
                    "yes"
                } else {
                    "no"
                });
                out.push_str(", threads: ");
                out.push_str(if capabilities.parallel_threads {
                    "yes"
                } else {
                    "no"
                });
                out.push_str(", SIMD: ");
                out.push_str(if capabilities.uses_simd() {
                    "yes"
                } else {
                    "no"
                });
            }
        }
        if let Some(reason) = &descriptor.unavailable_reason {
            out.push_str("; ");
            match locale {
                BackendLocale::Ru => out.push_str("причина: "),
                BackendLocale::En => out.push_str("reason: "),
            }
            out.push_str(&reason.localized(locale));
        }
        if let Some(device) = &descriptor.gpu_device {
            out.push_str("; GPU: ");
            out.push_str(device);
            if let Some((major, minor)) = descriptor.gpu_compute_capability {
                let sm = major.saturating_mul(10).saturating_add(minor);
                let _ = write!(out, " (sm_{sm})");
            }
            match (locale, descriptor.gpu_driver_version) {
                (BackendLocale::Ru, Some(version)) => {
                    let _ = write!(out, ", драйвер CUDA {version}");
                }
                (BackendLocale::En, Some(version)) => {
                    let _ = write!(out, ", CUDA driver {version}");
                }
                (BackendLocale::Ru, None) => {
                    out.push_str(", версия драйвера CUDA неизвестна");
                }
                (BackendLocale::En, None) => {
                    out.push_str(", CUDA driver version unknown");
                }
            }
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{
        backend_catalog, backend_status_summary, compile_and_run_cpu, compile_and_run_cpu_batch,
        compile_and_run_cpu_batch_parallel, compile_and_run_gpu_batch, compile_cpu_bytecode,
        gpu_runtime_status, run_with_backend, select_backend, select_backend_with_availability,
        BackendExecution, BackendId, BackendRequest, BackendRunOutput, RegistryError,
    };
    use crate::ga_backend::backend::{Backend, BackendError, NvptxBackend};
    use crate::ga_backend::ir::{BladeMask, Function, GaType, Inst, Module, Signature, Value};
    use crate::ga_backend::runtime::{
        execute_bytecode, execute_module, execute_module_batch, RuntimeError, MAX_BATCH_ITEMS,
        MAX_BATCH_WORKERS,
    };
    use crate::ga_backend_aliases::{BackendLocale, TermId};

    fn gpu_skip() -> bool {
        match crate::platform_cuda::cuda_probe() {
            Ok(devices) => devices.is_empty(),
            Err(crate::platform_cuda::CudaError::NotAvailable(_)) => true,
            Err(_) => false,
        }
    }

    fn ga_scalar_fixture() -> Module {
        let sig = Signature::new(3, 0, 1).expect("valid PGA3D signature");
        let ty = GaType {
            sig,
            mask: BladeMask::full(sig.dimension()).expect("valid blade mask"),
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

    fn scalar_fixture() -> Module {
        let f = Function::new(
            "scale",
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
                Inst::FAdd {
                    dst: Value(3),
                    lhs: Value(2),
                    rhs: Value(1),
                },
            ],
            Some(Value(3)),
        );
        Module::new(vec![f])
    }

    fn lowering_failure_fixture() -> Module {
        let sig1 = Signature::new(1, 0, 0).expect("valid Cl(1,0,0)");
        let ty1 = GaType {
            sig: sig1,
            mask: BladeMask::full(sig1.dimension()).expect("valid mask"),
        };
        let sig3 = Signature::new(3, 0, 0).expect("valid Cl(3,0,0)");
        let ty3 = GaType {
            sig: sig3,
            mask: BladeMask::full(sig3.dimension()).expect("valid mask"),
        };
        let f = Function::new(
            "bad",
            vec![Value(0)],
            vec![
                Inst::GeomMul {
                    dst: Value(1),
                    ty: ty1,
                    lhs: Value(0),
                    rhs: Value(0),
                },
                Inst::GeomMul {
                    dst: Value(2),
                    ty: ty3,
                    lhs: Value(1),
                    rhs: Value(1),
                },
            ],
            Some(Value(2)),
        );
        Module::new(vec![f])
    }

    fn invalid_module_fixture() -> Module {
        let f = Function::new(
            "broken",
            vec![],
            vec![Inst::FAdd {
                dst: Value(1),
                lhs: Value(2),
                rhs: Value(3),
            }],
            Some(Value(1)),
        );
        Module::new(vec![f])
    }

    #[test]
    fn catalog_order_localization_and_honest_cpu_capabilities() {
        assert_eq!(
            BackendId::ALL,
            [BackendId::CpuSimd, BackendId::Nvptx, BackendId::Amdgpu]
        );
        let catalog = backend_catalog();
        assert_eq!(catalog.len(), 3);
        assert_eq!(catalog[0].id, BackendId::CpuSimd);
        assert_eq!(catalog[1].id, BackendId::Nvptx);
        assert_eq!(catalog[2].id, BackendId::Amdgpu);
        assert_eq!(catalog[0].canonical_name, "cpu-simd");
        assert_eq!(catalog[1].canonical_name, "nvptx");
        assert_eq!(catalog[2].canonical_name, "amdgpu");

        let cpu = &catalog[0];
        assert!(cpu.available);
        assert!(cpu.id.is_available());
        assert_eq!(cpu.id.term_id(), TermId::CpuSimd);
        assert_eq!(cpu.unavailable_reason, None);
        assert_eq!(cpu.localized_unavailable_reason(BackendLocale::Ru), None);
        assert!(cpu.capabilities.emits_code);
        assert_eq!(
            cpu.capabilities.execution,
            BackendExecution::CpuScalarBytecode
        );
        assert!(cpu.capabilities.executes_on_cpu());
        assert!(!cpu.capabilities.executes_on_gpu());
        let expected_simd = crate::platform_simd::has_simd();
        assert_eq!(cpu.capabilities.uses_simd(), expected_simd);
        assert!(!cpu.capabilities.requires_gpu_driver());
        assert!(cpu.capabilities.supports_batch);
        assert!(cpu.capabilities.parallel_threads);
        assert!(cpu.capabilities.supports_batching());
        assert!(cpu.capabilities.supports_parallel_threads());
        assert_eq!(cpu.capabilities.code_format, "3TBC");
        assert_eq!(cpu.localized_name(BackendLocale::Ru), "ЦПУ");
        assert_eq!(cpu.localized_name(BackendLocale::En), "CPU-SIMD");
        let cpu_ru = cpu.localized_description(BackendLocale::Ru);
        assert!(cpu_ru.contains("3TBC"));
        assert!(cpu_ru.contains("std::thread::scope"));
        let cpu_en = cpu.localized_description(BackendLocale::En);
        assert!(cpu_en.contains("3TBC"));
        assert!(cpu_en.contains("std::thread::scope"));
        if expected_simd {
            assert!(cpu_ru.contains("SIMD"));
            assert!(cpu_en.contains("SIMD"));
            assert!(cpu_ru.contains("4-lane") && cpu_ru.contains("8-lane"));
            assert!(cpu_en.contains("4-lane") && cpu_en.contains("8-lane"));
            assert_eq!(
                crate::platform_simd::has_avx2_8lane(),
                crate::platform_simd::has_avx2()
            );
        } else {
            assert!(
                cpu_ru.contains("SIMD недоступен") || cpu_ru.to_lowercase().contains("fallback")
            );
            assert!(cpu_en.contains("SIMD unavailable") || cpu_en.contains("scalar fallback"));
        }
    }

    #[test]
    fn catalog_nvptx_descriptor_reflects_gpu_availability() {
        let catalog = backend_catalog();
        let nv = &catalog[1];
        assert_eq!(nv.id, BackendId::Nvptx);
        assert_eq!(nv.canonical_name, "nvptx");
        let gpu_available = gpu_runtime_status().is_some();
        assert_eq!(gpu_available, !gpu_skip());
        assert_eq!(nv.available, gpu_available);
        assert_eq!(nv.id.is_available(), gpu_available);
        assert_eq!(nv.id.term_id(), TermId::Nvptx);
        if gpu_available {
            assert_eq!(nv.unavailable_reason, None);
            assert_eq!(nv.capabilities.execution, BackendExecution::GpuCudaKernel);
            assert!(nv.capabilities.executes_on_gpu());
            assert!(nv.capabilities.supports_batch);
            assert!(nv.capabilities.supports_batching());
            assert!(nv.gpu_device.is_some());
            assert!(nv.gpu_compute_capability.is_some());
            assert!(nv.gpu_driver_version.is_some());
            let status = gpu_runtime_status().expect("GPU status");
            assert_eq!(nv.gpu_device.as_deref(), Some(status.device_name.as_str()));
            assert_eq!(nv.gpu_compute_capability, Some(status.compute_capability()));
            assert!(status.sm_label().starts_with("sm_"));
        } else {
            assert_eq!(
                nv.unavailable_reason,
                Some(RegistryError::DriverUnavailable {
                    backend: BackendId::Nvptx
                })
            );
            assert_eq!(
                nv.capabilities.execution,
                BackendExecution::GpuDriverUnavailable
            );
            assert!(!nv.capabilities.executes_on_gpu());
            assert!(!nv.capabilities.supports_batch);
            assert!(!nv.capabilities.supports_batching());
            assert!(nv.gpu_device.is_none());
            assert!(nv.gpu_compute_capability.is_none());
            assert!(nv.gpu_driver_version.is_none());
        }
        assert!(nv.capabilities.emits_code);
        assert!(!nv.capabilities.executes_on_cpu());
        assert!(!nv.capabilities.uses_simd());
        assert!(nv.capabilities.requires_gpu_driver());
        assert!(!nv.capabilities.parallel_threads);
        assert!(!nv.capabilities.supports_parallel_threads());
        assert_eq!(nv.capabilities.code_format, "PTX 8.0");
        assert_eq!(nv.localized_name(BackendLocale::Ru), "ПТХ");
        assert_eq!(nv.localized_name(BackendLocale::En), "NVPTX");
        let nv_ru = nv.localized_description(BackendLocale::Ru);
        assert!(nv_ru.contains("PTX 8.0"));
        assert!(nv_ru.contains("sm_80"));
        assert!(nv_ru.contains("драйвер"));
        let nv_en = nv.localized_description(BackendLocale::En);
        assert!(nv_en.contains("PTX 8.0"));
        assert!(nv_en.contains("driver"));
        if gpu_available {
            assert_eq!(nv.localized_unavailable_reason(BackendLocale::Ru), None);
            assert_eq!(nv.localized_unavailable_reason(BackendLocale::En), None);
        } else {
            let reason_ru = nv
                .localized_unavailable_reason(BackendLocale::Ru)
                .expect("typed reason");
            let reason_en = nv
                .localized_unavailable_reason(BackendLocale::En)
                .expect("typed reason");
            assert!(reason_ru.contains("драйвер"));
            assert!(reason_en.contains("driver"));
        }
    }

    #[test]
    fn catalog_and_status_summary_are_deterministic() {
        let first = backend_catalog();
        let second = backend_catalog();
        assert_eq!(first, second);

        let ru = backend_status_summary(BackendLocale::Ru);
        let ru_again = backend_status_summary(BackendLocale::Ru);
        assert_eq!(ru, ru_again);
        assert!(ru.contains("cpu-simd"));
        assert!(ru.contains("nvptx"));
        assert!(ru.contains("ЦПУ"));
        assert!(ru.contains("ПТХ"));
        assert!(ru.contains("доступен"));
        assert!(ru.contains("драйвер"));
        assert!(ru.contains("батч: да"));
        assert!(ru.contains("потоки: да"));
        assert!(ru.contains("SIMD: нет"));
        if gpu_skip() {
            assert!(ru.contains("недоступен"));
        } else {
            let status = gpu_runtime_status().expect("GPU status");
            assert!(ru.contains(&status.device_name));
            assert!(ru.contains(&status.sm_label()));
            assert!(ru.contains("драйвер CUDA"));
        }
        let ru_cpu = ru.find("cpu-simd").expect("cpu entry");
        let ru_nv = ru.find("nvptx").expect("nvptx entry");
        assert!(ru_cpu < ru_nv);

        let en = backend_status_summary(BackendLocale::En);
        let en_again = backend_status_summary(BackendLocale::En);
        assert_eq!(en, en_again);
        assert!(en.contains("CPU-SIMD"));
        assert!(en.contains("NVPTX"));
        assert!(en.contains("available"));
        assert!(en.contains("driver"));
        assert!(en.contains("batch: yes"));
        assert!(en.contains("threads: yes"));
        assert!(en.contains("SIMD: no"));
        if gpu_skip() {
            assert!(en.contains("unavailable"));
        } else {
            let status = gpu_runtime_status().expect("GPU status");
            assert!(en.contains(&status.device_name));
            assert!(en.contains(&status.sm_label()));
            assert!(en.contains("CUDA driver"));
        }
        let en_cpu = en.find("cpu-simd").expect("cpu entry");
        let en_nv = en.find("nvptx").expect("nvptx entry");
        assert!(en_cpu < en_nv);
    }

    #[test]
    fn gpu_status_reports_rtx_3060_when_available() {
        if gpu_skip() {
            return;
        }
        let status = gpu_runtime_status().expect("RTX 3060 status");
        assert!(
            status.device_name.contains("RTX 3060"),
            "expected RTX 3060, got {}",
            status.device_name
        );
        assert!(status.major >= 6);
        assert!(status.driver_version.is_some());
        let ru = backend_status_summary(BackendLocale::Ru);
        let en = backend_status_summary(BackendLocale::En);
        assert!(ru.contains("RTX 3060"));
        assert!(en.contains("RTX 3060"));
        assert!(ru.contains(&status.sm_label()));
        assert!(en.contains(&status.sm_label()));
    }

    #[test]
    fn selection_auto_prefers_gpu_when_available_and_cpu_otherwise() {
        assert_eq!(BackendRequest::default(), BackendRequest::Auto);
        let auto = select_backend(BackendRequest::Auto).expect("auto selection");
        if gpu_skip() {
            assert_eq!(auto.name(), "cpu-simd");
            assert_eq!(auto.term_id(), Some(TermId::CpuSimd));
            assert_eq!(auto.localized_name(BackendLocale::Ru), "ЦПУ");
            assert_eq!(auto.localized_name(BackendLocale::En), "CPU-SIMD");
        } else {
            assert_eq!(auto.name(), "nvptx");
            assert_eq!(auto.term_id(), Some(TermId::Nvptx));
            assert_eq!(auto.localized_name(BackendLocale::Ru), "ПТХ");
            assert_eq!(auto.localized_name(BackendLocale::En), "NVPTX");
        }

        let cpu = select_backend(BackendRequest::Cpu).expect("explicit CPU");
        assert_eq!(cpu.name(), "cpu-simd");
        assert_eq!(cpu.term_id(), Some(TermId::CpuSimd));

        // Pure selection logic verifies CPU fallback without a GPU too.
        let fallback = select_backend_with_availability(BackendRequest::Auto, false)
            .expect("Auto falls back to CPU");
        assert_eq!(fallback.name(), "cpu-simd");
        let gpu = select_backend_with_availability(BackendRequest::Auto, true)
            .expect("Auto prefers GPU when available");
        assert_eq!(gpu.name(), "nvptx");
        let explicit_cpu = select_backend_with_availability(BackendRequest::Cpu, true)
            .expect("explicit CPU always works");
        assert_eq!(explicit_cpu.name(), "cpu-simd");
    }

    #[test]
    fn selection_nvptx_respects_gpu_availability_and_localizes_refusal() {
        let Err(refused) = select_backend_with_availability(BackendRequest::Nvptx, false) else {
            panic!("Nvptx must be refused without a GPU")
        };
        assert_eq!(
            refused,
            RegistryError::DriverUnavailable {
                backend: BackendId::Nvptx
            }
        );
        assert_eq!(refused.variant_key(), "DriverUnavailable");
        assert_eq!(refused.term_id(), Some(TermId::DriverUnavailable));
        assert_eq!(
            refused.localized_kind(BackendLocale::Ru),
            "ДрайверНедоступен"
        );
        assert_eq!(
            refused.localized_kind(BackendLocale::En),
            "DriverUnavailable"
        );
        assert!(refused.to_string().contains("драйвер"));
        assert!(refused.localized(BackendLocale::En).contains("driver"));
        assert!(refused.localized(BackendLocale::En).contains("nvptx"));

        let available = select_backend(BackendRequest::Nvptx);
        if gpu_skip() {
            assert_eq!(
                available.err(),
                Some(RegistryError::DriverUnavailable {
                    backend: BackendId::Nvptx
                })
            );
        } else {
            let selected = available.expect("NVPTX selected with real GPU");
            assert_eq!(selected.name(), "nvptx");
            assert_eq!(selected.term_id(), Some(TermId::Nvptx));
            assert_eq!(selected.localized_name(BackendLocale::Ru), "ПТХ");
            assert_eq!(selected.localized_name(BackendLocale::En), "NVPTX");
            let ptx = selected
                .emit(&ga_scalar_fixture())
                .expect("selected NVPTX backend emits PTX");
            assert!(ptx.starts_with(b".version 8.0"));
        }
        let forced =
            select_backend_with_availability(BackendRequest::Nvptx, true).expect("forced GPU");
        assert_eq!(forced.name(), "nvptx");
    }

    #[test]
    fn registry_error_localizes_backend_and_runtime_errors() {
        let backend = RegistryError::Backend(BackendError::LoweringFailed("boom".to_string()));
        assert_eq!(backend.variant_key(), "Backend");
        assert_eq!(backend.term_id(), Some(TermId::LoweringFailed));
        assert!(backend.localized(BackendLocale::Ru).contains("понижения"));
        assert!(backend
            .localized(BackendLocale::En)
            .contains("lowering failed"));
        assert_eq!(
            backend.localized_kind(BackendLocale::Ru),
            "ОшибкаЛоуверинга"
        );
        assert_eq!(backend.localized_kind(BackendLocale::En), "LoweringFailed");

        let runtime = RegistryError::Runtime(RuntimeError::DivisionByZero);
        assert_eq!(runtime.variant_key(), "Runtime");
        assert_eq!(runtime.term_id(), None);
        assert_eq!(runtime.localized_kind(BackendLocale::Ru), "Runtime");
        assert!(runtime.to_string().contains("деление на ноль"));
        assert!(runtime
            .localized(BackendLocale::En)
            .contains("division by zero"));
        assert_eq!(
            RegistryError::from(RuntimeError::ArityMismatch {
                expected: 2,
                found: 1
            }),
            RegistryError::Runtime(RuntimeError::ArityMismatch {
                expected: 2,
                found: 1
            })
        );
        assert_eq!(
            RegistryError::from(BackendError::EmitFailed("x".to_string())),
            RegistryError::Backend(BackendError::EmitFailed("x".to_string()))
        );
    }

    #[test]
    fn compile_and_run_cpu_matches_execute_module_oracle() {
        let module = ga_scalar_fixture();
        let result = compile_and_run_cpu(&module, "mix", &[3.0, 4.0]).expect("CPU execution");
        let oracle = execute_module(&module, "mix", &[3.0, 4.0]).expect("IR oracle");
        assert_eq!(result, oracle);
        assert_eq!(result.return_value, Some(14.5));

        let bytes = compile_cpu_bytecode(&module).expect("CPU bytecode");
        assert_eq!(&bytes[..4], b"3TBC");
        let from_bytes = execute_bytecode(&bytes, "mix", &[3.0, 4.0]).expect("decoded execution");
        assert_eq!(from_bytes, oracle);
        assert_eq!(
            from_bytes.return_value.map(f32::to_bits),
            oracle.return_value.map(f32::to_bits)
        );
    }

    #[test]
    fn compile_outputs_are_deterministic() {
        let module = ga_scalar_fixture();
        let bytes_a = compile_cpu_bytecode(&module).expect("CPU bytecode");
        let bytes_b = compile_cpu_bytecode(&module).expect("CPU bytecode");
        assert_eq!(bytes_a, bytes_b);
        let run_a = compile_and_run_cpu(&module, "mix", &[3.0, 4.0]).expect("CPU run");
        let run_b = compile_and_run_cpu(&module, "mix", &[3.0, 4.0]).expect("CPU run");
        assert_eq!(run_a, run_b);
        assert_eq!(
            run_a.return_value.map(f32::to_bits),
            run_b.return_value.map(f32::to_bits)
        );
    }

    #[test]
    fn compile_and_run_cpu_rejects_entry_and_input_errors() {
        let module = ga_scalar_fixture();
        let unknown = compile_and_run_cpu(&module, "missing", &[1.0, 2.0])
            .expect_err("unknown entry must fail");
        assert_eq!(
            unknown,
            RegistryError::Runtime(RuntimeError::UnknownFunction("missing".to_string()))
        );

        let arity = compile_and_run_cpu(&module, "mix", &[1.0]).expect_err("arity mismatch");
        assert_eq!(
            arity,
            RegistryError::Runtime(RuntimeError::ArityMismatch {
                expected: 2,
                found: 1
            })
        );

        let nan = compile_and_run_cpu(&module, "mix", &[f32::NAN, 1.0]).expect_err("NaN input");
        assert!(matches!(
            nan,
            RegistryError::Runtime(RuntimeError::NonFinite(value)) if value.is_nan()
        ));

        let inf =
            compile_and_run_cpu(&module, "mix", &[1.0, f32::INFINITY]).expect_err("infinite input");
        assert!(matches!(
            inf,
            RegistryError::Runtime(RuntimeError::NonFinite(value)) if value.is_infinite()
        ));
    }

    #[test]
    fn compile_and_run_cpu_surfaces_typed_lowering_and_validation_errors() {
        let lowering = compile_and_run_cpu(&lowering_failure_fixture(), "bad", &[2.0])
            .expect_err("dimension mismatch must fail");
        match lowering {
            RegistryError::Backend(
                BackendError::LoweringFailed(message) | BackendError::EmitFailed(message),
            ) => {
                assert!(!message.is_empty());
            }
            other => panic!("expected typed lowering/validation failure, got {other:?}"),
        }

        let invalid = compile_cpu_bytecode(&invalid_module_fixture())
            .expect_err("invalid module must fail validation");
        match invalid {
            RegistryError::Backend(BackendError::EmitFailed(message)) => {
                assert!(!message.is_empty());
            }
            other => panic!("expected typed emit failure, got {other:?}"),
        }

        let div0 = Module::new(vec![Function::new(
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
        )]);
        let runtime = compile_and_run_cpu(&div0, "div0", &[]).expect_err("division by zero");
        assert_eq!(
            runtime,
            RegistryError::Runtime(RuntimeError::DivisionByZero)
        );
    }

    #[test]
    fn run_with_backend_cpu_executes_and_nvptx_executes_on_gpu() {
        let module = ga_scalar_fixture();
        let oracle = execute_module(&module, "mix", &[3.0, 4.0]).expect("IR oracle");

        let cpu = run_with_backend(BackendId::CpuSimd, &module, "mix", &[3.0, 4.0])
            .expect("CPU backend executes");
        assert_eq!(cpu.backend(), BackendId::CpuSimd);
        assert!(cpu.is_executed());
        assert_eq!(cpu.executed_result(), Some(&oracle));
        assert_eq!(cpu.artifact(), None);
        assert!(matches!(cpu, BackendRunOutput::Executed { .. }));

        if gpu_skip() {
            let nv = run_with_backend(BackendId::Nvptx, &module, "mix", &[3.0, 4.0])
                .expect_err("no GPU");
            assert_eq!(
                nv,
                RegistryError::DriverUnavailable {
                    backend: BackendId::Nvptx
                }
            );
        } else {
            let nv = run_with_backend(BackendId::Nvptx, &module, "mix", &[3.0, 4.0])
                .expect("NVPTX executes on GPU");
            assert_eq!(nv.backend(), BackendId::Nvptx);
            assert!(nv.is_executed());
            assert_eq!(nv.artifact(), None);
            assert!(matches!(nv, BackendRunOutput::Executed { .. }));
            let result = nv.executed_result().expect("GPU result");
            assert_registry_result_bits_eq(result, &oracle);

            let nv_again = run_with_backend(BackendId::Nvptx, &module, "mix", &[3.0, 4.0])
                .expect("NVPTX repeat");
            let again = nv_again.executed_result().expect("GPU repeat result");
            assert_registry_result_bits_eq(again, result);
        }

        let artifact = {
            let emitter = NvptxBackend;
            emitter.emit(&module).expect("direct PTX emission")
        };
        let prefix = b".version 8.0";
        assert_eq!(&artifact[..prefix.len()], prefix);
        let text = String::from_utf8(artifact).expect("PTX must be UTF-8");
        assert!(text.contains(".version 8.0"));
        assert!(text.contains(".target sm_80"));
    }

    #[test]
    fn benchmark_smoke_compile_run_without_instant() {
        let module = scalar_fixture();
        let mut acc = 0.0f32;
        let mut i = 0u32;
        while i < 150 {
            let result = compile_and_run_cpu(&module, "scale", &[2.0]).expect("smoke run");
            acc += result.return_value.expect("scalar return");
            i += 1;
        }
        assert!(
            (acc - 1350.0).abs() < 1e-3,
            "unexpected smoke accumulator {acc}"
        );
    }

    fn assert_registry_result_bits_eq(
        left: &crate::ga_backend::runtime::ExecutionResult,
        right: &crate::ga_backend::runtime::ExecutionResult,
    ) {
        assert_eq!(
            left.return_value.map(f32::to_bits),
            right.return_value.map(f32::to_bits)
        );
        assert_eq!(left.slots.len(), right.slots.len());
        let left_bits: Vec<u32> = left.slots.iter().map(|v| v.to_bits()).collect();
        let right_bits: Vec<u32> = right.slots.iter().map(|v| v.to_bits()).collect();
        assert_eq!(left_bits, right_bits);
    }

    #[test]
    fn catalog_amdgpu_descriptor_is_honest_and_unavailable() {
        let catalog = backend_catalog();
        let amd = &catalog[2];
        assert_eq!(amd.id, BackendId::Amdgpu);
        assert_eq!(amd.canonical_name, "amdgpu");
        assert!(!amd.available);
        assert!(!amd.id.is_available());
        assert_eq!(amd.id.term_id(), TermId::AmdGpu);
        assert_eq!(amd.localized_name(BackendLocale::Ru), "ГПУ-AMD");
        assert_eq!(amd.localized_name(BackendLocale::En), "AMDGPU");
        assert_eq!(
            amd.unavailable_reason,
            Some(RegistryError::DriverUnavailable {
                backend: BackendId::Amdgpu
            })
        );
        assert_eq!(
            amd.capabilities.execution,
            BackendExecution::GpuDriverUnavailable
        );
        assert!(!amd.capabilities.executes_on_cpu());
        assert!(!amd.capabilities.executes_on_gpu());
        assert!(!amd.capabilities.uses_simd());
        assert!(amd.capabilities.requires_gpu_driver());
        assert!(!amd.capabilities.supports_batch);
        assert!(!amd.capabilities.parallel_threads);
        assert!(!amd.capabilities.emits_code);
        assert_eq!(amd.capabilities.code_format, "AMDGCN/HSACO (planned)");
        let ru = amd.localized_description(BackendLocale::Ru);
        let en = amd.localized_description(BackendLocale::En);
        assert!(ru.contains("AMDGPU/HSA"));
        assert!(ru.contains("недоступен"));
        assert!(ru.contains("без GPU-исполнения"));
        assert!(en.contains("AMDGPU/HSA"));
        assert!(en.contains("unavailable"));
        assert!(en.contains("no GPU execution"));
        let reason_ru = amd
            .localized_unavailable_reason(BackendLocale::Ru)
            .expect("reason ru");
        let reason_en = amd
            .localized_unavailable_reason(BackendLocale::En)
            .expect("reason en");
        assert!(reason_ru.contains("amdgpu"));
        assert!(reason_ru.contains("драйвер"));
        assert!(reason_en.contains("amdgpu"));
        assert!(reason_en.contains("driver"));
    }

    #[test]
    fn status_summary_mentions_amdgpu_honestly() {
        let ru = backend_status_summary(BackendLocale::Ru);
        let en = backend_status_summary(BackendLocale::En);
        assert!(ru.contains("amdgpu"));
        assert!(ru.contains("ГПУ-AMD"));
        assert!(ru.contains("AMDGPU/HSA"));
        assert!(ru.contains("недоступен"));
        assert!(en.contains("amdgpu"));
        assert!(en.contains("AMDGPU"));
        assert!(en.contains("AMDGPU/HSA"));
        assert!(en.contains("unavailable"));
        let amd_pos_ru = ru.find("amdgpu").expect("amdgpu in ru");
        let nv_pos_ru = ru.find("nvptx").expect("nvptx in ru");
        let cpu_pos_ru = ru.find("cpu-simd").expect("cpu in ru");
        assert!(cpu_pos_ru < nv_pos_ru);
        assert!(nv_pos_ru < amd_pos_ru);
    }

    #[test]
    fn select_auto_never_picks_amdgpu_and_explicit_amdgpu_is_typed_error() {
        let auto_no_gpu =
            select_backend_with_availability(BackendRequest::Auto, false).expect("auto no gpu");
        assert_eq!(auto_no_gpu.name(), "cpu-simd");
        let auto_gpu =
            select_backend_with_availability(BackendRequest::Auto, true).expect("auto gpu");
        assert_eq!(auto_gpu.name(), "nvptx");

        let Err(err) = select_backend_with_availability(BackendRequest::Amdgpu, false) else {
            panic!("amdgpu must be unavailable");
        };
        assert_eq!(
            err,
            RegistryError::DriverUnavailable {
                backend: BackendId::Amdgpu
            }
        );
        let Err(err2) = select_backend_with_availability(BackendRequest::Amdgpu, true) else {
            panic!("amdgpu must be unavailable even when cuda gpu exists");
        };
        assert_eq!(err2, err);
        assert!(err.localized(BackendLocale::Ru).contains("amdgpu"));
        assert!(err.localized(BackendLocale::En).contains("amdgpu"));

        let selected = select_backend(BackendRequest::Amdgpu);
        assert_eq!(selected.err().map(|e| e.to_string()), Some(err.to_string()));
    }

    #[test]
    fn run_with_backend_amdgpu_returns_typed_driver_unavailable() {
        let module = ga_scalar_fixture();
        let err = run_with_backend(BackendId::Amdgpu, &module, "mix", &[3.0, 4.0])
            .expect_err("amdgpu must not execute");
        assert_eq!(
            err,
            RegistryError::DriverUnavailable {
                backend: BackendId::Amdgpu
            }
        );
    }

    #[test]
    fn catalog_is_deterministic_with_amdgpu() {
        let a = backend_catalog();
        let b = backend_catalog();
        assert_eq!(a, b);
        let ids: Vec<BackendId> = a.iter().map(|d| d.id).collect();
        assert_eq!(
            ids,
            vec![BackendId::CpuSimd, BackendId::Nvptx, BackendId::Amdgpu]
        );
    }

    #[test]
    fn compile_and_run_cpu_batch_matches_scalar_and_bytecode_oracle() {
        let module = ga_scalar_fixture();
        let empty: [&[f32]; 0] = [];
        assert_eq!(
            compile_and_run_cpu_batch(&module, "mix", &empty),
            Ok(Vec::new())
        );

        let owned: Vec<[f32; 2]> = vec![
            [3.0, 4.0],
            [1.0, 2.0],
            [-2.0, 5.5],
            [0.0, -1.0],
            [7.25, 0.5],
        ];
        let refs: Vec<&[f32]> = owned.iter().map(<[f32; 2]>::as_slice).collect();
        let batch = compile_and_run_cpu_batch(&module, "mix", &refs).expect("valid batch");
        assert_eq!(batch.len(), refs.len());
        assert_eq!(batch[0].return_value, Some(14.5));
        for (idx, result) in batch.iter().enumerate() {
            let oracle = execute_module(&module, "mix", &owned[idx]).expect("IR oracle");
            assert_registry_result_bits_eq(result, &oracle);
            let scalar = compile_and_run_cpu(&module, "mix", &owned[idx]).expect("CPU scalar");
            assert_registry_result_bits_eq(result, &scalar);
        }

        let scalar_module = scalar_fixture();
        let scalar_owned: Vec<[f32; 1]> = vec![[2.0], [0.0], [-4.5]];
        let scalar_refs: Vec<&[f32]> = scalar_owned.iter().map(<[f32; 1]>::as_slice).collect();
        let scalar_batch =
            compile_and_run_cpu_batch(&scalar_module, "scale", &scalar_refs).expect("batch");
        for (idx, result) in scalar_batch.iter().enumerate() {
            let oracle =
                execute_module(&scalar_module, "scale", &scalar_owned[idx]).expect("IR oracle");
            assert_registry_result_bits_eq(result, &oracle);
        }
    }

    #[test]
    fn compile_and_run_cpu_batch_errors_are_typed_and_ordered() {
        let module = ga_scalar_fixture();
        let bytes = compile_cpu_bytecode(&module).expect("CPU bytecode");
        let valid = [3.0f32, 4.0];
        let short = [1.0f32];
        let nan = [f32::NAN, 1.0];
        let refs: [&[f32]; 4] = [&valid, &short, &nan, &valid];

        // First failing index is 1 (ArityMismatch), not 2 (NonFinite).
        let arity = compile_and_run_cpu_batch(&module, "mix", &refs).expect_err("arity error");
        assert_eq!(
            arity,
            RegistryError::Runtime(RuntimeError::ArityMismatch {
                expected: 2,
                found: 1
            })
        );
        let arity_parallel =
            compile_and_run_cpu_batch_parallel(&module, "mix", &refs, 4).expect_err("arity error");
        assert_eq!(arity_parallel, arity);
        let arity_bytes =
            execute_bytecode(&bytes, "mix", &short).expect_err("bytecode scalar error");
        assert_eq!(arity, RegistryError::Runtime(arity_bytes));

        // NonFinite at a later index.
        let refs_nan: [&[f32]; 2] = [&valid, &nan];
        let non_finite =
            compile_and_run_cpu_batch(&module, "mix", &refs_nan).expect_err("NaN input");
        assert!(matches!(
            non_finite,
            RegistryError::Runtime(RuntimeError::NonFinite(v)) if v.is_nan()
        ));

        // Unknown entry, including for an empty batch.
        let empty: [&[f32]; 0] = [];
        let unknown =
            compile_and_run_cpu_batch(&module, "missing", &empty).expect_err("unknown entry");
        assert_eq!(
            unknown,
            RegistryError::Runtime(RuntimeError::UnknownFunction("missing".to_string()))
        );

        // DivisionByZero through both sequential and parallel bytecode batch.
        let div0 = Module::new(vec![Function::new(
            "div0",
            vec![Value(0)],
            vec![
                Inst::Const {
                    dst: Value(1),
                    value: 1.0,
                },
                Inst::FDiv {
                    dst: Value(2),
                    lhs: Value(1),
                    rhs: Value(0),
                },
            ],
            Some(Value(2)),
        )]);
        let ok_input = [2.0f32];
        let zero_input = [0.0f32];
        let div_refs: [&[f32]; 3] = [&ok_input, &zero_input, &ok_input];
        let div_err =
            compile_and_run_cpu_batch(&div0, "div0", &div_refs).expect_err("division by zero");
        assert_eq!(
            div_err,
            RegistryError::Runtime(RuntimeError::DivisionByZero)
        );
        let div_parallel_err = compile_and_run_cpu_batch_parallel(&div0, "div0", &div_refs, 8)
            .expect_err("division by zero");
        assert_eq!(div_parallel_err, div_err);

        // Backend errors remain RegistryError::Backend.
        let lowering =
            compile_and_run_cpu_batch(&lowering_failure_fixture(), "bad", &[&[2.0f32] as &[f32]])
                .expect_err("lowering/validation failure");
        assert!(matches!(
            lowering,
            RegistryError::Backend(BackendError::LoweringFailed(_) | BackendError::EmitFailed(_))
        ));
    }

    #[test]
    fn compile_and_run_cpu_batch_parallel_is_bitwise_deterministic_for_workers() {
        let module = ga_scalar_fixture();
        let bytes = compile_cpu_bytecode(&module).expect("CPU bytecode");
        let owned: Vec<[f32; 2]> = (0..32)
            .map(|i| [(i as f32) * 0.5 - 4.0, ((i % 5) as f32) + 0.75])
            .collect();
        let refs: Vec<&[f32]> = owned.iter().map(<[f32; 2]>::as_slice).collect();
        let oracle: Vec<_> = owned
            .iter()
            .map(|pair| execute_module(&module, "mix", pair.as_slice()).expect("IR oracle"))
            .collect();
        let sequential = compile_and_run_cpu_batch(&module, "mix", &refs).expect("sequential");

        for workers in [1usize, 2, 4, 8] {
            let parallel = compile_and_run_cpu_batch_parallel(&module, "mix", &refs, workers)
                .expect("parallel batch");
            for idx in 0..owned.len() {
                assert_registry_result_bits_eq(&parallel[idx], &oracle[idx]);
                assert_registry_result_bits_eq(&parallel[idx], &sequential[idx]);
            }
        }

        // Empty batch and small batch below the thread threshold.
        let empty: [&[f32]; 0] = [];
        assert_eq!(
            compile_and_run_cpu_batch_parallel(&module, "mix", &empty, 8),
            Ok(Vec::new())
        );
        let small_refs: [&[f32]; 3] = [&[1.0, 1.0], &[2.0, 3.0], &[4.0, 5.0]];
        let small_parallel =
            compile_and_run_cpu_batch_parallel(&module, "mix", &small_refs, 8).expect("small");
        let small_sequential =
            compile_and_run_cpu_batch(&module, "mix", &small_refs).expect("small sequential");
        for (a, b) in small_parallel.iter().zip(&small_sequential) {
            assert_registry_result_bits_eq(a, b);
        }

        // Limit and worker validation are typed and checked before execution.
        let one = [3.0f32, 4.0];
        let too_many = vec![&one[..]; MAX_BATCH_ITEMS + 1];
        assert_eq!(
            compile_and_run_cpu_batch(&module, "mix", &too_many),
            Err(RegistryError::Runtime(RuntimeError::LimitExceeded {
                what: "batch item count",
                value: MAX_BATCH_ITEMS + 1,
                max: MAX_BATCH_ITEMS,
            }))
        );
        assert_eq!(
            compile_and_run_cpu_batch_parallel(&module, "mix", &too_many, 2),
            Err(RegistryError::Runtime(RuntimeError::LimitExceeded {
                what: "batch item count",
                value: MAX_BATCH_ITEMS + 1,
                max: MAX_BATCH_ITEMS,
            }))
        );
        for bad_workers in [0usize, MAX_BATCH_WORKERS + 1] {
            assert_eq!(
                compile_and_run_cpu_batch_parallel(&module, "mix", &[&one[..]], bad_workers),
                Err(RegistryError::Runtime(RuntimeError::InvalidBatchWorkers {
                    workers: bad_workers,
                    min: 1,
                    max: MAX_BATCH_WORKERS,
                }))
            );
        }
        // Bytecode-level batch helper also agrees with decode-once parity.
        let direct = crate::ga_backend::runtime::execute_bytecode_batch(&bytes, "mix", &refs)
            .expect("bytecode batch");
        assert_eq!(direct.len(), sequential.len());
        for (a, b) in direct.iter().zip(&sequential) {
            assert_registry_result_bits_eq(a, b);
        }
    }

    #[test]
    fn benchmark_smoke_cpu_batch_without_instant() {
        let module = scalar_fixture();
        let owned: Vec<[f32; 1]> = (0..300).map(|i| [((i % 9) as f32) * 0.5]).collect();
        let refs: Vec<&[f32]> = owned.iter().map(<[f32; 1]>::as_slice).collect();
        let batch = compile_and_run_cpu_batch(&module, "scale", &refs).expect("batch smoke");
        let parallel = compile_and_run_cpu_batch_parallel(&module, "scale", &refs, 4)
            .expect("parallel batch smoke");
        assert_eq!(batch.len(), 300);
        assert_eq!(parallel.len(), 300);
        let mut acc = 0.0f64;
        for idx in 0..300 {
            assert_registry_result_bits_eq(&batch[idx], &parallel[idx]);
            acc += f64::from(batch[idx].return_value.expect("scalar return"));
        }
        // Expected: sum over i of (x*3+3) with x = ((i%9)*0.5), repeated 300 times.
        let mut expected = 0.0f64;
        for i in 0..300u32 {
            let x = f64::from((i % 9) as f32) * 0.5;
            expected += x * 3.0 + 3.0;
        }
        assert!(
            (acc - expected).abs() < 1e-3,
            "unexpected batch smoke accumulator {acc} (expected {expected})"
        );
    }

    #[test]
    fn compile_and_run_gpu_batch_matches_cpu_oracle() {
        if gpu_skip() {
            return;
        }
        let module = ga_scalar_fixture();
        let owned: Vec<[f32; 2]> = vec![
            [3.0, 4.0],
            [1.0, 2.0],
            [-2.0, 5.5],
            [0.0, -1.0],
            [7.25, 0.5],
            [100.0, 0.01],
        ];
        let refs: Vec<&[f32]> = owned.iter().map(<[f32; 2]>::as_slice).collect();
        let gpu = compile_and_run_gpu_batch(&module, "mix", &refs).expect("GPU batch");
        let cpu = execute_module_batch(&module, "mix", &refs).expect("CPU batch");
        assert_eq!(gpu.len(), owned.len());
        for idx in 0..owned.len() {
            assert_eq!(
                gpu[idx].to_bits(),
                cpu[idx].return_value.expect("ret").to_bits()
            );
        }
        let empty: [&[f32]; 0] = [];
        assert_eq!(
            compile_and_run_gpu_batch(&module, "mix", &empty),
            Ok(Vec::new())
        );

        // Single-item run_with_backend on NVPTX parity includes slots.
        let single =
            run_with_backend(BackendId::Nvptx, &module, "mix", &[3.0, 4.0]).expect("GPU single");
        let single_result = single.executed_result().expect("executed");
        let oracle = execute_module(&module, "mix", &[3.0, 4.0]).expect("oracle");
        assert_registry_result_bits_eq(single_result, &oracle);
    }

    #[test]
    fn compile_and_run_gpu_batch_errors_are_typed() {
        let module = ga_scalar_fixture();
        let valid = [3.0f32, 4.0];
        let unknown = compile_and_run_gpu_batch(&module, "missing", &[&valid[..]])
            .expect_err("unknown entry");
        assert_eq!(
            unknown,
            RegistryError::Runtime(RuntimeError::UnknownFunction("missing".to_string()))
        );

        let short = [1.0f32];
        let arity = compile_and_run_gpu_batch(&module, "mix", &[&short[..]]).expect_err("arity");
        assert_eq!(
            arity,
            RegistryError::Runtime(RuntimeError::ArityMismatch {
                expected: 2,
                found: 1
            })
        );

        let nan_input = [f32::NAN, 1.0];
        let nan =
            compile_and_run_gpu_batch(&module, "mix", &[&nan_input[..]]).expect_err("nan input");
        assert!(matches!(
            nan,
            RegistryError::Runtime(RuntimeError::NonFinite(v)) if v.is_nan()
        ));

        let one = [3.0f32, 4.0];
        let too_many = vec![&one[..]; MAX_BATCH_ITEMS + 1];
        assert_eq!(
            compile_and_run_gpu_batch(&module, "mix", &too_many),
            Err(RegistryError::Runtime(RuntimeError::LimitExceeded {
                what: "batch item count",
                value: MAX_BATCH_ITEMS + 1,
                max: MAX_BATCH_ITEMS,
            }))
        );

        let invalid = invalid_module_fixture();
        let bad_input = [1.0f32];
        let invalid_err = compile_and_run_gpu_batch(&invalid, "broken", &[&bad_input[..]])
            .expect_err("invalid module");
        assert!(matches!(
            invalid_err,
            RegistryError::Runtime(RuntimeError::LoweringFailed(_))
        ));

        if gpu_skip() {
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
        let huge = [1e30f32, 1e30];
        let nonfinite = compile_and_run_gpu_batch(&overflow, "overflow", &[&huge[..]])
            .expect_err("nonfinite result");
        assert!(matches!(
            nonfinite,
            RegistryError::Runtime(RuntimeError::NonFinite(v)) if v.is_infinite()
        ));
    }

    #[test]
    fn benchmark_smoke_gpu_registry_without_instant() {
        if gpu_skip() {
            return;
        }
        let module = ga_scalar_fixture();
        let owned: Vec<[f32; 2]> = (0..32)
            .map(|i| [((i % 7) as f32) * 0.5 - 1.0, ((i % 5) as f32) + 1.0])
            .collect();
        let refs: Vec<&[f32]> = owned.iter().map(<[f32; 2]>::as_slice).collect();
        let first = compile_and_run_gpu_batch(&module, "mix", &refs).expect("GPU smoke");
        let mut acc = 0.0f64;
        for _ in 0..4 {
            let again = compile_and_run_gpu_batch(&module, "mix", &refs).expect("GPU smoke repeat");
            for (a, b) in first.iter().zip(&again) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        for value in &first {
            acc += f64::from(*value);
        }
        assert!(acc.is_finite());
        let single = run_with_backend(BackendId::Nvptx, &module, "mix", &[3.0, 4.0])
            .expect("GPU backend smoke");
        assert_eq!(
            single
                .executed_result()
                .and_then(|result| result.return_value)
                .map(f32::to_bits),
            Some(14.5f32.to_bits())
        );
    }
}
