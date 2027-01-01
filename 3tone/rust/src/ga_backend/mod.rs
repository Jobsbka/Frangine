//! GA native backend: IR, lowering, backends, runtime, OGON bridge and aliases.
//!
//! Canonical Rust identifiers and wire names stay English. User-facing labels,
//! diagnostics and aliases are localized through `ga_backend_aliases`; Russian
//! is the default locale and English is available via `BackendLocale::En` and
//! the additive `localized(locale)` methods on backend error types.

pub mod backend;
pub mod ir;
pub mod lower;
pub mod ogon_bridge;
pub mod registry;
pub mod runtime;

pub use backend::{AmdgpuBackend, Backend, BackendError, CpuSimdBackend, NvptxBackend};
pub use ir::*;
pub use lower::{lower_ga_ops, LowerError};
pub use ogon_bridge::{
    document_to_module, module_to_document, module_to_ogon, ogon_to_module, OgonBridgeError,
};
pub use registry::{
    backend_catalog, backend_status_summary, compile_and_run_cpu, compile_and_run_cpu_batch,
    compile_and_run_cpu_batch_parallel, compile_and_run_gpu_batch, compile_cpu_bytecode,
    gpu_runtime_status, run_with_backend, select_backend, select_backend_with_availability,
    BackendCapabilities, BackendDescriptor, BackendExecution, BackendId, BackendRequest,
    BackendRunOutput, GpuDeviceStatus, RegistryError,
};
pub use runtime::{
    execute_bytecode, execute_bytecode_batch, execute_bytecode_batch_parallel, execute_module,
    execute_module_batch, execute_module_batch_parallel, execute_module_gpu_batch, CpuRuntime,
    ExecutionResult, GaRuntime, GpuRuntime, RuntimeError, MAX_BATCH_ITEMS, MAX_BATCH_WORKERS,
    MIN_PARALLEL_BATCH_ITEMS,
};

pub use crate::ga_backend_aliases::{resolve_term, BackendLocale, TermId};

/// Localized label for a canonical alias term.
#[must_use]
pub fn localized_term_label(id: TermId, locale: BackendLocale) -> &'static str {
    crate::ga_backend_aliases::label(id, locale)
}

/// Resolve a RU/EN alias and return its localized label, if known.
#[must_use]
pub fn localized_alias_label(input: &str, locale: BackendLocale) -> Option<&'static str> {
    resolve_term(input).map(|id| crate::ga_backend_aliases::label(id, locale))
}
