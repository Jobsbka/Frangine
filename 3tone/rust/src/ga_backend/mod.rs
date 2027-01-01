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
pub mod runtime;

pub use backend::{Backend, BackendError, CpuSimdBackend, NvptxBackend};
pub use ir::*;
pub use lower::{lower_ga_ops, LowerError};
pub use ogon_bridge::{
    document_to_module, module_to_document, module_to_ogon, ogon_to_module, OgonBridgeError,
};
pub use runtime::{
    execute_bytecode, execute_module, CpuRuntime, ExecutionResult, GaRuntime, GpuRuntime,
    RuntimeError,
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
