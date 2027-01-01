//! Backends for the GA IR.

use crate::ga_backend::ir::Module;
use crate::ga_backend_aliases::{
    description as term_description, label, localize_quantity, resolve_term, BackendLocale, TermId,
    TermKind,
};
use std::error::Error;
use std::fmt;

/// Error produced by a backend.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BackendError {
    /// The module uses a signature the backend cannot handle.
    UnsupportedSignature(String),
    /// Lowering failed.
    LoweringFailed(String),
    /// An instruction is not supported by this backend.
    UnsupportedInst(String),
    /// Emission failed.
    EmitFailed(String),
    /// A limit was exceeded.
    LimitExceeded {
        /// Name of the limited quantity.
        what: &'static str,
        /// Observed value.
        value: usize,
        /// Maximum allowed value.
        max: usize,
    },
}

impl BackendError {
    /// Stable canonical English variant key.
    #[must_use]
    pub const fn variant_key(&self) -> &'static str {
        match self {
            Self::UnsupportedSignature(_) => "UnsupportedSignature",
            Self::LoweringFailed(_) => "LoweringFailed",
            Self::UnsupportedInst(_) => "UnsupportedInst",
            Self::EmitFailed(_) => "EmitFailed",
            Self::LimitExceeded { .. } => "LimitExceeded",
        }
    }

    /// Canonical alias term for this error variant.
    #[must_use]
    pub const fn term_id(&self) -> TermId {
        match self {
            Self::UnsupportedSignature(_) => TermId::UnsupportedSignature,
            Self::LoweringFailed(_) => TermId::LoweringFailed,
            Self::UnsupportedInst(_) => TermId::UnsupportedInst,
            Self::EmitFailed(_) => TermId::EmitFailed,
            Self::LimitExceeded { .. } => TermId::LimitExceeded,
        }
    }

    /// Localized variant label (Russian by default, English on request).
    #[must_use]
    pub fn localized_kind(&self, locale: BackendLocale) -> &'static str {
        label(self.term_id(), locale)
    }

    /// Render this error in the selected locale (Russian by default).
    #[must_use]
    pub fn localized(&self, locale: BackendLocale) -> String {
        match (locale, self) {
            (BackendLocale::Ru, Self::UnsupportedSignature(s)) => {
                format!("неподдерживаемая сигнатура: {s}")
            }
            (BackendLocale::En, Self::UnsupportedSignature(s)) => {
                format!("unsupported signature: {s}")
            }
            (BackendLocale::Ru, Self::LoweringFailed(s)) => {
                format!("ошибка понижения: {s}")
            }
            (BackendLocale::En, Self::LoweringFailed(s)) => {
                format!("lowering failed: {s}")
            }
            (BackendLocale::Ru, Self::UnsupportedInst(s)) => {
                format!("неподдерживаемая инструкция: {s}")
            }
            (BackendLocale::En, Self::UnsupportedInst(s)) => {
                format!("unsupported instruction: {s}")
            }
            (BackendLocale::Ru, Self::EmitFailed(s)) => {
                format!("ошибка генерации: {s}")
            }
            (BackendLocale::En, Self::EmitFailed(s)) => {
                format!("emit failed: {s}")
            }
            (BackendLocale::Ru, Self::LimitExceeded { what, value, max }) => format!(
                "{} равно {value}, но предел равен {max}",
                localize_quantity(what, BackendLocale::Ru)
            ),
            (BackendLocale::En, Self::LimitExceeded { what, value, max }) => {
                format!("{what} is {value} but limit is {max}")
            }
        }
    }
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.localized(BackendLocale::Ru))
    }
}

impl Error for BackendError {}

/// Resolve a backend name/alias (RU, EN or canonical) to a backend term.
///
/// Returns `None` for unknown terms and for non-backend terms.
#[must_use]
pub fn resolve_backend_term(input: &str) -> Option<TermId> {
    match resolve_term(input) {
        Some(id) if id.kind() == TermKind::Backend => Some(id),
        _ => None,
    }
}

/// Canonical English backend name for a RU/EN alias.
#[must_use]
pub fn canonical_backend_name(input: &str) -> Option<&'static str> {
    resolve_backend_term(input).map(TermId::canonical)
}

/// Localized backend label for a known backend alias/name.
#[must_use]
pub fn localized_backend_label(input: &str, locale: BackendLocale) -> Option<&'static str> {
    resolve_backend_term(input).map(|id| label(id, locale))
}

/// Backend trait for emitting a module.
pub trait Backend {
    /// Return the stable backend name.
    fn name(&self) -> &'static str;
    /// Emit the module as backend-specific bytes.
    fn emit(&self, module: &Module) -> Result<Vec<u8>, BackendError>;

    /// Canonical alias term for this backend, when known.
    fn term_id(&self) -> Option<TermId> {
        resolve_backend_term(self.name())
    }

    /// Localized backend label (Russian by default, English on request).
    fn localized_name(&self, locale: BackendLocale) -> &'static str {
        match self.term_id() {
            Some(id) => label(id, locale),
            None => self.name(),
        }
    }

    /// Localized backend description, when known.
    fn localized_description(&self, locale: BackendLocale) -> &'static str {
        match self.term_id() {
            Some(id) => term_description(id, locale),
            None => "",
        }
    }
}

pub mod amdgpu;
pub mod cpu_simd;
pub mod nvptx;

pub use amdgpu::AmdgpuBackend;
pub use cpu_simd::CpuSimdBackend;
pub use nvptx::NvptxBackend;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga_backend::ir::{BladeMask, Function, GaType, Inst, Module, Signature, Value};

    #[test]
    fn backend_error_localization_ru_default_en_optional() {
        let err = BackendError::UnsupportedSignature("Cl(9,0,0)".to_string());
        assert_eq!(err.variant_key(), "UnsupportedSignature");
        assert_eq!(err.term_id(), TermId::UnsupportedSignature);
        let ru = err.to_string();
        assert!(ru.contains("неподдерживаемая сигнатура"));
        let en = err.localized(BackendLocale::En);
        assert!(en.contains("unsupported signature"));
        assert_eq!(
            err.localized_kind(BackendLocale::Ru),
            "НеподдерживаемаяСигнатура"
        );
        assert_eq!(
            err.localized_kind(BackendLocale::En),
            "UnsupportedSignature"
        );
        let emit = BackendError::EmitFailed("bad".to_string());
        assert!(emit.to_string().contains("ошибка генерации"));
        assert!(emit.localized(BackendLocale::En).contains("emit failed"));
        let limit = BackendError::LimitExceeded {
            what: "function parameter count",
            value: 9,
            max: 8,
        };
        assert!(limit.to_string().contains("число параметров функции"));
        assert!(limit
            .localized(BackendLocale::En)
            .contains("function parameter count"));
        assert_eq!(limit.term_id(), TermId::LimitExceeded);
    }

    #[test]
    fn backend_aliases_and_trait_labels() {
        assert_eq!(resolve_backend_term("nvptx"), Some(TermId::Nvptx));
        assert_eq!(resolve_backend_term("ПТХ"), Some(TermId::Nvptx));
        assert_eq!(resolve_backend_term("ЦПУ"), Some(TermId::CpuSimd));
        assert_eq!(resolve_backend_term("amd-gpu"), Some(TermId::AmdGpu));
        assert_eq!(resolve_backend_term("GeomMul"), None);
        assert_eq!(canonical_backend_name("ПТХ"), Some("nvptx"));
        assert_eq!(canonical_backend_name("ЦПУ"), Some("cpu-simd"));
        assert_eq!(
            localized_backend_label("ПТХ", BackendLocale::Ru),
            Some("ПТХ")
        );
        assert_eq!(
            localized_backend_label("nvptx", BackendLocale::En),
            Some("NVPTX")
        );
        let nv = NvptxBackend;
        assert_eq!(nv.term_id(), Some(TermId::Nvptx));
        assert_eq!(nv.localized_name(BackendLocale::Ru), "ПТХ");
        assert_eq!(nv.localized_name(BackendLocale::En), "NVPTX");
        assert!(nv
            .localized_description(BackendLocale::Ru)
            .contains("NVIDIA"));
        let cpu = CpuSimdBackend;
        assert_eq!(cpu.term_id(), Some(TermId::CpuSimd));
        assert_eq!(cpu.localized_name(BackendLocale::Ru), "ЦПУ");
        assert_eq!(cpu.localized_name(BackendLocale::En), "CPU-SIMD");
        // Canonical Rust/wire identifiers remain English.
        assert_eq!(nv.name(), "nvptx");
        assert_eq!(cpu.name(), "cpu-simd");
    }

    #[test]
    fn backend_error_variants_cover_all_terms() {
        let errors = vec![
            BackendError::UnsupportedSignature("s".to_string()),
            BackendError::LoweringFailed("l".to_string()),
            BackendError::UnsupportedInst("i".to_string()),
            BackendError::EmitFailed("e".to_string()),
            BackendError::LimitExceeded {
                what: "SSA value count",
                value: 1,
                max: 0,
            },
        ];
        for err in errors {
            assert!(!err.to_string().is_empty());
            assert!(!err.localized(BackendLocale::En).is_empty());
            assert_eq!(
                err.localized_kind(BackendLocale::Ru),
                label(err.term_id(), BackendLocale::Ru)
            );
            assert_eq!(
                err.localized_kind(BackendLocale::En),
                label(err.term_id(), BackendLocale::En)
            );
        }
        let _module = Module::new(vec![Function::new(
            "noop",
            vec![Value(0)],
            vec![
                Inst::Const {
                    dst: Value(1),
                    value: 1.0,
                },
                Inst::GeomMul {
                    dst: Value(2),
                    ty: GaType {
                        sig: Signature::PGA3D,
                        mask: BladeMask::full(4).unwrap(),
                    },
                    lhs: Value(0),
                    rhs: Value(1),
                },
            ],
            None,
        )]);
    }
}
