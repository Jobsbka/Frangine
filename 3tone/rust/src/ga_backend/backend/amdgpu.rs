//! AMDGPU/HSA backend contract (honest skeleton, no fake GPU execution).
//!
//! This backend is a deterministic placeholder for the future AMDGPU/HSA path.
//! On this stage it does **not** generate AMD ISA and does **not** execute
//! kernels. `emit` returns a typed [`BackendError`] and runtime selection returns
//! typed [`crate::ga_backend::registry::RegistryError::DriverUnavailable`] when
//! no usable AMDGPU/HSA device is present.

use super::{Backend, BackendError};
use crate::ga_backend::ir::Module;

/// Deterministic AMDGPU/HSA backend placeholder.
///
/// The backend exists to make the AMD path explicit in the catalog/registry.
/// It intentionally does not claim GPU execution or AMD ISA code generation.
pub struct AmdgpuBackend;

impl Backend for AmdgpuBackend {
    fn name(&self) -> &'static str {
        "amdgpu"
    }

    fn emit(&self, module: &Module) -> Result<Vec<u8>, BackendError> {
        // Validate input deterministically before reporting unsupported codegen.
        module
            .validate()
            .map_err(|e| BackendError::EmitFailed(e.to_string()))?;
        Err(BackendError::EmitFailed(
            "AMDGPU/HSA: кодогенерация AMD ISA/HSACO не реализована в этом билде; реальное GPU-исполнение не заявляется".to_owned(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga_backend::backend::Backend;
    use crate::ga_backend::ir::{Function, Inst, Module, Value};
    use crate::ga_backend_aliases::{BackendLocale, TermId};

    fn scalar_module() -> Module {
        Module::new(vec![Function::new(
            "id",
            vec![Value(0)],
            vec![Inst::Const {
                dst: Value(1),
                value: 1.0,
            }],
            Some(Value(0)),
        )])
    }

    #[test]
    fn backend_name_and_alias_are_stable() {
        let backend = AmdgpuBackend;
        assert_eq!(backend.name(), "amdgpu");
        assert_eq!(backend.term_id(), Some(TermId::AmdGpu));
        assert_eq!(backend.localized_name(BackendLocale::Ru), "ГПУ-AMD");
        assert_eq!(backend.localized_name(BackendLocale::En), "AMDGPU");
    }

    #[test]
    fn emit_returns_typed_error_without_fake_execution() {
        let backend = AmdgpuBackend;
        let err = backend
            .emit(&scalar_module())
            .expect_err("amdgpu emit must not fake codegen");
        match &err {
            BackendError::EmitFailed(message) => {
                assert!(message.contains("AMDGPU/HSA"));
                assert!(message.contains("не реализована"));
                assert!(message.contains("не заявляется"));
            }
            other => panic!("expected EmitFailed, got {other:?}"),
        }
        let text = err.to_string();
        assert!(text.contains("ошибка генерации"));
    }

    #[test]
    fn emit_is_deterministic() {
        let backend = AmdgpuBackend;
        let module = scalar_module();
        let a = backend.emit(&module).expect_err("must fail");
        let b = backend.emit(&module).expect_err("must fail");
        assert_eq!(a, b);
    }

    #[test]
    fn invalid_module_is_reported_as_typed_emit_failure() {
        let backend = AmdgpuBackend;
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
        let err = backend.emit(&invalid).expect_err("invalid module");
        assert!(matches!(err, BackendError::EmitFailed(_)));
    }
}
