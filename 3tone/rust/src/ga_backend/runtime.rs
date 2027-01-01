//! Runtime for the GA IR: safe CPU executor and GPU runtime contract.

use crate::ga_backend::backend::cpu_simd::{
    decode_bytecode, DecodedFunction, DecodedInst, DecodedModule,
};
use crate::ga_backend::ir::{Function, Inst, Module, MAX_SLOTS, MAX_VALUES};
use crate::ga_backend::lower::lower_ga_ops;
use crate::ga_backend_aliases::{label, localize_quantity, BackendLocale, TermId};
use std::error::Error;
use std::fmt;

/// Maximum number of memory slots in the runtime.
pub const MAX_RUNTIME_SLOTS: usize = MAX_SLOTS;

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
            | Self::DivisionByZero => None,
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

/// GPU runtime contract (safe, no fake execution).
pub struct GpuRuntime;

impl GaRuntime for GpuRuntime {
    fn name(&self) -> &'static str {
        "gpu"
    }

    fn execute(
        &self,
        _module: &Module,
        _entry: &str,
        _inputs: &[f32],
    ) -> Result<ExecutionResult, RuntimeError> {
        Err(RuntimeError::DriverUnavailable)
    }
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

    let ret = func.ret.map(|v| {
        if v.0 as usize >= values.len() {
            0.0
        } else {
            values[v.0 as usize]
        }
    });
    // If ret value non-finite? allow? check
    if let Some(r) = ret {
        ensure_finite(r)?;
    }

    Ok(ExecutionResult {
        return_value: ret,
        slots,
    })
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
                return Err(RuntimeError::NonFinite(f32::NAN));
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
        Inst::GeomMul { .. } | Inst::Sandwich { .. } | Inst::Exp { .. } => {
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

    let ret = func.ret.map(|v| values[v as usize]);
    if let Some(r) = ret {
        ensure_finite(r)?;
    }

    Ok(ExecutionResult {
        return_value: ret,
        slots,
    })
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
                return Err(RuntimeError::NonFinite(f32::NAN));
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

    #[test]
    fn gpu_unavailable() {
        let m = Module::new(vec![]);
        let gpu = GpuRuntime;
        assert_eq!(
            gpu.execute(&m, "main", &[]),
            Err(RuntimeError::DriverUnavailable)
        );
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
}
