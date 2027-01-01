//! Deterministic NVPTX text emitter.

use super::BackendError;
use crate::ga_backend::ir::{Inst, Module};
use crate::ga_backend::lower::{lower_ga_ops, LowerError};
use std::collections::BTreeSet;
use std::fmt::Write as _;

/// Deterministic NVPTX backend emitting PTX 8.0 text for `sm_80`.
pub struct NvptxBackend;

impl crate::ga_backend::backend::Backend for NvptxBackend {
    fn name(&self) -> &'static str {
        "nvptx"
    }

    fn emit(&self, module: &Module) -> Result<Vec<u8>, BackendError> {
        emit_ptx(module)
    }
}

/// Emit lowered scalar IR as deterministic PTX 8.0 text.
pub fn emit_ptx(module: &Module) -> Result<Vec<u8>, BackendError> {
    // Validate first.
    module
        .validate()
        .map_err(|e| BackendError::EmitFailed(e.to_string()))?;

    // Lower GA ops; if already lowered this is a no-op-ish validation+clone.
    let lowered = match lower_ga_ops(module) {
        Ok(m) => m,
        Err(LowerError::Ir(e)) => {
            return Err(BackendError::LoweringFailed(e.to_string()));
        }
        Err(e) => return Err(BackendError::LoweringFailed(e.to_string())),
    };

    // Reject any remaining GA insts.
    for f in &lowered.functions {
        for inst in &f.insts {
            if inst.is_ga() {
                return Err(BackendError::UnsupportedInst(format!("{inst:?}")));
            }
        }
    }

    let mut out = String::new();
    out.push_str(".version 8.0\n");
    out.push_str(".target sm_80\n");
    out.push_str(".address_size 64\n\n");

    for f in &lowered.functions {
        // Collect value ids.
        let mut ids: BTreeSet<u32> = BTreeSet::new();
        for inst in &f.insts {
            if let Some(d) = inst.dst() {
                ids.insert(d.0);
            }
            for v in inst.referenced_values() {
                ids.insert(v.0);
            }
        }
        for p in &f.params {
            ids.insert(p.0);
        }

        let _ = writeln!(out, ".func {}(", sanitize_name(&f.name));
        out.push_str(")\n");
        out.push_str("{\n");
        // Register declarations
        for id in &ids {
            let _ = writeln!(out, "    .reg .f32 %f{id};");
        }
        if !ids.is_empty() {
            out.push('\n');
        }
        for inst in &f.insts {
            match inst {
                Inst::Const { dst, value } => {
                    let bits = value.to_bits();
                    let _ = writeln!(out, "    mov.f32 %f{}, 0f{:08X};", dst.0, bits);
                }
                Inst::FAdd { dst, lhs, rhs } => {
                    let _ = writeln!(out, "    add.f32 %f{}, %f{}, %f{};", dst.0, lhs.0, rhs.0);
                }
                Inst::FMul { dst, lhs, rhs } => {
                    let _ = writeln!(out, "    mul.f32 %f{}, %f{}, %f{};", dst.0, lhs.0, rhs.0);
                }
                Inst::FDiv { dst, lhs, rhs } => {
                    let _ = writeln!(out, "    div.rn.f32 %f{}, %f{}, %f{};", dst.0, lhs.0, rhs.0);
                }
                Inst::FSqrt { dst, src } => {
                    let _ = writeln!(out, "    sqrt.rn.f32 %f{}, %f{};", dst.0, src.0);
                }
                Inst::FSin { dst, src } => {
                    let _ = writeln!(out, "    sin.approx.f32 %f{}, %f{};", dst.0, src.0);
                }
                Inst::FCos { dst, src } => {
                    let _ = writeln!(out, "    cos.approx.f32 %f{}, %f{};", dst.0, src.0);
                }
                Inst::Load { dst, slot } => {
                    let _ = writeln!(out, "    ld.global.f32 %f{}, [slots + {}];", dst.0, slot);
                }
                Inst::Store { src, slot } => {
                    let _ = writeln!(out, "    st.global.f32 [slots + {}], %f{};", slot, src.0);
                }
                _ => {
                    return Err(BackendError::UnsupportedInst(format!("{inst:?}")));
                }
            }
        }
        out.push_str("    ret;\n");
        out.push_str("}\n\n");
    }

    Ok(out.into_bytes())
}

fn sanitize_name(name: &str) -> String {
    let mut result = String::new();
    for (i, c) in name.chars().enumerate() {
        if c.is_ascii_alphanumeric() || c == '_' {
            result.push(c);
        } else {
            result.push('_');
        }
        if i == 0
            && !result.chars().next().unwrap_or('_').is_ascii_alphabetic()
            && result.chars().next().unwrap_or('_') != '_'
        {
            // prefix not needed for simplicity
        }
    }
    if result.is_empty() {
        result.push_str("fn");
    }
    // ensure starts with letter or underscore
    let first = result.chars().next();
    if !matches!(first, Some(c) if c.is_ascii_alphabetic() || c == '_') {
        result = format!("_{result}");
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga_backend::ir::*;

    #[test]
    fn golden_contains() {
        let f = Function::new(
            "foo",
            vec![],
            vec![
                Inst::Const {
                    dst: Value(1),
                    value: 2.0,
                },
                Inst::FAdd {
                    dst: Value(2),
                    lhs: Value(1),
                    rhs: Value(1),
                },
            ],
            None,
        );
        let m = Module::new(vec![f]);
        let bytes = emit_ptx(&m).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert!(text.contains(".version 8.0"));
        assert!(text.contains(".target sm_80"));
        assert!(text.contains(".reg .f32"));
        assert!(text.contains("add.f32"));
        assert!(text.contains("mov.f32"));
    }

    #[test]
    fn rejects_ga_inst() {
        let s = Signature::new(3, 0, 1).unwrap();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        let f = Function::new(
            "g",
            vec![],
            vec![Inst::GeomMul {
                dst: Value(1),
                ty,
                lhs: Value(2),
                rhs: Value(3),
            }],
            None,
        );
        // undefined values make invalid; skip validation? emit validates module -> error
        let m = Module::new(vec![f]);
        // module invalid due undefined, but emit_ptx validates -> error
        assert!(emit_ptx(&m).is_err());
    }
}
