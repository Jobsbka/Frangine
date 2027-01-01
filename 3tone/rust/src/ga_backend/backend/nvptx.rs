//! Deterministic NVPTX text emitter with a CUDA kernel ABI.
//!
//! Each IR function is emitted as a PTX 8.0 kernel entry with the fixed ABI
//! `.visible .entry <name>(.param .u64 p_in, .param .u64 p_out,
//! .param .u64 p_slots, .param .u32 p_n)`.
//!
//! Buffer layouts (all elements are little-endian `f32`):
//! - `p_in`: `[n][param_count]`, parameter `i` of batch item `idx` lives at
//!   byte offset `(idx * param_count + i) * 4`;
//! - `p_slots`: `[n][slot_count]`, where `slot_count` is the highest slot index
//!   referenced by `Load`/`Store` plus one (or `1` when no slot is used); the
//!   slot pointer is not loaded or dereferenced when the function has no
//!   `Load`/`Store` instructions;
//! - `p_out`: `[n]`, one `f32` result per batch item.
//!
//! Return value convention: when `Function::ret` is `Some(v)` the value is
//! stored to `p_out[idx]`; when `ret` is `None` the deterministic value
//! `0.0` (`0f00000000`) is stored to `p_out[idx]`, so every active thread
//! writes its output slot exactly once.
//!
//! Thread mapping: `idx = %ctaid.x * %ntid.x + %tid.x`; threads with
//! `idx >= p_n` branch to the exit label without touching global memory.

use super::BackendError;
use crate::ga_backend::ir::{Function, Inst, Module, MAX_FUNCTIONS};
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

/// Plan of registers, buffers, and SSA values for one emitted kernel.
struct EntryLayout {
    /// All f32 SSA value ids that need a `%v<id>` register.
    ids: BTreeSet<u32>,
    /// Number of function parameters (row stride of `p_in`).
    param_count: u32,
    /// Number of slots per batch item (row stride of `p_slots`).
    slot_count: u32,
    /// Whether the function has any parameters.
    has_params: bool,
    /// Whether the function has any `Load`/`Store` instructions.
    has_slots: bool,
}

/// Emit lowered scalar IR as deterministic PTX 8.0 text with CUDA kernel ABI.
///
/// Validation, lowering, and instruction support checks run before/without
/// mutating the input module. Any GA instruction remaining after lowering and
/// any instruction not in `Const`/`FAdd`/`FMul`/`FDiv`/`FSqrt`/`FSin`/`FCos`/
/// `Load`/`Store` is rejected with [`BackendError::UnsupportedInst`].
///
/// Function names are sanitized into valid PTX identifiers and disambiguated
/// deterministically (`foo`, `foo_2`, ...) so entry names never collide.
pub fn emit_ptx(module: &Module) -> Result<Vec<u8>, BackendError> {
    // Validate first so malformed IR maps to a typed emission error.
    module
        .validate()
        .map_err(|e| BackendError::EmitFailed(e.to_string()))?;

    // Lower GA operations; every remaining instruction must be scalar.
    let lowered = match lower_ga_ops(module) {
        Ok(m) => m,
        Err(LowerError::Ir(e)) => return Err(BackendError::LoweringFailed(e.to_string())),
        Err(e) => return Err(BackendError::LoweringFailed(e.to_string())),
    };

    // Explicit post-lowering GA check (defense in depth).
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

    let mut used_names: BTreeSet<String> = BTreeSet::new();
    for (func_index, f) in lowered.functions.iter().enumerate() {
        emit_entry(&mut out, func_index, f, &mut used_names)?;
    }

    Ok(out.into_bytes())
}

/// Compute the deterministic sanitized PTX entry name for the function at
/// `index` in `module`.
///
/// The returned name is identical to the `.visible .entry` name that
/// [`emit_ptx`] emits for that function, including disambiguation suffixes
/// (`foo`, `foo_2`, ...) and keyword escaping (`_ret`). This is an additive
/// helper for runtime kernel lookup; it does not validate the module.
pub fn entry_name_for_index(module: &Module, index: usize) -> Result<String, BackendError> {
    if index >= module.functions.len() {
        return Err(BackendError::EmitFailed(format!(
            "function index {index} is out of range for {} functions",
            module.functions.len()
        )));
    }
    let mut used_names: BTreeSet<String> = BTreeSet::new();
    for (current, f) in module.functions.iter().enumerate() {
        let base = sanitize_name(&f.name)?;
        let entry = unique_entry_name(&base, &mut used_names)?;
        if current == index {
            return Ok(entry);
        }
    }
    Err(BackendError::EmitFailed(format!(
        "function index {index} was not resolved"
    )))
}

fn analyze_function(f: &Function) -> Result<EntryLayout, BackendError> {
    let mut ids: BTreeSet<u32> = BTreeSet::new();
    for p in &f.params {
        ids.insert(p.0);
    }
    for inst in &f.insts {
        if let Some(dst) = inst.dst() {
            ids.insert(dst.0);
        }
        for v in inst.referenced_values() {
            ids.insert(v.0);
        }
    }
    if let Some(ret) = f.ret {
        ids.insert(ret.0);
    }

    let param_count = u32::try_from(f.params.len()).map_err(|_| BackendError::LimitExceeded {
        what: "function parameter count",
        value: f.params.len(),
        max: u32::MAX as usize,
    })?;

    let mut max_slot: Option<u32> = None;
    for inst in &f.insts {
        let slot = match inst {
            Inst::Load { slot, .. } | Inst::Store { slot, .. } => *slot,
            _ => continue,
        };
        max_slot = Some(match max_slot {
            Some(current) => current.max(slot),
            None => slot,
        });
    }

    let has_slots = max_slot.is_some();
    let slot_count = match max_slot {
        Some(max) => max.checked_add(1).ok_or_else(|| {
            BackendError::EmitFailed(format!("slot index {max} overflows slot count"))
        })?,
        None => 1,
    };

    Ok(EntryLayout {
        ids,
        param_count,
        slot_count,
        has_params: !f.params.is_empty(),
        has_slots,
    })
}

fn emit_entry(
    out: &mut String,
    func_index: usize,
    f: &Function,
    used_names: &mut BTreeSet<String>,
) -> Result<(), BackendError> {
    let base = sanitize_name(&f.name)?;
    let entry = unique_entry_name(&base, used_names)?;
    let layout = analyze_function(f)?;

    let _ = writeln!(out, ".visible .entry {entry}(");
    out.push_str("    .param .u64 p_in,\n");
    out.push_str("    .param .u64 p_out,\n");
    out.push_str("    .param .u64 p_slots,\n");
    out.push_str("    .param .u32 p_n\n");
    out.push_str(")\n{\n");

    emit_registers(out, f, &layout);
    let exit_label = format!("L_f{func_index}_EXIT");
    emit_prologue(out, f, &layout, &exit_label);

    for inst in &f.insts {
        emit_inst(out, inst)?;
    }

    emit_epilogue(out, f, &exit_label);

    out.push_str("}\n\n");
    Ok(())
}

fn emit_registers(out: &mut String, f: &Function, layout: &EntryLayout) {
    out.push_str("    .reg .pred %p_guard;\n");
    out.push_str("    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %r_idx, %r_n;\n");

    let mut u64_regs: Vec<&str> = Vec::new();
    if layout.has_params {
        u64_regs.push("%rd_in");
    }
    u64_regs.push("%rd_out");
    if layout.has_slots {
        u64_regs.push("%rd_slots");
    }
    if layout.has_params {
        u64_regs.push("%rd_row_in");
    }
    if layout.has_slots {
        u64_regs.push("%rd_row_slots");
    }
    u64_regs.push("%rd_off");
    u64_regs.push("%rd_addr");
    let _ = writeln!(out, "    .reg .u64 {};", u64_regs.join(", "));

    let mut f32_regs: Vec<String> = Vec::new();
    if f.ret.is_none() {
        f32_regs.push("%f_zero".to_string());
    }
    for id in &layout.ids {
        f32_regs.push(format!("%v{id}"));
    }
    if !f32_regs.is_empty() {
        let _ = writeln!(out, "    .reg .f32 {};", f32_regs.join(", "));
    }
}

fn emit_prologue(out: &mut String, f: &Function, layout: &EntryLayout, exit_label: &str) {
    if layout.has_params {
        out.push_str("    ld.param.u64 %rd_in, [p_in];\n");
    }
    out.push_str("    ld.param.u64 %rd_out, [p_out];\n");
    if layout.has_slots {
        out.push_str("    ld.param.u64 %rd_slots, [p_slots];\n");
    }
    out.push_str("    ld.param.u32 %r_n, [p_n];\n");

    out.push_str("    mov.u32 %r_tid, %tid.x;\n");
    out.push_str("    mov.u32 %r_ctaid, %ctaid.x;\n");
    out.push_str("    mov.u32 %r_ntid, %ntid.x;\n");
    out.push_str("    mul.lo.u32 %r_idx, %r_ctaid, %r_ntid;\n");
    out.push_str("    add.u32 %r_idx, %r_idx, %r_tid;\n");

    out.push_str("    setp.ge.u32 %p_guard, %r_idx, %r_n;\n");
    let _ = writeln!(out, "    @%p_guard bra {exit_label};");

    if layout.has_params {
        let _ = writeln!(
            out,
            "    mul.wide.u32 %rd_off, %r_idx, {};",
            layout.param_count
        );
        out.push_str("    shl.b64 %rd_off, %rd_off, 2;\n");
        out.push_str("    add.s64 %rd_row_in, %rd_in, %rd_off;\n");
        for (i, param) in f.params.iter().enumerate() {
            let offset = (i as u64) * 4;
            let _ = writeln!(out, "    add.s64 %rd_addr, %rd_row_in, {offset};");
            let _ = writeln!(out, "    ld.global.f32 %v{}, [%rd_addr];", param.0);
        }
    }

    if layout.has_slots {
        let _ = writeln!(
            out,
            "    mul.wide.u32 %rd_off, %r_idx, {};",
            layout.slot_count
        );
        out.push_str("    shl.b64 %rd_off, %rd_off, 2;\n");
        out.push_str("    add.s64 %rd_row_slots, %rd_slots, %rd_off;\n");
    }
}

fn emit_inst(out: &mut String, inst: &Inst) -> Result<(), BackendError> {
    match inst {
        Inst::Const { dst, value } => {
            let _ = writeln!(out, "    mov.f32 %v{}, 0f{:08X};", dst.0, value.to_bits());
        }
        Inst::FAdd { dst, lhs, rhs } => {
            let _ = writeln!(out, "    add.f32 %v{}, %v{}, %v{};", dst.0, lhs.0, rhs.0);
        }
        Inst::FMul { dst, lhs, rhs } => {
            let _ = writeln!(out, "    mul.f32 %v{}, %v{}, %v{};", dst.0, lhs.0, rhs.0);
        }
        Inst::FDiv { dst, lhs, rhs } => {
            let _ = writeln!(out, "    div.rn.f32 %v{}, %v{}, %v{};", dst.0, lhs.0, rhs.0);
        }
        Inst::FSqrt { dst, src } => {
            let _ = writeln!(out, "    sqrt.rn.f32 %v{}, %v{};", dst.0, src.0);
        }
        Inst::FSin { dst, src } => {
            let _ = writeln!(out, "    sin.approx.f32 %v{}, %v{};", dst.0, src.0);
        }
        Inst::FCos { dst, src } => {
            let _ = writeln!(out, "    cos.approx.f32 %v{}, %v{};", dst.0, src.0);
        }
        Inst::Load { dst, slot } => {
            let offset = u64::from(*slot) * 4;
            let _ = writeln!(out, "    add.s64 %rd_addr, %rd_row_slots, {offset};");
            let _ = writeln!(out, "    ld.global.f32 %v{}, [%rd_addr];", dst.0);
        }
        Inst::Store { src, slot } => {
            let offset = u64::from(*slot) * 4;
            let _ = writeln!(out, "    add.s64 %rd_addr, %rd_row_slots, {offset};");
            let _ = writeln!(out, "    st.global.f32 [%rd_addr], %v{};", src.0);
        }
        other => {
            return Err(BackendError::UnsupportedInst(format!("{other:?}")));
        }
    }
    Ok(())
}

fn emit_epilogue(out: &mut String, f: &Function, exit_label: &str) {
    out.push_str("    mul.wide.u32 %rd_off, %r_idx, 4;\n");
    out.push_str("    add.s64 %rd_addr, %rd_out, %rd_off;\n");
    if let Some(ret) = f.ret {
        let _ = writeln!(out, "    st.global.f32 [%rd_addr], %v{};", ret.0);
    } else {
        out.push_str("    mov.f32 %f_zero, 0f00000000;\n");
        out.push_str("    st.global.f32 [%rd_addr], %f_zero;\n");
    }
    let _ = writeln!(out, "{exit_label}:");
    out.push_str("    ret;\n");
}

fn sanitize_name(name: &str) -> Result<String, BackendError> {
    if name.is_empty() {
        return Err(BackendError::EmitFailed(
            "function name must not be empty".to_string(),
        ));
    }
    let mut result = String::with_capacity(name.len() + 1);
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            result.push(c);
        } else {
            result.push('_');
        }
    }
    if result.is_empty() {
        return Err(BackendError::EmitFailed(
            "function name cannot be sanitized to a PTX identifier".to_string(),
        ));
    }
    let starts_valid =
        matches!(result.chars().next(), Some(c) if c.is_ascii_alphabetic() || c == '_');
    if !starts_valid || is_ptx_keyword(&result) {
        result.insert(0, '_');
    }
    Ok(result)
}

fn unique_entry_name(base: &str, used: &mut BTreeSet<String>) -> Result<String, BackendError> {
    if used.insert(base.to_string()) {
        return Ok(base.to_string());
    }
    let max_suffix = (MAX_FUNCTIONS as u32).saturating_add(1);
    for suffix in 2u32..=max_suffix {
        let candidate = format!("{base}_{suffix}");
        if used.insert(candidate.clone()) {
            return Ok(candidate);
        }
    }
    Err(BackendError::EmitFailed(format!(
        "cannot allocate a unique PTX entry name for {base:?}"
    )))
}

fn is_ptx_keyword(name: &str) -> bool {
    matches!(
        name,
        "abs"
            | "activemask"
            | "add"
            | "address_size"
            | "and"
            | "applypriority"
            | "atom"
            | "bar"
            | "bfe"
            | "bfi"
            | "bfind"
            | "bra"
            | "breakpoint"
            | "brev"
            | "call"
            | "clz"
            | "const"
            | "copysign"
            | "cos"
            | "cvt"
            | "discard"
            | "div"
            | "entry"
            | "ex2"
            | "exit"
            | "extern"
            | "f32"
            | "f64"
            | "false"
            | "fma"
            | "func"
            | "global"
            | "in"
            | "issap"
            | "ld"
            | "lg2"
            | "local"
            | "lop3"
            | "mad"
            | "mad24"
            | "match"
            | "max"
            | "membar"
            | "min"
            | "mov"
            | "mul"
            | "mul24"
            | "nanosleep"
            | "neg"
            | "nop"
            | "not"
            | "or"
            | "out"
            | "param"
            | "pmevent"
            | "popc"
            | "prmt"
            | "prefetch"
            | "pred"
            | "pthread"
            | "rcp"
            | "red"
            | "reg"
            | "rem"
            | "ret"
            | "rsqrt"
            | "sad"
            | "selp"
            | "set"
            | "setp"
            | "shl"
            | "shfl"
            | "shr"
            | "sin"
            | "sqrt"
            | "static"
            | "sub"
            | "surf"
            | "target"
            | "tex"
            | "trap"
            | "true"
            | "u32"
            | "u64"
            | "version"
            | "visible"
            | "vote"
            | "xor"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga_backend::backend::Backend;
    use crate::ga_backend::ir::{BladeMask, GaType, Signature, Value};

    fn emit_text(module: &Module) -> String {
        let bytes = emit_ptx(module).expect("PTX emission must succeed");
        String::from_utf8(bytes).expect("PTX must be valid UTF-8")
    }

    fn entry_names(text: &str) -> Vec<String> {
        text.lines()
            .filter_map(|line| {
                line.strip_prefix(".visible .entry ")
                    .map(|rest| rest.trim_end_matches('(').to_string())
            })
            .collect()
    }

    fn is_valid_ptx_identifier(name: &str) -> bool {
        let mut chars = name.chars();
        match chars.next() {
            Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
            _ => return false,
        }
        chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
    }

    fn scalar_fixture() -> Module {
        let f = Function::new(
            "mix",
            vec![Value(10), Value(11)],
            vec![
                Inst::Const {
                    dst: Value(1),
                    value: 2.0,
                },
                Inst::Load {
                    dst: Value(2),
                    slot: 0,
                },
                Inst::Load {
                    dst: Value(3),
                    slot: 2,
                },
                Inst::FAdd {
                    dst: Value(4),
                    lhs: Value(10),
                    rhs: Value(11),
                },
                Inst::FMul {
                    dst: Value(5),
                    lhs: Value(4),
                    rhs: Value(1),
                },
                Inst::FDiv {
                    dst: Value(6),
                    lhs: Value(5),
                    rhs: Value(2),
                },
                Inst::FSqrt {
                    dst: Value(7),
                    src: Value(6),
                },
                Inst::FSin {
                    dst: Value(8),
                    src: Value(7),
                },
                Inst::FCos {
                    dst: Value(9),
                    src: Value(8),
                },
                Inst::Store {
                    src: Value(9),
                    slot: 2,
                },
                Inst::FAdd {
                    dst: Value(12),
                    lhs: Value(9),
                    rhs: Value(3),
                },
            ],
            Some(Value(12)),
        );
        Module::new(vec![f])
    }

    fn add_one_fixture() -> Module {
        let f = Function::new(
            "add_one",
            vec![Value(0)],
            vec![
                Inst::Const {
                    dst: Value(1),
                    value: 1.0,
                },
                Inst::FAdd {
                    dst: Value(2),
                    lhs: Value(0),
                    rhs: Value(1),
                },
            ],
            Some(Value(2)),
        );
        Module::new(vec![f])
    }

    #[test]
    fn golden_scalar_ir_has_kernel_abi_and_ops() {
        let text = emit_text(&scalar_fixture());

        assert!(text.starts_with(".version 8.0\n.target sm_80\n.address_size 64\n\n"));
        assert!(text.contains(".visible .entry mix("));
        assert!(text.contains("    .param .u64 p_in,\n"));
        assert!(text.contains("    .param .u64 p_out,\n"));
        assert!(text.contains("    .param .u64 p_slots,\n"));
        assert!(text.contains("    .param .u32 p_n\n"));

        assert!(text.contains("    .reg .pred %p_guard;\n"));
        assert!(text.contains("    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %r_idx, %r_n;\n"));
        assert!(text.contains(
            ".reg .u64 %rd_in, %rd_out, %rd_slots, %rd_row_in, %rd_row_slots, %rd_off, %rd_addr;"
        ));
        assert!(text.contains(
            "    .reg .f32 %v1, %v2, %v3, %v4, %v5, %v6, %v7, %v8, %v9, %v10, %v11, %v12;\n"
        ));

        assert!(text.contains("    ld.param.u64 %rd_in, [p_in];\n"));
        assert!(text.contains("    ld.param.u64 %rd_out, [p_out];\n"));
        assert!(text.contains("    ld.param.u64 %rd_slots, [p_slots];\n"));
        assert!(text.contains("    ld.param.u32 %r_n, [p_n];\n"));

        assert!(text.contains("    mov.u32 %r_tid, %tid.x;\n"));
        assert!(text.contains("    mov.u32 %r_ctaid, %ctaid.x;\n"));
        assert!(text.contains("    mov.u32 %r_ntid, %ntid.x;\n"));
        assert!(text.contains("    mul.lo.u32 %r_idx, %r_ctaid, %r_ntid;\n"));
        assert!(text.contains("    add.u32 %r_idx, %r_idx, %r_tid;\n"));
        assert!(text.contains("    setp.ge.u32 %p_guard, %r_idx, %r_n;\n"));
        assert!(text.contains("    @%p_guard bra L_f0_EXIT;\n"));

        // Param row stride: param_count = 2, offsets 0 and 4 bytes.
        assert!(text.contains("    mul.wide.u32 %rd_off, %r_idx, 2;\n"));
        assert!(text.contains("    add.s64 %rd_addr, %rd_row_in, 0;\n"));
        assert!(text.contains("    ld.global.f32 %v10, [%rd_addr];\n"));
        assert!(text.contains("    add.s64 %rd_addr, %rd_row_in, 4;\n"));
        assert!(text.contains("    ld.global.f32 %v11, [%rd_addr];\n"));
        assert!(text.contains("    shl.b64 %rd_off, %rd_off, 2;\n"));

        // Slot row stride: max slot 2 => slot_count = 3, byte offsets 0 and 8.
        assert!(text.contains("    mul.wide.u32 %rd_off, %r_idx, 3;\n"));
        assert!(text.contains("    add.s64 %rd_addr, %rd_row_slots, 0;\n"));
        assert!(text.contains("    add.s64 %rd_addr, %rd_row_slots, 8;\n"));

        assert!(text.contains("    mov.f32 %v1, 0f40000000;\n"));
        assert!(text.contains("    add.f32 %v4, %v10, %v11;\n"));
        assert!(text.contains("    mul.f32 %v5, %v4, %v1;\n"));
        assert!(text.contains("    div.rn.f32 %v6, %v5, %v2;\n"));
        assert!(text.contains("    sqrt.rn.f32 %v7, %v6;\n"));
        assert!(text.contains("    sin.approx.f32 %v8, %v7;\n"));
        assert!(text.contains("    cos.approx.f32 %v9, %v8;\n"));
        assert!(text.contains("    ld.global.f32 %v2, [%rd_addr];\n"));
        assert!(text.contains("    ld.global.f32 %v3, [%rd_addr];\n"));
        assert!(text.contains("    st.global.f32 [%rd_addr], %v9;\n"));

        // Result store uses p_out + idx*4.
        assert!(text.contains("    mul.wide.u32 %rd_off, %r_idx, 4;\n"));
        assert!(text.contains("    add.s64 %rd_addr, %rd_out, %rd_off;\n"));
        assert!(text.contains("    st.global.f32 [%rd_addr], %v12;\n"));
        assert!(text.ends_with("L_f0_EXIT:\n    ret;\n}\n\n"));

        // No legacy/invalid symbols.
        assert!(!text.contains(".func"));
        assert!(!text.contains("[slots"));
        assert!(!text.contains("[in]"));
        assert!(!text.contains("[out]"));
        assert!(!text.contains("slots +"));

        // Guard precedes any global load; computations precede the result store.
        let guard_pos = text.find("setp.ge.u32").expect("guard");
        let branch_pos = text.find("@%p_guard bra").expect("branch");
        let first_load_pos = text.find("ld.global.f32").expect("param/slot load");
        let result_pos = text
            .find("add.s64 %rd_addr, %rd_out, %rd_off;")
            .expect("out addr");
        assert!(guard_pos < branch_pos);
        assert!(branch_pos < first_load_pos);
        assert!(first_load_pos < result_pos);
    }

    #[test]
    fn golden_exact_text_for_add_one() {
        let text = emit_text(&add_one_fixture());
        let expected = "\
.version 8.0
.target sm_80
.address_size 64

.visible .entry add_one(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u64 p_slots,
    .param .u32 p_n
)
{
    .reg .pred %p_guard;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %r_idx, %r_n;
    .reg .u64 %rd_in, %rd_out, %rd_row_in, %rd_off, %rd_addr;
    .reg .f32 %v0, %v1, %v2;
    ld.param.u64 %rd_in, [p_in];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u32 %r_n, [p_n];
    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mul.lo.u32 %r_idx, %r_ctaid, %r_ntid;
    add.u32 %r_idx, %r_idx, %r_tid;
    setp.ge.u32 %p_guard, %r_idx, %r_n;
    @%p_guard bra L_f0_EXIT;
    mul.wide.u32 %rd_off, %r_idx, 1;
    shl.b64 %rd_off, %rd_off, 2;
    add.s64 %rd_row_in, %rd_in, %rd_off;
    add.s64 %rd_addr, %rd_row_in, 0;
    ld.global.f32 %v0, [%rd_addr];
    mov.f32 %v1, 0f3F800000;
    add.f32 %v2, %v0, %v1;
    mul.wide.u32 %rd_off, %r_idx, 4;
    add.s64 %rd_addr, %rd_out, %rd_off;
    st.global.f32 [%rd_addr], %v2;
L_f0_EXIT:
    ret;
}

";
        assert_eq!(text, expected);
    }

    #[test]
    fn no_slots_does_not_touch_slots_pointer_or_global_loads() {
        const_only_fixture_checks();
        // Parameterless, slotless function: no global loads at all.
        let f = Function::new(
            "pure",
            vec![],
            vec![
                Inst::Const {
                    dst: Value(1),
                    value: 3.5,
                },
                Inst::FAdd {
                    dst: Value(2),
                    lhs: Value(1),
                    rhs: Value(1),
                },
            ],
            Some(Value(2)),
        );
        let text = emit_text(&Module::new(vec![f]));
        assert!(!text.contains("[p_in]"));
        assert!(!text.contains("[p_slots]"));
        assert!(!text.contains("%rd_in"));
        assert!(!text.contains("%rd_slots"));
        assert!(!text.contains("%rd_row_in"));
        assert!(!text.contains("%rd_row_slots"));
        assert!(!text.contains("ld.global.f32"));
        // Only the output store remains.
        assert_eq!(text.matches("st.global.f32").count(), 1);
        assert!(text.contains("st.global.f32 [%rd_addr], %v2;"));
    }

    fn const_only_fixture_checks() {
        // A function with params but no slots still loads parameters via
        // `ld.global.f32`, but must not touch `p_slots`.
        let text = emit_text(&add_one_fixture());
        assert!(!text.contains("[p_slots]"));
        assert!(!text.contains("%rd_slots"));
        assert!(!text.contains("%rd_row_slots"));
        assert!(text.contains("[p_in]"));
    }

    #[test]
    fn ret_none_stores_deterministic_zero() {
        let f = Function::new("void_kernel", vec![], vec![], None);
        let module = Module::new(vec![f]);
        let text = emit_text(&module);
        assert!(text.contains("    .reg .f32 %f_zero;\n"));
        assert!(text.contains("    mov.f32 %f_zero, 0f00000000;\n"));
        assert!(text.contains("    st.global.f32 [%rd_addr], %f_zero;\n"));
        // No inputs and no slots: neither p_in nor p_slots is read.
        assert!(!text.contains("[p_in]"));
        assert!(!text.contains("[p_slots]"));
        assert!(!text.contains("ld.global.f32"));
        // Deterministic repeat.
        assert_eq!(
            emit_ptx(&module).expect("emit"),
            emit_ptx(&module).expect("emit")
        );
    }

    #[test]
    fn slot_count_uses_max_referenced_slot_plus_one() {
        let f = Function::new(
            "store_slot_one",
            vec![],
            vec![
                Inst::Const {
                    dst: Value(1),
                    value: 1.0,
                },
                Inst::Store {
                    src: Value(1),
                    slot: 1,
                },
            ],
            None,
        );
        let text = emit_text(&Module::new(vec![f]));
        // max slot 1 => slot_count 2; byte offset 4.
        assert!(text.contains("    mul.wide.u32 %rd_off, %r_idx, 2;\n"));
        assert!(text.contains("    add.s64 %rd_addr, %rd_row_slots, 4;\n"));
        assert!(text.contains("    st.global.f32 [%rd_addr], %v1;\n"));
        assert!(!text.contains("ld.global.f32"));

        let f0 = Function::new(
            "store_slot_zero",
            vec![],
            vec![
                Inst::Const {
                    dst: Value(1),
                    value: 1.0,
                },
                Inst::Store {
                    src: Value(1),
                    slot: 0,
                },
            ],
            None,
        );
        let text0 = emit_text(&Module::new(vec![f0]));
        assert!(text0.contains("    mul.wide.u32 %rd_off, %r_idx, 1;\n"));
        assert!(text0.contains("    add.s64 %rd_addr, %rd_row_slots, 0;\n"));
        assert!(!text0.contains("ld.global.f32"));
    }

    #[test]
    fn multiple_functions_have_distinct_entries_and_labels() {
        let m1 = Function::new(
            "first",
            vec![],
            vec![Inst::Const {
                dst: Value(1),
                value: 0.25,
            }],
            Some(Value(1)),
        );
        let m2 = Function::new(
            "second",
            vec![Value(5)],
            vec![Inst::Store {
                src: Value(5),
                slot: 0,
            }],
            None,
        );
        let text = emit_text(&Module::new(vec![m1, m2]));
        let names = entry_names(&text);
        assert_eq!(names, vec!["first".to_string(), "second".to_string()]);
        assert_eq!(text.matches(".visible .entry ").count(), 2);
        assert!(text.contains("L_f0_EXIT:\n    ret;\n}\n\n.visible .entry second("));
        assert!(text.contains("L_f1_EXIT:\n    ret;\n}\n\n"));
        assert!(!text.contains(".func"));
        // First function has no slots, second has slots.
        let first_part = text.split(".visible .entry second(").next().expect("split");
        let second_part = text.split(".visible .entry second(").nth(1).expect("split");
        assert!(!first_part.contains("[p_slots]"));
        assert!(second_part.contains("ld.param.u64 %rd_slots, [p_slots];"));
    }

    #[test]
    fn sanitizes_names_and_deduplicates_deterministically() {
        let mk = |name: &str| Function::new(name, vec![], vec![], None);
        let module = Module::new(vec![
            mk("a-b"),
            mk("a_b"),
            mk("a.b"),
            mk("9lives"),
            mk("функция"),
            mk("ret"),
        ]);
        let text = emit_text(&module);
        let names = entry_names(&text);
        assert_eq!(names.len(), 6);
        assert_eq!(names[0], "a_b");
        assert_eq!(names[1], "a_b_2");
        assert_eq!(names[2], "a_b_3");
        assert_eq!(names[3], "_9lives");
        assert_eq!(names[4], "_______");
        assert_eq!(names[5], "_ret");

        let unique: BTreeSet<&String> = names.iter().collect();
        assert_eq!(unique.len(), names.len());
        for name in &names {
            assert!(
                is_valid_ptx_identifier(name),
                "entry name must be a valid PTX identifier: {name:?}"
            );
            assert!(
                !is_ptx_keyword(name),
                "entry name must not be a PTX keyword: {name:?}"
            );
        }
    }

    #[test]
    fn invalid_modules_and_names_return_typed_errors() {
        // Empty function name.
        let empty = Module::new(vec![Function::new("", vec![], vec![], None)]);
        let err = emit_ptx(&empty).expect_err("empty name must fail");
        assert!(matches!(err, BackendError::EmitFailed(_)));
        assert_eq!(err.variant_key(), "EmitFailed");

        // Over-long name.
        let long = Module::new(vec![Function::new("a".repeat(257), vec![], vec![], None)]);
        assert!(matches!(emit_ptx(&long), Err(BackendError::EmitFailed(_))));

        // Duplicate raw names are rejected by module validation.
        let dup = Module::new(vec![
            Function::new("same", vec![], vec![], None),
            Function::new("same", vec![], vec![], None),
        ]);
        assert!(matches!(emit_ptx(&dup), Err(BackendError::EmitFailed(_))));

        // Non-finite constant.
        let non_finite = Module::new(vec![Function::new(
            "nan",
            vec![],
            vec![Inst::Const {
                dst: Value(1),
                value: f32::NAN,
            }],
            None,
        )]);
        assert!(matches!(
            emit_ptx(&non_finite),
            Err(BackendError::EmitFailed(_))
        ));

        // Undefined operand.
        let undefined = Module::new(vec![Function::new(
            "bad",
            vec![],
            vec![Inst::FAdd {
                dst: Value(1),
                lhs: Value(2),
                rhs: Value(3),
            }],
            None,
        )]);
        assert!(matches!(
            emit_ptx(&undefined),
            Err(BackendError::EmitFailed(_))
        ));

        // Undefined ret.
        let bad_ret = Module::new(vec![Function::new(
            "bad_ret",
            vec![],
            vec![],
            Some(Value(1)),
        )]);
        assert!(matches!(
            emit_ptx(&bad_ret),
            Err(BackendError::EmitFailed(_))
        ));
    }

    #[test]
    fn ga_ops_are_lowered_before_emission() {
        let full_pga = GaType {
            sig: Signature::PGA3D,
            mask: BladeMask::full(4).expect("mask"),
        };
        let geom = Module::new(vec![Function::new(
            "ga_geom",
            vec![Value(10), Value(11)],
            vec![Inst::GeomMul {
                dst: Value(1),
                ty: full_pga,
                lhs: Value(10),
                rhs: Value(11),
            }],
            Some(Value(1)),
        )]);
        let text = emit_text(&geom);
        assert!(text.contains(".visible .entry ga_geom("));
        assert!(text.contains("mul.f32"));
        assert!(text.contains("add.f32"));
        assert!(!text.contains("GeomMul"));
        assert!(!text.contains(".func"));
        assert!(text.contains("st.global.f32 [%rd_addr], %v"));

        let sandwich = Module::new(vec![Function::new(
            "ga_sandwich",
            vec![Value(10), Value(11)],
            vec![Inst::Sandwich {
                dst: Value(1),
                ty: full_pga,
                m: Value(10),
                a: Value(11),
            }],
            Some(Value(1)),
        )]);
        let text_sandwich = emit_text(&sandwich);
        assert!(text_sandwich.contains(".visible .entry ga_sandwich("));
        assert!(text_sandwich.contains("mul.f32"));
        assert!(text_sandwich.contains("add.f32"));
        assert!(!text_sandwich.contains("Sandwich"));

        let small = Signature::new(2, 0, 0).expect("signature");
        let ty_small = GaType {
            sig: small,
            mask: BladeMask::full(2).expect("mask"),
        };
        let exp = Module::new(vec![Function::new(
            "ga_exp",
            vec![Value(7)],
            vec![Inst::Exp {
                dst: Value(1),
                ty: ty_small,
                src: Value(7),
            }],
            Some(Value(1)),
        )]);
        let text_exp = emit_text(&exp);
        assert!(text_exp.contains(".visible .entry ga_exp("));
        assert!(text_exp.contains("mul.f32"));
        assert!(text_exp.contains("add.f32"));
        assert!(!text_exp.contains("Exp"));
    }

    #[test]
    fn leftover_ga_instruction_is_rejected_as_unsupported() {
        let full = GaType {
            sig: Signature::PGA3D,
            mask: BladeMask::full(4).expect("mask"),
        };
        let f = Function::new(
            "raw_ga",
            vec![Value(1), Value(2)],
            vec![Inst::GeomMul {
                dst: Value(3),
                ty: full,
                lhs: Value(1),
                rhs: Value(2),
            }],
            None,
        );
        let mut out = String::new();
        let mut used = BTreeSet::new();
        let err =
            emit_entry(&mut out, 0, &f, &mut used).expect_err("unlowered GA must be rejected");
        assert!(matches!(err, BackendError::UnsupportedInst(_)));
        assert_eq!(err.variant_key(), "UnsupportedInst");
    }

    #[test]
    fn lowering_limit_error_maps_to_lowering_failed() {
        let full = GaType {
            sig: Signature::PGA3D,
            mask: BladeMask::full(4).expect("mask"),
        };
        // A high SSA id exhausts the lowering value counter.
        let f = Function::new(
            "too_many_values",
            vec![Value(u32::MAX)],
            vec![Inst::GeomMul {
                dst: Value(1),
                ty: full,
                lhs: Value(u32::MAX),
                rhs: Value(u32::MAX),
            }],
            None,
        );
        let module = Module::new(vec![f]);
        let err = emit_ptx(&module).expect_err("lowering limit must fail");
        assert!(matches!(err, BackendError::LoweringFailed(_)));
        assert_eq!(err.variant_key(), "LoweringFailed");
    }

    #[test]
    fn deterministic_bytes_and_backend_trait() {
        let module = scalar_fixture();
        let before = module.clone();
        let first = emit_ptx(&module).expect("emit");
        let second = emit_ptx(&module).expect("emit");
        let third = NvptxBackend.emit(&module).expect("backend emit");
        assert_eq!(first, second);
        assert_eq!(first, third);
        assert_eq!(module, before, "emission must not mutate the module");
        assert_eq!(NvptxBackend.name(), "nvptx");
    }

    #[test]
    fn structural_labels_are_defined_and_registers_declared() {
        let text = emit_text(&scalar_fixture());
        let mut labels: BTreeSet<&str> = BTreeSet::new();
        for line in text.lines() {
            if let Some(label) = line.strip_suffix(':') {
                labels.insert(label.trim());
            }
        }
        assert!(labels.contains("L_f0_EXIT"));
        for line in text.lines() {
            if let Some(rest) = line.trim().strip_prefix("@%p_guard bra ") {
                let target = rest.trim_end_matches(';').trim();
                assert!(
                    labels.contains(target),
                    "branch target {target} must be defined"
                );
            }
        }

        // All `%v<id>` registers used in the body are declared in the .reg line.
        let reg_line = text
            .lines()
            .find(|line| line.trim_start().starts_with(".reg .f32 "))
            .expect("f32 reg declaration");
        for token in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '%')) {
            if let Some(id) = token.strip_prefix("%v") {
                assert!(
                    reg_line.contains(&format!("%v{id}")),
                    "register %v{id} must be declared"
                );
            }
        }
    }

    #[test]
    fn benchmark_smoke_emit_without_instant() {
        let module = scalar_fixture();
        let baseline = emit_ptx(&module).expect("baseline emit");
        assert!(!baseline.is_empty());
        for _ in 0..64 {
            let bytes = emit_ptx(&module).expect("repeated emit");
            assert_eq!(bytes, baseline);
        }
        assert!(baseline.starts_with(b".version 8.0"));
    }

    #[test]
    fn entry_name_helper_matches_emitted_entries() {
        let mk = |name: &str| Function::new(name, vec![], vec![], None);
        let module = Module::new(vec![
            mk("a-b"),
            mk("a_b"),
            mk("a.b"),
            mk("9lives"),
            mk("функция"),
            mk("ret"),
        ]);
        let text = emit_text(&module);
        let names = entry_names(&text);
        let lowered = lower_ga_ops(&module).expect("lowering");
        for (index, expected) in names.iter().enumerate() {
            let got = entry_name_for_index(&lowered, index).expect("helper name");
            assert_eq!(&got, expected);
        }
        let out_of_range = entry_name_for_index(&lowered, names.len());
        assert!(matches!(out_of_range, Err(BackendError::EmitFailed(_))));
    }
}
