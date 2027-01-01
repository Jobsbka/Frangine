//! Safe CPU backend: compact deterministic bytecode (no unsafe).
//!
//! The backend itself emits `3TBC` bytecode; execution is performed by the safe
//! interpreter in `ga_backend::runtime`. The runtime provides a deterministic
//! batch path using platform SIMD lane kernels through safe wrappers in
//! `platform_simd` (AVX2 8-lane when runtime-detected, SSE2/NEON 4-lane, with
//! deterministic 4-lane/scalar tails and scalar fallback) and optional
//! scoped-thread parallel execution of the same bytecode (see
//! [`MAX_BATCH_ITEMS`], [`MAX_BATCH_WORKERS`]). `uses_simd` is true exactly
//! when the platform exposes a real SIMD path; the emitted bytecode format
//! remains unchanged.

use crate::ga_backend::backend::BackendError;
use crate::ga_backend::ir::{Inst, Module};
use crate::ga_backend::lower::{lower_ga_ops, LowerError};

/// Bytecode magic header (`3TBC`).
pub const MAGIC: [u8; 4] = *b"3TBC";
/// Bytecode format version.
pub const VERSION: u16 = 1;

/// Maximum number of independent input sets in one CPU batch call.
pub const MAX_BATCH_ITEMS: usize = crate::ga_backend::runtime::MAX_BATCH_ITEMS;
/// Maximum number of worker threads for parallel CPU batch execution.
pub const MAX_BATCH_WORKERS: usize = crate::ga_backend::runtime::MAX_BATCH_WORKERS;

/// Safe CPU backend emitting compact bytecode.
pub struct CpuSimdBackend;

impl crate::ga_backend::backend::Backend for CpuSimdBackend {
    fn name(&self) -> &'static str {
        "cpu-simd"
    }

    fn emit(&self, module: &Module) -> Result<Vec<u8>, BackendError> {
        encode_module(module)
    }
}

/// Decoded instruction.
#[derive(Clone, Debug, PartialEq)]
pub enum DecodedInst {
    /// Constant load into a register.
    Const {
        /// Destination register id.
        dst: u32,
        /// Constant value.
        value: f32,
    },
    /// Floating point addition.
    FAdd {
        /// Destination register id.
        dst: u32,
        /// Left operand register id.
        lhs: u32,
        /// Right operand register id.
        rhs: u32,
    },
    /// Floating point multiplication.
    FMul {
        /// Destination register id.
        dst: u32,
        /// Left operand register id.
        lhs: u32,
        /// Right operand register id.
        rhs: u32,
    },
    /// Floating point division.
    FDiv {
        /// Destination register id.
        dst: u32,
        /// Left operand register id.
        lhs: u32,
        /// Right operand register id.
        rhs: u32,
    },
    /// Floating point square root.
    FSqrt {
        /// Destination register id.
        dst: u32,
        /// Source register id.
        src: u32,
    },
    /// Floating point sine.
    FSin {
        /// Destination register id.
        dst: u32,
        /// Source register id.
        src: u32,
    },
    /// Floating point cosine.
    FCos {
        /// Destination register id.
        dst: u32,
        /// Source register id.
        src: u32,
    },
    /// Load from a memory slot.
    Load {
        /// Destination register id.
        dst: u32,
        /// Memory slot index.
        slot: u32,
    },
    /// Store to a memory slot.
    Store {
        /// Source register id.
        src: u32,
        /// Memory slot index.
        slot: u32,
    },
}

/// Decoded function.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedFunction {
    /// Function name.
    pub name: String,
    /// Parameter register ids.
    pub params: Vec<u32>,
    /// Instructions in execution order.
    pub insts: Vec<DecodedInst>,
    /// Optional return register id.
    pub ret: Option<u32>,
}

/// Decoded module.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedModule {
    /// Functions in bytecode order.
    pub functions: Vec<DecodedFunction>,
}

/// Encode a module to bytecode.
pub fn encode_module(module: &Module) -> Result<Vec<u8>, BackendError> {
    module
        .validate()
        .map_err(|e| BackendError::EmitFailed(e.to_string()))?;
    let lowered = lower_ga_ops(module).map_err(|e| match e {
        LowerError::Ir(ir) => BackendError::LoweringFailed(ir.to_string()),
        other => BackendError::LoweringFailed(other.to_string()),
    })?;
    for f in &lowered.functions {
        for inst in &f.insts {
            if inst.is_ga() {
                return Err(BackendError::UnsupportedInst(format!("{inst:?}")));
            }
        }
    }

    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(&MAGIC);
    push_u16(&mut buf, VERSION);
    push_u16(&mut buf, 0);
    push_u32(&mut buf, lowered.functions.len() as u32);

    for f in &lowered.functions {
        push_string(&mut buf, &f.name);
        push_u32(&mut buf, f.params.len() as u32);
        for p in &f.params {
            push_u32(&mut buf, p.0);
        }
        push_u32(&mut buf, f.insts.len() as u32);
        for inst in &f.insts {
            encode_inst(&mut buf, inst)?;
        }
        match f.ret {
            Some(v) => push_u32(&mut buf, v.0),
            None => push_u32(&mut buf, u32::MAX),
        }
    }
    Ok(buf)
}

fn encode_inst(buf: &mut Vec<u8>, inst: &Inst) -> Result<(), BackendError> {
    match inst {
        Inst::Const { dst, value } => {
            buf.push(1);
            push_u32(buf, dst.0);
            push_f32(buf, *value);
        }
        Inst::FAdd { dst, lhs, rhs } => {
            buf.push(2);
            push_u32(buf, dst.0);
            push_u32(buf, lhs.0);
            push_u32(buf, rhs.0);
        }
        Inst::FMul { dst, lhs, rhs } => {
            buf.push(3);
            push_u32(buf, dst.0);
            push_u32(buf, lhs.0);
            push_u32(buf, rhs.0);
        }
        Inst::FDiv { dst, lhs, rhs } => {
            buf.push(4);
            push_u32(buf, dst.0);
            push_u32(buf, lhs.0);
            push_u32(buf, rhs.0);
        }
        Inst::FSqrt { dst, src } => {
            buf.push(5);
            push_u32(buf, dst.0);
            push_u32(buf, src.0);
        }
        Inst::FSin { dst, src } => {
            buf.push(6);
            push_u32(buf, dst.0);
            push_u32(buf, src.0);
        }
        Inst::FCos { dst, src } => {
            buf.push(7);
            push_u32(buf, dst.0);
            push_u32(buf, src.0);
        }
        Inst::Load { dst, slot } => {
            buf.push(8);
            push_u32(buf, dst.0);
            push_u32(buf, *slot);
        }
        Inst::Store { src, slot } => {
            buf.push(9);
            push_u32(buf, src.0);
            push_u32(buf, *slot);
        }
        other => {
            return Err(BackendError::UnsupportedInst(format!("{other:?}")));
        }
    }
    Ok(())
}

fn decode_impl(bytes: &[u8]) -> Result<DecodedModule, String> {
    if bytes.len() < 12 {
        return Err("bytecode too short".into());
    }
    if bytes[0..4] != MAGIC {
        return Err("bad magic".into());
    }
    let mut cur = 4usize;
    let version = read_u16(bytes, &mut cur)?;
    if version != VERSION {
        return Err(format!("unsupported version {version}"));
    }
    let _reserved = read_u16(bytes, &mut cur)?;
    let func_count = read_u32(bytes, &mut cur)? as usize;
    if func_count > 256 {
        return Err("too many functions".into());
    }
    let mut functions = Vec::with_capacity(func_count);
    for _ in 0..func_count {
        functions.push(read_decoded_function(bytes, &mut cur)?);
    }
    if cur != bytes.len() {
        return Err("trailing bytes".into());
    }
    Ok(DecodedModule { functions })
}

fn read_decoded_function(bytes: &[u8], cur: &mut usize) -> Result<DecodedFunction, String> {
    let name = read_string(bytes, cur)?;
    if name.chars().count() > 256 {
        return Err("function name too long".into());
    }
    let param_count = read_u32(bytes, cur)? as usize;
    if param_count > 256 {
        return Err("too many params".into());
    }
    let mut params = Vec::with_capacity(param_count);
    for _ in 0..param_count {
        params.push(read_u32(bytes, cur)?);
    }
    let inst_count = read_u32(bytes, cur)? as usize;
    if inst_count > 65_536 {
        return Err("too many instructions".into());
    }
    let mut insts = Vec::with_capacity(inst_count);
    for _ in 0..inst_count {
        insts.push(read_decoded_inst(bytes, cur)?);
    }
    let ret_raw = read_u32(bytes, cur)?;
    let ret = if ret_raw == u32::MAX {
        None
    } else {
        Some(ret_raw)
    };
    Ok(DecodedFunction {
        name,
        params,
        insts,
        ret,
    })
}

fn read_decoded_inst(bytes: &[u8], cur: &mut usize) -> Result<DecodedInst, String> {
    if *cur >= bytes.len() {
        return Err("truncated instruction".into());
    }
    let op = bytes[*cur];
    *cur += 1;
    match op {
        1 => {
            let dst = read_u32(bytes, cur)?;
            let value = read_f32(bytes, cur)?;
            Ok(DecodedInst::Const { dst, value })
        }
        2 => {
            let dst = read_u32(bytes, cur)?;
            let lhs = read_u32(bytes, cur)?;
            let rhs = read_u32(bytes, cur)?;
            Ok(DecodedInst::FAdd { dst, lhs, rhs })
        }
        3 => {
            let dst = read_u32(bytes, cur)?;
            let lhs = read_u32(bytes, cur)?;
            let rhs = read_u32(bytes, cur)?;
            Ok(DecodedInst::FMul { dst, lhs, rhs })
        }
        4 => {
            let dst = read_u32(bytes, cur)?;
            let lhs = read_u32(bytes, cur)?;
            let rhs = read_u32(bytes, cur)?;
            Ok(DecodedInst::FDiv { dst, lhs, rhs })
        }
        5 => {
            let dst = read_u32(bytes, cur)?;
            let src = read_u32(bytes, cur)?;
            Ok(DecodedInst::FSqrt { dst, src })
        }
        6 => {
            let dst = read_u32(bytes, cur)?;
            let src = read_u32(bytes, cur)?;
            Ok(DecodedInst::FSin { dst, src })
        }
        7 => {
            let dst = read_u32(bytes, cur)?;
            let src = read_u32(bytes, cur)?;
            Ok(DecodedInst::FCos { dst, src })
        }
        8 => {
            let dst = read_u32(bytes, cur)?;
            let slot = read_u32(bytes, cur)?;
            Ok(DecodedInst::Load { dst, slot })
        }
        9 => {
            let src = read_u32(bytes, cur)?;
            let slot = read_u32(bytes, cur)?;
            Ok(DecodedInst::Store { src, slot })
        }
        _ => Err(format!("unknown opcode {op}")),
    }
}

// Helpers

fn push_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_bits().to_le_bytes());
}
fn push_string(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    push_u32(buf, bytes.len() as u32);
    buf.extend_from_slice(bytes);
}

fn read_u16(bytes: &[u8], cur: &mut usize) -> Result<u16, String> {
    if *cur + 2 > bytes.len() {
        return Err("unexpected end".into());
    }
    let v = u16::from_le_bytes([bytes[*cur], bytes[*cur + 1]]);
    *cur += 2;
    Ok(v)
}
fn read_u32(bytes: &[u8], cur: &mut usize) -> Result<u32, String> {
    if *cur + 4 > bytes.len() {
        return Err("unexpected end".into());
    }
    let v = u32::from_le_bytes([
        bytes[*cur],
        bytes[*cur + 1],
        bytes[*cur + 2],
        bytes[*cur + 3],
    ]);
    *cur += 4;
    Ok(v)
}
fn read_f32(bytes: &[u8], cur: &mut usize) -> Result<f32, String> {
    let bits = read_u32(bytes, cur)?;
    Ok(f32::from_bits(bits))
}
fn read_string(bytes: &[u8], cur: &mut usize) -> Result<String, String> {
    let len = read_u32(bytes, cur)? as usize;
    if *cur + len > bytes.len() {
        return Err("unexpected end string".into());
    }
    let s =
        std::str::from_utf8(&bytes[*cur..*cur + len]).map_err(|_| "invalid utf8".to_string())?;
    *cur += len;
    Ok(s.to_string())
}

/// Runtime error alias for decode to match runtime module expectations.
pub type RuntimeError = crate::ga_backend::runtime::RuntimeError;

/// Decode bytecode into a decoded module, mapping errors to [`RuntimeError`].
pub fn decode_bytecode(bytes: &[u8]) -> Result<DecodedModule, RuntimeError> {
    decode_impl(bytes).map_err(RuntimeError::InvalidBytecode)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga_backend::ir::*;

    #[test]
    fn magic_and_roundtrip() {
        let f = Function::new(
            "foo",
            vec![],
            vec![
                Inst::Const {
                    dst: Value(1),
                    value: 3.0,
                },
                Inst::Store {
                    src: Value(1),
                    slot: 0,
                },
            ],
            None,
        );
        let m = Module::new(vec![f]);
        let bytes = encode_module(&m).unwrap();
        assert_eq!(&bytes[0..4], &MAGIC);
        let dec = decode_bytecode(&bytes).unwrap();
        assert_eq!(dec.functions.len(), 1);
        assert_eq!(dec.functions[0].name, "foo");
        assert_eq!(dec.functions[0].insts.len(), 2);
    }

    #[test]
    fn bad_magic() {
        let mut bytes = vec![0u8; 12];
        bytes[0..4].copy_from_slice(b"NOPE");
        assert!(decode_bytecode(&bytes).is_err());
    }

    #[test]
    fn bytecode_batch_parity_unrolled_sizes_and_errors() {
        use crate::ga_backend::runtime::{
            execute_bytecode, execute_bytecode_batch, execute_bytecode_batch_parallel, RuntimeError,
        };

        let f = Function::new(
            "mix",
            vec![Value(0), Value(1)],
            vec![
                Inst::Const {
                    dst: Value(2),
                    value: 2.0,
                },
                Inst::FMul {
                    dst: Value(3),
                    lhs: Value(0),
                    rhs: Value(2),
                },
                Inst::FAdd {
                    dst: Value(4),
                    lhs: Value(3),
                    rhs: Value(1),
                },
                Inst::Store {
                    src: Value(4),
                    slot: 0,
                },
            ],
            Some(Value(4)),
        );
        let m = Module::new(vec![f]);
        let bytes = encode_module(&m).unwrap();

        let make_inputs = |n: usize| -> Vec<Vec<f32>> {
            (0..n)
                .map(|i| vec![i as f32 * 0.25 - 3.0, (i % 7) as f32 + 0.5])
                .collect()
        };

        for &n in &[1usize, 3, 4, 7, 8, 9, 15, 32, 512, 2048] {
            let owned = make_inputs(n);
            let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
            let batch = execute_bytecode_batch(&bytes, "mix", &refs).unwrap();
            assert_eq!(batch.len(), n);
            for (idx, item) in batch.iter().enumerate() {
                let scalar = execute_bytecode(&bytes, "mix", &owned[idx]).unwrap();
                assert_eq!(
                    item.return_value.map(f32::to_bits),
                    scalar.return_value.map(f32::to_bits)
                );
                assert_eq!(item.slots.len(), scalar.slots.len());
                for (a, b) in item.slots.iter().zip(&scalar.slots) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }

            let parallel = execute_bytecode_batch_parallel(&bytes, "mix", &refs, 4).unwrap();
            assert_eq!(parallel.len(), n);
            for (idx, item) in parallel.iter().enumerate() {
                assert_eq!(
                    item.return_value.map(f32::to_bits),
                    batch[idx].return_value.map(f32::to_bits)
                );
                for (a, b) in item.slots.iter().zip(&batch[idx].slots) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }

        // Error/order: first failing index wins (arity at index 2).
        let ok = [1.0f32, 2.0];
        let bad = [1.0f32];
        let refs: [&[f32]; 4] = [&ok, &ok, &bad, &ok];
        let err = execute_bytecode_batch(&bytes, "mix", &refs).unwrap_err();
        assert_eq!(
            err,
            RuntimeError::ArityMismatch {
                expected: 2,
                found: 1
            }
        );
        let err_par = execute_bytecode_batch_parallel(&bytes, "mix", &refs, 2).unwrap_err();
        assert_eq!(
            err_par,
            RuntimeError::ArityMismatch {
                expected: 2,
                found: 1
            }
        );

        // Unknown entry is typed.
        let empty: [&[f32]; 0] = [];
        let unknown = execute_bytecode_batch(&bytes, "missing", &empty).unwrap_err();
        assert_eq!(
            unknown,
            RuntimeError::UnknownFunction("missing".to_string())
        );
    }

    #[test]
    fn bytecode_batch_8lane_errors_pick_lowest_index_across_lanes_and_tails() {
        use crate::ga_backend::runtime::{
            execute_bytecode_batch, execute_bytecode_batch_parallel, RuntimeError,
        };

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
        let m = Module::new(vec![f]);
        let bytes = encode_module(&m).unwrap();

        // Exercise every lane position in an 8-lane group, plus 4-lane and
        // scalar tails (sizes 1..=19).
        for n in 1usize..=19 {
            for bad_index in 0..n {
                let mut owned: Vec<[f32; 2]> = (0..n).map(|i| [i as f32 + 1.0, 2.0]).collect();
                let bad = owned[bad_index];
                owned[bad_index] = [bad[0], 0.0];
                let refs: Vec<&[f32]> = owned.iter().map(<[f32; 2]>::as_slice).collect();
                assert_eq!(
                    execute_bytecode_batch(&bytes, "ratio", &refs),
                    Err(RuntimeError::DivisionByZero),
                    "sequential n={n} bad={bad_index}"
                );
                for workers in [1usize, 2, 4, 8] {
                    assert_eq!(
                        execute_bytecode_batch_parallel(&bytes, "ratio", &refs, workers),
                        Err(RuntimeError::DivisionByZero),
                        "parallel n={n} bad={bad_index} workers={workers}"
                    );
                }
            }
        }

        // First-index error across two lanes in one 8-lane group: lower index
        // DivisionByZero beats higher index NonFinite(NaN) and vice versa.
        let mut refs_owned: Vec<[f32; 2]> = (0..8).map(|i| [i as f32 + 1.0, 2.0]).collect();
        refs_owned[1] = [1.0, 0.0];
        refs_owned[6] = [f32::NAN, 1.0];
        let refs: Vec<&[f32]> = refs_owned.iter().map(<[f32; 2]>::as_slice).collect();
        assert_eq!(
            execute_bytecode_batch(&bytes, "ratio", &refs),
            Err(RuntimeError::DivisionByZero)
        );

        let mut refs_owned2: Vec<[f32; 2]> = (0..8).map(|i| [i as f32 + 1.0, 2.0]).collect();
        refs_owned2[1] = [f32::NAN, 1.0];
        refs_owned2[6] = [1.0, 0.0];
        let refs2: Vec<&[f32]> = refs_owned2.iter().map(<[f32; 2]>::as_slice).collect();
        assert!(matches!(
            execute_bytecode_batch(&bytes, "ratio", &refs2),
            Err(RuntimeError::NonFinite(v)) if v.is_nan()
        ));
    }
}
