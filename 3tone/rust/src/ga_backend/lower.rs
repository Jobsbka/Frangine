//! Lowering of GA operations to scalar SSA IR.

use crate::ga_backend::ir::{
    Function, GaType, Inst, IrError, Module, Signature, Value, MAX_VALUES,
};
use crate::ga_backend_aliases::{label, localize_quantity, BackendLocale, TermId};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

/// Maximum number of Taylor terms used by `Exp` lowering.
pub const EXP_TERMS: usize = 10;

/// Error produced by lowering.
#[derive(Clone, Debug, PartialEq)]
pub enum LowerError {
    /// Underlying IR validation error.
    Ir(IrError),
    /// A lowering limit was exceeded.
    LimitExceeded {
        /// Name of the limited quantity.
        what: &'static str,
        /// Observed value.
        value: usize,
        /// Maximum allowed value.
        max: usize,
    },
    /// An instruction is not supported by lowering.
    UnsupportedInst(String),
    /// A floating point value is not finite.
    NonFinite(f32),
    /// Blade counts do not match.
    DimensionMismatch {
        /// Expected blade count.
        expected: usize,
        /// Observed blade count.
        found: usize,
    },
    /// Internal lowering failure.
    Internal(String),
}

impl LowerError {
    /// Stable canonical English error-class identifier.
    #[must_use]
    pub const fn term_id(&self) -> TermId {
        TermId::LowerError
    }

    /// Stable canonical English variant key.
    #[must_use]
    pub const fn variant_key(&self) -> &'static str {
        match self {
            Self::Ir(_) => "Ir",
            Self::LimitExceeded { .. } => "LimitExceeded",
            Self::UnsupportedInst(_) => "UnsupportedInst",
            Self::NonFinite(_) => "NonFinite",
            Self::DimensionMismatch { .. } => "DimensionMismatch",
            Self::Internal(_) => "Internal",
        }
    }

    /// Localized error-class label.
    #[must_use]
    pub fn localized_kind(&self, locale: BackendLocale) -> &'static str {
        label(self.term_id(), locale)
    }

    /// Render this error in the selected locale (Russian by default).
    #[must_use]
    pub fn localized(&self, locale: BackendLocale) -> String {
        match (locale, self) {
            (BackendLocale::Ru, Self::Ir(e)) => format!("ошибка IR: {}", e.localized(locale)),
            (BackendLocale::En, Self::Ir(e)) => format!("IR error: {}", e.localized(locale)),
            (BackendLocale::Ru, Self::LimitExceeded { what, value, max }) => format!(
                "{} равно {value}, но предел равен {max}",
                localize_quantity(what, BackendLocale::Ru)
            ),
            (BackendLocale::En, Self::LimitExceeded { what, value, max }) => {
                format!("{what} is {value} but limit is {max}")
            }
            (BackendLocale::Ru, Self::UnsupportedInst(s)) => {
                format!("неподдерживаемая инструкция: {s}")
            }
            (BackendLocale::En, Self::UnsupportedInst(s)) => {
                format!("unsupported instruction: {s}")
            }
            (BackendLocale::Ru, Self::NonFinite(v)) => {
                format!("недопустимое не конечное значение {v}")
            }
            (BackendLocale::En, Self::NonFinite(v)) => format!("non-finite value {v}"),
            (BackendLocale::Ru, Self::DimensionMismatch { expected, found }) => {
                format!("несовпадение размерности: ожидалось {expected}, получено {found}")
            }
            (BackendLocale::En, Self::DimensionMismatch { expected, found }) => {
                format!("dimension mismatch: expected {expected}, found {found}")
            }
            (BackendLocale::Ru, Self::Internal(s)) => {
                format!("внутренняя ошибка понижения: {s}")
            }
            (BackendLocale::En, Self::Internal(s)) => {
                format!("internal lowering error: {s}")
            }
        }
    }
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.localized(BackendLocale::Ru))
    }
}

impl Error for LowerError {}

impl From<IrError> for LowerError {
    fn from(value: IrError) -> Self {
        Self::Ir(value)
    }
}

/// Lower all GA operations in a module to scalar IR.
pub fn lower_ga_ops(module: &Module) -> Result<Module, LowerError> {
    module.validate()?;
    let mut out = Module {
        functions: Vec::new(),
    };
    for f in &module.functions {
        out.functions.push(lower_function(f)?);
    }
    out.validate()?;
    Ok(out)
}

fn lower_function(f: &Function) -> Result<Function, LowerError> {
    f.validate()?;

    // If no GA instructions, clone.
    let has_ga = f.insts.iter().any(Inst::is_ga);
    if !has_ga {
        return Ok(f.clone());
    }

    // Precompute max value id.
    let mut counter = max_value_id(f).saturating_add(1);
    if counter == 0 {
        counter = 1;
    }

    // Pre-allocate scalar slots for GA instruction destinations.
    let mut mapping: BTreeMap<Value, Vec<Value>> = BTreeMap::new();
    let mut ga_dsts: BTreeSet<Value> = BTreeSet::new();
    for inst in &f.insts {
        if let Some(dst) = inst.dst() {
            if inst.is_ga() {
                let blades = inst_blade_count(inst)?;
                let mut scalars = Vec::with_capacity(blades);
                for _ in 0..blades {
                    scalars.push(Value(next_value(&mut counter)?));
                }
                mapping.insert(dst, scalars);
                ga_dsts.insert(dst);
            }
        }
    }

    let mut new_insts: Vec<Inst> = Vec::new();
    for inst in &f.insts {
        match inst {
            Inst::Const { .. }
            | Inst::FAdd { .. }
            | Inst::FMul { .. }
            | Inst::FDiv { .. }
            | Inst::FSqrt { .. }
            | Inst::FSin { .. }
            | Inst::FCos { .. }
            | Inst::Load { .. }
            | Inst::Store { .. } => {
                new_insts.push(inst.clone());
            }
            Inst::GeomMul { dst, ty, lhs, rhs } => {
                lower_geom_mul(
                    &mut mapping,
                    &mut new_insts,
                    &mut counter,
                    *dst,
                    ty,
                    *lhs,
                    *rhs,
                )?;
            }
            Inst::Sandwich { dst, ty, m, a } => {
                lower_sandwich(&mut mapping, &mut new_insts, &mut counter, *dst, ty, *m, *a)?;
            }
            Inst::Exp { dst, ty, src } => {
                lower_exp(&mut mapping, &mut new_insts, &mut counter, *dst, ty, *src)?;
            }
        }
    }

    let out_f = Function::new(f.name.clone(), f.params.clone(), new_insts, f.ret);
    // ret may refer to GA value; cannot represent multi-blade. Keep as-is if scalar.
    out_f.validate().map_err(LowerError::Ir)?;
    Ok(out_f)
}

fn lower_geom_mul(
    mapping: &mut BTreeMap<Value, Vec<Value>>,
    new_insts: &mut Vec<Inst>,
    counter: &mut u32,
    dst: Value,
    ty: &GaType,
    lhs: Value,
    rhs: Value,
) -> Result<(), LowerError> {
    let blades = ty.blade_count();
    let dst_scalars = mapping
        .get(&dst)
        .cloned()
        .ok_or_else(|| LowerError::Internal("missing dst mapping".into()))?;
    let lhs_scalars = ensure_scalars(mapping, new_insts, counter, lhs, blades)?;
    let rhs_scalars = ensure_scalars(mapping, new_insts, counter, rhs, blades)?;
    check_sig(ty.sig, ty.sig)?;
    gen_geom_product(
        new_insts,
        counter,
        ty.sig,
        &lhs_scalars,
        &rhs_scalars,
        &dst_scalars,
    )
}

fn lower_sandwich(
    mapping: &mut BTreeMap<Value, Vec<Value>>,
    new_insts: &mut Vec<Inst>,
    counter: &mut u32,
    dst: Value,
    ty: &GaType,
    m: Value,
    a: Value,
) -> Result<(), LowerError> {
    let blades = ty.blade_count();
    let dst_scalars = mapping
        .get(&dst)
        .cloned()
        .ok_or_else(|| LowerError::Internal("missing dst mapping".into()))?;
    let m_scalars = ensure_scalars(mapping, new_insts, counter, m, blades)?;
    let a_scalars = ensure_scalars(mapping, new_insts, counter, a, blades)?;
    // t = m * a
    let mut t = Vec::with_capacity(blades);
    for _ in 0..blades {
        t.push(Value(next_value(counter)?));
    }
    gen_geom_product(new_insts, counter, ty.sig, &m_scalars, &a_scalars, &t)?;
    // reverse(m)
    let mut rev_m = Vec::with_capacity(blades);
    for (idx, &mv) in m_scalars.iter().enumerate() {
        let grade = usize::from(Signature::grade_of_blade(idx)) as u32;
        // reverse sign = (-1)^(grade*(grade-1)/2)
        let parity = (grade * (grade.saturating_sub(1)) / 2) & 1;
        let sign = if parity == 0 { 1.0f32 } else { -1.0f32 };
        if sign > 0.0 {
            rev_m.push(mv);
        } else {
            let tmp = next_value(counter)?;
            let c = next_value(counter)?;
            new_insts.push(Inst::Const {
                dst: Value(c),
                value: -1.0,
            });
            new_insts.push(Inst::FMul {
                dst: Value(tmp),
                lhs: mv,
                rhs: Value(c),
            });
            rev_m.push(Value(tmp));
        }
    }
    gen_geom_product(new_insts, counter, ty.sig, &t, &rev_m, &dst_scalars)
}

fn lower_exp(
    mapping: &mut BTreeMap<Value, Vec<Value>>,
    new_insts: &mut Vec<Inst>,
    counter: &mut u32,
    dst: Value,
    ty: &GaType,
    src: Value,
) -> Result<(), LowerError> {
    let blades = ty.blade_count();
    let dst_scalars = mapping
        .get(&dst)
        .cloned()
        .ok_or_else(|| LowerError::Internal("missing dst mapping".into()))?;
    let src_scalars = ensure_scalars(mapping, new_insts, counter, src, blades)?;

    // result accumulators start at identity
    let mut result_acc = init_identity(new_insts, counter, blades)?;

    // term = src (power 1)
    let mut term: Vec<Value> = src_scalars.clone();

    // Precompute reciprocal factorials 1/k! for k=1..EXP_TERMS
    let mut inv_fact = [0.0f32; EXP_TERMS + 1];
    let mut f: f64 = 1.0;
    for k in 1..=EXP_TERMS {
        f *= k as f64;
        inv_fact[k] = (1.0 / f) as f32;
    }

    for k in 1..=EXP_TERMS {
        let cf = inv_fact[k];
        // result_acc += term * cf
        for b in 0..blades {
            let t = next_value(counter)?;
            new_insts.push(Inst::Const {
                dst: Value(t),
                value: cf,
            });
            let p = next_value(counter)?;
            new_insts.push(Inst::FMul {
                dst: Value(p),
                lhs: term[b],
                rhs: Value(t),
            });
            let nv = next_value(counter)?;
            new_insts.push(Inst::FAdd {
                dst: Value(nv),
                lhs: result_acc[b],
                rhs: Value(p),
            });
            result_acc[b] = Value(nv);
        }
        if k == EXP_TERMS {
            break;
        }
        // term = term * src
        let mut new_term = Vec::with_capacity(blades);
        for _ in 0..blades {
            new_term.push(Value(next_value(counter)?));
        }
        gen_geom_product(new_insts, counter, ty.sig, &term, &src_scalars, &new_term)?;
        term = new_term;
    }

    // copy result_acc to dst_scalars
    copy_scalars(new_insts, counter, &result_acc, &dst_scalars)
}

fn init_identity(
    new_insts: &mut Vec<Inst>,
    counter: &mut u32,
    blades: usize,
) -> Result<Vec<Value>, LowerError> {
    let mut result_acc: Vec<Value> = Vec::with_capacity(blades);
    {
        let z0 = next_value(counter)?;
        new_insts.push(Inst::Const {
            dst: Value(z0),
            value: 1.0,
        });
        result_acc.push(Value(z0));
    }
    for _ in 1..blades {
        let z0 = next_value(counter)?;
        new_insts.push(Inst::Const {
            dst: Value(z0),
            value: 0.0,
        });
        result_acc.push(Value(z0));
    }
    Ok(result_acc)
}

fn copy_scalars(
    new_insts: &mut Vec<Inst>,
    counter: &mut u32,
    result_acc: &[Value],
    dst_scalars: &[Value],
) -> Result<(), LowerError> {
    for b in 0..dst_scalars.len() {
        let z = next_value(counter)?;
        new_insts.push(Inst::Const {
            dst: Value(z),
            value: 0.0,
        });
        new_insts.push(Inst::FAdd {
            dst: dst_scalars[b],
            lhs: result_acc[b],
            rhs: Value(z),
        });
    }
    Ok(())
}

fn inst_blade_count(inst: &Inst) -> Result<usize, LowerError> {
    match inst {
        Inst::GeomMul { ty, .. } | Inst::Sandwich { ty, .. } | Inst::Exp { ty, .. } => {
            Ok(ty.blade_count())
        }
        _ => Err(LowerError::UnsupportedInst("not a GA instruction".into())),
    }
}

fn check_sig(_a: Signature, _b: Signature) -> Result<(), LowerError> {
    Ok(())
}

fn max_value_id(f: &Function) -> u32 {
    let mut max = 0u32;
    for v in &f.params {
        max = max.max(v.0);
    }
    for inst in &f.insts {
        for v in inst.referenced_values() {
            max = max.max(v.0);
        }
        if let Some(d) = inst.dst() {
            max = max.max(d.0);
        }
    }
    if let Some(r) = f.ret {
        max = max.max(r.0);
    }
    max
}

fn next_value(counter: &mut u32) -> Result<u32, LowerError> {
    let id = *counter;
    if id as usize >= MAX_VALUES {
        return Err(LowerError::LimitExceeded {
            what: "SSA value count",
            value: id as usize,
            max: MAX_VALUES,
        });
    }
    *counter = counter.checked_add(1).ok_or(LowerError::LimitExceeded {
        what: "SSA value count",
        value: usize::MAX,
        max: MAX_VALUES,
    })?;
    Ok(id)
}

fn ensure_scalars(
    mapping: &mut BTreeMap<Value, Vec<Value>>,
    new_insts: &mut Vec<Inst>,
    counter: &mut u32,
    value: Value,
    blades: usize,
) -> Result<Vec<Value>, LowerError> {
    if let Some(existing) = mapping.get(&value) {
        if existing.len() != blades {
            return Err(LowerError::DimensionMismatch {
                expected: blades,
                found: existing.len(),
            });
        }
        return Ok(existing.clone());
    }
    // Treat as scalar multivector: blade 0 = value, rest = 0.
    let mut scalars = Vec::with_capacity(blades);
    scalars.push(value);
    for _ in 1..blades {
        let id = next_value(counter)?;
        new_insts.push(Inst::Const {
            dst: Value(id),
            value: 0.0,
        });
        scalars.push(Value(id));
    }
    mapping.insert(value, scalars.clone());
    Ok(scalars)
}

fn gen_geom_product(
    new_insts: &mut Vec<Inst>,
    counter: &mut u32,
    sig: Signature,
    lhs: &[Value],
    rhs: &[Value],
    dst: &[Value],
) -> Result<(), LowerError> {
    let n = sig.blade_count();
    if lhs.len() != n || rhs.len() != n || dst.len() != n {
        return Err(LowerError::DimensionMismatch {
            expected: n,
            found: lhs.len().min(rhs.len()).min(dst.len()),
        });
    }
    for k in 0..n {
        let mut current: Option<Value> = None;
        for i in 0..n {
            for j in 0..n {
                let (sign, kk) = sig.blade_product(i, j)?;
                if kk != k || sign == 0 {
                    continue;
                }
                let t = next_value(counter)?;
                new_insts.push(Inst::FMul {
                    dst: Value(t),
                    lhs: lhs[i],
                    rhs: rhs[j],
                });
                let contrib = if sign > 0 {
                    Value(t)
                } else {
                    let c = next_value(counter)?;
                    new_insts.push(Inst::Const {
                        dst: Value(c),
                        value: -1.0,
                    });
                    let t2 = next_value(counter)?;
                    new_insts.push(Inst::FMul {
                        dst: Value(t2),
                        lhs: Value(t),
                        rhs: Value(c),
                    });
                    Value(t2)
                };
                current = Some(match current {
                    None => contrib,
                    Some(prev) => {
                        let nv = next_value(counter)?;
                        new_insts.push(Inst::FAdd {
                            dst: Value(nv),
                            lhs: prev,
                            rhs: contrib,
                        });
                        Value(nv)
                    }
                });
            }
        }
        match current {
            None => {
                new_insts.push(Inst::Const {
                    dst: dst[k],
                    value: 0.0,
                });
            }
            Some(c) => {
                let z = next_value(counter)?;
                new_insts.push(Inst::Const {
                    dst: Value(z),
                    value: 0.0,
                });
                new_insts.push(Inst::FAdd {
                    dst: dst[k],
                    lhs: c,
                    rhs: Value(z),
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga_backend::ir::{BladeMask, GaType};

    fn sig() -> Signature {
        Signature::new(3, 0, 1).unwrap()
    }

    #[test]
    fn lower_geom_mul_pga() {
        let s = sig();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        // e1 * e1 = +1 (scalar)
        let _f = Function::new(
            "mul",
            vec![],
            vec![
                Inst::Const {
                    dst: Value(1),
                    value: 1.0,
                }, // blade1? placeholder
            ],
            None,
        );
        // Instead test lowering of a GeomMul with params as scalars
        let f = Function::new(
            "mul",
            vec![Value(10), Value(11)],
            vec![Inst::GeomMul {
                dst: Value(1),
                ty,
                lhs: Value(10),
                rhs: Value(11),
            }],
            None,
        );
        // params are scalars treated as multivectors (blade0)
        let m = Module::new(vec![f]);
        let lowered = lower_ga_ops(&m).unwrap();
        // no GA insts remain
        for f in &lowered.functions {
            for inst in &f.insts {
                assert!(!inst.is_ga());
            }
        }
    }

    #[test]
    fn lowering_transactional_on_error() {
        // invalid blade count via huge dim not possible; test limit maybe
        let s = sig();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        let f = Function::new(
            "bad",
            vec![],
            vec![Inst::GeomMul {
                dst: Value(1),
                ty,
                lhs: Value(2), // undefined
                rhs: Value(3),
            }],
            None,
        );
        let m = Module::new(vec![f]);
        assert!(lower_ga_ops(&m).is_err());
    }

    #[test]
    fn exp_lowers() {
        let s = sig();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        let f = Function::new(
            "exp",
            vec![Value(5)],
            vec![Inst::Exp {
                dst: Value(1),
                ty,
                src: Value(5),
            }],
            None,
        );
        let m = Module::new(vec![f]);
        let lowered = lower_ga_ops(&m).unwrap();
        for f in &lowered.functions {
            for inst in &f.insts {
                assert!(!inst.is_ga());
            }
        }
    }

    #[test]
    fn lower_error_localization_ru_default_en_optional() {
        let err = LowerError::UnsupportedInst("GeomMul".to_string());
        assert_eq!(err.term_id(), TermId::LowerError);
        assert_eq!(err.variant_key(), "UnsupportedInst");
        assert!(err.to_string().contains("неподдерживаемая инструкция"));
        let en = err.localized(BackendLocale::En);
        assert!(en.contains("unsupported instruction"));
        assert_eq!(err.localized_kind(BackendLocale::Ru), "ОшибкаПонижения");
        assert_eq!(err.localized_kind(BackendLocale::En), "LowerError");
        let wrapped = LowerError::Ir(IrError::NonFinite { value: 1.0 });
        assert!(wrapped.to_string().contains("ошибка IR"));
        assert!(wrapped
            .localized(BackendLocale::En)
            .contains("IR error: non-finite value"));
        let limit = LowerError::LimitExceeded {
            what: "SSA value count",
            value: 10,
            max: 5,
        };
        assert!(limit.to_string().contains("число SSA-значений"));
        assert!(limit
            .localized(BackendLocale::En)
            .contains("SSA value count"));
    }
}
