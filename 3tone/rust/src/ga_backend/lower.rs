//! Lowering of GA operations to scalar SSA IR.

use crate::ga_backend::ir::{
    Function, GaType, Inst, IrError, Module, Signature, Value, MAX_VALUES,
};
use crate::ga_backend_aliases::{label, localize_quantity, BackendLocale, TermId};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

/// Maximum number of Taylor terms used by `Exp` lowering.
pub const EXP_TERMS: usize = 12;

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
    lower_ga_ops_impl(module, true)
}

#[cfg(test)]
fn lower_ga_ops_unoptimized(module: &Module) -> Result<Module, LowerError> {
    lower_ga_ops_impl(module, false)
}

fn lower_ga_ops_impl(module: &Module, optimize: bool) -> Result<Module, LowerError> {
    module.validate()?;
    let mut out = Module {
        functions: Vec::new(),
    };
    for f in &module.functions {
        out.functions.push(lower_function_impl(f, optimize)?);
    }
    out.validate()?;
    Ok(out)
}

fn lower_function_impl(f: &Function, optimize: bool) -> Result<Function, LowerError> {
    f.validate()?;

    // If no GA instructions, keep scalar path but still apply optimization.
    let has_ga = f.insts.iter().any(Inst::is_ga);
    if !has_ga {
        let (insts, ret) = if optimize {
            optimize_insts(f.insts.clone(), f.ret)
        } else {
            (f.insts.clone(), f.ret)
        };
        let out_f = Function::new(f.name.clone(), f.params.clone(), insts, ret);
        out_f.validate().map_err(LowerError::Ir)?;
        return Ok(out_f);
    }

    let demand = compute_ga_demand(f);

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
        if inst.is_ga() {
            let default_mask = full_blade_mask(inst_blade_count(inst)?);
            let out_mask = inst
                .dst()
                .and_then(|d| demand.get(&d).copied())
                .unwrap_or(default_mask);
            lower_ga_inst(&mut mapping, &mut new_insts, &mut counter, inst, out_mask)?;
        } else {
            new_insts.push(lower_scalar_inst(&mapping, inst)?);
        }
    }

    let new_ret = match f.ret {
        Some(v) => Some(scalar_projection(&mapping, v)?),
        None => None,
    };
    let (new_insts, new_ret) = if optimize {
        optimize_insts(new_insts, new_ret)
    } else {
        (new_insts, new_ret)
    };
    let out_f = Function::new(f.name.clone(), f.params.clone(), new_insts, new_ret);
    out_f.validate().map_err(LowerError::Ir)?;
    Ok(out_f)
}

fn lower_ga_inst(
    mapping: &mut BTreeMap<Value, Vec<Value>>,
    new_insts: &mut Vec<Inst>,
    counter: &mut u32,
    inst: &Inst,
    out_mask: u64,
) -> Result<(), LowerError> {
    let mut ctx = LowerCtx {
        mapping,
        new_insts,
        counter,
    };
    match inst {
        Inst::GeomMul { dst, ty, lhs, rhs } => {
            lower_geom_mul(&mut ctx, *dst, ty, *lhs, *rhs, out_mask)?;
        }
        Inst::Sandwich { dst, ty, m, a } => {
            lower_sandwich(&mut ctx, *dst, ty, *m, *a, out_mask)?;
        }
        Inst::Exp { dst, ty, src } => {
            // Conservative: Taylor recurrence mixes blades internally.
            let full = full_blade_mask(ty.blade_count());
            lower_exp(&mut ctx, *dst, ty, *src, full)?;
        }
        Inst::GaAdd { dst, ty, lhs, rhs } => {
            lower_ga_add_sub(&mut ctx, *dst, ty, *lhs, *rhs, false, out_mask)?;
        }
        Inst::GaSub { dst, ty, lhs, rhs } => {
            lower_ga_add_sub(&mut ctx, *dst, ty, *lhs, *rhs, true, out_mask)?;
        }
        Inst::GaScale {
            dst,
            ty,
            src,
            scalar,
        } => {
            lower_ga_scale(&mut ctx, *dst, ty, *src, *scalar, out_mask)?;
        }
        Inst::Reverse { dst, ty, src } => {
            lower_reverse(&mut ctx, *dst, ty, *src, out_mask)?;
        }
        Inst::GradeProject {
            dst,
            ty,
            src,
            grade,
        } => {
            lower_grade_project(&mut ctx, *dst, ty, *src, *grade, out_mask)?;
        }
        Inst::Wedge { dst, ty, lhs, rhs } => {
            lower_wedge_or_contract(&mut ctx, *dst, ty, *lhs, *rhs, ProductKind::Wedge, out_mask)?;
        }
        Inst::LeftContraction { dst, ty, lhs, rhs } => {
            lower_wedge_or_contract(
                &mut ctx,
                *dst,
                ty,
                *lhs,
                *rhs,
                ProductKind::LeftContraction,
                out_mask,
            )?;
        }
        _ => return Err(LowerError::UnsupportedInst(format!("{inst:?}"))),
    }
    Ok(())
}
fn lower_geom_mul(
    ctx: &mut LowerCtx<'_>,
    dst: Value,
    ty: &GaType,
    lhs: Value,
    rhs: Value,
    out_mask: u64,
) -> Result<(), LowerError> {
    let blades = ty.blade_count();
    let dst_scalars = ctx
        .mapping
        .get(&dst)
        .cloned()
        .ok_or_else(|| LowerError::Internal("missing dst mapping".into()))?;
    let lhs_scalars = ensure_scalars(ctx.mapping, ctx.new_insts, ctx.counter, lhs, blades)?;
    let rhs_scalars = ensure_scalars(ctx.mapping, ctx.new_insts, ctx.counter, rhs, blades)?;
    check_sig(ty.sig, ty.sig)?;
    gen_geom_product(
        ctx.new_insts,
        ctx.counter,
        ty.sig,
        &lhs_scalars,
        &rhs_scalars,
        &dst_scalars,
        out_mask,
    )
}

fn lower_sandwich(
    ctx: &mut LowerCtx<'_>,
    dst: Value,
    ty: &GaType,
    m: Value,
    a: Value,
    out_mask: u64,
) -> Result<(), LowerError> {
    let blades = ty.blade_count();
    let dst_scalars = ctx
        .mapping
        .get(&dst)
        .cloned()
        .ok_or_else(|| LowerError::Internal("missing dst mapping".into()))?;
    let m_scalars = ensure_scalars(ctx.mapping, ctx.new_insts, ctx.counter, m, blades)?;
    let a_scalars = ensure_scalars(ctx.mapping, ctx.new_insts, ctx.counter, a, blades)?;

    // out = (m * a) * reverse(m). Propagate demand backward through both products.
    let (t_mask, rev_m_mask) = product_input_masks(ty.sig, out_mask, ProductKind::Geom);

    // t = m * a (only blades needed by final product)
    let mut t = Vec::with_capacity(blades);
    for _ in 0..blades {
        t.push(Value(next_value(ctx.counter)?));
    }
    gen_geom_product(
        ctx.new_insts,
        ctx.counter,
        ty.sig,
        &m_scalars,
        &a_scalars,
        &t,
        t_mask,
    )?;

    // reverse(m) (only blades needed by final product)
    let mut rev_m = Vec::with_capacity(blades);
    for idx in 0..blades {
        if !blade_demanded(rev_m_mask, idx) {
            let z = next_value(ctx.counter)?;
            ctx.new_insts.push(Inst::Const {
                dst: Value(z),
                value: 0.0,
            });
            rev_m.push(Value(z));
            continue;
        }
        let mv = m_scalars[idx];
        let grade = usize::from(Signature::grade_of_blade(idx)) as u32;
        // reverse sign = (-1)^(grade*(grade-1)/2)
        let parity = (grade * (grade.saturating_sub(1)) / 2) & 1;
        let sign = if parity == 0 { 1.0f32 } else { -1.0f32 };
        if sign > 0.0 {
            rev_m.push(mv);
        } else {
            let tmp = next_value(ctx.counter)?;
            let c = next_value(ctx.counter)?;
            ctx.new_insts.push(Inst::Const {
                dst: Value(c),
                value: -1.0,
            });
            ctx.new_insts.push(Inst::FMul {
                dst: Value(tmp),
                lhs: mv,
                rhs: Value(c),
            });
            rev_m.push(Value(tmp));
        }
    }
    gen_geom_product(
        ctx.new_insts,
        ctx.counter,
        ty.sig,
        &t,
        &rev_m,
        &dst_scalars,
        out_mask,
    )
}

fn emit_exp_scalar_arg_guard(
    new_insts: &mut Vec<Inst>,
    counter: &mut u32,
    scalar: Value,
) -> Result<Value, LowerError> {
    // Domain guard for large scalar argument: for |src0| >= ~89 the Taylor sum is
    // meaningless and f32 exp overflows; force NonFinite via Inf*0 => NaN poison.
    let c10 = next_value(counter)?;
    new_insts.push(Inst::Const {
        dst: Value(c10),
        value: 10.0,
    });
    let g1 = next_value(counter)?;
    new_insts.push(Inst::FMul {
        dst: Value(g1),
        lhs: scalar,
        rhs: scalar,
    });
    let g1s = next_value(counter)?;
    new_insts.push(Inst::FMul {
        dst: Value(g1s),
        lhs: Value(g1),
        rhs: Value(c10),
    });
    let g2 = next_value(counter)?;
    new_insts.push(Inst::FMul {
        dst: Value(g2),
        lhs: Value(g1s),
        rhs: Value(g1s),
    });
    let g4 = next_value(counter)?;
    new_insts.push(Inst::FMul {
        dst: Value(g4),
        lhs: Value(g2),
        rhs: Value(g2),
    });
    let g8 = next_value(counter)?;
    new_insts.push(Inst::FMul {
        dst: Value(g8),
        lhs: Value(g4),
        rhs: Value(g4),
    });
    let c0 = next_value(counter)?;
    new_insts.push(Inst::Const {
        dst: Value(c0),
        value: 0.0,
    });
    let poison = next_value(counter)?;
    new_insts.push(Inst::FMul {
        dst: Value(poison),
        lhs: Value(g8),
        rhs: Value(c0),
    });
    Ok(Value(poison))
}

fn lower_exp(
    ctx: &mut LowerCtx<'_>,
    dst: Value,
    ty: &GaType,
    src: Value,
    out_mask: u64,
) -> Result<(), LowerError> {
    let blades = ty.blade_count();
    let full = full_blade_mask(blades);
    // Conservative: Taylor recurrence mixes blades internally. Keep full output.
    let _ = out_mask;
    let dst_scalars = ctx
        .mapping
        .get(&dst)
        .cloned()
        .ok_or_else(|| LowerError::Internal("missing dst mapping".into()))?;
    let src_scalars = ensure_scalars(ctx.mapping, ctx.new_insts, ctx.counter, src, blades)?;
    let poison = emit_exp_scalar_arg_guard(ctx.new_insts, ctx.counter, src_scalars[0])?;

    // result accumulators start at identity
    let mut result_acc = init_identity(ctx.new_insts, ctx.counter, blades)?;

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
            let t = next_value(ctx.counter)?;
            ctx.new_insts.push(Inst::Const {
                dst: Value(t),
                value: cf,
            });
            let p = next_value(ctx.counter)?;
            ctx.new_insts.push(Inst::FMul {
                dst: Value(p),
                lhs: term[b],
                rhs: Value(t),
            });
            let nv = next_value(ctx.counter)?;
            ctx.new_insts.push(Inst::FAdd {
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
            new_term.push(Value(next_value(ctx.counter)?));
        }
        gen_geom_product(
            ctx.new_insts,
            ctx.counter,
            ty.sig,
            &term,
            &src_scalars,
            &new_term,
            full,
        )?;
        term = new_term;
    }

    // Fold domain guard poison (NaN for too-large args, 0.0 otherwise) into scalar.
    let guarded = next_value(ctx.counter)?;
    ctx.new_insts.push(Inst::FAdd {
        dst: Value(guarded),
        lhs: result_acc[0],
        rhs: poison,
    });
    result_acc[0] = Value(guarded);

    // copy result_acc to dst_scalars
    copy_scalars(ctx.new_insts, ctx.counter, &result_acc, &dst_scalars)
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ProductKind {
    Geom,
    Wedge,
    LeftContraction,
}

#[inline]
fn full_blade_mask(blade_count: usize) -> u64 {
    if blade_count >= 64 {
        u64::MAX
    } else if blade_count == 0 {
        0
    } else {
        (1u64 << blade_count) - 1
    }
}

#[inline]
fn blade_bit(index: usize) -> u64 {
    if index >= 64 {
        0
    } else {
        1u64 << index
    }
}

#[inline]
fn blade_demanded(mask: u64, index: usize) -> bool {
    (mask & blade_bit(index)) != 0
}

/// Compute which input blades of lhs/rhs are needed to produce the demanded
/// output blades of a product. Conservative on unexpected signature errors.
fn product_input_masks(sig: Signature, out_mask: u64, kind: ProductKind) -> (u64, u64) {
    let n = sig.blade_count();
    if out_mask == 0 {
        return (0, 0);
    }
    let mut lhs_mask: u64 = 0;
    let mut rhs_mask: u64 = 0;
    let full = full_blade_mask(n);
    for k in 0..n {
        if !blade_demanded(out_mask, k) {
            continue;
        }
        let gk = Signature::grade_of_blade(k);
        for i in 0..n {
            let gi = Signature::grade_of_blade(i);
            for j in 0..n {
                let gj = Signature::grade_of_blade(j);
                let include = match kind {
                    ProductKind::Geom => true,
                    ProductKind::Wedge => {
                        let sum = u16::from(gi) + u16::from(gj);
                        sum == u16::from(gk)
                    }
                    ProductKind::LeftContraction => gj >= gi && (gj - gi) == gk,
                };
                if !include {
                    continue;
                }
                match sig.blade_product(i, j) {
                    Ok((sign, kk)) => {
                        if kk == k && sign != 0 {
                            lhs_mask |= blade_bit(i);
                            rhs_mask |= blade_bit(j);
                            if lhs_mask == full && rhs_mask == full {
                                return (lhs_mask, rhs_mask);
                            }
                        }
                    }
                    Err(_) => {
                        return (full, full);
                    }
                }
            }
        }
    }
    (lhs_mask, rhs_mask)
}

fn ga_operand_values(inst: &Inst) -> [Option<Value>; 3] {
    match *inst {
        Inst::GeomMul { lhs, rhs, .. }
        | Inst::GaAdd { lhs, rhs, .. }
        | Inst::GaSub { lhs, rhs, .. }
        | Inst::Wedge { lhs, rhs, .. }
        | Inst::LeftContraction { lhs, rhs, .. } => [Some(lhs), Some(rhs), None],
        Inst::Sandwich { m, a, .. } => [Some(m), Some(a), None],
        Inst::GaScale { src, scalar, .. } => [Some(src), Some(scalar), None],
        Inst::Exp { src, .. } | Inst::Reverse { src, .. } | Inst::GradeProject { src, .. } => {
            [Some(src), None, None]
        }
        _ => [None, None, None],
    }
}

fn propagate_demand(
    inst: &Inst,
    out_mask: u64,
    demand: &mut BTreeMap<Value, u64>,
    ga_dsts: &BTreeSet<Value>,
) -> bool {
    let mut changed = false;
    let mut add = |v: Value, m: u64| {
        if !ga_dsts.contains(&v) || m == 0 {
            return;
        }
        let entry = demand.entry(v).or_insert(0);
        let before = *entry;
        *entry |= m;
        if *entry != before {
            changed = true;
        }
    };
    match *inst {
        Inst::GaAdd { lhs, rhs, .. } | Inst::GaSub { lhs, rhs, .. } => {
            add(lhs, out_mask);
            add(rhs, out_mask);
        }
        Inst::GaScale { src, .. } | Inst::Reverse { src, .. } | Inst::GradeProject { src, .. } => {
            // Same blade indices. GradeProject could be narrowed to its grade, but
            // index-based mask propagation is conservative and safe.
            add(src, out_mask);
        }
        Inst::GeomMul { ty, lhs, rhs, .. } => {
            let (lm, rm) = product_input_masks(ty.sig, out_mask, ProductKind::Geom);
            add(lhs, lm);
            add(rhs, rm);
        }
        Inst::Wedge { ty, lhs, rhs, .. } => {
            let (lm, rm) = product_input_masks(ty.sig, out_mask, ProductKind::Wedge);
            add(lhs, lm);
            add(rhs, rm);
        }
        Inst::LeftContraction { ty, lhs, rhs, .. } => {
            let (lm, rm) = product_input_masks(ty.sig, out_mask, ProductKind::LeftContraction);
            add(lhs, lm);
            add(rhs, rm);
        }
        Inst::Sandwich { ty, m, a, .. } => {
            // out = (m * a) * reverse(m)
            let (t_mask, rev_m_mask) = product_input_masks(ty.sig, out_mask, ProductKind::Geom);
            let (m_from_t, a_mask) = product_input_masks(ty.sig, t_mask, ProductKind::Geom);
            // reverse uses same blade index.
            let m_mask = m_from_t | rev_m_mask;
            add(m, m_mask);
            add(a, a_mask);
        }
        Inst::Exp { ty, src, .. } => {
            // Taylor series mixes blades across terms; conservative full demand.
            let full = full_blade_mask(ty.blade_count());
            add(src, full);
        }
        _ => {
            // Unknown GA op: demand all referenced GA values conservatively.
            let full = out_mask;
            for v in ga_operand_values(inst).into_iter().flatten() {
                add(v, if full == 0 { 0 } else { full });
            }
            // If we couldn't classify operands, be conservative by ignoring
            // (no unknown GA ops exist today; this branch is defensive).
        }
    }
    // For Exp, also force dst to full in caller by returning changed when needed.
    let _ = inst;
    changed
}

/// Compute demanded output blade masks for GA-defined SSA values.
///
/// Only blades observable through `ret`/`Store`/scalar uses (blade 0 projection)
/// or required by demanded GA consumers are marked. Unknown/defensive cases are
/// treated conservatively by callers.
fn compute_ga_demand(f: &Function) -> BTreeMap<Value, u64> {
    let mut ga_dsts: BTreeSet<Value> = BTreeSet::new();
    for inst in &f.insts {
        if inst.is_ga() {
            if let Some(dst) = inst.dst() {
                ga_dsts.insert(dst);
            }
        }
    }

    let mut demand: BTreeMap<Value, u64> = BTreeMap::new();
    let mut demand_scalar = |v: Value| {
        if ga_dsts.contains(&v) {
            let e = demand.entry(v).or_insert(0u64);
            *e |= 1u64; // blade 0
        }
    };

    if let Some(r) = f.ret {
        demand_scalar(r);
    }
    for inst in &f.insts {
        if !inst.is_ga() {
            match *inst {
                Inst::Store { src, .. } => demand_scalar(src),
                Inst::FAdd { lhs, rhs, .. }
                | Inst::FMul { lhs, rhs, .. }
                | Inst::FDiv { lhs, rhs, .. } => {
                    demand_scalar(lhs);
                    demand_scalar(rhs);
                }
                Inst::FSqrt { src, .. } | Inst::FSin { src, .. } | Inst::FCos { src, .. } => {
                    demand_scalar(src);
                }
                Inst::Const { .. } | Inst::Load { .. } => {}
                _ => {
                    for v in inst.referenced_values() {
                        demand_scalar(v);
                    }
                }
            }
        }
    }

    // Exp is conservatively full-output when present as a producer, because its
    // Taylor recurrence mixes blades internally. Mark it full before back-prop.
    for inst in &f.insts {
        if let Inst::Exp { dst, ty, .. } = *inst {
            let full = full_blade_mask(ty.blade_count());
            let e = demand.entry(dst).or_insert(0);
            *e |= full;
        }
    }

    let ga_insts: Vec<&Inst> = f.insts.iter().filter(|i| i.is_ga()).collect();
    for _ in 0..4 {
        let mut changed = false;
        for inst in ga_insts.iter().rev() {
            let Some(dst) = inst.dst() else { continue };
            let out_mask = *demand.get(&dst).unwrap_or(&0u64);
            if propagate_demand(inst, out_mask, &mut demand, &ga_dsts) {
                changed = true;
            }
            // Keep Exp fully demanded (conservative internal mixing).
            if let Inst::Exp { dst, ty, .. } = **inst {
                let full = full_blade_mask(ty.blade_count());
                let e = demand.entry(dst).or_insert(0);
                if (*e | full) != *e {
                    *e |= full;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    demand
}

struct LowerCtx<'a> {
    mapping: &'a mut BTreeMap<Value, Vec<Value>>,
    new_insts: &'a mut Vec<Inst>,
    counter: &'a mut u32,
}

fn lower_ga_add_sub(
    ctx: &mut LowerCtx<'_>,
    dst: Value,
    ty: &GaType,
    lhs: Value,
    rhs: Value,
    is_sub: bool,
    out_mask: u64,
) -> Result<(), LowerError> {
    let blades = ty.blade_count();
    let dst_scalars = ctx
        .mapping
        .get(&dst)
        .cloned()
        .ok_or_else(|| LowerError::Internal("missing dst mapping".into()))?;
    let lhs_scalars = ensure_scalars(ctx.mapping, ctx.new_insts, ctx.counter, lhs, blades)?;
    let rhs_scalars = ensure_scalars(ctx.mapping, ctx.new_insts, ctx.counter, rhs, blades)?;
    for i in 0..blades {
        if !blade_demanded(out_mask, i) {
            ctx.new_insts.push(Inst::Const {
                dst: dst_scalars[i],
                value: 0.0,
            });
            continue;
        }
        if is_sub {
            // dst = lhs + (-1 * rhs)
            let c = next_value(ctx.counter)?;
            ctx.new_insts.push(Inst::Const {
                dst: Value(c),
                value: -1.0,
            });
            let neg = next_value(ctx.counter)?;
            ctx.new_insts.push(Inst::FMul {
                dst: Value(neg),
                lhs: rhs_scalars[i],
                rhs: Value(c),
            });
            ctx.new_insts.push(Inst::FAdd {
                dst: dst_scalars[i],
                lhs: lhs_scalars[i],
                rhs: Value(neg),
            });
        } else {
            ctx.new_insts.push(Inst::FAdd {
                dst: dst_scalars[i],
                lhs: lhs_scalars[i],
                rhs: rhs_scalars[i],
            });
        }
    }
    Ok(())
}

fn lower_ga_scale(
    ctx: &mut LowerCtx<'_>,
    dst: Value,
    ty: &GaType,
    src: Value,
    scalar: Value,
    out_mask: u64,
) -> Result<(), LowerError> {
    let blades = ty.blade_count();
    let dst_scalars = ctx
        .mapping
        .get(&dst)
        .cloned()
        .ok_or_else(|| LowerError::Internal("missing dst mapping".into()))?;
    let src_scalars = ensure_scalars(ctx.mapping, ctx.new_insts, ctx.counter, src, blades)?;
    let scalar_value = scalar_projection(ctx.mapping, scalar)?;
    for i in 0..blades {
        if !blade_demanded(out_mask, i) {
            ctx.new_insts.push(Inst::Const {
                dst: dst_scalars[i],
                value: 0.0,
            });
            continue;
        }
        ctx.new_insts.push(Inst::FMul {
            dst: dst_scalars[i],
            lhs: src_scalars[i],
            rhs: scalar_value,
        });
    }
    Ok(())
}

fn lower_reverse(
    ctx: &mut LowerCtx<'_>,
    dst: Value,
    ty: &GaType,
    src: Value,
    out_mask: u64,
) -> Result<(), LowerError> {
    let blades = ty.blade_count();
    let dst_scalars = ctx
        .mapping
        .get(&dst)
        .cloned()
        .ok_or_else(|| LowerError::Internal("missing dst mapping".into()))?;
    let src_scalars = ensure_scalars(ctx.mapping, ctx.new_insts, ctx.counter, src, blades)?;
    for (idx, &sv) in src_scalars.iter().enumerate().take(blades) {
        if !blade_demanded(out_mask, idx) {
            ctx.new_insts.push(Inst::Const {
                dst: dst_scalars[idx],
                value: 0.0,
            });
            continue;
        }
        let grade = u32::from(Signature::grade_of_blade(idx));
        let parity = (grade * (grade.saturating_sub(1)) / 2) & 1;
        if parity == 0 {
            let z = next_value(ctx.counter)?;
            ctx.new_insts.push(Inst::Const {
                dst: Value(z),
                value: 0.0,
            });
            ctx.new_insts.push(Inst::FAdd {
                dst: dst_scalars[idx],
                lhs: sv,
                rhs: Value(z),
            });
        } else {
            let c = next_value(ctx.counter)?;
            ctx.new_insts.push(Inst::Const {
                dst: Value(c),
                value: -1.0,
            });
            ctx.new_insts.push(Inst::FMul {
                dst: dst_scalars[idx],
                lhs: sv,
                rhs: Value(c),
            });
        }
    }
    Ok(())
}

fn lower_grade_project(
    ctx: &mut LowerCtx<'_>,
    dst: Value,
    ty: &GaType,
    src: Value,
    grade: u8,
    out_mask: u64,
) -> Result<(), LowerError> {
    let dim = ty.sig.dimension();
    if grade > dim {
        return Err(LowerError::UnsupportedInst(format!(
            "GradeProject grade {grade} exceeds dimension {dim}"
        )));
    }
    let blades = ty.blade_count();
    let dst_scalars = ctx
        .mapping
        .get(&dst)
        .cloned()
        .ok_or_else(|| LowerError::Internal("missing dst mapping".into()))?;
    let src_scalars = ensure_scalars(ctx.mapping, ctx.new_insts, ctx.counter, src, blades)?;
    for (idx, &sv) in src_scalars.iter().enumerate().take(blades) {
        if !blade_demanded(out_mask, idx) {
            ctx.new_insts.push(Inst::Const {
                dst: dst_scalars[idx],
                value: 0.0,
            });
            continue;
        }
        let g = Signature::grade_of_blade(idx);
        if g == grade {
            let z = next_value(ctx.counter)?;
            ctx.new_insts.push(Inst::Const {
                dst: Value(z),
                value: 0.0,
            });
            ctx.new_insts.push(Inst::FAdd {
                dst: dst_scalars[idx],
                lhs: sv,
                rhs: Value(z),
            });
        } else {
            ctx.new_insts.push(Inst::Const {
                dst: dst_scalars[idx],
                value: 0.0,
            });
        }
    }
    Ok(())
}

fn lower_wedge_or_contract(
    ctx: &mut LowerCtx<'_>,
    dst: Value,
    ty: &GaType,
    lhs: Value,
    rhs: Value,
    kind: ProductKind,
    out_mask: u64,
) -> Result<(), LowerError> {
    let blades = ty.blade_count();
    let dst_scalars = ctx
        .mapping
        .get(&dst)
        .cloned()
        .ok_or_else(|| LowerError::Internal("missing dst mapping".into()))?;
    let lhs_scalars = ensure_scalars(ctx.mapping, ctx.new_insts, ctx.counter, lhs, blades)?;
    let rhs_scalars = ensure_scalars(ctx.mapping, ctx.new_insts, ctx.counter, rhs, blades)?;
    let n = blades;
    for k in 0..n {
        if !blade_demanded(out_mask, k) {
            ctx.new_insts.push(Inst::Const {
                dst: dst_scalars[k],
                value: 0.0,
            });
            continue;
        }
        let mut current: Option<Value> = None;
        let gk = Signature::grade_of_blade(k);
        for i in 0..n {
            let gi = Signature::grade_of_blade(i);
            for j in 0..n {
                let gj = Signature::grade_of_blade(j);
                let include = match kind {
                    ProductKind::Geom => true,
                    ProductKind::Wedge => {
                        let sum = u16::from(gi) + u16::from(gj);
                        sum == u16::from(gk)
                    }
                    ProductKind::LeftContraction => gj >= gi && (gj - gi) == gk,
                };
                if !include {
                    continue;
                }
                let (sign, kk) = ty.sig.blade_product(i, j)?;
                if kk != k || sign == 0 {
                    continue;
                }
                let t = next_value(ctx.counter)?;
                ctx.new_insts.push(Inst::FMul {
                    dst: Value(t),
                    lhs: lhs_scalars[i],
                    rhs: rhs_scalars[j],
                });
                let contrib = if sign > 0 {
                    Value(t)
                } else {
                    let c = next_value(ctx.counter)?;
                    ctx.new_insts.push(Inst::Const {
                        dst: Value(c),
                        value: -1.0,
                    });
                    let t2 = next_value(ctx.counter)?;
                    ctx.new_insts.push(Inst::FMul {
                        dst: Value(t2),
                        lhs: Value(t),
                        rhs: Value(c),
                    });
                    Value(t2)
                };
                current = Some(match current {
                    None => contrib,
                    Some(prev) => {
                        let nv = next_value(ctx.counter)?;
                        ctx.new_insts.push(Inst::FAdd {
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
                ctx.new_insts.push(Inst::Const {
                    dst: dst_scalars[k],
                    value: 0.0,
                });
            }
            Some(c) => {
                let z = next_value(ctx.counter)?;
                ctx.new_insts.push(Inst::Const {
                    dst: Value(z),
                    value: 0.0,
                });
                ctx.new_insts.push(Inst::FAdd {
                    dst: dst_scalars[k],
                    lhs: c,
                    rhs: Value(z),
                });
            }
        }
    }
    Ok(())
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

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum CseKey {
    Const(u32),
    FAdd(u32, u32),
    FMul(u32, u32),
    FDiv(u32, u32),
    FSqrt(u32),
    FSin(u32),
    FCos(u32),
}

fn is_side_effect(inst: &Inst) -> bool {
    matches!(inst, Inst::Store { .. })
}

fn resolve_value(rewrite: &BTreeMap<Value, Value>, v: Value) -> Value {
    let mut cur = v;
    // Bounded by rewrite chain length; no cycles possible in SSA forward pass.
    for _ in 0..64 {
        match rewrite.get(&cur) {
            Some(&next) if next != cur => cur = next,
            _ => break,
        }
    }
    cur
}

fn rewrite_inst_values(inst: &Inst, rewrite: &BTreeMap<Value, Value>) -> Inst {
    let rv = |v: Value| resolve_value(rewrite, v);
    match *inst {
        Inst::Const { dst, value } => Inst::Const { dst, value },
        Inst::FAdd { dst, lhs, rhs } => Inst::FAdd {
            dst,
            lhs: rv(lhs),
            rhs: rv(rhs),
        },
        Inst::FMul { dst, lhs, rhs } => Inst::FMul {
            dst,
            lhs: rv(lhs),
            rhs: rv(rhs),
        },
        Inst::FDiv { dst, lhs, rhs } => Inst::FDiv {
            dst,
            lhs: rv(lhs),
            rhs: rv(rhs),
        },
        Inst::FSqrt { dst, src } => Inst::FSqrt { dst, src: rv(src) },
        Inst::FSin { dst, src } => Inst::FSin { dst, src: rv(src) },
        Inst::FCos { dst, src } => Inst::FCos { dst, src: rv(src) },
        Inst::Load { dst, slot } => Inst::Load { dst, slot },
        Inst::Store { src, slot } => Inst::Store { src: rv(src), slot },
        // GA ops should not appear post-lowering, but keep behavior deterministic.
        Inst::GeomMul { dst, ty, lhs, rhs } => Inst::GeomMul {
            dst,
            ty,
            lhs: rv(lhs),
            rhs: rv(rhs),
        },
        Inst::Sandwich { dst, ty, m, a } => Inst::Sandwich {
            dst,
            ty,
            m: rv(m),
            a: rv(a),
        },
        Inst::Exp { dst, ty, src } => Inst::Exp {
            dst,
            ty,
            src: rv(src),
        },
        Inst::GaAdd { dst, ty, lhs, rhs } => Inst::GaAdd {
            dst,
            ty,
            lhs: rv(lhs),
            rhs: rv(rhs),
        },
        Inst::GaSub { dst, ty, lhs, rhs } => Inst::GaSub {
            dst,
            ty,
            lhs: rv(lhs),
            rhs: rv(rhs),
        },
        Inst::GaScale {
            dst,
            ty,
            src,
            scalar,
        } => Inst::GaScale {
            dst,
            ty,
            src: rv(src),
            scalar: rv(scalar),
        },
        Inst::Reverse { dst, ty, src } => Inst::Reverse {
            dst,
            ty,
            src: rv(src),
        },
        Inst::GradeProject {
            dst,
            ty,
            src,
            grade,
        } => Inst::GradeProject {
            dst,
            ty,
            src: rv(src),
            grade,
        },
        Inst::Wedge { dst, ty, lhs, rhs } => Inst::Wedge {
            dst,
            ty,
            lhs: rv(lhs),
            rhs: rv(rhs),
        },
        Inst::LeftContraction { dst, ty, lhs, rhs } => Inst::LeftContraction {
            dst,
            ty,
            lhs: rv(lhs),
            rhs: rv(rhs),
        },
    }
}

fn cse_key(inst: &Inst) -> Option<CseKey> {
    match *inst {
        Inst::Const { value, .. } => Some(CseKey::Const(value.to_bits())),
        Inst::FAdd { lhs, rhs, .. } => {
            let (a, b) = if lhs.0 <= rhs.0 {
                (lhs.0, rhs.0)
            } else {
                (rhs.0, lhs.0)
            };
            Some(CseKey::FAdd(a, b))
        }
        Inst::FMul { lhs, rhs, .. } => {
            let (a, b) = if lhs.0 <= rhs.0 {
                (lhs.0, rhs.0)
            } else {
                (rhs.0, lhs.0)
            };
            Some(CseKey::FMul(a, b))
        }
        Inst::FDiv { lhs, rhs, .. } => Some(CseKey::FDiv(lhs.0, rhs.0)),
        Inst::FSqrt { src, .. } => Some(CseKey::FSqrt(src.0)),
        Inst::FSin { src, .. } => Some(CseKey::FSin(src.0)),
        Inst::FCos { src, .. } => Some(CseKey::FCos(src.0)),
        // Load is not CSE'd: slot may be affected by Store ordering.
        // Store and GA ops are not CSE'd.
        Inst::Load { .. }
        | Inst::Store { .. }
        | Inst::GeomMul { .. }
        | Inst::Sandwich { .. }
        | Inst::Exp { .. }
        | Inst::GaAdd { .. }
        | Inst::GaSub { .. }
        | Inst::GaScale { .. }
        | Inst::Reverse { .. }
        | Inst::GradeProject { .. }
        | Inst::Wedge { .. }
        | Inst::LeftContraction { .. } => None,
    }
}

fn fold_const(inst: &Inst, consts: &BTreeMap<Value, f32>) -> Option<f32> {
    fn c(v: Value, consts: &BTreeMap<Value, f32>) -> Option<f32> {
        consts.get(&v).copied()
    }
    let result = match *inst {
        Inst::FAdd { lhs, rhs, .. } => {
            let (a, b) = (c(lhs, consts)?, c(rhs, consts)?);
            a + b
        }
        Inst::FMul { lhs, rhs, .. } => {
            let (a, b) = (c(lhs, consts)?, c(rhs, consts)?);
            a * b
        }
        Inst::FDiv { lhs, rhs, .. } => {
            let (a, b) = (c(lhs, consts)?, c(rhs, consts)?);
            if b == 0.0 {
                // Preserve runtime DivisionByZero / non-finite semantics.
                return None;
            }
            a / b
        }
        Inst::FSqrt { src, .. } => {
            let a = c(src, consts)?;
            if a < 0.0 {
                // Preserve runtime non-finite error path.
                return None;
            }
            a.sqrt()
        }
        Inst::FSin { src, .. } => c(src, consts)?.sin(),
        Inst::FCos { src, .. } => c(src, consts)?.cos(),
        _ => return None,
    };
    if result.is_finite() {
        Some(result)
    } else {
        // Conservative: do not materialize NaN/Inf constants.
        None
    }
}

fn simplify_alias(_inst: &Inst, _consts: &BTreeMap<Value, f32>) -> Option<Value> {
    // Intentionally disabled: algebraic identities like x+0, x*1, x/1 can change
    // IEEE-754 edge-case behavior (-0.0, NaN payload/signaling) and are not proven
    // semantically identical for all runtime values. We rely on const-fold (only
    // when both operands are known finite consts and result is finite), CSE, and DCE.
    None
}

fn optimize_insts_once(insts: Vec<Inst>, ret: Option<Value>) -> (Vec<Inst>, Option<Value>, bool) {
    let mut consts: BTreeMap<Value, f32> = BTreeMap::new();
    let mut cse: BTreeMap<CseKey, Value> = BTreeMap::new();
    let mut rewrite: BTreeMap<Value, Value> = BTreeMap::new();
    let mut out: Vec<Inst> = Vec::with_capacity(insts.len());
    let mut changed = false;

    for inst in &insts {
        let inst = rewrite_inst_values(inst, &rewrite);
        let dst = inst.dst();

        // Constant folding.
        if let (Some(dstv), Some(value)) = (dst, fold_const(&inst, &consts)) {
            let folded = Inst::Const { dst: dstv, value };
            if let Some(key) = cse_key(&folded) {
                if let Some(&existing) = cse.get(&key) {
                    rewrite.insert(dstv, existing);
                    changed = true;
                    continue;
                }
                cse.insert(key, dstv);
            }
            consts.insert(dstv, value);
            out.push(folded);
            changed = true;
            continue;
        }

        // Algebraic alias simplification (copy/identity propagation).
        if let (Some(dstv), Some(alias)) = (dst, simplify_alias(&inst, &consts)) {
            let alias = resolve_value(&rewrite, alias);
            if alias != dstv {
                rewrite.insert(dstv, alias);
                // Propagate known-const info through alias.
                if let Some(&v) = consts.get(&alias) {
                    consts.insert(dstv, v);
                }
                changed = true;
                continue;
            }
        }

        // CSE for pure instructions.
        if let (Some(dstv), Some(key)) = (dst, cse_key(&inst)) {
            if let Some(&existing) = cse.get(&key) {
                rewrite.insert(dstv, existing);
                if let Some(&v) = consts.get(&existing) {
                    consts.insert(dstv, v);
                }
                changed = true;
                continue;
            }
            cse.insert(key, dstv);
        }

        if let Inst::Const { dst: dstv, value } = inst {
            if value.is_finite() {
                consts.insert(dstv, value);
            }
        }

        out.push(inst);
    }

    if !changed {
        changed = out != insts;
    }

    let new_ret = ret.map(|v| resolve_value(&rewrite, v));
    if new_ret != ret {
        // ret changed
        return (out, new_ret, true);
    }

    (out, new_ret, changed)
}

fn dce_insts_once(insts: Vec<Inst>, ret: Option<Value>) -> (Vec<Inst>, bool) {
    let mut used: BTreeSet<Value> = BTreeSet::new();
    if let Some(r) = ret {
        used.insert(r);
    }
    // Always keep side-effecting instructions and conservatively keep Load/Store.
    for inst in &insts {
        if is_side_effect(inst) || matches!(inst, Inst::Load { .. }) {
            for v in inst.referenced_values() {
                used.insert(v);
            }
            if let Some(dst) = inst.dst() {
                used.insert(dst);
            }
        }
    }

    // SSA defs dominate uses, so a backward mark pass is sufficient.
    let mut keep: Vec<bool> = vec![false; insts.len()];
    for _ in 0..2 {
        let mut progressed = false;
        for i in (0..insts.len()).rev() {
            let inst = &insts[i];
            let must_keep = is_side_effect(inst) || matches!(inst, Inst::Load { .. });
            let dst_used = inst.dst().is_some_and(|d| used.contains(&d));
            if must_keep || dst_used {
                if !keep[i] {
                    keep[i] = true;
                    progressed = true;
                }
                for v in inst.referenced_values() {
                    if used.insert(v) {
                        progressed = true;
                    }
                }
            }
        }
        if !progressed {
            break;
        }
    }

    let mut out: Vec<Inst> = Vec::with_capacity(insts.len());
    let mut changed = false;
    for (i, inst) in insts.into_iter().enumerate() {
        if keep[i] {
            out.push(inst);
        } else {
            changed = true;
        }
    }
    (out, changed)
}

fn optimize_insts(insts: Vec<Inst>, ret: Option<Value>) -> (Vec<Inst>, Option<Value>) {
    let mut current = insts;
    let mut current_ret = ret;
    // Bounded iterations; SSA acyclic so stabilizes quickly.
    for _ in 0..8 {
        let (after_fold, ret_after_fold, changed_fold) = optimize_insts_once(current, current_ret);
        let (after_dce, changed_dce) = dce_insts_once(after_fold, ret_after_fold);
        current = after_dce;
        current_ret = ret_after_fold;
        if !changed_fold && !changed_dce {
            break;
        }
    }
    (current, current_ret)
}

fn inst_blade_count(inst: &Inst) -> Result<usize, LowerError> {
    match inst {
        Inst::GeomMul { ty, .. }
        | Inst::Sandwich { ty, .. }
        | Inst::Exp { ty, .. }
        | Inst::GaAdd { ty, .. }
        | Inst::GaSub { ty, .. }
        | Inst::GaScale { ty, .. }
        | Inst::Reverse { ty, .. }
        | Inst::GradeProject { ty, .. }
        | Inst::Wedge { ty, .. }
        | Inst::LeftContraction { ty, .. } => Ok(ty.blade_count()),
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

/// Rewrite a non-GA instruction, projecting any GA SSA values to their scalar
/// component (blade 0) where they are consumed by scalar IR.
fn lower_scalar_inst(
    mapping: &BTreeMap<Value, Vec<Value>>,
    inst: &Inst,
) -> Result<Inst, LowerError> {
    match inst {
        Inst::Const { dst, value } => Ok(Inst::Const {
            dst: *dst,
            value: *value,
        }),
        Inst::FAdd { dst, lhs, rhs } => Ok(Inst::FAdd {
            dst: *dst,
            lhs: scalar_projection(mapping, *lhs)?,
            rhs: scalar_projection(mapping, *rhs)?,
        }),
        Inst::FMul { dst, lhs, rhs } => Ok(Inst::FMul {
            dst: *dst,
            lhs: scalar_projection(mapping, *lhs)?,
            rhs: scalar_projection(mapping, *rhs)?,
        }),
        Inst::FDiv { dst, lhs, rhs } => Ok(Inst::FDiv {
            dst: *dst,
            lhs: scalar_projection(mapping, *lhs)?,
            rhs: scalar_projection(mapping, *rhs)?,
        }),
        Inst::FSqrt { dst, src } => Ok(Inst::FSqrt {
            dst: *dst,
            src: scalar_projection(mapping, *src)?,
        }),
        Inst::FSin { dst, src } => Ok(Inst::FSin {
            dst: *dst,
            src: scalar_projection(mapping, *src)?,
        }),
        Inst::FCos { dst, src } => Ok(Inst::FCos {
            dst: *dst,
            src: scalar_projection(mapping, *src)?,
        }),
        Inst::Load { dst, slot } => Ok(Inst::Load {
            dst: *dst,
            slot: *slot,
        }),
        Inst::Store { src, slot } => Ok(Inst::Store {
            src: scalar_projection(mapping, *src)?,
            slot: *slot,
        }),
        other => Err(LowerError::UnsupportedInst(format!("{other:?}"))),
    }
}

/// Project a (possibly GA) SSA value to its scalar component (blade 0).
///
/// GA values are represented internally by a vector of scalar SSA values; when
/// such a value is consumed by a scalar instruction or by `ret`, only the
/// scalar (blade 0) component can be represented in scalar IR. Scalar values
/// are returned unchanged. This is the documented projection contract for
/// mixed GA/scalar functions.
fn scalar_projection(
    mapping: &BTreeMap<Value, Vec<Value>>,
    value: Value,
) -> Result<Value, LowerError> {
    if let Some(scalars) = mapping.get(&value) {
        if scalars.is_empty() {
            return Err(LowerError::Internal(format!(
                "empty blade mapping for value {}",
                value.0
            )));
        }
        Ok(scalars[0])
    } else {
        Ok(value)
    }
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
    out_mask: u64,
) -> Result<(), LowerError> {
    let n = sig.blade_count();
    if lhs.len() != n || rhs.len() != n || dst.len() != n {
        return Err(LowerError::DimensionMismatch {
            expected: n,
            found: lhs.len().min(rhs.len()).min(dst.len()),
        });
    }
    for k in 0..n {
        if !blade_demanded(out_mask, k) {
            new_insts.push(Inst::Const {
                dst: dst[k],
                value: 0.0,
            });
            continue;
        }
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

    // === T-281b: lowering GA->scalar/ret tests (corrected)

    #[test]
    fn ga_value_projects_to_blade_0_in_scalar_inst() {
        // GA dst (v1) is used by scalar FAdd; lowering must replace it with blade-0 scalar.
        let s = sig();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        let f = Function::new(
            "project_test",
            vec![Value(10), Value(11)],
            vec![
                Inst::GeomMul {
                    dst: Value(1),
                    ty,
                    lhs: Value(10),
                    rhs: Value(11),
                },
                Inst::Const {
                    dst: Value(30),
                    value: 5.0,
                },
                Inst::FAdd {
                    dst: Value(20),
                    lhs: Value(1), // GA value -> must become blade 0 scalar
                    rhs: Value(30),
                },
            ],
            Some(Value(20)),
        );
        let m = Module::new(vec![f]);
        let lowered = lower_ga_ops(&m).unwrap();
        let func = &lowered.functions[0];
        // max id among params/values is 30, so GA dst scalars start at 31.
        // First allocated scalar for dst Value(1) is blade 0 = Value(31).
        let mut found = false;
        for inst in &func.insts {
            if let Inst::FAdd { dst, lhs, rhs } = inst {
                if *dst == Value(20) {
                    assert_eq!(
                        *lhs,
                        Value(31),
                        "GA operand must be projected to blade-0 scalar"
                    );
                    assert_eq!(*rhs, Value(30), "scalar operand must remain unchanged");
                    found = true;
                }
            }
        }
        assert!(found, "lowered function must contain projected FAdd");
        assert_eq!(func.ret, Some(Value(20)));
    }

    #[test]
    fn mixed_ga_scalar_function_validates_and_executes() {
        // Mixed GA+scalar: scalar multivector 2.0 * 3.0 = 6.0, then +4.0 => 10.0.
        let s = sig();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        let f = Function::new(
            "mixed",
            vec![Value(10), Value(11)],
            vec![
                Inst::GeomMul {
                    dst: Value(1),
                    ty,
                    lhs: Value(10),
                    rhs: Value(11),
                },
                Inst::Const {
                    dst: Value(2),
                    value: 4.0,
                },
                Inst::FAdd {
                    dst: Value(3),
                    lhs: Value(1), // GA result projected to blade 0
                    rhs: Value(2),
                },
            ],
            Some(Value(3)),
        );
        let m = Module::new(vec![f.clone()]);
        let before = m.clone();
        let lowered = lower_ga_ops(&m).expect("lowering should succeed");
        assert_eq!(m, before, "lowering must not mutate original module");
        for func in &lowered.functions {
            for inst in &func.insts {
                assert!(!inst.is_ga(), "lowered inst should not be GA: {inst:?}");
            }
        }
        let res = crate::ga_backend::runtime::execute_module(&lowered, "mixed", &[2.0, 3.0])
            .expect("runtime execution should succeed");
        assert_eq!(res.return_value, Some(10.0));
    }

    #[test]
    fn ret_scalar_and_ga_projection() {
        let s = sig();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };

        // Scalar return remains unchanged.
        let f_scalar = Function::new(
            "ret_scalar",
            vec![],
            vec![Inst::Const {
                dst: Value(1),
                value: 42.0,
            }],
            Some(Value(1)),
        );
        let lowered_scalar = lower_ga_ops(&Module::new(vec![f_scalar])).unwrap();
        assert_eq!(lowered_scalar.functions[0].ret, Some(Value(1)));
        let res_scalar =
            crate::ga_backend::runtime::execute_module(&lowered_scalar, "ret_scalar", &[]).unwrap();
        assert_eq!(res_scalar.return_value, Some(42.0));

        // GA return is projected to blade 0.
        // 5.0 (scalar multivector) * 7.0 => blade 0 = 35.0
        let f_ga = Function::new(
            "ret_ga",
            vec![Value(10), Value(11)],
            vec![Inst::GeomMul {
                dst: Value(1),
                ty,
                lhs: Value(10),
                rhs: Value(11),
            }],
            Some(Value(1)),
        );
        let m_ga = Module::new(vec![f_ga.clone()]);
        let before = m_ga.clone();
        let lowered_ga = lower_ga_ops(&m_ga).unwrap();
        assert_eq!(m_ga, before, "lowering must not mutate original module");
        // GA dst v1 was preallocated starting at max(11)+1 = 12, blade 0 => Value(12)
        assert_eq!(
            lowered_ga.functions[0].ret,
            Some(Value(12)),
            "GA ret must be projected to blade-0 scalar"
        );
        let res_ga =
            crate::ga_backend::runtime::execute_module(&lowered_ga, "ret_ga", &[5.0, 7.0]).unwrap();
        assert_eq!(res_ga.return_value, Some(35.0));
    }

    #[test]
    fn lowering_error_no_partial_mutations() {
        // When lowering fails, the original module should not be mutated.
        let s = sig();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        let f = Function::new(
            "should_not_mutate",
            vec![],
            vec![Inst::GeomMul {
                dst: Value(1),
                ty,
                lhs: Value(2), // undefined - will cause error
                rhs: Value(3),
            }],
            None,
        );
        let m = Module::new(vec![f]);
        let original_insts = m.functions[0].insts.clone();
        // Lowering should fail
        let result = lower_ga_ops(&m);
        assert!(result.is_err(), "lowering should fail for undefined lhs");
        // Original module should be unchanged
        assert_eq!(
            m.functions[0].insts, original_insts,
            "module should not be mutated on lowering error"
        );
    }

    fn run_scalar(module: &Module, name: &str, inputs: &[f32]) -> f32 {
        crate::ga_backend::runtime::execute_module(module, name, inputs)
            .unwrap()
            .return_value
            .unwrap()
    }

    fn assert_close(actual: f32, expected: f32, ctx: &str) {
        assert!(
            (actual - expected).abs() <= 1e-6,
            "{ctx}: expected {expected}, got {actual}"
        );
    }

    fn scalar_oracle_case(p: u8, q: u8, r: u8) {
        let sig = Signature::new(p, q, r).unwrap();
        let ty = GaType {
            sig,
            mask: BladeMask::full(sig.dimension()).unwrap(),
        };
        let add = Module::new(vec![Function::new(
            "f",
            vec![Value(0), Value(1)],
            vec![Inst::GaAdd {
                dst: Value(2),
                ty,
                lhs: Value(0),
                rhs: Value(1),
            }],
            Some(Value(2)),
        )]);
        let sub = Module::new(vec![Function::new(
            "f",
            vec![Value(0), Value(1)],
            vec![Inst::GaSub {
                dst: Value(2),
                ty,
                lhs: Value(0),
                rhs: Value(1),
            }],
            Some(Value(2)),
        )]);
        let scale = Module::new(vec![Function::new(
            "f",
            vec![Value(0), Value(1)],
            vec![Inst::GaScale {
                dst: Value(2),
                ty,
                src: Value(0),
                scalar: Value(1),
            }],
            Some(Value(2)),
        )]);
        let rev = Module::new(vec![Function::new(
            "f",
            vec![Value(0)],
            vec![Inst::Reverse {
                dst: Value(1),
                ty,
                src: Value(0),
            }],
            Some(Value(1)),
        )]);
        let g0 = Module::new(vec![Function::new(
            "f",
            vec![Value(0)],
            vec![Inst::GradeProject {
                dst: Value(1),
                ty,
                src: Value(0),
                grade: 0,
            }],
            Some(Value(1)),
        )]);
        let g1 = Module::new(vec![Function::new(
            "f",
            vec![Value(0)],
            vec![Inst::GradeProject {
                dst: Value(1),
                ty,
                src: Value(0),
                grade: 1,
            }],
            Some(Value(1)),
        )]);
        let wedge = Module::new(vec![Function::new(
            "f",
            vec![Value(0), Value(1)],
            vec![Inst::Wedge {
                dst: Value(2),
                ty,
                lhs: Value(0),
                rhs: Value(1),
            }],
            Some(Value(2)),
        )]);
        let inner = Module::new(vec![Function::new(
            "f",
            vec![Value(0), Value(1)],
            vec![Inst::LeftContraction {
                dst: Value(2),
                ty,
                lhs: Value(0),
                rhs: Value(1),
            }],
            Some(Value(2)),
        )]);
        assert_close(run_scalar(&add, "f", &[2.0, 3.5]), 5.5, "add");
        assert_close(run_scalar(&sub, "f", &[2.0, 3.5]), -1.5, "sub");
        assert_close(run_scalar(&scale, "f", &[2.0, 3.5]), 7.0, "scale");
        assert_close(run_scalar(&rev, "f", &[7.25]), 7.25, "reverse");
        assert_close(run_scalar(&g0, "f", &[9.0]), 9.0, "grade0");
        assert_close(run_scalar(&g1, "f", &[9.0]), 0.0, "grade1");
        assert_close(run_scalar(&wedge, "f", &[3.0, 4.0]), 12.0, "wedge");
        assert_close(run_scalar(&inner, "f", &[3.0, 4.0]), 12.0, "inner");
    }

    #[test]
    fn new_ops_scalar_oracles_pga3d_and_cga() {
        scalar_oracle_case(3, 0, 1);
        scalar_oracle_case(4, 1, 0);
    }

    fn parity_case(p: u8, q: u8, r: u8) {
        let sig_ir = Signature::new(p, q, r).unwrap();
        let sig_cl = crate::ga_clifford::CliffordSignature::new(p, q, r).unwrap();
        let ty = GaType {
            sig: sig_ir,
            mask: BladeMask::full(sig_ir.dimension()).unwrap(),
        };
        let (a0, b0) = (1.5f32, -2.0f32);
        let mut a = [0.0f32; 64];
        let mut b = [0.0f32; 64];
        a[0] = a0;
        b[0] = b0;
        let prod = crate::ga_clifford::geometric_product_sparse(&sig_cl, &a, &b).unwrap();
        let rev_a = crate::ga_clifford::reverse_multivector(&sig_cl, &a);
        let add = Module::new(vec![Function::new(
            "f",
            vec![Value(0), Value(1)],
            vec![Inst::GaAdd {
                dst: Value(2),
                ty,
                lhs: Value(0),
                rhs: Value(1),
            }],
            Some(Value(2)),
        )]);
        let sub = Module::new(vec![Function::new(
            "f",
            vec![Value(0), Value(1)],
            vec![Inst::GaSub {
                dst: Value(2),
                ty,
                lhs: Value(0),
                rhs: Value(1),
            }],
            Some(Value(2)),
        )]);
        let scale = Module::new(vec![Function::new(
            "f",
            vec![Value(0), Value(1)],
            vec![Inst::GaScale {
                dst: Value(2),
                ty,
                src: Value(0),
                scalar: Value(1),
            }],
            Some(Value(2)),
        )]);
        let rev = Module::new(vec![Function::new(
            "f",
            vec![Value(0)],
            vec![Inst::Reverse {
                dst: Value(1),
                ty,
                src: Value(0),
            }],
            Some(Value(1)),
        )]);
        let wedge = Module::new(vec![Function::new(
            "f",
            vec![Value(0), Value(1)],
            vec![Inst::Wedge {
                dst: Value(2),
                ty,
                lhs: Value(0),
                rhs: Value(1),
            }],
            Some(Value(2)),
        )]);
        let inner = Module::new(vec![Function::new(
            "f",
            vec![Value(0), Value(1)],
            vec![Inst::LeftContraction {
                dst: Value(2),
                ty,
                lhs: Value(0),
                rhs: Value(1),
            }],
            Some(Value(2)),
        )]);
        let gp0 = Module::new(vec![Function::new(
            "f",
            vec![Value(0)],
            vec![Inst::GradeProject {
                dst: Value(1),
                ty,
                src: Value(0),
                grade: 0,
            }],
            Some(Value(1)),
        )]);
        assert_close(run_scalar(&add, "f", &[a0, b0]), a0 + b0, "add");
        assert_close(run_scalar(&sub, "f", &[a0, b0]), a0 - b0, "sub");
        assert_close(run_scalar(&scale, "f", &[a0, 3.0]), a0 * 3.0, "scale");
        assert_close(run_scalar(&rev, "f", &[a0]), rev_a[0], "reverse");
        assert_close(run_scalar(&wedge, "f", &[a0, b0]), prod[0], "wedge");
        assert_close(run_scalar(&inner, "f", &[a0, b0]), prod[0], "inner");
        assert_close(run_scalar(&gp0, "f", &[a0]), a0, "grade0");
    }

    #[test]
    fn new_ops_parity_with_ga_clifford_pga3d_cga_null_basis() {
        parity_case(3, 0, 1);
        parity_case(4, 1, 0);
        parity_case(2, 0, 1);
    }

    #[test]
    fn new_ops_invalid_grade_and_determinism() {
        let s = Signature::new(3, 0, 1).unwrap();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        let bad = Function::new(
            "bad",
            vec![Value(0)],
            vec![Inst::GradeProject {
                dst: Value(1),
                ty,
                src: Value(0),
                grade: 5,
            }],
            Some(Value(1)),
        );
        let err = bad.validate().unwrap_err();
        assert!(matches!(err, IrError::InvalidGrade { grade: 5, max: 4 }));

        let ok = Module::new(vec![Function::new(
            "ok",
            vec![Value(0), Value(1)],
            vec![
                Inst::GaAdd {
                    dst: Value(2),
                    ty,
                    lhs: Value(0),
                    rhs: Value(1),
                },
                Inst::Reverse {
                    dst: Value(3),
                    ty,
                    src: Value(2),
                },
                Inst::GradeProject {
                    dst: Value(4),
                    ty,
                    src: Value(3),
                    grade: 0,
                },
            ],
            Some(Value(4)),
        )]);
        let a = crate::ga_backend::runtime::execute_module(&ok, "ok", &[1.0, 2.0]).unwrap();
        let b = crate::ga_backend::runtime::execute_module(&ok, "ok", &[1.0, 2.0]).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn new_ops_lowering_limit_and_signature_mismatch() {
        let s = Signature::new(3, 0, 1).unwrap();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        let s2 = Signature::new(2, 0, 0).unwrap();
        let ty2 = GaType {
            sig: s2,
            mask: BladeMask::full(2).unwrap(),
        };
        let f = Function::new(
            "mismatch",
            vec![Value(0), Value(1)],
            vec![
                Inst::Reverse {
                    dst: Value(2),
                    ty: ty2,
                    src: Value(0),
                },
                Inst::GaAdd {
                    dst: Value(3),
                    ty,
                    lhs: Value(2),
                    rhs: Value(1),
                },
            ],
            Some(Value(3)),
        );
        let err = f.validate().unwrap_err();
        assert!(matches!(
            err,
            IrError::SignatureMismatch { .. } | IrError::TypeMismatch { .. }
        ));

        let huge = Function::new(
            "huge",
            vec![Value(u32::MAX - 2)],
            vec![Inst::GaAdd {
                dst: Value(0),
                ty,
                lhs: Value(u32::MAX - 2),
                rhs: Value(u32::MAX - 2),
            }],
            Some(Value(0)),
        );
        let m = Module::new(vec![huge]);
        let err = lower_ga_ops(&m).unwrap_err();
        assert!(matches!(err, LowerError::LimitExceeded { .. }));
    }

    fn t314_fixture_module() -> Module {
        let sig = Signature::new(4, 1, 0).unwrap();
        let mask = BladeMask::full(sig.dimension()).unwrap();
        let ty = GaType { sig, mask };
        // 2x Sandwich + 2x GeomMul + Store/Load, CGA Cl(4,1,0), 32 blades.
        let function = Function::new(
            "cga_sandwich_chain",
            vec![Value(0), Value(1), Value(2)],
            vec![
                Inst::Sandwich {
                    dst: Value(3),
                    ty,
                    m: Value(1),
                    a: Value(0),
                },
                Inst::GeomMul {
                    dst: Value(4),
                    ty,
                    lhs: Value(3),
                    rhs: Value(2),
                },
                Inst::Sandwich {
                    dst: Value(5),
                    ty,
                    m: Value(2),
                    a: Value(4),
                },
                Inst::GeomMul {
                    dst: Value(6),
                    ty,
                    lhs: Value(5),
                    rhs: Value(1),
                },
                Inst::Store {
                    src: Value(6),
                    slot: 0,
                },
                Inst::Load {
                    dst: Value(7),
                    slot: 0,
                },
            ],
            Some(Value(7)),
        );
        Module::new(vec![function])
    }

    fn count_scalar_ops(func: &Function) -> (usize, usize) {
        let mut total = 0usize;
        let mut f32_ops = 0usize;
        for inst in &func.insts {
            total += 1;
            match inst {
                Inst::FAdd { .. }
                | Inst::FMul { .. }
                | Inst::FDiv { .. }
                | Inst::FSqrt { .. }
                | Inst::FSin { .. }
                | Inst::FCos { .. } => {
                    f32_ops += 1;
                }
                _ => {}
            }
        }
        (total, f32_ops)
    }

    #[test]
    fn t314_fixture_optimization_reduces_instruction_count() {
        let m = t314_fixture_module();
        let before = lower_ga_ops_unoptimized(&m).unwrap();
        let after = lower_ga_ops(&m).unwrap();
        let (before_total, before_f32) = count_scalar_ops(&before.functions[0]);
        let (after_total, after_f32) = count_scalar_ops(&after.functions[0]);
        // Store/Load and return semantics must remain.
        assert!(after.functions[0]
            .insts
            .iter()
            .any(|i| matches!(i, Inst::Store { .. })));
        assert!(after.functions[0]
            .insts
            .iter()
            .any(|i| matches!(i, Inst::Load { .. })));
        assert!(after.functions[0].ret.is_some());
        // Mask-aware lowering (T-303g) reduces generation even before DCE/CSE:
        // only blade 0 is observable (Store + scalar ret projection) in this fixture.
        // The remaining work is the mathematically needed blade-0 contribution chain.
        assert!(
            before_total < 18_500,
            "unoptimized generation should be below pre-T-303g baseline: before_total={before_total} before_f32={before_f32}"
        );
        assert!(
            before_f32 < 15_300,
            "unoptimized f32 generation should be below pre-T-303g baseline: before_total={before_total} before_f32={before_f32}"
        );
        // Optimization must still reduce further.
        assert!(
            after_total < before_total,
            "expected optimized total < before: before_total={before_total} before_f32={before_f32} after_total={after_total} after_f32={after_f32}"
        );
        assert!(
            after_f32 < before_f32,
            "expected optimized f32 ops < before: before_total={before_total} before_f32={before_f32} after_total={after_total} after_f32={after_f32}"
        );
        // Honest post-T-303g numbers (update if a proven-safe improvement changes them).
        assert_eq!(
            (before_total, before_f32, after_total, after_f32),
            (15503, 12760, 5008, 5003),
            "T-314 fixture counts changed; verify semantics and update this honest baseline"
        );
        // Deterministic.
        let after2 = lower_ga_ops(&m).unwrap();
        assert_eq!(after, after2);
        // Semantic parity on representative inputs (scalar multivectors via params).
        for &(p, s, t) in &[
            (0.0f32, 1.0f32, 1.0f32),
            (1.0, 2.0, 3.0),
            (-0.5, 0.25, 4.0),
            (0.125, -2.0, 0.75),
        ] {
            let b = run_scalar(&before, "cga_sandwich_chain", &[p, s, t]);
            let a = run_scalar(&after, "cga_sandwich_chain", &[p, s, t]);
            assert!(
                (a - b).abs() <= 1e-4,
                "parity mismatch p={p} s={s} t={t} before={b} after={a}"
            );
        }
        eprintln!(
            "T-314 fixture lower.rs: before_total={before_total} before_f32={before_f32} after_total={after_total} after_f32={after_f32}"
        );
    }

    #[test]
    fn const_fold_safe_finite() {
        let f = Function::new(
            "fold",
            vec![],
            vec![
                Inst::Const {
                    dst: Value(0),
                    value: 2.0,
                },
                Inst::Const {
                    dst: Value(1),
                    value: 3.0,
                },
                Inst::FAdd {
                    dst: Value(2),
                    lhs: Value(0),
                    rhs: Value(1),
                },
                Inst::FMul {
                    dst: Value(3),
                    lhs: Value(2),
                    rhs: Value(0),
                },
            ],
            Some(Value(3)),
        );
        let lowered = lower_ga_ops(&Module::new(vec![f])).unwrap();
        let func = &lowered.functions[0];
        assert!(func.insts.iter().all(|i| matches!(i, Inst::Const { .. })));
        let res = run_scalar(&lowered, "fold", &[]);
        assert_close(res, 10.0, "fold");
    }

    #[test]
    fn const_fold_preserves_runtime_errors() {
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
        let err =
            crate::ga_backend::runtime::execute_module(&lower_ga_ops(&div0).unwrap(), "div0", &[])
                .unwrap_err();
        assert!(matches!(
            err,
            crate::ga_backend::runtime::RuntimeError::DivisionByZero
        ));

        let sqrt_neg = Module::new(vec![Function::new(
            "sqrt_neg",
            vec![],
            vec![
                Inst::Const {
                    dst: Value(0),
                    value: -1.0,
                },
                Inst::FSqrt {
                    dst: Value(1),
                    src: Value(0),
                },
            ],
            Some(Value(1)),
        )]);
        let err = crate::ga_backend::runtime::execute_module(
            &lower_ga_ops(&sqrt_neg).unwrap(),
            "sqrt_neg",
            &[],
        )
        .unwrap_err();
        assert!(matches!(
            err,
            crate::ga_backend::runtime::RuntimeError::NonFinite(_)
        ));

        let overflow = Module::new(vec![Function::new(
            "overflow",
            vec![],
            vec![
                Inst::Const {
                    dst: Value(0),
                    value: f32::MAX,
                },
                Inst::Const {
                    dst: Value(1),
                    value: f32::MAX,
                },
                Inst::FMul {
                    dst: Value(2),
                    lhs: Value(0),
                    rhs: Value(1),
                },
            ],
            Some(Value(2)),
        )]);
        let lowered_over = lower_ga_ops(&overflow).unwrap();
        for inst in &lowered_over.functions[0].insts {
            if let Inst::Const { value, .. } = inst {
                assert!(value.is_finite());
            }
        }
        let err =
            crate::ga_backend::runtime::execute_module(&lowered_over, "overflow", &[]).unwrap_err();
        assert!(matches!(
            err,
            crate::ga_backend::runtime::RuntimeError::NonFinite(_)
        ));
    }

    #[test]
    fn cse_collapses_duplicate_pure_chains() {
        let f = Function::new(
            "cse",
            vec![Value(0), Value(1)],
            vec![
                Inst::FAdd {
                    dst: Value(2),
                    lhs: Value(0),
                    rhs: Value(1),
                },
                Inst::FAdd {
                    dst: Value(3),
                    lhs: Value(0),
                    rhs: Value(1),
                },
                Inst::FMul {
                    dst: Value(4),
                    lhs: Value(2),
                    rhs: Value(3),
                },
            ],
            Some(Value(4)),
        );
        let lowered = lower_ga_ops(&Module::new(vec![f])).unwrap();
        let func = &lowered.functions[0];
        let add_count = func
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::FAdd { .. }))
            .count();
        assert_eq!(
            add_count, 1,
            "duplicate add should be CSE'd: {:?}",
            func.insts
        );
        let res = run_scalar(&lowered, "cse", &[2.0, 5.0]);
        assert_close(res, 49.0, "cse");
    }

    #[test]
    fn dce_removes_dead_pure_but_keeps_store_and_ret() {
        let f = Function::new(
            "dce",
            vec![Value(0)],
            vec![
                Inst::Const {
                    dst: Value(1),
                    value: 10.0,
                },
                Inst::FMul {
                    dst: Value(2),
                    lhs: Value(0),
                    rhs: Value(1),
                }, // dead
                Inst::Const {
                    dst: Value(3),
                    value: 7.0,
                },
                Inst::Store {
                    src: Value(3),
                    slot: 1,
                },
                Inst::Load {
                    dst: Value(4),
                    slot: 1,
                },
            ],
            Some(Value(4)),
        );
        let lowered = lower_ga_ops(&Module::new(vec![f])).unwrap();
        let func = &lowered.functions[0];
        assert!(
            !func.insts.iter().any(|i| matches!(i, Inst::FMul { .. })),
            "dead mul must be removed"
        );
        assert!(
            func.insts.iter().any(|i| matches!(i, Inst::Store { .. })),
            "store must remain"
        );
        assert!(
            func.insts.iter().any(|i| matches!(i, Inst::Load { .. })),
            "load must remain"
        );
        assert_eq!(func.ret, Some(Value(4)));
        let res = crate::ga_backend::runtime::execute_module(&lowered, "dce", &[3.0]).unwrap();
        assert_eq!(res.return_value, Some(7.0));
        assert_eq!(res.slots.get(1).copied(), Some(7.0));
    }

    #[test]
    fn lowering_is_deterministic_and_byte_identical() {
        let m = t314_fixture_module();
        let a = lower_ga_ops(&m).unwrap();
        let b = lower_ga_ops(&m).unwrap();
        assert_eq!(a, b);
        // Also deterministic on new-ops mix.
        let s = Signature::new(3, 0, 1).unwrap();
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        let m2 = Module::new(vec![Function::new(
            "mix",
            vec![Value(0), Value(1), Value(2)],
            vec![
                Inst::GaAdd {
                    dst: Value(3),
                    ty,
                    lhs: Value(0),
                    rhs: Value(1),
                },
                Inst::GaSub {
                    dst: Value(4),
                    ty,
                    lhs: Value(3),
                    rhs: Value(2),
                },
                Inst::GaScale {
                    dst: Value(5),
                    ty,
                    src: Value(4),
                    scalar: Value(1),
                },
                Inst::Reverse {
                    dst: Value(6),
                    ty,
                    src: Value(5),
                },
                Inst::GradeProject {
                    dst: Value(7),
                    ty,
                    src: Value(6),
                    grade: 0,
                },
                Inst::Wedge {
                    dst: Value(8),
                    ty,
                    lhs: Value(7),
                    rhs: Value(1),
                },
                Inst::LeftContraction {
                    dst: Value(9),
                    ty,
                    lhs: Value(8),
                    rhs: Value(2),
                },
            ],
            Some(Value(9)),
        )]);
        let l1 = lower_ga_ops(&m2).unwrap();
        let l2 = lower_ga_ops(&m2).unwrap();
        assert_eq!(l1, l2);
    }

    fn assert_chain_laziness_parity() {
        let sig = Signature::new(3, 0, 0).unwrap(); // 8 blades
        let mask = BladeMask::full(sig.dimension()).unwrap();
        let ty = GaType { sig, mask };

        // Chain where only blade 0 is observable via ret/Store; internal blades must
        // still contribute correctly through products/sandwich.
        let chain = Module::new(vec![Function::new(
            "chain",
            vec![Value(0), Value(1), Value(2)],
            vec![
                Inst::GeomMul {
                    dst: Value(3),
                    ty,
                    lhs: Value(0),
                    rhs: Value(1),
                },
                Inst::Sandwich {
                    dst: Value(4),
                    ty,
                    m: Value(1),
                    a: Value(3),
                },
                Inst::GeomMul {
                    dst: Value(5),
                    ty,
                    lhs: Value(4),
                    rhs: Value(2),
                },
                Inst::Store {
                    src: Value(5),
                    slot: 0,
                },
                Inst::Load {
                    dst: Value(6),
                    slot: 0,
                },
            ],
            Some(Value(6)),
        )]);
        let unopt = lower_ga_ops_unoptimized(&chain).unwrap();
        let opt = lower_ga_ops(&chain).unwrap();
        for &(a, b, c) in &[
            (0.0f32, 1.0, 1.0),
            (1.0, 2.0, 3.0),
            (-0.5, 0.25, 4.0),
            (0.125, -2.0, 0.75),
            (1000.0, 0.001, -3.0),
        ] {
            let u = run_scalar(&unopt, "chain", &[a, b, c]);
            let o = run_scalar(&opt, "chain", &[a, b, c]);
            assert!(
                (u - o).abs() <= 1e-3,
                "parity a={a} b={b} c={c} unopt={u} opt={o}"
            );
        }
        // Determinism.
        let opt2 = lower_ga_ops(&chain).unwrap();
        assert_eq!(opt, opt2);
    }

    fn assert_observable_errors_preserved_after_lowering() {
        let sig = Signature::new(3, 0, 0).unwrap(); // 8 blades
        let mask = BladeMask::full(sig.dimension()).unwrap();
        let ty = GaType { sig, mask };

        // Observable div0 must still error after lazy lowering.
        let div0 = Module::new(vec![Function::new(
            "div0",
            vec![Value(0)],
            vec![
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
        let lowered = lower_ga_ops(&div0).unwrap();
        let err = crate::ga_backend::runtime::execute_module(&lowered, "div0", &[1.0]).unwrap_err();
        assert!(matches!(
            err,
            crate::ga_backend::runtime::RuntimeError::DivisionByZero
        ));

        // Observable sqrt(-1) must still error.
        let sqrt_neg = Module::new(vec![Function::new(
            "sqrt_neg",
            vec![],
            vec![
                Inst::Const {
                    dst: Value(0),
                    value: -1.0,
                },
                Inst::FSqrt {
                    dst: Value(1),
                    src: Value(0),
                },
            ],
            Some(Value(1)),
        )]);
        let lowered = lower_ga_ops(&sqrt_neg).unwrap();
        let err =
            crate::ga_backend::runtime::execute_module(&lowered, "sqrt_neg", &[]).unwrap_err();
        assert!(matches!(
            err,
            crate::ga_backend::runtime::RuntimeError::NonFinite(_)
        ));

        // Undefined operand is rejected conservatively (no partial mutation).
        let bad = Module::new(vec![Function::new(
            "bad",
            vec![],
            vec![Inst::GeomMul {
                dst: Value(1),
                ty,
                lhs: Value(2),
                rhs: Value(3),
            }],
            None,
        )]);
        assert!(lower_ga_ops(&bad).is_err());
    }

    #[test]
    fn mask_aware_laziness_parity_and_observable_errors() {
        assert_chain_laziness_parity();
        assert_observable_errors_preserved_after_lowering();
    }
}
