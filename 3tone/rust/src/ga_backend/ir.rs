//! IR for Clifford-algebra (GA) native backend.
//!
//! This module defines a small SSA IR for `Cl(p, q, r)` with up to 6
//! dimensions (at most 64 basis blades). It is intentionally self-contained
//! and has no dependencies outside `std`.

use crate::ga_backend_aliases::{label, localize_quantity, BackendLocale, TermId};
use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;

/// Maximum supported algebra dimension.
pub const MAX_DIMENSION: u8 = 6;
/// Maximum number of basis blades (`2^MAX_DIMENSION`).
pub const MAX_BLADES: usize = 64;
/// Maximum number of functions in a module.
pub const MAX_FUNCTIONS: usize = 256;
/// Maximum number of instructions in a single function.
pub const MAX_INSTS_PER_FUNCTION: usize = 65_536;
/// Maximum number of SSA values in a single function.
pub const MAX_VALUES: usize = 65_536;
/// Maximum number of parameters on a single function.
pub const MAX_PARAMS: usize = 256;
/// Maximum number of memory slots addressable by `Load`/`Store`.
pub const MAX_SLOTS: usize = 65_536;
/// Maximum name length in Unicode scalar values.
pub const MAX_NAME_CHARS: usize = 256;

/// Typed error produced by IR construction and validation.
#[derive(Clone, Debug, PartialEq)]
pub enum IrError {
    /// Total dimension is zero or exceeds [`MAX_DIMENSION`].
    InvalidSignature {
        /// Number of positive basis vectors.
        p: u8,
        /// Number of negative basis vectors.
        q: u8,
        /// Number of null basis vectors.
        r: u8,
        /// Total dimension `p + q + r`.
        dimension: u8,
        /// Maximum allowed dimension.
        max: u8,
    },
    /// A blade index is outside the algebra's blade count.
    InvalidBlade {
        /// Invalid blade index.
        index: usize,
        /// Number of valid blades.
        count: usize,
    },
    /// A floating point value is not finite.
    NonFinite {
        /// The invalid value.
        value: f32,
    },
    /// A blade mask has bits set outside the algebra dimension.
    InvalidMask {
        /// Provided mask.
        mask: u64,
        /// Allowed mask.
        allowed: u64,
    },
    /// A value was defined more than once (SSA violation).
    DuplicateValue(Value),
    /// A value is used but never defined.
    UndefinedValue(Value),
    /// A function or module limit was exceeded.
    LimitExceeded {
        /// Name of the limited quantity.
        what: &'static str,
        /// Observed value.
        value: usize,
        /// Maximum allowed value.
        max: usize,
    },
    /// A name is empty or too long.
    InvalidName {
        /// The rejected name.
        name: String,
        /// Maximum name length.
        max: usize,
    },
    /// A type mismatch between an instruction and its operands.
    TypeMismatch {
        /// Human-readable mismatch description.
        message: String,
    },
    /// A signature mismatch between operands.
    SignatureMismatch {
        /// Left signature as `(p, q, r)`.
        left: (u8, u8, u8),
        /// Right signature as `(p, q, r)`.
        right: (u8, u8, u8),
    },
    /// An instruction is malformed.
    InvalidInstruction(String),
    /// A function is malformed.
    InvalidFunction(String),
    /// A module is malformed.
    InvalidModule(String),
    /// A grade is outside the valid range for the algebra.
    InvalidGrade {
        /// Requested grade.
        grade: u8,
        /// Maximum valid grade (algebra dimension).
        max: u8,
    },
    /// A blade-count shift overflowed.
    ShiftOverflow {
        /// Dimension whose shift overflowed.
        dimension: u8,
    },
}

impl IrError {
    /// Stable canonical English error-class identifier.
    #[must_use]
    pub const fn term_id(&self) -> TermId {
        TermId::IrError
    }

    /// Stable canonical English variant key (for logs and alias lookup).
    #[must_use]
    pub const fn variant_key(&self) -> &'static str {
        match self {
            Self::InvalidSignature { .. } => "InvalidSignature",
            Self::InvalidBlade { .. } => "InvalidBlade",
            Self::NonFinite { .. } => "NonFinite",
            Self::InvalidMask { .. } => "InvalidMask",
            Self::DuplicateValue(_) => "DuplicateValue",
            Self::UndefinedValue(_) => "UndefinedValue",
            Self::LimitExceeded { .. } => "LimitExceeded",
            Self::InvalidName { .. } => "InvalidName",
            Self::TypeMismatch { .. } => "TypeMismatch",
            Self::SignatureMismatch { .. } => "SignatureMismatch",
            Self::InvalidInstruction(_) => "InvalidInstruction",
            Self::InvalidFunction(_) => "InvalidFunction",
            Self::InvalidModule(_) => "InvalidModule",
            Self::InvalidGrade { .. } => "InvalidGrade",
            Self::ShiftOverflow { .. } => "ShiftOverflow",
        }
    }

    /// Localized error-class label.
    #[must_use]
    pub fn localized_kind(&self, locale: BackendLocale) -> &'static str {
        label(self.term_id(), locale)
    }

    /// Render this error in the selected locale.
    ///
    /// Russian is the default (`Display`); English is available through
    /// [`BackendLocale::En`].
    #[must_use]
    pub fn localized(&self, locale: BackendLocale) -> String {
        match locale {
            BackendLocale::Ru => self.localized_ru(),
            BackendLocale::En => self.localized_en(),
        }
    }

    fn localized_ru(&self) -> String {
        match self {
            Self::InvalidSignature {
                p,
                q,
                r,
                dimension,
                max,
            } => format!(
                "недопустимая сигнатура Клиффорда ({p}, {q}, {r}): размерность {dimension} превышает предел {max}"
            ),
            Self::InvalidBlade { index, count } => {
                format!("индекс блейда {index} вне диапазона числа блейдов {count}")
            }
            Self::NonFinite { value } => {
                format!("недопустимое не конечное значение {value}")
            }
            Self::InvalidMask { mask, allowed } => format!(
                "маска блейдов {mask:#x} содержит биты вне допустимой маски {allowed:#x}"
            ),
            Self::DuplicateValue(value) => {
                format!("SSA-значение {} определено более одного раза", value.0)
            }
            Self::UndefinedValue(value) => {
                format!("SSA-значение {} используется, но не определено", value.0)
            }
            Self::LimitExceeded { what, value, max } => format!(
                "{} равно {value}, но предел равен {max}",
                localize_quantity(what, BackendLocale::Ru)
            ),
            Self::InvalidName { name, max } => {
                format!("недопустимое имя {name:?}: длина превышает {max}")
            }
            Self::TypeMismatch { message } => format!("несовпадение типов: {message}"),
            Self::SignatureMismatch { left, right } => {
                format!("несовпадение сигнатур: {left:?} и {right:?}")
            }
            Self::InvalidInstruction(message) => format!("недопустимая инструкция: {message}"),
            Self::InvalidFunction(message) => format!("недопустимая функция: {message}"),
            Self::InvalidModule(message) => format!("недопустимый модуль: {message}"),
            Self::InvalidGrade { grade, max } => {
                format!("недопустимый грейд {grade}: допустимый диапазон 0..={max}")
            }
            Self::ShiftOverflow { dimension } => {
                format!("переполнение сдвига маски блейдов для размерности {dimension}")
            }
        }
    }

    fn localized_en(&self) -> String {
        match self {
            Self::InvalidSignature {
                p,
                q,
                r,
                dimension,
                max,
            } => format!(
                "invalid Clifford signature ({p}, {q}, {r}): dimension {dimension} exceeds limit {max}"
            ),
            Self::InvalidBlade { index, count } => {
                format!("blade index {index} is outside blade count {count}")
            }
            Self::NonFinite { value } => format!("non-finite value {value}"),
            Self::InvalidMask { mask, allowed } => format!(
                "blade mask {mask:#x} has bits outside allowed mask {allowed:#x}"
            ),
            Self::DuplicateValue(value) => {
                format!("SSA value {} defined more than once", value.0)
            }
            Self::UndefinedValue(value) => {
                format!("SSA value {} is used but never defined", value.0)
            }
            Self::LimitExceeded { what, value, max } => {
                format!("{what} is {value} but limit is {max}")
            }
            Self::InvalidName { name, max } => {
                format!("invalid name {name:?}: length exceeds {max}")
            }
            Self::TypeMismatch { message } => format!("type mismatch: {message}"),
            Self::SignatureMismatch { left, right } => {
                format!("signature mismatch: {left:?} vs {right:?}")
            }
            Self::InvalidInstruction(message) => format!("invalid instruction: {message}"),
            Self::InvalidFunction(message) => format!("invalid function: {message}"),
            Self::InvalidModule(message) => format!("invalid module: {message}"),
            Self::InvalidGrade { grade, max } => {
                format!("invalid grade {grade}: expected 0..={max}")
            }
            Self::ShiftOverflow { dimension } => {
                format!("blade mask shift overflow for dimension {dimension}")
            }
        }
    }
}

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.localized(BackendLocale::Ru))
    }
}

impl Error for IrError {}

/// SSA value identifier.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Value(pub u32);

/// Clifford algebra signature `Cl(p, q, r)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Signature {
    p: u8,
    q: u8,
    r: u8,
    dimension: u8,
}

impl Signature {
    /// Construct and validate a signature. Total dimension must be in `1..=MAX_DIMENSION`.
    pub fn new(p: u8, q: u8, r: u8) -> Result<Self, IrError> {
        let dimension = u16::from(p) + u16::from(q) + u16::from(r);
        if dimension == 0 || dimension > u16::from(MAX_DIMENSION) {
            return Err(IrError::InvalidSignature {
                p,
                q,
                r,
                dimension: dimension as u8,
                max: MAX_DIMENSION,
            });
        }
        Ok(Self {
            p,
            q,
            r,
            dimension: dimension as u8,
        })
    }

    /// Construct a signature without validation (for trusted constants).
    pub const fn from_parts(p: u8, q: u8, r: u8, dimension: u8) -> Self {
        Self { p, q, r, dimension }
    }

    /// PGA3D signature `Cl(3, 0, 1)`.
    pub const PGA3D: Self = Self::from_parts(3, 0, 1, 4);

    /// Number of positive basis vectors.
    #[must_use]
    pub const fn p(&self) -> u8 {
        self.p
    }

    /// Number of negative basis vectors.
    #[must_use]
    pub const fn q(&self) -> u8 {
        self.q
    }

    /// Number of null basis vectors.
    #[must_use]
    pub const fn r(&self) -> u8 {
        self.r
    }

    /// Total algebra dimension `p + q + r`.
    #[must_use]
    pub const fn dimension(&self) -> u8 {
        self.dimension
    }

    /// Number of basis blades (`2^dimension`).
    #[must_use]
    pub fn blade_count(&self) -> usize {
        1usize << self.dimension
    }

    /// Square of basis vector at bit position (`+1`, `-1`, or `0`).
    pub fn basis_square(&self, bit: usize) -> Result<i8, IrError> {
        if bit >= usize::from(self.dimension) {
            return Err(IrError::InvalidBlade {
                index: bit,
                count: usize::from(self.dimension),
            });
        }
        Ok(basis_square_const(
            bit,
            usize::from(self.p),
            usize::from(self.q),
            usize::from(self.r),
        ))
    }

    /// Geometric product rule for two basis blade indices: `(sign, result_mask)`.
    pub fn blade_product(&self, a: usize, b: usize) -> Result<(i8, usize), IrError> {
        let count = self.blade_count();
        if a >= count {
            return Err(IrError::InvalidBlade { index: a, count });
        }
        if b >= count {
            return Err(IrError::InvalidBlade { index: b, count });
        }
        let sign = blade_sign_const(
            usize::from(self.dimension),
            usize::from(self.p),
            usize::from(self.q),
            usize::from(self.r),
            a,
            b,
        );
        Ok((sign, a ^ b))
    }

    /// Grade (popcount of bits) of a blade mask.
    #[must_use]
    pub fn grade_of_blade(mask: usize) -> u8 {
        mask.count_ones() as u8
    }
}

/// Mask over basis blades. Bit `i` is set when blade `i` is active.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct BladeMask(pub u64);

impl BladeMask {
    /// Construct a mask from raw bits.
    #[must_use]
    pub const fn new(bits: u64) -> Self {
        Self(bits)
    }

    /// Mask with all `2^dim` blades active.
    pub fn full(dim: u8) -> Result<Self, IrError> {
        if dim > MAX_DIMENSION {
            return Err(IrError::InvalidSignature {
                p: 0,
                q: 0,
                r: 0,
                dimension: dim,
                max: MAX_DIMENSION,
            });
        }
        let blade_count = 1u64
            .checked_shl(u32::from(dim))
            .ok_or(IrError::ShiftOverflow { dimension: dim })?;
        if blade_count == 64 {
            return Ok(Self(u64::MAX));
        }
        if blade_count == 0 {
            return Err(IrError::ShiftOverflow { dimension: dim });
        }
        let mask = (1u64 << blade_count) - 1;
        Ok(Self(mask))
    }

    /// Alias for [`Self::full`].
    pub fn try_full(dim: u8) -> Result<Self, IrError> {
        Self::full(dim)
    }

    /// Return the raw mask bits.
    #[must_use]
    pub const fn bits(&self) -> u64 {
        self.0
    }

    /// Number of active blades in the mask.
    #[must_use]
    pub fn count(&self) -> u32 {
        self.0.count_ones()
    }
}

/// Type of a GA value.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct GaType {
    /// Algebra signature of the value.
    pub sig: Signature,
    /// Active blade mask of the value.
    pub mask: BladeMask,
}

impl GaType {
    /// Validate that the mask only uses blades of the signature.
    pub fn validate(&self) -> Result<(), IrError> {
        let full = BladeMask::full(self.sig.dimension())?;
        if self.mask.0 & !full.0 != 0 {
            return Err(IrError::InvalidMask {
                mask: self.mask.0,
                allowed: full.0,
            });
        }
        Ok(())
    }

    /// Number of blades in the underlying algebra.
    #[must_use]
    pub fn blade_count(&self) -> usize {
        self.sig.blade_count()
    }
}

/// Instruction in the IR.
#[derive(Clone, Debug, PartialEq)]
pub enum Inst {
    /// Floating point constant.
    Const {
        /// Destination value.
        dst: Value,
        /// Constant value.
        value: f32,
    },
    /// Floating point addition.
    FAdd {
        /// Destination value.
        dst: Value,
        /// Left operand.
        lhs: Value,
        /// Right operand.
        rhs: Value,
    },
    /// Floating point multiplication.
    FMul {
        /// Destination value.
        dst: Value,
        /// Left operand.
        lhs: Value,
        /// Right operand.
        rhs: Value,
    },
    /// Floating point division.
    FDiv {
        /// Destination value.
        dst: Value,
        /// Left operand.
        lhs: Value,
        /// Right operand.
        rhs: Value,
    },
    /// Floating point square root.
    FSqrt {
        /// Destination value.
        dst: Value,
        /// Source operand.
        src: Value,
    },
    /// Floating point sine.
    FSin {
        /// Destination value.
        dst: Value,
        /// Source operand.
        src: Value,
    },
    /// Floating point cosine.
    FCos {
        /// Destination value.
        dst: Value,
        /// Source operand.
        src: Value,
    },
    /// Load from a memory slot.
    Load {
        /// Destination value.
        dst: Value,
        /// Memory slot index.
        slot: u32,
    },
    /// Store to a memory slot.
    Store {
        /// Source value.
        src: Value,
        /// Memory slot index.
        slot: u32,
    },
    /// Geometric product of two GA values.
    GeomMul {
        /// Destination value.
        dst: Value,
        /// Result type.
        ty: GaType,
        /// Left operand.
        lhs: Value,
        /// Right operand.
        rhs: Value,
    },
    /// Sandwich product `lhs * rhs * reverse(lhs)` style: `m * a * reverse(m)`.
    /// Stored as `dst = sandwich(m, a)` where `m` is `lhs` and `a` is `rhs`.
    Sandwich {
        /// Destination value.
        dst: Value,
        /// Result type.
        ty: GaType,
        /// Sandwiching element `m`.
        m: Value,
        /// Target element `a`.
        a: Value,
    },
    /// Exponential of a GA value.
    Exp {
        /// Destination value.
        dst: Value,
        /// Result type.
        ty: GaType,
        /// Source operand.
        src: Value,
    },
    /// Per-blade multivector addition.
    GaAdd {
        /// Destination value.
        dst: Value,
        /// Result type.
        ty: GaType,
        /// Left operand.
        lhs: Value,
        /// Right operand.
        rhs: Value,
    },
    /// Per-blade multivector subtraction.
    GaSub {
        /// Destination value.
        dst: Value,
        /// Result type.
        ty: GaType,
        /// Left operand.
        lhs: Value,
        /// Right operand.
        rhs: Value,
    },
    /// Scale a multivector by a scalar SSA value.
    GaScale {
        /// Destination value.
        dst: Value,
        /// Result type.
        ty: GaType,
        /// Multivector operand.
        src: Value,
        /// Scalar factor operand.
        scalar: Value,
    },
    /// Reverse of a multivector: sign is `(-1)^(grade*(grade-1)/2)` per blade.
    Reverse {
        /// Destination value.
        dst: Value,
        /// Result type.
        ty: GaType,
        /// Source operand.
        src: Value,
    },
    /// Grade projection: keep blades of `grade`, zero others.
    GradeProject {
        /// Destination value.
        dst: Value,
        /// Result type.
        ty: GaType,
        /// Source operand.
        src: Value,
        /// Selected grade (must be <= signature dimension).
        grade: u8,
    },
    /// Outer/wedge product of two multivectors.
    Wedge {
        /// Destination value.
        dst: Value,
        /// Result type.
        ty: GaType,
        /// Left operand.
        lhs: Value,
        /// Right operand.
        rhs: Value,
    },
    /// Left contraction (inner product) of two multivectors.
    LeftContraction {
        /// Destination value.
        dst: Value,
        /// Result type.
        ty: GaType,
        /// Left operand.
        lhs: Value,
        /// Right operand.
        rhs: Value,
    },
}

impl Inst {
    /// Return the defined destination value, if the instruction defines one.
    #[must_use]
    pub fn dst(&self) -> Option<Value> {
        match self {
            Self::Const { dst, .. }
            | Self::FAdd { dst, .. }
            | Self::FMul { dst, .. }
            | Self::FDiv { dst, .. }
            | Self::FSqrt { dst, .. }
            | Self::FSin { dst, .. }
            | Self::FCos { dst, .. }
            | Self::Load { dst, .. }
            | Self::GeomMul { dst, .. }
            | Self::Sandwich { dst, .. }
            | Self::Exp { dst, .. }
            | Self::GaAdd { dst, .. }
            | Self::GaSub { dst, .. }
            | Self::GaScale { dst, .. }
            | Self::Reverse { dst, .. }
            | Self::GradeProject { dst, .. }
            | Self::Wedge { dst, .. }
            | Self::LeftContraction { dst, .. } => Some(*dst),
            Self::Store { .. } => None,
        }
    }

    /// Return all values referenced by this instruction.
    #[must_use]
    pub fn referenced_values(&self) -> Vec<Value> {
        match self {
            Self::Const { .. } | Self::Load { .. } => Vec::new(),
            Self::FAdd { lhs, rhs, .. }
            | Self::FMul { lhs, rhs, .. }
            | Self::FDiv { lhs, rhs, .. }
            | Self::GaAdd { lhs, rhs, .. }
            | Self::GaSub { lhs, rhs, .. }
            | Self::Wedge { lhs, rhs, .. }
            | Self::LeftContraction { lhs, rhs, .. }
            | Self::GeomMul { lhs, rhs, .. } => {
                vec![*lhs, *rhs]
            }
            Self::GaScale { src, scalar, .. } => vec![*src, *scalar],
            Self::FSqrt { src, .. }
            | Self::FSin { src, .. }
            | Self::FCos { src, .. }
            | Self::Store { src, .. }
            | Self::Exp { src, .. }
            | Self::Reverse { src, .. }
            | Self::GradeProject { src, .. } => vec![*src],
            Self::Sandwich { m, a, .. } => vec![*m, *a],
        }
    }

    /// Return whether this instruction is a GA operation requiring lowering.
    #[must_use]
    pub fn is_ga(&self) -> bool {
        matches!(
            self,
            Self::GeomMul { .. }
                | Self::Sandwich { .. }
                | Self::Exp { .. }
                | Self::GaAdd { .. }
                | Self::GaSub { .. }
                | Self::GaScale { .. }
                | Self::Reverse { .. }
                | Self::GradeProject { .. }
                | Self::Wedge { .. }
                | Self::LeftContraction { .. }
        )
    }

    /// Canonical English instruction term used by aliases/logs/wire formats.
    #[must_use]
    pub const fn term_id(&self) -> TermId {
        match self {
            Self::Const { .. } => TermId::Const,
            Self::FAdd { .. } => TermId::FAdd,
            Self::FMul { .. } => TermId::FMul,
            Self::FDiv { .. } => TermId::FDiv,
            Self::FSqrt { .. } => TermId::FSqrt,
            Self::FSin { .. } => TermId::FSin,
            Self::FCos { .. } => TermId::FCos,
            Self::Load { .. } => TermId::Load,
            Self::Store { .. } => TermId::Store,
            Self::GeomMul { .. } => TermId::GeomMul,
            Self::Sandwich { .. } => TermId::Sandwich,
            Self::Exp { .. } => TermId::Exp,
            Self::GaAdd { .. } => TermId::GaAdd,
            Self::GaSub { .. } => TermId::GaSub,
            Self::GaScale { .. } => TermId::GaScale,
            Self::Reverse { .. } => TermId::Reverse,
            Self::GradeProject { .. } => TermId::GradeProject,
            Self::Wedge { .. } => TermId::Wedge,
            Self::LeftContraction { .. } => TermId::LeftContraction,
        }
    }

    /// Canonical English instruction mnemonic (`FAdd`, `GeomMul`, ...).
    #[must_use]
    pub const fn canonical_name(&self) -> &'static str {
        self.term_id().canonical()
    }

    /// Localized instruction name for UI/help/diagnostics.
    #[must_use]
    pub fn localized_name(&self, locale: BackendLocale) -> &'static str {
        label(self.term_id(), locale)
    }

    /// Return true when `input` (canonical English, RU or EN alias) names this
    /// instruction.
    #[must_use]
    pub fn matches_alias(&self, input: &str) -> bool {
        crate::ga_backend_aliases::resolve_term(input) == Some(self.term_id())
    }
}

/// Function in the IR.
#[derive(Clone, Debug, PartialEq)]
pub struct Function {
    /// Function name.
    pub name: String,
    /// Parameter values in order.
    pub params: Vec<Value>,
    /// Instructions in SSA order.
    pub insts: Vec<Inst>,
    /// Optional return value.
    pub ret: Option<Value>,
}

impl Function {
    /// Construct a function definition.
    pub fn new(
        name: impl Into<String>,
        params: Vec<Value>,
        insts: Vec<Inst>,
        ret: Option<Value>,
    ) -> Self {
        Self {
            name: name.into(),
            params,
            insts,
            ret,
        }
    }

    /// Validate name, limits, SSA definitions, types, and references.
    pub fn validate(&self) -> Result<(), IrError> {
        if self.name.is_empty() || self.name.chars().count() > MAX_NAME_CHARS {
            return Err(IrError::InvalidName {
                name: self.name.clone(),
                max: MAX_NAME_CHARS,
            });
        }
        if self.params.len() > MAX_PARAMS {
            return Err(IrError::LimitExceeded {
                what: "function parameter count",
                value: self.params.len(),
                max: MAX_PARAMS,
            });
        }
        if self.insts.len() > MAX_INSTS_PER_FUNCTION {
            return Err(IrError::LimitExceeded {
                what: "function instruction count",
                value: self.insts.len(),
                max: MAX_INSTS_PER_FUNCTION,
            });
        }

        // Duplicate parameters.
        let mut param_set = BTreeSet::new();
        for &p in &self.params {
            if !param_set.insert(p) {
                return Err(IrError::DuplicateValue(p));
            }
        }

        // Collect all defined values (params + dsts).
        let mut defined: BTreeSet<Value> = param_set.clone();
        for inst in &self.insts {
            if let Some(dst) = inst.dst() {
                if !defined.insert(dst) {
                    return Err(IrError::DuplicateValue(dst));
                }
            }
            // Validate slot bounds and finite constants.
            match inst {
                Inst::Load { slot, .. } | Inst::Store { slot, .. }
                    if *slot as usize >= MAX_SLOTS =>
                {
                    return Err(IrError::LimitExceeded {
                        what: "memory slot index",
                        value: *slot as usize,
                        max: MAX_SLOTS,
                    });
                }
                Inst::Const { value, .. } if !value.is_finite() => {
                    return Err(IrError::NonFinite { value: *value });
                }
                Inst::GeomMul { ty, .. }
                | Inst::Sandwich { ty, .. }
                | Inst::Exp { ty, .. }
                | Inst::GaAdd { ty, .. }
                | Inst::GaSub { ty, .. }
                | Inst::GaScale { ty, .. }
                | Inst::Reverse { ty, .. }
                | Inst::Wedge { ty, .. }
                | Inst::LeftContraction { ty, .. } => {
                    ty.validate()?;
                }
                Inst::GradeProject { ty, grade, .. } => {
                    ty.validate()?;
                    let max = ty.sig.dimension();
                    if *grade > max {
                        return Err(IrError::InvalidGrade { grade: *grade, max });
                    }
                }
                _ => {}
            }
        }

        // Validate referenced values are defined.
        for inst in &self.insts {
            for v in inst.referenced_values() {
                if !defined.contains(&v) {
                    return Err(IrError::UndefinedValue(v));
                }
            }
        }

        if let Some(ret) = self.ret {
            if !defined.contains(&ret) {
                return Err(IrError::UndefinedValue(ret));
            }
        }

        self.validate_ga_type_consistency()?;

        Ok(())
    }

    fn validate_ga_type_consistency(&self) -> Result<(), IrError> {
        let mut ga_types: std::collections::BTreeMap<Value, GaType> =
            std::collections::BTreeMap::new();
        for inst in &self.insts {
            match inst {
                Inst::GeomMul { dst, ty, .. }
                | Inst::Sandwich { dst, ty, .. }
                | Inst::Exp { dst, ty, .. }
                | Inst::GaAdd { dst, ty, .. }
                | Inst::GaSub { dst, ty, .. }
                | Inst::GaScale { dst, ty, .. }
                | Inst::Reverse { dst, ty, .. }
                | Inst::GradeProject { dst, ty, .. }
                | Inst::Wedge { dst, ty, .. }
                | Inst::LeftContraction { dst, ty, .. } => {
                    ga_types.insert(*dst, *ty);
                }
                _ => {}
            }
        }
        let check = |ty: &GaType,
                     operand: &Value,
                     ga_types: &std::collections::BTreeMap<Value, GaType>|
         -> Result<(), IrError> {
            if let Some(op_ty) = ga_types.get(operand) {
                if op_ty.sig != ty.sig {
                    return Err(IrError::SignatureMismatch {
                        left: (ty.sig.p(), ty.sig.q(), ty.sig.r()),
                        right: (op_ty.sig.p(), op_ty.sig.q(), op_ty.sig.r()),
                    });
                }
                if op_ty.blade_count() != ty.blade_count() {
                    return Err(IrError::TypeMismatch {
                        message: format!(
                            "GA operand blade count {} does not match result {}",
                            op_ty.blade_count(),
                            ty.blade_count()
                        ),
                    });
                }
            }
            Ok(())
        };
        for inst in &self.insts {
            match inst {
                Inst::GeomMul { ty, lhs, rhs, .. }
                | Inst::GaAdd { ty, lhs, rhs, .. }
                | Inst::GaSub { ty, lhs, rhs, .. }
                | Inst::Wedge { ty, lhs, rhs, .. }
                | Inst::LeftContraction { ty, lhs, rhs, .. } => {
                    check(ty, lhs, &ga_types)?;
                    check(ty, rhs, &ga_types)?;
                }
                Inst::Sandwich { ty, m, a, .. } => {
                    check(ty, m, &ga_types)?;
                    check(ty, a, &ga_types)?;
                }
                Inst::Exp { ty, src, .. }
                | Inst::Reverse { ty, src, .. }
                | Inst::GradeProject { ty, src, .. }
                | Inst::GaScale { ty, src, .. } => {
                    check(ty, src, &ga_types)?;
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// Module containing functions.
#[derive(Clone, Debug, PartialEq)]
pub struct Module {
    /// Functions in deterministic module order.
    pub functions: Vec<Function>,
}

impl Module {
    /// Construct a module from functions.
    pub fn new(functions: Vec<Function>) -> Self {
        Self { functions }
    }

    /// Validate the module and all contained functions.
    pub fn validate(&self) -> Result<(), IrError> {
        if self.functions.len() > MAX_FUNCTIONS {
            return Err(IrError::LimitExceeded {
                what: "module function count",
                value: self.functions.len(),
                max: MAX_FUNCTIONS,
            });
        }
        let mut names = BTreeSet::new();
        for f in &self.functions {
            f.validate()?;
            if !names.insert(f.name.clone()) {
                return Err(IrError::InvalidModule(format!(
                    "duplicate function name {:?}",
                    f.name
                )));
            }
        }
        Ok(())
    }
}

// ---- helpers ----

const fn basis_square_const(bit: usize, p: usize, q: usize, r: usize) -> i8 {
    if bit < p {
        1
    } else if bit < p + q {
        -1
    } else if bit < p + q + r {
        0
    } else {
        1
    }
}

const fn blade_sign_const(
    dimension: usize,
    p: usize,
    q: usize,
    r: usize,
    a: usize,
    b: usize,
) -> i8 {
    let mut sign: i8 = 1;
    let mut i = 0usize;
    while i < dimension {
        if ((a >> i) & 1) != 0 {
            let mut j = 0usize;
            while j < i {
                if ((b >> j) & 1) != 0 {
                    sign = -sign;
                }
                j += 1;
            }
        }
        i += 1;
    }
    let common = a & b;
    let mut i = 0usize;
    while i < dimension {
        if ((common >> i) & 1) != 0 {
            let square = basis_square_const(i, p, q, r);
            if square == 0 {
                return 0;
            }
            if square < 0 {
                sign = -sign;
            }
        }
        i += 1;
    }
    sign
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signature_limits() {
        assert!(Signature::new(3, 0, 1).is_ok());
        assert!(Signature::new(0, 0, 0).is_err());
        assert!(Signature::new(6, 0, 1).is_err()); // dim 7
        assert_eq!(Signature::PGA3D.dimension(), 4);
        assert_eq!(Signature::PGA3D.blade_count(), 16);
    }

    #[test]
    fn blade_mask_full() {
        assert_eq!(BladeMask::full(4).unwrap().bits(), 0xFFFF);
        assert_eq!(BladeMask::full(6).unwrap().bits(), u64::MAX);
        assert!(BladeMask::full(7).is_err());
    }

    #[test]
    fn shift_overflow_safe() {
        // full(6) uses checked path and returns all bits
        assert_eq!(BladeMask::full(6).unwrap().bits(), u64::MAX);
    }

    #[test]
    fn blade_product_pga() {
        let sig = Signature::new(3, 0, 1).unwrap();
        // e0 (bit 3) squared = 0
        assert_eq!(sig.blade_product(8, 8).unwrap(), (0, 0));
        // e1^2 = +1
        assert_eq!(sig.blade_product(1, 1).unwrap(), (1, 0));
        // e2^2 = +1
        assert_eq!(sig.blade_product(2, 2).unwrap(), (1, 0));
    }

    #[test]
    fn validate_module() {
        let f = Function::new("f", vec![], vec![], None);
        let m = Module::new(vec![f]);
        assert!(m.validate().is_ok());
        let dup = Module::new(vec![
            Function::new("g", vec![], vec![], None),
            Function::new("g", vec![], vec![], None),
        ]);
        assert!(dup.validate().is_err());
    }

    #[test]
    fn ssa_duplicate() {
        let v = Value(0);
        let f = Function::new(
            "f",
            vec![],
            vec![
                Inst::Const { dst: v, value: 1.0 },
                Inst::Const { dst: v, value: 2.0 },
            ],
            None,
        );
        assert!(f.validate().is_err());
    }

    #[test]
    fn metric_signs() {
        let sig = Signature::new(3, 0, 1).unwrap();
        assert_eq!(sig.blade_product(1, 1), Ok((1, 0)));
        assert_eq!(sig.blade_product(2, 2), Ok((1, 0)));
        assert_eq!(sig.blade_product(4, 4), Ok((1, 0)));
        assert_eq!(sig.blade_product(8, 8), Ok((0, 0)));
        let (s12, _) = sig.blade_product(1, 2).unwrap();
        let (s21, _) = sig.blade_product(2, 1).unwrap();
        assert_eq!(s12, -s21);
        // dual? e1*e2*e3? just blade count
        assert_eq!(sig.blade_count(), 16);
    }

    #[test]
    fn negative_signature() {
        let sig = Signature::new(0, 2, 0).unwrap();
        // e1^2 = -1
        assert_eq!(sig.blade_product(1, 1), Ok((-1, 0)));
        assert_eq!(sig.blade_product(2, 2), Ok((-1, 0)));
    }

    #[test]
    fn error_localization_ru_default_en_optional() {
        let err = IrError::InvalidSignature {
            p: 6,
            q: 0,
            r: 1,
            dimension: 7,
            max: 6,
        };
        assert_eq!(err.term_id(), TermId::IrError);
        assert_eq!(err.variant_key(), "InvalidSignature");
        let ru = err.to_string();
        assert!(ru.contains("недопустимая сигнатура"));
        assert!(ru.contains("размерность 7"));
        let en = err.localized(BackendLocale::En);
        assert!(en.contains("invalid Clifford signature"));
        assert_eq!(err.localized_kind(BackendLocale::Ru), "ОшибкаIR");
        assert_eq!(err.localized_kind(BackendLocale::En), "IrError");
        let limit = IrError::LimitExceeded {
            what: "function instruction count",
            value: 3,
            max: 2,
        };
        assert!(limit.to_string().contains("число инструкций функции"));
        assert!(limit
            .localized(BackendLocale::En)
            .contains("function instruction count"));
    }

    #[test]
    fn instruction_names_and_aliases_are_localized() {
        let s = Signature::PGA3D;
        let ty = GaType {
            sig: s,
            mask: BladeMask::full(4).unwrap(),
        };
        let inst = Inst::GeomMul {
            dst: Value(1),
            ty,
            lhs: Value(2),
            rhs: Value(3),
        };
        assert_eq!(inst.term_id(), TermId::GeomMul);
        assert_eq!(inst.canonical_name(), "GeomMul");
        assert_eq!(inst.localized_name(BackendLocale::Ru), "ГеомУмн");
        assert_eq!(inst.localized_name(BackendLocale::En), "GeomMul");
        assert!(inst.matches_alias("геомумн"));
        assert!(inst.matches_alias("Геом-Произв"));
        assert!(inst.matches_alias("geometric-product"));
        assert!(!inst.matches_alias("Sandwich"));
        let div = Inst::FDiv {
            dst: Value(1),
            lhs: Value(2),
            rhs: Value(3),
        };
        assert_eq!(div.canonical_name(), "FDiv");
        assert_eq!(div.localized_name(BackendLocale::Ru), "Деление");
        assert!(div.matches_alias("деление"));
    }
}
