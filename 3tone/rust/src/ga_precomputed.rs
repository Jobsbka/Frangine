//! Generalized Geometric Algebra core with precomputed multiplication tables.
//!
//! This module is the T-084 foundation for signatures beyond PGA3D: concrete
//! algebras are generated from a signature `(p, q, r)` and fixed, deterministic
//! lookup tables computed at compile time. It is independent of the existing
//! `ga` module and does not replace `ga::Pga3d`/`Motor`/`Cga3d`/`Ga11`/`Ga10`;
//! coefficient order and blade bit numbering are identical so results can be
//! compared directly.
//!
//! # Canonical architecture direction (T-096, ADR-015)
//!
//! - `ga_precomputed` is the canonical source for generalized algebra
//!   descriptors/tables and for adding new fixed signatures: signature metadata,
//!   basis-square/grade tables, product/reverse/involution/conjugation tables,
//!   and generic operation semantics live here.
//! - `ga` remains the specialized hot-path surface for engine-facing types
//!   (`Pga3d`/`Motor`/`Cga3d`/`Ga11`/`Ga10`) where dedicated layout or
//!   domain-specific APIs are needed. It must not silently diverge from this
//!   module's algebra semantics.
//! - Any change to table generation, sign conventions, product formulas, grade
//!   projection, norm/normalize semantics, or error behavior must be synchronized
//!   by parity tests (and deterministic fuzz/parity checks) against `ga`.
//!
//! `ga`'s fixed-size algebras use these same `const fn` builders (product,
//! reverse, involution, conjugation, and grade tables) and the same fixed-array
//! operation helpers; they only wrap errors into `GaError` and keep their
//! public types. What is still specialized outside this module:
//! - `Motor`/PGA/CGA/domain methods in `ga.rs` (dedicated layouts, versor
//!   invariants and domain-specific algorithms), parity-checked against this
//!   canonical core;
//! - performance-specialized kernels (e.g. unrolled/sparse paths) must keep
//!   parity tests against these reference arrays;
//! - migration of remaining domain methods to shared backends is incremental
//!   and must preserve public API, layout, and performance contracts.
//!
//! # Basis and bit numbering
//!
//! Basis vectors use the same convention as [`crate::ga::Signature`]: the
//! first `p` bits of a blade mask are positive (`e_i^2 = +1`), the next `q`
//! bits are negative (`e_i^2 = -1`), and the last `r` bits are null
//! (`e_i^2 = 0`). A blade mask is a bit set over those basis vectors; for
//! example `Pga3d` (3,0,1) has bits 0..=2 positive (`e1`, `e2`, `e3`), bit 3
//! null (`e0`), and coefficient index is the blade bit mask. `Cga3d` (4,1,0)
//! has bits 0..=3 positive and bit 4 negative. `Minkowski3p1`/`Sta3p1`
//! (3,1,0) uses a mostly-plus convention: bits 0..=2 positive spatial
//! (`e1^2 = e2^2 = e3^2 = +1`) and bit 3 negative timelike (`e4^2 = -1`).
//!
//! # Tables and limits
//!
//! [`AlgebraDescriptor`] stores the signature, dimension, blade count, basis
//! squares, precomputed basis-blade product table ([`BladeProduct`] pairs of
//! sign and result mask), reverse/involution/conjugation sign tables, and a
//! grade table. All tables are fixed arrays or slices of fixed arrays built by
//! `const fn` helpers; operations use fixed `[f32; N]` stack arrays, never
//! allocate heap memory, and contain no `unsafe`. The supported descriptor
//! dimension is `1..=8` (blade masks are stored in `u8`); generated algebras
//! currently cover PGA3D, CGA3D, Minkowski/STA, GA11, and GA10.
//!
//! Operations accumulate products in `f64` and convert back to `f32` with
//! finite/range checks, matching the existing `ga` module semantics:
//! geometric product, exterior product, left contraction, reverse, grade
//! involution, Clifford conjugation, grade projection, norm/normalization, and
//! approximate equality. Invalid masks/grades/signatures and non-finite or
//! overflowed results return typed [`AlgebraError`] values.

use std::fmt;

/// Degeneracy threshold used by generated `normalize` operations.
pub const EPSILON: f32 = 1.0e-6;

/// Maximum basis-vector dimension supported by [`AlgebraDescriptor`].
///
/// Blade masks are stored in `u8`; the generated concrete algebras use at most
/// five dimensions (32 blades).
pub const MAX_DIMENSION: usize = 8;

/// One entry of the precomputed basis-blade product table.
///
/// For basis blades `a` and `b`: `sign == 0` means the product is zero (a
/// common null basis vector); otherwise the product is `sign * blade(mask)`
/// where `mask == a ^ b`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BladeProduct {
    /// Product sign `-1`, `0`, or `+1`.
    pub sign: i8,
    /// Result blade mask when `sign != 0`; `0` for a zero product.
    pub mask: u8,
}

impl BladeProduct {
    /// Zero product entry.
    pub const ZERO: Self = Self { sign: 0, mask: 0 };

    /// Whether the product is zero.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.sign == 0
    }
}

/// One non-zero term in a sparse precomputed product list.
///
/// Terms are stored in deterministic ascending `(a, b)` order so accumulation
/// in hot loops preserves the same result as the dense `N x N` scan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProductTerm {
    /// Left blade mask.
    pub a: u8,
    /// Right blade mask.
    pub b: u8,
    /// Product sign `-1` or `+1`.
    pub sign: i8,
    /// Result blade mask (`a ^ b`).
    pub mask: u8,
}

/// Typed errors returned by precomputed geometric algebra operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AlgebraError {
    /// A signature has zero or excessive dimension or inconsistent counts.
    InvalidSignature,
    /// A blade mask is outside the algebra's blade range.
    InvalidBlade(usize),
    /// A grade is outside `0..=dimension`.
    InvalidGrade(usize),
    /// A descriptor's tables or metadata are malformed/inconsistent.
    InvalidDescriptor,
    /// A coefficient or operation result is `NaN`, infinite, or outside `f32`.
    NonFinite,
    /// Normalization was requested for a zero or near-zero norm.
    DegenerateNorm,
}

impl fmt::Display for AlgebraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSignature => f.write_str("invalid geometric algebra signature"),
            Self::InvalidBlade(mask) => write!(f, "invalid geometric algebra blade mask {mask}"),
            Self::InvalidGrade(grade) => write!(f, "invalid geometric algebra grade {grade}"),
            Self::InvalidDescriptor => {
                f.write_str("invalid precomputed geometric algebra descriptor")
            }
            Self::NonFinite => f.write_str("non-finite geometric algebra value"),
            Self::DegenerateNorm => f.write_str("cannot normalise a degenerate multivector"),
        }
    }
}

impl std::error::Error for AlgebraError {}

/// Descriptor and precomputed tables for one geometric algebra signature.
///
/// The descriptor is `Copy`; the table slices borrow compile-time `static`
/// arrays generated by the algebra macro. See the [module documentation](self)
/// for the basis bit ordering and table layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AlgebraDescriptor {
    /// Number of positive basis vectors (`e_i^2 = +1`).
    pub p: u8,
    /// Number of negative basis vectors (`e_i^2 = -1`).
    pub q: u8,
    /// Number of null basis vectors (`e_i^2 = 0`).
    pub r: u8,
    /// Total basis dimension (`p + q + r`).
    pub dimension: usize,
    /// Number of blades and coefficients (`2^dimension`).
    pub blade_count: usize,
    /// Squares of basis vectors for bits `0..dimension` (remaining entries 0).
    pub basis_squares: [i8; MAX_DIMENSION],
    /// Row-major product table of length `blade_count * blade_count`.
    pub product_table: &'static [BladeProduct],
    /// Reverse sign per blade mask.
    pub reverse_signs: &'static [i8],
    /// Grade-involution sign per blade mask.
    pub involution_signs: &'static [i8],
    /// Clifford-conjugation sign per blade mask.
    pub conjugate_signs: &'static [i8],
    /// Grade of each blade mask.
    pub grades: &'static [u8],
    /// Experimental/data: sparse non-zero geometric-product terms storage
    /// (first `geometric_term_count` valid). Hot path currently uses the dense
    /// `product_table` for better dense-input performance.
    pub geometric_terms: &'static [ProductTerm],
    /// Number of valid geometric-product terms.
    pub geometric_term_count: usize,
    /// Experimental/data: sparse non-zero wedge terms storage
    /// (first `wedge_term_count` valid).
    pub wedge_terms: &'static [ProductTerm],
    /// Number of valid wedge terms.
    pub wedge_term_count: usize,
    /// Experimental/data: sparse non-zero left-contraction terms storage
    /// (first `contraction_term_count` valid).
    pub contraction_terms: &'static [ProductTerm],
    /// Number of valid left-contraction terms.
    pub contraction_term_count: usize,
}

impl AlgebraDescriptor {
    /// Signature counts `(p, q, r)`.
    #[must_use]
    pub const fn signature(&self) -> (u8, u8, u8) {
        (self.p, self.q, self.r)
    }

    /// Square `+1`, `-1`, or `0` of basis vector `bit`.
    ///
    /// # Errors
    ///
    /// Returns [`AlgebraError::InvalidBlade`] when `bit >= dimension` or
    /// [`AlgebraError::InvalidDescriptor`] if the descriptor is malformed.
    pub fn basis_square(&self, bit: usize) -> Result<i8, AlgebraError> {
        if bit >= self.dimension {
            return Err(AlgebraError::InvalidBlade(bit));
        }
        self.basis_squares
            .get(bit)
            .copied()
            .ok_or(AlgebraError::InvalidDescriptor)
    }

    /// Grade of blade `mask`.
    ///
    /// # Errors
    ///
    /// Returns [`AlgebraError::InvalidBlade`] when the mask is out of range or
    /// [`AlgebraError::InvalidDescriptor`] if the descriptor is malformed.
    pub fn grade_of_blade(&self, mask: usize) -> Result<u8, AlgebraError> {
        if mask >= self.blade_count {
            return Err(AlgebraError::InvalidBlade(mask));
        }
        self.grades
            .get(mask)
            .copied()
            .ok_or(AlgebraError::InvalidDescriptor)
    }

    /// Precomputed basis-blade product for masks `a` and `b`.
    ///
    /// # Errors
    ///
    /// Returns [`AlgebraError::InvalidBlade`] for an out-of-range mask or
    /// [`AlgebraError::InvalidDescriptor`] for a malformed table.
    pub fn blade_product(&self, a: usize, b: usize) -> Result<BladeProduct, AlgebraError> {
        if a >= self.blade_count {
            return Err(AlgebraError::InvalidBlade(a));
        }
        if b >= self.blade_count {
            return Err(AlgebraError::InvalidBlade(b));
        }
        let index = a
            .checked_mul(self.blade_count)
            .and_then(|row| row.checked_add(b))
            .ok_or(AlgebraError::InvalidDescriptor)?;
        self.product_table
            .get(index)
            .copied()
            .ok_or(AlgebraError::InvalidDescriptor)
    }

    /// Validate signature metadata and every precomputed table entry.
    ///
    /// # Errors
    ///
    /// Returns [`AlgebraError::InvalidSignature`] for inconsistent `(p, q, r)`
    /// or out-of-range dimension, and [`AlgebraError::InvalidDescriptor`] for
    /// malformed/truncated/mismatched tables.
    pub fn validate(&self) -> Result<(), AlgebraError> {
        let total = u16::from(self.p) + u16::from(self.q) + u16::from(self.r);
        if total == 0 || total > MAX_DIMENSION as u16 || self.dimension != usize::from(total) {
            return Err(AlgebraError::InvalidSignature);
        }
        if self.blade_count != (1usize << self.dimension) {
            return Err(AlgebraError::InvalidDescriptor);
        }
        let count = self.blade_count;
        if self.product_table.len() != count * count
            || self.reverse_signs.len() != count
            || self.involution_signs.len() != count
            || self.conjugate_signs.len() != count
            || self.grades.len() != count
        {
            return Err(AlgebraError::InvalidDescriptor);
        }
        let p = usize::from(self.p);
        let q = usize::from(self.q);
        let r = usize::from(self.r);
        let dimension = self.dimension;
        let mut bit = 0;
        while bit < MAX_DIMENSION {
            let expected = if bit < dimension {
                basis_square_const(bit, p, q, r)
            } else {
                0
            };
            if self.basis_squares.get(bit).copied() != Some(expected) {
                return Err(AlgebraError::InvalidDescriptor);
            }
            bit += 1;
        }
        let mut mask = 0;
        while mask < count {
            let grade = popcount(mask);
            if self.grades.get(mask).copied() != Some(grade as u8)
                || self.reverse_signs.get(mask).copied() != Some(reverse_sign_for_grade(grade))
                || self.involution_signs.get(mask).copied()
                    != Some(if grade % 2 == 0 { 1 } else { -1 })
                || self.conjugate_signs.get(mask).copied() != Some(conjugate_sign_for_grade(grade))
            {
                return Err(AlgebraError::InvalidDescriptor);
            }
            let mut rhs = 0;
            while rhs < count {
                let expected_sign = blade_sign_const(dimension, p, q, r, mask, rhs);
                let Some(entry) = self.product_table.get(mask * count + rhs) else {
                    return Err(AlgebraError::InvalidDescriptor);
                };
                let expected_mask = if expected_sign == 0 {
                    0
                } else {
                    u8::try_from(mask ^ rhs).map_err(|_| AlgebraError::InvalidDescriptor)?
                };
                if entry.sign != expected_sign || entry.mask != expected_mask {
                    return Err(AlgebraError::InvalidDescriptor);
                }
                rhs += 1;
            }
            mask += 1;
        }
        Ok(())
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Sealed specification trait implemented by generated concrete algebras.
///
/// The trait exposes the compile-time descriptor; all operations live on the
/// concrete fixed-array types generated by the algebra macro. New signatures
/// are added by invoking the generator macro with `(p, q, r, dimension, N)`
/// without rewriting operations.
pub trait AlgebraSpec: sealed::Sealed + 'static {
    /// Precomputed descriptor for this algebra.
    const DESCRIPTOR: AlgebraDescriptor;
}

/// Return the descriptor for algebra `S`.
#[must_use]
pub fn algebra_descriptor<S: AlgebraSpec>() -> AlgebraDescriptor {
    S::DESCRIPTOR
}

pub(crate) const fn popcount(mut value: usize) -> usize {
    let mut count = 0;
    while value != 0 {
        count += value & 1;
        value >>= 1;
    }
    count
}

pub(crate) const fn reverse_sign_for_grade(grade: usize) -> i8 {
    let swaps = grade * grade.saturating_sub(1) / 2;
    if swaps % 2 == 0 {
        1
    } else {
        -1
    }
}

pub(crate) const fn conjugate_sign_for_grade(grade: usize) -> i8 {
    let swaps = grade * (grade + 1) / 2;
    if swaps % 2 == 0 {
        1
    } else {
        -1
    }
}

pub(crate) const fn basis_square_const(bit: usize, p: usize, q: usize, r: usize) -> i8 {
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

pub(crate) const fn blade_sign_const(
    dimension: usize,
    p: usize,
    q: usize,
    r: usize,
    a: usize,
    b: usize,
) -> i8 {
    let mut sign: i8 = 1;
    let mut i = 0;
    while i < dimension {
        if ((a >> i) & 1) != 0 {
            let mut j = 0;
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
    let mut i = 0;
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

pub(crate) const fn build_basis_squares(
    dimension: usize,
    p: usize,
    q: usize,
    r: usize,
) -> [i8; MAX_DIMENSION] {
    let mut squares = [0i8; MAX_DIMENSION];
    let mut bit = 0;
    while bit < dimension && bit < MAX_DIMENSION {
        squares[bit] = basis_square_const(bit, p, q, r);
        bit += 1;
    }
    squares
}

pub(crate) const fn build_product_table<const N: usize>(
    dimension: usize,
    p: usize,
    q: usize,
    r: usize,
    blade_count: usize,
) -> [BladeProduct; N] {
    let mut table = [BladeProduct::ZERO; N];
    let mut a = 0;
    while a < blade_count {
        let mut b = 0;
        while b < blade_count {
            let sign = blade_sign_const(dimension, p, q, r, a, b);
            let mask = if sign == 0 { 0 } else { (a ^ b) as u8 };
            table[a * blade_count + b] = BladeProduct { sign, mask };
            b += 1;
        }
        a += 1;
    }
    table
}

pub(crate) const fn count_geometric_terms<const N: usize>(table: &[BladeProduct; N]) -> usize {
    let mut count = 0usize;
    let mut index = 0usize;
    while index < N {
        if table[index].sign != 0 {
            count += 1;
        }
        index += 1;
    }
    count
}

pub(crate) const fn count_wedge_terms<const N: usize>(
    table: &[BladeProduct; N],
    blade_count: usize,
) -> usize {
    let mut count = 0usize;
    let mut a = 0usize;
    while a < blade_count {
        let mut b = 0usize;
        while b < blade_count {
            let entry = table[a * blade_count + b];
            if entry.sign != 0 && (a & b) == 0 {
                count += 1;
            }
            b += 1;
        }
        a += 1;
    }
    count
}

pub(crate) const fn count_contraction_terms<const N: usize>(
    table: &[BladeProduct; N],
    grades: &[u8],
    blade_count: usize,
) -> usize {
    let mut count = 0usize;
    let mut a = 0usize;
    while a < blade_count {
        let mut b = 0usize;
        while b < blade_count {
            let entry = table[a * blade_count + b];
            if entry.sign != 0 && (a & b) == a && grades[a] as usize <= grades[b] as usize {
                count += 1;
            }
            b += 1;
        }
        a += 1;
    }
    count
}

pub(crate) const fn build_geometric_terms<const N: usize>(
    table: &[BladeProduct; N],
    blade_count: usize,
) -> [ProductTerm; N] {
    let mut out = [ProductTerm {
        a: 0,
        b: 0,
        sign: 0,
        mask: 0,
    }; N];
    let mut out_index = 0usize;
    let mut a = 0usize;
    while a < blade_count {
        let mut b = 0usize;
        while b < blade_count {
            let entry = table[a * blade_count + b];
            if entry.sign != 0 {
                out[out_index] = ProductTerm {
                    a: a as u8,
                    b: b as u8,
                    sign: entry.sign,
                    mask: entry.mask,
                };
                out_index += 1;
            }
            b += 1;
        }
        a += 1;
    }
    let _ = out_index;
    out
}

pub(crate) const fn build_wedge_terms<const N: usize>(
    table: &[BladeProduct; N],
    blade_count: usize,
) -> [ProductTerm; N] {
    let mut out = [ProductTerm {
        a: 0,
        b: 0,
        sign: 0,
        mask: 0,
    }; N];
    let mut out_index = 0usize;
    let mut a = 0usize;
    while a < blade_count {
        let mut b = 0usize;
        while b < blade_count {
            let entry = table[a * blade_count + b];
            if entry.sign != 0 && (a & b) == 0 {
                out[out_index] = ProductTerm {
                    a: a as u8,
                    b: b as u8,
                    sign: entry.sign,
                    mask: entry.mask,
                };
                out_index += 1;
            }
            b += 1;
        }
        a += 1;
    }
    let _ = out_index;
    out
}

pub(crate) const fn build_contraction_terms<const N: usize>(
    table: &[BladeProduct; N],
    grades: &[u8],
    blade_count: usize,
) -> [ProductTerm; N] {
    let mut out = [ProductTerm {
        a: 0,
        b: 0,
        sign: 0,
        mask: 0,
    }; N];
    let mut out_index = 0usize;
    let mut a = 0usize;
    while a < blade_count {
        let mut b = 0usize;
        while b < blade_count {
            let entry = table[a * blade_count + b];
            if entry.sign != 0 && (a & b) == a && grades[a] as usize <= grades[b] as usize {
                out[out_index] = ProductTerm {
                    a: a as u8,
                    b: b as u8,
                    sign: entry.sign,
                    mask: entry.mask,
                };
                out_index += 1;
            }
            b += 1;
        }
        a += 1;
    }
    let _ = out_index;
    out
}

pub(crate) const fn build_reverse_signs<const N: usize>() -> [i8; N] {
    let mut signs = [1i8; N];
    let mut mask = 0;
    while mask < N {
        signs[mask] = reverse_sign_for_grade(popcount(mask));
        mask += 1;
    }
    signs
}

pub(crate) const fn build_involution_signs<const N: usize>() -> [i8; N] {
    let mut signs = [1i8; N];
    let mut mask = 0;
    while mask < N {
        signs[mask] = if popcount(mask) % 2 == 0 { 1 } else { -1 };
        mask += 1;
    }
    signs
}

pub(crate) const fn build_conjugate_signs<const N: usize>() -> [i8; N] {
    let mut signs = [1i8; N];
    let mut mask = 0;
    while mask < N {
        signs[mask] = conjugate_sign_for_grade(popcount(mask));
        mask += 1;
    }
    signs
}

pub(crate) const fn build_grade_table<const N: usize>() -> [u8; N] {
    let mut grades = [0u8; N];
    let mut mask = 0;
    while mask < N {
        grades[mask] = popcount(mask) as u8;
        mask += 1;
    }
    grades
}

pub(crate) fn checked_f32(value: f64) -> Result<f32, AlgebraError> {
    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
        return Err(AlgebraError::NonFinite);
    }
    Ok(value as f32)
}

pub(crate) fn validate_array<const N: usize>(coeffs: &[f32; N]) -> Result<(), AlgebraError> {
    let mut index = 0;
    while index < N {
        if !coeffs[index].is_finite() {
            return Err(AlgebraError::NonFinite);
        }
        index += 1;
    }
    Ok(())
}

pub(crate) fn array_is_finite<const N: usize>(coeffs: &[f32; N]) -> bool {
    let mut index = 0;
    while index < N {
        if !coeffs[index].is_finite() {
            return false;
        }
        index += 1;
    }
    true
}

pub(crate) fn apply_signs<const N: usize>(coeffs: &[f32; N], signs: &[i8; N]) -> [f32; N] {
    let mut out = [0.0f32; N];
    let mut index = 0;
    while index < N {
        out[index] = coeffs[index] * f32::from(signs[index]);
        index += 1;
    }
    out
}

/// Grade projection shared by generated and specialized algebras.
///
/// `grades` must contain the grade of every blade mask in ascending mask
/// order; a malformed (short) table yields [`AlgebraError::InvalidDescriptor`].
pub(crate) fn project_grade_with_grades<const N: usize>(
    coeffs: &[f32; N],
    grades: &[u8],
    grade: usize,
    dimension: usize,
) -> Result<[f32; N], AlgebraError> {
    if grade > dimension {
        return Err(AlgebraError::InvalidGrade(grade));
    }
    let mut out = [0.0f32; N];
    let mut index = 0;
    while index < N {
        let blade_grade = usize::from(
            grades
                .get(index)
                .copied()
                .ok_or(AlgebraError::InvalidDescriptor)?,
        );
        if blade_grade == grade {
            out[index] = coeffs[index];
        }
        index += 1;
    }
    Ok(out)
}

pub(crate) fn project_grade_array<S: AlgebraSpec, const N: usize>(
    coeffs: &[f32; N],
    grade: usize,
) -> Result<[f32; N], AlgebraError> {
    project_grade_with_grades(coeffs, S::DESCRIPTOR.grades, grade, S::DESCRIPTOR.dimension)
}

/// Grade-1 projection shared by generated and specialized algebras.
pub(crate) fn vector_part_with_grades<const N: usize>(
    coeffs: &[f32; N],
    grades: &[u8],
) -> [f32; N] {
    let mut out = [0.0f32; N];
    let mut index = 0;
    while index < N {
        if grades.get(index).copied() == Some(1) {
            out[index] = coeffs[index];
        }
        index += 1;
    }
    out
}

pub(crate) fn vector_part_array<S: AlgebraSpec, const N: usize>(coeffs: &[f32; N]) -> [f32; N] {
    vector_part_with_grades(coeffs, S::DESCRIPTOR.grades)
}

pub(crate) fn add_arrays<const N: usize>(
    lhs: &[f32; N],
    rhs: &[f32; N],
) -> Result<[f32; N], AlgebraError> {
    let mut out = [0.0f32; N];
    let mut index = 0;
    while index < N {
        out[index] = checked_f32(f64::from(lhs[index]) + f64::from(rhs[index]))?;
        index += 1;
    }
    Ok(out)
}

pub(crate) fn sub_arrays<const N: usize>(
    lhs: &[f32; N],
    rhs: &[f32; N],
) -> Result<[f32; N], AlgebraError> {
    let mut out = [0.0f32; N];
    let mut index = 0;
    while index < N {
        out[index] = checked_f32(f64::from(lhs[index]) - f64::from(rhs[index]))?;
        index += 1;
    }
    Ok(out)
}

pub(crate) fn neg_array<const N: usize>(coeffs: &[f32; N]) -> [f32; N] {
    let mut out = [0.0f32; N];
    let mut index = 0;
    while index < N {
        out[index] = -coeffs[index];
        index += 1;
    }
    out
}

pub(crate) fn scale_array<const N: usize>(
    coeffs: &[f32; N],
    factor: f32,
) -> Result<[f32; N], AlgebraError> {
    if !factor.is_finite() {
        return Err(AlgebraError::NonFinite);
    }
    let mut out = [0.0f32; N];
    let mut index = 0;
    while index < N {
        out[index] = checked_f32(f64::from(coeffs[index]) * f64::from(factor))?;
        index += 1;
    }
    Ok(out)
}

pub(crate) fn from_f64_accumulator<const N: usize>(
    accumulator: &[f64; N],
) -> Result<[f32; N], AlgebraError> {
    let mut out = [0.0f32; N];
    let mut index = 0;
    while index < N {
        out[index] = checked_f32(accumulator[index])?;
        index += 1;
    }
    Ok(out)
}

/// Dense precomputed geometric product shared by generated and specialized
/// algebras. `table` is row-major of length `N * N`.
#[inline]
pub(crate) fn geometric_product_with_table<const N: usize>(
    lhs: &[f32; N],
    rhs: &[f32; N],
    table: &[BladeProduct],
) -> Result<[f32; N], AlgebraError> {
    // Dense table path: measured faster than flat sparse-term lists on dense inputs.
    // Sparse term tables remain available in the descriptor as precomputed data.
    let mut acc = [0.0f64; N];
    let mut a = 0;
    while a < N {
        let ca = f64::from(lhs[a]);
        if ca != 0.0 {
            let mut b = 0;
            while b < N {
                let entry = table[a * N + b];
                if entry.sign != 0 {
                    let cb = f64::from(rhs[b]);
                    if cb != 0.0 {
                        acc[usize::from(entry.mask)] += f64::from(entry.sign) * ca * cb;
                    }
                }
                b += 1;
            }
        }
        a += 1;
    }
    from_f64_accumulator(&acc)
}

pub(crate) fn geometric_product_array<S: AlgebraSpec, const N: usize>(
    lhs: &[f32; N],
    rhs: &[f32; N],
) -> Result<[f32; N], AlgebraError> {
    geometric_product_with_table(lhs, rhs, S::DESCRIPTOR.product_table)
}

/// Dense precomputed exterior product shared by generated and specialized
/// algebras.
#[inline]
pub(crate) fn wedge_with_table<const N: usize>(
    lhs: &[f32; N],
    rhs: &[f32; N],
    table: &[BladeProduct],
) -> Result<[f32; N], AlgebraError> {
    // Dense table path: keeps ca==0 block skip and avoids per-term indirection.
    let mut acc = [0.0f64; N];
    let mut a = 0;
    while a < N {
        let ca = f64::from(lhs[a]);
        if ca != 0.0 {
            let mut b = 0;
            while b < N {
                if (a & b) == 0 {
                    let entry = table[a * N + b];
                    if entry.sign != 0 {
                        let cb = f64::from(rhs[b]);
                        if cb != 0.0 {
                            acc[usize::from(entry.mask)] += f64::from(entry.sign) * ca * cb;
                        }
                    }
                }
                b += 1;
            }
        }
        a += 1;
    }
    from_f64_accumulator(&acc)
}

pub(crate) fn wedge_array<S: AlgebraSpec, const N: usize>(
    lhs: &[f32; N],
    rhs: &[f32; N],
) -> Result<[f32; N], AlgebraError> {
    wedge_with_table(lhs, rhs, S::DESCRIPTOR.product_table)
}

/// Dense precomputed left contraction shared by generated and specialized
/// algebras.
#[inline]
pub(crate) fn left_contraction_with_table<const N: usize>(
    lhs: &[f32; N],
    rhs: &[f32; N],
    table: &[BladeProduct],
    grades: &[u8],
) -> Result<[f32; N], AlgebraError> {
    // Dense table path: keeps ca==0 block skip and avoids per-term indirection.
    let mut acc = [0.0f64; N];
    let mut a = 0;
    while a < N {
        let ca = f64::from(lhs[a]);
        if ca != 0.0 {
            let grade_a = usize::from(grades[a]);
            let mut b = 0;
            while b < N {
                if (a & b) == a && grade_a <= usize::from(grades[b]) {
                    let entry = table[a * N + b];
                    if entry.sign != 0 {
                        let cb = f64::from(rhs[b]);
                        if cb != 0.0 {
                            acc[usize::from(entry.mask)] += f64::from(entry.sign) * ca * cb;
                        }
                    }
                }
                b += 1;
            }
        }
        a += 1;
    }
    from_f64_accumulator(&acc)
}

pub(crate) fn left_contraction_array<S: AlgebraSpec, const N: usize>(
    lhs: &[f32; N],
    rhs: &[f32; N],
) -> Result<[f32; N], AlgebraError> {
    left_contraction_with_table(lhs, rhs, S::DESCRIPTOR.product_table, S::DESCRIPTOR.grades)
}

pub(crate) fn norm_squared_array<const N: usize>(coeffs: &[f32; N]) -> f64 {
    let mut sum = 0.0f64;
    let mut index = 0;
    while index < N {
        let value = f64::from(coeffs[index]);
        sum += value * value;
        index += 1;
    }
    sum
}

pub(crate) fn normalize_array<const N: usize>(coeffs: &[f32; N]) -> Result<[f32; N], AlgebraError> {
    let norm = norm_squared_array(coeffs).sqrt();
    if !norm.is_finite() || norm <= f64::from(EPSILON) {
        return Err(AlgebraError::DegenerateNorm);
    }
    let inverse = 1.0 / norm;
    let mut acc = [0.0f64; N];
    let mut index = 0;
    while index < N {
        acc[index] = f64::from(coeffs[index]) * inverse;
        index += 1;
    }
    from_f64_accumulator(&acc)
}

pub(crate) fn approx_eq_arrays<const N: usize>(
    lhs: &[f32; N],
    rhs: &[f32; N],
    tolerance: f32,
) -> bool {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return false;
    }
    let tolerance = f64::from(tolerance);
    let mut index = 0;
    while index < N {
        let difference = f64::from(lhs[index]) - f64::from(rhs[index]);
        if difference.abs() > tolerance {
            return false;
        }
        index += 1;
    }
    true
}

/// Generate a concrete fixed-array algebra type from `(p, q, r, dimension, N)`.
macro_rules! define_algebra {
    ($(#[$meta:meta])* $name:ident, $p:literal, $q:literal, $r:literal, $dim:literal, $n:literal) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct $name {
            coeffs: [f32; $n],
        }

        impl Default for $name {
            fn default() -> Self {
                Self::zero()
            }
        }

        impl core::ops::Neg for $name {
            type Output = Self;

            fn neg(self) -> Self::Output {
                $name::neg(&self)
            }
        }

        impl $name {
            /// Algebra dimension.
            pub const DIMENSION: usize = $dim;
            /// Number of coefficients and basis blades.
            pub const BLADE_COUNT: usize = $n;

            const PRODUCT_TABLE: [$crate::ga_precomputed::BladeProduct; $n * $n] =
                $crate::ga_precomputed::build_product_table(
                    $dim as usize,
                    $p as usize,
                    $q as usize,
                    $r as usize,
                    $n as usize,
                );
            const REVERSE_SIGNS: [i8; $n] = $crate::ga_precomputed::build_reverse_signs();
            const INVOLUTION_SIGNS: [i8; $n] =
                $crate::ga_precomputed::build_involution_signs();
            const CONJUGATE_SIGNS: [i8; $n] =
                $crate::ga_precomputed::build_conjugate_signs();
            const GRADES: [u8; $n] = $crate::ga_precomputed::build_grade_table();
            const GEO_TERM_COUNT: usize =
                $crate::ga_precomputed::count_geometric_terms(&Self::PRODUCT_TABLE);
            const WEDGE_TERM_COUNT: usize =
                $crate::ga_precomputed::count_wedge_terms(
                    &Self::PRODUCT_TABLE,
                    $n as usize,
                );
            const CONTRACTION_TERM_COUNT: usize =
                $crate::ga_precomputed::count_contraction_terms(
                    &Self::PRODUCT_TABLE,
                    &Self::GRADES,
                    $n as usize,
                );
            const GEOMETRIC_TERMS_ALL: [$crate::ga_precomputed::ProductTerm; $n * $n] =
                $crate::ga_precomputed::build_geometric_terms(
                    &Self::PRODUCT_TABLE,
                    $n as usize,
                );
            const WEDGE_TERMS_ALL: [$crate::ga_precomputed::ProductTerm; $n * $n] =
                $crate::ga_precomputed::build_wedge_terms(
                    &Self::PRODUCT_TABLE,
                    $n as usize,
                );
            const CONTRACTION_TERMS_ALL: [$crate::ga_precomputed::ProductTerm; $n * $n] =
                $crate::ga_precomputed::build_contraction_terms(
                    &Self::PRODUCT_TABLE,
                    &Self::GRADES,
                    $n as usize,
                );

            /// Precomputed descriptor for this algebra.
            #[must_use]
            pub fn descriptor() -> $crate::ga_precomputed::AlgebraDescriptor {
                <Self as $crate::ga_precomputed::AlgebraSpec>::DESCRIPTOR
            }

            /// Zero multivector.
            #[must_use]
            pub const fn zero() -> Self {
                Self {
                    coeffs: [0.0; $n],
                }
            }

            /// Construct from fixed coefficients, rejecting non-finite values.
            pub fn from_coefficients(
                coeffs: [f32; $n],
            ) -> Result<Self, $crate::ga_precomputed::AlgebraError> {
                $crate::ga_precomputed::validate_array(&coeffs)?;
                Ok(Self { coeffs })
            }

            /// Construct a single basis blade with coefficient `+1`.
            pub fn basis_blade(
                mask: usize,
            ) -> Result<Self, $crate::ga_precomputed::AlgebraError> {
                if mask >= $n {
                    return Err($crate::ga_precomputed::AlgebraError::InvalidBlade(
                        mask,
                    ));
                }
                let mut coeffs = [0.0f32; $n];
                coeffs[mask] = 1.0;
                Ok(Self { coeffs })
            }

            /// Borrow the fixed coefficient array.
            #[must_use]
            pub const fn coefficients(&self) -> &[f32; $n] {
                &self.coeffs
            }

            /// Read one blade coefficient by mask.
            pub fn coeff(
                &self,
                mask: usize,
            ) -> Result<f32, $crate::ga_precomputed::AlgebraError> {
                self.coeffs
                    .get(mask)
                    .copied()
                    .ok_or($crate::ga_precomputed::AlgebraError::InvalidBlade(mask))
            }

            /// Check that every coefficient is finite.
            #[must_use]
            pub fn is_finite(&self) -> bool {
                $crate::ga_precomputed::array_is_finite(&self.coeffs)
            }

            /// Reject non-finite coefficients.
            pub fn validate(&self) -> Result<(), $crate::ga_precomputed::AlgebraError> {
                $crate::ga_precomputed::validate_array(&self.coeffs)
            }

            /// Scalar (grade-0) part.
            #[must_use]
            pub fn scalar_part(&self) -> f32 {
                self.coeffs[0]
            }

            /// Grade-1 vector part as a multivector.
            #[must_use]
            pub fn vector_part(&self) -> Self {
                Self {
                    coeffs: $crate::ga_precomputed::vector_part_array::<Self, $n>(
                        &self.coeffs,
                    ),
                }
            }

            /// Extract the homogeneous grade-`grade` part.
            pub fn grade(
                &self,
                grade: usize,
            ) -> Result<Self, $crate::ga_precomputed::AlgebraError> {
                if grade > Self::DIMENSION {
                    return Err($crate::ga_precomputed::AlgebraError::InvalidGrade(
                        grade,
                    ));
                }
                let coeffs = $crate::ga_precomputed::project_grade_array::<Self, $n>(
                    &self.coeffs,
                    grade,
                )?;
                Ok(Self { coeffs })
            }

            /// Grade of blade `mask`, or an error for an out-of-range mask.
            pub fn blade_grade(
                mask: usize,
            ) -> Result<usize, $crate::ga_precomputed::AlgebraError> {
                Self::descriptor().grade_of_blade(mask).map(usize::from)
            }

            /// Square (`+1`, `-1`, or `0`) of basis vector `bit`.
            pub fn basis_square(
                bit: usize,
            ) -> Result<i8, $crate::ga_precomputed::AlgebraError> {
                Self::descriptor().basis_square(bit)
            }

            /// Multivector addition, rejecting overflow/non-finite results.
            pub fn add(
                &self,
                rhs: &Self,
            ) -> Result<Self, $crate::ga_precomputed::AlgebraError> {
                Ok(Self {
                    coeffs: $crate::ga_precomputed::add_arrays(&self.coeffs, &rhs.coeffs)?,
                })
            }

            /// Multivector subtraction, rejecting overflow/non-finite results.
            pub fn sub(
                &self,
                rhs: &Self,
            ) -> Result<Self, $crate::ga_precomputed::AlgebraError> {
                Ok(Self {
                    coeffs: $crate::ga_precomputed::sub_arrays(&self.coeffs, &rhs.coeffs)?,
                })
            }

            /// Multivector negation.
            #[must_use]
            pub fn neg(&self) -> Self {
                Self {
                    coeffs: $crate::ga_precomputed::neg_array(&self.coeffs),
                }
            }

            /// Multiply by a scalar, rejecting non-finite scalar or overflow.
            pub fn scale(
                &self,
                factor: f32,
            ) -> Result<Self, $crate::ga_precomputed::AlgebraError> {
                Ok(Self {
                    coeffs: $crate::ga_precomputed::scale_array(&self.coeffs, factor)?,
                })
            }

            /// Geometric product, accumulated in `f64` and checked on output.
            pub fn geometric_product(
                &self,
                rhs: &Self,
            ) -> Result<Self, $crate::ga_precomputed::AlgebraError> {
                Ok(Self {
                    coeffs: $crate::ga_precomputed::geometric_product_array::<Self, $n>(
                        &self.coeffs,
                        &rhs.coeffs,
                    )?,
                })
            }

            /// Exterior (wedge) product with canonical basis ordering sign.
            pub fn wedge(
                &self,
                rhs: &Self,
            ) -> Result<Self, $crate::ga_precomputed::AlgebraError> {
                Ok(Self {
                    coeffs: $crate::ga_precomputed::wedge_array::<Self, $n>(
                        &self.coeffs,
                        &rhs.coeffs,
                    )?,
                })
            }

            /// Left contraction `a РІРЉСџ b`.
            pub fn left_contraction(
                &self,
                rhs: &Self,
            ) -> Result<Self, $crate::ga_precomputed::AlgebraError> {
                Ok(Self {
                    coeffs: $crate::ga_precomputed::left_contraction_array::<Self, $n>(
                        &self.coeffs,
                        &rhs.coeffs,
                    )?,
                })
            }

            /// Grade reversal: blade of grade `k` is multiplied by
            /// `(-1)^(k*(k-1)/2)`.
            #[must_use]
            pub fn reverse(&self) -> Self {
                Self {
                    coeffs: $crate::ga_precomputed::apply_signs(
                        &self.coeffs,
                        &Self::REVERSE_SIGNS,
                    ),
                }
            }

            /// Grade involution (main automorphism): grade `k` gets `(-1)^k`.
            #[must_use]
            pub fn involution(&self) -> Self {
                Self {
                    coeffs: $crate::ga_precomputed::apply_signs(
                        &self.coeffs,
                        &Self::INVOLUTION_SIGNS,
                    ),
                }
            }

            /// Alias for [`Self::involution`] matching `ga` naming.
            #[must_use]
            pub fn involute(&self) -> Self {
                self.involution()
            }

            /// Clifford conjugation: grade `k` gets `(-1)^(k*(k+1)/2)`.
            #[must_use]
            pub fn conjugate(&self) -> Self {
                Self {
                    coeffs: $crate::ga_precomputed::apply_signs(
                        &self.coeffs,
                        &Self::CONJUGATE_SIGNS,
                    ),
                }
            }

            /// Squared Euclidean coefficient norm, accumulated in `f64`.
            #[must_use]
            pub fn norm_squared(&self) -> f64 {
                $crate::ga_precomputed::norm_squared_array(&self.coeffs)
            }

            /// Euclidean coefficient norm, rejected if it exceeds `f32` range.
            pub fn norm(&self) -> Result<f32, $crate::ga_precomputed::AlgebraError> {
                $crate::ga_precomputed::checked_f32(self.norm_squared().sqrt())
            }

            /// Divide by the Euclidean coefficient norm.
            pub fn normalize(&self) -> Result<Self, $crate::ga_precomputed::AlgebraError> {
                Ok(Self {
                    coeffs: $crate::ga_precomputed::normalize_array(&self.coeffs)?,
                })
            }

            /// Component-wise approximate equality within `tolerance`.
            #[must_use]
            pub fn approx_eq(&self, rhs: &Self, tolerance: f32) -> bool {
                $crate::ga_precomputed::approx_eq_arrays(
                    &self.coeffs,
                    &rhs.coeffs,
                    tolerance,
                )
            }
        }

        impl $crate::ga_precomputed::AlgebraSpec for $name {
            const DESCRIPTOR: $crate::ga_precomputed::AlgebraDescriptor =
                $crate::ga_precomputed::AlgebraDescriptor {
                    p: $p,
                    q: $q,
                    r: $r,
                    dimension: $dim,
                    blade_count: $n,
                    basis_squares: $crate::ga_precomputed::build_basis_squares(
                        $dim as usize,
                        $p as usize,
                        $q as usize,
                        $r as usize,
                    ),
                    product_table: &Self::PRODUCT_TABLE,
                    reverse_signs: &Self::REVERSE_SIGNS,
                    involution_signs: &Self::INVOLUTION_SIGNS,
                    conjugate_signs: &Self::CONJUGATE_SIGNS,
                    grades: &Self::GRADES,
                    geometric_terms: &Self::GEOMETRIC_TERMS_ALL,
                    geometric_term_count: Self::GEO_TERM_COUNT,
                    wedge_terms: &Self::WEDGE_TERMS_ALL,
                    wedge_term_count: Self::WEDGE_TERM_COUNT,
                    contraction_terms: &Self::CONTRACTION_TERMS_ALL,
                    contraction_term_count: Self::CONTRACTION_TERM_COUNT,
                };
        }

        impl $crate::ga_precomputed::sealed::Sealed for $name {}
    };
}

define_algebra!(
    /// 3D Projective Geometric Algebra, signature `(3, 0, 1)`, 16 coefficients.
    ///
    /// Bits 0..=2 are positive `e1,e2,e3`; bit 3 is null `e0`.
    Pga3d,
    3,
    0,
    1,
    4,
    16
);

define_algebra!(
    /// 1D geometric algebra, signature `(1, 0, 0)`, 2 coefficients.
    Ga10,
    1,
    0,
    0,
    1,
    2
);

define_algebra!(
    /// 2D split algebra, signature `(1, 1, 0)`, 4 coefficients.
    ///
    /// Bit 0 is positive `e1`; bit 1 is negative `e2`.
    Ga11,
    1,
    1,
    0,
    2,
    4
);

define_algebra!(
    /// 5D conformal geometric algebra, signature `(4, 1, 0)`, 32 coefficients.
    ///
    /// Bits 0..=3 are positive; bit 4 is negative.
    Cga3d,
    4,
    1,
    0,
    5,
    32
);

define_algebra!(
    /// 3+1 Minkowski / spacetime algebra, signature `(3, 1, 0)`, 16
    /// coefficients.
    ///
    /// Mostly-plus basis: bits 0..=2 are positive spatial `e1,e2,e3`
    /// (`e_i^2 = +1`); bit 3 is negative timelike `e4` (`e4^2 = -1`).
    Minkowski3p1,
    3,
    1,
    0,
    4,
    16
);

/// Alias for [`Minkowski3p1`] emphasizing the spacetime-algebra role.
pub type Sta3p1 = Minkowski3p1;
/// Alias for [`Minkowski3p1`].
pub type Minkowski = Minkowski3p1;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga as legacy;
    use crate::ga::Signature as LegacySignature;
    use core::mem::size_of;

    define_algebra!(
        /// Test-only signature `(2, 1, 0)`, 8 coefficients, generated by the
        /// same macro to verify that a new algebra needs no operation rewrite.
        TestAlgebra210,
        2,
        1,
        0,
        3,
        8
    );

    fn pattern_a<const N: usize>() -> [f32; N] {
        let mut values = [0.0f32; N];
        let mut index = 0;
        while index < N {
            values[index] = (index as f32) * 0.25 - 0.5;
            index += 1;
        }
        values
    }

    fn pattern_b<const N: usize>() -> [f32; N] {
        let mut values = [0.0f32; N];
        let mut index = 0;
        while index < N {
            values[index] = ((index * index + 1) as f32) * 0.125 - 0.3;
            index += 1;
        }
        values
    }

    fn pattern_c<const N: usize>() -> [f32; N] {
        let mut values = [0.0f32; N];
        let mut index = 0;
        while index < N {
            values[index] = ((index % 3) as f32) * 0.5 - 0.25;
            index += 1;
        }
        values
    }

    fn max_abs_diff<const N: usize>(lhs: &[f32; N], rhs: &[f32; N]) -> f32 {
        let mut max = 0.0f32;
        let mut index = 0;
        while index < N {
            let diff = (lhs[index] - rhs[index]).abs();
            if diff > max {
                max = diff;
            }
            index += 1;
        }
        max
    }

    macro_rules! basic_test {
        ($test_name:ident, $ty:ident, $p:literal, $q:literal, $r:literal, $dim:literal, $n:literal) => {
            #[test]
            fn $test_name() {
                let descriptor = $ty::descriptor();
                assert_eq!(descriptor.validate(), Ok(()));
                assert_eq!(descriptor.signature(), ($p, $q, $r));
                assert_eq!(descriptor.dimension, $dim);
                assert_eq!(descriptor.blade_count, $n);
                assert_eq!(descriptor.product_table.len(), $n * $n);
                assert_eq!($ty::BLADE_COUNT, $n);
                assert_eq!($ty::blade_grade(1), Ok(1));
                assert_eq!($ty::basis_square(0), Ok(descriptor.basis_squares[0]));
                assert_eq!(size_of::<$ty>(), $n * size_of::<f32>());
                assert_eq!(<$ty as AlgebraSpec>::DESCRIPTOR, descriptor);

                let a = $ty::from_coefficients(pattern_a::<$n>()).expect("a");
                let b = $ty::from_coefficients(pattern_b::<$n>()).expect("b");
                assert_eq!(a.coefficients(), &pattern_a::<$n>());
                assert_eq!(a.validate(), Ok(()));
                assert!(a.is_finite());
                assert_eq!(a.scalar_part(), a.coefficients()[0]);
                assert_eq!(a.vector_part(), a.grade(1).expect("grade 1"));
                assert_eq!(a.neg(), a.scale(-1.0).expect("neg"));
                assert_eq!(a.add(&b).expect("add"), a.sub(&b.neg()).expect("sub"));
                assert!(matches!(
                    $ty::basis_blade($n),
                    Err(AlgebraError::InvalidBlade(_))
                ));

                for bit in 0..$dim {
                    let e = $ty::basis_blade(1usize << bit).expect("basis");
                    let square = e.geometric_product(&e).expect("square");
                    let expected = descriptor.basis_square(bit).expect("sig square");
                    assert_eq!(square.coefficients()[0], f32::from(expected));
                    for (index, value) in square.coefficients().iter().enumerate() {
                        if index != 0 {
                            assert_eq!(*value, 0.0);
                        }
                    }
                    assert_eq!(e.wedge(&e).expect("e wedge e"), $ty::zero());
                    let contraction = e.left_contraction(&e).expect("contraction");
                    assert_eq!(contraction.coefficients()[0], f32::from(expected));
                    for bit_b in (bit + 1)..$dim {
                        let f = $ty::basis_blade(1usize << bit_b).expect("basis");
                        let ef = e.geometric_product(&f).expect("ef");
                        let fe = f.geometric_product(&e).expect("fe");
                        assert_eq!(ef, fe.neg());
                        assert_eq!(
                            e.wedge(&f).expect("ef wedge"),
                            f.wedge(&e).expect("fe wedge").neg()
                        );
                        assert_eq!(e.left_contraction(&f).expect("contract"), $ty::zero());
                    }
                }
            }
        };
    }

    macro_rules! algebra_test {
        ($test_name:ident, $ty:ident, $dim:literal, $n:literal) => {
            #[test]
            fn $test_name() {
                let a = $ty::from_coefficients(pattern_a::<$n>()).expect("a");
                let b = $ty::from_coefficients(pattern_b::<$n>()).expect("b");
                let c = $ty::from_coefficients(pattern_c::<$n>()).expect("c");
                let ab = a.geometric_product(&b).expect("ab");
                let ab_c = ab.geometric_product(&c).expect("abc");
                let bc = b.geometric_product(&c).expect("bc");
                let a_bc = a.geometric_product(&bc).expect("abc2");
                // Dense f32 products in 32-blade CGA accumulate rounding through
                // two intermediate results (observed error ~4.9e-4).
                assert!(
                    ab_c.approx_eq(&a_bc, 1.0e-3),
                    "associativity error {:e}",
                    max_abs_diff(ab_c.coefficients(), a_bc.coefficients())
                );
                let sum = b.add(&c).expect("sum");
                let left_dist = a.geometric_product(&sum).expect("dist");
                let right_dist = ab
                    .add(&a.geometric_product(&c).expect("ac"))
                    .expect("dist2");
                assert!(left_dist.approx_eq(&right_dist, 1.0e-4), "distributivity");
                let wedge_dist = a.wedge(&sum).expect("wd");
                let wedge_sum = a
                    .wedge(&b)
                    .expect("wb")
                    .add(&a.wedge(&c).expect("wc"))
                    .expect("ws");
                assert!(
                    wedge_dist.approx_eq(&wedge_sum, 1.0e-4),
                    "wedge distributivity"
                );
                let contract_dist = a.left_contraction(&sum).expect("cd");
                let contract_sum = a
                    .left_contraction(&b)
                    .expect("cb")
                    .add(&a.left_contraction(&c).expect("cc"))
                    .expect("cs");
                assert!(
                    contract_dist.approx_eq(&contract_sum, 1.0e-4),
                    "contraction distributivity"
                );
                let reversed = ab.reverse();
                let reverse_product = b.reverse().geometric_product(&a.reverse()).expect("rev");
                assert!(reversed.approx_eq(&reverse_product, 1.0e-4));
                assert_eq!(a.reverse().reverse(), a);
                assert_eq!(a.conjugate(), a.involution().reverse());
                assert_eq!(a.involute(), a.involution());

                let descriptor = $ty::descriptor();
                let mut grade_sum = $ty::zero();
                for grade in 0..=$dim {
                    let projected = a.grade(grade).expect("grade");
                    for (mask, value) in projected.coefficients().iter().enumerate() {
                        if *value != 0.0 {
                            let actual = descriptor.grade_of_blade(mask).expect("g");
                            assert_eq!(usize::from(actual), grade);
                        }
                    }
                    grade_sum = grade_sum.add(&projected).expect("sum grades");
                }
                assert!(grade_sum.approx_eq(&a, 0.0));
                let norm = a.norm().expect("norm");
                assert!((norm * norm - a.norm_squared() as f32).abs() < 1.0e-4);
                let normalized = a.normalize().expect("normalize");
                assert!((normalized.norm().expect("norm") - 1.0).abs() < 1.0e-5);
                assert!(a.approx_eq(&a, 0.0));
                assert!(!a.approx_eq(&b, 0.0));
                assert!(a.approx_eq(&a, 1.0e-6));
                assert!(!a.approx_eq(&a, -1.0));
                assert!(!a.approx_eq(&a, f32::NAN));
                let first = a.geometric_product(&b).expect("det");
                let second = a.geometric_product(&b).expect("det2");
                assert_eq!(first, second);
            }
        };
    }

    macro_rules! edge_test {
        ($test_name:ident, $ty:ident, $dim:literal, $n:literal) => {
            #[test]
            fn $test_name() {
                assert!(matches!(
                    $ty::from_coefficients([f32::NAN; $n]),
                    Err(AlgebraError::NonFinite)
                ));
                assert!(matches!(
                    $ty::from_coefficients([f32::INFINITY; $n]),
                    Err(AlgebraError::NonFinite)
                ));
                assert!(matches!(
                    $ty::basis_blade($n),
                    Err(AlgebraError::InvalidBlade(_))
                ));
                let zero = $ty::zero();
                assert!(matches!(zero.coeff($n), Err(AlgebraError::InvalidBlade(_))));
                assert!(matches!(
                    zero.grade($dim + 1),
                    Err(AlgebraError::InvalidGrade(_))
                ));
                assert!(matches!(
                    zero.normalize(),
                    Err(AlgebraError::DegenerateNorm)
                ));
                assert!(matches!(
                    $ty::basis_blade(0).expect("e").scale(f32::NAN),
                    Err(AlgebraError::NonFinite)
                ));
                let two = $ty::basis_blade(0).expect("e").scale(2.0).expect("2e");
                assert!(matches!(two.scale(f32::MAX), Err(AlgebraError::NonFinite)));
                let tiny = $ty::basis_blade(0)
                    .expect("e")
                    .scale(EPSILON * 0.5)
                    .expect("tiny");
                assert!(matches!(
                    tiny.normalize(),
                    Err(AlgebraError::DegenerateNorm)
                ));
                let mut huge = [0.0f32; $n];
                huge[0] = f32::MAX;
                let huge = $ty::from_coefficients(huge).expect("huge finite");
                assert!(matches!(huge.add(&huge), Err(AlgebraError::NonFinite)));
                assert!(matches!(
                    huge.geometric_product(&huge),
                    Err(AlgebraError::NonFinite)
                ));
                assert!(matches!(
                    $ty::basis_blade($n),
                    Err(AlgebraError::InvalidBlade(_))
                ));
                assert!(matches!(
                    $ty::descriptor().basis_square($dim),
                    Err(AlgebraError::InvalidBlade(_))
                ));
                assert!(matches!(
                    $ty::descriptor().grade_of_blade($n),
                    Err(AlgebraError::InvalidBlade(_))
                ));
                assert!(matches!(
                    $ty::descriptor().blade_product($n, 0),
                    Err(AlgebraError::InvalidBlade(_))
                ));
                assert!(matches!(
                    $ty::descriptor().blade_product(0, $n),
                    Err(AlgebraError::InvalidBlade(_))
                ));
                let mut bad = $ty::descriptor();
                bad.blade_count += 1;
                assert!(matches!(
                    bad.validate(),
                    Err(AlgebraError::InvalidDescriptor)
                ));
            }
        };
    }

    macro_rules! parity_tables_test {
        ($test_name:ident, $new:ident, $old:path, $p:literal, $q:literal, $r:literal, $dim:literal, $n:literal) => {
            #[test]
            fn $test_name() {
                type Old = $old;
                let legacy_signature = LegacySignature::new($p, $q, $r).expect("signature");
                let descriptor = $new::descriptor();
                assert_eq!(descriptor.validate(), Ok(()));
                for a in 0..$n {
                    for b in 0..$n {
                        let (sign, mask) =
                            legacy_signature.blade_product(a, b).expect("blade product");
                        let entry = descriptor.blade_product(a, b).expect("table entry");
                        let expected_mask = if sign == 0 { 0 } else { mask };
                        assert_eq!((entry.sign, usize::from(entry.mask)), (sign, expected_mask));
                    }
                }
                for mask in 0..$n {
                    let new_basis = $new::basis_blade(mask).expect("basis");
                    let old_basis = Old::basis_blade(mask).expect("basis");
                    assert_eq!(new_basis.coefficients(), old_basis.coefficients());
                    assert_eq!(
                        new_basis.coeff(mask).expect("c"),
                        old_basis.coeff(mask).expect("c")
                    );
                }
                assert!(matches!(
                    $new::from_coefficients([f32::NAN; $n]),
                    Err(AlgebraError::NonFinite)
                ));
                assert!(matches!(
                    Old::from_coefficients([f32::NAN; $n]),
                    Err(legacy::GaError::NonFinite)
                ));
                assert!(matches!(
                    $new::zero().grade($dim + 1),
                    Err(AlgebraError::InvalidGrade(_))
                ));
                assert!(matches!(
                    Old::zero().grade($dim + 1),
                    Err(legacy::GaError::InvalidGrade(_))
                ));
            }
        };
    }

    macro_rules! parity_ops_test {
        ($test_name:ident, $new:ident, $old:path, $dim:literal, $n:literal) => {
            #[test]
            fn $test_name() {
                type Old = $old;
                let new_a = $new::from_coefficients(pattern_a::<$n>()).expect("new a");
                let new_b = $new::from_coefficients(pattern_b::<$n>()).expect("new b");
                let old_a = Old::from_coefficients(pattern_a::<$n>()).expect("old a");
                let old_b = Old::from_coefficients(pattern_b::<$n>()).expect("old b");
                assert_eq!(new_a.coefficients(), old_a.coefficients());
                assert_eq!(new_a.scalar_part(), old_a.scalar_part());
                assert_eq!(new_a.norm_squared(), old_a.norm_squared());
                assert_eq!(new_a.norm().expect("norm"), old_a.norm().expect("norm"));
                assert_eq!(new_a.is_finite(), old_a.is_finite());
                assert_eq!(
                    new_a.reverse().coefficients(),
                    old_a.reverse().coefficients()
                );
                assert_eq!(
                    new_a.involution().coefficients(),
                    old_a.involute().coefficients()
                );
                assert_eq!(
                    new_a.conjugate().coefficients(),
                    old_a.conjugate().coefficients()
                );
                assert_eq!(
                    new_a.vector_part().coefficients(),
                    old_a.vector_part().coefficients()
                );
                assert_eq!(
                    new_a.add(&new_b).expect("add").coefficients(),
                    old_a.add(&old_b).expect("add").coefficients()
                );
                assert_eq!(
                    new_a.sub(&new_b).expect("sub").coefficients(),
                    old_a.sub(&old_b).expect("sub").coefficients()
                );
                assert_eq!(new_a.neg().coefficients(), old_a.neg().coefficients());
                assert_eq!(
                    new_a.scale(1.25).expect("scale").coefficients(),
                    old_a.scale(1.25).expect("scale").coefficients()
                );
                assert_eq!(
                    new_a.geometric_product(&new_b).expect("gp").coefficients(),
                    old_a.geometric_product(&old_b).expect("gp").coefficients()
                );
                assert_eq!(
                    new_a.wedge(&new_b).expect("wedge").coefficients(),
                    old_a.wedge(&old_b).expect("wedge").coefficients()
                );
                assert_eq!(
                    new_a
                        .left_contraction(&new_b)
                        .expect("contract")
                        .coefficients(),
                    old_a
                        .left_contraction(&old_b)
                        .expect("contract")
                        .coefficients()
                );
                assert_eq!(
                    new_a.normalize().expect("norm").coefficients(),
                    old_a.normalize().expect("norm").coefficients()
                );
                for grade in 0..=$dim {
                    assert_eq!(
                        new_a.grade(grade).expect("grade").coefficients(),
                        old_a.grade(grade).expect("grade").coefficients()
                    );
                }
                assert_eq!(
                    new_a.approx_eq(&new_a, 1.0e-5),
                    old_a.approx_eq(&old_a, 1.0e-5)
                );
                assert_eq!(
                    new_a.approx_eq(&new_b, 1.0e-5),
                    old_a.approx_eq(&old_b, 1.0e-5)
                );
            }
        };
    }

    basic_test!(pga3d_basics, Pga3d, 3, 0, 1, 4, 16);
    algebra_test!(pga3d_algebra, Pga3d, 4, 16);
    basic_test!(cga3d_basics, Cga3d, 4, 1, 0, 5, 32);
    algebra_test!(cga3d_algebra, Cga3d, 5, 32);
    basic_test!(ga11_basics, Ga11, 1, 1, 0, 2, 4);
    algebra_test!(ga11_algebra, Ga11, 2, 4);
    basic_test!(ga10_basics, Ga10, 1, 0, 0, 1, 2);
    algebra_test!(ga10_algebra, Ga10, 1, 2);
    basic_test!(minkowski3p1_basics, Minkowski3p1, 3, 1, 0, 4, 16);
    algebra_test!(minkowski3p1_algebra, Minkowski3p1, 4, 16);
    basic_test!(test_algebra210_basics, TestAlgebra210, 2, 1, 0, 3, 8);
    algebra_test!(test_algebra210_algebra, TestAlgebra210, 3, 8);

    edge_test!(pga3d_boundaries_and_errors, Pga3d, 4, 16);
    edge_test!(cga3d_boundaries_and_errors, Cga3d, 5, 32);
    edge_test!(ga11_boundaries_and_errors, Ga11, 2, 4);
    edge_test!(ga10_boundaries_and_errors, Ga10, 1, 2);
    edge_test!(minkowski3p1_boundaries_and_errors, Minkowski3p1, 4, 16);
    edge_test!(test_algebra210_boundaries_and_errors, TestAlgebra210, 3, 8);

    parity_tables_test!(
        pga3d_tables_match_legacy_ga,
        Pga3d,
        legacy::Pga3d,
        3,
        0,
        1,
        4,
        16
    );
    parity_ops_test!(pga3d_matches_legacy_ga, Pga3d, legacy::Pga3d, 4, 16);
    parity_tables_test!(
        cga3d_tables_match_legacy_ga,
        Cga3d,
        legacy::Cga3d,
        4,
        1,
        0,
        5,
        32
    );
    parity_ops_test!(cga3d_matches_legacy_ga, Cga3d, legacy::Cga3d, 5, 32);
    parity_tables_test!(
        ga11_tables_match_legacy_ga,
        Ga11,
        legacy::Ga11,
        1,
        1,
        0,
        2,
        4
    );
    parity_ops_test!(ga11_matches_legacy_ga, Ga11, legacy::Ga11, 2, 4);
    parity_tables_test!(
        ga10_tables_match_legacy_ga,
        Ga10,
        legacy::Ga10,
        1,
        0,
        0,
        1,
        2
    );
    parity_ops_test!(ga10_matches_legacy_ga, Ga10, legacy::Ga10, 1, 2);

    #[test]
    fn descriptors_validate_for_every_algebra_and_tables_are_consistent() {
        let descriptors = [
            Pga3d::descriptor(),
            Cga3d::descriptor(),
            Ga11::descriptor(),
            Ga10::descriptor(),
            Minkowski3p1::descriptor(),
            TestAlgebra210::descriptor(),
        ];
        for descriptor in descriptors {
            assert_eq!(descriptor.validate(), Ok(()));
            let legacy = LegacySignature::new(descriptor.p, descriptor.q, descriptor.r)
                .expect("legacy signature");
            assert_eq!(legacy.dimension(), descriptor.dimension as u8);
            assert_eq!(legacy.blade_count(), descriptor.blade_count);
            for a in 0..descriptor.blade_count {
                for b in 0..descriptor.blade_count {
                    let (sign, mask) = legacy.blade_product(a, b).expect("legacy product");
                    let entry = descriptor.blade_product(a, b).expect("precomputed product");
                    let expected_mask = if sign == 0 { 0 } else { mask };
                    assert_eq!((entry.sign, usize::from(entry.mask)), (sign, expected_mask));
                }
            }
        }
        let mut invalid = Pga3d::descriptor();
        invalid.dimension = 3;
        assert_eq!(invalid.validate(), Err(AlgebraError::InvalidSignature));
        let mut invalid = Pga3d::descriptor();
        invalid.product_table = &[];
        assert!(matches!(
            invalid.validate(),
            Err(AlgebraError::InvalidDescriptor)
        ));
        let mut invalid = Pga3d::descriptor();
        invalid.reverse_signs = &[];
        assert!(matches!(
            invalid.validate(),
            Err(AlgebraError::InvalidDescriptor)
        ));
        assert_eq!(
            AlgebraError::InvalidDescriptor.to_string(),
            "invalid precomputed geometric algebra descriptor"
        );
        assert_eq!(
            AlgebraError::InvalidBlade(7).to_string(),
            "invalid geometric algebra blade mask 7"
        );
        assert_eq!(
            AlgebraError::InvalidGrade(7).to_string(),
            "invalid geometric algebra grade 7"
        );
        assert_eq!(
            AlgebraError::NonFinite.to_string(),
            "non-finite geometric algebra value"
        );
        assert_eq!(
            AlgebraError::DegenerateNorm.to_string(),
            "cannot normalise a degenerate multivector"
        );
        assert_eq!(
            AlgebraError::InvalidSignature.to_string(),
            "invalid geometric algebra signature"
        );
        let _: &dyn std::error::Error = &AlgebraError::NonFinite;
        assert_eq!(Sta3p1::descriptor().signature(), (3, 1, 0));
        assert_eq!(Minkowski::descriptor().signature(), (3, 1, 0));
        assert_eq!(algebra_descriptor::<Pga3d>(), Pga3d::descriptor());
        assert_eq!(
            algebra_descriptor::<TestAlgebra210>(),
            TestAlgebra210::descriptor()
        );
    }

    #[test]
    fn all_generated_algebras_match_canonical_tables() {
        fn check<S: AlgebraSpec>(signature: (u8, u8, u8), dimension: usize, blade_count: usize) {
            let descriptor = S::DESCRIPTOR;
            assert_eq!(descriptor.validate(), Ok(()));
            assert_eq!(descriptor.signature(), signature);
            assert_eq!(descriptor.dimension, dimension);
            assert_eq!(descriptor.blade_count, blade_count);
            let p = usize::from(descriptor.p);
            let q = usize::from(descriptor.q);
            let r = usize::from(descriptor.r);
            for bit in 0..dimension {
                assert_eq!(
                    descriptor.basis_square(bit).expect("basis square"),
                    basis_square_const(bit, p, q, r)
                );
            }
            for mask in 0..blade_count {
                let grade = popcount(mask);
                assert_eq!(
                    usize::from(descriptor.grades[mask]),
                    grade,
                    "grade mismatch at mask {mask}"
                );
                assert_eq!(
                    descriptor.reverse_signs[mask],
                    reverse_sign_for_grade(grade),
                    "reverse sign mismatch at mask {mask}"
                );
                assert_eq!(
                    descriptor.involution_signs[mask],
                    if grade % 2 == 0 { 1 } else { -1 },
                    "involution sign mismatch at mask {mask}"
                );
                assert_eq!(
                    descriptor.conjugate_signs[mask],
                    conjugate_sign_for_grade(grade),
                    "conjugate sign mismatch at mask {mask}"
                );
                for rhs in 0..blade_count {
                    let sign = blade_sign_const(dimension, p, q, r, mask, rhs);
                    let entry = descriptor
                        .blade_product(mask, rhs)
                        .expect("product table entry");
                    assert_eq!(entry.sign, sign, "sign mismatch at ({mask}, {rhs})");
                    let expected_mask = if sign == 0 { 0 } else { (mask ^ rhs) as u8 };
                    assert_eq!(
                        entry.mask, expected_mask,
                        "mask mismatch at ({mask}, {rhs})"
                    );
                }
            }
        }

        check::<Pga3d>((3, 0, 1), 4, 16);
        check::<Cga3d>((4, 1, 0), 5, 32);
        check::<Minkowski3p1>((3, 1, 0), 4, 16);
        check::<Ga11>((1, 1, 0), 2, 4);
        check::<Ga10>((1, 0, 0), 1, 2);
        check::<TestAlgebra210>((2, 1, 0), 3, 8);
    }

    #[test]
    fn minkowski_metric_is_mostly_plus_with_expected_squares() {
        let descriptor = Minkowski3p1::descriptor();
        assert_eq!(descriptor.signature(), (3, 1, 0));
        assert_eq!(descriptor.basis_square(0), Ok(1));
        assert_eq!(descriptor.basis_square(1), Ok(1));
        assert_eq!(descriptor.basis_square(2), Ok(1));
        assert_eq!(descriptor.basis_square(3), Ok(-1));
        assert_eq!(
            descriptor.basis_square(4),
            Err(AlgebraError::InvalidBlade(4))
        );
        let e4 = Minkowski3p1::basis_blade(1 << 3).expect("e4");
        let square = e4.geometric_product(&e4).expect("e4^2");
        assert_eq!(
            square,
            Minkowski3p1::from_coefficients({
                let mut coeffs = [0.0f32; 16];
                coeffs[0] = -1.0;
                coeffs
            })
            .expect("-1")
        );
        assert!(Minkowski3p1::basis_blade(1)
            .expect("e1")
            .geometric_product(&Minkowski3p1::basis_blade(2).expect("e2"))
            .expect("e1e2")
            .approx_eq(
                &Minkowski3p1::basis_blade(2)
                    .expect("e2")
                    .geometric_product(&Minkowski3p1::basis_blade(1).expect("e1"))
                    .expect("e2e1")
                    .scale(-1.0)
                    .expect("-"),
                0.0
            ));
    }

    fn dense_geometric<const N: usize>(
        table: &[BladeProduct],
        lhs: &[f32; N],
        rhs: &[f32; N],
    ) -> [f32; N] {
        let mut acc = [0.0f64; N];
        let mut a = 0usize;
        while a < N {
            let ca = f64::from(lhs[a]);
            if ca != 0.0 {
                let mut b = 0usize;
                while b < N {
                    let entry = table[a * N + b];
                    if entry.sign != 0 {
                        let cb = f64::from(rhs[b]);
                        if cb != 0.0 {
                            acc[usize::from(entry.mask)] += f64::from(entry.sign) * ca * cb;
                        }
                    }
                    b += 1;
                }
            }
            a += 1;
        }
        let mut out = [0.0f32; N];
        let mut i = 0usize;
        while i < N {
            out[i] = acc[i] as f32;
            i += 1;
        }
        out
    }

    fn dense_wedge<const N: usize>(
        table: &[BladeProduct],
        lhs: &[f32; N],
        rhs: &[f32; N],
    ) -> [f32; N] {
        let mut acc = [0.0f64; N];
        let mut a = 0usize;
        while a < N {
            let ca = f64::from(lhs[a]);
            if ca != 0.0 {
                let mut b = 0usize;
                while b < N {
                    if (a & b) == 0 {
                        let entry = table[a * N + b];
                        if entry.sign != 0 {
                            let cb = f64::from(rhs[b]);
                            if cb != 0.0 {
                                acc[usize::from(entry.mask)] += f64::from(entry.sign) * ca * cb;
                            }
                        }
                    }
                    b += 1;
                }
            }
            a += 1;
        }
        let mut out = [0.0f32; N];
        let mut i = 0usize;
        while i < N {
            out[i] = acc[i] as f32;
            i += 1;
        }
        out
    }

    fn dense_contraction<const N: usize>(
        table: &[BladeProduct],
        grades: &[u8],
        lhs: &[f32; N],
        rhs: &[f32; N],
    ) -> [f32; N] {
        let mut acc = [0.0f64; N];
        let mut a = 0usize;
        while a < N {
            let ca = f64::from(lhs[a]);
            if ca != 0.0 {
                let grade_a = usize::from(grades[a]);
                let mut b = 0usize;
                while b < N {
                    if (a & b) == a && grade_a <= usize::from(grades[b]) {
                        let entry = table[a * N + b];
                        if entry.sign != 0 {
                            let cb = f64::from(rhs[b]);
                            if cb != 0.0 {
                                acc[usize::from(entry.mask)] += f64::from(entry.sign) * ca * cb;
                            }
                        }
                    }
                    b += 1;
                }
            }
            a += 1;
        }
        let mut out = [0.0f32; N];
        let mut i = 0usize;
        while i < N {
            out[i] = acc[i] as f32;
            i += 1;
        }
        out
    }

    fn sample_values<const N: usize>(seed: u32) -> [f32; N] {
        let mut out = [0.0f32; N];
        let mut i = 0usize;
        let mut x = seed;
        while i < N {
            // Deterministic small integer-like values to keep f64/f32 accumulation stable.
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = ((x >> 24) as i32 % 9) - 4; // -4..4
            out[i] = v as f32 * 0.25;
            i += 1;
        }
        out
    }

    #[test]
    fn sparse_terms_match_dense_reference_for_all_supported_algebras() {
        fn check<S: AlgebraSpec + Copy + 'static, const N: usize>() {
            let d = S::DESCRIPTOR;
            assert_eq!(d.blade_count, N);
            assert_eq!(d.product_table.len(), N * N);
            // term counts must match table scan
            let mut geo = 0usize;
            let mut wedge = 0usize;
            let mut contr = 0usize;
            let mut a = 0usize;
            while a < N {
                let mut b = 0usize;
                while b < N {
                    let e = d.product_table[a * N + b];
                    if e.sign != 0 {
                        geo += 1;
                        if (a & b) == 0 {
                            wedge += 1;
                        }
                        if (a & b) == a && d.grades[a] <= d.grades[b] {
                            contr += 1;
                        }
                    }
                    b += 1;
                }
                a += 1;
            }
            assert_eq!(d.geometric_term_count, geo);
            assert_eq!(d.wedge_term_count, wedge);
            assert_eq!(d.contraction_term_count, contr);

            let lhs = sample_values::<N>(0x1234_5678);
            let rhs = sample_values::<N>(0x9ABC_DEF0);
            let dense_g = dense_geometric::<N>(d.product_table, &lhs, &rhs);
            let dense_w = dense_wedge::<N>(d.product_table, &lhs, &rhs);
            let dense_c = dense_contraction::<N>(d.product_table, d.grades, &lhs, &rhs);

            let mut acc_g = [0.0f64; N];
            for t in &d.geometric_terms[..d.geometric_term_count] {
                acc_g[usize::from(t.mask)] += f64::from(t.sign)
                    * f64::from(lhs[usize::from(t.a)])
                    * f64::from(rhs[usize::from(t.b)]);
            }
            let mut acc_w = [0.0f64; N];
            for t in &d.wedge_terms[..d.wedge_term_count] {
                acc_w[usize::from(t.mask)] += f64::from(t.sign)
                    * f64::from(lhs[usize::from(t.a)])
                    * f64::from(rhs[usize::from(t.b)]);
            }
            let mut acc_c = [0.0f64; N];
            for t in &d.contraction_terms[..d.contraction_term_count] {
                acc_c[usize::from(t.mask)] += f64::from(t.sign)
                    * f64::from(lhs[usize::from(t.a)])
                    * f64::from(rhs[usize::from(t.b)]);
            }
            let mut i = 0usize;
            while i < N {
                assert_eq!(acc_g[i] as f32, dense_g[i], "geo mismatch at {i}");
                assert_eq!(acc_w[i] as f32, dense_w[i], "wedge mismatch at {i}");
                assert_eq!(acc_c[i] as f32, dense_c[i], "contr mismatch at {i}");
                i += 1;
            }
        }

        check::<Pga3d, 16>();
        check::<Cga3d, 32>();
        check::<Minkowski3p1, 16>();
        check::<Ga11, 4>();
        check::<Ga10, 2>();
    }

    #[test]
    fn sparse_products_reject_non_finite_and_overflow() {
        let mut bad = [0.0f32; 16];
        bad[1] = f32::NAN;
        let bad = Pga3d::from_coefficients(bad);
        assert!(bad.is_err());

        let mut big = [0.0f32; 16];
        big[0] = f32::MAX;
        let big = Pga3d::from_coefficients(big).expect("finite");
        let err = big.geometric_product(&big).unwrap_err();
        assert_eq!(err, AlgebraError::NonFinite);

        let mut inf = [0.0f32; 16];
        inf[0] = f32::INFINITY;
        assert!(Pga3d::from_coefficients(inf).is_err());
    }

    #[test]
    fn perf_sparse_vs_dense_synthetic() {
        use std::time::Instant;

        fn bench<const N: usize>(name: &str, table: &[BladeProduct], lhs: [f32; N], rhs: [f32; N]) {
            let iters = 100_000u32;
            // dense
            let start = Instant::now();
            let mut sink = 0.0f32;
            let mut k = 0u32;
            while k < iters {
                let out = dense_geometric::<N>(table, &lhs, &rhs);
                sink += out[0];
                k += 1;
            }
            let dense = start.elapsed();
            // sparse via term list (same as new impl)
            let terms: Vec<ProductTerm> = {
                let mut v = Vec::new();
                let mut a = 0usize;
                while a < N {
                    let mut b = 0usize;
                    while b < N {
                        let e = table[a * N + b];
                        if e.sign != 0 {
                            v.push(ProductTerm {
                                a: a as u8,
                                b: b as u8,
                                sign: e.sign,
                                mask: e.mask,
                            });
                        }
                        b += 1;
                    }
                    a += 1;
                }
                v
            };
            let start = Instant::now();
            let mut sink2 = 0.0f32;
            let mut k = 0u32;
            while k < iters {
                let mut acc = [0.0f64; N];
                let mut i = 0usize;
                while i < terms.len() {
                    let t = terms[i];
                    let ca = f64::from(lhs[usize::from(t.a)]);
                    if ca != 0.0 {
                        let cb = f64::from(rhs[usize::from(t.b)]);
                        if cb != 0.0 {
                            acc[usize::from(t.mask)] += f64::from(t.sign) * ca * cb;
                        }
                    }
                    i += 1;
                }
                sink2 += acc[0] as f32;
                k += 1;
            }
            let sparse = start.elapsed();
            eprintln!(
                "perf {name}: dense={:?} sparse={:?} sink={}",
                dense,
                sparse,
                sink + sink2
            );
        }

        let pga_l = sample_values::<16>(1);
        let pga_r = sample_values::<16>(2);
        bench::<16>("PGA3D", Pga3d::descriptor().product_table, pga_l, pga_r);

        let cga_l = sample_values::<32>(3);
        let cga_r = sample_values::<32>(4);
        bench::<32>("CGA3D", Cga3d::descriptor().product_table, cga_l, cga_r);

        let mink_l = sample_values::<16>(5);
        let mink_r = sample_values::<16>(6);
        bench::<16>(
            "Minkowski3p1",
            Minkowski3p1::descriptor().product_table,
            mink_l,
            mink_r,
        );
    }

    fn lcg_next(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }

    fn fuzz_coeffs<const N: usize>(state: &mut u32) -> [f32; N] {
        let mut out = [0.0f32; N];
        let mut i = 0usize;
        while i < N {
            let x = lcg_next(state);
            let bucket = ((x >> 24) % 11) as i32 - 5; // -5..5
            let denom = 1 + ((x >> 20) % 4) as i32; // 1..4
            out[i] = bucket as f32 / denom as f32;
            i += 1;
        }
        out
    }

    fn assert_arrays_close<const N: usize>(lhs: &[f32; N], rhs: &[f32; N], tol: f32, ctx: &str) {
        let mut i = 0usize;
        while i < N {
            let diff = (lhs[i] - rhs[i]).abs();
            assert!(
                diff <= tol,
                "{ctx}: index {i} lhs={} rhs={} diff={diff} tol={tol}",
                lhs[i],
                rhs[i]
            );
            i += 1;
        }
    }

    macro_rules! fuzz_parity_helpers {
        ($linear:ident, $products:ident, $new:ident, $old:path, $dim:literal) => {
            fn $linear(new_a: &$new, new_b: &$new, old_a: &$old, old_b: &$old) {
                assert_eq!(new_a.coefficients(), old_a.coefficients());
                assert_eq!(new_a.scalar_part(), old_a.scalar_part());
                assert_eq!(
                    new_a.vector_part().coefficients(),
                    old_a.vector_part().coefficients()
                );
                assert_eq!(
                    new_a.reverse().coefficients(),
                    old_a.reverse().coefficients()
                );
                assert_eq!(
                    new_a.involution().coefficients(),
                    old_a.involute().coefficients()
                );
                assert_eq!(
                    new_a.conjugate().coefficients(),
                    old_a.conjugate().coefficients()
                );
                assert_eq!(
                    new_a.add(new_b).expect("add").coefficients(),
                    old_a.add(old_b).expect("add").coefficients()
                );
                assert_eq!(
                    new_a.sub(new_b).expect("sub").coefficients(),
                    old_a.sub(old_b).expect("sub").coefficients()
                );
                assert_eq!(new_a.neg().coefficients(), old_a.neg().coefficients());
                assert_eq!(
                    new_a.scale(-1.5).expect("scale").coefficients(),
                    old_a.scale(-1.5).expect("scale").coefficients()
                );
            }

            fn $products(new_a: &$new, new_b: &$new, old_a: &$old, old_b: &$old) {
                let new_gp = new_a.geometric_product(new_b).expect("gp");
                let old_gp = old_a.geometric_product(old_b).expect("gp");
                assert_arrays_close(
                    new_gp.coefficients(),
                    old_gp.coefficients(),
                    1.0e-4,
                    "geometric_product",
                );

                let new_wedge = new_a.wedge(new_b).expect("wedge");
                let old_wedge = old_a.wedge(old_b).expect("wedge");
                assert_arrays_close(
                    new_wedge.coefficients(),
                    old_wedge.coefficients(),
                    1.0e-4,
                    "wedge",
                );

                let new_contract = new_a.left_contraction(new_b).expect("contract");
                let old_contract = old_a.left_contraction(old_b).expect("contract");
                assert_arrays_close(
                    new_contract.coefficients(),
                    old_contract.coefficients(),
                    1.0e-4,
                    "left_contraction",
                );

                let mut grade: usize = 0;
                while grade <= $dim {
                    let new_g = new_a.grade(grade).expect("grade");
                    let old_g = old_a.grade(grade).expect("grade");
                    assert_eq!(new_g.coefficients(), old_g.coefficients());
                    grade += 1;
                }

                let new_norm_sq = new_a.norm_squared();
                let old_norm_sq = old_a.norm_squared();
                assert!(
                    (new_norm_sq - old_norm_sq).abs() <= 1.0e-4,
                    "norm_squared mismatch: {new_norm_sq} vs {old_norm_sq}"
                );
                match (new_a.norm(), old_a.norm()) {
                    (Ok(n), Ok(o)) => {
                        assert!((n - o).abs() <= 1.0e-5, "norm mismatch: {n} vs {o}")
                    }
                    (Err(ne), Err(oe)) => assert_eq!(format!("{ne:?}"), format!("{oe:?}")),
                    (n, o) => panic!("norm parity mismatch: {n:?} vs {o:?}"),
                }

                match (new_a.normalize(), old_a.normalize()) {
                    (Ok(n), Ok(o)) => {
                        assert_arrays_close(n.coefficients(), o.coefficients(), 1.0e-5, "normalize")
                    }
                    (Err(ne), Err(oe)) => assert_eq!(format!("{ne:?}"), format!("{oe:?}")),
                    (n, o) => panic!("normalize parity mismatch: {n:?} vs {o:?}"),
                }

                for tol in [0.0f32, 1.0e-6, 1.0e-4] {
                    assert_eq!(
                        new_a.approx_eq(new_a, tol),
                        old_a.approx_eq(old_a, tol),
                        "approx_eq self tol={tol}"
                    );
                    assert_eq!(
                        new_a.approx_eq(new_b, tol),
                        old_a.approx_eq(old_b, tol),
                        "approx_eq other tol={tol}"
                    );
                }
                assert_eq!(new_a.approx_eq(new_a, -1.0), old_a.approx_eq(old_a, -1.0));
                assert_eq!(
                    new_a.approx_eq(new_a, f32::NAN),
                    old_a.approx_eq(old_a, f32::NAN)
                );
            }
        };
    }

    macro_rules! fuzz_parity_test {
        ($test_name:ident, $linear:ident, $products:ident, $new:ident, $old:path, $dim:literal, $n:literal, $seed:expr) => {
            fuzz_parity_helpers!($linear, $products, $new, $old, $dim);
            #[test]
            fn $test_name() {
                let mut state: u32 = $seed;
                let mut iter: usize = 0;
                while iter < 300 {
                    let a = fuzz_coeffs::<$n>(&mut state);
                    let b = fuzz_coeffs::<$n>(&mut state);
                    let new_a = $new::from_coefficients(a).expect("new a");
                    let new_b = $new::from_coefficients(b).expect("new b");
                    let old_a = <$old>::from_coefficients(a).expect("old a");
                    let old_b = <$old>::from_coefficients(b).expect("old b");
                    $linear(&new_a, &new_b, &old_a, &old_b);
                    $products(&new_a, &new_b, &old_a, &old_b);
                    iter += 1;
                }
            }
        };
    }

    fuzz_parity_test!(
        pga3d_fuzz_parity_with_legacy_ga,
        check_pga3d_linear,
        check_pga3d_products,
        Pga3d,
        legacy::Pga3d,
        4,
        16,
        0xC0FF_EE01
    );
    fuzz_parity_test!(
        cga3d_fuzz_parity_with_legacy_ga,
        check_cga3d_linear,
        check_cga3d_products,
        Cga3d,
        legacy::Cga3d,
        5,
        32,
        0xC0FF_EE02
    );
    fuzz_parity_test!(
        ga11_fuzz_parity_with_legacy_ga,
        check_ga11_linear,
        check_ga11_products,
        Ga11,
        legacy::Ga11,
        2,
        4,
        0xC0FF_EE03
    );
    fuzz_parity_test!(
        ga10_fuzz_parity_with_legacy_ga,
        check_ga10_linear,
        check_ga10_products,
        Ga10,
        legacy::Ga10,
        1,
        2,
        0xC0FF_EE04
    );

    #[test]
    fn minkowski3p1_fuzz_self_consistency_deterministic() {
        let mut state: u32 = 0xC0FF_EE05;
        let mut iter: usize = 0;
        while iter < 300 {
            let a = fuzz_coeffs::<16>(&mut state);
            let b = fuzz_coeffs::<16>(&mut state);
            let mv_a = Minkowski3p1::from_coefficients(a).expect("a");
            let mv_b = Minkowski3p1::from_coefficients(b).expect("b");
            let gp = mv_a.geometric_product(&mv_b).expect("gp");
            let gp2 = mv_a.geometric_product(&mv_b).expect("gp2");
            assert_eq!(gp, gp2);
            assert_eq!(mv_a.reverse().reverse(), mv_a);
            assert_eq!(mv_a.conjugate(), mv_a.involution().reverse());
            assert_eq!(mv_a.grade(1).expect("g1"), mv_a.vector_part());
            let mut grade_sum = Minkowski3p1::zero();
            let mut grade: usize = 0;
            while grade <= 4 {
                grade_sum = grade_sum
                    .add(&mv_a.grade(grade).expect("grade"))
                    .expect("sum");
                grade += 1;
            }
            assert!(grade_sum.approx_eq(&mv_a, 0.0));
            iter += 1;
        }
    }
}
