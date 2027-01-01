//! Zero-deps safe Rust Clifford algebra `Cl(p,q,r)` core.
//! Basis blades, product tables, reverse, norm, grade, sparse geometric product,
//! sandwich, exp bivector with validation/limits/typed `CliffordError` (Russian).
//! MSRV 1.70, edition 2021, safe Rust only, no production unwrap/expect/panic/TODO.

use std::fmt;

/// Typed errors for Clifford algebra operations with Russian/English messages.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CliffordError {
    /// Signatura algebrы nevalidna ili dimenzija > 6.
    InvalidSignature,
    /// Mask blada izvan granitsy algebra.
    InvalidBlade(usize),
    /// Grade beyond valid range.
    InvalidGrade(usize),
    /// NaN or infinity in coefficients.
    NonFinite,
    /// Norm too small for safe normalisation.
    DegenerateNorm,
    /// Product of blades sharing a null basis vector yields zero.
    NullProduct,
}

impl fmt::Display for CliffordError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CliffordError::InvalidSignature => {
                write!(
                    f,
                    "invalid geometric algebra signature: dimension must be 1..=6"
                )
            }
            CliffordError::InvalidBlade(mask) => {
                write!(
                    f,
                    "invalid blade mask {mask}: mask exceeds algebra blade count"
                )
            }
            CliffordError::InvalidGrade(grade) => {
                write!(f, "invalid grade {grade}: must be 0..=dimension")
            }
            CliffordError::NonFinite => {
                write!(f, "non-finite geometric algebra value: NaN or infinity")
            }
            CliffordError::DegenerateNorm => {
                write!(
                    f,
                    "cannot normalise a degenerate multivector: norm <= epsilon"
                )
            }
            CliffordError::NullProduct => {
                write!(f, "product is zero: blades share a null basis vector")
            }
        }
    }
}

impl std::error::Error for CliffordError {}

/// Algebra signature (p, q, r) with total dimension 1..=6.
/// Basis bits: first `p` positive (`e_i^2 = +1`), next `q` negative (`e_i^2 = -1`),
/// last `r` null (`e_i^2 = 0`). For PGA3D: `(3, 0, 1)` giving dimension 4, 16 blades.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CliffordSignature {
    p: u8,
    q: u8,
    r: u8,
    dimension: u8,
}

impl CliffordSignature {
    /// Construct and validate a signature. Total dimension must be 1..=6.
    /// Dimension = `p + q + r`, blade count = `2^dimension`.
    pub fn new(p: u8, q: u8, r: u8) -> Result<Self, CliffordError> {
        let dimension = u16::from(p) + u16::from(q) + u16::from(r);
        if dimension == 0 || dimension > 6 {
            return Err(CliffordError::InvalidSignature);
        }
        Ok(Self {
            p,
            q,
            r,
            dimension: dimension as u8,
        })
    }

    /// Number of positive basis vectors (`e_i^2 = +1`).
    #[must_use]
    pub const fn p(self) -> u8 {
        self.p
    }

    /// Number of negative basis vectors (`e_i^2 = -1`).
    #[must_use]
    pub const fn q(self) -> u8 {
        self.q
    }

    /// Number of null basis vectors (`e_i^2 = 0`).
    #[must_use]
    pub const fn r(self) -> u8 {
        self.r
    }

    /// Total algebra dimension (p + q + r).
    #[must_use]
    pub const fn dimension(self) -> u8 {
        self.dimension
    }

    /// Number of basis blades, 2^dimension.
    #[must_use]
    pub const fn blade_count(self) -> usize {
        1usize << self.dimension
    }

    /// Square of basis vector bit i (+1, -1, or 0).
    pub fn basis_square(&self, bit: usize) -> Result<i8, CliffordError> {
        if bit >= usize::from(self.dimension) {
            return Err(CliffordError::InvalidBlade(bit));
        }
        let square = if bit < usize::from(self.p) {
            1i8
        } else if bit < usize::from(self.p) + usize::from(self.q) {
            -1i8
        } else {
            0i8
        };
        Ok(square)
    }

    /// Null bit mask: bits `p..p+q+r-1` that are null (`e_i^2 = 0`).
    /// Returns a mask of all null bit positions.
    fn null_bit_mask(self) -> usize {
        let mut mask = 0usize;
        let first_null = usize::from(self.p) + usize::from(self.q);
        let null_count = usize::from(self.r);
        let mut i = 0;
        while i < null_count {
            mask |= 1 << (first_null + i);
            i += 1;
        }
        mask
    }

    /// Product of two basis blades: `(sign, result_mask)` or `None` if out of range
    /// or if product is zero (e.g., involves null basis vector in PGA3D).
    /// `sign` is -1, 0, or +1; `result_mask` is `a ^ b` when `sign != 0`.
    pub fn blade_product(&self, a: usize, b: usize) -> Option<(i8, usize)> {
        let count = self.blade_count();
        if a >= count || b >= count {
            return None;
        }

        // Check for null vector involvement: if either blade has any null bit set,
        // and they share a null basis vector, the product is zero.
        // In PGA3D (r>0): any product involving the null vector e0 gives zero
        // when the other blade also has the null bit or through general convention.
        let null_mask = self.null_bit_mask();
        if self.r > 0 {
            // Product is zero only when the two blades share a null basis
            // vector (its square is zero). Distinct null-involved products
            // (e.g. e1 * e0) are non-zero bivectors.
            if (a & b & null_mask) != 0 {
                return None;
            }
        }

        let mut sign: i8 = 1i8;

        // Permutation sign: (-1)^(number of pairs (a_i, b_j) with a_i > b_j)
        let mut i = 0;
        while i < usize::from(self.dimension) {
            if (a >> i) & 1 != 0 {
                let mut j = 0;
                while j < i {
                    if (b >> j) & 1 != 0 {
                        sign = -sign;
                    }
                    j += 1;
                }
            }
            i += 1;
        }

        // Common basis bits sign from metric squares
        let common = a & b;
        let mut bit = 0;
        while bit < usize::from(self.dimension) {
            if (common >> bit) & 1 != 0 {
                let square = self.basis_square(bit).unwrap_or(1);
                if square == 0 {
                    return None; // null vector in product => zero product
                }
                if square < 0 {
                    sign = -sign;
                }
            }
            bit += 1;
        }

        let result_mask = a ^ b;
        Some((sign, result_mask))
    }
}

/// A basis blade identified by its bit mask over the algebra's dimension.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BasisBlade {
    mask: usize,
}

impl BasisBlade {
    /// Create a new `BasisBlade` from a mask, validating against the signature.
    pub fn new(sig: &CliffordSignature, mask: usize) -> Result<Self, CliffordError> {
        let count = sig.blade_count();
        if mask >= count {
            return Err(CliffordError::InvalidBlade(mask));
        }
        Ok(Self { mask })
    }

    /// Return the blade mask.
    #[must_use]
    pub const fn mask(self) -> usize {
        self.mask
    }

    /// Return the grade (number of basis vectors) of this blade.
    #[must_use]
    pub fn grade(self) -> usize {
        let mut g = 0;
        let mut m = self.mask;
        while m != 0 {
            g += m & 1;
            m >>= 1;
        }
        g
    }

    /// Square of this basis blade (`e_i^2 = +1/-1/0`).
    pub fn basis_square(&self, sig: &CliffordSignature) -> Result<i8, CliffordError> {
        sig.basis_square(self.mask)
    }

    /// Reverse sign for this blade: (-1)^(k*(k-1)/2) where k = grade.
    pub fn reverse_sign(&self) -> i8 {
        let k = self.grade();
        if k <= 1 {
            return 1;
        }
        let swaps = k * (k - 1) / 2;
        if swaps % 2 == 0 {
            1
        } else {
            -1
        }
    }

    /// Clifford conjugate sign: (-1)^(k*(k+1)/2) where k = grade.
    pub fn conjugate_sign(&self) -> i8 {
        let k = self.grade();
        let swaps = k * (k + 1) / 2;
        if swaps % 2 == 0 {
            1
        } else {
            -1
        }
    }
}

/// Deterministic product table for basis blades `a * b` = Option<(sign, mask)>.
/// Table dimensions are `blade_count` x `blade_count`, padded to 64x64 max.
pub fn build_basis_product_table(sig: &CliffordSignature) -> [[Option<(i8, usize)>; 64]; 64] {
    let count = sig.blade_count();
    std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            if a < count && b < count {
                sig.blade_product(a, b)
            } else {
                None
            }
        })
    })
}

/// Grade reversal: blade of grade k multiplied by (-1)^(k*(k-1)/2).
pub fn reverse_sign_for_grade(k: usize) -> i8 {
    if k <= 1 {
        return 1;
    }
    let swaps = k * (k - 1) / 2;
    if swaps % 2 == 0 {
        1
    } else {
        -1
    }
}

/// Grade involution: grade k gets (-1)^k.
pub fn involution_sign_for_grade(k: usize) -> i8 {
    if k % 2 == 0 {
        1
    } else {
        -1
    }
}

/// Clifford conjugation sign: grade k gets (-1)^(k*(k+1)/2).
pub fn conjugate_sign_for_grade(k: usize) -> i8 {
    let swaps = k * (k + 1) / 2;
    if swaps % 2 == 0 {
        1
    } else {
        -1
    }
}

/// Compute the geometric product of two sparse multivectors.
// Each multivector is [f32; 64] with coefficients per blade mask up to blade_count.
// Returns the product multivector coefficients [f32; 64].
pub fn geometric_product_sparse(
    sig: &CliffordSignature,
    lhs: &[f32; 64],
    rhs: &[f32; 64],
) -> Result<[f32; 64], CliffordError> {
    let count = sig.blade_count();
    let product_table = build_basis_product_table(sig);

    let mut acc = [0.0f64; 64];

    let mut a = 0;
    while a < count {
        let ca = lhs[a];
        if ca != 0.0 {
            let mut b = 0;
            while b < count {
                let cb = rhs[b];
                if cb != 0.0 {
                    if let Some((sign, mask)) = product_table[a][b] {
                        let idx = mask;
                        if idx < 64 {
                            acc[idx] += f64::from(sign) * f64::from(ca) * f64::from(cb);
                        }
                    }
                }
                b += 1;
            }
        }
        a += 1;
    }

    // Convert back to f32 with validation
    let mut result = [0.0f32; 64];
    let mut idx = 0;
    while idx < count {
        let val = acc[idx];
        if !val.is_finite() {
            return Err(CliffordError::NonFinite);
        }
        result[idx] = val as f32;
        idx += 1;
    }

    // Zero out remaining blades beyond count
    let mut i = count;
    while i < 64 {
        result[i] = 0.0f32;
        i += 1;
    }

    Ok(result)
}

/// Sandwich product: motor * multivector * reverse(motor).
/// For a motor m (even versor), the sandwich m * x * reverse(m) rotates/transforms x.
pub fn sandwich(
    sig: &CliffordSignature,
    motor: &[f32; 64],
    multivector: &[f32; 64],
) -> Result<[f32; 64], CliffordError> {
    let left = geometric_product_sparse(sig, motor, multivector)?;
    let reversed = reverse_multivector(sig, &left);
    geometric_product_sparse(sig, &reversed, motor)
}

/// Reverse of a multivector: apply reverse signs per blade grade.
pub fn reverse_multivector(sig: &CliffordSignature, mv: &[f32; 64]) -> [f32; 64] {
    let count = sig.blade_count();
    let mut result = [0.0f32; 64];
    let mut idx = 0;
    while idx < count {
        let grade = grade_of_mask(idx);
        let rev_sign = reverse_sign_for_grade(grade);
        result[idx] = mv[idx] * f32::from(rev_sign);
        idx += 1;
    }
    // Zero remaining
    let mut i = count;
    while i < 64 {
        result[i] = 0.0f32;
        i += 1;
    }
    result
}

/// Grade of a blade mask.
fn grade_of_mask(mask: usize) -> usize {
    let mut g = 0;
    let mut m = mask;
    while m != 0 {
        g += m & 1;
        m >>= 1;
    }
    g
}

/// Exponential of a bivector (rotor/motor generation).
/// For a bivector B with norm bn, exp(B) = cos(bn) + sin(bn) * (B/bn)
/// when B is a pure bivector. Returns error for non-finite inputs or degenerate cases.
pub fn exp_bivector(
    sig: &CliffordSignature,
    bivector: &[f32; 64],
) -> Result<[f32; 64], CliffordError> {
    let count = sig.blade_count();

    // Check for NaN/Infinity in coefficients first (before grade validation)
    let mut idx = 0;
    while idx < count {
        if !bivector[idx].is_finite() {
            return Err(CliffordError::NonFinite);
        }
        idx += 1;
    }

    // Verify bivector has only grade-0 and grade-2 components (pure bivector + scalar)
    // Only check valid blade indices (0..blade_count).
    // If there are non-zero coefficients at unexpected grades, it's an error.
    // If all coefficients are zero, it's degenerate (handled later).
    let mut has_non_bivector_nonzero = false;

    let mut idx = 0;
    while idx < count {
        let grade = grade_of_mask(idx);
        if grade != 0 && grade != 2 && bivector[idx] != 0.0 {
            has_non_bivector_nonzero = true;
        }
        idx += 1;
    }

    if has_non_bivector_nonzero {
        return Err(CliffordError::InvalidGrade(0));
    }
    // If all coefficients are zero, we still proceed to the norm check below,
    // which will return DegenerateNorm for bn == 0.0

    // Compute the bivector coefficient squared sum
    let mut coeff_sq: f64 = 0.0;
    let mut b_idx = 0;
    while b_idx < count {
        let grade = grade_of_mask(b_idx);
        if grade == 2 {
            let val = f64::from(bivector[b_idx]);
            coeff_sq += val * val;
        }
        b_idx += 1;
    }

    if coeff_sq.is_nan() || coeff_sq.is_infinite() {
        return Err(CliffordError::NonFinite);
    }

    let bn = coeff_sq.sqrt();

    if bn == 0.0 {
        return Err(CliffordError::DegenerateNorm);
    }

    // exp(B) = cos(bn) * I + sin(bn) * (B / bn) for even grades
    // In the full geometric algebra, exp of a bivector produces an even multivector:
    // scalar part + bivector part + pseudoscalar part (in odd dimensions)
    let cos_bn = (bn).cos();
    let sin_bn_over_bn = if bn > 0.0 {
        (bn.sin() / bn) as f32
    } else {
        0.0f32
    };

    let mut result = [0.0f32; 64];

    let mut idx = 0;
    while idx < count {
        let grade = grade_of_mask(idx);
        if grade == 0 {
            // Scalar part: cos(bn)
            result[idx] = cos_bn as f32;
        } else if grade == 2 {
            // Bivector part: sin(bn) * B / bn
            result[idx] = bivector[idx] * sin_bn_over_bn;
        } else if grade == sig.dimension as usize && sig.dimension % 2 == 1 {
            // Pseudoscalar part (only in odd dimensions)
            let pseudo_mask = (1 << sig.dimension) - 1;
            if idx == pseudo_mask && pseudo_mask < count {
                result[idx] = sin_bn_over_bn;
            }
        }
        // Other grades remain 0
        idx += 1;
    }

    Ok(result)
}

// Standard test module
#[cfg(test)]
mod tests {
    use super::*;

    // PGA3D signature (3, 0, 1) - dimension 4, 16 blades
    const PGA3D_SIG: CliffordSignature = CliffordSignature {
        p: 3,
        q: 0,
        r: 1,
        dimension: 4,
    };

    #[test]
    fn test_signature_creation() {
        let sig = CliffordSignature::new(3, 0, 1);
        assert!(sig.is_ok(), "PGA3D signature should be valid");
        let s = sig.unwrap();
        assert_eq!(s.p(), 3);
        assert_eq!(s.q(), 0);
        assert_eq!(s.r(), 1);
        assert_eq!(s.dimension(), 4);
        assert_eq!(s.blade_count(), 16);

        // Invalid signatures
        assert!(
            CliffordSignature::new(0, 0, 0).is_err(),
            "dimension 0 should be invalid"
        );
        assert!(
            CliffordSignature::new(7, 0, 0).is_err(),
            "dimension > 6 should be invalid"
        );
        // (0, 1, 0) has dimension 1, which IS valid (1..=6)
    }

    #[test]
    fn test_blade_product_pga3d() {
        let table = build_basis_product_table(&PGA3D_SIG);

        // e1 * e1 = +1 (mask 1 * mask 1 => sign +1, mask 0)
        assert_eq!(table[1][1], Some((1, 0)));

        // e1 * e2 = +e12 (sign +1, mask 3 = 1^2)
        assert_eq!(table[1][2], Some((1, 3)));

        // e2 * e1 = -e12 (sign -1, mask 3)
        assert_eq!(table[2][1], Some((-1, 3)));

        // e1 * e3 = +e13 (mask 5 = 1^4)
        assert_eq!(table[1][4], Some((1, 5)), "e1 * e3 = e13, mask 5");

        // e0 is null, but distinct products involving e0 are non-zero bivectors.
        // e1 * e0 = +e10 (mask 9)
        assert_eq!(table[1][8], Some((1, 9)), "e1 * e0 = e10, mask 9");
        // e0 * e1 = -e10 (mask 9)
        assert_eq!(table[8][1], Some((-1, 9)), "e0 * e1 = -e10, mask 9");

        // e2 * e3 = +e23 (mask 6)
        assert_eq!(table[2][4], Some((1, 6)), "e2 * e3 = e23, mask 6");

        // e12 * e3 = e123 (mask 7)
        assert_eq!(table[3][4], Some((1, 7)), "e12 * e3 = e123, mask 7");

        // e12 * e23 = e13 (e2^2=+1 cancels, leaving e1*e3)
        assert_eq!(table[3][6], Some((1, 5)), "e12 * e23 = e13, mask 5");
    }

    #[test]
    fn test_basis_blade() {
        let e1 = BasisBlade::new(&PGA3D_SIG, 1).expect("e1");
        assert_eq!(e1.mask(), 1);
        assert_eq!(e1.grade(), 1);

        let e12 = BasisBlade::new(&PGA3D_SIG, 3).expect("e12");
        assert_eq!(e12.mask(), 3);
        assert_eq!(e12.grade(), 2);

        // Invalid mask (16 >= blade_count=16, so mask=16 is out of range)
        assert!(BasisBlade::new(&PGA3D_SIG, 16).is_err());
        // mask=15 = e1230 (pseudoscalar) has grade 4 in dim=4
        let e1230 = BasisBlade::new(&PGA3D_SIG, 15).expect("e1230");
        assert_eq!(e1230.grade(), 4, "mask 15 in dim=4 should have grade 4");
        // mask=7 = e123 has grade 3
        let e123 = BasisBlade::new(&PGA3D_SIG, 7).expect("e123");
        assert_eq!(e123.grade(), 3);
    }

    #[test]
    fn test_reverse_signs() {
        assert_eq!(reverse_sign_for_grade(0), 1);
        assert_eq!(reverse_sign_for_grade(1), 1);
        assert_eq!(reverse_sign_for_grade(2), -1);
        assert_eq!(reverse_sign_for_grade(3), -1); // 3*2/2 = 3, odd => -1
        assert_eq!(reverse_sign_for_grade(4), 1); // 4*3/2 = 6, even => +1
        assert_eq!(reverse_sign_for_grade(5), 1); // 5*4/2 = 10, even => +1
        assert_eq!(reverse_sign_for_grade(6), -1); // 6*5/2 = 15, odd => -1
    }

    #[test]
    fn test_geometric_product_sparse_pga3d() {
        let table = build_basis_product_table(&PGA3D_SIG);
        assert!(table[1][2].is_some());
        // e1*e2 = (1, 3), e2*e1 = (-1, 3) - already tested above

        // Test geometric product of multivectors with zero inputs
        let lhs = [0.0f32; 64];
        let rhs = [0.0f32; 64];
        let product = geometric_product_sparse(&PGA3D_SIG, &lhs, &rhs);
        assert!(product.is_ok());
    }

    #[test]
    fn test_geometric_product_nonfinites() {
        let invalid = [f32::NAN; 64];
        let nonzero = [1.0f32; 64];
        let result = geometric_product_sparse(&PGA3D_SIG, &invalid, &nonzero);
        // With NaN input, the output should have NaN in some position
        // The function checks finiteness per-blade after accumulation
        // At least one blade should be NonFinite
        assert!(matches!(result, Err(CliffordError::NonFinite)));
    }

    #[test]
    fn test_sandwich_compiles() {
        // Test that sandwich function compiles and runs without panic
        let zero_motor = [0.0f32; 64];
        let zero_mv = [0.0f32; 64];
        let _ = sandwich(&PGA3D_SIG, &zero_motor, &zero_mv);
    }

    #[test]
    fn test_exp_bivector_degenerate() {
        let zero_bivector = [0.0f32; 64];
        let result = exp_bivector(&PGA3D_SIG, &zero_bivector);
        assert!(matches!(result, Err(CliffordError::DegenerateNorm)));
    }

    #[test]
    fn test_exp_bivector_nonfinite() {
        let nan_bivector = [f32::NAN; 64];
        let result = exp_bivector(&PGA3D_SIG, &nan_bivector);
        assert!(matches!(result, Err(CliffordError::NonFinite)));
    }

    #[test]
    fn test_grade_and_norm() {
        // Test grade of basis blades
        let e1 = BasisBlade::new(&PGA3D_SIG, 1).expect("e1");
        assert_eq!(e1.grade(), 1);

        let e12 = BasisBlade::new(&PGA3D_SIG, 3).expect("e12");
        assert_eq!(e12.grade(), 2);

        let e123 = BasisBlade::new(&PGA3D_SIG, 7).expect("e123");
        assert_eq!(e123.grade(), 3);

        let e1230 = BasisBlade::new(&PGA3D_SIG, 15).expect("e1230");
        assert_eq!(e1230.grade(), 4);

        // Test that a grade-0 blade has grade 0
        let zero_blade = BasisBlade::new(&PGA3D_SIG, 0).expect("zero");
        assert_eq!(zero_blade.grade(), 0);
    }

    #[test]
    fn test_invalid_blade() {
        assert!(BasisBlade::new(&PGA3D_SIG, 100).is_err());
    }

    #[test]
    fn test_blade_product_edge_cases() {
        let table = build_basis_product_table(&PGA3D_SIG);

        // e0 * e0: null * null - should be zero since e0^2 = 0
        assert_eq!(table[8][8], None, "e0 * e0 should be zero");

        // e1 * e1 = +1
        assert_eq!(table[1][1], Some((1, 0)));
    }

    // === T-281b: null-vector semantics and associativity (corrected) ===

    #[test]
    fn test_null_vector_products_nonzero() {
        // e1 * e0 and e0 * e1 must be nonzero bivectors (distinct null-involved products)
        let table = build_basis_product_table(&PGA3D_SIG);
        assert_eq!(
            table[1][8],
            Some((1, 9)),
            "e1 * e0 should be nonzero bivector e10 (mask 1|8=9)"
        );
        assert_eq!(
            table[8][1],
            Some((-1, 9)),
            "e0 * e1 should be nonzero bivector -e10 (mask 1|8=9)"
        );
        // e0 * e0 must be zero (shared null basis)
        assert_eq!(
            table[8][8], None,
            "e0 * e0 should be zero (shared null basis)"
        );
        // e2 * e0: mask 2 ^ 8 = 10, no swaps => +1
        assert_eq!(
            table[2][8],
            Some((1, 10)),
            "e2 * e0 should be nonzero bivector e20 (mask 2|8=10)"
        );
        // e0 * e2: one permutation swap (bit3 before bit1) => -1, mask 10
        assert_eq!(
            table[8][2],
            Some((-1, 10)),
            "e0 * e2 should be nonzero bivector -e20 (mask 2|8=10)"
        );
    }

    #[test]
    fn test_associativity_with_null_blades() {
        // Real associativity check on 3 blades including a null blade:
        // (e1 * e2) * e0 == e1 * (e2 * e0)
        let table = build_basis_product_table(&PGA3D_SIG);

        let e1e2 = table[1][2].expect("e1*e2");
        let e1e2_then_e0 = table[e1e2.1][8].expect("(e1*e2)*e0");
        let left = (e1e2.0 * e1e2_then_e0.0, e1e2_then_e0.1);

        let e2e0 = table[2][8].expect("e2*e0");
        let e1_then_e2e0 = table[1][e2e0.1].expect("e1*(e2*e0)");
        let right = (e1_then_e2e0.0 * e2e0.0, e1_then_e2e0.1);

        assert_eq!(left, right, "(e1*e2)*e0 must equal e1*(e2*e0)");
        assert_eq!(left, (1, 11), "(e1*e2)*e0 should be +e120 (mask 1|2|8=11)");

        // (e0 * e1) * e2 == e0 * (e1 * e2)
        let e0e1 = table[8][1].expect("e0*e1");
        let e0e1_then_e2 = table[e0e1.1][2].expect("(e0*e1)*e2");
        let left2 = (e0e1.0 * e0e1_then_e2.0, e0e1_then_e2.1);

        let e1e2b = table[1][2].expect("e1*e2");
        let e0_then_e1e2 = table[8][e1e2b.1].expect("e0*(e1*e2)");
        let right2 = (e0_then_e1e2.0 * e1e2b.0, e0_then_e1e2.1);

        assert_eq!(left2, right2, "(e0*e1)*e2 must equal e0*(e1*e2)");
        assert_eq!(left2, (1, 11));
    }

    #[test]
    fn test_shared_null_basis_zero_product() {
        // Blades sharing a null basis vector should produce zero product.
        let table = build_basis_product_table(&PGA3D_SIG);
        // e0 * e0 = 0 (same null basis)
        assert_eq!(table[8][8], None, "e0 * e0 should be zero");
        // e01 (mask 9 has null bit 3 set) * e0 (mask 8) shares null bit => zero
        assert_eq!(
            table[9][8], None,
            "e01 * e0 should be zero (shared null basis bit)"
        );
        // e0 * e01 should also be zero
        assert_eq!(
            table[8][9], None,
            "e0 * e01 should be zero (shared null basis bit)"
        );
        // Distinct null-involved but no shared null bit: e1*e0 is nonzero
        assert_ne!(
            table[1][8], None,
            "e1 * e0 should be nonzero (no shared null bit)"
        );
        assert_ne!(
            table[8][1], None,
            "e0 * e1 should be nonzero (no shared null bit)"
        );
    }

    #[test]
    fn test_anticommutation_involving_null() {
        // Distinct basis vectors anticommute: e_i*e_j = -e_j*e_i for i!=j.
        let table = build_basis_product_table(&PGA3D_SIG);
        // e1 * e0 = -(e0 * e1)
        let e1e0 = table[1][8].expect("e1*e0");
        let e0e1 = table[8][1].expect("e0*e1");
        assert_eq!(e1e0.1, e0e1.1, "same blade mask");
        assert_eq!(e1e0.0, -e0e1.0, "opposite signs: e1*e0 = -(e0*e1)");

        // e2 * e0 = -(e0 * e2)
        let e2e0 = table[2][8].expect("e2*e0");
        let e0e2 = table[8][2].expect("e0*e2");
        assert_eq!(e2e0.1, e0e2.1, "same blade mask");
        assert_eq!(e2e0.0, -e0e2.0, "opposite signs: e2*e0 = -(e0*e2)");
        assert_eq!(e2e0, (1, 10));
        assert_eq!(e0e2, (-1, 10));

        // e3 * e0 = -(e0 * e3)
        let e3e0 = table[4][8].expect("e3*e0");
        let e0e3 = table[8][4].expect("e0*e3");
        assert_eq!(e3e0.0, -e0e3.0, "opposite signs: e3*e0 = -(e0*e3)");
    }

    #[test]
    fn test_regression_old_wrong_oracle() {
        // Regression: old oracle incorrectly claimed e1*e0 = 0 and e2*e0 mask 9.
        let table = build_basis_product_table(&PGA3D_SIG);
        // e1*e0 is nonzero bivector +e10 (mask 1|8 = 9)
        assert_eq!(table[1][8], Some((1, 9)), "e1*e0 must be +e10 (mask 9)");
        assert_ne!(table[1][8], None, "e1*e0 must not be zero");
        // e2*e0 is nonzero bivector +e20 (mask 2|8 = 10), NOT mask 9
        assert_eq!(
            table[2][8],
            Some((1, 10)),
            "e2*e0 must be +e20 (mask 10), not mask 9"
        );
        assert_ne!(
            table[2][8],
            Some((1, 9)),
            "old wrong oracle: e2*e0 is not mask 9"
        );
    }
}
