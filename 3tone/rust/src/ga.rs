//! Dependency-free Geometric Algebra core for 3Tone.
//!
//! # Conventions
//!
//! The primary algebra is 3D Projective Geometric Algebra, `PGA3D`, with
//! signature `(p, q, r) = (3, 0, 1)` and 16 coefficients stored as `[f32; 16]`.
//! Blade bit `i` (`i = 0..=3`) is the basis vector `e_{i+1}` for positives and
//! `e0` for the null basis vector:
//!
//! - bit 0 -> `e1` (`e1^2 = +1`)
//! - bit 1 -> `e2` (`e2^2 = +1`)
//! - bit 2 -> `e3` (`e3^2 = +1`)
//! - bit 3 -> `e0` (`e0^2 = 0`)
//!
//! A blade mask is the bitwise OR of its basis bits and is ordered
//! canonically by increasing bit index (`e12` is mask 3, `e1e0` is mask 9,
//! `e123` is mask 7, and the pseudoscalar `e1230` is mask 15).
//!
//! The product of two basis blades `A` and `B` is
//!
//! ```text
//! e_A * e_B = sign(A, B) * e_{A xor B}
//! ```
//!
//! where `sign(A, B)` is `(-1)^(number of pairs a in A, b in B with a > b)`
//! multiplied by `g_i` for every basis bit `i` present in both `A` and `B`.
//! `g_i` is `+1` for positive, `-1` for negative, and `0` for null basis
//! vectors. In `PGA3D` any product of two blades sharing the null bit `e0` is
//! therefore zero. The same rule is generated from the signature for the
//! additional fixed-size algebras `Ga10`, `Ga11`, and `Cga3d`.
//!
//! # Motor and point conventions
//!
//! Motors are even versors (`scalar + bivector + pseudoscalar`). `PGA3D`
//! rotations are right-handed. A positive rotation by `theta` around a unit
//! axis `n = (nx, ny, nz)` is the rotor
//!
//! ```text
//! R = cos(theta / 2) + sin(theta / 2) * (-nx*e23 + ny*e13 - nz*e12)
//! ```
//!
//! In this bit scheme the bivector `e13` is the canonical blade mask 5 (that
//! is, `e1*e3`). A translation by `t = (tx, ty, tz)` is the even versor
//!
//! ```text
//! T = 1 + (1/2)*(tx*e1e0 + ty*e2e0 + tz*e3e0)
//! ```
//!
//! Applying a motor `M` to a multivector `x` uses the sandwich
//! `M * x * reverse(M)`. Motor composition `a * b` applies `b` first, then
//! `a`, matching column-vector matrix multiplication. `from_axis_angle(axis,
//! angle, translation)` returns `T * R`, that is, rotation around the origin
//! first and translation second:
//!
//! ```text
//! p' = R * p + translation
//! ```
//!
//! In degenerate `PGA3D` the null vector `e0` is invariant under every even
//! versor sandwich. Consequently, the homogeneous coordinate tuple
//! `(x, y, z, 1)` is represented for sandwich action by the grade-3 point
//! trivector
//!
//! ```text
//! P(x, y, z, w) = w*e123 - x*e230 + y*e130 - z*e120
//! ```
//!
//! and homogeneous dehomogenisation divides the extracted spatial
//! coordinates by `w` (the coefficient of `e123`). The `ADR-011` grade-1
//! homogeneous carrier `x*e1 + y*e2 + z*e3 + w*e0` is also provided as an
//! explicit conversion (`homogeneous_vector_point`) for interop and
//! extraction, but it is a grade-1 plane-space vector and direct sandwich
//! action on it fixes `e0`; use `Motor::apply_point` / `Pga3d::point` for
//! rigid point transforms. Planes are grade-1 vectors
//! `nx*e1 + ny*e2 + nz*e3 + d*e0` with equation `nx*x + ny*y + nz*z + d = 0`
//! and transform correctly by the same sandwich.
//!
//! # Points, directions, and planes
//!
//! These three concepts are intentionally distinct and have explicit names:
//!
//! - **Point**: the grade-3 trivector
//!   `P(x, y, z, w) = w*e123 - x*e230 + y*e130 - z*e120`.
//!   [`Pga3d::point_from_array`] / [`Pga3d::point_to_array`] and the
//!   `Vector3` boundary pair [`Pga3d::point_from_vector3`] /
//!   [`Pga3d::point_to_vector3`] convert affine points to and from the
//!   canonical `w = 1` trivector. [`Motor::apply_point`] moves a point with
//!   both rotation and translation.
//! - **Direction**: a free Euclidean vector. Under a rigid motor it is
//!   represented by an ideal point (`w = 0`), so
//!   [`Motor::transform_direction`] rotates it while ignoring the motor's
//!   translation. A bare spatial grade-1 vector
//!   `x*e1 + y*e2 + z*e3` (see [`Pga3d::direction_from_vector3`]) is a plane
//!   through the origin, not an ideal direction: a direct translation
//!   sandwich on it changes its `e0` offset.
//! - **Plane**: a grade-1 vector `a*e1 + b*e2 + c*e3 + d*e0` for the plane
//!   `a*x + b*y + c*z + d = 0` ([`Pga3d::plane`],
//!   [`Pga3d::plane_from_vector3`]). It transforms by the same sandwich as a
//!   point, and translation updates `d` while preserving `(a, b, c)`. A plane
//!   is therefore not a direction even though both carry a spatial normal
//!   `(a, b, c)`.
//!
//! `Vector3`, `Quaternion`, and `Matrix4` conversions in this module are
//! boundary/compatibility adapters (`ADR-011`, T-043); they always state
//! whether they mean a point, a direction, or a plane.
//!
//! # Error and non-finite policy
//!
//! Public constructors and fallible operations validate inputs and results:
//! `NaN`, `Infinity`, and results outside `f32` range return
//! [`GaError::NonFinite`]. Normalisation of zero or tiny vectors returns
//! [`GaError::DegenerateNorm`] instead of silently returning zero. Zero
//! rotation axes, degenerate quaternions, points with `|w| <= epsilon`, and
//! non-rigid matrices return typed errors. Operations use fixed arrays only
//! and never allocate.

use crate::math::{MathError, Matrix4, Quaternion, Vector3};
use std::fmt;
use std::ops::{Mul, Neg};

/// Default geometric epsilon used for degeneracy checks and point extraction.
pub const EPSILON: f32 = 1e-6;

/// Tolerance used when validating rigid transformation matrices.
const MATRIX_EPSILON: f32 = 1e-4;

/// Relative tolerance for verifying that `M * reverse(M)` is scalar.
const MOTOR_CONFORMANCE_EPSILON: f64 = 1e-4;

/// Typed errors returned by Geometric Algebra operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GaError {
    /// A signature has zero dimension, dimension above 5, or invalid counts.
    InvalidSignature,
    /// A blade mask is outside the algebra's `2^dimension` blades.
    InvalidBlade(usize),
    /// A grade is outside `0..=dimension`.
    InvalidGrade(usize),
    /// An input or result is `NaN`, infinity, or outside `f32` range.
    NonFinite,
    /// Normalisation was requested for a zero or near-zero norm.
    DegenerateNorm,
    /// A rotation axis is zero or near-zero.
    DegenerateAxis,
    /// Point extraction was requested for a homogeneous coordinate `w ~ 0`.
    DegeneratePoint,
    /// A quaternion is zero or near-zero, or its norm is not finite.
    DegenerateQuaternion,
    /// A motor has a zero or degenerate normalising scalar.
    DegenerateMotor,
    /// A multivector is not a valid even motor or does not satisfy the versor
    /// condition.
    InvalidMotor,
    /// `from_bivector` received a multivector with non-grade-2 components.
    NonBivector,
    /// A matrix is not a finite rigid transformation (rotation + translation).
    InvalidMatrix,
    /// An epsilon argument is negative or not finite.
    InvalidEpsilon,
}

impl fmt::Display for GaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSignature => f.write_str("invalid geometric algebra signature"),
            Self::InvalidBlade(mask) => write!(f, "invalid blade mask {mask}"),
            Self::InvalidGrade(grade) => write!(f, "invalid grade {grade}"),
            Self::NonFinite => f.write_str("non-finite geometric algebra value"),
            Self::DegenerateNorm => f.write_str("cannot normalise a degenerate multivector"),
            Self::DegenerateAxis => f.write_str("rotation axis is degenerate"),
            Self::DegeneratePoint => f.write_str("point has homogeneous coordinate near zero"),
            Self::DegenerateQuaternion => f.write_str("quaternion is degenerate"),
            Self::DegenerateMotor => f.write_str("motor is degenerate"),
            Self::InvalidMotor => f.write_str("multivector is not a valid motor"),
            Self::NonBivector => f.write_str("expected a pure bivector"),
            Self::InvalidMatrix => f.write_str("matrix is not a rigid transformation"),
            Self::InvalidEpsilon => f.write_str("epsilon must be finite and non-negative"),
        }
    }
}

impl std::error::Error for GaError {}

fn checked_f32(value: f64) -> Result<f32, GaError> {
    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
        return Err(GaError::NonFinite);
    }
    Ok(value as f32)
}

fn map_math_error(error: MathError) -> GaError {
    match error {
        MathError::NonFinite => GaError::NonFinite,
        MathError::DegenerateQuaternion => GaError::DegenerateQuaternion,
        MathError::DegenerateVector => GaError::DegenerateAxis,
    }
}

const fn popcount(mut value: usize) -> usize {
    let mut count = 0;
    while value != 0 {
        count += value & 1;
        value >>= 1;
    }
    count
}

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

const fn build_sign_table<const N: usize>(
    dimension: usize,
    p: usize,
    q: usize,
    r: usize,
) -> [[i8; N]; N] {
    let mut table = [[0i8; N]; N];
    let mut a = 0;
    while a < N {
        let mut b = 0;
        while b < N {
            table[a][b] = blade_sign_const(dimension, p, q, r, a, b);
            b += 1;
        }
        a += 1;
    }
    table
}

const fn build_reverse_table<const N: usize>() -> [i8; N] {
    let mut table = [1i8; N];
    let mut mask = 0;
    while mask < N {
        let grade = popcount(mask);
        let swaps = grade * (grade.saturating_sub(1)) / 2;
        table[mask] = if swaps % 2 == 0 { 1 } else { -1 };
        mask += 1;
    }
    table
}

const fn build_involute_table<const N: usize>() -> [i8; N] {
    let mut table = [1i8; N];
    let mut mask = 0;
    while mask < N {
        table[mask] = if popcount(mask) % 2 == 0 { 1 } else { -1 };
        mask += 1;
    }
    table
}

const fn build_conjugate_table<const N: usize>() -> [i8; N] {
    let mut table = [1i8; N];
    let mut mask = 0;
    while mask < N {
        let grade = popcount(mask);
        let swaps = grade * (grade + 1) / 2;
        table[mask] = if swaps % 2 == 0 { 1 } else { -1 };
        mask += 1;
    }
    table
}

/// Validated algebra signature `(p, q, r)` with total dimension `1..=5`.
///
/// Basis bits are ordered: first `p` positive (`e_i^2 = +1`), then `q`
/// negative (`e_i^2 = -1`), then `r` null (`e_i^2 = 0`). For `PGA3D`,
/// `(3, 0, 1)` gives bits `0..=2` positive and bit 3 the null basis vector
/// `e0`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Signature {
    p: u8,
    q: u8,
    r: u8,
    dimension: u8,
}

impl Signature {
    /// Construct and validate a signature. The total dimension must be in
    /// `1..=5`; addition is performed in `u16` to avoid overflow.
    pub fn new(p: u8, q: u8, r: u8) -> Result<Self, GaError> {
        let dimension = u16::from(p) + u16::from(q) + u16::from(r);
        if dimension == 0 || dimension > 5 {
            return Err(GaError::InvalidSignature);
        }
        Ok(Self {
            p,
            q,
            r,
            dimension: dimension as u8,
        })
    }

    const fn from_parts(p: u8, q: u8, r: u8, dimension: u8) -> Self {
        Self { p, q, r, dimension }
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

    /// Total algebra dimension.
    #[must_use]
    pub const fn dimension(self) -> u8 {
        self.dimension
    }

    /// Number of basis blades, `2^dimension`.
    #[must_use]
    pub const fn blade_count(self) -> usize {
        1usize << self.dimension
    }

    /// Square of basis vector `bit` (`+1`, `-1`, or `0`).
    pub fn basis_square(&self, bit: usize) -> Result<i8, GaError> {
        if bit >= usize::from(self.dimension) {
            return Err(GaError::InvalidBlade(bit));
        }
        Ok(basis_square_const(
            bit,
            usize::from(self.p),
            usize::from(self.q),
            usize::from(self.r),
        ))
    }

    /// Product rule for two basis blades: returns `(sign, result_mask)`.
    ///
    /// `sign` is `-1`, `0`, or `+1`; `result_mask` is `a ^ b` when `sign` is
    /// nonzero. The sign is computed from basis permutation parity and the
    /// squares of common basis vectors, including the null rule that any
    /// common null basis vector makes the product zero.
    pub fn blade_product(&self, a: usize, b: usize) -> Result<(i8, usize), GaError> {
        let count = self.blade_count();
        if a >= count {
            return Err(GaError::InvalidBlade(a));
        }
        if b >= count {
            return Err(GaError::InvalidBlade(b));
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
}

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

        impl Neg for $name {
            type Output = Self;

            fn neg(self) -> Self::Output {
                $name::neg(&self)
            }
        }

        impl $name {
            /// Algebra signature in bit order: positive, negative, null.
            pub const SIGNATURE: Signature =
                Signature::from_parts($p as u8, $q as u8, $r as u8, $dim as u8);
            /// Algebra dimension.
            pub const DIMENSION: usize = $dim as usize;
            /// Number of coefficients and basis blades.
            pub const COEFFICIENT_COUNT: usize = $n as usize;

            const SIGN_TABLE: [[i8; $n]; $n] =
                build_sign_table::<$n>($dim as usize, $p as usize, $q as usize, $r as usize);
            const REVERSE_SIGNS: [i8; $n] = build_reverse_table::<$n>();
            const INVOLUTE_SIGNS: [i8; $n] = build_involute_table::<$n>();
            const CONJUGATE_SIGNS: [i8; $n] = build_conjugate_table::<$n>();

            /// Zero multivector.
            #[must_use]
            pub const fn zero() -> Self {
                Self { coeffs: [0.0; $n] }
            }

            /// Construct from fixed coefficients, rejecting non-finite values.
            pub fn from_coefficients(coeffs: [f32; $n]) -> Result<Self, GaError> {
                let value = Self { coeffs };
                value.validate()?;
                Ok(value)
            }

            /// Construct a single basis blade with coefficient `+1`.
            pub fn basis_blade(mask: usize) -> Result<Self, GaError> {
                if mask >= $n {
                    return Err(GaError::InvalidBlade(mask));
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
            pub fn coeff(&self, mask: usize) -> Result<f32, GaError> {
                if mask >= $n {
                    return Err(GaError::InvalidBlade(mask));
                }
                Ok(self.coeffs[mask])
            }

            /// Check that every coefficient is finite.
            #[must_use]
            pub fn is_finite(&self) -> bool {
                let mut index = 0;
                while index < $n {
                    if !self.coeffs[index].is_finite() {
                        return false;
                    }
                    index += 1;
                }
                true
            }

            /// Reject non-finite coefficients.
            pub fn validate(&self) -> Result<(), GaError> {
                if self.is_finite() {
                    Ok(())
                } else {
                    Err(GaError::NonFinite)
                }
            }

            fn from_f64_accumulator(acc: &[f64; $n]) -> Result<Self, GaError> {
                let mut coeffs = [0.0f32; $n];
                let mut index = 0;
                while index < $n {
                    coeffs[index] = checked_f32(acc[index])?;
                    index += 1;
                }
                Ok(Self { coeffs })
            }

            /// Scalar (grade-0) part.
            #[must_use]
            pub fn scalar_part(&self) -> f32 {
                self.coeffs[0]
            }

            /// Grade-1 vector part as a multivector (includes `e0` when present).
            #[must_use]
            pub fn vector_part(&self) -> Self {
                let mut coeffs = [0.0f32; $n];
                let mut mask = 0;
                while mask < $n {
                    if popcount(mask) == 1 {
                        coeffs[mask] = self.coeffs[mask];
                    }
                    mask += 1;
                }
                Self { coeffs }
            }

            /// Extract the homogeneous grade-`grade` part.
            pub fn grade(&self, grade: usize) -> Result<Self, GaError> {
                if grade > $dim {
                    return Err(GaError::InvalidGrade(grade));
                }
                let mut coeffs = [0.0f32; $n];
                let mut mask = 0;
                while mask < $n {
                    if popcount(mask) == grade {
                        coeffs[mask] = self.coeffs[mask];
                    }
                    mask += 1;
                }
                Ok(Self { coeffs })
            }

            /// Multivector addition, rejecting overflow/non-finite results.
            pub fn add(&self, rhs: &Self) -> Result<Self, GaError> {
                let mut coeffs = [0.0f32; $n];
                let mut index = 0;
                while index < $n {
                    let sum = f64::from(self.coeffs[index]) + f64::from(rhs.coeffs[index]);
                    coeffs[index] = checked_f32(sum)?;
                    index += 1;
                }
                Ok(Self { coeffs })
            }

            /// Multivector subtraction, rejecting overflow/non-finite results.
            pub fn sub(&self, rhs: &Self) -> Result<Self, GaError> {
                let mut coeffs = [0.0f32; $n];
                let mut index = 0;
                while index < $n {
                    let difference =
                        f64::from(self.coeffs[index]) - f64::from(rhs.coeffs[index]);
                    coeffs[index] = checked_f32(difference)?;
                    index += 1;
                }
                Ok(Self { coeffs })
            }

            /// Multivector negation. Sign changes cannot overflow finite inputs.
            #[must_use]
            pub fn neg(&self) -> Self {
                let mut coeffs = self.coeffs;
                let mut index = 0;
                while index < $n {
                    coeffs[index] = -coeffs[index];
                    index += 1;
                }
                Self { coeffs }
            }

            /// Multiply by a scalar, rejecting non-finite scalar or overflow.
            pub fn scale(&self, factor: f32) -> Result<Self, GaError> {
                if !factor.is_finite() {
                    return Err(GaError::NonFinite);
                }
                let mut coeffs = [0.0f32; $n];
                let mut index = 0;
                while index < $n {
                    let product = f64::from(self.coeffs[index]) * f64::from(factor);
                    coeffs[index] = checked_f32(product)?;
                    index += 1;
                }
                Ok(Self { coeffs })
            }

            /// Geometric product, accumulated in `f64` and checked on output.
            pub fn geometric_product(&self, rhs: &Self) -> Result<Self, GaError> {
                let mut acc = [0.0f64; $n];
                let mut a = 0;
                while a < $n {
                    let ca = f64::from(self.coeffs[a]);
                    if ca != 0.0 {
                        let mut b = 0;
                        while b < $n {
                            let sign = Self::SIGN_TABLE[a][b];
                            if sign != 0 {
                                let cb = f64::from(rhs.coeffs[b]);
                                if cb != 0.0 {
                                    acc[a ^ b] += f64::from(sign) * ca * cb;
                                }
                            }
                            b += 1;
                        }
                    }
                    a += 1;
                }
                Self::from_f64_accumulator(&acc)
            }

            /// Exterior (wedge) product with canonical basis ordering sign.
            pub fn wedge(&self, rhs: &Self) -> Result<Self, GaError> {
                let mut acc = [0.0f64; $n];
                let mut a = 0;
                while a < $n {
                    let ca = f64::from(self.coeffs[a]);
                    if ca != 0.0 {
                        let mut b = 0;
                        while b < $n {
                            if (a & b) == 0 {
                                let sign = Self::SIGN_TABLE[a][b];
                                if sign != 0 {
                                    let cb = f64::from(rhs.coeffs[b]);
                                    if cb != 0.0 {
                                        acc[a ^ b] += f64::from(sign) * ca * cb;
                                    }
                                }
                            }
                            b += 1;
                        }
                    }
                    a += 1;
                }
                Self::from_f64_accumulator(&acc)
            }

            /// Left contraction `a ⌟ b`: grade-`(s - r)` part of `a_r * b_s`
            /// with `r <= s`; zero when `a`'s blades are not a subset of `b`'s.
            pub fn left_contraction(&self, rhs: &Self) -> Result<Self, GaError> {
                let mut acc = [0.0f64; $n];
                let mut a = 0;
                while a < $n {
                    let ca = f64::from(self.coeffs[a]);
                    let grade_a = popcount(a);
                    if ca != 0.0 {
                        let mut b = 0;
                        while b < $n {
                            if (a & b) == a && grade_a <= popcount(b) {
                                let sign = Self::SIGN_TABLE[a][b];
                                if sign != 0 {
                                    let cb = f64::from(rhs.coeffs[b]);
                                    if cb != 0.0 {
                                        acc[a ^ b] += f64::from(sign) * ca * cb;
                                    }
                                }
                            }
                            b += 1;
                        }
                    }
                    a += 1;
                }
                Self::from_f64_accumulator(&acc)
            }

            /// Grade reversal: blade of grade `k` is multiplied by
            /// `(-1)^(k*(k-1)/2)`.
            #[must_use]
            pub fn reverse(&self) -> Self {
                let mut coeffs = [0.0f32; $n];
                let mut index = 0;
                while index < $n {
                    coeffs[index] = self.coeffs[index] * f32::from(Self::REVERSE_SIGNS[index]);
                    index += 1;
                }
                Self { coeffs }
            }

            /// Grade involution (main automorphism): grade `k` gets `(-1)^k`.
            #[must_use]
            pub fn involute(&self) -> Self {
                let mut coeffs = [0.0f32; $n];
                let mut index = 0;
                while index < $n {
                    coeffs[index] = self.coeffs[index] * f32::from(Self::INVOLUTE_SIGNS[index]);
                    index += 1;
                }
                Self { coeffs }
            }

            /// Clifford conjugation (`involute(reverse(x))`): grade `k` gets
            /// `(-1)^(k*(k+1)/2)`.
            #[must_use]
            pub fn conjugate(&self) -> Self {
                let mut coeffs = [0.0f32; $n];
                let mut index = 0;
                while index < $n {
                    coeffs[index] = self.coeffs[index] * f32::from(Self::CONJUGATE_SIGNS[index]);
                    index += 1;
                }
                Self { coeffs }
            }

            /// Squared Euclidean coefficient norm, accumulated in `f64`.
            #[must_use]
            pub fn norm_squared(&self) -> f64 {
                let mut sum = 0.0f64;
                let mut index = 0;
                while index < $n {
                    let value = f64::from(self.coeffs[index]);
                    sum += value * value;
                    index += 1;
                }
                sum
            }

            /// Euclidean coefficient norm, rejected if it exceeds `f32` range.
            pub fn norm(&self) -> Result<f32, GaError> {
                checked_f32(self.norm_squared().sqrt())
            }

            /// Divide by the Euclidean coefficient norm.
            ///
            /// Returns [`GaError::DegenerateNorm`] when the norm is not finite
            /// or is `<= EPSILON`; zero is never returned silently.
            pub fn normalize(&self) -> Result<Self, GaError> {
                let norm = self.norm_squared().sqrt();
                if !norm.is_finite() || norm <= f64::from(EPSILON) {
                    return Err(GaError::DegenerateNorm);
                }
                let inverse = 1.0 / norm;
                let mut acc = [0.0f64; $n];
                let mut index = 0;
                while index < $n {
                    acc[index] = f64::from(self.coeffs[index]) * inverse;
                    index += 1;
                }
                Self::from_f64_accumulator(&acc)
            }

            /// Component-wise approximate equality within `tolerance`.
            ///
            /// Returns `false` for negative or non-finite tolerance.
            #[must_use]
            pub fn approx_eq(&self, rhs: &Self, tolerance: f32) -> bool {
                if !tolerance.is_finite() || tolerance < 0.0 {
                    return false;
                }
                let tolerance = f64::from(tolerance);
                let mut index = 0;
                while index < $n {
                    let difference = f64::from(self.coeffs[index]) - f64::from(rhs.coeffs[index]);
                    if difference.abs() > tolerance {
                        return false;
                    }
                    index += 1;
                }
                true
            }
        }
    };
}

define_algebra!(
    /// 3D Projective Geometric Algebra, signature `(3, 0, 1)`, 16 coefficients.
    Pga3d,
    3,
    0,
    1,
    4,
    16
);
define_algebra!(
    /// 1D geometric algebra `Ga10`, signature `(1, 0, 0)`, 2 coefficients.
    Ga10,
    1,
    0,
    0,
    1,
    2
);
define_algebra!(
    /// 2D split algebra `Ga11`, signature `(1, 1, 0)`, 4 coefficients.
    Ga11,
    1,
    1,
    0,
    2,
    4
);
define_algebra!(
    /// 5D conformal geometric algebra `CGA3D`, signature `(4, 1, 0)`, 32
    /// coefficients. Basis bits 0..=3 are positive and bit 4 is negative.
    Cga3d,
    4,
    1,
    0,
    5,
    32
);

impl Pga3d {
    /// Canonical homogeneous point trivector
    /// `e123 - x*e230 + y*e130 - z*e120` (homogeneous weight `w = 1`).
    ///
    /// This is the grade-3 representation transformed by the motor sandwich
    /// `M * P * reverse(M)`.
    pub fn point(x: f32, y: f32, z: f32) -> Result<Self, GaError> {
        Self::point_homogeneous(x, y, z, 1.0)
    }

    /// Homogeneous point trivector
    /// `w*e123 - x*e230 + y*e130 - z*e120`.
    pub fn point_homogeneous(x: f32, y: f32, z: f32, w: f32) -> Result<Self, GaError> {
        let mut coeffs = [0.0f32; 16];
        coeffs[7] = w;
        coeffs[14] = -x;
        coeffs[13] = y;
        coeffs[11] = -z;
        Self::from_coefficients(coeffs)
    }

    /// Convert an affine `[x, y, z]` point into the canonical point trivector
    /// (`w = 1`).
    ///
    /// Boundary/compatibility helper (`ADR-011`, T-043). Non-finite inputs
    /// return [`GaError::NonFinite`]. This represents a point, not a direction
    /// or a plane; use [`Motor::transform_direction`] for free directions.
    pub fn point_from_array(point: [f32; 3]) -> Result<Self, GaError> {
        Self::point(point[0], point[1], point[2])
    }

    /// Extract affine `[x, y, z]` point coordinates from a homogeneous point
    /// trivector by dehomogenising with the `e123` coefficient.
    ///
    /// Equivalent to [`Self::extract_point`]; boundary/compatibility helper
    /// (`ADR-011`, T-043).
    pub fn point_to_array(&self, epsilon: f32) -> Result<[f32; 3], GaError> {
        self.extract_point(epsilon)
    }

    /// Extract affine point coordinates from a homogeneous point trivector.
    ///
    /// Uses `w = coeff(e123)`, `x = -coeff(e230)/w`,
    /// `y = coeff(e130)/w`, `z = -coeff(e120)/w`. Returns
    /// [`GaError::DegeneratePoint`] when `|w| <= epsilon` and
    /// [`GaError::InvalidEpsilon`] for negative/non-finite epsilon.
    pub fn extract_point(&self, epsilon: f32) -> Result<[f32; 3], GaError> {
        validate_epsilon(epsilon)?;
        let w = f64::from(self.coeffs[7]);
        let numerator = [
            -f64::from(self.coeffs[14]),
            f64::from(self.coeffs[13]),
            -f64::from(self.coeffs[11]),
        ];
        divide_homogeneous(numerator, w, f64::from(epsilon))
    }

    /// `ADR-011` homogeneous grade-1 carrier
    /// `x*e1 + y*e2 + z*e3 + w*e0`.
    ///
    /// In degenerate `PGA3D` this grade-1 vector lives in plane space;
    /// direct sandwich action fixes `e0` and does not perform a translation.
    /// Use [`Self::point`] with [`Motor::apply_multivector`] or
    /// [`Motor::apply_point`] for rigid point transforms.
    pub fn homogeneous_vector_point(x: f32, y: f32, z: f32, w: f32) -> Result<Self, GaError> {
        let mut coeffs = [0.0f32; 16];
        coeffs[1] = x;
        coeffs[2] = y;
        coeffs[4] = z;
        coeffs[8] = w;
        Self::from_coefficients(coeffs)
    }

    /// Extract affine coordinates from the `ADR-011` grade-1 homogeneous
    /// carrier, dividing `(x, y, z)` by the `e0` coefficient `w`.
    ///
    /// Returns [`GaError::DegeneratePoint`] when `|w| <= epsilon`.
    pub fn extract_homogeneous_vector_point(&self, epsilon: f32) -> Result<[f32; 3], GaError> {
        validate_epsilon(epsilon)?;
        let w = f64::from(self.coeffs[8]);
        let numerator = [
            f64::from(self.coeffs[1]),
            f64::from(self.coeffs[2]),
            f64::from(self.coeffs[4]),
        ];
        divide_homogeneous(numerator, w, f64::from(epsilon))
    }

    /// Spatial direction/plane vector `x*e1 + y*e2 + z*e3`.
    ///
    /// Grade-1 spatial vectors rotate correctly by motor sandwich; under a
    /// translation they acquire an `e0` offset, matching their plane-normal
    /// interpretation in plane-based `PGA3D`.
    pub fn vector(x: f32, y: f32, z: f32) -> Result<Self, GaError> {
        let mut coeffs = [0.0f32; 16];
        coeffs[1] = x;
        coeffs[2] = y;
        coeffs[4] = z;
        Self::from_coefficients(coeffs)
    }

    /// Extract spatial grade-1 components `[e1, e2, e3]` of a vector.
    pub fn extract_vector(&self) -> Result<[f32; 3], GaError> {
        Ok([self.coeffs[1], self.coeffs[2], self.coeffs[4]])
    }

    /// Plane vector `a*e1 + b*e2 + c*e3 + d*e0` representing the plane
    /// `a*x + b*y + c*z + d = 0`.
    pub fn plane(a: f32, b: f32, c: f32, d: f32) -> Result<Self, GaError> {
        let mut coeffs = [0.0f32; 16];
        coeffs[1] = a;
        coeffs[2] = b;
        coeffs[4] = c;
        coeffs[8] = d;
        Self::from_coefficients(coeffs)
    }

    /// Extract plane coefficients `[a, b, c, d]` from a grade-1 plane vector.
    pub fn extract_plane(&self) -> Result<[f32; 4], GaError> {
        Ok([
            self.coeffs[1],
            self.coeffs[2],
            self.coeffs[4],
            self.coeffs[8],
        ])
    }

    /// Convert a `math::Vector3` affine point into the canonical point
    /// trivector (`w = 1`).
    ///
    /// Boundary/compatibility conversion (`ADR-011`, T-043). This is a point;
    /// directions and planes have separate explicit conversions
    /// ([`Self::direction_from_vector3`], [`Self::plane_from_vector3`]).
    pub fn point_from_vector3(point: Vector3) -> Result<Self, GaError> {
        Self::point_from_array([point.x, point.y, point.z])
    }

    /// Extract an affine point trivector as `math::Vector3`.
    ///
    /// Boundary/compatibility conversion (`ADR-011`, T-043).
    pub fn point_to_vector3(&self, epsilon: f32) -> Result<Vector3, GaError> {
        let [x, y, z] = self.extract_point(epsilon)?;
        Ok(Vector3 { x, y, z })
    }

    /// Convert a Euclidean direction or normal `Vector3` into the spatial
    /// grade-1 vector `x*e1 + y*e2 + z*e3`.
    ///
    /// Boundary/compatibility conversion (`ADR-011`, T-043). The result is a
    /// plane through the origin (normal `(x, y, z)`, offset `0`), not a point
    /// and not an ideal-point direction carrier: a direct translation sandwich
    /// adds an `e0` offset. For the rigid action on a free direction use
    /// [`Motor::transform_direction`].
    pub fn direction_from_vector3(direction: Vector3) -> Result<Self, GaError> {
        Self::vector(direction.x, direction.y, direction.z)
    }

    /// Extract the spatial `(e1, e2, e3)` components of a grade-1 multivector
    /// as `math::Vector3`.
    ///
    /// Boundary/compatibility conversion (`ADR-011`, T-043). For a plane this
    /// returns only the normal `(a, b, c)` and discards the offset `d`; use
    /// [`Self::plane_to_vector3`] or [`Self::extract_plane`] to retain it.
    pub fn direction_to_vector3(&self) -> Result<Vector3, GaError> {
        let [x, y, z] = self.extract_vector()?;
        Ok(Vector3 { x, y, z })
    }

    /// Convert a `math::Vector3` plane normal and offset `d` into the grade-1
    /// plane vector `a*e1 + b*e2 + c*e3 + d*e0` for
    /// `a*x + b*y + c*z + d = 0`.
    ///
    /// Boundary/compatibility conversion (`ADR-011`, T-043).
    pub fn plane_from_vector3(normal: Vector3, offset: f32) -> Result<Self, GaError> {
        Self::plane(normal.x, normal.y, normal.z, offset)
    }

    /// Extract a grade-1 plane as `(normal, offset)` where `normal` is
    /// `(a, b, c)` and `offset` is `d` in `a*x + b*y + c*z + d = 0`.
    ///
    /// Boundary/compatibility conversion (`ADR-011`, T-043).
    pub fn plane_to_vector3(&self) -> Result<(Vector3, f32), GaError> {
        let [a, b, c, d] = self.extract_plane()?;
        Ok((Vector3 { x: a, y: b, z: c }, d))
    }
}

fn validate_epsilon(epsilon: f32) -> Result<(), GaError> {
    if !epsilon.is_finite() || epsilon < 0.0 {
        return Err(GaError::InvalidEpsilon);
    }
    Ok(())
}

fn divide_homogeneous(numerator: [f64; 3], w: f64, epsilon: f64) -> Result<[f32; 3], GaError> {
    if !w.is_finite() || numerator.iter().any(|value| !value.is_finite()) {
        return Err(GaError::NonFinite);
    }
    if w.abs() <= epsilon {
        return Err(GaError::DegeneratePoint);
    }
    Ok([
        checked_f32(numerator[0] / w)?,
        checked_f32(numerator[1] / w)?,
        checked_f32(numerator[2] / w)?,
    ])
}

fn is_even_multivector(multivector: &Pga3d) -> bool {
    let mut mask = 0;
    while mask < 16 {
        if popcount(mask) % 2 == 1 && multivector.coeffs[mask] != 0.0 {
            return false;
        }
        mask += 1;
    }
    true
}

/// Rigid Euclidean transformation represented as a unit even `PGA3D` versor.
///
/// Composition is multiplication: `a * b` applies `b` first, then `a`.
/// `from_axis_angle(axis, angle, translation)` applies rotation around the
/// origin first, then translation: `p' = R * p + translation`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Motor {
    mv: Pga3d,
}

impl Motor {
    /// Identity motor (no rotation, no translation).
    #[must_use]
    pub fn identity() -> Self {
        let mut coeffs = [0.0f32; 16];
        coeffs[0] = 1.0;
        Self {
            mv: Pga3d { coeffs },
        }
    }

    /// Borrow the underlying multivector.
    #[must_use]
    pub const fn multivector(&self) -> &Pga3d {
        &self.mv
    }

    /// Borrow the underlying fixed coefficient array.
    #[must_use]
    pub const fn coefficients(&self) -> &[f32; 16] {
        self.mv.coefficients()
    }

    fn from_unit_even(mv: Pga3d) -> Result<Self, GaError> {
        mv.validate()?;
        if !is_even_multivector(&mv) {
            return Err(GaError::InvalidMotor);
        }
        Ok(Self { mv })
    }

    /// Construct a unit motor from an even multivector, normalising it.
    ///
    /// Rejects non-finite values, odd-grade components, multivectors whose
    /// `M * reverse(M)` is not scalar, and degenerate motors.
    pub fn from_multivector(mv: Pga3d) -> Result<Self, GaError> {
        mv.validate()?;
        if !is_even_multivector(&mv) {
            return Err(GaError::InvalidMotor);
        }
        Self { mv }.normalize()
    }

    /// Normalise a motor so that `M * reverse(M) = 1` in exact arithmetic.
    ///
    /// The scale is `1 / sqrt(scalar_part(M * reverse(M)))`. Non-scalar parts
    /// of `M * reverse(M)` must be zero within a relative tolerance; otherwise
    /// [`GaError::InvalidMotor`] is returned.
    pub fn normalize(&self) -> Result<Self, GaError> {
        let reverse = self.mv.reverse();
        let product = self.mv.geometric_product(&reverse)?;
        let scalar = product.coeffs[0];
        let tolerance = MOTOR_CONFORMANCE_EPSILON * self.mv.norm_squared().max(1.0);
        let mut mask = 1;
        while mask < 16 {
            if f64::from(product.coeffs[mask].abs()) > tolerance {
                return Err(GaError::InvalidMotor);
            }
            mask += 1;
        }
        if !scalar.is_finite() || f64::from(scalar) <= f64::from(EPSILON) {
            return Err(GaError::DegenerateMotor);
        }
        let inverse = 1.0 / f64::from(scalar).sqrt();
        let mut acc = [0.0f64; 16];
        let mut index = 0;
        while index < 16 {
            acc[index] = f64::from(self.mv.coeffs[index]) * inverse;
            index += 1;
        }
        let normalized = Pga3d::from_f64_accumulator(&acc)?;
        Self::from_unit_even(normalized)
    }

    /// Exponential of a bivector: `exp(B) = 1 + B + B^2/2! + ...`.
    ///
    /// The input must contain only grade-2 components (spatial bivectors
    /// `e12`, `e13`, `e23` and ideal bivectors `e1e0`, `e2e0`, `e3e0`).
    /// Pure rotation and pure translation bivectors produce the corresponding
    /// unit rotor/translation versors. Mixed bivectors use the exact closed
    /// form for `B^2 = -|S|^2 + c*e1230`, where `e1230` is nilpotent, and the
    /// result is normalised.
    pub fn from_bivector(bivector: Pga3d) -> Result<Self, GaError> {
        bivector.validate()?;
        let mut mask = 0;
        while mask < 16 {
            if popcount(mask) != 2 && bivector.coeffs[mask] != 0.0 {
                return Err(GaError::NonBivector);
            }
            mask += 1;
        }
        let s12 = f64::from(bivector.coeffs[3]);
        let s13 = f64::from(bivector.coeffs[5]);
        let s23 = f64::from(bivector.coeffs[6]);
        let n1 = f64::from(bivector.coeffs[9]);
        let n2 = f64::from(bivector.coeffs[10]);
        let n3 = f64::from(bivector.coeffs[12]);
        let r2 = s12 * s12 + s13 * s13 + s23 * s23;
        let r = r2.sqrt();
        let c = 2.0 * (s12 * n3 - s13 * n2 + s23 * n1);
        let (c0, d0, c1, d1) = if r < 1.0e-4 {
            let r4 = r2 * r2;
            (
                1.0 - 0.5 * r2 + r4 / 24.0,
                1.0 - r2 / 6.0 + r4 / 120.0,
                0.5 - r2 / 12.0 + r4 / 240.0,
                1.0 / 6.0 - r2 / 60.0 + r4 / 1680.0,
            )
        } else {
            let sin_r = r.sin();
            let cos_r = r.cos();
            (
                cos_r,
                sin_r / r,
                sin_r / (2.0 * r),
                (sin_r - r * cos_r) / (2.0 * r * r * r),
            )
        };
        let mut c_coeffs = [0.0f32; 16];
        c_coeffs[0] = checked_f32(c0)?;
        c_coeffs[15] = checked_f32(c * c1)?;
        let mut d_coeffs = [0.0f32; 16];
        d_coeffs[0] = checked_f32(d0)?;
        d_coeffs[15] = checked_f32(c * d1)?;
        let c_part = Pga3d::from_coefficients(c_coeffs)?;
        let d_part = Pga3d::from_coefficients(d_coeffs)?;
        let scaled = d_part.geometric_product(&bivector)?;
        let result = c_part.add(&scaled)?;
        Self::from_unit_even(result)?.normalize()
    }

    /// Translation by `(dx, dy, dz)`.
    pub fn translation(dx: f32, dy: f32, dz: f32) -> Result<Self, GaError> {
        if !dx.is_finite() || !dy.is_finite() || !dz.is_finite() {
            return Err(GaError::NonFinite);
        }
        let mut coeffs = [0.0f32; 16];
        coeffs[0] = 1.0;
        coeffs[9] = 0.5 * dx;
        coeffs[10] = 0.5 * dy;
        coeffs[12] = 0.5 * dz;
        let mv = Pga3d::from_coefficients(coeffs)?;
        Self::from_unit_even(mv)
    }

    /// Right-handed rotation by `angle` radians around `axis`.
    ///
    /// The axis is normalised internally. A zero or near-zero axis
    /// (`length <= EPSILON`) returns [`GaError::DegenerateAxis`]; non-finite
    /// inputs return [`GaError::NonFinite`].
    pub fn rotation(axis: [f32; 3], angle: f32) -> Result<Self, GaError> {
        if !angle.is_finite() || axis.iter().any(|value| !value.is_finite()) {
            return Err(GaError::NonFinite);
        }
        let length_squared = f64::from(axis[0]) * f64::from(axis[0])
            + f64::from(axis[1]) * f64::from(axis[1])
            + f64::from(axis[2]) * f64::from(axis[2]);
        let length = length_squared.sqrt();
        if !length.is_finite() || length <= f64::from(EPSILON) {
            return Err(GaError::DegenerateAxis);
        }
        let nx = f64::from(axis[0]) / length;
        let ny = f64::from(axis[1]) / length;
        let nz = f64::from(axis[2]) / length;
        let half = f64::from(angle) * 0.5;
        let (sin_half, cos_half) = half.sin_cos();
        let mut coeffs = [0.0f32; 16];
        coeffs[0] = checked_f32(cos_half)?;
        coeffs[6] = checked_f32(-sin_half * nx)?;
        coeffs[5] = checked_f32(sin_half * ny)?;
        coeffs[3] = checked_f32(-sin_half * nz)?;
        let mv = Pga3d::from_coefficients(coeffs)?;
        Self::from_unit_even(mv)?.normalize()
    }

    /// Rotation followed by translation: `p' = R(axis, angle) * p + translation`.
    ///
    /// Returns `translation * rotation` in motor multiplication order (the
    /// rotation acts on points first, then the translation is applied).
    pub fn from_axis_angle(
        axis: [f32; 3],
        angle: f32,
        translation: [f32; 3],
    ) -> Result<Self, GaError> {
        if translation.iter().any(|value| !value.is_finite()) {
            return Err(GaError::NonFinite);
        }
        let rotation = Self::rotation(axis, angle)?;
        let translation = Self::translation(translation[0], translation[1], translation[2])?;
        translation.compose(&rotation)
    }

    /// Reverse of the motor multivector.
    #[must_use]
    pub fn reverse(&self) -> Self {
        Self {
            mv: self.mv.reverse(),
        }
    }

    /// Inverse versor: `reverse(M) / scalar_part(M * reverse(M))`.
    ///
    /// For a unit motor this equals `reverse(M)`; scaled valid motors are
    /// inverted as well. Degenerate or invalid motors return errors.
    pub fn inverse(&self) -> Result<Self, GaError> {
        let reverse = self.reverse();
        let product = self.mv.geometric_product(&reverse.mv)?;
        let scalar = f64::from(product.coeffs[0]);
        let tolerance = MOTOR_CONFORMANCE_EPSILON * self.mv.norm_squared().max(1.0);
        let mut mask = 1;
        while mask < 16 {
            if f64::from(product.coeffs[mask].abs()) > tolerance {
                return Err(GaError::InvalidMotor);
            }
            mask += 1;
        }
        if !scalar.is_finite() || scalar.abs() <= f64::from(EPSILON) {
            return Err(GaError::DegenerateMotor);
        }
        let inverse = 1.0 / scalar;
        let mut acc = [0.0f64; 16];
        let mut index = 0;
        while index < 16 {
            acc[index] = f64::from(reverse.mv.coeffs[index]) * inverse;
            index += 1;
        }
        let mv = Pga3d::from_f64_accumulator(&acc)?;
        Self::from_unit_even(mv)
    }

    /// Compose two motors (`self` after `rhs`): `self * rhs`.
    ///
    /// The result is normalised to preserve unit-motor invariants.
    pub fn compose(&self, rhs: &Self) -> Result<Self, GaError> {
        let mv = self.mv.geometric_product(&rhs.mv)?;
        let result = Self::from_unit_even(mv)?;
        result.normalize()
    }

    /// Sandwich action `M * value * reverse(M)` on an arbitrary multivector.
    pub fn apply_multivector(&self, value: &Pga3d) -> Result<Pga3d, GaError> {
        self.mv.validate()?;
        value.validate()?;
        let reverse = self.mv.reverse();
        let first = self.mv.geometric_product(value)?;
        let result = first.geometric_product(&reverse)?;
        result.validate()?;
        Ok(result)
    }

    /// Apply the motor to an affine point `[x, y, z]` via the sandwich on the
    /// canonical point trivector, then dehomogenise.
    pub fn apply_point(&self, point: [f32; 3]) -> Result<[f32; 3], GaError> {
        if point.iter().any(|value| !value.is_finite()) {
            return Err(GaError::NonFinite);
        }
        let homogeneous = Pga3d::point(point[0], point[1], point[2])?;
        let transformed = self.apply_multivector(&homogeneous)?;
        transformed.extract_point(EPSILON)
    }

    /// Transform a Euclidean direction `[x, y, z]` via the ideal point
    /// `point_homogeneous(x, y, z, 0)`.
    ///
    /// The motor's translation does not affect the result; its rotational part
    /// rotates the direction while preserving its length. This is deliberately
    /// distinct from [`Self::apply_point`] (which moves an affine point by both
    /// rotation and translation) and from applying the sandwich to a grade-1
    /// [`Pga3d::plane`] / [`Pga3d::vector`] (which moves a plane and changes
    /// its `e0` offset under translation).
    ///
    /// Boundary/compatibility helper (`ADR-011`, T-043). Non-finite inputs
    /// return [`GaError::NonFinite`].
    pub fn transform_direction(&self, direction: [f32; 3]) -> Result<[f32; 3], GaError> {
        if direction.iter().any(|value| !value.is_finite()) {
            return Err(GaError::NonFinite);
        }
        let ideal = Pga3d::point_homogeneous(direction[0], direction[1], direction[2], 0.0)?;
        let transformed = self.apply_multivector(&ideal)?;
        let coeffs = transformed.coefficients();
        // For an ideal point (w = 0) the homogeneous weight is zero and the
        // spatial direction is carried by the same trivector numerators used
        // by `extract_point`, without dividing by w:
        // P = -x*e230 + y*e130 - z*e120.
        Ok([
            checked_f32(-f64::from(coeffs[14]))?,
            checked_f32(f64::from(coeffs[13]))?,
            checked_f32(-f64::from(coeffs[11]))?,
        ])
    }

    /// Approximate equality of motor multivectors component-wise.
    #[must_use]
    pub fn approx_eq(&self, rhs: &Self, tolerance: f32) -> bool {
        self.mv.approx_eq(&rhs.mv, tolerance)
    }

    /// Build a pure rotation motor from a `math::Quaternion` (`x, y, z, w`).
    ///
    /// The quaternion is normalised; zero, near-zero, or non-finite
    /// quaternions return errors.
    pub fn from_quaternion(quaternion: Quaternion) -> Result<Self, GaError> {
        let components = [quaternion.x, quaternion.y, quaternion.z, quaternion.w];
        if components.iter().any(|value| !value.is_finite()) {
            return Err(GaError::NonFinite);
        }
        let length_squared = f64::from(quaternion.x) * f64::from(quaternion.x)
            + f64::from(quaternion.y) * f64::from(quaternion.y)
            + f64::from(quaternion.z) * f64::from(quaternion.z)
            + f64::from(quaternion.w) * f64::from(quaternion.w);
        let length = length_squared.sqrt();
        if !length.is_finite() || length <= f64::from(EPSILON) {
            return Err(GaError::DegenerateQuaternion);
        }
        let x = f64::from(quaternion.x) / length;
        let y = f64::from(quaternion.y) / length;
        let z = f64::from(quaternion.z) / length;
        let w = f64::from(quaternion.w) / length;
        let mut coeffs = [0.0f32; 16];
        coeffs[0] = checked_f32(w)?;
        coeffs[6] = checked_f32(-x)?;
        coeffs[5] = checked_f32(y)?;
        coeffs[3] = checked_f32(-z)?;
        let mv = Pga3d::from_coefficients(coeffs)?;
        Self::from_unit_even(mv)?.normalize()
    }

    /// Extract the rotational part of the motor as `math::Quaternion`
    /// (`x, y, z, w`), aligned with right-handed `PGA3D` rotations.
    ///
    /// Translation is ignored; a pure translation yields the identity
    /// quaternion.
    pub fn to_quaternion(&self) -> Result<Quaternion, GaError> {
        let w = f64::from(self.mv.coeffs[0]);
        let b12 = f64::from(self.mv.coeffs[3]);
        let b13 = f64::from(self.mv.coeffs[5]);
        let b23 = f64::from(self.mv.coeffs[6]);
        let length_squared = w * w + b12 * b12 + b13 * b13 + b23 * b23;
        let length = length_squared.sqrt();
        if !length.is_finite() || length <= f64::from(EPSILON) {
            return Err(GaError::DegenerateQuaternion);
        }
        let inverse = 1.0 / length;
        Ok(Quaternion {
            x: checked_f32(-b23 * inverse)?,
            y: checked_f32(b13 * inverse)?,
            z: checked_f32(-b12 * inverse)?,
            w: checked_f32(w * inverse)?,
        })
    }

    /// Build a motor from a column-major `[f32; 16]` rigid matrix, using the
    /// same layout as `math::Matrix4` (`m[col * 4 + row]`).
    ///
    /// Validates finite entries, bottom row `[0, 0, 0, 1]`, orthonormal
    /// right-handed rotation columns, and determinant `+1`. Rejects scaling,
    /// shear, reflection, degenerate, and non-finite matrices with
    /// [`GaError::InvalidMatrix`] or [`GaError::NonFinite`].
    pub fn from_matrix(matrix: [f32; 16]) -> Result<Self, GaError> {
        validate_rigid_matrix(&matrix)?;
        let m00 = f64::from(matrix[0]);
        let m10 = f64::from(matrix[1]);
        let m20 = f64::from(matrix[2]);
        let m01 = f64::from(matrix[4]);
        let m11 = f64::from(matrix[5]);
        let m21 = f64::from(matrix[6]);
        let m02 = f64::from(matrix[8]);
        let m12 = f64::from(matrix[9]);
        let m22 = f64::from(matrix[10]);
        let trace = m00 + m11 + m22;
        let (qx, qy, qz, qw) = if trace > 0.0 {
            let s = (trace + 1.0).sqrt() * 2.0;
            ((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
        } else if m00 > m11 && m00 > m22 {
            let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
            (0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
        } else if m11 > m22 {
            let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
            ((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
        } else {
            let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
            ((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
        };
        let quaternion = Quaternion {
            x: checked_f32(qx)?,
            y: checked_f32(qy)?,
            z: checked_f32(qz)?,
            w: checked_f32(qw)?,
        };
        let rotation = Self::from_quaternion(quaternion)?;
        let translation = Self::translation(matrix[12], matrix[13], matrix[14])?;
        translation.compose(&rotation)
    }

    /// Convert the motor to a column-major `[f32; 16]` rigid matrix compatible
    /// with `math::Matrix4` (`translation * rotation` for column vectors).
    pub fn to_matrix(&self) -> Result<[f32; 16], GaError> {
        let rotation = self.to_quaternion()?;
        let mut matrix = Matrix4::from_quaternion(rotation)
            .map_err(map_math_error)?
            .0;
        let translation = self.apply_point([0.0, 0.0, 0.0])?;
        matrix[12] = translation[0];
        matrix[13] = translation[1];
        matrix[14] = translation[2];
        for value in matrix {
            if !value.is_finite() {
                return Err(GaError::NonFinite);
            }
        }
        Ok(matrix)
    }

    /// Interpolate between two motors at parameter `t`.
    ///
    /// Pure rotations use shortest-arc quaternion (rotor) slerp. For motors
    /// with translation, the rotation is interpolated by the same shortest-arc
    /// rotor slerp and the world-space translation vector `t = M(0)` is
    /// linearly interpolated; the result is reconstructed as
    /// `translation(t) * rotation(q)`. This keeps every result a rigid unit
    /// motor and gives exact endpoints at `t = 0` and `t = 1`. Non-finite `t`
    /// returns [`GaError::NonFinite`].
    pub fn slerp(&self, other: &Self, t: f32) -> Result<Self, GaError> {
        if !t.is_finite() {
            return Err(GaError::NonFinite);
        }
        if !self.mv.is_finite() || !other.mv.is_finite() {
            return Err(GaError::NonFinite);
        }
        let start_rotation = self.to_quaternion()?;
        let end_rotation = other.to_quaternion()?;
        let rotation = start_rotation
            .slerp(end_rotation, t)
            .map_err(map_math_error)?;
        let start_translation = self.apply_point([0.0, 0.0, 0.0])?;
        let end_translation = other.apply_point([0.0, 0.0, 0.0])?;
        let t64 = f64::from(t);
        let mut translation = [0.0f32; 3];
        let mut axis = 0;
        while axis < 3 {
            let value = f64::from(start_translation[axis]) * (1.0 - t64)
                + f64::from(end_translation[axis]) * t64;
            translation[axis] = checked_f32(value)?;
            axis += 1;
        }
        let rotation_motor = Self::from_quaternion(rotation)?;
        let translation_motor = Self::translation(translation[0], translation[1], translation[2])?;
        translation_motor.compose(&rotation_motor)
    }
}

impl Mul for Motor {
    type Output = Result<Self, GaError>;

    fn mul(self, rhs: Self) -> Self::Output {
        self.compose(&rhs)
    }
}

fn validate_rigid_matrix(matrix: &[f32; 16]) -> Result<(), GaError> {
    for &value in matrix {
        if !value.is_finite() {
            return Err(GaError::NonFinite);
        }
    }
    let tolerance = f64::from(MATRIX_EPSILON);
    if f64::from(matrix[3]).abs() > tolerance
        || f64::from(matrix[7]).abs() > tolerance
        || f64::from(matrix[11]).abs() > tolerance
        || (f64::from(matrix[15]) - 1.0).abs() > tolerance
    {
        return Err(GaError::InvalidMatrix);
    }
    let c0 = [
        f64::from(matrix[0]),
        f64::from(matrix[1]),
        f64::from(matrix[2]),
    ];
    let c1 = [
        f64::from(matrix[4]),
        f64::from(matrix[5]),
        f64::from(matrix[6]),
    ];
    let c2 = [
        f64::from(matrix[8]),
        f64::from(matrix[9]),
        f64::from(matrix[10]),
    ];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    if (dot(c0, c0) - 1.0).abs() > tolerance
        || (dot(c1, c1) - 1.0).abs() > tolerance
        || (dot(c2, c2) - 1.0).abs() > tolerance
        || dot(c0, c1).abs() > tolerance
        || dot(c0, c2).abs() > tolerance
        || dot(c1, c2).abs() > tolerance
    {
        return Err(GaError::InvalidMatrix);
    }
    let determinant = c0[0] * (c1[1] * c2[2] - c1[2] * c2[1])
        - c0[1] * (c1[0] * c2[2] - c1[2] * c2[0])
        + c0[2] * (c1[0] * c2[1] - c1[1] * c2[0]);
    if !determinant.is_finite() || determinant <= 0.0 || (determinant - 1.0).abs() > tolerance {
        return Err(GaError::InvalidMatrix);
    }
    Ok(())
}

/// Free-function form of [`Motor::apply_point`].
pub fn apply_motor_to_point(motor: &Motor, point: [f32; 3]) -> Result<[f32; 3], GaError> {
    motor.apply_point(point)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{Matrix4, Quaternion, Vector3};

    const TOL: f32 = 1e-4;

    fn assert_close(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}, tolerance {tolerance}"
        );
    }

    fn assert_point_close(actual: [f32; 3], expected: [f32; 3], tolerance: f32) {
        for index in 0..3 {
            assert_close(actual[index], expected[index], tolerance);
        }
    }

    fn pga(pairs: &[(usize, f32)]) -> Pga3d {
        let mut coeffs = [0.0f32; 16];
        for &(mask, value) in pairs {
            coeffs[mask] = value;
        }
        Pga3d::from_coefficients(coeffs).unwrap()
    }

    fn pga_blade(mask: usize) -> Pga3d {
        Pga3d::basis_blade(mask).unwrap()
    }

    fn pga_scalar(value: f32) -> Pga3d {
        pga(&[(0, value)])
    }

    fn pga_samples() -> [Pga3d; 3] {
        [
            pga(&[
                (0, 1.0),
                (1, 0.5),
                (2, -0.25),
                (3, 0.75),
                (5, 0.2),
                (6, -0.4),
                (8, 0.3),
                (9, 0.1),
                (11, -0.2),
                (12, 0.6),
                (15, 0.15),
            ]),
            pga(&[
                (0, -0.5),
                (1, 0.2),
                (2, 0.4),
                (4, -0.3),
                (6, 0.5),
                (7, 0.25),
                (9, -0.15),
                (10, 0.35),
                (13, 0.45),
                (14, -0.5),
            ]),
            pga(&[
                (1, -0.3),
                (2, 0.6),
                (3, 0.2),
                (4, 0.1),
                (5, -0.5),
                (8, 0.4),
                (10, -0.25),
                (11, 0.3),
                (12, 0.2),
                (15, -0.1),
            ]),
        ]
    }

    fn assert_same_transform(first: &Motor, second: &Motor, tolerance: f32) {
        let probes = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.5, -2.0, 3.25],
        ];
        for probe in probes {
            let a = first.apply_point(probe).unwrap();
            let b = second.apply_point(probe).unwrap();
            assert_point_close(a, b, tolerance);
        }
    }

    fn assert_unit_motor(motor: &Motor) {
        let reverse = motor.reverse();
        let product = motor
            .multivector()
            .geometric_product(reverse.multivector())
            .unwrap();
        let tolerance = 1e-4 * motor.multivector().norm_squared().max(1.0) as f32;
        assert_close(product.coeffs[0], 1.0, tolerance);
        for mask in 1..16 {
            assert!(
                product.coeffs[mask].abs() <= tolerance,
                "reverse product residue at mask {mask}: {}",
                product.coeffs[mask]
            );
        }
    }

    fn exp_series(bivector: &Pga3d, terms: usize) -> Pga3d {
        let mut sum = pga_scalar(1.0);
        let mut term = sum;
        for k in 1..=terms {
            term = term
                .geometric_product(bivector)
                .unwrap()
                .scale(1.0 / k as f32)
                .unwrap();
            sum = sum.add(&term).unwrap();
        }
        sum
    }

    #[test]
    fn signature_validation_and_product_rule_api() {
        let signature = Signature::new(3, 0, 1).unwrap();
        assert_eq!(signature.p(), 3);
        assert_eq!(signature.q(), 0);
        assert_eq!(signature.r(), 1);
        assert_eq!(signature.dimension(), 4);
        assert_eq!(signature.blade_count(), 16);
        assert_eq!(Pga3d::SIGNATURE, signature);
        assert_eq!(Pga3d::COEFFICIENT_COUNT, 16);

        assert_eq!(signature.basis_square(0).unwrap(), 1);
        assert_eq!(signature.basis_square(1).unwrap(), 1);
        assert_eq!(signature.basis_square(2).unwrap(), 1);
        assert_eq!(signature.basis_square(3).unwrap(), 0);
        assert_eq!(signature.basis_square(4), Err(GaError::InvalidBlade(4)));

        assert_eq!(Signature::new(0, 0, 0), Err(GaError::InvalidSignature));
        assert_eq!(Signature::new(6, 0, 0), Err(GaError::InvalidSignature));
        assert_eq!(Signature::new(255, 255, 0), Err(GaError::InvalidSignature));
        assert!(Signature::new(4, 1, 0).is_ok());
        assert_eq!(Signature::new(4, 1, 0).unwrap().blade_count(), 32);
        assert_eq!(Signature::new(1, 1, 0).unwrap().basis_square(0).unwrap(), 1);
        assert_eq!(
            Signature::new(1, 1, 0).unwrap().basis_square(1).unwrap(),
            -1
        );

        assert_eq!(signature.blade_product(0, 0).unwrap(), (1, 0));
        assert_eq!(signature.blade_product(1, 2).unwrap(), (1, 3));
        assert_eq!(signature.blade_product(2, 1).unwrap(), (-1, 3));
        assert_eq!(signature.blade_product(8, 1).unwrap(), (-1, 9));
        assert_eq!(signature.blade_product(1, 8).unwrap(), (1, 9));
        assert_eq!(signature.blade_product(8, 8).unwrap(), (0, 0));
        assert_eq!(signature.blade_product(15, 15).unwrap(), (0, 0));
        assert_eq!(
            signature.blade_product(16, 0),
            Err(GaError::InvalidBlade(16))
        );
        assert_eq!(
            signature.blade_product(0, 16),
            Err(GaError::InvalidBlade(16))
        );
    }

    #[test]
    fn pga3d_blade_identities_and_full_table() {
        let e1 = pga_blade(1);
        let e2 = pga_blade(2);
        let e3 = pga_blade(4);
        let e0 = pga_blade(8);
        let e12 = pga_blade(3);
        let e13 = pga_blade(5);
        let e23 = pga_blade(6);
        let e30 = pga_blade(12);
        let e123 = pga_blade(7);
        let pseudoscalar = pga_blade(15);

        for (basis, expected) in [(e1, 1.0), (e2, 1.0), (e3, 1.0)] {
            assert!(basis
                .geometric_product(&basis)
                .unwrap()
                .approx_eq(&pga_scalar(expected), TOL));
        }
        assert!(e0
            .geometric_product(&e0)
            .unwrap()
            .approx_eq(&Pga3d::zero(), 0.0));
        assert!(e1.geometric_product(&e2).unwrap().approx_eq(&e12, 0.0));
        assert!(e2
            .geometric_product(&e1)
            .unwrap()
            .approx_eq(&e12.neg(), 0.0));
        assert!(e1
            .geometric_product(&e0)
            .unwrap()
            .approx_eq(&pga_blade(9), 0.0));
        assert!(e0
            .geometric_product(&e1)
            .unwrap()
            .approx_eq(&pga_blade(9).neg(), 0.0));
        assert!(e12.geometric_product(&e23).unwrap().approx_eq(&e13, 0.0));
        assert!(e12
            .geometric_product(&e12)
            .unwrap()
            .approx_eq(&pga_scalar(-1.0), 0.0));
        assert!(e123
            .geometric_product(&e123)
            .unwrap()
            .approx_eq(&pga_scalar(-1.0), 0.0));
        assert!(pseudoscalar
            .geometric_product(&pseudoscalar)
            .unwrap()
            .approx_eq(&Pga3d::zero(), 0.0));
        assert!(e0
            .geometric_product(&e123)
            .unwrap()
            .approx_eq(&pga_blade(15).neg(), 0.0));
        assert!(pseudo_common_null_is_zero(&e0, &pga_blade(9)));
        assert!(pseudo_common_null_is_zero(&e30, &pga_blade(10)));
        assert!(pseudo_common_null_is_zero(&pga_blade(9), &pga_blade(14)));

        let signature = Pga3d::SIGNATURE;
        for a in 0..16 {
            for b in 0..16 {
                let (sign, mask) = signature.blade_product(a, b).unwrap();
                let product = pga_blade(a).geometric_product(&pga_blade(b)).unwrap();
                let mut expected = [0.0f32; 16];
                if sign != 0 {
                    expected[mask] = f32::from(sign);
                }
                assert_eq!(product.coefficients(), &expected, "blades {a} * {b}");
            }
        }
    }

    fn pseudo_common_null_is_zero(first: &Pga3d, second: &Pga3d) -> bool {
        first
            .geometric_product(second)
            .unwrap()
            .approx_eq(&Pga3d::zero(), 0.0)
    }

    #[test]
    fn pga3d_wedge_and_left_contraction_sanity() {
        let e1 = pga_blade(1);
        let e2 = pga_blade(2);
        let e3 = pga_blade(4);
        let e0 = pga_blade(8);
        let e12 = pga_blade(3);
        let e13 = pga_blade(5);
        let e123 = pga_blade(7);

        assert!(e1.wedge(&e2).unwrap().approx_eq(&e12, 0.0));
        assert!(e2.wedge(&e1).unwrap().approx_eq(&e12.neg(), 0.0));
        assert!(e1.wedge(&e1).unwrap().approx_eq(&Pga3d::zero(), 0.0));
        assert!(e1.wedge(&e123).unwrap().approx_eq(&Pga3d::zero(), 0.0));
        assert!(e12
            .wedge(&pga_blade(12))
            .unwrap()
            .approx_eq(&pga_blade(15), 0.0));
        assert!(pga_blade(12)
            .wedge(&e12)
            .unwrap()
            .approx_eq(&pga_blade(15), 0.0));
        assert!(e1.wedge(&e3).unwrap().approx_eq(&e13, 0.0));
        assert!(e3.wedge(&e1).unwrap().approx_eq(&e13.neg(), 0.0));
        assert!(e0.wedge(&e1).unwrap().approx_eq(&pga_blade(9).neg(), 0.0));

        let vector_a = Pga3d::vector(1.0, -2.0, 3.0).unwrap();
        let vector_b = Pga3d::vector(0.5, 4.0, -1.0).unwrap();
        let ab = vector_a.wedge(&vector_b).unwrap();
        let ba = vector_b.wedge(&vector_a).unwrap();
        assert!(ab.add(&ba).unwrap().approx_eq(&Pga3d::zero(), 1e-6));
        assert!(vector_a
            .wedge(&vector_a)
            .unwrap()
            .approx_eq(&Pga3d::zero(), 0.0));

        assert!(e1
            .left_contraction(&e1)
            .unwrap()
            .approx_eq(&pga_scalar(1.0), 0.0));
        assert!(e1.left_contraction(&e12).unwrap().approx_eq(&e2, 0.0));
        assert!(e12
            .left_contraction(&e123)
            .unwrap()
            .approx_eq(&e3.neg(), 0.0));
        assert!(e1
            .left_contraction(&e2)
            .unwrap()
            .approx_eq(&Pga3d::zero(), 0.0));
        assert!(e12
            .left_contraction(&e1)
            .unwrap()
            .approx_eq(&Pga3d::zero(), 0.0));
        assert!(e0
            .left_contraction(&e1)
            .unwrap()
            .approx_eq(&Pga3d::zero(), 0.0));
        assert!(pga_scalar(2.0)
            .left_contraction(&e1)
            .unwrap()
            .approx_eq(&e1.scale(2.0).unwrap(), 0.0));
        assert!(e1
            .left_contraction(&pga_scalar(2.0))
            .unwrap()
            .approx_eq(&Pga3d::zero(), 0.0));
    }

    #[test]
    fn pga3d_associativity_distributivity_and_involutions() {
        let [a, b, c] = pga_samples();
        let ab = a.geometric_product(&b).unwrap();
        let ac = a.geometric_product(&c).unwrap();
        let bc = b.geometric_product(&c).unwrap();
        let abc_left = ab.geometric_product(&c).unwrap();
        let abc_right = a.geometric_product(&bc).unwrap();
        assert!(abc_left.approx_eq(&abc_right, TOL));

        let sum = b.add(&c).unwrap();
        let distributed_left = a.geometric_product(&sum).unwrap();
        let distributed_right = ab.add(&ac).unwrap();
        assert!(distributed_left.approx_eq(&distributed_right, TOL));
        let distributed_other = sum.geometric_product(&a).unwrap();
        let other_right = b
            .geometric_product(&a)
            .unwrap()
            .add(&c.geometric_product(&a).unwrap())
            .unwrap();
        assert!(distributed_other.approx_eq(&other_right, TOL));

        assert!(a.reverse().reverse().approx_eq(&a, 0.0));
        assert!(a.involute().involute().approx_eq(&a, 0.0));
        assert!(a.conjugate().approx_eq(&a.reverse().involute(), 0.0));
        assert!(a.conjugate().approx_eq(&a.involute().reverse(), 0.0));
        assert!(ab
            .reverse()
            .approx_eq(&b.reverse().geometric_product(&a.reverse()).unwrap(), TOL));
        assert!(ab
            .involute()
            .approx_eq(&a.involute().geometric_product(&b.involute()).unwrap(), TOL));

        let mut graded_sum = Pga3d::zero();
        for grade in 0..=4 {
            graded_sum = graded_sum.add(&a.grade(grade).unwrap()).unwrap();
        }
        assert!(graded_sum.approx_eq(&a, 0.0));
        assert_eq!(a.grade(5), Err(GaError::InvalidGrade(5)));
        assert!(a.grade(1).unwrap().approx_eq(&a.vector_part(), 0.0));
        assert_eq!(a.scalar_part(), a.grade(0).unwrap().scalar_part());

        let normalized = a.normalize().unwrap();
        let norm = a.norm().unwrap();
        assert_close(normalized.norm().unwrap(), 1.0, 1e-6);
        assert!(a.scale(1.0 / norm).unwrap().approx_eq(&normalized, 1e-6));
        assert!((a.norm_squared() - f64::from(norm) * f64::from(norm)).abs() <= 1e-5);

        let scaled = a.scale(0.5).unwrap();
        assert!(scaled.approx_eq(&a, 0.5));
        assert!(!scaled.approx_eq(&a, 0.1));
        assert!(!a.approx_eq(&b, f32::NAN));
        assert!(!a.approx_eq(&b, -1.0));
        assert_eq!(a.coeff(16), Err(GaError::InvalidBlade(16)));
        assert_eq!(Pga3d::basis_blade(16), Err(GaError::InvalidBlade(16)));
        assert!(a.is_finite());
    }

    #[test]
    fn pga3d_nonfinite_and_degenerate_error_policy() {
        let mut nan_values = [0.0f32; 16];
        nan_values[2] = f32::NAN;
        assert_eq!(
            Pga3d::from_coefficients(nan_values),
            Err(GaError::NonFinite)
        );
        let mut inf_values = [0.0f32; 16];
        inf_values[5] = f32::INFINITY;
        assert_eq!(
            Pga3d::from_coefficients(inf_values),
            Err(GaError::NonFinite)
        );

        let huge = pga(&[(0, f32::MAX)]);
        assert_eq!(huge.add(&huge), Err(GaError::NonFinite));
        assert_eq!(huge.sub(&huge.neg()), Err(GaError::NonFinite));
        assert_eq!(huge.scale(2.0), Err(GaError::NonFinite));
        assert_eq!(huge.scale(f32::NAN), Err(GaError::NonFinite));
        assert_eq!(huge.scale(f32::INFINITY), Err(GaError::NonFinite));
        assert_eq!(huge.geometric_product(&huge), Err(GaError::NonFinite));

        let two_huge = pga(&[(0, f32::MAX), (1, f32::MAX)]);
        assert_eq!(two_huge.norm(), Err(GaError::NonFinite));

        assert_eq!(Pga3d::zero().norm().unwrap(), 0.0);
        assert_eq!(Pga3d::zero().normalize(), Err(GaError::DegenerateNorm));
        assert_eq!(pga_scalar(5e-7).normalize(), Err(GaError::DegenerateNorm));
        let big_normalized = two_huge.normalize().unwrap();
        assert_close(big_normalized.norm().unwrap(), 1.0, 1e-5);
    }

    #[test]
    fn pga3d_point_vector_plane_conversions() {
        let point = Pga3d::point(1.0, -2.0, 3.0).unwrap();
        let coeffs = point.coefficients();
        assert_eq!(coeffs[7], 1.0);
        assert_eq!(coeffs[14], -1.0);
        assert_eq!(coeffs[13], -2.0);
        assert_eq!(coeffs[11], -3.0);
        assert_point_close(point.extract_point(1e-6).unwrap(), [1.0, -2.0, 3.0], TOL);

        let homogeneous = Pga3d::point_homogeneous(2.0, -4.0, 6.0, 2.0).unwrap();
        assert_point_close(
            homogeneous.extract_point(1e-6).unwrap(),
            [1.0, -2.0, 3.0],
            TOL,
        );
        let zero_w = Pga3d::point_homogeneous(1.0, 2.0, 3.0, 0.0).unwrap();
        assert_eq!(zero_w.extract_point(1e-6), Err(GaError::DegeneratePoint));
        let tiny_w = Pga3d::point_homogeneous(1.0, 2.0, 3.0, 5e-7).unwrap();
        assert_eq!(tiny_w.extract_point(1e-6), Err(GaError::DegeneratePoint));
        assert_eq!(point.extract_point(-1.0), Err(GaError::InvalidEpsilon));
        assert_eq!(point.extract_point(f32::NAN), Err(GaError::InvalidEpsilon));
        assert_eq!(Pga3d::point(f32::NAN, 0.0, 0.0), Err(GaError::NonFinite));

        let carrier = Pga3d::homogeneous_vector_point(1.0, 2.0, 3.0, 1.0).unwrap();
        let carrier_coeffs = carrier.coefficients();
        assert_eq!(carrier_coeffs[1], 1.0);
        assert_eq!(carrier_coeffs[2], 2.0);
        assert_eq!(carrier_coeffs[4], 3.0);
        assert_eq!(carrier_coeffs[8], 1.0);
        assert_point_close(
            carrier.extract_homogeneous_vector_point(1e-6).unwrap(),
            [1.0, 2.0, 3.0],
            TOL,
        );
        let carrier_zero_w = Pga3d::homogeneous_vector_point(1.0, 2.0, 3.0, 0.0).unwrap();
        assert_eq!(
            carrier_zero_w.extract_homogeneous_vector_point(1e-6),
            Err(GaError::DegeneratePoint)
        );

        let vector = Pga3d::vector(1.0, 2.0, 3.0).unwrap();
        assert_point_close(vector.extract_vector().unwrap(), [1.0, 2.0, 3.0], TOL);
        assert_eq!(vector.coefficients()[8], 0.0);
        let plane = Pga3d::plane(0.0, 1.0, 0.0, -5.0).unwrap();
        assert_eq!(plane.extract_plane().unwrap(), [0.0, 1.0, 0.0, -5.0]);
        let on_plane = Pga3d::point(2.0, 5.0, 7.0).unwrap();
        let off_plane = Pga3d::point(2.0, 4.0, 7.0).unwrap();
        assert!(plane.geometric_product(&on_plane).unwrap().coeffs[15].abs() <= TOL);
        assert!(plane.geometric_product(&off_plane).unwrap().coeffs[15].abs() > 0.5);

        let z_rotation_plane = Pga3d::plane(1.0, 0.0, 0.0, 0.0).unwrap();
        let rotation = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        let rotated_plane = rotation.apply_multivector(&z_rotation_plane).unwrap();
        assert_point_close(
            [
                rotated_plane.extract_plane().unwrap()[0],
                rotated_plane.extract_plane().unwrap()[1],
                rotated_plane.extract_plane().unwrap()[2],
            ],
            [0.0, 1.0, 0.0],
            TOL,
        );
        let translated_plane = Motor::from_axis_angle(
            [0.0, 0.0, 1.0],
            std::f32::consts::FRAC_PI_2,
            [10.0, 20.0, 30.0],
        )
        .unwrap()
        .apply_multivector(&z_rotation_plane)
        .unwrap();
        let plane_coeffs = translated_plane.extract_plane().unwrap();
        assert_close(plane_coeffs[0], 0.0, TOL);
        assert_close(plane_coeffs[1], 1.0, TOL);
        assert_close(plane_coeffs[2], 0.0, TOL);
        assert_close(plane_coeffs[3], -20.0, TOL);

        let rotated_vector = rotation
            .apply_multivector(&Pga3d::vector(1.0, 0.0, 0.0).unwrap())
            .unwrap();
        assert_point_close(
            rotated_vector.extract_vector().unwrap(),
            [0.0, 1.0, 0.0],
            TOL,
        );
    }

    #[test]
    fn pga3d_motor_rotation_translation_and_composition() {
        let identity = Motor::identity();
        assert_point_close(
            identity.apply_point([4.0, -5.0, 6.0]).unwrap(),
            [4.0, -5.0, 6.0],
            TOL,
        );

        let rotation_z = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        assert_point_close(
            rotation_z.apply_point([1.0, 0.0, 0.0]).unwrap(),
            [0.0, 1.0, 0.0],
            TOL,
        );
        assert_point_close(
            rotation_z.apply_point([0.0, 1.0, 0.0]).unwrap(),
            [-1.0, 0.0, 0.0],
            TOL,
        );
        let rotation_x = Motor::rotation([1.0, 0.0, 0.0], std::f32::consts::FRAC_PI_2).unwrap();
        assert_point_close(
            rotation_x.apply_point([0.0, 1.0, 0.0]).unwrap(),
            [0.0, 0.0, 1.0],
            TOL,
        );
        let rotation_y = Motor::rotation([0.0, 1.0, 0.0], std::f32::consts::FRAC_PI_2).unwrap();
        assert_point_close(
            rotation_y.apply_point([0.0, 0.0, 1.0]).unwrap(),
            [1.0, 0.0, 0.0],
            TOL,
        );
        let rotation_z_scaled =
            Motor::rotation([0.0, 0.0, 5.0], std::f32::consts::FRAC_PI_2).unwrap();
        assert_same_transform(&rotation_z, &rotation_z_scaled, TOL);
        assert_eq!(
            Motor::rotation([0.0, 0.0, 0.0], 1.0),
            Err(GaError::DegenerateAxis)
        );
        assert_eq!(
            Motor::rotation([1.0e-8, 0.0, 0.0], 1.0),
            Err(GaError::DegenerateAxis)
        );
        assert_eq!(
            Motor::rotation([f32::NAN, 0.0, 1.0], 1.0),
            Err(GaError::NonFinite)
        );
        assert_eq!(
            Motor::rotation([0.0, 0.0, 1.0], f32::INFINITY),
            Err(GaError::NonFinite)
        );

        let translation = Motor::translation(1.0, 2.0, 3.0).unwrap();
        assert_point_close(
            translation.apply_point([0.0, 0.0, 0.0]).unwrap(),
            [1.0, 2.0, 3.0],
            TOL,
        );
        assert_point_close(
            translation.apply_point([10.0, 0.0, 0.0]).unwrap(),
            [11.0, 2.0, 3.0],
            TOL,
        );
        assert_eq!(
            Motor::translation(f32::NAN, 0.0, 0.0),
            Err(GaError::NonFinite)
        );

        let combined = Motor::from_axis_angle(
            [0.0, 0.0, 1.0],
            std::f32::consts::FRAC_PI_2,
            [10.0, 20.0, 30.0],
        )
        .unwrap();
        assert_point_close(
            combined.apply_point([1.0, 0.0, 0.0]).unwrap(),
            [10.0, 21.0, 30.0],
            TOL,
        );
        let separate = Motor::translation(10.0, 20.0, 30.0)
            .unwrap()
            .compose(&rotation_z)
            .unwrap();
        assert_same_transform(&combined, &separate, TOL);
        assert_eq!(
            Motor::from_axis_angle([0.0, 0.0, 0.0], 1.0, [1.0, 2.0, 3.0]),
            Err(GaError::DegenerateAxis)
        );
        assert_eq!(
            Motor::from_axis_angle([0.0, 0.0, 1.0], 1.0, [f32::INFINITY, 0.0, 0.0]),
            Err(GaError::NonFinite)
        );
    }

    #[test]
    fn pga3d_motor_composition_inverse_and_sandwich() {
        let identity = Motor::identity();
        let rotation_z = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        let translation = Motor::translation(1.0, 2.0, 3.0).unwrap();
        let combined = Motor::from_axis_angle(
            [0.0, 0.0, 1.0],
            std::f32::consts::FRAC_PI_2,
            [10.0, 20.0, 30.0],
        )
        .unwrap();
        let a = Motor::rotation([1.0, 0.0, 0.0], std::f32::consts::FRAC_PI_2).unwrap();
        let b = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        let composed = (a * b).unwrap();
        let probe = [1.0, 2.0, 3.0];
        let expected = a.apply_point(b.apply_point(probe).unwrap()).unwrap();
        assert_point_close(composed.apply_point(probe).unwrap(), expected, TOL);
        assert_unit_motor(&identity);
        assert_unit_motor(&rotation_z);
        assert_unit_motor(&translation);
        assert_unit_motor(&combined);
        assert_unit_motor(&composed);

        for motor in [rotation_z, translation, combined, a] {
            let inverse = motor.inverse().unwrap();
            let point = [4.0, -5.0, 6.0];
            let moved = motor.apply_point(point).unwrap();
            assert_point_close(inverse.apply_point(moved).unwrap(), point, TOL);
            assert_same_transform(&motor.compose(&inverse).unwrap(), &identity, TOL);
            assert_same_transform(&inverse.compose(&motor).unwrap(), &identity, TOL);
            assert_unit_motor(&inverse);
            assert_unit_motor(&motor.reverse());
        }
        assert!(rotation_z
            .inverse()
            .unwrap()
            .approx_eq(&rotation_z.reverse(), 1e-5));
        let translated_back = translation.inverse().unwrap();
        assert_same_transform(
            &translated_back,
            &Motor::translation(-1.0, -2.0, -3.0).unwrap(),
            TOL,
        );
        assert_eq!(
            apply_motor_to_point(&combined, [1.0, 0.0, 0.0]).unwrap(),
            combined.apply_point([1.0, 0.0, 0.0]).unwrap()
        );
        assert_eq!(
            combined.apply_point([f32::NAN, 0.0, 0.0]),
            Err(GaError::NonFinite)
        );

        let direct = combined
            .apply_multivector(&Pga3d::point(1.0, 0.0, 0.0).unwrap())
            .unwrap()
            .extract_point(1e-6)
            .unwrap();
        assert_point_close(direct, [10.0, 21.0, 30.0], TOL);
    }

    #[test]
    fn pga3d_motor_from_bivector_and_exponential() {
        let rotation_z = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        let bivector = pga(&[(3, -std::f32::consts::FRAC_PI_4)]);
        let from_rotation = Motor::from_bivector(bivector).unwrap();
        assert_same_transform(&from_rotation, &rotation_z, TOL);
        assert_unit_motor(&from_rotation);

        let translation = Motor::translation(1.0, 2.0, 3.0).unwrap();
        let translation_bivector = pga(&[(9, 0.5), (10, 1.0), (12, 1.5)]);
        let from_translation = Motor::from_bivector(translation_bivector).unwrap();
        assert_same_transform(&from_translation, &translation, TOL);
        assert_unit_motor(&from_translation);

        let axis = [1.0f32, -2.0, 0.5];
        let angle = 0.9f32;
        let length = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let half_angle = angle * 0.5;
        let arbitrary_bivector = pga(&[
            (6, -half_angle * axis[0] / length),
            (5, half_angle * axis[1] / length),
            (3, -half_angle * axis[2] / length),
        ]);
        assert_same_transform(
            &Motor::from_bivector(arbitrary_bivector).unwrap(),
            &Motor::rotation(axis, angle).unwrap(),
            TOL,
        );

        let mixed = pga(&[
            (3, 0.7),
            (5, -0.4),
            (6, 0.3),
            (9, 0.5),
            (10, -0.8),
            (12, 0.25),
        ]);
        let exp = Motor::from_bivector(mixed).unwrap();
        assert_unit_motor(&exp);
        assert!(exp.multivector().approx_eq(&exp_series(&mixed, 40), 2e-4));

        let small_mixed = pga(&[(3, 1.0e-5), (9, 0.5), (10, -0.25)]);
        let small_exp = Motor::from_bivector(small_mixed).unwrap();
        assert_unit_motor(&small_exp);
        assert!(small_exp
            .multivector()
            .approx_eq(&exp_series(&small_mixed, 12), 1e-5));

        assert_same_transform(
            &Motor::from_bivector(Pga3d::zero()).unwrap(),
            &Motor::identity(),
            TOL,
        );
        assert_eq!(
            Motor::from_bivector(pga(&[(0, 1.0), (3, 0.5)])),
            Err(GaError::NonBivector)
        );
        let mut bad = [0.0f32; 16];
        bad[3] = f32::NAN;
        assert_eq!(Pga3d::from_coefficients(bad), Err(GaError::NonFinite));
    }

    #[test]
    fn pga3d_motor_validation_and_normalization() {
        let rotation = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        let scaled = rotation.multivector().scale(2.0).unwrap();
        let rebuilt = Motor::from_multivector(scaled).unwrap();
        assert_same_transform(&rebuilt, &rotation, TOL);
        assert_unit_motor(&rebuilt);
        assert_close(
            rebuilt.multivector().scalar_part(),
            rotation.multivector().scalar_part(),
            TOL,
        );

        let normalized = rotation.normalize().unwrap();
        assert_same_transform(&normalized, &rotation, 1e-5);
        assert!(normalized.approx_eq(&rotation, 1e-5));

        let invalid_odd = pga(&[(0, 1.0), (1, 0.5)]);
        assert_eq!(
            Motor::from_multivector(invalid_odd),
            Err(GaError::InvalidMotor)
        );
        assert_eq!(
            Motor::from_multivector(Pga3d::zero()),
            Err(GaError::DegenerateMotor)
        );
        let degenerate_even = pga(&[(9, 1.0)]);
        assert_eq!(
            Motor::from_multivector(degenerate_even),
            Err(GaError::DegenerateMotor)
        );
        let non_scalar_reverse = pga(&[(0, 1.0), (3, 1.0), (12, 1.0)]);
        assert_eq!(
            Motor::from_multivector(non_scalar_reverse),
            Err(GaError::InvalidMotor)
        );
        assert_eq!(
            Motor::from_multivector(non_scalar_reverse).unwrap_err(),
            GaError::InvalidMotor
        );
    }

    #[test]
    fn pga3d_quaternion_roundtrip_and_alignment() {
        let cases = [
            ([0.0, 0.0, 1.0], 0.0f32),
            ([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2),
            ([1.0, 0.0, 0.0], std::f32::consts::PI),
            ([1.0, 2.0, 3.0], 0.7),
            ([0.0, 1.0, 0.0], 4.0),
        ];
        for (axis, angle) in cases {
            let axis_vector = Vector3 {
                x: axis[0],
                y: axis[1],
                z: axis[2],
            };
            let quaternion = Quaternion::from_axis_angle(axis_vector, angle).unwrap();
            let motor = Motor::from_quaternion(quaternion).unwrap();
            let rotation = Motor::rotation(axis, angle).unwrap();
            assert_same_transform(&motor, &rotation, TOL);
            let roundtrip = motor.to_quaternion().unwrap();
            assert_close(roundtrip.x, quaternion.x, TOL);
            assert_close(roundtrip.y, quaternion.y, TOL);
            assert_close(roundtrip.z, quaternion.z, TOL);
            assert_close(roundtrip.w, quaternion.w, TOL);

            let vector = Vector3 {
                x: 0.5,
                y: -1.25,
                z: 2.0,
            };
            let rotated = quaternion.rotate(vector);
            let point = motor.apply_point([vector.x, vector.y, vector.z]).unwrap();
            assert_point_close(point, [rotated.x, rotated.y, rotated.z], TOL);
        }

        let non_unit = Quaternion {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 2.0,
        };
        assert_same_transform(
            &Motor::from_quaternion(non_unit).unwrap(),
            &Motor::identity(),
            TOL,
        );
        assert_eq!(
            Motor::from_quaternion(Quaternion {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                w: 0.0,
            }),
            Err(GaError::DegenerateQuaternion)
        );
        assert_eq!(
            Motor::from_quaternion(Quaternion {
                x: f32::NAN,
                y: 0.0,
                z: 0.0,
                w: 1.0,
            }),
            Err(GaError::NonFinite)
        );
        let translated = Motor::translation(1.0, 2.0, 3.0).unwrap();
        let translation_quaternion = translated.to_quaternion().unwrap();
        assert_close(translation_quaternion.x, 0.0, TOL);
        assert_close(translation_quaternion.y, 0.0, TOL);
        assert_close(translation_quaternion.z, 0.0, TOL);
        assert_close(translation_quaternion.w, 1.0, TOL);
    }

    #[test]
    fn pga3d_matrix_conversions_and_validation() {
        let quaternion = Quaternion::from_axis_angle(
            Vector3 {
                x: 1.0,
                y: 2.0,
                z: 3.0,
            },
            0.7,
        )
        .unwrap();
        let rotation_matrix = Matrix4::from_quaternion(quaternion).unwrap();
        let translation_matrix = Matrix4::translation(Vector3 {
            x: 10.0,
            y: -20.0,
            z: 30.0,
        });
        let expected_matrix = translation_matrix * rotation_matrix;
        let motor = Motor::from_matrix(expected_matrix.0).unwrap();
        let expected_motor = Motor::translation(10.0, -20.0, 30.0)
            .unwrap()
            .compose(&Motor::from_quaternion(quaternion).unwrap())
            .unwrap();
        assert_same_transform(&motor, &expected_motor, TOL);
        assert_unit_motor(&motor);

        for point in [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.5, -2.0, 3.25],
        ] {
            let expected = expected_matrix.transform_point(Vector3 {
                x: point[0],
                y: point[1],
                z: point[2],
            });
            let actual = motor.apply_point(point).unwrap();
            assert_point_close(actual, [expected.x, expected.y, expected.z], TOL);
        }

        let matrix = motor.to_matrix().unwrap();
        for index in 0..16 {
            assert_close(matrix[index], expected_matrix.0[index], TOL);
        }
        let roundtrip = Motor::from_matrix(matrix).unwrap();
        assert_same_transform(&motor, &roundtrip, TOL);
        assert_unit_motor(&roundtrip);

        let identity = Motor::from_matrix(Matrix4::IDENTITY.0).unwrap();
        assert_same_transform(&identity, &Motor::identity(), TOL);
        let identity_matrix = identity.to_matrix().unwrap();
        for index in 0..16 {
            assert_close(identity_matrix[index], Matrix4::IDENTITY.0[index], TOL);
        }

        let mut bad_bottom = expected_matrix.0;
        bad_bottom[3] = 0.1;
        assert_eq!(Motor::from_matrix(bad_bottom), Err(GaError::InvalidMatrix));
        let mut bad_bottom_scale = expected_matrix.0;
        bad_bottom_scale[15] = 0.5;
        assert_eq!(
            Motor::from_matrix(bad_bottom_scale),
            Err(GaError::InvalidMatrix)
        );
        let mut non_finite = expected_matrix.0;
        non_finite[5] = f32::NAN;
        assert_eq!(Motor::from_matrix(non_finite), Err(GaError::NonFinite));
        let scaled = Matrix4::scale(Vector3 {
            x: 2.0,
            y: 2.0,
            z: 2.0,
        })
        .0;
        assert_eq!(Motor::from_matrix(scaled), Err(GaError::InvalidMatrix));
        let mut reflection = Matrix4::IDENTITY.0;
        reflection[0] = -1.0;
        assert_eq!(Motor::from_matrix(reflection), Err(GaError::InvalidMatrix));
        let mut shear = Matrix4::IDENTITY.0;
        shear[4] = 0.1;
        assert_eq!(Motor::from_matrix(shear), Err(GaError::InvalidMatrix));
        assert_eq!(Motor::from_matrix([0.0; 16]), Err(GaError::InvalidMatrix));
    }

    #[test]
    fn pga3d_motor_slerp_rotations_and_translations() {
        let identity = Motor::identity();
        let rz90 = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        let s0 = identity.slerp(&rz90, 0.0).unwrap();
        let s1 = identity.slerp(&rz90, 1.0).unwrap();
        assert_same_transform(&s0, &identity, TOL);
        assert_same_transform(&s1, &rz90, TOL);

        let half = identity.slerp(&rz90, 0.5).unwrap();
        let rz45 = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_4).unwrap();
        assert_same_transform(&half, &rz45, TOL);
        let diagonal = std::f32::consts::FRAC_1_SQRT_2;
        assert_point_close(
            half.apply_point([1.0, 0.0, 0.0]).unwrap(),
            [diagonal, diagonal, 0.0],
            TOL,
        );

        let rotation_a = Motor::rotation([0.0, 0.0, 1.0], 0.2).unwrap();
        let rotation_b = Motor::rotation([1.0, 0.0, 0.0], 0.8).unwrap();
        let rotation_mid = rotation_a.slerp(&rotation_b, 0.5).unwrap();
        let quaternion_mid = rotation_a
            .to_quaternion()
            .unwrap()
            .slerp(rotation_b.to_quaternion().unwrap(), 0.5)
            .unwrap();
        let expected_mid = Motor::from_quaternion(quaternion_mid).unwrap();
        assert_same_transform(&rotation_mid, &expected_mid, TOL);

        let motor_a = Motor::from_axis_angle(
            [0.0, 0.0, 1.0],
            std::f32::consts::FRAC_PI_2,
            [10.0, 0.0, 0.0],
        )
        .unwrap();
        let motor_b = Motor::from_axis_angle([0.0, 0.0, 1.0], 0.0, [0.0, 20.0, 0.0]).unwrap();
        assert_same_transform(&motor_a.slerp(&motor_b, 0.0).unwrap(), &motor_a, TOL);
        assert_same_transform(&motor_a.slerp(&motor_b, 1.0).unwrap(), &motor_b, TOL);
        let motor_mid = motor_a.slerp(&motor_b, 0.5).unwrap();
        assert_point_close(
            motor_mid.apply_point([0.0, 0.0, 0.0]).unwrap(),
            [5.0, 10.0, 0.0],
            TOL,
        );
        assert_point_close(
            motor_mid.apply_point([1.0, 0.0, 0.0]).unwrap(),
            [5.0 + diagonal, 10.0 + diagonal, 0.0],
            TOL,
        );
        assert_unit_motor(&motor_mid);

        assert_same_transform(&motor_a.slerp(&motor_a, 0.37).unwrap(), &motor_a, TOL);
        let translation_a = Motor::translation(0.0, 0.0, 0.0).unwrap();
        let translation_b = Motor::translation(2.0, 4.0, 6.0).unwrap();
        let translation_mid = translation_a.slerp(&translation_b, 0.5).unwrap();
        assert_point_close(
            translation_mid.apply_point([0.0, 0.0, 0.0]).unwrap(),
            [1.0, 2.0, 3.0],
            TOL,
        );

        let full_turn = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::TAU).unwrap();
        assert_same_transform(&full_turn, &identity, TOL);
        let antipodal = identity.slerp(&full_turn, 0.5).unwrap();
        assert_same_transform(&antipodal, &identity, TOL);

        let rx180 = Motor::rotation([1.0, 0.0, 0.0], std::f32::consts::PI).unwrap();
        let ry180 = Motor::rotation([0.0, 1.0, 0.0], std::f32::consts::PI).unwrap();
        let opposite_mid = rx180.slerp(&ry180, 0.5).unwrap();
        assert_unit_motor(&opposite_mid);
        assert_same_transform(&rx180.slerp(&ry180, 0.0).unwrap(), &rx180, TOL);
        assert_same_transform(&rx180.slerp(&ry180, 1.0).unwrap(), &ry180, TOL);

        assert_eq!(identity.slerp(&rz90, f32::NAN), Err(GaError::NonFinite));
        assert_eq!(
            identity.slerp(&rz90, f32::INFINITY),
            Err(GaError::NonFinite)
        );
    }

    fn boundary_motors() -> Vec<Motor> {
        let rotation_z = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        let rotation_x = Motor::rotation([1.0, 0.0, 0.0], std::f32::consts::FRAC_PI_2).unwrap();
        let translation = Motor::translation(10.0, -20.0, 30.0).unwrap();
        let axis_angle = Motor::from_axis_angle([1.0, 2.0, 3.0], 0.7, [4.0, -5.0, 6.0]).unwrap();
        let composed = translation.compose(&rotation_z).unwrap();
        let mixed_composition = composed.compose(&rotation_x).unwrap();
        let quaternion = Quaternion::from_axis_angle(
            Vector3 {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
            0.5,
        )
        .unwrap();
        let rotation_matrix = Matrix4::from_quaternion(quaternion).unwrap();
        let matrix_with_translation = Matrix4::translation(Vector3 {
            x: -3.0,
            y: 0.5,
            z: 2.0,
        }) * rotation_matrix;
        let from_matrix = Motor::from_matrix(matrix_with_translation.0).unwrap();
        vec![
            Motor::identity(),
            rotation_z,
            rotation_x,
            translation,
            axis_angle,
            composed,
            mixed_composition,
            from_matrix,
        ]
    }

    fn quaternion_same_rotation(a: Quaternion, b: Quaternion, tolerance: f32) -> bool {
        let components = [(a.x, b.x), (a.y, b.y), (a.z, b.z), (a.w, b.w)];
        let same = components
            .iter()
            .all(|&(left, right)| (left - right).abs() <= tolerance);
        let opposite = components
            .iter()
            .all(|&(left, right)| (left + right).abs() <= tolerance);
        same || opposite
    }

    #[test]
    fn ga_boundary_point_direction_plane_conversions() {
        let point = Pga3d::point_from_array([1.0, -2.0, 3.0]).unwrap();
        assert!(point.approx_eq(&Pga3d::point(1.0, -2.0, 3.0).unwrap(), 0.0));
        assert_point_close(point.point_to_array(1e-6).unwrap(), [1.0, -2.0, 3.0], TOL);

        let vector_point = Vector3 {
            x: 1.0,
            y: -2.0,
            z: 3.0,
        };
        let from_vector = Pga3d::point_from_vector3(vector_point).unwrap();
        assert!(from_vector.approx_eq(&point, 0.0));
        let back_vector = from_vector.point_to_vector3(1e-6).unwrap();
        assert_close(back_vector.x, vector_point.x, TOL);
        assert_close(back_vector.y, vector_point.y, TOL);
        assert_close(back_vector.z, vector_point.z, TOL);

        let direction = Pga3d::direction_from_vector3(Vector3 {
            x: 1.0,
            y: -2.0,
            z: 3.0,
        })
        .unwrap();
        assert!(direction.approx_eq(&Pga3d::vector(1.0, -2.0, 3.0).unwrap(), 0.0));
        assert_eq!(direction.coefficients()[8], 0.0);
        let extracted_direction = direction.direction_to_vector3().unwrap();
        assert_close(extracted_direction.x, 1.0, TOL);
        assert_close(extracted_direction.y, -2.0, TOL);
        assert_close(extracted_direction.z, 3.0, TOL);

        let normal = Vector3 {
            x: 0.0,
            y: 1.0,
            z: 0.0,
        };
        let plane = Pga3d::plane_from_vector3(normal, -5.0).unwrap();
        assert!(plane.approx_eq(&Pga3d::plane(0.0, 1.0, 0.0, -5.0).unwrap(), 0.0));
        let (plane_normal, offset) = plane.plane_to_vector3().unwrap();
        assert_close(plane_normal.x, normal.x, TOL);
        assert_close(plane_normal.y, normal.y, TOL);
        assert_close(plane_normal.z, normal.z, TOL);
        assert_close(offset, -5.0, TOL);
        assert_eq!(plane.extract_plane().unwrap(), [0.0, 1.0, 0.0, -5.0]);

        // A plane and a direction share spatial components, but only the
        // plane carries the e0 offset d; the direction conversion has d = 0.
        let origin_plane = Pga3d::plane_from_vector3(normal, 0.0).unwrap();
        assert!(direction_to_plane_spatial_equal(&origin_plane, &plane));
        assert_eq!(origin_plane.coefficients()[8], 0.0);
        assert_eq!(plane.coefficients()[8], -5.0);

        assert_eq!(
            Pga3d::point_from_array([f32::NAN, 0.0, 0.0]),
            Err(GaError::NonFinite)
        );
        assert_eq!(
            Pga3d::point_from_array([0.0, f32::INFINITY, 0.0]),
            Err(GaError::NonFinite)
        );
        assert_eq!(
            Pga3d::point_from_vector3(Vector3 {
                x: f32::NEG_INFINITY,
                y: 0.0,
                z: 0.0,
            }),
            Err(GaError::NonFinite)
        );
        assert_eq!(
            Pga3d::direction_from_vector3(Vector3 {
                x: 0.0,
                y: f32::NAN,
                z: 0.0,
            }),
            Err(GaError::NonFinite)
        );
        assert_eq!(
            Pga3d::plane_from_vector3(normal, f32::INFINITY),
            Err(GaError::NonFinite)
        );
        assert_eq!(
            Pga3d::point_homogeneous(1.0, 2.0, 3.0, 0.0)
                .unwrap()
                .point_to_array(1e-6),
            Err(GaError::DegeneratePoint)
        );
        assert_eq!(point.point_to_array(f32::NAN), Err(GaError::InvalidEpsilon));
        assert_eq!(point.point_to_array(-1.0), Err(GaError::InvalidEpsilon));
    }

    fn direction_to_plane_spatial_equal(first: &Pga3d, second: &Pga3d) -> bool {
        let first = first.extract_plane().unwrap();
        let second = second.extract_plane().unwrap();
        (first[0] - second[0]).abs() <= TOL
            && (first[1] - second[1]).abs() <= TOL
            && (first[2] - second[2]).abs() <= TOL
    }

    fn assert_plane_transforms(translation: &Motor, combined: &Motor) {
        // A grade-1 plane translates differently: normal stays, offset d
        // changes (x = 0 translated by +10 in x becomes x - 10 = 0).
        let plane = Pga3d::direction_from_vector3(Vector3::X).unwrap();
        let moved_plane = translation.apply_multivector(&plane).unwrap();
        let [a, b, c, d] = moved_plane.extract_plane().unwrap();
        assert_close(a, 1.0, TOL);
        assert_close(b, 0.0, TOL);
        assert_close(c, 0.0, TOL);
        assert_close(d, -10.0, TOL);
        let moved_plane_direction = moved_plane.direction_to_vector3().unwrap();
        assert_close(moved_plane_direction.x, 1.0, TOL);
        assert_close(moved_plane_direction.y, 0.0, TOL);
        assert_close(moved_plane_direction.z, 0.0, TOL);
        assert_point_close(
            translation.transform_direction([1.0, 0.0, 0.0]).unwrap(),
            [1.0, 0.0, 0.0],
            TOL,
        );

        let rotated_moved_plane = combined
            .apply_multivector(&Pga3d::plane(1.0, 0.0, 0.0, 0.0).unwrap())
            .unwrap();
        let [a, b, c, d] = rotated_moved_plane.extract_plane().unwrap();
        assert_close(a, 0.0, TOL);
        assert_close(b, 1.0, TOL);
        assert_close(c, 0.0, TOL);
        assert_close(d, -20.0, TOL);
    }

    #[test]
    fn ga_boundary_direction_semantics_translation_point_plane() {
        let translation = Motor::translation(10.0, 20.0, 30.0).unwrap();
        assert_point_close(
            translation.transform_direction([1.0, 0.0, 0.0]).unwrap(),
            [1.0, 0.0, 0.0],
            TOL,
        );
        assert_point_close(
            translation.transform_direction([1.0, -2.0, 3.0]).unwrap(),
            [1.0, -2.0, 3.0],
            TOL,
        );
        assert_eq!(
            translation.transform_direction([f32::NAN, 0.0, 0.0]),
            Err(GaError::NonFinite)
        );
        assert_eq!(
            translation.transform_direction([0.0, f32::INFINITY, 0.0]),
            Err(GaError::NonFinite)
        );

        let rotation = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        assert_point_close(
            rotation.transform_direction([1.0, 0.0, 0.0]).unwrap(),
            [0.0, 1.0, 0.0],
            TOL,
        );
        assert_point_close(
            rotation.transform_direction([0.0, 1.0, 0.0]).unwrap(),
            [-1.0, 0.0, 0.0],
            TOL,
        );

        let combined = Motor::from_axis_angle(
            [0.0, 0.0, 1.0],
            std::f32::consts::FRAC_PI_2,
            [10.0, 20.0, 30.0],
        )
        .unwrap();
        // Rotation acts; translation does not.
        assert_point_close(
            combined.transform_direction([1.0, 0.0, 0.0]).unwrap(),
            [0.0, 1.0, 0.0],
            TOL,
        );
        // Points move by both rotation and translation.
        assert_point_close(
            combined.apply_point([1.0, 0.0, 0.0]).unwrap(),
            [10.0, 21.0, 30.0],
            TOL,
        );
        assert_point_close(
            translation.apply_point([1.0, 0.0, 0.0]).unwrap(),
            [11.0, 20.0, 30.0],
            TOL,
        );

        assert_plane_transforms(&translation, &combined);

        // The ideal point w = 0 is the carrier used by transform_direction:
        // it stays ideal (cannot be dehomogenised) and matches the direction.
        let ideal = Pga3d::point_homogeneous(1.0, -2.0, 3.0, 0.0).unwrap();
        assert_eq!(ideal.extract_point(1e-6), Err(GaError::DegeneratePoint));
        let transformed_ideal = combined.apply_multivector(&ideal).unwrap();
        assert_eq!(
            transformed_ideal.extract_point(1e-6),
            Err(GaError::DegeneratePoint)
        );
        let transformed_direction = combined.transform_direction([1.0, -2.0, 3.0]).unwrap();
        let expected_ideal = Pga3d::point_homogeneous(
            transformed_direction[0],
            transformed_direction[1],
            transformed_direction[2],
            0.0,
        )
        .unwrap();
        assert!(transformed_ideal.approx_eq(&expected_ideal, TOL));

        // Composition order for directions matches point composition order.
        let first = Motor::from_axis_angle([1.0, 0.0, 0.0], 0.4, [1.0, 2.0, 3.0]).unwrap();
        let second = Motor::from_axis_angle([0.0, 1.0, 0.0], -0.8, [-4.0, 5.0, 6.0]).unwrap();
        let composed = first.compose(&second).unwrap();
        let probe = [0.3, -1.7, 2.2];
        let sequential = first
            .transform_direction(second.transform_direction(probe).unwrap())
            .unwrap();
        assert_point_close(
            composed.transform_direction(probe).unwrap(),
            sequential,
            TOL,
        );
        let sequential_point = first
            .apply_point(second.apply_point(probe).unwrap())
            .unwrap();
        assert_point_close(composed.apply_point(probe).unwrap(), sequential_point, TOL);
    }

    #[test]
    fn ga_boundary_motor_quaternion_equivalence_over_set() {
        let direction = [0.5, -1.25, 2.0];
        let direction_vector = Vector3 {
            x: direction[0],
            y: direction[1],
            z: direction[2],
        };
        for motor in boundary_motors() {
            let quaternion = motor.to_quaternion().unwrap();
            let rebuilt = Motor::from_quaternion(quaternion).unwrap();
            let by_motor = motor.transform_direction(direction).unwrap();
            let by_rebuilt = rebuilt.transform_direction(direction).unwrap();
            assert_point_close(by_motor, by_rebuilt, TOL);
            let by_quaternion = quaternion.rotate(direction_vector);
            assert_point_close(
                by_motor,
                [by_quaternion.x, by_quaternion.y, by_quaternion.z],
                TOL,
            );
            let roundtrip = rebuilt.to_quaternion().unwrap();
            assert!(quaternion_same_rotation(quaternion, roundtrip, TOL));
        }

        let translation = Motor::translation(1.0, 2.0, 3.0).unwrap();
        let translation_quaternion = translation.to_quaternion().unwrap();
        assert!(translation_quaternion.x.abs() <= TOL);
        assert!(translation_quaternion.y.abs() <= TOL);
        assert!(translation_quaternion.z.abs() <= TOL);
        assert_close(translation_quaternion.w, 1.0, TOL);

        let near_zero = Quaternion {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 5e-7,
        };
        assert_eq!(
            Motor::from_quaternion(near_zero),
            Err(GaError::DegenerateQuaternion)
        );
        assert_eq!(
            Motor::from_quaternion(Quaternion {
                x: 0.0,
                y: f32::INFINITY,
                z: 0.0,
                w: 1.0,
            }),
            Err(GaError::NonFinite)
        );
    }

    #[test]
    fn ga_boundary_motor_matrix_equivalence_over_set() {
        let probes = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.5, -2.0, 3.25],
            [-4.0, 5.0, -6.0],
        ];
        for motor in boundary_motors() {
            let matrix_array = motor.to_matrix().unwrap();
            let matrix = Matrix4(matrix_array);
            for point in probes {
                let expected = motor.apply_point(point).unwrap();
                let transformed = matrix.transform_point(Vector3 {
                    x: point[0],
                    y: point[1],
                    z: point[2],
                });
                assert_point_close([transformed.x, transformed.y, transformed.z], expected, TOL);
            }
            let roundtrip = Motor::from_matrix(matrix_array).unwrap();
            assert_same_transform(&motor, &roundtrip, TOL);
            assert_unit_motor(&roundtrip);
        }

        let motor = Motor::from_axis_angle(
            [0.0, 0.0, 1.0],
            std::f32::consts::FRAC_PI_2,
            [10.0, 20.0, 30.0],
        )
        .unwrap();
        let matrix = motor.to_matrix().unwrap();
        // Explicit column-major layout: rotation columns 0..=2, translation
        // column 3 at indices 12..=14.
        assert_close(matrix[0], 0.0, TOL);
        assert_close(matrix[1], 1.0, TOL);
        assert_close(matrix[2], 0.0, TOL);
        assert_close(matrix[3], 0.0, TOL);
        assert_close(matrix[4], -1.0, TOL);
        assert_close(matrix[5], 0.0, TOL);
        assert_close(matrix[6], 0.0, TOL);
        assert_close(matrix[7], 0.0, TOL);
        assert_close(matrix[8], 0.0, TOL);
        assert_close(matrix[9], 0.0, TOL);
        assert_close(matrix[10], 1.0, TOL);
        assert_close(matrix[11], 0.0, TOL);
        assert_close(matrix[12], 10.0, TOL);
        assert_close(matrix[13], 20.0, TOL);
        assert_close(matrix[14], 30.0, TOL);
        assert_close(matrix[15], 1.0, TOL);

        // Transposing a rigid rotation matrix gives its inverse rotation,
        // proving entries are interpreted as column-major (m[col * 4 + row]).
        let pure_rotation = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        let pure_matrix = pure_rotation.to_matrix().unwrap();
        let mut transposed = [0.0f32; 16];
        for col in 0..4 {
            for row in 0..4 {
                transposed[col * 4 + row] = pure_matrix[row * 4 + col];
            }
        }
        let inverse_from_transpose = Motor::from_matrix(transposed).unwrap();
        assert_same_transform(
            &inverse_from_transpose,
            &pure_rotation.inverse().unwrap(),
            TOL,
        );

        assert_eq!(
            Motor::from_matrix([f32::INFINITY; 16]),
            Err(GaError::NonFinite)
        );
        let mut nan_matrix = Matrix4::IDENTITY.0;
        nan_matrix[14] = f32::NAN;
        assert_eq!(Motor::from_matrix(nan_matrix), Err(GaError::NonFinite));
        assert_eq!(Motor::from_matrix([0.0; 16]), Err(GaError::InvalidMatrix));
        let mut anisoscale = Matrix4::IDENTITY.0;
        anisoscale[0] = 1.5;
        anisoscale[5] = 0.5;
        assert_eq!(Motor::from_matrix(anisoscale), Err(GaError::InvalidMatrix));
    }

    #[test]
    fn ga10_ga11_generated_tables_and_identities() {
        let e1 = Ga10::basis_blade(1).unwrap();
        assert!(e1
            .geometric_product(&e1)
            .unwrap()
            .approx_eq(&Ga10::basis_blade(0).unwrap(), 0.0));
        assert_eq!(Ga10::basis_blade(2), Err(GaError::InvalidBlade(2)));

        let e1 = Ga11::basis_blade(1).unwrap();
        let e2 = Ga11::basis_blade(2).unwrap();
        let e12 = Ga11::basis_blade(3).unwrap();
        assert_eq!(
            e1.geometric_product(&e1).unwrap().coefficients(),
            &[1.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            e2.geometric_product(&e2).unwrap().coefficients(),
            &[-1.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            e1.geometric_product(&e2).unwrap().coefficients(),
            e12.coefficients()
        );
        assert_eq!(
            e2.geometric_product(&e1).unwrap().coefficients(),
            &[0.0, 0.0, 0.0, -1.0]
        );
        assert!(e1.wedge(&e2).unwrap().approx_eq(&e12, 0.0));
        assert!(e2.wedge(&e1).unwrap().approx_eq(&e12.neg(), 0.0));
        assert!(e1.wedge(&e1).unwrap().approx_eq(&Ga11::zero(), 0.0));

        let ga11_a = Ga11::from_coefficients([1.0, 2.0, -3.0, 0.5]).unwrap();
        let ga11_b = Ga11::from_coefficients([-0.5, 1.5, 0.25, -2.0]).unwrap();
        let ga11_c = Ga11::from_coefficients([0.75, -1.0, 2.0, 1.25]).unwrap();
        let left = ga11_a
            .geometric_product(&ga11_b)
            .unwrap()
            .geometric_product(&ga11_c)
            .unwrap();
        let right = ga11_a
            .geometric_product(&ga11_b.geometric_product(&ga11_c).unwrap())
            .unwrap();
        assert!(left.approx_eq(&right, TOL));
        assert!(ga11_a.reverse().reverse().approx_eq(&ga11_a, 0.0));
    }

    #[test]
    fn cga3d_generated_tables_and_identities() {
        assert_eq!(Cga3d::SIGNATURE.blade_count(), 32);
        let e1 = Cga3d::basis_blade(1).unwrap();
        let e4 = Cga3d::basis_blade(8).unwrap();
        let e5 = Cga3d::basis_blade(16).unwrap();
        let e45 = Cga3d::basis_blade(24).unwrap();
        assert_eq!(e1.geometric_product(&e1).unwrap().coefficients()[0], 1.0);
        assert_eq!(e5.geometric_product(&e5).unwrap().coefficients()[0], -1.0);
        assert!(e4.geometric_product(&e5).unwrap().approx_eq(&e45, 0.0));
        assert!(e5
            .geometric_product(&e4)
            .unwrap()
            .approx_eq(&e45.neg(), 0.0));
        assert_eq!(
            e1.left_contraction(&Cga3d::basis_blade(3).unwrap())
                .unwrap()
                .coeff(2)
                .unwrap(),
            1.0
        );

        let mut coeffs_a = [0.0f32; 32];
        let mut coeffs_b = [0.0f32; 32];
        let mut coeffs_c = [0.0f32; 32];
        for index in 0..32 {
            coeffs_a[index] = ((index % 5) as f32 - 2.0) * 0.125;
            coeffs_b[index] = (((index * 3) % 7) as f32 - 3.0) * 0.1;
            coeffs_c[index] = (((index * 5) % 11) as f32 - 5.0) * 0.05;
        }
        let a = Cga3d::from_coefficients(coeffs_a).unwrap();
        let b = Cga3d::from_coefficients(coeffs_b).unwrap();
        let c = Cga3d::from_coefficients(coeffs_c).unwrap();
        let left = a
            .geometric_product(&b)
            .unwrap()
            .geometric_product(&c)
            .unwrap();
        let right = a
            .geometric_product(&b.geometric_product(&c).unwrap())
            .unwrap();
        assert!(left.approx_eq(&right, TOL));
        assert!(a.reverse().reverse().approx_eq(&a, 0.0));
        assert!(a.involute().involute().approx_eq(&a, 0.0));
        assert!(a.geometric_product(&b.add(&c).unwrap()).unwrap().approx_eq(
            &a.geometric_product(&b)
                .unwrap()
                .add(&a.geometric_product(&c).unwrap())
                .unwrap(),
            TOL
        ));
        let normalized = a.normalize().unwrap();
        assert_close(normalized.norm().unwrap(), 1.0, 1e-5);

        let signature = Cga3d::SIGNATURE;
        for a_mask in 0..32 {
            for b_mask in 0..32 {
                let (sign, mask) = signature.blade_product(a_mask, b_mask).unwrap();
                let product = Cga3d::basis_blade(a_mask)
                    .unwrap()
                    .geometric_product(&Cga3d::basis_blade(b_mask).unwrap())
                    .unwrap();
                let mut expected = [0.0f32; 32];
                if sign != 0 {
                    expected[mask] = f32::from(sign);
                }
                assert_eq!(
                    product.coefficients(),
                    &expected,
                    "CGA blades {a_mask} * {b_mask}"
                );
            }
        }
    }
}
