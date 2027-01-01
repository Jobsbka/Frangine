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
//!
//! # Canonical algebra core
//!
//! Signature/blade sign rules, grade numbering, reverse/involution/conjugation
//! sign tables, product tables, and the generic fixed-array operations below
//! come from [`crate::ga_precomputed`] (`const fn` tables with `f64`
//! accumulation and checked `f32` conversion). Specialized types keep their
//! `Copy` fixed-array layout and domain APIs (`Motor`, PGA/CGA helpers); parity
//! tests assert their tables and operations match the canonical core.

use crate::ga_precomputed::{basis_square_const, blade_sign_const, popcount, AlgebraError};
use crate::math::{MathError, Matrix4, Quaternion, Vector3};
use std::fmt;
use std::ops::{Mul, Neg};

/// Default geometric epsilon used for degeneracy checks and point extraction.
pub const EPSILON: f32 = crate::ga_precomputed::EPSILON;

/// Tolerance used when validating rigid transformation matrices.
const MATRIX_EPSILON: f32 = 1e-4;

/// Relative tolerance for verifying that `M * reverse(M)` is scalar.
const MOTOR_CONFORMANCE_EPSILON: f64 = 1e-4;

/// Blade masks of the eight even-grade `PGA3D` coefficients in canonical order:
/// scalar, spatial bivectors (`e12`, `e13`, `e23`), ideal bivectors (`e1e0`,
/// `e2e0`, `e3e0`), and the pseudoscalar `e1230`.
const MOTOR_EVEN_MASKS: [usize; 8] = [0, 3, 5, 6, 9, 10, 12, 15];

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
    /// A plane is degenerate (zero or near-zero normal).
    DegeneratePlane,
    /// A line is degenerate (zero or near-zero direction/moment).
    DegenerateLine,
    /// Objects do not define a unique finite intersection.
    NoIntersection,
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
            Self::DegeneratePlane => f.write_str("plane is degenerate"),
            Self::DegenerateLine => f.write_str("line is degenerate"),
            Self::NoIntersection => {
                f.write_str("objects do not define a unique finite intersection")
            }
        }
    }
}

impl std::error::Error for GaError {}

fn checked_f32(value: f64) -> Result<f32, GaError> {
    crate::ga_precomputed::checked_f32(value).map_err(map_algebra_error)
}

/// Map canonical core errors onto the specialized `ga` error surface.
///
/// Array helpers only produce `InvalidBlade`, `InvalidGrade`, `NonFinite`, and
/// `DegenerateNorm`; the remaining variants are mapped defensively.
fn map_algebra_error(error: AlgebraError) -> GaError {
    match error {
        AlgebraError::InvalidSignature | AlgebraError::InvalidDescriptor => {
            GaError::InvalidSignature
        }
        AlgebraError::InvalidBlade(mask) => GaError::InvalidBlade(mask),
        AlgebraError::InvalidGrade(grade) => GaError::InvalidGrade(grade),
        AlgebraError::NonFinite => GaError::NonFinite,
        AlgebraError::DegenerateNorm => GaError::DegenerateNorm,
    }
}

fn pga3d_from_f64_accumulator(accumulator: &[f64; 16]) -> Result<Pga3d, GaError> {
    let coeffs =
        crate::ga_precomputed::from_f64_accumulator(accumulator).map_err(map_algebra_error)?;
    Ok(Pga3d { coeffs })
}

fn map_math_error(error: MathError) -> GaError {
    match error {
        MathError::NonFinite => GaError::NonFinite,
        MathError::DegenerateQuaternion => GaError::DegenerateQuaternion,
        MathError::DegenerateVector => GaError::DegenerateAxis,
    }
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

            const PRODUCT_TABLE: [crate::ga_precomputed::BladeProduct; $n * $n] =
                crate::ga_precomputed::build_product_table(
                    $dim as usize,
                    $p as usize,
                    $q as usize,
                    $r as usize,
                    $n as usize,
                );
            const REVERSE_SIGNS: [i8; $n] =
                crate::ga_precomputed::build_reverse_signs();
            const INVOLUTE_SIGNS: [i8; $n] =
                crate::ga_precomputed::build_involution_signs();
            const CONJUGATE_SIGNS: [i8; $n] =
                crate::ga_precomputed::build_conjugate_signs();
            const GRADES: [u8; $n] = crate::ga_precomputed::build_grade_table();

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
                crate::ga_precomputed::array_is_finite(&self.coeffs)
            }

            /// Reject non-finite coefficients.
            pub fn validate(&self) -> Result<(), GaError> {
                crate::ga_precomputed::validate_array(&self.coeffs).map_err(map_algebra_error)
            }

            /// Scalar (grade-0) part.
            #[must_use]
            pub fn scalar_part(&self) -> f32 {
                self.coeffs[0]
            }

            /// Grade-1 vector part as a multivector (includes `e0` when present).
            #[must_use]
            pub fn vector_part(&self) -> Self {
                Self {
                    coeffs: crate::ga_precomputed::vector_part_with_grades(
                        &self.coeffs,
                        &Self::GRADES,
                    ),
                }
            }

            /// Extract the homogeneous grade-`grade` part.
            pub fn grade(&self, grade: usize) -> Result<Self, GaError> {
                let coeffs = crate::ga_precomputed::project_grade_with_grades(
                    &self.coeffs,
                    &Self::GRADES,
                    grade,
                    $dim,
                )
                .map_err(map_algebra_error)?;
                Ok(Self { coeffs })
            }

            /// Multivector addition, rejecting overflow/non-finite results.
            pub fn add(&self, rhs: &Self) -> Result<Self, GaError> {
                let coeffs = crate::ga_precomputed::add_arrays(&self.coeffs, &rhs.coeffs)
                    .map_err(map_algebra_error)?;
                Ok(Self { coeffs })
            }

            /// Multivector subtraction, rejecting overflow/non-finite results.
            pub fn sub(&self, rhs: &Self) -> Result<Self, GaError> {
                let coeffs = crate::ga_precomputed::sub_arrays(&self.coeffs, &rhs.coeffs)
                    .map_err(map_algebra_error)?;
                Ok(Self { coeffs })
            }

            /// Multivector negation. Sign changes cannot overflow finite inputs.
            #[must_use]
            pub fn neg(&self) -> Self {
                Self {
                    coeffs: crate::ga_precomputed::neg_array(&self.coeffs),
                }
            }

            /// Multiply by a scalar, rejecting non-finite scalar or overflow.
            pub fn scale(&self, factor: f32) -> Result<Self, GaError> {
                let coeffs = crate::ga_precomputed::scale_array(&self.coeffs, factor)
                    .map_err(map_algebra_error)?;
                Ok(Self { coeffs })
            }

            /// Geometric product, accumulated in `f64` and checked on output.
            pub fn geometric_product(&self, rhs: &Self) -> Result<Self, GaError> {
                let coeffs = crate::ga_precomputed::geometric_product_with_table(
                    &self.coeffs,
                    &rhs.coeffs,
                    &Self::PRODUCT_TABLE,
                )
                .map_err(map_algebra_error)?;
                Ok(Self { coeffs })
            }

            /// Exterior (wedge) product with canonical basis ordering sign.
            pub fn wedge(&self, rhs: &Self) -> Result<Self, GaError> {
                let coeffs = crate::ga_precomputed::wedge_with_table(
                    &self.coeffs,
                    &rhs.coeffs,
                    &Self::PRODUCT_TABLE,
                )
                .map_err(map_algebra_error)?;
                Ok(Self { coeffs })
            }

            /// Left contraction `a ⌟ b`: grade-`(s - r)` part of `a_r * b_s`
            /// with `r <= s`; zero when `a`'s blades are not a subset of `b`'s.
            pub fn left_contraction(&self, rhs: &Self) -> Result<Self, GaError> {
                let coeffs = crate::ga_precomputed::left_contraction_with_table(
                    &self.coeffs,
                    &rhs.coeffs,
                    &Self::PRODUCT_TABLE,
                    &Self::GRADES,
                )
                .map_err(map_algebra_error)?;
                Ok(Self { coeffs })
            }

            /// Grade reversal: blade of grade `k` is multiplied by
            /// `(-1)^(k*(k-1)/2)`.
            #[must_use]
            pub fn reverse(&self) -> Self {
                Self {
                    coeffs: crate::ga_precomputed::apply_signs(
                        &self.coeffs,
                        &Self::REVERSE_SIGNS,
                    ),
                }
            }

            /// Grade involution (main automorphism): grade `k` gets `(-1)^k`.
            #[must_use]
            pub fn involute(&self) -> Self {
                Self {
                    coeffs: crate::ga_precomputed::apply_signs(
                        &self.coeffs,
                        &Self::INVOLUTE_SIGNS,
                    ),
                }
            }

            /// Clifford conjugation (`involute(reverse(x))`): grade `k` gets
            /// `(-1)^(k*(k+1)/2)`.
            #[must_use]
            pub fn conjugate(&self) -> Self {
                Self {
                    coeffs: crate::ga_precomputed::apply_signs(
                        &self.coeffs,
                        &Self::CONJUGATE_SIGNS,
                    ),
                }
            }

            /// Squared Euclidean coefficient norm, accumulated in `f64`.
            #[must_use]
            pub fn norm_squared(&self) -> f64 {
                crate::ga_precomputed::norm_squared_array(&self.coeffs)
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
                let coeffs = crate::ga_precomputed::normalize_array(&self.coeffs)
                    .map_err(map_algebra_error)?;
                Ok(Self { coeffs })
            }

            /// Component-wise approximate equality within `tolerance`.
            ///
            /// Returns `false` for negative or non-finite tolerance.
            #[must_use]
            pub fn approx_eq(&self, rhs: &Self, tolerance: f32) -> bool {
                crate::ga_precomputed::approx_eq_arrays(&self.coeffs, &rhs.coeffs, tolerance)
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

    fn poincare_dual(&self) -> Self {
        // Metric-free Poincare dual: D(e_A) = s(A) * e_{~A}, complement in 4D basis.
        const SIGNS: [f32; 16] = [
            1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0,
        ];
        let mut out = [0.0_f32; 16];
        let mut i = 0usize;
        while i < 16 {
            let value = self.coeffs[i];
            if value != 0.0 {
                let comp = (i ^ 15) & 15;
                out[comp] += SIGNS[i] * value;
            }
            i += 1;
        }
        Self { coeffs: out }
    }

    fn poincare_undual(&self) -> Self {
        // Inverse of poincare_dual: undual(e_C) = s(~C) * e_{~C}.
        const SIGNS: [f32; 16] = [
            1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0,
        ];
        let mut out = [0.0_f32; 16];
        let mut i = 0usize;
        while i < 16 {
            let value = self.coeffs[i];
            if value != 0.0 {
                let comp = (i ^ 15) & 15;
                out[comp] += SIGNS[i] * value;
            }
            i += 1;
        }
        Self { coeffs: out }
    }

    /// Regressive product (join) in PGA3D: `join(a,b) = undual(dual(a) ^ dual(b))`.
    ///
    /// Join constructs the smallest containing object (point v point -> line,
    /// line v point -> plane). Inputs/results are validated for finiteness.
    pub fn join(&self, rhs: &Self) -> Result<Self, GaError> {
        let left = self.poincare_dual();
        let right = rhs.poincare_dual();
        let meet = left.wedge(&right)?;
        meet.poincare_undual().checked_finite()
    }

    /// Meet/intersection in PGA3D, equivalent to the outer product in this
    /// plane-based convention (plane ^ plane -> line, plane ^ line -> point).
    pub fn meet(&self, rhs: &Self) -> Result<Self, GaError> {
        self.wedge(rhs)
    }

    fn checked_finite(self) -> Result<Self, GaError> {
        let mut i = 0usize;
        while i < 16 {
            if !self.coeffs[i].is_finite() {
                return Err(GaError::NonFinite);
            }
            i += 1;
        }
        Ok(self)
    }

    fn plane_normal(&self) -> [f32; 3] {
        [self.coeffs[1], self.coeffs[2], self.coeffs[4]]
    }

    fn vector_norm3(v: [f64; 3]) -> f64 {
        (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
    }

    fn normalize_plane_coeffs(coeffs: [f32; 4], epsilon: f32) -> Result<[f32; 4], GaError> {
        validate_epsilon(epsilon)?;
        let n = Self::vector_norm3([
            f64::from(coeffs[0]),
            f64::from(coeffs[1]),
            f64::from(coeffs[2]),
        ]);
        if !n.is_finite() || n <= f64::from(epsilon) {
            return Err(GaError::DegeneratePlane);
        }
        Ok([
            checked_f32(f64::from(coeffs[0]) / n)?,
            checked_f32(f64::from(coeffs[1]) / n)?,
            checked_f32(f64::from(coeffs[2]) / n)?,
            checked_f32(f64::from(coeffs[3]) / n)?,
        ])
    }

    /// Build a canonical plane through three affine points.
    ///
    /// The plane is normalized by its Euclidean normal length. Degenerate
    /// (collinear/coincident) point sets or invalid epsilon return typed errors.
    pub fn plane_from_points(a: &Self, b: &Self, c: &Self, epsilon: f32) -> Result<Self, GaError> {
        let pa = a.extract_point(epsilon)?;
        let pb = b.extract_point(epsilon)?;
        let pc = c.extract_point(epsilon)?;
        let ab = [
            f64::from(pb[0]) - f64::from(pa[0]),
            f64::from(pb[1]) - f64::from(pa[1]),
            f64::from(pb[2]) - f64::from(pa[2]),
        ];
        let ac = [
            f64::from(pc[0]) - f64::from(pa[0]),
            f64::from(pc[1]) - f64::from(pa[1]),
            f64::from(pc[2]) - f64::from(pa[2]),
        ];
        let normal = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let norm = Self::vector_norm3(normal);
        if !norm.is_finite() || norm <= f64::from(epsilon) {
            return Err(GaError::DegeneratePlane);
        }
        let nn = [
            checked_f32(normal[0] / norm)?,
            checked_f32(normal[1] / norm)?,
            checked_f32(normal[2] / norm)?,
        ];
        let d = -f64::from(nn[0]) * f64::from(pa[0])
            - f64::from(nn[1]) * f64::from(pa[1])
            - f64::from(nn[2]) * f64::from(pa[2]);
        Self::plane(nn[0], nn[1], nn[2], checked_f32(d)?)
    }

    /// Build a line through two affine points (join of points).
    ///
    /// The returned bivector is normalized by its direction norm. Coincident
    /// points return [`GaError::DegenerateLine`].
    pub fn line_from_points(a: &Self, b: &Self, epsilon: f32) -> Result<Self, GaError> {
        validate_epsilon(epsilon)?;
        let _ = a.extract_point(epsilon)?;
        let _ = b.extract_point(epsilon)?;
        let line = a.join(b)?;
        line.normalize_line(epsilon)
    }

    /// Normalize a line bivector by its Euclidean direction norm.
    pub fn normalize_line(&self, epsilon: f32) -> Result<Self, GaError> {
        validate_epsilon(epsilon)?;
        let direction = self.line_direction();
        let norm = Self::vector_norm3([
            f64::from(direction[0]),
            f64::from(direction[1]),
            f64::from(direction[2]),
        ]);
        if !norm.is_finite() || norm <= f64::from(epsilon) {
            return Err(GaError::DegenerateLine);
        }
        let scale = checked_f32(1.0 / norm)?;
        let mut out = [0.0_f32; 16];
        let mut i = 0usize;
        while i < 16 {
            out[i] = self.coeffs[i] * scale;
            i += 1;
        }
        Self::from_coefficients(out)
    }

    /// Direction vector of a line bivector in Euclidean coordinates.
    ///
    /// For a line through points with direction `d = p2-p1`, this returns `d`
    /// (or a scaled equivalent) using the PGA convention
    /// `L = dx*e23 - dy*e13 + dz*e12 + ...`.
    pub fn line_direction(&self) -> [f32; 3] {
        [self.coeffs[6], -self.coeffs[5], self.coeffs[3]]
    }

    /// Moment vector of a line bivector (`m = p x d`) in Euclidean coordinates.
    pub fn line_moment(&self) -> [f32; 3] {
        [self.coeffs[9], self.coeffs[10], self.coeffs[12]]
    }

    /// Intersect two planes into a line (meet). Returns a normalized line.
    pub fn plane_plane_intersection(&self, other: &Self, epsilon: f32) -> Result<Self, GaError> {
        let line = self.meet(other)?;
        line.normalize_line(epsilon)
    }

    /// Intersect a plane and a line into an affine point.
    pub fn plane_line_intersection(&self, line: &Self, epsilon: f32) -> Result<Self, GaError> {
        validate_epsilon(epsilon)?;
        let point = self.meet(line)?;
        match point.extract_point(epsilon) {
            Ok(_) => Ok(point),
            Err(GaError::DegeneratePoint) => Err(GaError::NoIntersection),
            Err(err) => Err(err),
        }
    }

    /// Intersect a line and a plane into an affine point.
    pub fn line_plane_intersection(&self, plane: &Self, epsilon: f32) -> Result<Self, GaError> {
        plane.plane_line_intersection(self, epsilon)
    }

    /// Intersect three planes into a point.
    pub fn point_from_planes(a: &Self, b: &Self, c: &Self, epsilon: f32) -> Result<Self, GaError> {
        let line = a.plane_plane_intersection(b, epsilon)?;
        c.plane_line_intersection(&line, epsilon)
    }

    /// Signed distance from an affine point to a plane.
    ///
    /// The plane is interpreted as `a*x+b*y+c*z+d=0`. The result is signed by
    /// the plane normal and scaled by the normal length (use normalized planes
    /// for Euclidean distance).
    pub fn point_plane_signed_distance(&self, plane: &Self, epsilon: f32) -> Result<f32, GaError> {
        validate_epsilon(epsilon)?;
        let point = self.extract_point(epsilon)?;
        let [a, b, c, d] = plane.extract_plane()?;
        let normal_norm = Self::vector_norm3([f64::from(a), f64::from(b), f64::from(c)]);
        if !normal_norm.is_finite() || normal_norm <= f64::from(epsilon) {
            return Err(GaError::DegeneratePlane);
        }
        let value = f64::from(a) * f64::from(point[0])
            + f64::from(b) * f64::from(point[1])
            + f64::from(c) * f64::from(point[2])
            + f64::from(d);
        checked_f32(value / normal_norm)
    }

    /// Euclidean distance from an affine point to a plane.
    pub fn point_plane_distance(&self, plane: &Self, epsilon: f32) -> Result<f32, GaError> {
        Ok(self.point_plane_signed_distance(plane, epsilon)?.abs())
    }

    /// Project an affine point orthogonally onto a plane.
    pub fn project_point_to_plane(&self, plane: &Self, epsilon: f32) -> Result<Self, GaError> {
        let point = self.extract_point(epsilon)?;
        let [a, b, c, d] = Self::normalize_plane_coeffs(plane.extract_plane()?, epsilon)?;
        let signed = f64::from(a) * f64::from(point[0])
            + f64::from(b) * f64::from(point[1])
            + f64::from(c) * f64::from(point[2])
            + f64::from(d);
        let x = checked_f32(f64::from(point[0]) - signed * f64::from(a))?;
        let y = checked_f32(f64::from(point[1]) - signed * f64::from(b))?;
        let z = checked_f32(f64::from(point[2]) - signed * f64::from(c))?;
        Self::point(x, y, z)
    }

    /// Reflect an affine point across a plane.
    pub fn reflect_point_across_plane(&self, plane: &Self, epsilon: f32) -> Result<Self, GaError> {
        let point = self.extract_point(epsilon)?;
        let [a, b, c, d] = Self::normalize_plane_coeffs(plane.extract_plane()?, epsilon)?;
        let signed = f64::from(a) * f64::from(point[0])
            + f64::from(b) * f64::from(point[1])
            + f64::from(c) * f64::from(point[2])
            + f64::from(d);
        let x = checked_f32(f64::from(point[0]) - 2.0 * signed * f64::from(a))?;
        let y = checked_f32(f64::from(point[1]) - 2.0 * signed * f64::from(b))?;
        let z = checked_f32(f64::from(point[2]) - 2.0 * signed * f64::from(c))?;
        Self::point(x, y, z)
    }

    /// Angle between two plane normals in radians (`0..=pi`).
    pub fn plane_plane_angle(&self, other: &Self, epsilon: f32) -> Result<f32, GaError> {
        validate_epsilon(epsilon)?;
        let a = self.plane_normal();
        let b = other.plane_normal();
        let na = Self::vector_norm3([f64::from(a[0]), f64::from(a[1]), f64::from(a[2])]);
        let nb = Self::vector_norm3([f64::from(b[0]), f64::from(b[1]), f64::from(b[2])]);
        if na <= f64::from(epsilon) || nb <= f64::from(epsilon) {
            return Err(GaError::DegeneratePlane);
        }
        let dot = (f64::from(a[0]) * f64::from(b[0])
            + f64::from(a[1]) * f64::from(b[1])
            + f64::from(a[2]) * f64::from(b[2]))
            / (na * nb);
        let clamped = dot.clamp(-1.0, 1.0);
        checked_f32(clamped.acos())
    }

    /// Intersect a ray (`origin + t * direction`, `t >= 0`) with a plane.
    ///
    /// Returns `(point, t)`. Parallel rays or intersections behind the origin
    /// return [`GaError::NoIntersection`]. Degenerate direction/plane or
    /// non-finite inputs return typed errors.
    pub fn ray_plane_intersection(
        origin: [f32; 3],
        direction: [f32; 3],
        plane: &Self,
        epsilon: f32,
    ) -> Result<(Self, f32), GaError> {
        validate_epsilon(epsilon)?;
        if origin.iter().any(|v| !v.is_finite()) || direction.iter().any(|v| !v.is_finite()) {
            return Err(GaError::NonFinite);
        }
        let [a, b, c, d] = plane.extract_plane()?;
        let denom = f64::from(a) * f64::from(direction[0])
            + f64::from(b) * f64::from(direction[1])
            + f64::from(c) * f64::from(direction[2]);
        if !denom.is_finite() || denom.abs() <= f64::from(epsilon) {
            return Err(GaError::NoIntersection);
        }
        let numer = -(f64::from(a) * f64::from(origin[0])
            + f64::from(b) * f64::from(origin[1])
            + f64::from(c) * f64::from(origin[2])
            + f64::from(d));
        let t = numer / denom;
        if !t.is_finite() || t < -f64::from(epsilon) {
            return Err(GaError::NoIntersection);
        }
        let t = if t < 0.0 { 0.0 } else { t };
        let p = [
            checked_f32(f64::from(origin[0]) + t * f64::from(direction[0]))?,
            checked_f32(f64::from(origin[1]) + t * f64::from(direction[1]))?,
            checked_f32(f64::from(origin[2]) + t * f64::from(direction[2]))?,
        ];
        Ok((Self::point(p[0], p[1], p[2])?, checked_f32(t)?))
    }

    /// Intersect a segment `[a, b]` with a plane.
    ///
    /// Returns `(point, t)` where `point = a + t*(b-a)`, `t` in `[0,1]`.
    /// Parallel/non-intersecting segments return [`GaError::NoIntersection`].
    pub fn segment_plane_intersection(
        start: [f32; 3],
        end: [f32; 3],
        plane: &Self,
        epsilon: f32,
    ) -> Result<(Self, f32), GaError> {
        validate_epsilon(epsilon)?;
        let dir = [end[0] - start[0], end[1] - start[1], end[2] - start[2]];
        let (point, t) = Self::ray_plane_intersection(start, dir, plane, epsilon)?;
        if f64::from(t) > 1.0 + f64::from(epsilon) {
            return Err(GaError::NoIntersection);
        }
        let t = if t > 1.0 { 1.0 } else { t };
        Ok((point, t))
    }

    /// Distance from an affine point to a line.
    pub fn point_line_distance(point: [f32; 3], line: &Self, epsilon: f32) -> Result<f32, GaError> {
        validate_epsilon(epsilon)?;
        if point.iter().any(|v| !v.is_finite()) {
            return Err(GaError::NonFinite);
        }
        let dir = line.line_direction();
        let dir_norm =
            Self::vector_norm3([f64::from(dir[0]), f64::from(dir[1]), f64::from(dir[2])]);
        if !dir_norm.is_finite() || dir_norm <= f64::from(epsilon) {
            return Err(GaError::DegenerateLine);
        }
        // Use moment: m = p0 x d for a point p0 on line, with d = direction.
        // distance(point, line) = ||(point - p0) x d|| / ||d|| = ||point x d - m|| / ||d||.
        let m = line.line_moment();
        let px = f64::from(point[0]);
        let py = f64::from(point[1]);
        let pz = f64::from(point[2]);
        let dx = f64::from(dir[0]);
        let dy = f64::from(dir[1]);
        let dz = f64::from(dir[2]);
        let cx = py * dz - pz * dy - f64::from(m[0]);
        let cy = pz * dx - px * dz - f64::from(m[1]);
        let cz = px * dy - py * dx - f64::from(m[2]);
        checked_f32(Self::vector_norm3([cx, cy, cz]) / dir_norm)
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

/// Rotational dual-quaternion part `q_r = (x, y, z, w)` in quaternion
/// coordinates, using the same basis mapping as [`Motor::to_quaternion`]:
/// `x = -e23`, `y = e13`, `z = -e12`, `w = scalar`.
fn motor_rotor_quaternion(coeffs: &[f32; 16]) -> [f64; 4] {
    [
        -f64::from(coeffs[6]),
        f64::from(coeffs[5]),
        -f64::from(coeffs[3]),
        f64::from(coeffs[0]),
    ]
}

/// Dual dual-quaternion part `q_d = (x, y, z, w)` in quaternion coordinates:
/// `x = e1e0`, `y = e2e0`, `z = e3e0`, `w = e1230`.
///
/// Under this embedding `e1e0 -> ε i`, `e2e0 -> ε j`, `e3e0 -> ε k`, and
/// `e1230 -> ε`, so a pure translation `T = 1 + 0.5*(tx*e1e0 + ty*e2e0 +
/// tz*e3e0)` maps to `q_r = (0, 0, 0, 1)` and
/// `q_d = 0.5*(tx, ty, tz, 0)`.
fn motor_dual_quaternion(coeffs: &[f32; 16]) -> [f64; 4] {
    [
        f64::from(coeffs[9]),
        f64::from(coeffs[10]),
        f64::from(coeffs[12]),
        f64::from(coeffs[15]),
    ]
}

fn quaternion_dot4(lhs: &[f64; 4], rhs: &[f64; 4]) -> f64 {
    lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2] + lhs[3] * rhs[3]
}

/// Principal screw logarithm of a unit motor as `f64` bivector coefficients.
///
/// Returns the grade-2 bivector `B` whose exponential (the closed form in
/// [`Motor::from_bivector`]) reproduces `motor` up to the irrelevant overall
/// versor sign, i.e. `exp(B) = motor` or `exp(B) = -motor`; both represent the
/// same rigid transform. The eight even coefficients are used as follows:
///
/// - The rotor is read in `(x, y, z, w)` quaternion order with the basis
///   mapping of [`Motor::to_quaternion`], divided by its norm `L`, and the
///   shortest arc is selected by negating the rotor **and** the dual part
///   when the scalar part `w` is negative, so the resulting rotation never
///   exceeds `PI` radians (OQ-02 "short arc"). The rotation vector is
///   `atan2(rho, w) * v / rho` with `rho = |v|`, mapped back to the spatial
///   bivector as `e12 = -z`, `e13 = y`, `e23 = -x`.
/// - The dual part uses the Study representation
///   `q_p = (e1230, e1e0, e2e0, e3e0)` in `(scalar, vector)` order divided by
///   `L`: the ideal components of `B` are the vector part of
///   `q_p * conj(q_r)`, computed in `f64`; the scalar part of that product is
///   the Study product `⟨q_r, q_p⟩`, which is analytically zero for a unit
///   motor and is discarded.
///
/// Precondition: `motor` is a finite, even, unit conformal motor (as
/// produced by [`Motor::compose`]); this private helper does not revalidate.
/// Returns [`GaError::DegenerateMotor`] when the rotor norm is not greater
/// than [`EPSILON`], and [`GaError::NonFinite`] if a computed coefficient is
/// not finite. Deterministic and allocation-free.
fn motor_screw_log_coeffs(motor: &Motor) -> Result<[f64; 16], GaError> {
    let mut s = f64::from(motor.mv.coeffs[0]);
    let mut b12 = f64::from(motor.mv.coeffs[3]);
    let mut b13 = f64::from(motor.mv.coeffs[5]);
    let mut b23 = f64::from(motor.mv.coeffs[6]);
    let mut d1 = f64::from(motor.mv.coeffs[9]);
    let mut d2 = f64::from(motor.mv.coeffs[10]);
    let mut d3 = f64::from(motor.mv.coeffs[12]);
    let mut p = f64::from(motor.mv.coeffs[15]);
    // Shortest-arc branch: -motor is the same rigid transform.
    if s < 0.0 {
        s = -s;
        b12 = -b12;
        b13 = -b13;
        b23 = -b23;
        d1 = -d1;
        d2 = -d2;
        d3 = -d3;
        p = -p;
    }
    let r2 = b12 * b12 + b13 * b13 + b23 * b23;
    let r = r2.sqrt();
    if !r.is_finite() || !s.is_finite() {
        return Err(GaError::NonFinite);
    }
    let mut coeffs = [0.0f64; 16];
    if r <= 1.0e-8 {
        if s.abs() <= f64::from(EPSILON) {
            return Err(GaError::DegenerateMotor);
        }
        let inv = 1.0 / s;
        coeffs[9] = d1 * inv;
        coeffs[10] = d2 * inv;
        coeffs[12] = d3 * inv;
    } else {
        let ha = r.atan2(s);
        let b_factor = ha / r;
        // Invert from_bivector for the screw: given motor spatial/ideal/pseudo,
        // recover bivector ideal B_i. Forward (r_log=ha): spatial=d0*B_s,
        // ideal=d0*B_i + c_pitch*d1c*(e0123*B_s), pseudo=c_pitch*c1.
        let sin_ha = ha.sin();
        let cos_ha = ha.cos();
        let d0 = sin_ha / ha;
        let c1 = sin_ha / (2.0 * ha);
        let ha2 = ha * ha;
        let d1c = (sin_ha - ha * cos_ha) / (2.0 * ha * ha2);
        if !d0.is_finite()
            || !c1.is_finite()
            || !d1c.is_finite()
            || d0.abs() <= f64::from(EPSILON)
            || c1.abs() <= f64::from(EPSILON)
        {
            return Err(GaError::DegenerateMotor);
        }
        let c_pitch = p / c1;
        // e0123 * B_s_log gives ideal components (-b23_log, b13_log, -b12_log)
        let bs12 = b_factor * b12;
        let bs13 = b_factor * b13;
        let bs23 = b_factor * b23;
        let e0123_bs_e1e0 = -bs23;
        let e0123_bs_e2e0 = bs13;
        let e0123_bs_e3e0 = -bs12;
        coeffs[3] = bs12;
        coeffs[5] = bs13;
        coeffs[6] = bs23;
        coeffs[9] = (d1 - c_pitch * d1c * e0123_bs_e1e0) / d0;
        coeffs[10] = (d2 - c_pitch * d1c * e0123_bs_e2e0) / d0;
        coeffs[12] = (d3 - c_pitch * d1c * e0123_bs_e3e0) / d0;
    }
    for &value in &coeffs {
        if !value.is_finite() {
            return Err(GaError::NonFinite);
        }
    }
    Ok(coeffs)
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

    /// Construct a motor from exact even coefficients without renormalising.
    ///
    /// This is the lossless persistence counterpart of
    /// [`Self::from_multivector`]: it validates that every coefficient is
    /// finite, odd-grade components are zero, and `M * reverse(M)` is within
    /// `1e-3` of the scalar identity before storing the coefficients verbatim.
    /// Valid motors that already satisfy the skeleton unit-check tolerance are
    /// therefore preserved bit-for-bit, while scaled or degenerate motors are
    /// rejected. Native asset codecs use this constructor so a JSON round trip
    /// preserves exact SDK motor coefficients.
    pub fn from_coefficients(coeffs: [f32; 16]) -> Result<Self, GaError> {
        let mv = Pga3d::from_coefficients(coeffs)?;
        if !is_even_multivector(&mv) {
            return Err(GaError::InvalidMotor);
        }
        let product = mv.geometric_product(&mv.reverse())?;
        let tolerance = 1.0e-3_f64 * mv.norm_squared().max(1.0);
        let scalar = f64::from(product.coeffs[0]);
        if !scalar.is_finite() || scalar <= f64::from(EPSILON) {
            return Err(GaError::DegenerateMotor);
        }
        if (scalar - 1.0).abs() > tolerance {
            return Err(GaError::InvalidMotor);
        }
        for &value in product.coeffs.iter().skip(1) {
            if f64::from(value.abs()) > tolerance {
                return Err(GaError::InvalidMotor);
            }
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
        let normalized = pga3d_from_f64_accumulator(&acc)?;
        Self::from_unit_even(normalized)
    }

    /// Project an arbitrary even `PGA3D` multivector onto the unit-motor
    /// manifold by dual-quaternion normalisation (PGA-DQS, ADR-014/OQ-01).
    ///
    /// The even `PGA3D` coefficients are identified with a dual quaternion
    /// `q = q_r + ε q_d` (Study representation):
    ///
    /// ```text
    /// q_r = (-e23, e13, -e12, scalar)   // (x, y, z, w), as `to_quaternion`
    /// q_d = ( e1e0, e2e0, e3e0, e1230 ) // (x, y, z, w)
    /// ```
    ///
    /// For a raw linear combination `B = Σ w_i M_i` of rigid motors the unit
    /// conditions `||q_r|| = 1` and `⟨q_r, q_d⟩ = 0` (Study condition) are
    /// generally violated. [`Motor::normalize`] cannot be used for this: it
    /// requires `M * reverse(M)` to be a scalar and rejects such raw sums.
    /// This projection instead computes, with `len = ||q_r||`:
    ///
    /// ```text
    /// q_r' = q_r / len
    /// q_d' = (q_d - q_r' * ⟨q_r', q_d⟩) / len
    /// ```
    ///
    /// so that `||q_r'|| = 1` and `⟨q_r', q_d'⟩ = 0`, and reassembles the
    /// eight even coefficients (all odd coefficients are zero). Scaling the
    /// input by any nonzero finite factor produces the same rigid transform
    /// (with all eight coefficients negated for a negative factor).
    ///
    /// Returns [`GaError::NonFinite`] if a coefficient is non-finite or a
    /// projected coefficient overflows `f32`, [`GaError::InvalidMotor`] if any
    /// odd-grade coefficient is non-zero, and [`GaError::DegenerateMotor`] if
    /// `||q_r|| <= EPSILON`. The operation is deterministic and allocation-free.
    pub fn project_unit(mv: &Pga3d) -> Result<Self, GaError> {
        mv.validate()?;
        if !is_even_multivector(mv) {
            return Err(GaError::InvalidMotor);
        }
        let qr = motor_rotor_quaternion(mv.coefficients());
        let qd = motor_dual_quaternion(mv.coefficients());
        let length = quaternion_dot4(&qr, &qr).sqrt();
        if !length.is_finite() {
            return Err(GaError::NonFinite);
        }
        if length <= f64::from(EPSILON) {
            return Err(GaError::DegenerateMotor);
        }
        let inverse = 1.0 / length;
        let mut qr_unit = [0.0f64; 4];
        let mut index = 0;
        while index < 4 {
            qr_unit[index] = qr[index] * inverse;
            index += 1;
        }
        let projection = quaternion_dot4(&qr_unit, &qd);
        let mut qd_unit = [0.0f64; 4];
        index = 0;
        while index < 4 {
            qd_unit[index] = (qd[index] - qr_unit[index] * projection) * inverse;
            index += 1;
        }
        let mut coeffs = [0.0f32; 16];
        coeffs[0] = checked_f32(qr_unit[3])?;
        coeffs[6] = checked_f32(-qr_unit[0])?;
        coeffs[5] = checked_f32(qr_unit[1])?;
        coeffs[3] = checked_f32(-qr_unit[2])?;
        coeffs[9] = checked_f32(qd_unit[0])?;
        coeffs[10] = checked_f32(qd_unit[1])?;
        coeffs[12] = checked_f32(qd_unit[2])?;
        coeffs[15] = checked_f32(qd_unit[3])?;
        let projected = Pga3d::from_coefficients(coeffs)?;
        Self::from_unit_even(projected)
    }

    /// Project this motor's even multivector onto the unit-motor manifold
    /// using dual-quaternion normalisation.
    ///
    /// Equivalent to `Motor::project_unit(self.multivector())`; see
    /// [`Motor::project_unit`] for the formulas, the Study condition, the
    /// error contract, and why [`Motor::normalize`] is not suitable for raw
    /// blended motors. For a motor that is already a unit rigid motor this
    /// reproduces the same transform; it is also valid for a scaled motor
    /// representation built by linear combination.
    pub fn normalize_unit(&self) -> Result<Self, GaError> {
        Self::project_unit(&self.mv)
    }

    /// Blend rigid motors by dual-quaternion skinning (PGA-DQS, OQ-01).
    ///
    /// Each influence is a `(Motor, weight)` pair. Validation is performed
    /// before any arithmetic: the slice must not be empty, every motor must be
    /// finite and even, every weight must be finite and non-negative, and the
    /// weight sum must exceed `EPSILON`. Non-finite weights or motors return
    /// [`GaError::NonFinite`]; empty input, negative weights, or a zero/tiny
    /// weight sum return [`GaError::DegenerateMotor`]; odd motor components
    /// return [`GaError::InvalidMotor`]. Zero-weight influences are ignored.
    /// Weights are normalised internally (`w_i / Σ w_j`), so any positive
    /// total weight (for example `2.0`) is accepted and yields the same result
    /// as the proportional sum-to-one weights.
    ///
    /// Determinism and sign alignment:
    /// 1. The reference motor is the influence with the largest weight; ties
    ///    choose the lowest slice index.
    /// 2. Each influence's rotational quaternion `q_r` is compared with the
    ///    reference via the 4D dot product `⟨q_r, q_r_ref⟩`. If it is negative,
    ///    all eight even coefficients of that motor are negated (`-M`
    ///    represents the same rigid transform). A zero dot product keeps the
    ///    current sign.
    /// 3. The eight even coefficients are summed as
    ///    `B = Σ w_i * aligned(M_i)` in an `f64` accumulator, converted with
    ///    checked `f32` conversion, and projected with [`Motor::normalize_unit`]
    ///    (unit `q_r` plus Study-orthogonal `q_d`).
    ///
    /// The result is deterministic for a fixed input order, has no allocations,
    /// and is the same rigid transform when an influence is replaced by its
    /// antipode (`-M`). As with any unit motor, the overall sign of the
    /// coefficients is not canonical: reversing the inputs with an exact
    /// maximum-weight tie and antipodal reference rotors may negate all
    /// coefficients while preserving the transform.
    pub fn blend(influences: &[(Motor, f32)]) -> Result<Self, GaError> {
        if influences.is_empty() {
            return Err(GaError::DegenerateMotor);
        }
        let mut weight_sum = 0.0f64;
        let mut reference_index = 0usize;
        let mut reference_weight = -1.0f64;
        for (index, &(motor, weight)) in influences.iter().enumerate() {
            if !weight.is_finite() {
                return Err(GaError::NonFinite);
            }
            if weight < 0.0 {
                return Err(GaError::DegenerateMotor);
            }
            motor.mv.validate()?;
            if !is_even_multivector(&motor.mv) {
                return Err(GaError::InvalidMotor);
            }
            let weight64 = f64::from(weight);
            weight_sum += weight64;
            if weight64 > reference_weight {
                reference_weight = weight64;
                reference_index = index;
            }
        }
        if !weight_sum.is_finite() {
            return Err(GaError::NonFinite);
        }
        if weight_sum <= f64::from(EPSILON) {
            return Err(GaError::DegenerateMotor);
        }
        let reference_qr = motor_rotor_quaternion(influences[reference_index].0.mv.coefficients());
        let mut accumulator = [0.0f64; 16];
        for &(motor, weight) in influences {
            let weight64 = f64::from(weight);
            if weight64 == 0.0 {
                continue;
            }
            let qr = motor_rotor_quaternion(motor.mv.coefficients());
            let alignment = quaternion_dot4(&qr, &reference_qr);
            let signed_weight = if alignment < 0.0 {
                -weight64 / weight_sum
            } else {
                weight64 / weight_sum
            };
            for &mask in &MOTOR_EVEN_MASKS {
                accumulator[mask] += signed_weight * f64::from(motor.mv.coefficients()[mask]);
            }
        }
        let raw = pga3d_from_f64_accumulator(&accumulator)?;
        Self { mv: raw }.normalize_unit()
    }

    /// Normalised linear interpolation (`nlerp`) between two rigid motors
    /// using dual-quaternion normalisation (OQ-02).
    ///
    /// This is an explicit GA/DQS interpolation path that does not use
    /// `Quaternion` or `Matrix4`. `other` is sign-aligned to `self` when the
    /// 4D dot product of their rotational quaternions is negative (antipodal
    /// input does not collapse to zero), then the eight even coefficients are
    /// combined as
    ///
    /// ```text
    /// B = (1 - t) * self + t * aligned(other)
    /// ```
    ///
    /// in `f64` and projected with [`Motor::normalize_unit`]. `t` must be
    /// finite (otherwise [`GaError::NonFinite`]); values outside `0..=1` are
    /// clamped to the closed interval, matching the defensive interpolation
    /// behaviour expected by animation callers. Endpoints reproduce the input
    /// transforms within floating-point tolerance (up to an overall sign of
    /// the motor coefficients, which does not change the rigid transform).
    ///
    /// Unlike [`Motor::slerp`] (which uses shortest-arc quaternion rotation
    /// plus linear world translation), this method blends the full dual
    /// quaternion, so translational and rotational parts are coupled exactly
    /// as in DQS. It is not constant-speed in rotation angle. Non-finite
    /// motor coefficients return [`GaError::NonFinite`], odd-grade components
    /// return [`GaError::InvalidMotor`], and a degenerate combination returns
    /// [`GaError::DegenerateMotor`]. Deterministic and allocation-free.
    pub fn nlerp(&self, other: &Self, t: f32) -> Result<Self, GaError> {
        if !t.is_finite() {
            return Err(GaError::NonFinite);
        }
        self.mv.validate()?;
        other.mv.validate()?;
        if !is_even_multivector(&self.mv) || !is_even_multivector(&other.mv) {
            return Err(GaError::InvalidMotor);
        }
        let t64 = f64::from(t.clamp(0.0, 1.0));
        let self_qr = motor_rotor_quaternion(self.mv.coefficients());
        let other_qr = motor_rotor_quaternion(other.mv.coefficients());
        let alignment = quaternion_dot4(&self_qr, &other_qr);
        let other_weight = if alignment < 0.0 { -t64 } else { t64 };
        let self_weight = 1.0 - t64;
        let mut accumulator = [0.0f64; 16];
        for &mask in &MOTOR_EVEN_MASKS {
            accumulator[mask] = self_weight * f64::from(self.mv.coefficients()[mask])
                + other_weight * f64::from(other.mv.coefficients()[mask]);
        }
        let raw = pga3d_from_f64_accumulator(&accumulator)?;
        Self { mv: raw }.normalize_unit()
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
        // Specialized PGA3D even-versor inverse:
        // for a valid motor M * reverse(M) is scalar s = <M * ~M>_0.
        // Compute s directly from even coefficients (no full 16x16 product).
        let c = self.mv.coeffs;
        // s = s0^2 + b12^2 + b13^2 + b23^2 (Euclidean bivector norms; e0 terms vanish in scalar)
        let scalar = f64::from(c[0]) * f64::from(c[0])
            + f64::from(c[3]) * f64::from(c[3])
            + f64::from(c[5]) * f64::from(c[5])
            + f64::from(c[6]) * f64::from(c[6]);
        let norm_sq = self.mv.norm_squared();
        let tolerance = MOTOR_CONFORMANCE_EPSILON * norm_sq.max(1.0);
        // Validate versor condition using Study/norm relation: scalar of M*~M must dominate and be finite.
        // Also ensure no odd leakage and that ideal part is consistent by checking full product only in debug? No.
        // Keep contract: reject invalid motors. We validate by checking pseudoscalar/Study residual via direct terms:
        // M*~M for even PGA motor has scalar and e0123 (pseudoscalar) components: p = 2*(s0*p - b12*d3 + b13*d2 - b23*d1).
        let pseudo = 2.0
            * (f64::from(c[0]) * f64::from(c[15]) - f64::from(c[3]) * f64::from(c[12])
                + f64::from(c[5]) * f64::from(c[10])
                - f64::from(c[6]) * f64::from(c[9]));
        if pseudo.abs() > tolerance {
            // Fallback to full check for non-Study-conformant even multivectors.
            let reverse = self.reverse();
            let product = self.mv.geometric_product(&reverse.mv)?;
            let mut mask = 1;
            while mask < 16 {
                if f64::from(product.coeffs[mask].abs()) > tolerance {
                    return Err(GaError::InvalidMotor);
                }
                mask += 1;
            }
            let s2 = f64::from(product.coeffs[0]);
            if !s2.is_finite() || s2.abs() <= f64::from(EPSILON) {
                return Err(GaError::DegenerateMotor);
            }
            let inv = 1.0 / s2;
            let mut acc = [0.0f64; 16];
            let mut index = 0;
            while index < 16 {
                acc[index] = f64::from(reverse.mv.coeffs[index]) * inv;
                index += 1;
            }
            let mv = pga3d_from_f64_accumulator(&acc)?;
            return Self::from_unit_even(mv);
        }
        if !scalar.is_finite() || scalar.abs() <= f64::from(EPSILON) {
            return Err(GaError::DegenerateMotor);
        }
        let inverse = 1.0 / scalar;
        let mut out = [0.0f32; 16];
        // reverse of even motor: scalar same, bivectors negated, pseudoscalar same
        out[0] = checked_f32(f64::from(c[0]) * inverse)?;
        out[3] = checked_f32(-f64::from(c[3]) * inverse)?;
        out[5] = checked_f32(-f64::from(c[5]) * inverse)?;
        out[6] = checked_f32(-f64::from(c[6]) * inverse)?;
        out[9] = checked_f32(-f64::from(c[9]) * inverse)?;
        out[10] = checked_f32(-f64::from(c[10]) * inverse)?;
        out[12] = checked_f32(-f64::from(c[12]) * inverse)?;
        out[15] = checked_f32(f64::from(c[15]) * inverse)?;
        let mv = Pga3d::from_coefficients(out)?;
        Self::from_unit_even(mv)
    }

    /// Compose two motors (`self` after `rhs`): `self * rhs`.
    ///
    /// The result is normalised to preserve unit-motor invariants.
    pub fn compose(&self, rhs: &Self) -> Result<Self, GaError> {
        // Specialized even-even PGA3D product (8 non-zero grades per motor).
        // Coeff layout: [s, _, _, e12, _, e13, e23, _, _, e1e0, e2e0, _, e3e0, _, _, e1230]
        let a = self.mv.coeffs;
        let b = rhs.mv.coeffs;
        let (a0, a12, a13, a23, a1e0, a2e0, a3e0, a0123) = (
            f64::from(a[0]),
            f64::from(a[3]),
            f64::from(a[5]),
            f64::from(a[6]),
            f64::from(a[9]),
            f64::from(a[10]),
            f64::from(a[12]),
            f64::from(a[15]),
        );
        let (b0, b12, b13, b23, b1e0, b2e0, b3e0, b0123) = (
            f64::from(b[0]),
            f64::from(b[3]),
            f64::from(b[5]),
            f64::from(b[6]),
            f64::from(b[9]),
            f64::from(b[10]),
            f64::from(b[12]),
            f64::from(b[15]),
        );

        // Scalar: s0*s0' - e12*e12' - e13*e13' - e23*e23'
        let s = a0 * b0 - a12 * b12 - a13 * b13 - a23 * b23;
        // e12
        let e12 = a0 * b12 + a12 * b0 - a13 * b23 + a23 * b13;
        // e13
        let e13 = a0 * b13 + a12 * b23 + a13 * b0 - a23 * b12;
        // e23
        let e23 = a0 * b23 - a12 * b13 + a13 * b12 + a23 * b0;
        // e1e0
        let e1e0 = a0 * b1e0 + a12 * b2e0 + a13 * b3e0 - a23 * b0123 + a1e0 * b0
            - a2e0 * b12
            - a3e0 * b13
            - a0123 * b23;
        // e2e0
        let e2e0 = a0 * b2e0 - a12 * b1e0 + a13 * b0123 + a23 * b3e0 + a1e0 * b12 + a2e0 * b0
            - a3e0 * b23
            + a0123 * b13;
        // e3e0
        let e3e0 =
            a0 * b3e0 - a12 * b0123 - a13 * b1e0 - a23 * b2e0 + a1e0 * b13 + a2e0 * b23 + a3e0 * b0
                - a0123 * b12;
        // e0123 (pseudoscalar)
        let e0123 = a0 * b0123 + a12 * b3e0 - a13 * b2e0 + a23 * b1e0 + a1e0 * b23 - a2e0 * b13
            + a3e0 * b12
            + a0123 * b0;

        let mut coeffs = [0.0f32; 16];
        coeffs[0] = checked_f32(s)?;
        coeffs[3] = checked_f32(e12)?;
        coeffs[5] = checked_f32(e13)?;
        coeffs[6] = checked_f32(e23)?;
        coeffs[9] = checked_f32(e1e0)?;
        coeffs[10] = checked_f32(e2e0)?;
        coeffs[12] = checked_f32(e3e0)?;
        coeffs[15] = checked_f32(e0123)?;
        let mv = Pga3d { coeffs };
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
        // Specialized PGA3D rigid-motor point application:
        // p' = R*p*~R + t, where R is rotor (even, no e0) and t from dual part.
        // Uses only even coefficients (8) instead of two full 16x16 products.
        let c = self.mv.coeffs;
        let s = f64::from(c[0]);
        let b12 = f64::from(c[3]);
        let b13 = f64::from(c[5]);
        let b23 = f64::from(c[6]);
        // rotate point by rotor q = (s, -b23, b13, -b12) in (w,x,y,z)
        let qx = -b23;
        let qy = b13;
        let qz = -b12;
        let qw = s;
        let px = f64::from(point[0]);
        let py = f64::from(point[1]);
        let pz = f64::from(point[2]);
        // q * v * conj(q), v as pure quaternion
        let tx = 2.0 * (qy * pz - qz * py);
        let ty = 2.0 * (qz * px - qx * pz);
        let tz = 2.0 * (qx * py - qy * px);
        let rx = px + qw * tx + (qy * tz - qz * ty);
        let ry = py + qw * ty + (qz * tx - qx * tz);
        let rz = pz + qw * tz + (qx * ty - qy * tx);
        // translation t = 2 * (q_d * conj(q_r)).xyz
        let dxq = f64::from(c[9]);
        let dyq = f64::from(c[10]);
        let dzq = f64::from(c[12]);
        let dwq = f64::from(c[15]);
        let txv = 2.0 * (-dwq * qx + dxq * qw - dyq * qz + dzq * qy);
        let tyv = 2.0 * (-dwq * qy + dxq * qz + dyq * qw - dzq * qx);
        let tzv = 2.0 * (-dwq * qz - dxq * qy + dyq * qx + dzq * qw);
        Ok([
            checked_f32(rx + txv)?,
            checked_f32(ry + tyv)?,
            checked_f32(rz + tzv)?,
        ])
    }

    /// Apply the motor to a plane `a*x + b*y + c*z + d = 0`.
    ///
    /// Input/output are plane coefficients `[a, b, c, d]` in the same convention
    /// as [`Pga3d::plane`] / [`Pga3d::extract_plane`]. The normal is rotated by
    /// the motor's rotor and the offset is updated by the motor translation.
    /// Degenerate/non-finite inputs are rejected with typed errors.
    pub fn apply_plane(&self, plane: [f32; 4]) -> Result<[f32; 4], GaError> {
        if plane.iter().any(|value| !value.is_finite()) {
            return Err(GaError::NonFinite);
        }
        let c = self.mv.coeffs;
        let s = f64::from(c[0]);
        let b12 = f64::from(c[3]);
        let b13 = f64::from(c[5]);
        let b23 = f64::from(c[6]);
        let qx = -b23;
        let qy = b13;
        let qz = -b12;
        let qw = s;
        let nx = f64::from(plane[0]);
        let ny = f64::from(plane[1]);
        let nz = f64::from(plane[2]);
        let d = f64::from(plane[3]);
        // rotate normal
        let tx = 2.0 * (qy * nz - qz * ny);
        let ty = 2.0 * (qz * nx - qx * nz);
        let tz = 2.0 * (qx * ny - qy * nx);
        let rnx = nx + qw * tx + (qy * tz - qz * ty);
        let rny = ny + qw * ty + (qz * tx - qx * tz);
        let rnz = nz + qw * tz + (qx * ty - qy * tx);
        // translation vector
        let dxq = f64::from(c[9]);
        let dyq = f64::from(c[10]);
        let dzq = f64::from(c[12]);
        let dwq = f64::from(c[15]);
        let txv = 2.0 * (-dwq * qx + dxq * qw - dyq * qz + dzq * qy);
        let tyv = 2.0 * (-dwq * qy + dxq * qz + dyq * qw - dzq * qx);
        let tzv = 2.0 * (-dwq * qz - dxq * qy + dyq * qx + dzq * qw);
        // plane offset: d' = d - n' . t
        let dp = d - (rnx * txv + rny * tyv + rnz * tzv);
        Ok([
            checked_f32(rnx)?,
            checked_f32(rny)?,
            checked_f32(rnz)?,
            checked_f32(dp)?,
        ])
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
}

impl Pga3d {
    /// Sandwich transform `M * self * reverse(M)`.
    ///
    /// This is the general PGA3D motor sandwich. For hot paths prefer the
    /// specialized projections [`Motor::apply_point`] / [`Motor::apply_plane`],
    /// which use sparse rotor+translation formulas and avoid full 16x16 products.
    pub fn sandwich(&self, motor: &Motor) -> Result<Self, GaError> {
        motor.apply_multivector(self)
    }
}

impl Motor {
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

    /// Decoupled interpolation between two motors at parameter `t`.
    ///
    /// Backward-compatible 3Tone semantics (OQ-02): pure rotations use
    /// shortest-arc rotor/quaternion slerp, and for motors with translation the
    /// rotation is interpolated by the same shortest-arc rotor slerp while the
    /// world-space translation vector `p = M(0)` is linearly interpolated; the
    /// result is reconstructed as `translation(p) * rotation(q)`.
    ///
    /// This keeps every result a rigid unit motor and gives exact endpoints at
    /// `t = 0` and `t = 1`, but it is **not** an `SE(3)` screw geodesic:
    /// rotation and translation are decoupled in world space. For GA-native
    /// alternatives see [`Motor::nlerp`] (DQS linear blend + normalisation)
    /// and [`Motor::sclerp`] (constant-speed screw via `log`/`exp`).
    /// Non-finite `t` returns [`GaError::NonFinite`].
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

    /// Logarithm of a unit rigid motor as a bivector (screw coordinates).
    ///
    /// Returns a grade-2 multivector `B` such that [`Motor::from_bivector`]
    /// reproduces this motor up to the irrelevant overall sign. Pure rotations
    /// map to a spatial bivector (`e12,e13,e23`) with norm equal to half the
    /// rotation angle; pure translations map to an ideal bivector
    /// (`e1e0,e2e0,e3e0`) with translation coefficients; general rigid screws
    /// include both spatial and ideal parts.
    ///
    /// This is the GA-native inverse used by [`Motor::sclerp`] and does not use
    /// `Quaternion` or `Matrix4`. Non-finite or non-even inputs return
    /// [`GaError::NonFinite`] / [`GaError::InvalidMotor`]. Degenerate motors
    /// return [`GaError::DegenerateMotor`].
    pub fn log(&self) -> Result<Pga3d, GaError> {
        self.mv.validate()?;
        if !is_even_multivector(&self.mv) {
            return Err(GaError::InvalidMotor);
        }
        let coeffs = motor_screw_log_coeffs(self)?;
        let mut out = [0.0f32; 16];
        for &mask in &[3usize, 5, 6, 9, 10, 12, 15] {
            out[mask] = checked_f32(coeffs[mask])?;
        }
        Pga3d::from_coefficients(out)
    }

    /// Screw-linear interpolation (`sclerp`) between two rigid motors.
    ///
    /// Computes a constant-speed screw geodesic in `SE(3)` using GA-native
    /// `log`/`exp` on the relative motor:
    ///
    /// ```text
    /// delta = short_path(~self * other)
    /// result = self * exp(t * log(delta))
    /// ```
    ///
    /// where `short_path` flips the sign when rotor quaternions are antipodal
    /// (negative 4D dot), taking the shortest arc. `t` must be finite; values
    /// outside `0..=1` are clamped. Endpoints reproduce the input transforms
    /// (within floating-point tolerance, up to irrelevant overall sign).
    /// For pure translation this is linear; for pure rotation constant-speed;
    /// for a general screw it is constant-speed along the screw.
    ///
    /// This method does not use `Quaternion` or `Matrix4`. It differs from
    /// [`Motor::slerp`] (decoupled world-translation + rotor slerp) and from
    /// [`Motor::nlerp`] (DQS linear blend + normalisation, not constant-speed).
    /// Degenerate or non-finite inputs return a typed [`GaError`].
    pub fn sclerp(&self, other: &Self, t: f32) -> Result<Self, GaError> {
        if !t.is_finite() {
            return Err(GaError::NonFinite);
        }
        let t = t.clamp(0.0, 1.0);
        self.mv.validate()?;
        other.mv.validate()?;
        if !is_even_multivector(&self.mv) || !is_even_multivector(&other.mv) {
            return Err(GaError::InvalidMotor);
        }
        if t == 0.0 {
            return self.normalize();
        }
        if t == 1.0 {
            return other.normalize();
        }
        let mut delta = self.reverse().compose(other)?;
        let self_qr = motor_rotor_quaternion(self.mv.coefficients());
        let other_qr = motor_rotor_quaternion(other.mv.coefficients());
        if quaternion_dot4(&self_qr, &other_qr) < 0.0 {
            let mut coeffs = [0.0f32; 16];
            let mut i = 0usize;
            while i < 16 {
                coeffs[i] = -delta.mv.coeffs[i];
                i += 1;
            }
            delta = Self::from_unit_even(Pga3d::from_coefficients(coeffs)?)?;
        }
        let log_delta = delta.log()?;
        let mut scaled = [0.0f32; 16];
        let t64 = f64::from(t);
        for &mask in &[3usize, 5, 6, 9, 10, 12] {
            scaled[mask] = checked_f32(f64::from(log_delta.coeffs[mask]) * t64)?;
        }
        let step = Self::from_bivector(Pga3d::from_coefficients(scaled)?)?;
        self.compose(&step)?.normalize()
    }
}

/// Unit rotation rotor in `PGA3D` (scalar + spatial bivectors `e12,e13,e23`).
///
/// GA-native rotation primitive (no translation/ideal/pseudoscalar). Equivalent
/// to the rotational part of a [`Motor`] and convertible to/from a pure-rotation
/// [`Motor`]. Coefficient layout matches [`Motor`]/[`Pga3d`]:
/// `s = scalar`, `b12 = e12`, `b13 = e13`, `b23 = e23`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rotor {
    s: f32,
    b12: f32,
    b13: f32,
    b23: f32,
}

impl Rotor {
    /// Identity rotor (no rotation).
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            s: 1.0,
            b12: 0.0,
            b13: 0.0,
            b23: 0.0,
        }
    }

    /// Construct from raw coefficients and normalise to a unit rotor.
    pub fn from_coefficients(s: f32, b12: f32, b13: f32, b23: f32) -> Result<Self, GaError> {
        if !s.is_finite() || !b12.is_finite() || !b13.is_finite() || !b23.is_finite() {
            return Err(GaError::NonFinite);
        }
        let norm2 = f64::from(s) * f64::from(s)
            + f64::from(b12) * f64::from(b12)
            + f64::from(b13) * f64::from(b13)
            + f64::from(b23) * f64::from(b23);
        let norm = norm2.sqrt();
        if !norm.is_finite() || norm <= f64::from(EPSILON) {
            return Err(GaError::DegenerateNorm);
        }
        let inv = 1.0 / norm;
        Ok(Self {
            s: checked_f32(f64::from(s) * inv)?,
            b12: checked_f32(f64::from(b12) * inv)?,
            b13: checked_f32(f64::from(b13) * inv)?,
            b23: checked_f32(f64::from(b23) * inv)?,
        })
    }

    /// Right-handed rotation by `angle` radians around `axis`.
    pub fn from_axis_angle(axis: [f32; 3], angle: f32) -> Result<Self, GaError> {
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
        let half = f64::from(angle) * 0.5;
        let sin_half = half.sin() / length;
        let cos_half = half.cos();
        Self::from_coefficients(
            checked_f32(cos_half)?,
            checked_f32(-f64::from(axis[2]) * sin_half)?,
            checked_f32(f64::from(axis[1]) * sin_half)?,
            checked_f32(-f64::from(axis[0]) * sin_half)?,
        )
    }

    /// Scalar component.
    #[must_use]
    pub const fn scalar(&self) -> f32 {
        self.s
    }

    /// Spatial bivector components `(e12, e13, e23)`.
    #[must_use]
    pub const fn bivector(&self) -> [f32; 3] {
        [self.b12, self.b13, self.b23]
    }

    /// Convert to a pure-rotation [`Motor`].
    pub fn to_motor(&self) -> Result<Motor, GaError> {
        let mut coeffs = [0.0f32; 16];
        coeffs[0] = self.s;
        coeffs[3] = self.b12;
        coeffs[5] = self.b13;
        coeffs[6] = self.b23;
        Motor::from_unit_even(Pga3d::from_coefficients(coeffs)?)
    }

    /// Extract the rotational part of a rigid [`Motor`] as a unit rotor.
    pub fn from_motor(motor: &Motor) -> Result<Self, GaError> {
        motor.mv.validate()?;
        if !is_even_multivector(&motor.mv) {
            return Err(GaError::InvalidMotor);
        }
        Self::from_coefficients(
            motor.mv.coeffs[0],
            motor.mv.coeffs[3],
            motor.mv.coeffs[5],
            motor.mv.coeffs[6],
        )
    }

    /// Inverse/reverse rotor (`~R`).
    #[must_use]
    pub fn inverse(&self) -> Self {
        Self {
            s: self.s,
            b12: -self.b12,
            b13: -self.b13,
            b23: -self.b23,
        }
    }

    /// Compose rotations (`self` then `rhs`, same convention as
    /// [`Motor::compose`]).
    pub fn compose(&self, rhs: &Self) -> Result<Self, GaError> {
        let a = self.to_motor()?;
        let b = rhs.to_motor()?;
        Self::from_motor(&a.compose(&b)?)
    }

    /// Rotate a direction/vector by this rotor.
    pub fn apply_vector(&self, v: [f32; 3]) -> Result<[f32; 3], GaError> {
        self.to_motor()?.transform_direction(v)
    }

    fn dot4(&self, other: &Self) -> f64 {
        f64::from(self.s) * f64::from(other.s)
            + f64::from(self.b12) * f64::from(other.b12)
            + f64::from(self.b13) * f64::from(other.b13)
            + f64::from(self.b23) * f64::from(other.b23)
    }

    /// Normalised linear interpolation (`nlerp`) between two unit rotors.
    ///
    /// GA-native (no `Quaternion` type): aligns sign by 4D dot product,
    /// linearly blends coefficients in `f64`, then normalises. `t` must be
    /// finite; values outside `0..=1` are clamped. Not constant-speed.
    pub fn nlerp(&self, other: &Self, t: f32) -> Result<Self, GaError> {
        if !t.is_finite() {
            return Err(GaError::NonFinite);
        }
        let t64 = f64::from(t.clamp(0.0, 1.0));
        let sign = if self.dot4(other) < 0.0 { -1.0 } else { 1.0 };
        let w1 = 1.0 - t64;
        let w2 = t64 * sign;
        Self::from_coefficients(
            checked_f32(w1 * f64::from(self.s) + w2 * f64::from(other.s))?,
            checked_f32(w1 * f64::from(self.b12) + w2 * f64::from(other.b12))?,
            checked_f32(w1 * f64::from(self.b13) + w2 * f64::from(other.b13))?,
            checked_f32(w1 * f64::from(self.b23) + w2 * f64::from(other.b23))?,
        )
    }

    /// Spherical linear interpolation (`slerp`) between two unit rotors.
    ///
    /// GA-native (no `Quaternion` type): shortest-arc, constant angular speed.
    /// Antipodal/near-opposite rotors are sign-aligned. For very small angles
    /// falls back to [`Rotor::nlerp`] for numerical stability. `t` must be
    /// finite; values outside `0..=1` are clamped. Endpoints are exact.
    pub fn slerp(&self, other: &Self, t: f32) -> Result<Self, GaError> {
        if !t.is_finite() {
            return Err(GaError::NonFinite);
        }
        let t64 = f64::from(t.clamp(0.0, 1.0));
        let mut dot = self.dot4(other);
        let mut other = *other;
        if dot < 0.0 {
            dot = -dot;
            other = Self {
                s: -other.s,
                b12: -other.b12,
                b13: -other.b13,
                b23: -other.b23,
            };
        }
        let dot = dot.clamp(-1.0, 1.0);
        if dot > 0.999_999_5 {
            return self.nlerp(&other, t);
        }
        let theta = dot.acos();
        let sin_theta = theta.sin();
        if sin_theta.abs() <= 1.0e-12 {
            return self.nlerp(&other, t);
        }
        let w1 = ((1.0 - t64) * theta).sin() / sin_theta;
        let w2 = (t64 * theta).sin() / sin_theta;
        Self::from_coefficients(
            checked_f32(w1 * f64::from(self.s) + w2 * f64::from(other.s))?,
            checked_f32(w1 * f64::from(self.b12) + w2 * f64::from(other.b12))?,
            checked_f32(w1 * f64::from(self.b13) + w2 * f64::from(other.b13))?,
            checked_f32(w1 * f64::from(self.b23) + w2 * f64::from(other.b23))?,
        )
    }

    /// Approximate equality by coefficients.
    #[must_use]
    pub fn approx_eq(&self, other: &Self, epsilon: f32) -> bool {
        if !epsilon.is_finite() || epsilon < 0.0 {
            return false;
        }
        let e = f64::from(epsilon);
        (f64::from(self.s) - f64::from(other.s)).abs() <= e
            && (f64::from(self.b12) - f64::from(other.b12)).abs() <= e
            && (f64::from(self.b13) - f64::from(other.b13)).abs() <= e
            && (f64::from(self.b23) - f64::from(other.b23)).abs() <= e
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

/// Frustum represented by 6 planes in canonical order:
/// `[near, far, left, right, bottom, top]`.
///
/// Convention: a point is inside the frustum when its signed distance to each
/// plane is `>= -epsilon` (plane normals point inward). Planes should be
/// normalized for Euclidean distance tests.
#[derive(Clone, Debug, PartialEq)]
pub struct PgaFrustum {
    planes: [Pga3d; 6],
}

impl PgaFrustum {
    /// Create a frustum from 6 planes in canonical order
    /// `[near, far, left, right, bottom, top]`.
    pub fn from_planes(planes: [Pga3d; 6]) -> Self {
        Self { planes }
    }

    /// Returns the frustum planes in canonical order.
    pub fn planes(&self) -> &[Pga3d; 6] {
        &self.planes
    }

    /// Returns true when the point is inside or on all planes.
    pub fn contains_point(&self, point: [f32; 3], epsilon: f32) -> Result<bool, GaError> {
        validate_epsilon(epsilon)?;
        let p = Pga3d::point(point[0], point[1], point[2])?;
        let mut i = 0usize;
        while i < 6 {
            let d = p.point_plane_signed_distance(&self.planes[i], epsilon)?;
            if d < -epsilon {
                return Ok(false);
            }
            i += 1;
        }
        Ok(true)
    }

    /// Classifies a sphere against the frustum.
    pub fn classify_sphere(
        &self,
        center: [f32; 3],
        radius: f32,
        epsilon: f32,
    ) -> Result<FrustumContainment, GaError> {
        validate_epsilon(epsilon)?;
        if !radius.is_finite() || radius < 0.0 || center.iter().any(|v| !v.is_finite()) {
            return Err(GaError::NonFinite);
        }
        let p = Pga3d::point(center[0], center[1], center[2])?;
        let mut fully_inside = true;
        let mut i = 0usize;
        while i < 6 {
            let d = p.point_plane_signed_distance(&self.planes[i], epsilon)?;
            if d < -radius - epsilon {
                return Ok(FrustumContainment::Outside);
            }
            if d < radius - epsilon {
                fully_inside = false;
            }
            i += 1;
        }
        Ok(if fully_inside {
            FrustumContainment::Inside
        } else {
            FrustumContainment::Intersecting
        })
    }

    /// Returns true when a sphere intersects or is inside the frustum.
    pub fn intersects_sphere(
        &self,
        center: [f32; 3],
        radius: f32,
        epsilon: f32,
    ) -> Result<bool, GaError> {
        Ok(self.classify_sphere(center, radius, epsilon)? != FrustumContainment::Outside)
    }

    /// Classifies an axis-aligned bounding box against the frustum.
    pub fn classify_aabb(
        &self,
        min: [f32; 3],
        max: [f32; 3],
        epsilon: f32,
    ) -> Result<FrustumContainment, GaError> {
        validate_epsilon(epsilon)?;
        if min.iter().any(|v| !v.is_finite()) || max.iter().any(|v| !v.is_finite()) {
            return Err(GaError::NonFinite);
        }
        if min[0] > max[0] || min[1] > max[1] || min[2] > max[2] {
            return Err(GaError::NonFinite);
        }
        let mut fully_inside = true;
        let mut i = 0usize;
        while i < 6 {
            let plane = self.planes[i].extract_plane()?;
            let n = [plane[0], plane[1], plane[2]];
            let mut p = [min[0], min[1], min[2]];
            let mut npt = [max[0], max[1], max[2]];
            let mut axis = 0usize;
            while axis < 3 {
                if n[axis] >= 0.0 {
                    p[axis] = max[axis];
                    npt[axis] = min[axis];
                }
                axis += 1;
            }
            let p_point = Pga3d::point(p[0], p[1], p[2])?;
            let n_point = Pga3d::point(npt[0], npt[1], npt[2])?;
            let dp = p_point.point_plane_signed_distance(&self.planes[i], epsilon)?;
            if dp < -epsilon {
                return Ok(FrustumContainment::Outside);
            }
            let dn = n_point.point_plane_signed_distance(&self.planes[i], epsilon)?;
            if dn < -epsilon {
                fully_inside = false;
            }
            i += 1;
        }
        Ok(if fully_inside {
            FrustumContainment::Inside
        } else {
            FrustumContainment::Intersecting
        })
    }
}

/// Frustum containment classification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FrustumContainment {
    /// Frustum does not intersect the object.
    Outside,
    /// Frustum partially intersects the object.
    Intersecting,
    /// Object is fully inside the frustum.
    Inside,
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

    fn raw_motor(coeffs: [f32; 16]) -> Motor {
        Motor {
            mv: Pga3d { coeffs },
        }
    }

    fn motor_negated(motor: &Motor) -> Motor {
        let mut coeffs = [0.0f32; 16];
        for mask in MOTOR_EVEN_MASKS {
            coeffs[mask] = -motor.coefficients()[mask];
        }
        raw_motor(coeffs)
    }

    fn test_dq_parts(motor: &Motor) -> ([f64; 4], [f64; 4]) {
        let coeffs = motor.coefficients();
        (
            [
                -f64::from(coeffs[6]),
                f64::from(coeffs[5]),
                -f64::from(coeffs[3]),
                f64::from(coeffs[0]),
            ],
            [
                f64::from(coeffs[9]),
                f64::from(coeffs[10]),
                f64::from(coeffs[12]),
                f64::from(coeffs[15]),
            ],
        )
    }

    fn assert_study_unit_motor(motor: &Motor) {
        assert_unit_motor(motor);
        let (qr, qd) = test_dq_parts(motor);
        let rotor_norm = quaternion_dot4(&qr, &qr).sqrt();
        assert!(
            (rotor_norm - 1.0).abs() <= 2e-4,
            "rotor norm {rotor_norm} is not unit"
        );
        let study = quaternion_dot4(&qr, &qd);
        assert!(study.abs() <= 2e-4, "Study condition violated: {study}");
        for mask in 0..16 {
            let value = motor.coefficients()[mask];
            assert!(value.is_finite(), "non-finite coefficient at mask {mask}");
            if popcount(mask) % 2 == 1 {
                assert_eq!(value, 0.0, "odd coefficient at mask {mask}");
            }
        }
    }

    fn dq_quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
        let (ax, ay, az, aw) = (a[0], a[1], a[2], a[3]);
        let (bx, by, bz, bw) = (b[0], b[1], b[2], b[3]);
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    }

    fn dq_quat_conj(q: [f64; 4]) -> [f64; 4] {
        [-q[0], -q[1], -q[2], q[3]]
    }

    // Independent dual-quaternion oracle built only from the existing
    // boundary conversion (`to_quaternion`) and point action (`apply_point`),
    // not from the library's internal coefficient mapping helpers.
    fn oracle_dq_from_motor(motor: &Motor) -> ([f64; 4], [f64; 4]) {
        let quaternion = motor.to_quaternion().unwrap();
        let r = [
            f64::from(quaternion.x),
            f64::from(quaternion.y),
            f64::from(quaternion.z),
            f64::from(quaternion.w),
        ];
        let translation = motor.apply_point([0.0, 0.0, 0.0]).unwrap();
        let t_quat = [
            f64::from(translation[0]),
            f64::from(translation[1]),
            f64::from(translation[2]),
            0.0,
        ];
        let product = dq_quat_mul(t_quat, r);
        let d = [
            0.5 * product[0],
            0.5 * product[1],
            0.5 * product[2],
            0.5 * product[3],
        ];
        (r, d)
    }

    fn oracle_dq_blend(influences: &[(Motor, f32)]) -> ([f64; 4], [f64; 4]) {
        let mut reference_index = 0usize;
        let mut reference_weight = -1.0f64;
        for (index, &(_, weight)) in influences.iter().enumerate() {
            let weight64 = f64::from(weight);
            if weight64 > reference_weight {
                reference_weight = weight64;
                reference_index = index;
            }
        }
        let (reference_r, _) = oracle_dq_from_motor(&influences[reference_index].0);
        let mut weight_sum = 0.0f64;
        for &(_, weight) in influences {
            weight_sum += f64::from(weight);
        }
        let mut r = [0.0f64; 4];
        let mut d = [0.0f64; 4];
        for &(motor, weight) in influences {
            let weight64 = f64::from(weight);
            if weight64 == 0.0 {
                continue;
            }
            let (mr, md) = oracle_dq_from_motor(&motor);
            let dot = mr[0] * reference_r[0]
                + mr[1] * reference_r[1]
                + mr[2] * reference_r[2]
                + mr[3] * reference_r[3];
            let signed = if dot < 0.0 {
                -weight64 / weight_sum
            } else {
                weight64 / weight_sum
            };
            for index in 0..4 {
                r[index] += signed * mr[index];
                d[index] += signed * md[index];
            }
        }
        let length = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]).sqrt();
        let mut r_unit = [0.0f64; 4];
        for index in 0..4 {
            r_unit[index] = r[index] / length;
        }
        let projection = r_unit[0] * d[0] + r_unit[1] * d[1] + r_unit[2] * d[2] + r_unit[3] * d[3];
        let mut d_unit = [0.0f64; 4];
        for index in 0..4 {
            d_unit[index] = (d[index] - r_unit[index] * projection) / length;
        }
        (r_unit, d_unit)
    }

    fn oracle_dq_apply(dq: ([f64; 4], [f64; 4]), point: [f32; 3]) -> [f64; 3] {
        let (r, d) = dq;
        let conjugate = dq_quat_conj(r);
        let t_half = dq_quat_mul(d, conjugate);
        let p = [
            f64::from(point[0]),
            f64::from(point[1]),
            f64::from(point[2]),
            0.0,
        ];
        let rotated = dq_quat_mul(dq_quat_mul(r, p), conjugate);
        [
            rotated[0] + 2.0 * t_half[0],
            rotated[1] + 2.0 * t_half[1],
            rotated[2] + 2.0 * t_half[2],
        ]
    }

    fn assert_matches_oracle(
        motor: &Motor,
        dq: ([f64; 4], [f64; 4]),
        probes: &[[f32; 3]],
        tolerance: f32,
    ) {
        for &probe in probes {
            let actual = motor.apply_point(probe).unwrap();
            let expected = oracle_dq_apply(dq, probe);
            for axis in 0..3 {
                let expected32 = expected[axis] as f32;
                assert_close(actual[axis], expected32, tolerance);
            }
        }
    }

    fn lcg_next(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 11) as f64) / ((1u64 << 53) as f64)
    }

    #[test]
    fn motor_normalize_unit_identity_rotation_translation_roundtrip() {
        let identity = Motor::identity();
        let projected_identity = identity.normalize_unit().unwrap();
        assert_eq!(projected_identity.coefficients(), identity.coefficients());

        let rotation = Motor::rotation([1.0, 2.0, 3.0], 0.9).unwrap();
        let projected_rotation = rotation.normalize_unit().unwrap();
        assert_same_transform(&projected_rotation, &rotation, TOL);
        assert_study_unit_motor(&projected_rotation);

        let translation = Motor::translation(2.0, -4.0, 6.0).unwrap();
        let projected_translation = translation.normalize_unit().unwrap();
        assert_same_transform(&projected_translation, &translation, TOL);
        assert_study_unit_motor(&projected_translation);

        // Documented dual-part mapping for pure translation:
        // T = 1 + 0.5*(tx*e1e0 + ty*e2e0 + tz*e3e0) -> q_r = 1,
        // q_d = 0.5*(tx, ty, tz, 0) in quaternion coordinates.
        let (qr, qd) = test_dq_parts(&translation);
        assert_close(qr[0] as f32, 0.0, TOL);
        assert_close(qr[1] as f32, 0.0, TOL);
        assert_close(qr[2] as f32, 0.0, TOL);
        assert_close(qr[3] as f32, 1.0, TOL);
        assert_close(qd[0] as f32, 1.0, TOL);
        assert_close(qd[1] as f32, -2.0, TOL);
        assert_close(qd[2] as f32, 3.0, TOL);
        assert_close(qd[3] as f32, 0.0, TOL);
        assert_eq!(translation.coefficients()[15], 0.0);

        // The oracle extracts the same dual part from the boundary conversion.
        let (oracle_r, oracle_d) = oracle_dq_from_motor(&translation);
        for index in 0..4 {
            assert_close(qr[index] as f32, oracle_r[index] as f32, TOL);
            assert_close(qd[index] as f32, oracle_d[index] as f32, TOL);
        }

        // Round-trip from a raw multivector assembled by hand.
        let raw_translation = pga(&[(0, 1.0), (9, 1.0), (10, -2.0), (12, 3.0)]);
        let from_raw = Motor::project_unit(&raw_translation).unwrap();
        assert_same_transform(&from_raw, &translation, TOL);
        assert_study_unit_motor(&from_raw);

        let combined = Motor::from_axis_angle([0.0, 1.0, 0.0], 1.1, [3.0, -2.0, 5.0]).unwrap();
        let projected_combined = combined.normalize_unit().unwrap();
        assert_same_transform(&projected_combined, &combined, TOL);
        assert_study_unit_motor(&projected_combined);
        let oracle_combined = oracle_dq_from_motor(&combined);
        assert_matches_oracle(
            &projected_combined,
            oracle_combined,
            &[[0.0, 0.0, 0.0], [1.0, -2.0, 3.0]],
            TOL,
        );

        // Scaled motor representations project to the same rigid transform.
        for factor in [2.0f32, 0.25, -1.0, 1000.0, 1e30] {
            let scaled = translation.multivector().scale(factor).unwrap();
            let projected = Motor::project_unit(&scaled).unwrap();
            assert_same_transform(&projected, &translation, TOL);
            assert_study_unit_motor(&projected);
        }
        let rotated_scaled = combined.multivector().scale(3.0).unwrap();
        let projected_scaled = Motor::project_unit(&rotated_scaled).unwrap();
        assert_same_transform(&projected_scaled, &combined, TOL);
        assert_study_unit_motor(&projected_scaled);

        let extreme_identity = pga(&[(0, f32::MAX)]);
        let projected_extreme = Motor::project_unit(&extreme_identity).unwrap();
        assert_same_transform(&projected_extreme, &identity, TOL);
    }

    #[test]
    fn motor_normalize_unit_projects_raw_blend_and_rejects_invalid() {
        let rotation_x = Motor::rotation([1.0, 0.0, 0.0], std::f32::consts::FRAC_PI_2).unwrap();
        let translation_x = Motor::translation(1.0, 0.0, 0.0).unwrap();
        let raw = rotation_x
            .multivector()
            .add(translation_x.multivector())
            .unwrap()
            .scale(0.5)
            .unwrap();
        // A raw average of two rigid motors violates the Study condition,
        // so the legacy `normalize()` path cannot be used.
        assert_eq!(Motor::from_multivector(raw), Err(GaError::InvalidMotor));
        let projected = Motor::project_unit(&raw).unwrap();
        let blended = Motor::blend(&[(rotation_x, 0.5), (translation_x, 0.5)]).unwrap();
        assert_same_transform(&projected, &blended, TOL);
        assert_study_unit_motor(&projected);
        assert_matches_oracle(
            &projected,
            oracle_dq_blend(&[(rotation_x, 0.5), (translation_x, 0.5)]),
            &[[0.0, 0.0, 0.0], [1.0, 2.0, -3.0]],
            TOL,
        );

        assert_eq!(
            Motor::project_unit(&Pga3d::zero()),
            Err(GaError::DegenerateMotor)
        );
        assert_eq!(
            Motor::project_unit(&pga(&[(9, 1.0), (12, -2.0)])),
            Err(GaError::DegenerateMotor)
        );
        assert_eq!(
            Motor::project_unit(&pga(&[(0, 1e-7)])),
            Err(GaError::DegenerateMotor)
        );
        assert_eq!(
            Motor::project_unit(&pga(&[(0, 1.0), (1, 1.0)])),
            Err(GaError::InvalidMotor)
        );
        assert_eq!(
            Motor::project_unit(&pga(&[(0, 1.0), (8, 0.5)])),
            Err(GaError::InvalidMotor)
        );
        // Tiny rotation with a huge dual part overflows f32 on projection.
        assert_eq!(
            Motor::project_unit(&pga(&[(0, 1e-5), (9, 1e38)])),
            Err(GaError::NonFinite)
        );
        assert_eq!(
            raw_motor([0.0; 16]).normalize_unit(),
            Err(GaError::DegenerateMotor)
        );
        let mut nan_coeffs = [0.0f32; 16];
        nan_coeffs[0] = f32::NAN;
        assert_eq!(
            raw_motor(nan_coeffs).normalize_unit(),
            Err(GaError::NonFinite)
        );
        let mut odd_coeffs = [0.0f32; 16];
        odd_coeffs[0] = 1.0;
        odd_coeffs[1] = 1.0;
        assert_eq!(
            raw_motor(odd_coeffs).normalize_unit(),
            Err(GaError::InvalidMotor)
        );
        let mut overflow_coeffs = [0.0f32; 16];
        overflow_coeffs[0] = 1e-5;
        overflow_coeffs[9] = 1e38;
        assert_eq!(
            raw_motor(overflow_coeffs).normalize_unit(),
            Err(GaError::NonFinite)
        );
        assert_eq!(
            Pga3d::from_coefficients([f32::NAN; 16]),
            Err(GaError::NonFinite)
        );
        let mut huge = [0.0f32; 16];
        huge[0] = f32::INFINITY;
        assert_eq!(Pga3d::from_coefficients(huge), Err(GaError::NonFinite));
    }

    #[test]
    fn motor_blend_single_influence_and_zero_weights() {
        let motor = Motor::from_axis_angle([0.3, -0.7, 0.6], 1.7, [4.0, -5.0, 6.0]).unwrap();
        let other = Motor::translation(10.0, 20.0, 30.0).unwrap();
        let single = Motor::blend(&[(motor, 1.0)]).unwrap();
        assert_same_transform(&single, &motor, TOL);
        assert_study_unit_motor(&single);
        let scaled_weight = Motor::blend(&[(motor, 7.5)]).unwrap();
        assert_same_transform(&scaled_weight, &motor, TOL);
        assert_study_unit_motor(&scaled_weight);

        let with_zero = Motor::blend(&[(motor, 1.0), (other, 0.0)]).unwrap();
        assert_same_transform(&with_zero, &motor, TOL);
        let zero_first = Motor::blend(&[(other, 0.0), (motor, 2.0)]).unwrap();
        assert_same_transform(&zero_first, &motor, TOL);
        assert_study_unit_motor(&zero_first);
    }

    #[test]
    fn motor_blend_two_influences_matches_dual_quaternion_oracle() {
        let probes = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.5, -2.0, 3.25],
        ];

        // Translation blend reduces to weighted translation average.
        let ta = Motor::translation(0.0, 0.0, 0.0).unwrap();
        let tb = Motor::translation(4.0, -8.0, 12.0).unwrap();
        let translation_mix = Motor::blend(&[(ta, 0.25), (tb, 0.75)]).unwrap();
        assert_close(
            translation_mix.apply_point([0.0, 0.0, 0.0]).unwrap()[0],
            3.0,
            TOL,
        );
        assert_close(
            translation_mix.apply_point([0.0, 0.0, 0.0]).unwrap()[1],
            -6.0,
            TOL,
        );
        assert_close(
            translation_mix.apply_point([0.0, 0.0, 0.0]).unwrap()[2],
            9.0,
            TOL,
        );
        assert_study_unit_motor(&translation_mix);
        assert_matches_oracle(
            &translation_mix,
            oracle_dq_blend(&[(ta, 0.25), (tb, 0.75)]),
            &probes,
            TOL,
        );

        // Rotation blend matches the signed quaternion nlerp direction.
        let ra = Motor::rotation([0.0, 0.0, 1.0], 0.4).unwrap();
        let rb = Motor::rotation([1.0, 0.0, 0.0], 1.2).unwrap();
        let rotation_mix = Motor::blend(&[(ra, 0.3), (rb, 0.7)]).unwrap();
        assert_study_unit_motor(&rotation_mix);
        assert_matches_oracle(
            &rotation_mix,
            oracle_dq_blend(&[(ra, 0.3), (rb, 0.7)]),
            &probes,
            TOL,
        );

        // Composed rigid motors exercise translation-rotation coupling.
        let ca = Motor::from_axis_angle([0.0, 1.0, 0.0], 0.8, [2.0, -1.0, 0.5]).unwrap();
        let cb = Motor::from_axis_angle([1.0, 1.0, 0.0], 2.1, [-3.0, 4.0, 6.0]).unwrap();
        for (wa, wb) in [(0.5f32, 0.5f32), (0.2, 0.8), (0.9, 0.1)] {
            let mix = Motor::blend(&[(ca, wa), (cb, wb)]).unwrap();
            assert_study_unit_motor(&mix);
            assert_matches_oracle(&mix, oracle_dq_blend(&[(ca, wa), (cb, wb)]), &probes, TOL);
        }
    }

    #[test]
    fn motor_blend_antipodal_sign_alignment() {
        let motor = Motor::from_axis_angle([1.0, 0.0, 0.0], 1.3, [2.0, 3.0, -4.0]).unwrap();
        let negated = motor_negated(&motor);
        assert_same_transform(&negated, &motor, TOL);
        let antipodal_single = Motor::blend(&[(motor, 0.5), (negated, 0.5)]).unwrap();
        assert_same_transform(&antipodal_single, &motor, TOL);
        assert_study_unit_motor(&antipodal_single);

        let rotation = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        let negated_rotation = motor_negated(&rotation);
        let antipodal_rotation = Motor::blend(&[(rotation, 0.3), (negated_rotation, 0.7)]).unwrap();
        assert_same_transform(&antipodal_rotation, &rotation, TOL);
        assert_study_unit_motor(&antipodal_rotation);

        let other = Motor::from_axis_angle([0.0, 1.0, 0.0], 0.7, [-1.0, 2.0, 0.5]).unwrap();
        let normal = Motor::blend(&[(motor, 0.4), (other, 0.6)]).unwrap();
        let flipped = Motor::blend(&[(motor, 0.4), (motor_negated(&other), 0.6)]).unwrap();
        assert_same_transform(&normal, &flipped, 1e-5);
        assert_same_transform(
            &normal,
            &Motor::blend(&[(motor_negated(&other), 0.6), (motor, 0.4)]).unwrap(),
            1e-5,
        );
        assert_study_unit_motor(&flipped);
    }

    #[test]
    fn motor_blend_twist_180_preserves_radius_unlike_lbs() {
        let identity = Motor::identity();
        let turn = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::PI).unwrap();
        let blended = Motor::blend(&[(identity, 0.5), (turn, 0.5)]).unwrap();
        assert_study_unit_motor(&blended);
        // 50/50 of 0 and 180 degrees is a quarter turn (either sign is the
        // same shortest-arc ambiguity); the point keeps its radius from the
        // twist axis.
        let radius = 2.0f32;
        let point = [radius, 0.0, 0.5];
        let dqs_point = blended.apply_point(point).unwrap();
        let dqs_radius = (dqs_point[0] * dqs_point[0] + dqs_point[1] * dqs_point[1]).sqrt();
        assert_close(dqs_radius, radius, 1e-4);
        assert_close(dqs_point[0].abs(), 0.0, 1e-4);
        assert_close(dqs_point[1].abs(), radius, 1e-4);
        assert_close(dqs_point[2], 0.5, TOL);

        let lbs_a = identity.apply_point(point).unwrap();
        let lbs_b = turn.apply_point(point).unwrap();
        let mut lbs = [0.0f32; 3];
        for axis in 0..3 {
            lbs[axis] = 0.5 * lbs_a[axis] + 0.5 * lbs_b[axis];
        }
        let lbs_radius = (lbs[0] * lbs[0] + lbs[1] * lbs[1]).sqrt();
        assert!(lbs_radius <= 1e-3, "LBS reference radius {lbs_radius}");
        assert!(dqs_radius > lbs_radius + 1.0);
    }

    #[test]
    fn motor_blend_three_four_influences_permutation_and_normalization() {
        let motors = [
            Motor::identity(),
            Motor::from_axis_angle([0.0, 0.0, 1.0], 0.7, [1.0, 2.0, 3.0]).unwrap(),
            Motor::from_axis_angle([1.0, 0.0, 0.0], 1.4, [-2.0, 0.5, 1.5]).unwrap(),
            Motor::from_axis_angle([0.0, 1.0, 0.0], -0.9, [0.25, -1.5, 2.0]).unwrap(),
        ];
        let weights = [0.1f32, 0.2, 0.3, 0.4];
        let three = &motors[0..3];
        let three_weights = &weights[0..3];
        let three_inputs: Vec<(Motor, f32)> = three
            .iter()
            .zip(three_weights.iter())
            .map(|(&motor, &weight)| (motor, weight))
            .collect();
        let three_result = Motor::blend(&three_inputs).unwrap();
        assert_study_unit_motor(&three_result);
        assert_matches_oracle(
            &three_result,
            oracle_dq_blend(&three_inputs),
            &[[0.0, 0.0, 0.0], [1.0, -1.0, 2.0]],
            TOL,
        );
        assert_eq!(
            three_result.coefficients(),
            Motor::blend(&three_inputs).unwrap().coefficients()
        );

        let four_inputs: Vec<(Motor, f32)> = motors
            .iter()
            .zip(weights.iter())
            .map(|(&motor, &weight)| (motor, weight))
            .collect();
        let four_result = Motor::blend(&four_inputs).unwrap();
        assert_study_unit_motor(&four_result);
        assert_matches_oracle(
            &four_result,
            oracle_dq_blend(&four_inputs),
            &[[0.0, 0.0, 0.0], [-1.0, 2.0, 0.5], [3.0, -2.0, 1.0]],
            TOL,
        );
        assert_eq!(
            four_result.coefficients(),
            Motor::blend(&four_inputs).unwrap().coefficients()
        );

        // Input permutation stays within 1e-5 on transformed points.
        let permuted = [
            four_inputs[2],
            four_inputs[0],
            four_inputs[3],
            four_inputs[1],
        ];
        let permuted_result = Motor::blend(&permuted).unwrap();
        assert_study_unit_motor(&permuted_result);
        for probe in [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.5, -2.0, 3.25],
        ] {
            let a = four_result.apply_point(probe).unwrap();
            let b = permuted_result.apply_point(probe).unwrap();
            assert_point_close(a, b, 1e-5);
        }

        // Equal-weight ties pick the lowest index and remain stable.
        let tied = Motor::blend(&[(motors[1], 0.5), (motors[2], 0.5)]).unwrap();
        let tied_swapped = Motor::blend(&[(motors[2], 0.5), (motors[1], 0.5)]).unwrap();
        assert_study_unit_motor(&tied);
        assert_same_transform(&tied, &tied_swapped, 1e-5);
        let tied_tiny_change = Motor::blend(&[(motors[1], 0.5), (motors[2], 0.5 + 1e-4)]).unwrap();
        assert_study_unit_motor(&tied_tiny_change);

        // Weights with sum 2.0 normalise exactly like proportional weights.
        let sum_two = Motor::blend(&[(motors[1], 1.25), (motors[3], 0.75)]).unwrap();
        let sum_one = Motor::blend(&[(motors[1], 0.625), (motors[3], 0.375)]).unwrap();
        assert_same_transform(&sum_two, &sum_one, 1e-5);
        let equal_two = Motor::blend(&[(motors[1], 1.0), (motors[3], 1.0)]).unwrap();
        let equal_one = Motor::blend(&[(motors[1], 0.5), (motors[3], 0.5)]).unwrap();
        assert_same_transform(&equal_two, &equal_one, 1e-5);

        // Adding a zero-weight influence does not change the result.
        let with_zero = Motor::blend(&[
            (motors[0], 0.1),
            (motors[1], 0.2),
            (motors[2], 0.3),
            (motors[3], 0.4),
            (motors[0], 0.0),
        ])
        .unwrap();
        assert_same_transform(&four_result, &with_zero, 1e-5);

        // Huge finite weights are normalised in f64 without overflow.
        let huge = Motor::blend(&[(motors[1], f32::MAX), (motors[3], f32::MAX)]).unwrap();
        assert_study_unit_motor(&huge);
        assert_same_transform(&huge, &equal_one, 1e-5);
    }

    #[test]
    fn motor_blend_rejects_invalid_inputs() {
        let a = Motor::rotation([0.0, 0.0, 1.0], 0.5).unwrap();
        let b = Motor::translation(1.0, 2.0, 3.0).unwrap();

        assert_eq!(Motor::blend(&[]), Err(GaError::DegenerateMotor));
        assert_eq!(
            Motor::blend(&[(a, 0.0), (b, 0.0)]),
            Err(GaError::DegenerateMotor)
        );
        assert_eq!(
            Motor::blend(&[(a, f32::NAN), (b, 1.0)]),
            Err(GaError::NonFinite)
        );
        assert_eq!(
            Motor::blend(&[(a, 1.0), (b, f32::INFINITY)]),
            Err(GaError::NonFinite)
        );
        assert_eq!(
            Motor::blend(&[(a, f32::NEG_INFINITY), (b, 1.0)]),
            Err(GaError::NonFinite)
        );
        assert_eq!(
            Motor::blend(&[(a, -0.1), (b, 1.0)]),
            Err(GaError::DegenerateMotor)
        );
        assert_eq!(
            Motor::blend(&[(a, 1e-7), (b, 1e-7)]),
            Err(GaError::DegenerateMotor)
        );

        let mut nan_coeffs = *a.coefficients();
        nan_coeffs[0] = f32::NAN;
        assert_eq!(
            Motor::blend(&[(raw_motor(nan_coeffs), 1.0)]),
            Err(GaError::NonFinite)
        );
        let mut inf_coeffs = *b.coefficients();
        inf_coeffs[9] = f32::INFINITY;
        assert_eq!(
            Motor::blend(&[(a, 1.0), (raw_motor(inf_coeffs), 1.0)]),
            Err(GaError::NonFinite)
        );
        let mut odd_coeffs = *a.coefficients();
        odd_coeffs[1] = 0.25;
        assert_eq!(
            Motor::blend(&[(a, 1.0), (raw_motor(odd_coeffs), 1.0)]),
            Err(GaError::InvalidMotor)
        );
        assert_eq!(
            Motor::blend(&[(raw_motor([0.0; 16]), 1.0)]),
            Err(GaError::DegenerateMotor)
        );
    }

    #[test]
    fn motor_blend_lcg_combinations_are_finite_unit_and_deterministic() {
        let mut state = 0x3d_70_3c_6f_1b_2a_9e_51u64;
        for iteration in 0..160u32 {
            let count = (iteration % 4) + 1;
            let mut influences = Vec::new();
            for _ in 0..count {
                let mut axis = [
                    (lcg_next(&mut state) * 2.0 - 1.0) as f32,
                    (lcg_next(&mut state) * 2.0 - 1.0) as f32,
                    (lcg_next(&mut state) * 2.0 - 1.0) as f32,
                ];
                let length = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
                if !length.is_finite() || length <= 0.1 {
                    axis = [0.0, 1.0, 0.0];
                }
                let angle =
                    ((lcg_next(&mut state) * 2.0 - 1.0) * f64::from(std::f32::consts::PI)) as f32;
                let translation = [
                    ((lcg_next(&mut state) * 2.0 - 1.0) * 8.0) as f32,
                    ((lcg_next(&mut state) * 2.0 - 1.0) * 8.0) as f32,
                    ((lcg_next(&mut state) * 2.0 - 1.0) * 8.0) as f32,
                ];
                let motor = Motor::from_axis_angle(axis, angle, translation).unwrap();
                let weight = (0.05 + lcg_next(&mut state) * 3.0) as f32;
                influences.push((motor, weight));
            }
            let blended = Motor::blend(&influences).unwrap();
            assert_study_unit_motor(&blended);
            let repeated = Motor::blend(&influences).unwrap();
            assert_eq!(blended.coefficients(), repeated.coefficients());
            let dq = oracle_dq_blend(&influences);
            assert_matches_oracle(&blended, dq, &[[0.7, -1.3, 2.1]], 2e-4);
            let point = blended.apply_point([0.7, -1.3, 2.1]).unwrap();
            assert!(point.iter().all(|value| value.is_finite()));
        }
    }

    #[test]
    fn motor_nlerp_endpoints_midpoint_clamp_and_antipodal() {
        let identity = Motor::identity();
        let rz90 = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        let status_0 = identity.nlerp(&rz90, 0.0).unwrap();
        let status_1 = identity.nlerp(&rz90, 1.0).unwrap();
        assert_same_transform(&status_0, &identity, TOL);
        assert_same_transform(&status_1, &rz90, TOL);
        assert_study_unit_motor(&status_0);
        assert_study_unit_motor(&status_1);

        let half = identity.nlerp(&rz90, 0.5).unwrap();
        let rz45 = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_4).unwrap();
        assert_same_transform(&half, &rz45, TOL);
        assert_study_unit_motor(&half);

        let small_a = Motor::rotation([0.0, 0.0, 1.0], 0.1).unwrap();
        let small_b = Motor::rotation([0.0, 0.0, 1.0], 0.3).unwrap();
        let nlerp_mid = small_a.nlerp(&small_b, 0.5).unwrap();
        let slerp_mid = small_a.slerp(&small_b, 0.5).unwrap();
        assert_same_transform(&nlerp_mid, &slerp_mid, 1e-4);
        assert_study_unit_motor(&nlerp_mid);

        let motor_a = Motor::from_axis_angle([1.0, 2.0, 0.0], 0.6, [2.0, -1.0, 4.0]).unwrap();
        let motor_b = Motor::from_axis_angle([0.0, 1.0, 1.0], 1.9, [-3.0, 5.0, 0.5]).unwrap();
        for t in [0.0f32, 0.25, 0.5, 0.75, 1.0] {
            let interpolated = motor_a.nlerp(&motor_b, t).unwrap();
            assert_study_unit_motor(&interpolated);
            let oracle_inputs = [(motor_a, 1.0 - t), (motor_b, t)];
            let oracle = oracle_dq_blend(&oracle_inputs);
            assert_matches_oracle(
                &interpolated,
                oracle,
                &[[0.0, 0.0, 0.0], [1.5, -2.0, 3.25]],
                TOL,
            );
            // `nlerp` aligns `other` to `self`; `blend` aligns to the heavier
            // weight, which can only flip the overall motor sign, not the
            // resulting rigid transform.
            let expected = Motor::blend(&oracle_inputs).unwrap();
            assert_same_transform(&interpolated, &expected, TOL);
        }

        // Clamp outside 0..=1 and reject non-finite t.
        assert_same_transform(&motor_a.nlerp(&motor_b, -2.0).unwrap(), &motor_a, TOL);
        assert_same_transform(&motor_a.nlerp(&motor_b, 3.0).unwrap(), &motor_b, TOL);
        assert_eq!(motor_a.nlerp(&motor_b, f32::NAN), Err(GaError::NonFinite));
        assert_eq!(
            motor_a.nlerp(&motor_b, f32::INFINITY),
            Err(GaError::NonFinite)
        );
        assert_eq!(
            motor_a.nlerp(&motor_b, f32::NEG_INFINITY),
            Err(GaError::NonFinite)
        );

        // Antipodal input does not collapse to zero / NaN.
        let negated = motor_negated(&motor_a);
        for t in [0.0f32, 0.25, 0.5, 0.75, 1.0] {
            let antipodal = motor_a.nlerp(&negated, t).unwrap();
            assert_study_unit_motor(&antipodal);
            assert_same_transform(&antipodal, &motor_a, TOL);
        }
        let rot_antipodal = rz90.nlerp(&motor_negated(&rz90), 0.5).unwrap();
        assert_study_unit_motor(&rot_antipodal);
        assert_same_transform(&rot_antipodal, &rz90, TOL);

        // Determinism.
        let first = motor_a.nlerp(&motor_b, 0.37).unwrap();
        let second = motor_a.nlerp(&motor_b, 0.37).unwrap();
        assert_eq!(first.coefficients(), second.coefficients());

        // Invalid motors are rejected without panics.
        let mut nan_coeffs = *motor_a.coefficients();
        nan_coeffs[0] = f32::NAN;
        assert_eq!(
            motor_a.nlerp(&raw_motor(nan_coeffs), 0.5),
            Err(GaError::NonFinite)
        );
        let mut inf_coeffs = *motor_b.coefficients();
        inf_coeffs[12] = f32::INFINITY;
        assert_eq!(
            motor_a.nlerp(&raw_motor(inf_coeffs), 0.5),
            Err(GaError::NonFinite)
        );
        let mut odd_coeffs = *motor_b.coefficients();
        odd_coeffs[7] = 0.5;
        assert_eq!(
            motor_a.nlerp(&raw_motor(odd_coeffs), 0.5),
            Err(GaError::InvalidMotor)
        );
        assert_eq!(
            motor_a.nlerp(&raw_motor([0.0; 16]), 1.0),
            Err(GaError::DegenerateMotor)
        );
    }

    #[test]
    fn pga_plane_from_points_and_distance() {
        let a = Pga3d::point(0.0, 0.0, 0.0).unwrap();
        let b = Pga3d::point(1.0, 0.0, 0.0).unwrap();
        let c = Pga3d::point(0.0, 1.0, 0.0).unwrap();
        let plane = Pga3d::plane_from_points(&a, &b, &c, EPSILON).unwrap();
        let coeffs = plane.extract_plane().unwrap();
        assert!((coeffs[0].abs()) < 1.0e-5);
        assert!((coeffs[1].abs()) < 1.0e-5);
        assert!((coeffs[2].abs() - 1.0) < 1.0e-5);
        assert!(coeffs[3].abs() < 1.0e-5);

        let p = Pga3d::point(0.0, 0.0, 3.0).unwrap();
        let signed = p.point_plane_signed_distance(&plane, EPSILON).unwrap();
        assert!((signed - 3.0).abs() < 1.0e-4);
        assert!((p.point_plane_distance(&plane, EPSILON).unwrap() - 3.0).abs() < 1.0e-4);

        let below = Pga3d::point(0.0, 0.0, -2.0).unwrap();
        let signed_below = below.point_plane_signed_distance(&plane, EPSILON).unwrap();
        assert!((signed_below + 2.0).abs() < 1.0e-4);
    }

    #[test]
    fn pga_project_and_reflect_point_across_plane() {
        let plane = Pga3d::plane(0.0, 0.0, 1.0, -1.0).unwrap(); // z = 1
        let p = Pga3d::point(2.0, -1.0, 5.0).unwrap();
        let projected = p
            .project_point_to_plane(&plane, EPSILON)
            .unwrap()
            .extract_point(EPSILON)
            .unwrap();
        assert!((projected[0] - 2.0).abs() < 1.0e-4);
        assert!((projected[1] + 1.0).abs() < 1.0e-4);
        assert!((projected[2] - 1.0).abs() < 1.0e-4);

        let reflected = p
            .reflect_point_across_plane(&plane, EPSILON)
            .unwrap()
            .extract_point(EPSILON)
            .unwrap();
        assert!((reflected[0] - 2.0).abs() < 1.0e-4);
        assert!((reflected[1] + 1.0).abs() < 1.0e-4);
        assert!((reflected[2] + 3.0).abs() < 1.0e-4);
    }

    #[test]
    fn pga_plane_plane_intersection_and_point_invariants() {
        let xy = Pga3d::plane(0.0, 0.0, 1.0, 0.0).unwrap(); // z=0
        let xz = Pga3d::plane(0.0, 1.0, 0.0, 0.0).unwrap(); // y=0
        let line = xy.plane_plane_intersection(&xz, EPSILON).unwrap();
        let dir = line.line_direction();
        // intersection is X axis: direction should be (+/-1,0,0)
        assert!(dir[0].abs() > 0.9);
        assert!(dir[1].abs() < 1.0e-4);
        assert!(dir[2].abs() < 1.0e-4);

        // A point on both planes (origin / x-axis point) should be on the meet line: joining line with point gives degenerate/zero join with plane constraints.
        let p = Pga3d::point(2.0, 0.0, 0.0).unwrap();
        let join = line.join(&p).unwrap();
        // point lies on line => join is degenerate (near zero bivector/plane)
        let norm = join
            .coefficients()
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>()
            .sqrt();
        assert!(
            norm < 1.0e-3,
            "point on line should give degenerate join, norm={norm}"
        );
    }

    #[test]
    fn pga_line_plane_intersection_and_parallel_error() {
        let plane = Pga3d::plane(0.0, 0.0, 1.0, -1.0).unwrap(); // z=1
        let a = Pga3d::point(0.0, 0.0, 0.0).unwrap();
        let b = Pga3d::point(0.0, 0.0, 2.0).unwrap();
        let line = Pga3d::line_from_points(&a, &b, EPSILON).unwrap();
        let hit = line
            .line_plane_intersection(&plane, EPSILON)
            .unwrap()
            .extract_point(EPSILON)
            .unwrap();
        assert!(hit[0].abs() < 1.0e-4);
        assert!(hit[1].abs() < 1.0e-4);
        assert!((hit[2] - 1.0).abs() < 1.0e-4);

        let c = Pga3d::point(0.0, 0.0, 0.0).unwrap();
        let d = Pga3d::point(1.0, 0.0, 0.0).unwrap();
        let parallel_line = Pga3d::line_from_points(&c, &d, EPSILON).unwrap();
        let err = parallel_line
            .line_plane_intersection(&plane, EPSILON)
            .unwrap_err();
        assert!(matches!(
            err,
            GaError::NoIntersection | GaError::DegeneratePoint
        ));
    }

    #[test]
    fn pga_point_from_planes_and_degenerate_cases() {
        let yz = Pga3d::plane(1.0, 0.0, 0.0, -2.0).unwrap(); // x=2
        let xz = Pga3d::plane(0.0, 1.0, 0.0, -3.0).unwrap(); // y=3
        let xy = Pga3d::plane(0.0, 0.0, 1.0, -4.0).unwrap(); // z=4
        let p = Pga3d::point_from_planes(&yz, &xz, &xy, EPSILON)
            .unwrap()
            .extract_point(EPSILON)
            .unwrap();
        assert!((p[0] - 2.0).abs() < 1.0e-3);
        assert!((p[1] - 3.0).abs() < 1.0e-3);
        assert!((p[2] - 4.0).abs() < 1.0e-3);

        let a = Pga3d::point(0.0, 0.0, 0.0).unwrap();
        let b = Pga3d::point(1.0, 1.0, 1.0).unwrap();
        let c = Pga3d::point(2.0, 2.0, 2.0).unwrap();
        assert!(matches!(
            Pga3d::plane_from_points(&a, &b, &c, EPSILON),
            Err(GaError::DegeneratePlane)
        ));
        assert!(matches!(
            Pga3d::line_from_points(&a, &a, EPSILON),
            Err(GaError::DegenerateLine)
        ));

        let bad = Pga3d::point(f32::NAN, 0.0, 0.0);
        assert!(bad.is_err());
    }

    #[test]
    fn pga_join_meet_invariants() {
        let a = Pga3d::point(0.0, 0.0, 0.0).unwrap();
        let b = Pga3d::point(1.0, 0.0, 0.0).unwrap();
        let c = Pga3d::point(0.0, 1.0, 0.0).unwrap();
        let line = Pga3d::line_from_points(&a, &b, EPSILON).unwrap();
        let plane = line.join(&c).unwrap();
        let [nx, ny, nz, d] = plane.extract_plane().unwrap();
        let n = (f64::from(nx) * f64::from(nx)
            + f64::from(ny) * f64::from(ny)
            + f64::from(nz) * f64::from(nz))
        .sqrt();
        assert!(n > 1.0e-4);
        for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            let v = f64::from(nx) * f64::from(p[0])
                + f64::from(ny) * f64::from(p[1])
                + f64::from(nz) * f64::from(p[2])
                + f64::from(d);
            assert!(v.abs() < 1.0e-3, "point {p:?} not on join plane: {v}");
        }

        let on_line = Pga3d::point(2.0, 0.0, 0.0).unwrap();
        let degen = line.join(&on_line).unwrap();
        let norm = degen
            .coefficients()
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>()
            .sqrt();
        assert!(norm < 1.0e-3);

        let p1 = Pga3d::plane(0.0, 0.0, 1.0, 0.0).unwrap();
        let p2 = Pga3d::plane(0.0, 1.0, 0.0, 0.0).unwrap();
        let meet_line = p1.meet(&p2).unwrap().normalize_line(EPSILON).unwrap();
        let on = Pga3d::point(5.0, 0.0, 0.0).unwrap();
        let join2 = meet_line.join(&on).unwrap();
        let norm2 = join2
            .coefficients()
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>()
            .sqrt();
        assert!(norm2 < 1.0e-3);
    }

    #[test]
    fn pga_ray_and_segment_plane_intersection() {
        let plane = Pga3d::plane(0.0, 0.0, 1.0, -1.0).unwrap(); // z=1
        let (hit, t) =
            Pga3d::ray_plane_intersection([0.0, 0.0, 0.0], [0.0, 0.0, 2.0], &plane, EPSILON)
                .unwrap();
        let p = hit.extract_point(EPSILON).unwrap();
        assert!((p[2] - 1.0).abs() < 1.0e-4);
        assert!((t - 0.5).abs() < 1.0e-4);

        let err = Pga3d::ray_plane_intersection([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], &plane, EPSILON)
            .unwrap_err();
        assert!(matches!(err, GaError::NoIntersection));

        let (hit_s, ts) =
            Pga3d::segment_plane_intersection([0.0, 0.0, 0.0], [0.0, 0.0, 2.0], &plane, EPSILON)
                .unwrap();
        let ps = hit_s.extract_point(EPSILON).unwrap();
        assert!((ps[2] - 1.0).abs() < 1.0e-4);
        assert!((ts - 0.5).abs() < 1.0e-4);

        let miss =
            Pga3d::segment_plane_intersection([0.0, 0.0, 0.0], [0.0, 0.0, 0.5], &plane, EPSILON)
                .unwrap_err();
        assert!(matches!(miss, GaError::NoIntersection));
    }

    #[test]
    fn pga_point_line_distance() {
        let a = Pga3d::point(0.0, 0.0, 0.0).unwrap();
        let b = Pga3d::point(2.0, 0.0, 0.0).unwrap();
        let line = Pga3d::line_from_points(&a, &b, EPSILON).unwrap();
        let d = Pga3d::point_line_distance([1.0, 3.0, 4.0], &line, EPSILON).unwrap();
        assert!((d - 5.0).abs() < 1.0e-3);
    }

    #[test]
    fn pga_frustum_contains_and_classifies() {
        // Unit-ish box frustum: x>= -1, x<=1, y>=-1,y<=1,z>=-1,z<=1
        let planes = [
            Pga3d::plane(0.0, 0.0, 1.0, 1.0).unwrap(),  // near z >= -1
            Pga3d::plane(0.0, 0.0, -1.0, 1.0).unwrap(), // far  z <= 1
            Pga3d::plane(1.0, 0.0, 0.0, 1.0).unwrap(),  // left x >= -1
            Pga3d::plane(-1.0, 0.0, 0.0, 1.0).unwrap(), // right x <= 1
            Pga3d::plane(0.0, 1.0, 0.0, 1.0).unwrap(),  // bottom y >= -1
            Pga3d::plane(0.0, -1.0, 0.0, 1.0).unwrap(), // top y <= 1
        ];
        let frustum = PgaFrustum::from_planes(planes);
        assert!(frustum.contains_point([0.0, 0.0, 0.0], EPSILON).unwrap());
        assert!(!frustum.contains_point([2.0, 0.0, 0.0], EPSILON).unwrap());

        assert_eq!(
            frustum
                .classify_sphere([0.0, 0.0, 0.0], 0.2, EPSILON)
                .unwrap(),
            FrustumContainment::Inside
        );
        assert_eq!(
            frustum
                .classify_sphere([2.0, 0.0, 0.0], 0.2, EPSILON)
                .unwrap(),
            FrustumContainment::Outside
        );
        assert_eq!(
            frustum
                .classify_sphere([1.2, 0.0, 0.0], 0.5, EPSILON)
                .unwrap(),
            FrustumContainment::Intersecting
        );
        assert!(frustum
            .intersects_sphere([1.2, 0.0, 0.0], 0.5, EPSILON)
            .unwrap());

        assert_eq!(
            frustum
                .classify_aabb([-0.2, -0.2, -0.2], [0.2, 0.2, 0.2], EPSILON)
                .unwrap(),
            FrustumContainment::Inside
        );
        assert_eq!(
            frustum
                .classify_aabb([2.0, 2.0, 2.0], [3.0, 3.0, 3.0], EPSILON)
                .unwrap(),
            FrustumContainment::Outside
        );
        assert_eq!(
            frustum
                .classify_aabb([0.5, 0.5, 0.5], [1.5, 1.5, 1.5], EPSILON)
                .unwrap(),
            FrustumContainment::Intersecting
        );

        assert!(matches!(
            frustum.classify_sphere([0.0, 0.0, 0.0], -1.0, EPSILON),
            Err(GaError::NonFinite)
        ));
    }

    struct CanonicalCase<'a, const N: usize> {
        product_table: &'a [crate::ga_precomputed::BladeProduct],
        reverse_signs: &'a [i8; N],
        involute_signs: &'a [i8; N],
        conjugate_signs: &'a [i8; N],
        grades: &'a [u8; N],
        descriptor: crate::ga_precomputed::AlgebraDescriptor,
        signature: Signature,
        dimension: usize,
    }

    fn check_canonical_metadata<const N: usize>(case: &CanonicalCase<'_, N>) {
        let descriptor = case.descriptor;
        assert_eq!(descriptor.validate(), Ok(()));
        assert_eq!(descriptor.dimension, case.dimension);
        assert_eq!(descriptor.blade_count, N);
        assert_eq!(usize::from(case.signature.dimension()), case.dimension);
        assert_eq!(case.signature.p(), descriptor.p);
        assert_eq!(case.signature.q(), descriptor.q);
        assert_eq!(case.signature.r(), descriptor.r);
        assert_eq!(case.product_table.len(), N * N);
    }

    fn check_canonical_signs<const N: usize>(case: &CanonicalCase<'_, N>) {
        let descriptor = case.descriptor;
        for mask in 0..N {
            assert_eq!(
                case.reverse_signs[mask], descriptor.reverse_signs[mask],
                "reverse sign at mask {mask}"
            );
            assert_eq!(
                case.involute_signs[mask], descriptor.involution_signs[mask],
                "involution sign at mask {mask}"
            );
            assert_eq!(
                case.conjugate_signs[mask], descriptor.conjugate_signs[mask],
                "conjugate sign at mask {mask}"
            );
            assert_eq!(
                case.grades[mask], descriptor.grades[mask],
                "grade at mask {mask}"
            );
            assert_eq!(usize::from(case.grades[mask]), popcount(mask));
        }
        for bit in 0..case.dimension {
            let expected = crate::ga_precomputed::basis_square_const(
                bit,
                usize::from(descriptor.p),
                usize::from(descriptor.q),
                usize::from(descriptor.r),
            );
            assert_eq!(
                case.signature.basis_square(bit).expect("basis square"),
                expected
            );
            assert_eq!(
                descriptor.basis_square(bit).expect("basis square"),
                expected
            );
        }
    }

    fn check_canonical_products<const N: usize>(case: &CanonicalCase<'_, N>) {
        for a in 0..N {
            for b in 0..N {
                let entry = case.product_table[a * N + b];
                let canonical = case.descriptor.product_table[a * N + b];
                assert_eq!(entry, canonical, "product table at ({a}, {b})");
                let (sign, mask) = case.signature.blade_product(a, b).expect("blade product");
                assert_eq!(entry.sign, sign, "product sign at ({a}, {b})");
                let expected_mask = if sign == 0 { 0 } else { mask as u8 };
                assert_eq!(entry.mask, expected_mask, "product mask at ({a}, {b})");
            }
        }
    }

    fn check_canonical_case<const N: usize>(case: CanonicalCase<'_, N>) {
        check_canonical_metadata(&case);
        check_canonical_signs(&case);
        check_canonical_products(&case);
    }

    macro_rules! check_canonical_algebra {
        ($legacy:ident, $canonical:ident) => {
            check_canonical_case(CanonicalCase {
                product_table: &$legacy::PRODUCT_TABLE,
                reverse_signs: &$legacy::REVERSE_SIGNS,
                involute_signs: &$legacy::INVOLUTE_SIGNS,
                conjugate_signs: &$legacy::CONJUGATE_SIGNS,
                grades: &$legacy::GRADES,
                descriptor: $canonical::descriptor(),
                signature: $legacy::SIGNATURE,
                dimension: $legacy::DIMENSION,
            });
        };
    }

    #[test]
    fn canonical_tables_match_precomputed_descriptors_for_all_algebras() {
        use crate::ga_precomputed::{
            Cga3d as CanonicalCga3d, Ga10 as CanonicalGa10, Ga11 as CanonicalGa11,
            Pga3d as CanonicalPga3d,
        };
        check_canonical_algebra!(Pga3d, CanonicalPga3d);
        check_canonical_algebra!(Cga3d, CanonicalCga3d);
        check_canonical_algebra!(Ga11, CanonicalGa11);
        check_canonical_algebra!(Ga10, CanonicalGa10);
    }

    macro_rules! specialized_edge_contract_test {
        ($name:ident, $ty:ident, $dim:literal, $n:literal) => {
            #[test]
            fn $name() {
                assert!(matches!(
                    $ty::from_coefficients([f32::NAN; $n]),
                    Err(GaError::NonFinite)
                ));
                assert!(matches!(
                    $ty::from_coefficients([f32::INFINITY; $n]),
                    Err(GaError::NonFinite)
                ));
                assert!(matches!(
                    $ty::basis_blade($n),
                    Err(GaError::InvalidBlade(_))
                ));
                let zero = $ty::zero();
                assert!(matches!(zero.coeff($n), Err(GaError::InvalidBlade(_))));
                assert!(matches!(
                    zero.grade($dim + 1),
                    Err(GaError::InvalidGrade(_))
                ));
                assert_eq!(zero.grade($dim).expect("top grade"), zero);
                assert!(matches!(zero.normalize(), Err(GaError::DegenerateNorm)));
                assert!(matches!(
                    $ty::basis_blade(0).expect("scalar").scale(f32::NAN),
                    Err(GaError::NonFinite)
                ));
                let tiny = $ty::basis_blade(0)
                    .expect("scalar")
                    .scale(EPSILON * 0.5)
                    .expect("tiny");
                assert!(matches!(tiny.normalize(), Err(GaError::DegenerateNorm)));
                let mut huge_coeffs = [0.0f32; $n];
                huge_coeffs[0] = f32::MAX;
                let huge = $ty::from_coefficients(huge_coeffs).expect("finite huge");
                assert!(matches!(huge.add(&huge), Err(GaError::NonFinite)));
                assert!(matches!(
                    huge.geometric_product(&huge),
                    Err(GaError::NonFinite)
                ));
                assert!(!zero.approx_eq(&zero, -1.0));
                assert!(!zero.approx_eq(&zero, f32::NAN));
                assert!(zero.approx_eq(&zero, 0.0));
            }
        };
    }

    specialized_edge_contract_test!(pga3d_edge_contract, Pga3d, 4, 16);
    specialized_edge_contract_test!(cga3d_edge_contract, Cga3d, 5, 32);
    specialized_edge_contract_test!(ga11_edge_contract, Ga11, 2, 4);
    specialized_edge_contract_test!(ga10_edge_contract, Ga10, 1, 2);

    #[test]
    fn specialized_type_layouts_and_copy_contracts_are_unchanged() {
        fn assert_copy_and_size<T: Copy>(expected: usize) {
            assert_eq!(std::mem::size_of::<T>(), expected);
            assert!(!std::mem::needs_drop::<T>());
        }
        assert_copy_and_size::<Pga3d>(16 * 4);
        assert_copy_and_size::<Cga3d>(32 * 4);
        assert_copy_and_size::<Ga11>(4 * 4);
        assert_copy_and_size::<Ga10>(2 * 4);
        assert_eq!(EPSILON, crate::ga_precomputed::EPSILON);
    }

    #[test]
    fn rotor_slerp_nlerp_contract_and_edge_cases() {
        let id = Rotor::identity();
        let rz90 = Rotor::from_axis_angle([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        let rz45 = Rotor::from_axis_angle([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_4).unwrap();
        for t in [0.0f32, 1.0] {
            let s = id.slerp(&rz90, t).unwrap();
            let n = id.nlerp(&rz90, t).unwrap();
            let expected = if t == 0.0 { id } else { rz90 };
            assert!(s.approx_eq(&expected, 1e-5));
            assert!(n.approx_eq(&expected, 1e-5));
        }
        let mid_s = id.slerp(&rz90, 0.5).unwrap();
        assert!(mid_s.approx_eq(&rz45, 1e-4));

        let quarter = id.slerp(&rz90, 0.25).unwrap();
        let p = [1.0f32, 0.0, 0.0];
        let p25 = quarter.to_motor().unwrap().apply_point(p).unwrap();
        let expected25 =
            Rotor::from_axis_angle([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2 * 0.25)
                .unwrap()
                .to_motor()
                .unwrap()
                .apply_point(p)
                .unwrap();
        assert_point_close(p25, expected25, 1e-4);

        let neg = Rotor::from_coefficients(
            -rz90.scalar(),
            -rz90.bivector()[0],
            -rz90.bivector()[1],
            -rz90.bivector()[2],
        )
        .unwrap();
        let anti = rz90.slerp(&neg, 0.5).unwrap();
        assert_same_transform(&anti.to_motor().unwrap(), &rz90.to_motor().unwrap(), 1e-4);
        let anti_n = rz90.nlerp(&neg, 0.5).unwrap();
        assert_same_transform(&anti_n.to_motor().unwrap(), &rz90.to_motor().unwrap(), 1e-4);

        assert_eq!(id.slerp(&rz90, f32::NAN), Err(GaError::NonFinite));
        assert_eq!(id.slerp(&rz90, f32::INFINITY), Err(GaError::NonFinite));
        assert_eq!(id.nlerp(&rz90, f32::NAN), Err(GaError::NonFinite));
        assert_eq!(id.nlerp(&rz90, f32::NEG_INFINITY), Err(GaError::NonFinite));
        assert_eq!(
            Rotor::from_coefficients(0.0, 0.0, 0.0, 0.0),
            Err(GaError::DegenerateNorm)
        );
        assert_eq!(
            Rotor::from_coefficients(f32::NAN, 0.0, 0.0, 1.0),
            Err(GaError::NonFinite)
        );
        assert_eq!(
            Rotor::from_axis_angle([0.0, 0.0, 0.0], 1.0),
            Err(GaError::DegenerateAxis)
        );
    }

    #[test]
    fn motor_log_exp_roundtrip_and_sclerp_contract() {
        let identity = Motor::identity();
        let pure_translation = Motor::translation(3.0, -2.0, 5.0).unwrap();
        let pure_rotation = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        let screw = Motor::from_axis_angle([1.0, 2.0, 3.0], 0.7, [4.0, -1.0, 2.0]).unwrap();

        for motor in [&identity, &pure_translation, &pure_rotation, &screw] {
            let log = motor.log().unwrap();
            let exp = Motor::from_bivector(log).unwrap();
            assert_same_transform(&exp, motor, 1e-4);
            assert_study_unit_motor(&exp);
        }

        let t0 = Motor::translation(0.0, 0.0, 0.0).unwrap();
        let t1 = Motor::translation(10.0, 0.0, 0.0).unwrap();
        let t_mid = t0.sclerp(&t1, 0.5).unwrap();
        assert_point_close(
            t_mid.apply_point([0.0, 0.0, 0.0]).unwrap(),
            [5.0, 0.0, 0.0],
            1e-4,
        );
        assert_study_unit_motor(&t_mid);

        let half = identity.sclerp(&pure_rotation, 0.5).unwrap();
        let rz45 = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_4).unwrap();
        assert_same_transform(&half, &rz45, 1e-4);

        let a = Motor::from_axis_angle([0.0, 1.0, 0.0], 0.3, [1.0, 2.0, 3.0]).unwrap();
        let b = Motor::from_axis_angle([0.0, 1.0, 0.0], 1.1, [4.0, -2.0, 1.0]).unwrap();
        assert_same_transform(&a.sclerp(&b, 0.0).unwrap(), &a, 1e-4);
        assert_same_transform(&a.sclerp(&b, 1.0).unwrap(), &b, 1e-4);
        assert_same_transform(&a.sclerp(&b, -1.0).unwrap(), &a, 1e-4);
        assert_same_transform(&a.sclerp(&b, 2.0).unwrap(), &b, 1e-4);

        let s0 = a.sclerp(&b, 0.25).unwrap();
        let s1 = a.sclerp(&b, 0.5).unwrap();
        let s2 = a.sclerp(&b, 0.75).unwrap();
        let d01 = a.reverse().compose(&s0).unwrap().log().unwrap();
        let d12 = s0.reverse().compose(&s1).unwrap().log().unwrap();
        let d23 = s1.reverse().compose(&s2).unwrap().log().unwrap();
        let norm = |m: &Pga3d| -> f64 {
            let c = m.coefficients();
            ((f64::from(c[3]) * f64::from(c[3]))
                + (f64::from(c[5]) * f64::from(c[5]))
                + (f64::from(c[6]) * f64::from(c[6]))
                + (f64::from(c[9]) * f64::from(c[9]))
                + (f64::from(c[10]) * f64::from(c[10]))
                + (f64::from(c[12]) * f64::from(c[12])))
            .sqrt()
        };
        let n01 = norm(&d01);
        let n12 = norm(&d12);
        let n23 = norm(&d23);
        assert!(
            (n01 - n12).abs() <= 2e-3,
            "screw step mismatch: {n01} vs {n12}"
        );
        assert!(
            (n12 - n23).abs() <= 2e-3,
            "screw step mismatch: {n12} vs {n23}"
        );

        let neg_a = motor_negated(&a);
        let anti = a.sclerp(&neg_a, 0.5).unwrap();
        assert_study_unit_motor(&anti);
        assert_same_transform(&anti, &a, 1e-3);

        assert_eq!(a.sclerp(&b, f32::NAN), Err(GaError::NonFinite));
        assert_eq!(a.sclerp(&b, f32::INFINITY), Err(GaError::NonFinite));
        assert_eq!(a.sclerp(&b, f32::NEG_INFINITY), Err(GaError::NonFinite));
        let mut nan_coeffs = *a.coefficients();
        nan_coeffs[0] = f32::NAN;
        assert_eq!(
            a.sclerp(&raw_motor(nan_coeffs), 0.5),
            Err(GaError::NonFinite)
        );
        let mut odd_coeffs = *b.coefficients();
        odd_coeffs[1] = 0.25;
        assert_eq!(
            a.sclerp(&raw_motor(odd_coeffs), 0.5),
            Err(GaError::InvalidMotor)
        );

        let small_a = Motor::rotation([0.0, 0.0, 1.0], 0.05).unwrap();
        let small_b = Motor::rotation([0.0, 0.0, 1.0], 0.15).unwrap();
        let nlerp_mid = small_a.nlerp(&small_b, 0.5).unwrap();
        let slerp_mid = small_a.slerp(&small_b, 0.5).unwrap();
        let sclerp_mid = small_a.sclerp(&small_b, 0.5).unwrap();
        assert_same_transform(&nlerp_mid, &slerp_mid, 1e-4);
        assert_same_transform(&sclerp_mid, &slerp_mid, 1e-4);
        assert_same_transform(&sclerp_mid, &nlerp_mid, 1e-4);
    }

    fn reference_compose(a: &Motor, b: &Motor) -> Motor {
        let mv = a.multivector().geometric_product(b.multivector()).unwrap();
        Motor::from_unit_even(mv).unwrap().normalize().unwrap()
    }

    fn reference_inverse(m: &Motor) -> Motor {
        let reverse = m.reverse();
        let product = m
            .multivector()
            .geometric_product(reverse.multivector())
            .unwrap();
        let scalar = f64::from(product.coefficients()[0]);
        let inv = 1.0 / scalar;
        let mut acc = [0.0f64; 16];
        let mut i = 0;
        while i < 16 {
            acc[i] = f64::from(reverse.multivector().coefficients()[i]) * inv;
            i += 1;
        }
        let mut coeffs = [0.0f32; 16];
        let mut i = 0;
        while i < 16 {
            coeffs[i] = crate::ga::checked_f32(acc[i]).unwrap();
            i += 1;
        }
        Motor::from_unit_even(Pga3d::from_coefficients(coeffs).unwrap()).unwrap()
    }

    fn reference_apply_point(m: &Motor, point: [f32; 3]) -> [f32; 3] {
        let h = Pga3d::point(point[0], point[1], point[2]).unwrap();
        let t = m.apply_multivector(&h).unwrap();
        t.extract_point(crate::ga::EPSILON).unwrap()
    }

    fn reference_apply_plane(m: &Motor, plane: [f32; 4]) -> [f32; 4] {
        let p = Pga3d::plane(plane[0], plane[1], plane[2], plane[3]).unwrap();
        let t = m.apply_multivector(&p).unwrap();
        t.extract_plane().unwrap()
    }

    #[test]
    fn t115_motor_specialized_paths_parity() {
        let motors = [
            Motor::identity(),
            Motor::translation(1.0, -2.0, 3.5).unwrap(),
            Motor::from_axis_angle([0.0, 0.0, 1.0], 0.7, [0.0, 0.0, 0.0]).unwrap(),
            Motor::from_axis_angle([1.0, 2.0, 3.0], -1.1, [4.0, -5.0, 6.0]).unwrap(),
            Motor::from_axis_angle(
                [0.0, 1.0, 0.0],
                std::f32::consts::FRAC_PI_2,
                [-2.0, 0.5, 9.0],
            )
            .unwrap(),
        ];
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0],
            [-4.5, 0.25, 100.0],
            [0.001, -999.0, 0.5],
        ];
        let planes = [
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, -5.0],
            [0.3, -0.7, 0.2, 9.0],
            [-2.0, 5.0, -1.0, 0.25],
        ];
        for a in &motors {
            let inv = a.inverse().unwrap();
            let ref_inv = reference_inverse(a);
            assert!(inv.approx_eq(&ref_inv, 1e-5));
            for b in &motors {
                let c = a.compose(b).unwrap();
                let c_ref = reference_compose(a, b);
                assert!(
                    c.approx_eq(&c_ref, 1e-5)
                        || c.approx_eq(
                            &Motor {
                                mv: c_ref.multivector().scale(-1.0).unwrap()
                            },
                            1e-5
                        )
                );
            }
            for p in &points {
                let got = a.apply_point(*p).unwrap();
                let expected = reference_apply_point(a, *p);
                for i in 0..3 {
                    assert!(
                        (got[i] - expected[i]).abs() <= 1e-4,
                        "point {p:?} got {got:?} expected {expected:?}"
                    );
                }
            }
            for pl in &planes {
                let got = a.apply_plane(*pl).unwrap();
                let expected = reference_apply_plane(a, *pl);
                for i in 0..4 {
                    assert!(
                        (got[i] - expected[i]).abs() <= 1e-4,
                        "plane {pl:?} got {got:?} expected {expected:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn t115_motor_specialized_error_cases() {
        let m = Motor::from_axis_angle([0.0, 1.0, 0.0], 0.3, [1.0, 2.0, 3.0]).unwrap();
        assert_eq!(m.apply_point([f32::NAN, 0.0, 0.0]), Err(GaError::NonFinite));
        assert_eq!(
            m.apply_point([f32::INFINITY, 0.0, 0.0]),
            Err(GaError::NonFinite)
        );
        assert_eq!(
            m.apply_plane([1.0, 0.0, 0.0, f32::NAN]),
            Err(GaError::NonFinite)
        );
        assert_eq!(
            m.apply_plane([f32::NEG_INFINITY, 0.0, 1.0, 0.0]),
            Err(GaError::NonFinite)
        );
        let mut coeffs = [0.0f32; 16];
        coeffs[0] = 0.0;
        let bad = Motor {
            mv: Pga3d::from_coefficients(coeffs).unwrap(),
        };
        assert_eq!(bad.inverse(), Err(GaError::DegenerateMotor));
        let mut bad2 = [0.0f32; 16];
        bad2[0] = 1.0;
        bad2[9] = 1.0;
        bad2[15] = 5.0;
        let bad_motor = Motor {
            mv: Pga3d::from_coefficients(bad2).unwrap(),
        };
        assert!(bad_motor.inverse().is_err());
    }

    #[test]
    fn t115_pga3d_sandwich_parity_and_benchmark() {
        let motor = Motor::from_axis_angle([1.0, 2.0, 0.5], 0.9, [3.0, -1.0, 2.0]).unwrap();
        let values = [
            Pga3d::point(1.0, 2.0, 3.0).unwrap(),
            Pga3d::plane(0.2, -0.3, 0.9, -4.0).unwrap(),
            Pga3d::from_coefficients({
                let mut c = [0.0f32; 16];
                c[0] = 0.5;
                c[1] = 1.0;
                c[2] = -2.0;
                c[3] = 0.25;
                c[4] = 3.0;
                c[5] = -0.5;
                c[6] = 0.75;
                c[7] = 1.0;
                c[8] = -1.0;
                c[9] = 0.1;
                c[10] = 0.2;
                c[11] = -0.3;
                c[12] = 0.4;
                c[13] = 0.6;
                c[14] = -0.7;
                c[15] = 0.05;
                c
            })
            .unwrap(),
        ];
        for v in &values {
            let got = v.sandwich(&motor).unwrap();
            let expected = motor.apply_multivector(v).unwrap();
            assert!(got.approx_eq(&expected, 1e-5));
        }
        let a = Motor::from_axis_angle([0.2, 0.7, -0.1], 0.33, [5.0, -2.0, 1.0]).unwrap();
        let b = Motor::from_axis_angle([-0.4, 0.3, 0.8], -1.2, [0.1, 0.2, -0.3]).unwrap();
        let p = [1.0f32, 2.0, 3.0];
        let pl = [0.1f32, -0.2, 0.9, 3.0];
        let iters = 20_000u32;
        let t0 = std::time::Instant::now();
        let mut acc = 0.0f32;
        let mut i = 0u32;
        while i < iters {
            let c = a.compose(&b).unwrap();
            let inv = c.inverse().unwrap();
            let pp = inv.apply_point(p).unwrap();
            let ppl = inv.apply_plane(pl).unwrap();
            acc += pp[0] + ppl[3];
            i += 1;
        }
        let specialized = t0.elapsed();
        let t1 = std::time::Instant::now();
        let mut acc2 = 0.0f32;
        let mut j = 0u32;
        while j < iters {
            let c = reference_compose(&a, &b);
            let inv = reference_inverse(&c);
            let pp = reference_apply_point(&inv, p);
            let ppl = reference_apply_plane(&inv, pl);
            acc2 += pp[0] + ppl[3];
            j += 1;
        }
        let reference = t1.elapsed();
        assert!((acc - acc2).abs() < 1e-2);
        eprintln!("T-115 bench iters={iters} specialized={specialized:?} reference={reference:?}");
    }
}
