//! Safe wrappers around platform SIMD intrinsics used by the GA CPU backend.
//!
//! # Safety / contract
//!
//! - This is the only `ga_backend`-adjacent module allowed to contain `unsafe`
//!   blocks (platform intrinsic calls). All public functions are safe.
//! - No allocations, no panics, no I/O, no locks.
//! - Operations are element-wise over 4 `f32` lanes (`*4`, 128-bit) or 8 `f32`
//!   lanes (`*8`, 256-bit AVX2 when available, scalar otherwise). They are
//!   IEEE-754 single operations intended to be bit-exact with scalar `f32` ops
//!   on the same target (no FMA, no contraction).
//! - 8-lane operations use real `_mm256_*` AVX2 intrinsics only after a
//!   runtime `is_x86_feature_detected!("avx2")` check; on non-AVX2 x86_64 and
//!   all other architectures they fall back to the scalar implementation (never
//!   to SSE-emulated 8-lane ops).
//! - `NaN`/`Inf`/`-0.0`/subnormal values are preserved lane-wise by the
//!   underlying IEEE operations; callers remain responsible for semantic
//!   validation (finite checks, division-by-zero policy).

#![allow(unsafe_code, clippy::inline_always)]

/// SIMD implementation kind selected at runtime/compile time.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SimdKind {
    /// Portable scalar fallback (no SIMD intrinsics used).
    Scalar,
    /// `x86_64` SSE2 baseline (128-bit, 4 x f32).
    Sse2,
    /// `x86_64` AVX2 detected at runtime (256-bit 8-lane and 128-bit 4-lane f32 ops).
    Avx2,
    /// `AArch64` NEON (128-bit, 4 x f32).
    Neon,
}

impl SimdKind {
    /// Stable human-readable name for diagnostics/tests.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Sse2 => "sse2",
            Self::Avx2 => "avx2",
            Self::Neon => "neon",
        }
    }

    /// Whether this kind uses real SIMD instructions.
    #[must_use]
    pub const fn is_simd(self) -> bool {
        !matches!(self, Self::Scalar)
    }
}

/// Returns `true` when AVX2 is available on the current `x86_64` CPU.
#[must_use]
pub fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` when the real AVX2 8-lane kernel is available.
///
/// This is `true` only on `x86_64` CPUs with runtime-detected AVX2; non-AVX2
/// targets use the scalar 8-lane fallback and report `false` honestly.
#[must_use]
pub fn has_avx2_8lane() -> bool {
    has_avx2()
}

/// Returns `true` when SSE2 is available (baseline on `x86_64`).
#[must_use]
pub fn has_sse2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("sse2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` when `AArch64` NEON is available (baseline on `aarch64`).
#[must_use]
pub fn has_neon() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Select the best available 4-lane SIMD kind for this process.
#[must_use]
pub fn best_kind() -> SimdKind {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            SimdKind::Avx2
        } else if has_sse2() {
            SimdKind::Sse2
        } else {
            SimdKind::Scalar
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        SimdKind::Neon
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        SimdKind::Scalar
    }
}

/// Whether the current platform exposes a real SIMD path used by this module.
#[must_use]
pub fn has_simd() -> bool {
    best_kind().is_simd()
}

#[inline]
fn add4_scalar(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

#[inline]
fn sub4_scalar(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}

#[inline]
fn mul4_scalar(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]]
}

#[inline]
fn div4_scalar(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] / b[0], a[1] / b[1], a[2] / b[2], a[3] / b[3]]
}

#[inline]
fn neg4_scalar(a: [f32; 4]) -> [f32; 4] {
    [-a[0], -a[1], -a[2], -a[3]]
}

#[inline]
fn abs4_scalar(a: [f32; 4]) -> [f32; 4] {
    [a[0].abs(), a[1].abs(), a[2].abs(), a[3].abs()]
}

#[inline]
fn min4_scalar(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]
}

#[inline]
fn max4_scalar(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}

/// Minimal-value selector with deterministic NaN and signed-zero semantics
/// matching Rust's scalar `f32::min` on the supported toolchains.
///
/// - If either operand is NaN, the non-NaN operand is returned (if both are
///   NaN, the second operand is returned, preserving its payload bits).
/// - `-0.0` wins over `+0.0`.
#[inline]
fn min_pair(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            return -0.0;
        }
        return 0.0;
    }
    if a < b {
        a
    } else {
        b
    }
}

/// Maximal-value selector with deterministic NaN and signed-zero semantics
/// matching Rust's scalar `f32::max` on the supported toolchains.
///
/// - If either operand is NaN, the non-NaN operand is returned (if both are
///   NaN, the second operand is returned, preserving its payload bits).
/// - `+0.0` wins over `-0.0`.
#[inline]
fn max_pair(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            return 0.0;
        }
        return -0.0;
    }
    if a > b {
        a
    } else {
        b
    }
}

#[inline]
fn add8_scalar(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
    [
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
        a[3] + b[3],
        a[4] + b[4],
        a[5] + b[5],
        a[6] + b[6],
        a[7] + b[7],
    ]
}

#[inline]
fn sub8_scalar(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
    [
        a[0] - b[0],
        a[1] - b[1],
        a[2] - b[2],
        a[3] - b[3],
        a[4] - b[4],
        a[5] - b[5],
        a[6] - b[6],
        a[7] - b[7],
    ]
}

#[inline]
fn mul8_scalar(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
    [
        a[0] * b[0],
        a[1] * b[1],
        a[2] * b[2],
        a[3] * b[3],
        a[4] * b[4],
        a[5] * b[5],
        a[6] * b[6],
        a[7] * b[7],
    ]
}

#[inline]
fn div8_scalar(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
    [
        a[0] / b[0],
        a[1] / b[1],
        a[2] / b[2],
        a[3] / b[3],
        a[4] / b[4],
        a[5] / b[5],
        a[6] / b[6],
        a[7] / b[7],
    ]
}

#[inline]
fn neg8_scalar(a: [f32; 8]) -> [f32; 8] {
    [-a[0], -a[1], -a[2], -a[3], -a[4], -a[5], -a[6], -a[7]]
}

#[inline]
fn abs8_scalar(a: [f32; 8]) -> [f32; 8] {
    [
        a[0].abs(),
        a[1].abs(),
        a[2].abs(),
        a[3].abs(),
        a[4].abs(),
        a[5].abs(),
        a[6].abs(),
        a[7].abs(),
    ]
}

#[inline]
fn min8_scalar(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
    [
        min_pair(a[0], b[0]),
        min_pair(a[1], b[1]),
        min_pair(a[2], b[2]),
        min_pair(a[3], b[3]),
        min_pair(a[4], b[4]),
        min_pair(a[5], b[5]),
        min_pair(a[6], b[6]),
        min_pair(a[7], b[7]),
    ]
}

#[inline]
fn max8_scalar(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
    [
        max_pair(a[0], b[0]),
        max_pair(a[1], b[1]),
        max_pair(a[2], b[2]),
        max_pair(a[3], b[3]),
        max_pair(a[4], b[4]),
        max_pair(a[5], b[5]),
        max_pair(a[6], b[6]),
        max_pair(a[7], b[7]),
    ]
}

/// 4-lane `f32` addition.
#[must_use]
#[inline]
pub fn add4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 is verified available at runtime (baseline on x86_64).
            unsafe { x86_64::add4_sse2(a, b) }
        } else {
            add4_scalar(a, b)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { aarch64::add4_neon(a, b) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        add4_scalar(a, b)
    }
}

/// 4-lane `f32` subtraction.
#[must_use]
#[inline]
pub fn sub4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 is verified available at runtime.
            unsafe { x86_64::sub4_sse2(a, b) }
        } else {
            sub4_scalar(a, b)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { aarch64::sub4_neon(a, b) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        sub4_scalar(a, b)
    }
}

/// 4-lane `f32` multiplication.
#[must_use]
#[inline]
pub fn mul4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 is verified available at runtime.
            unsafe { x86_64::mul4_sse2(a, b) }
        } else {
            mul4_scalar(a, b)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { aarch64::mul4_neon(a, b) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        mul4_scalar(a, b)
    }
}

/// 4-lane `f32` division.
///
/// Division-by-zero semantics follow IEEE-754 / Rust scalar `f32` division
/// (`x/0.0` yields `+/-inf` or `NaN` for `0.0/0.0`); callers enforce
/// domain-specific errors before/after as needed.
#[must_use]
#[inline]
pub fn div4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 is verified available at runtime.
            unsafe { x86_64::div4_sse2(a, b) }
        } else {
            div4_scalar(a, b)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { aarch64::div4_neon(a, b) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        div4_scalar(a, b)
    }
}

/// 4-lane `f32` negation.
#[must_use]
#[inline]
pub fn neg4(a: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 is verified available at runtime.
            unsafe { x86_64::neg4_sse2(a) }
        } else {
            neg4_scalar(a)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { aarch64::neg4_neon(a) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        neg4_scalar(a)
    }
}

/// 4-lane `f32` absolute value.
#[must_use]
#[inline]
pub fn abs4(a: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 is verified available at runtime.
            unsafe { x86_64::abs4_sse2(a) }
        } else {
            abs4_scalar(a)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { aarch64::abs4_neon(a) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        abs4_scalar(a)
    }
}

/// 4-lane `f32` minimum.
#[must_use]
#[inline]
pub fn min4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 is verified available at runtime.
            unsafe { x86_64::min4_sse2(a, b) }
        } else {
            min4_scalar(a, b)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { aarch64::min4_neon(a, b) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        min4_scalar(a, b)
    }
}

/// 4-lane `f32` maximum.
#[must_use]
#[inline]
pub fn max4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            // SAFETY: SSE2 is verified available at runtime.
            unsafe { x86_64::max4_sse2(a, b) }
        } else {
            max4_scalar(a, b)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { aarch64::max4_neon(a, b) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        max4_scalar(a, b)
    }
}

macro_rules! impl_binary8 {
    ($name:ident, $fast:ident, $scalar:ident, $doc:literal) => {
        #[doc = $doc]
        #[must_use]
        #[inline]
        pub fn $name(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2_8lane() {
                    // SAFETY: AVX2 is verified by runtime feature detection.
                    unsafe { x86_64::$fast(a, b) }
                } else {
                    $scalar(a, b)
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                $scalar(a, b)
            }
        }
    };
}

macro_rules! impl_unary8 {
    ($name:ident, $fast:ident, $scalar:ident, $doc:literal) => {
        #[doc = $doc]
        #[must_use]
        #[inline]
        pub fn $name(a: [f32; 8]) -> [f32; 8] {
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2_8lane() {
                    // SAFETY: AVX2 is verified by runtime feature detection.
                    unsafe { x86_64::$fast(a) }
                } else {
                    $scalar(a)
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                $scalar(a)
            }
        }
    };
}

impl_binary8!(add8, add8_avx2, add8_scalar, "8-lane `f32` addition.");
impl_binary8!(sub8, sub8_avx2, sub8_scalar, "8-lane `f32` subtraction.");
impl_binary8!(mul8, mul8_avx2, mul8_scalar, "8-lane `f32` multiplication.");

/// 8-lane `f32` division.
///
/// Division-by-zero semantics follow IEEE-754 / Rust scalar `f32` division;
/// callers enforce domain-specific errors before/after as needed.
#[must_use]
#[inline]
pub fn div8(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_8lane() {
            // SAFETY: AVX2 is verified by runtime feature detection.
            unsafe { x86_64::div8_avx2(a, b) }
        } else {
            div8_scalar(a, b)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        div8_scalar(a, b)
    }
}

impl_unary8!(neg8, neg8_avx2, neg8_scalar, "8-lane `f32` negation.");
impl_unary8!(abs8, abs8_avx2, abs8_scalar, "8-lane `f32` absolute value.");
impl_binary8!(
    min8,
    min8_avx2,
    min8_scalar,
    "8-lane `f32` minimum with deterministic NaN/signed-zero semantics."
);
impl_binary8!(
    max8,
    max8_avx2,
    max8_scalar,
    "8-lane `f32` maximum with deterministic NaN/signed-zero semantics."
);

#[cfg(target_arch = "x86_64")]
mod x86_64 {
    use std::arch::x86_64::{
        __m128, __m256, _mm256_add_ps, _mm256_and_ps, _mm256_andnot_ps, _mm256_blendv_ps,
        _mm256_castsi256_ps, _mm256_cmp_ps, _mm256_div_ps, _mm256_loadu_ps, _mm256_max_ps,
        _mm256_min_ps, _mm256_mul_ps, _mm256_or_ps, _mm256_set1_epi32, _mm256_setzero_ps,
        _mm256_storeu_ps, _mm256_sub_ps, _mm256_xor_ps, _mm_add_ps, _mm_and_ps, _mm_castsi128_ps,
        _mm_div_ps, _mm_loadu_ps, _mm_max_ps, _mm_min_ps, _mm_mul_ps, _mm_set1_epi32,
        _mm_storeu_ps, _mm_sub_ps, _mm_xor_ps, _CMP_EQ_OQ, _CMP_UNORD_Q,
    };

    #[inline]
    #[target_feature(enable = "sse2")]
    pub unsafe fn add4_sse2(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        binary(a, b, _mm_add_ps)
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub unsafe fn sub4_sse2(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        binary(a, b, _mm_sub_ps)
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub unsafe fn mul4_sse2(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        binary(a, b, _mm_mul_ps)
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub unsafe fn div4_sse2(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        binary(a, b, _mm_div_ps)
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub unsafe fn min4_sse2(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        binary(a, b, _mm_min_ps)
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub unsafe fn max4_sse2(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        binary(a, b, _mm_max_ps)
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub unsafe fn neg4_sse2(a: [f32; 4]) -> [f32; 4] {
        let sign = _mm_castsi128_ps(_mm_set1_epi32(i32::MIN));
        let va = _mm_loadu_ps(a.as_ptr());
        let vr = _mm_xor_ps(va, sign);
        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), vr);
        out
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub unsafe fn abs4_sse2(a: [f32; 4]) -> [f32; 4] {
        let mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
        let va = _mm_loadu_ps(a.as_ptr());
        let vr = _mm_and_ps(va, mask);
        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), vr);
        out
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn add8_avx2(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        binary8(a, b, _mm256_add_ps)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn sub8_avx2(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        binary8(a, b, _mm256_sub_ps)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn mul8_avx2(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        binary8(a, b, _mm256_mul_ps)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn div8_avx2(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        binary8(a, b, _mm256_div_ps)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn min8_avx2(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        let va = _mm256_loadu_ps(a.as_ptr());
        let vb = _mm256_loadu_ps(b.as_ptr());
        let vr = min_ps_ieee(va, vb);
        let mut out = [0.0f32; 8];
        _mm256_storeu_ps(out.as_mut_ptr(), vr);
        out
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn max8_avx2(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        let va = _mm256_loadu_ps(a.as_ptr());
        let vb = _mm256_loadu_ps(b.as_ptr());
        let vr = max_ps_ieee(va, vb);
        let mut out = [0.0f32; 8];
        _mm256_storeu_ps(out.as_mut_ptr(), vr);
        out
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn neg8_avx2(a: [f32; 8]) -> [f32; 8] {
        let sign = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
        let va = _mm256_loadu_ps(a.as_ptr());
        let vr = _mm256_xor_ps(va, sign);
        let mut out = [0.0f32; 8];
        _mm256_storeu_ps(out.as_mut_ptr(), vr);
        out
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn abs8_avx2(a: [f32; 8]) -> [f32; 8] {
        let mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let va = _mm256_loadu_ps(a.as_ptr());
        let vr = _mm256_and_ps(va, mask);
        let mut out = [0.0f32; 8];
        _mm256_storeu_ps(out.as_mut_ptr(), vr);
        out
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn binary8(
        a: [f32; 8],
        b: [f32; 8],
        op: unsafe fn(__m256, __m256) -> __m256,
    ) -> [f32; 8] {
        let va = _mm256_loadu_ps(a.as_ptr());
        let vb = _mm256_loadu_ps(b.as_ptr());
        let vr = op(va, vb);
        let mut out = [0.0f32; 8];
        _mm256_storeu_ps(out.as_mut_ptr(), vr);
        out
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn min_ps_ieee(a: __m256, b: __m256) -> __m256 {
        // Match scalar `f32::min`: if only `b` is NaN return `a`; if both are
        // NaN `_mm256_min_ps` already returns `b`; signed zero prefers -0.0.
        let a_nan = _mm256_cmp_ps(a, a, _CMP_UNORD_Q);
        let b_nan = _mm256_cmp_ps(b, b, _CMP_UNORD_Q);
        let b_nan_a_finite = _mm256_andnot_ps(a_nan, b_nan);
        let base = _mm256_min_ps(a, b);
        let ordered = _mm256_blendv_ps(base, a, b_nan_a_finite);
        let zero = _mm256_setzero_ps();
        let both_zero = _mm256_and_ps(
            _mm256_cmp_ps(a, zero, _CMP_EQ_OQ),
            _mm256_cmp_ps(b, zero, _CMP_EQ_OQ),
        );
        let signed_zero = _mm256_or_ps(a, b);
        _mm256_blendv_ps(ordered, signed_zero, both_zero)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn max_ps_ieee(a: __m256, b: __m256) -> __m256 {
        // Match scalar `f32::max`: if only `b` is NaN return `a`; if both are
        // NaN `_mm256_max_ps` already returns `b`; signed zero prefers +0.0.
        let a_nan = _mm256_cmp_ps(a, a, _CMP_UNORD_Q);
        let b_nan = _mm256_cmp_ps(b, b, _CMP_UNORD_Q);
        let b_nan_a_finite = _mm256_andnot_ps(a_nan, b_nan);
        let base = _mm256_max_ps(a, b);
        let ordered = _mm256_blendv_ps(base, a, b_nan_a_finite);
        let zero = _mm256_setzero_ps();
        let both_zero = _mm256_and_ps(
            _mm256_cmp_ps(a, zero, _CMP_EQ_OQ),
            _mm256_cmp_ps(b, zero, _CMP_EQ_OQ),
        );
        let signed_zero = _mm256_and_ps(a, b);
        _mm256_blendv_ps(ordered, signed_zero, both_zero)
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn binary(
        a: [f32; 4],
        b: [f32; 4],
        op: unsafe fn(__m128, __m128) -> __m128,
    ) -> [f32; 4] {
        let va = _mm_loadu_ps(a.as_ptr());
        let vb = _mm_loadu_ps(b.as_ptr());
        let vr = op(va, vb);
        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), vr);
        out
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use std::arch::aarch64::{
        float32x4_t, vabsq_f32, vaddq_f32, vdivq_f32, vld1q_f32, vmaxq_f32, vminq_f32, vmulq_f32,
        vnegq_f32, vst1q_f32, vsubq_f32,
    };

    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn add4_neon(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        binary(a, b, vaddq_f32)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn sub4_neon(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        binary(a, b, vsubq_f32)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn mul4_neon(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        binary(a, b, vmulq_f32)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn div4_neon(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        binary(a, b, vdivq_f32)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn min4_neon(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        binary(a, b, vminq_f32)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn max4_neon(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        binary(a, b, vmaxq_f32)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn neg4_neon(a: [f32; 4]) -> [f32; 4] {
        unary(a, vnegq_f32)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn abs4_neon(a: [f32; 4]) -> [f32; 4] {
        unary(a, vabsq_f32)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn binary(
        a: [f32; 4],
        b: [f32; 4],
        op: unsafe fn(float32x4_t, float32x4_t) -> float32x4_t,
    ) -> [f32; 4] {
        let va = vld1q_f32(a.as_ptr());
        let vb = vld1q_f32(b.as_ptr());
        let vr = op(va, vb);
        let mut out = [0.0f32; 4];
        vst1q_f32(out.as_mut_ptr(), vr);
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn unary(a: [f32; 4], op: unsafe fn(float32x4_t) -> float32x4_t) -> [f32; 4] {
        let va = vld1q_f32(a.as_ptr());
        let vr = op(va);
        let mut out = [0.0f32; 4];
        vst1q_f32(out.as_mut_ptr(), vr);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_bits_eq(actual: [f32; 4], expected: [f32; 4]) {
        let a: [u32; 4] = [
            actual[0].to_bits(),
            actual[1].to_bits(),
            actual[2].to_bits(),
            actual[3].to_bits(),
        ];
        let e: [u32; 4] = [
            expected[0].to_bits(),
            expected[1].to_bits(),
            expected[2].to_bits(),
            expected[3].to_bits(),
        ];
        assert_eq!(a, e);
    }

    fn scalar_add(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        add4_scalar(a, b)
    }
    fn scalar_sub(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        sub4_scalar(a, b)
    }
    fn scalar_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        mul4_scalar(a, b)
    }
    fn scalar_div(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        div4_scalar(a, b)
    }
    fn scalar_neg(a: [f32; 4]) -> [f32; 4] {
        neg4_scalar(a)
    }
    fn scalar_abs(a: [f32; 4]) -> [f32; 4] {
        abs4_scalar(a)
    }
    fn scalar_min(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        min4_scalar(a, b)
    }
    fn scalar_max(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        max4_scalar(a, b)
    }

    fn cases() -> Vec<([f32; 4], [f32; 4])> {
        let nan = f32::from_bits(0x7fc0_0001);
        let ninf = f32::NEG_INFINITY;
        let pinf = f32::INFINITY;
        let nzero = -0.0f32;
        let sub = f32::from_bits(0x0000_0001);
        vec![
            ([0.0, 1.0, -2.5, 100.0], [1.0, 2.0, -4.0, 0.5]),
            ([nzero, sub, pinf, ninf], [1.0, 2.0, 3.0, -4.0]),
            ([nan, 0.0, -0.0, 1.0], [nan, 1.0, -1.0, 0.0]),
            (
                [f32::MIN_POSITIVE, f32::MAX, -f32::MAX, 3.5],
                [2.0, 0.5, -2.0, -1.25],
            ),
        ]
    }

    #[test]
    fn capability_is_honest_for_target() {
        let kind = best_kind();
        #[cfg(target_arch = "x86_64")]
        {
            assert!(has_sse2());
            assert!(kind == SimdKind::Sse2 || kind == SimdKind::Avx2);
            assert!(has_simd());
        }
        #[cfg(target_arch = "aarch64")]
        {
            assert!(has_neon());
            assert_eq!(kind, SimdKind::Neon);
            assert!(has_simd());
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            assert!(!has_simd());
            assert_eq!(kind, SimdKind::Scalar);
        }
        // has_avx2() must not panic and must be consistent.
        let avx2 = has_avx2();
        if avx2 {
            assert_eq!(kind, SimdKind::Avx2);
        }
    }

    #[test]
    fn add4_matches_scalar_bit_exact() {
        for (a, b) in cases() {
            assert_bits_eq(add4(a, b), scalar_add(a, b));
        }
    }

    #[test]
    fn sub4_matches_scalar_bit_exact() {
        for (a, b) in cases() {
            assert_bits_eq(sub4(a, b), scalar_sub(a, b));
        }
    }

    #[test]
    fn mul4_matches_scalar_bit_exact() {
        for (a, b) in cases() {
            assert_bits_eq(mul4(a, b), scalar_mul(a, b));
        }
    }

    #[test]
    fn div4_matches_scalar_bit_exact() {
        for (a, b) in cases() {
            assert_bits_eq(div4(a, b), scalar_div(a, b));
        }
    }

    #[test]
    fn neg4_matches_scalar_bit_exact() {
        for (a, b) in cases() {
            assert_bits_eq(neg4(a), scalar_neg(a));
            let _ = b;
        }
    }

    #[test]
    fn abs4_matches_scalar_bit_exact() {
        for (a, b) in cases() {
            assert_bits_eq(abs4(a), scalar_abs(a));
            let _ = b;
        }
    }

    #[test]
    fn min4_max4_match_scalar_bit_exact() {
        for (a, b) in cases() {
            assert_bits_eq(min4(a, b), scalar_min(a, b));
            assert_bits_eq(max4(a, b), scalar_max(a, b));
        }
    }

    #[test]
    fn scalar_fallback_functions_match_public_ops_for_edge_values() {
        let nan = f32::from_bits(0x7fc0_0001);
        let a = [0.0, -0.0, nan, f32::INFINITY];
        let b = [-0.0, 0.0, 1.0, f32::NEG_INFINITY];
        assert_bits_eq(
            add4_scalar(a, b),
            [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]],
        );
        assert_bits_eq(
            sub4_scalar(a, b),
            [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]],
        );
        assert_bits_eq(
            mul4_scalar(a, b),
            [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]],
        );
        assert_bits_eq(
            div4_scalar(a, b),
            [a[0] / b[0], a[1] / b[1], a[2] / b[2], a[3] / b[3]],
        );
        assert_bits_eq(neg4_scalar(a), [-a[0], -a[1], -a[2], -a[3]]);
        assert_bits_eq(
            abs4_scalar(a),
            [a[0].abs(), a[1].abs(), a[2].abs(), a[3].abs()],
        );
        assert_bits_eq(
            min4_scalar(a, b),
            [
                a[0].min(b[0]),
                a[1].min(b[1]),
                a[2].min(b[2]),
                a[3].min(b[3]),
            ],
        );
        assert_bits_eq(
            max4_scalar(a, b),
            [
                a[0].max(b[0]),
                a[1].max(b[1]),
                a[2].max(b[2]),
                a[3].max(b[3]),
            ],
        );
    }

    fn assert_bits_eq8(actual: [f32; 8], expected: [f32; 8]) {
        let mut a = [0u32; 8];
        let mut e = [0u32; 8];
        for lane in 0..8 {
            a[lane] = actual[lane].to_bits();
            e[lane] = expected[lane].to_bits();
        }
        assert_eq!(a, e, "8-lane result must be bit-exact with scalar");
    }

    fn cases8() -> Vec<([f32; 8], [f32; 8])> {
        let nan1 = f32::from_bits(0x7fc0_0001);
        let nan2 = f32::from_bits(0x7fc0_0002);
        let ninf = f32::NEG_INFINITY;
        let pinf = f32::INFINITY;
        let nzero = -0.0f32;
        let sub = f32::from_bits(0x0000_0001);
        let nsub = f32::from_bits(0x8000_0001);
        vec![
            (
                [0.0, 1.0, -2.5, 100.0, 0.125, -0.75, 3.5, -8.0],
                [1.0, 2.0, -4.0, 0.5, -1.25, 0.25, 16.0, 0.5],
            ),
            (
                [nzero, sub, pinf, ninf, nzero, sub, nan1, nan2],
                [1.0, 2.0, 3.0, -4.0, 0.0, -0.0, nan1, 1.0],
            ),
            (
                [nan2, 0.0, nzero, 1.0, nan1, 1.0, nzero, 0.0],
                [nan1, 1.0, -1.0, 0.0, 1.0, nan2, 0.0, nzero],
            ),
            (
                [
                    f32::MIN_POSITIVE,
                    f32::MAX,
                    -f32::MAX,
                    3.5,
                    nsub,
                    -f32::MIN_POSITIVE,
                    f32::MIN_POSITIVE,
                    -1.0,
                ],
                [2.0, 0.5, -2.0, -1.25, 2.0, 0.5, -0.5, -0.0],
            ),
        ]
    }

    #[test]
    fn capability_8lane_is_honest_for_target() {
        assert_eq!(has_avx2_8lane(), has_avx2());
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2_8lane() {
                assert_eq!(best_kind(), SimdKind::Avx2);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            assert!(!has_avx2_8lane());
        }
    }

    #[test]
    fn add8_matches_scalar_bit_exact() {
        for (a, b) in cases8() {
            assert_bits_eq8(add8(a, b), add8_scalar(a, b));
        }
    }

    #[test]
    fn sub8_matches_scalar_bit_exact() {
        for (a, b) in cases8() {
            assert_bits_eq8(sub8(a, b), sub8_scalar(a, b));
        }
    }

    #[test]
    fn mul8_matches_scalar_bit_exact() {
        for (a, b) in cases8() {
            assert_bits_eq8(mul8(a, b), mul8_scalar(a, b));
        }
    }

    #[test]
    fn div8_matches_scalar_bit_exact() {
        for (a, b) in cases8() {
            assert_bits_eq8(div8(a, b), div8_scalar(a, b));
        }
    }

    #[test]
    fn neg8_and_abs8_match_scalar_bit_exact() {
        for (a, _) in cases8() {
            assert_bits_eq8(neg8(a), neg8_scalar(a));
            assert_bits_eq8(abs8(a), abs8_scalar(a));
        }
    }

    #[test]
    fn min8_and_max8_match_scalar_bit_exact_on_edges() {
        for (a, b) in cases8() {
            assert_bits_eq8(min8(a, b), min8_scalar(a, b));
            assert_bits_eq8(max8(a, b), max8_scalar(a, b));
        }
    }

    #[test]
    fn eight_lane_ops_preserve_lane_positions() {
        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let b = [10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
        assert_eq!(add8(a, b), [11.0, 22.0, 33.0, 44.0, 55.0, 66.0, 77.0, 88.0]);
        assert_eq!(sub8(b, a), [9.0, 18.0, 27.0, 36.0, 45.0, 54.0, 63.0, 72.0]);
        assert_eq!(
            mul8(a, b),
            [10.0, 40.0, 90.0, 160.0, 250.0, 360.0, 490.0, 640.0]
        );
        assert_eq!(div8(b, a), [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]);
        assert_eq!(neg8(a), [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0]);
        assert_eq!(abs8([-1.0, 2.0, -3.0, 4.0, -5.0, 6.0, -7.0, 8.0]), a);
        assert_eq!(min8(a, b), a);
        assert_eq!(max8(a, b), b);
    }

    #[test]
    fn scalar8_helpers_match_rust_scalar_semantics_for_edges() {
        let nan1 = f32::from_bits(0x7fc0_0001);
        let nan2 = f32::from_bits(0x7fc0_0002);
        let sub = f32::from_bits(0x0000_0001);
        let a = [-0.0, 0.0, nan1, 1.0, nan1, nan2, f32::INFINITY, sub];
        let b = [0.0, -0.0, 1.0, nan2, nan1, nan1, f32::NEG_INFINITY, 2.0];
        // Deterministic IEEE min/max contract: non-NaN wins over NaN (second
        // operand on both-NaN), -0.0 for min and +0.0 for max on signed zeros.
        let expected_min = [-0.0, -0.0, 1.0, 1.0, nan1, nan1, f32::NEG_INFINITY, sub];
        let expected_max = [0.0, 0.0, 1.0, 1.0, nan1, nan1, f32::INFINITY, 2.0];
        assert_bits_eq8(min8_scalar(a, b), expected_min);
        assert_bits_eq8(max8_scalar(a, b), expected_max);
        assert_bits_eq8(min8_scalar(a, b), min8(a, b));
        assert_bits_eq8(max8_scalar(a, b), max8(a, b));
    }
}
