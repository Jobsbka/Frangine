//! CUDA/PTX color grading and tone mapping (LIGHT-001d).
//!
//! GPU implementation of the same contract as
//! [`crate::render::ColorGradeSettings::apply_to_hdr_rgba`] /
//! [`crate::render::ColorGradeSettings::apply_to_rgba8`] using the existing
//! [`crate::platform_cuda`] driver wrapper and a PTX 8.0 (`sm_80`) kernel.
//!
//! # Math parity
//! The kernel applies the same operation order as the CPU reference:
//! exposure (`2^ev`) -> white balance gains -> contrast around 0.18 ->
//! Rec.709 saturation -> vignette -> tone map -> gamma encode (`pow(x, 1/gamma)`).
//! Alpha is preserved (HDR: clamped 0..1; RGBA8: original byte round-trip).
//!
//! PTX uses `ex2.approx` / `lg2.approx` for power/gamma/sRGB-decode steps, so
//! results may differ from CPU `f32::powf` by a small number of LSBs. The real
//! RTX 3060 parity tests document the observed delta and enforce a tight bound.
//!
//! # Safety
//! No `unsafe` code lives in this module; CUDA FFI is isolated in
//! [`crate::platform_cuda`].

use std::error::Error;
use std::fmt;

use crate::platform_cuda::{
    self, CudaArg, CudaBuffer, CudaContext, CudaError, CudaFunction, CudaModule,
};
use crate::render::{
    ColorGradeError, ColorGradeSettings, ToneMapOperator, MAX_COLOR_GRADE_DIMENSION,
    MAX_COLOR_GRADE_PIXELS,
};

/// Maximum image dimension accepted by CUDA color grading (matches CPU contract).
pub const MAX_CUDA_GRADE_DIMENSION: u32 = MAX_COLOR_GRADE_DIMENSION;
/// Maximum pixel count accepted by CUDA color grading (matches CPU contract).
pub const MAX_CUDA_GRADE_PIXELS: usize = MAX_COLOR_GRADE_PIXELS;
/// PTX kernel block size (threads per block).
pub const BLOCK_SIZE: u32 = 256;

/// Typed error for CUDA color grading.
#[derive(Clone, Debug, PartialEq)]
pub enum CudaGradeError {
    /// CUDA driver/device is unavailable.
    NotAvailable(String),
    /// CUDA driver/runtime error.
    Cuda(String),
    /// Invalid color grade settings.
    InvalidSettings(String),
    /// Invalid image dimensions.
    InvalidDimensions {
        /// Provided width.
        width: u32,
        /// Provided height.
        height: u32,
    },
    /// Pixel buffer length does not match dimensions.
    PixelCountMismatch {
        /// Expected pixel count.
        expected: usize,
        /// Actual pixel count.
        actual: usize,
    },
    /// Dimension/pixel limit exceeded.
    Limit(String),
    /// Non-finite input pixel component.
    NonFiniteInput {
        /// Pixel index.
        index: usize,
        /// Channel name (`r`, `g`, `b`, or `a`).
        channel: &'static str,
    },
    /// Internal/output size mismatch.
    OutputMismatch {
        /// Expected value count.
        expected: usize,
        /// Actual value count.
        actual: usize,
    },
}

impl fmt::Display for CudaGradeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAvailable(msg) => write!(f, "CUDA color grade unavailable: {msg}"),
            Self::Cuda(msg) => write!(f, "CUDA color grade error: {msg}"),
            Self::InvalidSettings(msg) => write!(f, "invalid color grade settings: {msg}"),
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid color grade dimensions: {width}x{height}")
            }
            Self::PixelCountMismatch { expected, actual } => write!(
                f,
                "color grade pixel count mismatch: expected {expected}, got {actual}"
            ),
            Self::Limit(msg) => write!(f, "CUDA color grade limit exceeded: {msg}"),
            Self::NonFiniteInput { index, channel } => write!(
                f,
                "non-finite color grade input at pixel {index} channel {channel}"
            ),
            Self::OutputMismatch { expected, actual } => write!(
                f,
                "CUDA color grade output mismatch: expected {expected}, got {actual}"
            ),
        }
    }
}

impl Error for CudaGradeError {}

impl From<CudaError> for CudaGradeError {
    fn from(value: CudaError) -> Self {
        match value {
            CudaError::NotAvailable(msg) => Self::NotAvailable(msg),
            other => Self::Cuda(other.to_string()),
        }
    }
}

impl From<ColorGradeError> for CudaGradeError {
    fn from(value: ColorGradeError) -> Self {
        let msg = value.to_string();
        match value {
            ColorGradeError::InvalidDimensions { width, height } => {
                Self::InvalidDimensions { width, height }
            }
            ColorGradeError::PixelCountMismatch { expected, actual } => {
                Self::PixelCountMismatch { expected, actual }
            }
            ColorGradeError::PixelCountOverflow | ColorGradeError::LimitExceeded { .. } => {
                Self::Limit(msg)
            }
            ColorGradeError::NonFiniteInput { index, channel } => {
                Self::NonFiniteInput { index, channel }
            }
            ColorGradeError::InvalidSetting { .. }
            | ColorGradeError::OgonTooLarge { .. }
            | ColorGradeError::JsonNotAllowed
            | ColorGradeError::Ogon(_)
            | ColorGradeError::InvalidOgon(_)
            | ColorGradeError::UnsupportedFormat(_)
            | ColorGradeError::UnsupportedSchema(_) => Self::InvalidSettings(msg),
        }
    }
}

fn validate_dimensions(width: u32, height: u32) -> Result<usize, CudaGradeError> {
    if width == 0 || height == 0 {
        return Err(CudaGradeError::InvalidDimensions { width, height });
    }
    if width > MAX_CUDA_GRADE_DIMENSION || height > MAX_CUDA_GRADE_DIMENSION {
        return Err(CudaGradeError::Limit(format!(
            "dimension {width}x{height} exceeds max dimension {MAX_CUDA_GRADE_DIMENSION}"
        )));
    }
    let pixels = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or_else(|| CudaGradeError::Limit("pixel count overflow".to_owned()))?;
    if pixels > MAX_CUDA_GRADE_PIXELS {
        return Err(CudaGradeError::Limit(format!(
            "pixel count {pixels} exceeds max {MAX_CUDA_GRADE_PIXELS}"
        )));
    }
    Ok(pixels)
}

fn checked_f32_len(pixels: usize, channels: usize) -> Result<usize, CudaGradeError> {
    pixels
        .checked_mul(channels)
        .ok_or_else(|| CudaGradeError::Limit("pixel buffer length overflow".to_owned()))
}

fn validate_hdr_input(
    pixels: &[[f32; 4]],
    width: u32,
    height: u32,
) -> Result<usize, CudaGradeError> {
    let expected = validate_dimensions(width, height)?;
    if pixels.len() != expected {
        return Err(CudaGradeError::PixelCountMismatch {
            expected,
            actual: pixels.len(),
        });
    }
    for (index, px) in pixels.iter().enumerate() {
        for (channel, name) in px.iter().zip(["r", "g", "b", "a"]) {
            if !channel.is_finite() {
                return Err(CudaGradeError::NonFiniteInput {
                    index,
                    channel: name,
                });
            }
        }
    }
    Ok(expected)
}

fn validate_rgba8_input(
    pixels: &[[u8; 4]],
    width: u32,
    height: u32,
) -> Result<usize, CudaGradeError> {
    let expected = validate_dimensions(width, height)?;
    if pixels.len() != expected {
        return Err(CudaGradeError::PixelCountMismatch {
            expected,
            actual: pixels.len(),
        });
    }
    Ok(expected)
}

fn tonemap_op_code(op: ToneMapOperator) -> u32 {
    match op {
        ToneMapOperator::None => 0,
        ToneMapOperator::Reinhard => 1,
        ToneMapOperator::AcesFitted => 2,
        ToneMapOperator::Neutral => 3,
        ToneMapOperator::Filmic => 4,
    }
}

/// Returns `true` when a CUDA device/driver is available for color grading.
#[must_use]
pub fn cuda_grade_available() -> bool {
    matches!(platform_cuda::cuda_probe(), Ok(devices) if !devices.is_empty())
}

/// Probes CUDA availability and returns the first device name.
///
/// Returns [`CudaGradeError::NotAvailable`] when CUDA/driver/device is missing.
pub fn cuda_grade_probe() -> Result<String, CudaGradeError> {
    let devices = platform_cuda::cuda_probe()?;
    let device = devices
        .first()
        .ok_or_else(|| CudaGradeError::NotAvailable("CUDA device not found".to_owned()))?;
    Ok(device.name.clone())
}

fn float_to_u8(value: f32) -> u8 {
    let clamped = if value <= 0.0 {
        0.0
    } else if value >= 1.0 {
        1.0
    } else if value.is_nan() {
        0.0
    } else {
        value
    };
    let scaled = (clamped * 255.0 + 0.5).floor();
    if scaled >= 255.0 {
        return 255;
    }
    if scaled <= 0.0 {
        return 0;
    }
    let mut n: u8 = 0;
    let mut rem = scaled;
    if rem >= 128.0 {
        n += 128;
        rem -= 128.0;
    }
    if rem >= 64.0 {
        n += 64;
        rem -= 64.0;
    }
    if rem >= 32.0 {
        n += 32;
        rem -= 32.0;
    }
    if rem >= 16.0 {
        n += 16;
        rem -= 16.0;
    }
    if rem >= 8.0 {
        n += 8;
        rem -= 8.0;
    }
    if rem >= 4.0 {
        n += 4;
        rem -= 4.0;
    }
    if rem >= 2.0 {
        n += 2;
        rem -= 2.0;
    }
    if rem >= 1.0 {
        n += 1;
    }
    n
}

fn flatten_hdr_input(pixels: &[[f32; 4]]) -> Result<Vec<f32>, CudaGradeError> {
    let len = checked_f32_len(pixels.len(), 4)?;
    let mut flat = Vec::with_capacity(len);
    for px in pixels {
        flat.extend_from_slice(px);
    }
    Ok(flat)
}

fn flatten_rgba8_input_as_f32(pixels: &[[u8; 4]]) -> Result<Vec<f32>, CudaGradeError> {
    let len = checked_f32_len(pixels.len(), 4)?;
    let mut flat = Vec::with_capacity(len);
    for px in pixels {
        flat.push(f32::from(px[0]));
        flat.push(f32::from(px[1]));
        flat.push(f32::from(px[2]));
        flat.push(f32::from(px[3]));
    }
    Ok(flat)
}

fn output_f32_to_rgba8(
    values: &[f32],
    expected_pixels: usize,
) -> Result<Vec<[u8; 4]>, CudaGradeError> {
    let expected_len = checked_f32_len(expected_pixels, 4)?;
    if values.len() != expected_len {
        return Err(CudaGradeError::OutputMismatch {
            expected: expected_len,
            actual: values.len(),
        });
    }
    let mut out = Vec::with_capacity(expected_pixels);
    for chunk in values.chunks_exact(4) {
        out.push([
            float_to_u8(chunk[0]),
            float_to_u8(chunk[1]),
            float_to_u8(chunk[2]),
            float_to_u8(chunk[3]),
        ]);
    }
    Ok(out)
}

fn build_color_grade_ptx() -> Vec<u8> {
    let mut ptx = String::new();
    build_color_grade_ptx_part_0(&mut ptx);
    build_color_grade_ptx_part_1(&mut ptx);
    build_color_grade_ptx_part_2(&mut ptx);
    build_color_grade_ptx_part_3(&mut ptx);
    build_color_grade_ptx_part_4(&mut ptx);
    build_color_grade_ptx_part_5(&mut ptx);
    let mut bytes = ptx.into_bytes();
    bytes.push(0);
    bytes
}

fn build_color_grade_ptx_part_0(ptx: &mut String) {
    // PTX 8.0 / sm_80 kernel: one thread per pixel.
    // Input: f32 RGBA. input_mode=0 => HDR linear RGBA, input_mode=1 => RGBA8 as 0..255 floats.
    // Output: f32 RGBA in display-encoded [0,1] (alpha in [0,1]).
    ptx.push_str(".version 8.0\n");
    ptx.push_str(".target sm_80\n");
    ptx.push_str(".address_size 64\n\n");
    ptx.push_str(".visible .entry color_grade(\n");
    ptx.push_str("    .param .u64 in_ptr,\n");
    ptx.push_str("    .param .u64 out_ptr,\n");
    ptx.push_str("    .param .u32 width,\n");
    ptx.push_str("    .param .u32 height,\n");
    ptx.push_str("    .param .u32 n_pixels,\n");
    ptx.push_str("    .param .u32 input_mode,\n");
    ptx.push_str("    .param .u32 tonemap_op,\n");
    ptx.push_str("    .param .f32 exposure_ev,\n");
    ptx.push_str("    .param .f32 gamma,\n");
    ptx.push_str("    .param .f32 contrast,\n");
    ptx.push_str("    .param .f32 saturation,\n");
    ptx.push_str("    .param .f32 temperature,\n");
    ptx.push_str("    .param .f32 tint,\n");
    ptx.push_str("    .param .f32 vignette_intensity\n");
    ptx.push_str(")\n{\n");
    ptx.push_str("    .reg .pred %p<40>;\n");
    ptx.push_str("    .reg .u32 %r<48>;\n");
    ptx.push_str("    .reg .u64 %rd<16>;\n");
    ptx.push_str("    .reg .f32 %f<220>;\n\n");

    ptx.push_str("    ld.param.u64 %rd1, [in_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd2, [out_ptr];\n");
    ptx.push_str("    ld.param.u32 %r1, [width];\n");
    ptx.push_str("    ld.param.u32 %r2, [height];\n");
    ptx.push_str("    ld.param.u32 %r3, [n_pixels];\n");
    ptx.push_str("    ld.param.u32 %r4, [input_mode];\n");
    ptx.push_str("    ld.param.u32 %r5, [tonemap_op];\n");
    ptx.push_str("    ld.param.f32 %f1, [exposure_ev];\n");
    ptx.push_str("    ld.param.f32 %f2, [gamma];\n");
    ptx.push_str("    ld.param.f32 %f3, [contrast];\n");
    ptx.push_str("    ld.param.f32 %f4, [saturation];\n");
    ptx.push_str("    ld.param.f32 %f5, [temperature];\n");
    ptx.push_str("    ld.param.f32 %f6, [tint];\n");
    ptx.push_str("    ld.param.f32 %f7, [vignette_intensity];\n\n");

    ptx.push_str("    mov.u32 %r6, %ctaid.x;\n");
    ptx.push_str("    mov.u32 %r7, %ntid.x;\n");
    ptx.push_str("    mov.u32 %r8, %tid.x;\n");
    ptx.push_str("    mad.lo.s32 %r9, %r6, %r7, %r8;\n");
    ptx.push_str("    setp.ge.u32 %p0, %r9, %r3;\n");
    ptx.push_str("    @%p0 bra DONE;\n\n");

    ptx.push_str("    mul.wide.u32 %rd3, %r9, 16;\n");
    ptx.push_str("    add.u64 %rd4, %rd1, %rd3;\n");
    ptx.push_str("    add.u64 %rd5, %rd2, %rd3;\n");
    ptx.push_str("    ld.global.f32 %f10, [%rd4+0];\n");
    ptx.push_str("    ld.global.f32 %f11, [%rd4+4];\n");
    ptx.push_str("    ld.global.f32 %f12, [%rd4+8];\n");
    ptx.push_str("    ld.global.f32 %f13, [%rd4+12];\n\n");

    // Input decode.
    ptx.push_str("    setp.eq.u32 %p1, %r4, 0;\n");
    ptx.push_str("    @%p1 bra INPUT_HDR;\n");
    // Mode 1: RGBA8 provided as 0..255 floats.
    ptx.push_str("    mov.f32 %f20, 0f437F0000;\n"); // 255
    ptx.push_str("    div.rn.f32 %f21, %f10, %f20;\n");
    ptx.push_str("    div.rn.f32 %f22, %f11, %f20;\n");
    ptx.push_str("    div.rn.f32 %f23, %f12, %f20;\n");
    ptx.push_str("    div.rn.f32 %f24, %f13, %f20;\n");
    ptx.push_str("    max.f32 %f21, %f21, 0f00000000;\n");
    ptx.push_str("    min.f32 %f21, %f21, 0f3F800000;\n");
    ptx.push_str("    max.f32 %f22, %f22, 0f00000000;\n");
}

fn build_color_grade_ptx_part_1(ptx: &mut String) {
    ptx.push_str("    min.f32 %f22, %f22, 0f3F800000;\n");
    ptx.push_str("    max.f32 %f23, %f23, 0f00000000;\n");
    ptx.push_str("    min.f32 %f23, %f23, 0f3F800000;\n");
    ptx.push_str("    max.f32 %f24, %f24, 0f00000000;\n");
    ptx.push_str("    min.f32 %f24, %f24, 0f3F800000;\n");
    // R decode
    ptx.push_str("    setp.le.f32 %p2, %f21, 0f3D4CCCCD;\n"); // 0.04045
    ptx.push_str("    div.rn.f32 %f25, %f21, 0f414EB852;\n"); // 12.92
    ptx.push_str("    add.f32 %f26, %f21, 0f3D6147AE;\n"); // 0.055
    ptx.push_str("    div.rn.f32 %f26, %f26, 0f3F870A3D;\n"); // 1.055
    ptx.push_str("    lg2.approx.f32 %f27, %f26;\n");
    ptx.push_str("    mul.f32 %f27, %f27, 0f4019999A;\n"); // 2.4
    ptx.push_str("    ex2.approx.f32 %f27, %f27;\n");
    ptx.push_str("    selp.f32 %f10, %f25, %f27, %p2;\n");
    // G decode
    ptx.push_str("    setp.le.f32 %p3, %f22, 0f3D4CCCCD;\n");
    ptx.push_str("    div.rn.f32 %f25, %f22, 0f414EB852;\n");
    ptx.push_str("    add.f32 %f26, %f22, 0f3D6147AE;\n");
    ptx.push_str("    div.rn.f32 %f26, %f26, 0f3F870A3D;\n");
    ptx.push_str("    lg2.approx.f32 %f27, %f26;\n");
    ptx.push_str("    mul.f32 %f27, %f27, 0f4019999A;\n");
    ptx.push_str("    ex2.approx.f32 %f27, %f27;\n");
    ptx.push_str("    selp.f32 %f11, %f25, %f27, %p3;\n");
    // B decode
    ptx.push_str("    setp.le.f32 %p4, %f23, 0f3D4CCCCD;\n");
    ptx.push_str("    div.rn.f32 %f25, %f23, 0f414EB852;\n");
    ptx.push_str("    add.f32 %f26, %f23, 0f3D6147AE;\n");
    ptx.push_str("    div.rn.f32 %f26, %f26, 0f3F870A3D;\n");
    ptx.push_str("    lg2.approx.f32 %f27, %f26;\n");
    ptx.push_str("    mul.f32 %f27, %f27, 0f4019999A;\n");
    ptx.push_str("    ex2.approx.f32 %f27, %f27;\n");
    ptx.push_str("    selp.f32 %f12, %f25, %f27, %p4;\n");
    ptx.push_str("    mov.f32 %f13, %f24;\n");
    ptx.push_str("    bra INPUT_DONE;\n\n");

    ptx.push_str("INPUT_HDR:\n");
    ptx.push_str("    max.f32 %f13, %f13, 0f00000000;\n");
    ptx.push_str("    min.f32 %f13, %f13, 0f3F800000;\n");
    ptx.push_str("INPUT_DONE:\n\n");

    // UV from pixel center (matches CPU).
    ptx.push_str("    rem.u32 %r10, %r9, %r1;\n");
    ptx.push_str("    div.u32 %r11, %r9, %r1;\n");
    ptx.push_str("    cvt.rn.f32.u32 %f30, %r10;\n");
    ptx.push_str("    cvt.rn.f32.u32 %f31, %r11;\n");
    ptx.push_str("    cvt.rn.f32.u32 %f32, %r1;\n");
    ptx.push_str("    cvt.rn.f32.u32 %f33, %r2;\n");
    ptx.push_str("    add.f32 %f30, %f30, 0f3F000000;\n"); // +0.5
    ptx.push_str("    add.f32 %f31, %f31, 0f3F000000;\n");
    ptx.push_str("    div.rn.f32 %f30, %f30, %f32;\n");
    ptx.push_str("    div.rn.f32 %f31, %f31, %f33;\n");
    ptx.push_str("    setp.le.u32 %p5, %r1, 1;\n");
    ptx.push_str("    @%p5 mov.f32 %f30, 0f3F000000;\n");
    ptx.push_str("    setp.le.u32 %p6, %r2, 1;\n");
    ptx.push_str("    @%p6 mov.f32 %f31, 0f3F000000;\n\n");

    // Exposure: rgb *= 2^exposure_ev
    ptx.push_str("    ex2.approx.f32 %f34, %f1;\n");
    ptx.push_str("    mul.f32 %f10, %f10, %f34;\n");
    ptx.push_str("    mul.f32 %f11, %f11, %f34;\n");
    ptx.push_str("    mul.f32 %f12, %f12, %f34;\n\n");

    // White balance gains.
    ptx.push_str("    mul.f32 %f35, %f5, 0f3E800000;\n"); // temp*0.25
    ptx.push_str("    mul.f32 %f36, %f6, 0f3DCCCCCD;\n"); // tint*0.1
    ptx.push_str("    add.f32 %f37, 0f3F800000, %f35;\n"); // 1 + temp*0.25
    ptx.push_str("    sub.f32 %f37, %f37, %f36;\n"); // r_gain
    ptx.push_str("    mul.f32 %f38, %f6, 0f3E800000;\n"); // tint*0.25
    ptx.push_str("    add.f32 %f38, 0f3F800000, %f38;\n"); // g_gain
    ptx.push_str("    sub.f32 %f39, 0f3F800000, %f35;\n"); // 1 - temp*0.25
}

fn build_color_grade_ptx_part_2(ptx: &mut String) {
    ptx.push_str("    sub.f32 %f39, %f39, %f36;\n"); // b_gain
    ptx.push_str("    max.f32 %f37, %f37, 0f00000000;\n");
    ptx.push_str("    max.f32 %f38, %f38, 0f00000000;\n");
    ptx.push_str("    max.f32 %f39, %f39, 0f00000000;\n");
    ptx.push_str("    mul.f32 %f10, %f10, %f37;\n");
    ptx.push_str("    mul.f32 %f11, %f11, %f38;\n");
    ptx.push_str("    mul.f32 %f12, %f12, %f39;\n\n");

    // Contrast around 0.18.
    ptx.push_str("    sub.f32 %f10, %f10, 0f3E3851EC;\n"); // 0.18
    ptx.push_str("    sub.f32 %f11, %f11, 0f3E3851EC;\n");
    ptx.push_str("    sub.f32 %f12, %f12, 0f3E3851EC;\n");
    ptx.push_str("    mul.f32 %f10, %f10, %f3;\n");
    ptx.push_str("    mul.f32 %f11, %f11, %f3;\n");
    ptx.push_str("    mul.f32 %f12, %f12, %f3;\n");
    ptx.push_str("    add.f32 %f10, %f10, 0f3E3851EC;\n");
    ptx.push_str("    add.f32 %f11, %f11, 0f3E3851EC;\n");
    ptx.push_str("    add.f32 %f12, %f12, 0f3E3851EC;\n\n");

    // Saturation (Rec.709 luma).
    ptx.push_str("    mul.f32 %f40, %f10, 0f3E59B3D0;\n"); // 0.2126
    ptx.push_str("    fma.rn.f32 %f40, %f11, 0f3F371759, %f40;\n"); // 0.7152
    ptx.push_str("    fma.rn.f32 %f40, %f12, 0f3D93DD98, %f40;\n"); // 0.0722
    ptx.push_str("    sub.f32 %f41, %f10, %f40;\n");
    ptx.push_str("    sub.f32 %f42, %f11, %f40;\n");
    ptx.push_str("    sub.f32 %f43, %f12, %f40;\n");
    ptx.push_str("    fma.rn.f32 %f10, %f41, %f4, %f40;\n");
    ptx.push_str("    fma.rn.f32 %f11, %f42, %f4, %f40;\n");
    ptx.push_str("    fma.rn.f32 %f12, %f43, %f4, %f40;\n\n");

    // Vignette.
    ptx.push_str("    setp.le.f32 %p7, %f7, 0f00000000;\n");
    ptx.push_str("    @%p7 bra VIGNETTE_DONE;\n");
    ptx.push_str("    sub.f32 %f44, %f30, 0f3F000000;\n"); // dx
    ptx.push_str("    sub.f32 %f45, %f31, 0f3F000000;\n"); // dy
    ptx.push_str("    mul.f32 %f46, %f44, %f44;\n");
    ptx.push_str("    fma.rn.f32 %f46, %f45, %f45, %f46;\n");
    ptx.push_str("    sqrt.rn.f32 %f46, %f46;\n");
    ptx.push_str("    mul.f32 %f46, %f46, 0f3FB504F3;\n"); // *1.41421356
    ptx.push_str("    mul.f32 %f47, %f46, %f46;\n");
    ptx.push_str("    mul.f32 %f47, %f7, %f47;\n");
    ptx.push_str("    sub.f32 %f47, 0f3F800000, %f47;\n");
    ptx.push_str("    max.f32 %f47, %f47, 0f00000000;\n");
    ptx.push_str("    min.f32 %f47, %f47, 0f3F800000;\n");
    ptx.push_str("    mul.f32 %f10, %f10, %f47;\n");
    ptx.push_str("    mul.f32 %f11, %f11, %f47;\n");
    ptx.push_str("    mul.f32 %f12, %f12, %f47;\n");
    ptx.push_str("VIGNETTE_DONE:\n\n");

    // Clamp HDR to >=0 (matches CPU grade_linear_rgb result clamp)
    ptx.push_str("    max.f32 %f10, %f10, 0f00000000;\n");
    ptx.push_str("    max.f32 %f11, %f11, 0f00000000;\n");
    ptx.push_str("    max.f32 %f12, %f12, 0f00000000;\n\n");

    // Tonemap.
    ptx.push_str("    setp.eq.u32 %p10, %r5, 0;\n");
    ptx.push_str("    @%p10 bra TONEMAP_NONE;\n");
    ptx.push_str("    setp.eq.u32 %p11, %r5, 1;\n");
    ptx.push_str("    @%p11 bra TONEMAP_REINHARD;\n");
    ptx.push_str("    setp.eq.u32 %p12, %r5, 2;\n");
    ptx.push_str("    @%p12 bra TONEMAP_ACES;\n");
    ptx.push_str("    setp.eq.u32 %p13, %r5, 3;\n");
    ptx.push_str("    @%p13 bra TONEMAP_NEUTRAL;\n");
    ptx.push_str("    bra TONEMAP_FILMIC;\n\n");

    // None: clamp 0..1
    ptx.push_str("TONEMAP_NONE:\n");
    ptx.push_str("    min.f32 %f10, %f10, 0f3F800000;\n");
    ptx.push_str("    min.f32 %f11, %f11, 0f3F800000;\n");
    ptx.push_str("    min.f32 %f12, %f12, 0f3F800000;\n");
}

fn build_color_grade_ptx_part_3(ptx: &mut String) {
    ptx.push_str("    bra TONEMAP_DONE;\n\n");

    // Reinhard: x/(1+x)
    ptx.push_str("TONEMAP_REINHARD:\n");
    ptx.push_str("    add.f32 %f50, %f10, 0f3F800000;\n");
    ptx.push_str("    div.rn.f32 %f10, %f10, %f50;\n");
    ptx.push_str("    add.f32 %f50, %f11, 0f3F800000;\n");
    ptx.push_str("    div.rn.f32 %f11, %f11, %f50;\n");
    ptx.push_str("    add.f32 %f50, %f12, 0f3F800000;\n");
    ptx.push_str("    div.rn.f32 %f12, %f12, %f50;\n");
    ptx.push_str("    bra TONEMAP_CLAMP;\n\n");

    // ACES fitted.
    ptx.push_str("TONEMAP_ACES:\n");
    // R
    ptx.push_str("    mul.f32 %f51, 0f4020A3D7, %f10;\n"); // 2.51*x
    ptx.push_str("    add.f32 %f51, %f51, 0f3CF5C28F;\n"); // +0.03
    ptx.push_str("    mul.f32 %f51, %f10, %f51;\n"); // x*(2.51*x+0.03)
    ptx.push_str("    mul.f32 %f52, 0f401B851F, %f10;\n"); // 2.43*x
    ptx.push_str("    add.f32 %f52, %f52, 0f3F170A3D;\n"); // +0.59
    ptx.push_str("    mul.f32 %f52, %f10, %f52;\n");
    ptx.push_str("    add.f32 %f52, %f52, 0f3E0F5C29;\n"); // +0.14
    ptx.push_str("    abs.f32 %f53, %f52;\n");
    ptx.push_str("    setp.le.f32 %p14, %f53, 0f00000001;\n"); // very small epsilon guard
    ptx.push_str("    div.rn.f32 %f54, %f51, %f52;\n");
    ptx.push_str("    selp.f32 %f10, 0f00000000, %f54, %p14;\n");
    // G
    ptx.push_str("    mul.f32 %f51, 0f4020A3D7, %f11;\n");
    ptx.push_str("    add.f32 %f51, %f51, 0f3CF5C28F;\n");
    ptx.push_str("    mul.f32 %f51, %f11, %f51;\n");
    ptx.push_str("    mul.f32 %f52, 0f401B851F, %f11;\n");
    ptx.push_str("    add.f32 %f52, %f52, 0f3F170A3D;\n");
    ptx.push_str("    mul.f32 %f52, %f11, %f52;\n");
    ptx.push_str("    add.f32 %f52, %f52, 0f3E0F5C29;\n");
    ptx.push_str("    abs.f32 %f53, %f52;\n");
    ptx.push_str("    setp.le.f32 %p15, %f53, 0f00000001;\n");
    ptx.push_str("    div.rn.f32 %f54, %f51, %f52;\n");
    ptx.push_str("    selp.f32 %f11, 0f00000000, %f54, %p15;\n");
    // B
    ptx.push_str("    mul.f32 %f51, 0f4020A3D7, %f12;\n");
    ptx.push_str("    add.f32 %f51, %f51, 0f3CF5C28F;\n");
    ptx.push_str("    mul.f32 %f51, %f12, %f51;\n");
    ptx.push_str("    mul.f32 %f52, 0f401B851F, %f12;\n");
    ptx.push_str("    add.f32 %f52, %f52, 0f3F170A3D;\n");
    ptx.push_str("    mul.f32 %f52, %f12, %f52;\n");
    ptx.push_str("    add.f32 %f52, %f52, 0f3E0F5C29;\n");
    ptx.push_str("    abs.f32 %f53, %f52;\n");
    ptx.push_str("    setp.le.f32 %p16, %f53, 0f00000001;\n");
    ptx.push_str("    div.rn.f32 %f54, %f51, %f52;\n");
    ptx.push_str("    selp.f32 %f12, 0f00000000, %f54, %p16;\n");
    ptx.push_str("    bra TONEMAP_CLAMP;\n\n");

    // Neutral: x*(1+x/k)/(1+x), k=4
    ptx.push_str("TONEMAP_NEUTRAL:\n");
    ptx.push_str("    mul.f32 %f55, %f10, 0f3E800000;\n"); // x/4
    ptx.push_str("    add.f32 %f55, %f55, 0f3F800000;\n"); // 1+x/4
    ptx.push_str("    mul.f32 %f55, %f10, %f55;\n");
    ptx.push_str("    add.f32 %f56, %f10, 0f3F800000;\n");
    ptx.push_str("    div.rn.f32 %f10, %f55, %f56;\n");
    ptx.push_str("    mul.f32 %f55, %f11, 0f3E800000;\n");
    ptx.push_str("    add.f32 %f55, %f55, 0f3F800000;\n");
    ptx.push_str("    mul.f32 %f55, %f11, %f55;\n");
    ptx.push_str("    add.f32 %f56, %f11, 0f3F800000;\n");
    ptx.push_str("    div.rn.f32 %f11, %f55, %f56;\n");
    ptx.push_str("    mul.f32 %f55, %f12, 0f3E800000;\n");
    ptx.push_str("    add.f32 %f55, %f55, 0f3F800000;\n");
    ptx.push_str("    mul.f32 %f55, %f12, %f55;\n");
    ptx.push_str("    add.f32 %f56, %f12, 0f3F800000;\n");
    ptx.push_str("    div.rn.f32 %f12, %f55, %f56;\n");
    ptx.push_str("    bra TONEMAP_CLAMP;\n\n");
}

fn build_color_grade_ptx_part_4(ptx: &mut String) {
    // Filmic (Hable/Uncharted2 reduced, normalized). white_scale precomputed constant.
    // uncharted2(x)=((x*(A*x+C*B)+D*E)/(x*(A*x+B)+D*F))-E/F
    // A=0.15 B=0.50 C=0.10 D=0.20 E=0.02 F=0.30 ; exposure_bias=2.0
    // white_scale = 1/uncharted2(11.2) = 1.3790643 (computed from formula)
    ptx.push_str("TONEMAP_FILMIC:\n");
    // R
    ptx.push_str("    mul.f32 %f60, %f10, 0f40000000;\n"); // x*2.0 exposure bias
    ptx.push_str("    mul.f32 %f61, 0f3E19999A, %f60;\n"); // A*x = 0.15*x
    ptx.push_str("    add.f32 %f62, %f61, 0f3D4CCCCD;\n"); // A*x + C*B = +0.05
    ptx.push_str("    mul.f32 %f62, %f60, %f62;\n");
    ptx.push_str("    add.f32 %f62, %f62, 0f3B83126F;\n"); // +D*E = +0.004
    ptx.push_str("    add.f32 %f63, %f61, 0f3F000000;\n"); // A*x + B = +0.5
    ptx.push_str("    mul.f32 %f63, %f60, %f63;\n");
    ptx.push_str("    add.f32 %f63, %f63, 0f3D75C28F;\n"); // +D*F = +0.06
    ptx.push_str("    div.rn.f32 %f62, %f62, %f63;\n");
    ptx.push_str("    sub.f32 %f62, %f62, 0f3D888889;\n"); // -E/F = -0.06666667
    ptx.push_str("    mul.f32 %f10, %f62, 0f3FB0852D;\n"); // *white_scale 1.3790643
                                                           // G
    ptx.push_str("    mul.f32 %f60, %f11, 0f40000000;\n");
    ptx.push_str("    mul.f32 %f61, 0f3E19999A, %f60;\n");
    ptx.push_str("    add.f32 %f62, %f61, 0f3D4CCCCD;\n");
    ptx.push_str("    mul.f32 %f62, %f60, %f62;\n");
    ptx.push_str("    add.f32 %f62, %f62, 0f3B83126F;\n");
    ptx.push_str("    add.f32 %f63, %f61, 0f3F000000;\n");
    ptx.push_str("    mul.f32 %f63, %f60, %f63;\n");
    ptx.push_str("    add.f32 %f63, %f63, 0f3D75C28F;\n");
    ptx.push_str("    div.rn.f32 %f62, %f62, %f63;\n");
    ptx.push_str("    sub.f32 %f62, %f62, 0f3D888889;\n");
    ptx.push_str("    mul.f32 %f11, %f62, 0f3FB0852D;\n");
    // B
    ptx.push_str("    mul.f32 %f60, %f12, 0f40000000;\n");
    ptx.push_str("    mul.f32 %f61, 0f3E19999A, %f60;\n");
    ptx.push_str("    add.f32 %f62, %f61, 0f3D4CCCCD;\n");
    ptx.push_str("    mul.f32 %f62, %f60, %f62;\n");
    ptx.push_str("    add.f32 %f62, %f62, 0f3B83126F;\n");
    ptx.push_str("    add.f32 %f63, %f61, 0f3F000000;\n");
    ptx.push_str("    mul.f32 %f63, %f60, %f63;\n");
    ptx.push_str("    add.f32 %f63, %f63, 0f3D75C28F;\n");
    ptx.push_str("    div.rn.f32 %f62, %f62, %f63;\n");
    ptx.push_str("    sub.f32 %f62, %f62, 0f3D888889;\n");
    ptx.push_str("    mul.f32 %f12, %f62, 0f3FB0852D;\n");
    ptx.push_str("    bra TONEMAP_CLAMP;\n\n");

    ptx.push_str("TONEMAP_CLAMP:\n");
    ptx.push_str("    max.f32 %f10, %f10, 0f00000000;\n");
    ptx.push_str("    min.f32 %f10, %f10, 0f3F800000;\n");
    ptx.push_str("    max.f32 %f11, %f11, 0f00000000;\n");
    ptx.push_str("    min.f32 %f11, %f11, 0f3F800000;\n");
    ptx.push_str("    max.f32 %f12, %f12, 0f00000000;\n");
    ptx.push_str("    min.f32 %f12, %f12, 0f3F800000;\n");
    ptx.push_str("TONEMAP_DONE:\n\n");

    // Gamma encode: pow(x, 1/gamma) via ex2(log2(x) * inv_gamma)
    ptx.push_str("    rcp.rn.f32 %f70, %f2;\n"); // inv_gamma
                                                 // R
    ptx.push_str("    max.f32 %f71, %f10, 0f00000000;\n");
    ptx.push_str("    setp.le.f32 %p20, %f71, 0f00000000;\n");
    ptx.push_str("    lg2.approx.f32 %f72, %f71;\n");
    ptx.push_str("    mul.f32 %f72, %f72, %f70;\n");
    ptx.push_str("    ex2.approx.f32 %f72, %f72;\n");
    ptx.push_str("    selp.f32 %f10, 0f00000000, %f72, %p20;\n");
    // G
    ptx.push_str("    max.f32 %f71, %f11, 0f00000000;\n");
    ptx.push_str("    setp.le.f32 %p21, %f71, 0f00000000;\n");
    ptx.push_str("    lg2.approx.f32 %f72, %f71;\n");
    ptx.push_str("    mul.f32 %f72, %f72, %f70;\n");
    ptx.push_str("    ex2.approx.f32 %f72, %f72;\n");
    ptx.push_str("    selp.f32 %f11, 0f00000000, %f72, %p21;\n");
    // B
    ptx.push_str("    max.f32 %f71, %f12, 0f00000000;\n");
}

fn build_color_grade_ptx_part_5(ptx: &mut String) {
    ptx.push_str("    setp.le.f32 %p22, %f71, 0f00000000;\n");
    ptx.push_str("    lg2.approx.f32 %f72, %f71;\n");
    ptx.push_str("    mul.f32 %f72, %f72, %f70;\n");
    ptx.push_str("    ex2.approx.f32 %f72, %f72;\n");
    ptx.push_str("    selp.f32 %f12, 0f00000000, %f72, %p22;\n\n");

    // Final clamp.
    ptx.push_str("    max.f32 %f10, %f10, 0f00000000;\n");
    ptx.push_str("    min.f32 %f10, %f10, 0f3F800000;\n");
    ptx.push_str("    max.f32 %f11, %f11, 0f00000000;\n");
    ptx.push_str("    min.f32 %f11, %f11, 0f3F800000;\n");
    ptx.push_str("    max.f32 %f12, %f12, 0f00000000;\n");
    ptx.push_str("    min.f32 %f12, %f12, 0f3F800000;\n\n");

    // Store.
    ptx.push_str("    st.global.f32 [%rd5+0], %f10;\n");
    ptx.push_str("    st.global.f32 [%rd5+4], %f11;\n");
    ptx.push_str("    st.global.f32 [%rd5+8], %f12;\n");
    ptx.push_str("    st.global.f32 [%rd5+12], %f13;\n");
    ptx.push_str("DONE:\n");
    ptx.push_str("    ret;\n");
    ptx.push_str("}\n");
}
fn run_cuda_grade(
    settings: &ColorGradeSettings,
    input: &[f32],
    width: u32,
    height: u32,
    input_mode: u32,
) -> Result<Vec<f32>, CudaGradeError> {
    settings.validate()?;
    let pixels = validate_dimensions(width, height)?;
    let expected_len = checked_f32_len(pixels, 4)?;
    if input.len() != expected_len {
        return Err(CudaGradeError::PixelCountMismatch {
            expected: pixels,
            actual: input.len() / 4,
        });
    }
    if input_mode > 1 {
        return Err(CudaGradeError::Cuda("invalid input_mode".to_owned()));
    }

    let devices = platform_cuda::cuda_probe()?;
    if devices.is_empty() {
        return Err(CudaGradeError::NotAvailable(
            "CUDA device not found".to_owned(),
        ));
    }

    let mut out = vec![0.0_f32; expected_len];
    let ctx = CudaContext::new()?;
    let in_dev = CudaBuffer::alloc_f32(&ctx, expected_len)?;
    let out_dev = CudaBuffer::alloc_f32(&ctx, expected_len)?;
    in_dev.copy_from_f32(input)?;
    out_dev.copy_from_f32(&out)?;

    let ptx = build_color_grade_ptx();
    let module = CudaModule::load_ptx(&ctx, &ptx)?;
    let kernel = CudaFunction::find(&module, "color_grade")?;

    let total = u32::try_from(pixels)
        .map_err(|_| CudaGradeError::Limit("pixel count does not fit u32".to_owned()))?;
    let grid_x = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel.launch(
        (grid_x, 1, 1),
        (BLOCK_SIZE, 1, 1),
        0,
        &[
            CudaArg::DevicePtr(&in_dev),
            CudaArg::DevicePtr(&out_dev),
            CudaArg::U32(width),
            CudaArg::U32(height),
            CudaArg::U32(total),
            CudaArg::U32(input_mode),
            CudaArg::U32(tonemap_op_code(settings.tone_map)),
            CudaArg::F32(settings.exposure_ev),
            CudaArg::F32(settings.gamma),
            CudaArg::F32(settings.contrast),
            CudaArg::F32(settings.saturation),
            CudaArg::F32(settings.temperature),
            CudaArg::F32(settings.tint),
            CudaArg::F32(settings.vignette_intensity),
        ],
    )?;

    out_dev.copy_to_f32(&mut out)?;
    Ok(out)
}

/// Applies color grading on CUDA GPU to a linear HDR RGBA f32 buffer.
///
/// Contract matches [`ColorGradeSettings::apply_to_hdr_rgba`]:
/// - `pixels` is row-major and must have length `width * height`.
/// - Input RGB is linear HDR and must be finite; alpha must be finite.
/// - Order: exposure/WB/contrast/saturation/vignette -> tonemap -> gamma encode.
/// - Output RGB is gamma-encoded (power-law `1/gamma`) RGBA8.
/// - Alpha is preserved by clamping source alpha to `[0, 1]` then scaling to byte.
/// - Settings/dimensions/limits are validated before launch; no partial output on error.
///
/// GPU math uses PTX `ex2.approx`/`lg2.approx` for power functions; small LSB
/// differences from CPU `powf` are possible and are covered by parity tests.
pub fn cuda_apply_color_grade_hdr(
    settings: &ColorGradeSettings,
    pixels: &[[f32; 4]],
    width: u32,
    height: u32,
) -> Result<Vec<[u8; 4]>, CudaGradeError> {
    settings.validate()?;
    let expected_pixels = validate_hdr_input(pixels, width, height)?;
    let input = flatten_hdr_input(pixels)?;
    let out = run_cuda_grade(settings, &input, width, height, 0)?;
    output_f32_to_rgba8(&out, expected_pixels)
}

/// Applies color grading on CUDA GPU to an sRGB RGBA8 buffer.
///
/// Contract matches [`ColorGradeSettings::apply_to_rgba8`]:
/// - `pixels` is row-major and must have length `width * height`.
/// - Input RGB is decoded from sRGB to linear, then graded/tonemapped/gamma-encoded.
/// - Alpha is preserved as the original byte (round-tripped through normalized [0,1]).
/// - Settings/dimensions/limits are validated before launch; no partial output on error.
///
/// GPU math uses PTX `ex2.approx`/`lg2.approx` for power functions; small LSB
/// differences from CPU `powf` are possible and are covered by parity tests.
pub fn cuda_apply_color_grade_rgba8(
    settings: &ColorGradeSettings,
    pixels: &[[u8; 4]],
    width: u32,
    height: u32,
) -> Result<Vec<[u8; 4]>, CudaGradeError> {
    settings.validate()?;
    let expected_pixels = validate_rgba8_input(pixels, width, height)?;
    let input = flatten_rgba8_input_as_f32(pixels)?;
    let out = run_cuda_grade(settings, &input, width, height, 1)?;
    output_f32_to_rgba8(&out, expected_pixels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::{ColorGradeSettings, ToneMapOperator};

    fn cuda_available() -> bool {
        cuda_grade_available()
    }

    fn skip_if_no_cuda() -> bool {
        if cuda_available() {
            return false;
        }
        match platform_cuda::cuda_probe() {
            Err(CudaError::NotAvailable(msg)) => {
                eprintln!("SKIP: CUDA not available: {msg}");
                true
            }
            Err(err) => {
                eprintln!("SKIP: CUDA probe error: {err}");
                true
            }
            Ok(_) => false,
        }
    }

    fn max_abs_channel_diff(a: &[[u8; 4]], b: &[[u8; 4]]) -> u8 {
        let mut max_diff: u8 = 0;
        for (pa, pb) in a.iter().zip(b.iter()) {
            for i in 0..4 {
                let d = pa[i].abs_diff(pb[i]);
                if d > max_diff {
                    max_diff = d;
                }
            }
        }
        max_diff
    }

    #[test]
    fn ptx_contains_entry_and_is_nul_terminated() {
        let ptx = build_color_grade_ptx();
        assert!(!ptx.is_empty());
        assert_eq!(ptx.last().copied(), Some(0));
        let text = String::from_utf8_lossy(&ptx[..ptx.len() - 1]);
        assert!(text.contains(".entry color_grade"));
        assert!(text.contains(".version 8.0"));
    }

    #[test]
    fn validation_rejects_bad_dimensions_length_and_non_finite() {
        let settings = ColorGradeSettings::default();
        let one = [[0.0_f32; 4]];
        let err = cuda_apply_color_grade_hdr(&settings, &one, 0, 1).unwrap_err();
        assert!(matches!(err, CudaGradeError::InvalidDimensions { .. }));

        let err = cuda_apply_color_grade_hdr(&settings, &one, 2, 1).unwrap_err();
        assert!(matches!(err, CudaGradeError::PixelCountMismatch { .. }));

        let nan = [[f32::NAN, 0.0, 0.0, 1.0]];
        let err = cuda_apply_color_grade_hdr(&settings, &nan, 1, 1).unwrap_err();
        assert!(matches!(
            err,
            CudaGradeError::NonFiniteInput {
                index: 0,
                channel: "r"
            }
        ));

        let inf = [[0.0, f32::INFINITY, 0.0, 1.0]];
        let err = cuda_apply_color_grade_hdr(&settings, &inf, 1, 1).unwrap_err();
        assert!(matches!(
            err,
            CudaGradeError::NonFiniteInput {
                index: 0,
                channel: "g"
            }
        ));

        let bad_alpha = [[0.0, 0.0, 0.0, f32::NAN]];
        let err = cuda_apply_color_grade_hdr(&settings, &bad_alpha, 1, 1).unwrap_err();
        assert!(matches!(
            err,
            CudaGradeError::NonFiniteInput {
                index: 0,
                channel: "a"
            }
        ));
    }

    #[test]
    fn validation_rejects_limits_and_invalid_settings() {
        let settings = ColorGradeSettings::default();
        let err = cuda_apply_color_grade_hdr(&settings, &[], MAX_CUDA_GRADE_DIMENSION + 1, 1)
            .unwrap_err();
        assert!(matches!(err, CudaGradeError::Limit(_)));

        let bad = ColorGradeSettings {
            gamma: f32::NAN,
            ..ColorGradeSettings::default()
        };
        let err = cuda_apply_color_grade_hdr(&bad, &[[0.0; 4]], 1, 1).unwrap_err();
        assert!(matches!(err, CudaGradeError::InvalidSettings(_)));

        let bad2 = ColorGradeSettings {
            exposure_ev: 100.0,
            ..ColorGradeSettings::default()
        };
        let err = cuda_apply_color_grade_hdr(&bad2, &[[0.0; 4]], 1, 1).unwrap_err();
        assert!(matches!(err, CudaGradeError::InvalidSettings(_)));
    }

    #[test]
    fn rgba8_validation_rejects_bad_length() {
        let settings = ColorGradeSettings::default();
        let one = [[0_u8; 4]];
        let err = cuda_apply_color_grade_rgba8(&settings, &one, 2, 1).unwrap_err();
        assert!(matches!(err, CudaGradeError::PixelCountMismatch { .. }));
    }

    #[test]
    fn not_available_probe_does_not_panic() {
        // This must not panic regardless of whether CUDA is present.
        let _ = cuda_grade_available();
        let probe = cuda_grade_probe();
        match probe {
            Ok(name) => {
                eprintln!("CUDA probe OK: {name}");
            }
            Err(CudaGradeError::NotAvailable(msg)) => {
                eprintln!("CUDA probe not available: {msg}");
            }
            Err(err) => {
                // Driver errors are also acceptable as a typed non-panic result.
                eprintln!("CUDA probe typed error: {err}");
            }
        }
    }

    #[test]
    fn cuda_hdr_parity_matches_cpu_reference_when_available() {
        if skip_if_no_cuda() {
            return;
        }
        let width = 64_u32;
        let height = 64_u32;
        let mut pixels = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                let fx = x as f32 / (width - 1) as f32;
                let fy = y as f32 / (height - 1) as f32;
                let r = (fx * 2.2 - 0.1).max(0.0);
                let g = fy * 1.5;
                let b = (1.0 - fx) * 0.8 + fy * 0.4;
                let a = 0.1 + 0.8 * ((x + y) % 2) as f32;
                pixels.push([r, g, b, a]);
            }
        }

        let cases = [
            ColorGradeSettings::default(),
            ColorGradeSettings {
                tone_map: ToneMapOperator::None,
                exposure_ev: 0.0,
                gamma: 2.2,
                contrast: 1.0,
                saturation: 1.0,
                temperature: 0.0,
                tint: 0.0,
                vignette_intensity: 0.0,
            },
            ColorGradeSettings {
                tone_map: ToneMapOperator::Reinhard,
                exposure_ev: 1.5,
                gamma: 2.2,
                contrast: 1.1,
                saturation: 0.9,
                temperature: 0.2,
                tint: -0.1,
                vignette_intensity: 0.3,
            },
            ColorGradeSettings {
                tone_map: ToneMapOperator::AcesFitted,
                exposure_ev: -1.0,
                gamma: 2.0,
                contrast: 1.2,
                saturation: 1.3,
                temperature: -0.3,
                tint: 0.2,
                vignette_intensity: 0.6,
            },
            ColorGradeSettings {
                tone_map: ToneMapOperator::Neutral,
                exposure_ev: 0.7,
                gamma: 2.4,
                contrast: 0.8,
                saturation: 0.0,
                temperature: 0.0,
                tint: 0.0,
                vignette_intensity: 0.0,
            },
            ColorGradeSettings {
                tone_map: ToneMapOperator::Filmic,
                exposure_ev: 2.0,
                gamma: 2.2,
                contrast: 1.0,
                saturation: 1.5,
                temperature: 0.4,
                tint: -0.2,
                vignette_intensity: 0.2,
            },
        ];

        for (idx, settings) in cases.iter().enumerate() {
            let cpu = settings
                .apply_to_hdr_rgba(&pixels, width, height)
                .expect("cpu reference should succeed");
            let gpu = cuda_apply_color_grade_hdr(settings, &pixels, width, height)
                .expect("cuda hdr grade should succeed");
            assert_eq!(cpu.len(), gpu.len());
            let max_diff = max_abs_channel_diff(&cpu, &gpu);
            eprintln!(
                "HDR parity case {idx} ({:?}): max_abs_channel_diff={max_diff}",
                settings.tone_map
            );
            assert!(
                max_diff <= 2,
                "HDR parity case {idx} exceeded tolerance: max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn cuda_rgba8_parity_matches_cpu_reference_when_available() {
        if skip_if_no_cuda() {
            return;
        }
        let width = 32_u32;
        let height = 16_u32;
        let mut pixels = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                let r = ((x * 7 + y * 3) % 256) as u8;
                let g = ((x * 13 + y * 5) % 256) as u8;
                let b = ((x * 11 + y * 17) % 256) as u8;
                let a = ((x * 19 + y * 23) % 256) as u8;
                pixels.push([r, g, b, a]);
            }
        }

        let settings = ColorGradeSettings {
            tone_map: ToneMapOperator::AcesFitted,
            exposure_ev: 0.3,
            gamma: 2.2,
            contrast: 1.05,
            saturation: 1.1,
            temperature: 0.1,
            tint: -0.05,
            vignette_intensity: 0.15,
        };
        let cpu = settings
            .apply_to_rgba8(&pixels, width, height)
            .expect("cpu rgba8 reference should succeed");
        let gpu = cuda_apply_color_grade_rgba8(&settings, &pixels, width, height)
            .expect("cuda rgba8 grade should succeed");
        let max_diff = max_abs_channel_diff(&cpu, &gpu);
        eprintln!("RGBA8 parity: max_abs_channel_diff={max_diff}");
        assert!(
            max_diff <= 2,
            "RGBA8 parity exceeded tolerance: max_diff={max_diff}"
        );
    }

    #[test]
    fn cuda_real_launch_edges_and_noop_cases_when_available() {
        if skip_if_no_cuda() {
            return;
        }

        // 1x1 neutral-ish None case (gamma 1.0, identity settings) should be close to input mapping.
        let none_identity = ColorGradeSettings {
            tone_map: ToneMapOperator::None,
            exposure_ev: 0.0,
            gamma: 1.0,
            contrast: 1.0,
            saturation: 1.0,
            temperature: 0.0,
            tint: 0.0,
            vignette_intensity: 0.0,
        };
        let one = [[0.25_f32, 0.5, 0.75, 0.6]];
        let cpu = none_identity.apply_to_hdr_rgba(&one, 1, 1).expect("cpu");
        let gpu = cuda_apply_color_grade_hdr(&none_identity, &one, 1, 1).expect("gpu");
        eprintln!("1x1 none identity cpu={:?} gpu={:?}", cpu[0], gpu[0]);
        assert!(max_abs_channel_diff(&cpu, &gpu) <= 1);

        // Non-multiple of 256: 257 pixels.
        let width = 257_u32;
        let height = 1_u32;
        let mut pixels = Vec::with_capacity(257);
        for i in 0..257_u32 {
            let t = i as f32 / 256.0;
            pixels.push([t, 1.0 - t, t * 0.5, 1.0]);
        }
        let settings = ColorGradeSettings {
            tone_map: ToneMapOperator::AcesFitted,
            exposure_ev: 0.5,
            gamma: 2.2,
            contrast: 1.0,
            saturation: 1.0,
            temperature: 0.0,
            tint: 0.0,
            vignette_intensity: 0.0,
        };
        let cpu = settings
            .apply_to_hdr_rgba(&pixels, width, height)
            .expect("cpu");
        let gpu = cuda_apply_color_grade_hdr(&settings, &pixels, width, height).expect("gpu");
        let max_diff = max_abs_channel_diff(&cpu, &gpu);
        eprintln!("257x1 ACES parity max_abs_channel_diff={max_diff}");
        assert!(max_diff <= 2);

        // Ensure graded output differs from naive passthrough when grade is active.
        let passthrough = [[64_u8, 128, 192, 255]];
        let src = [[0.2_f32, 0.5, 0.9, 1.0]];
        let graded = cuda_apply_color_grade_hdr(&settings, &src, 1, 1).expect("gpu graded");
        eprintln!(
            "graded differs check passthrough={:?} graded={:?}",
            passthrough[0], graded[0]
        );
        assert_ne!(graded[0][0..3], passthrough[0][0..3]);
    }
}
