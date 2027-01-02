//! CUDA/PTX particle integration kernel (VFX-001c).
//!
//! GPU implementation of the particle integration step used by
//! [`crate::particles::ParticleSystem::update`]. The kernel integrates
//! position/velocity/age/rotation for each particle slot and applies the same
//! size/color interpolation policy as the CPU update.
//!
//! # Scope
//! - This module performs **integration only** for already-existing particle
//!   slots. Spawn, accumulator management, pool compaction/removal and emitter
//!   pose sampling remain CPU-side responsibilities.
//! - A particle slot is considered active when `alive != 0` and
//!   `age < lifetime` before/after the step according to the CPU formula.
//! - Dead/expired slots are preserved as-is (no spawn/removal); expired slots
//!   are marked dead (`alive = 0`) exactly like the CPU update.
//!
//! # Math parity
//! For each active slot the kernel applies, in order:
//! 1. `velocity += (gravity - drag * velocity) * dt`
//! 2. `position += velocity * dt`
//! 3. `age += dt`
//! 4. `rotation += angular_velocity * dt`
//! 5. if `age >= lifetime`: mark dead (`alive = 0`), keep current values (CPU
//!    does not lerp an expired particle)
//! 6. else: `t = clamp01(age / lifetime)` (`1.0` when `lifetime <= 0.0` as a
//!    defensive fallback; valid lifetimes are `> 0`), then lerp
//!    `size = size_start + (size_end-size_start)*t` and
//!    `color = clamp01(color_start + (color_end-color_start)*t)`.
//!
//! This matches the CPU implementation in `crate::particles`.
//!
//! # Safety
//! No `unsafe` code lives in this module; CUDA FFI is isolated in
//! [`crate::platform_cuda`].

use std::error::Error;
use std::fmt;

use crate::particles::{ParticleSystem, MAX_PARTICLES};
use crate::platform_cuda::{
    self, CudaArg, CudaBuffer, CudaContext, CudaError, CudaFunction, CudaModule,
};

/// PTX kernel block size (threads per block).
pub const BLOCK_SIZE: u32 = 256;
/// Maximum number of particle slots accepted by the GPU step.
pub const MAX_CUDA_PARTICLES: usize = MAX_PARTICLES;

/// Typed error for CUDA particle integration.
#[derive(Clone, Debug, PartialEq)]
pub enum CudaParticleError {
    /// CUDA driver/device is unavailable.
    NotAvailable(String),
    /// CUDA driver/runtime error.
    Cuda(String),
    /// Invalid particle step parameters.
    InvalidInput(String),
    /// Invalid GPU particle state/configuration.
    InvalidConfig(String),
    /// A numeric/size limit was exceeded.
    Limit(String),
    /// Non-finite input value.
    NonFiniteInput(String),
    /// Input/output buffer length mismatch.
    OutputMismatch(String),
}

impl fmt::Display for CudaParticleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAvailable(msg) => write!(f, "CUDA particles unavailable: {msg}"),
            Self::Cuda(msg) => write!(f, "CUDA particles error: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid particle input: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid particle config: {msg}"),
            Self::Limit(msg) => write!(f, "CUDA particle limit exceeded: {msg}"),
            Self::NonFiniteInput(msg) => write!(f, "non-finite particle input: {msg}"),
            Self::OutputMismatch(msg) => write!(f, "particle buffer mismatch: {msg}"),
        }
    }
}

impl Error for CudaParticleError {}

impl From<CudaError> for CudaParticleError {
    fn from(value: CudaError) -> Self {
        match value {
            CudaError::NotAvailable(msg) => Self::NotAvailable(msg),
            other => Self::Cuda(other.to_string()),
        }
    }
}

/// Parameters for one GPU particle integration step.
///
/// The fields mirror the CPU update contract: gravity/drag/size/color come from
/// the particle configuration, and `dt` is the frame delta in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuParticleStepParams {
    /// Frame delta in seconds. Must be finite and `>= 0`.
    pub dt: f32,
    /// Constant acceleration in metres per second squared.
    pub gravity: [f32; 3],
    /// Linear drag coefficient in `1/s`.
    pub drag: f32,
    /// Particle size at birth (used for interpolation).
    pub size_start: f32,
    /// Particle size at end of life (used for interpolation).
    pub size_end: f32,
    /// RGBA color at birth (finite; clamped to 0..1 by interpolation result).
    pub color_start: [f32; 4],
    /// RGBA color at end of life.
    pub color_end: [f32; 4],
}

impl Default for GpuParticleStepParams {
    fn default() -> Self {
        Self {
            dt: 0.0,
            gravity: [0.0, -9.81, 0.0],
            drag: 0.0,
            size_start: 0.1,
            size_end: 0.0,
            color_start: [1.0, 1.0, 1.0, 1.0],
            color_end: [1.0, 1.0, 1.0, 0.0],
        }
    }
}

impl GpuParticleStepParams {
    /// Validates the step parameters.
    pub fn validate(&self) -> Result<(), CudaParticleError> {
        if !self.dt.is_finite() || self.dt < 0.0 {
            return Err(CudaParticleError::InvalidInput(
                "dt must be finite and >= 0".to_owned(),
            ));
        }
        if self.gravity.iter().any(|v| !v.is_finite()) {
            return Err(CudaParticleError::InvalidInput(
                "gravity components must be finite".to_owned(),
            ));
        }
        if !self.drag.is_finite() || self.drag < 0.0 {
            return Err(CudaParticleError::InvalidInput(
                "drag must be finite and >= 0".to_owned(),
            ));
        }
        if !self.size_start.is_finite() || self.size_start < 0.0 {
            return Err(CudaParticleError::InvalidInput(
                "size_start must be finite and >= 0".to_owned(),
            ));
        }
        if !self.size_end.is_finite() || self.size_end < 0.0 {
            return Err(CudaParticleError::InvalidInput(
                "size_end must be finite and >= 0".to_owned(),
            ));
        }
        if self.color_start.iter().any(|v| !v.is_finite())
            || self.color_end.iter().any(|v| !v.is_finite())
        {
            return Err(CudaParticleError::InvalidInput(
                "color components must be finite".to_owned(),
            ));
        }
        Ok(())
    }
}

/// `SoA` (structure-of-arrays) particle state for GPU integration.
///
/// All vectors must have the same length (`len`). `alive` uses `0` for dead and
/// `1` for alive slots. The layout is intentionally simple and explicit so it
/// can be copied into CUDA buffers without packing.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuParticleState {
    /// World-space X positions.
    pub pos_x: Vec<f32>,
    /// World-space Y positions.
    pub pos_y: Vec<f32>,
    /// World-space Z positions.
    pub pos_z: Vec<f32>,
    /// World-space X velocities.
    pub vel_x: Vec<f32>,
    /// World-space Y velocities.
    pub vel_y: Vec<f32>,
    /// World-space Z velocities.
    pub vel_z: Vec<f32>,
    /// Particle ages in seconds.
    pub age: Vec<f32>,
    /// Particle lifetimes in seconds.
    pub lifetime: Vec<f32>,
    /// Current rotation in radians.
    pub rotation: Vec<f32>,
    /// Angular velocity in radians per second.
    pub angular_velocity: Vec<f32>,
    /// Current size.
    pub size: Vec<f32>,
    /// Current RGBA color channels.
    pub color_r: Vec<f32>,
    /// Current RGBA color channels.
    pub color_g: Vec<f32>,
    /// Current RGBA color channels.
    pub color_b: Vec<f32>,
    /// Current RGBA color channels.
    pub color_a: Vec<f32>,
    /// Alive flag (`0` dead, `1` alive).
    pub alive: Vec<u32>,
}

impl GpuParticleState {
    /// Creates an empty state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of particle slots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pos_x.len()
    }

    /// Returns `true` when there are no particle slots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pos_x.is_empty()
    }

    /// Allocates a zeroed/dead state for `count` slots.
    pub fn with_capacity_slots(count: usize) -> Result<Self, CudaParticleError> {
        validate_particle_count(count)?;
        Ok(Self {
            pos_x: vec![0.0; count],
            pos_y: vec![0.0; count],
            pos_z: vec![0.0; count],
            vel_x: vec![0.0; count],
            vel_y: vec![0.0; count],
            vel_z: vec![0.0; count],
            age: vec![0.0; count],
            lifetime: vec![0.0; count],
            rotation: vec![0.0; count],
            angular_velocity: vec![0.0; count],
            size: vec![0.0; count],
            color_r: vec![0.0; count],
            color_g: vec![0.0; count],
            color_b: vec![0.0; count],
            color_a: vec![0.0; count],
            alive: vec![0; count],
        })
    }

    /// Builds a GPU `SoA` state from a CPU particle system pool.
    ///
    /// This copies the full pool in slot order (including dead slots), matching
    /// CPU slot semantics.
    pub fn from_system(system: &ParticleSystem) -> Result<Self, CudaParticleError> {
        let particles = system.particles();
        validate_particle_count(particles.len())?;
        let mut state = Self::with_capacity_slots(particles.len())?;
        for (index, particle) in particles.iter().enumerate() {
            state.pos_x[index] = particle.position[0];
            state.pos_y[index] = particle.position[1];
            state.pos_z[index] = particle.position[2];
            state.vel_x[index] = particle.velocity[0];
            state.vel_y[index] = particle.velocity[1];
            state.vel_z[index] = particle.velocity[2];
            state.age[index] = particle.age;
            state.lifetime[index] = particle.lifetime;
            state.rotation[index] = particle.rotation;
            state.angular_velocity[index] = particle.angular_velocity;
            state.size[index] = particle.size;
            state.color_r[index] = particle.color[0];
            state.color_g[index] = particle.color[1];
            state.color_b[index] = particle.color[2];
            state.color_a[index] = particle.color[3];
            state.alive[index] = u32::from(particle.alive);
        }
        state.validate()?;
        Ok(state)
    }

    /// Validates internal consistency and value finiteness.
    pub fn validate(&self) -> Result<(), CudaParticleError> {
        let n = self.len();
        validate_particle_count(n)?;
        let lengths = [
            self.pos_x.len(),
            self.pos_y.len(),
            self.pos_z.len(),
            self.vel_x.len(),
            self.vel_y.len(),
            self.vel_z.len(),
            self.age.len(),
            self.lifetime.len(),
            self.rotation.len(),
            self.angular_velocity.len(),
            self.size.len(),
            self.color_r.len(),
            self.color_g.len(),
            self.color_b.len(),
            self.color_a.len(),
            self.alive.len(),
        ];
        if lengths.iter().any(|&len| len != n) {
            return Err(CudaParticleError::InvalidConfig(format!(
                "all SoA vectors must have the same length ({n}), got {lengths:?}"
            )));
        }

        for i in 0..n {
            let values = [
                ("pos_x", self.pos_x[i]),
                ("pos_y", self.pos_y[i]),
                ("pos_z", self.pos_z[i]),
                ("vel_x", self.vel_x[i]),
                ("vel_y", self.vel_y[i]),
                ("vel_z", self.vel_z[i]),
                ("age", self.age[i]),
                ("lifetime", self.lifetime[i]),
                ("rotation", self.rotation[i]),
                ("angular_velocity", self.angular_velocity[i]),
                ("size", self.size[i]),
                ("color_r", self.color_r[i]),
                ("color_g", self.color_g[i]),
                ("color_b", self.color_b[i]),
                ("color_a", self.color_a[i]),
            ];
            for (name, value) in values {
                if !value.is_finite() {
                    return Err(CudaParticleError::NonFiniteInput(format!(
                        "{name}[{i}] is not finite"
                    )));
                }
            }
            let alive = self.alive[i];
            if alive > 1 {
                return Err(CudaParticleError::InvalidConfig(format!(
                    "alive[{i}] must be 0 or 1, got {alive}"
                )));
            }
            if self.lifetime[i] < 0.0 {
                return Err(CudaParticleError::InvalidConfig(format!(
                    "lifetime[{i}] must be >= 0"
                )));
            }
            if self.age[i] < 0.0 {
                return Err(CudaParticleError::InvalidConfig(format!(
                    "age[{i}] must be >= 0"
                )));
            }
            if self.size[i] < 0.0 {
                return Err(CudaParticleError::InvalidConfig(format!(
                    "size[{i}] must be >= 0"
                )));
            }
        }
        Ok(())
    }
}

/// Host-side buffer bundle (alias-like name for the task contract).
pub type GpuParticleBuffers = GpuParticleState;

fn validate_particle_count(count: usize) -> Result<(), CudaParticleError> {
    if count > MAX_CUDA_PARTICLES {
        return Err(CudaParticleError::Limit(format!(
            "particle count {count} exceeds MAX_CUDA_PARTICLES ({MAX_CUDA_PARTICLES})"
        )));
    }
    Ok(())
}

fn checked_f32_buffer_len(count: usize) -> Result<usize, CudaParticleError> {
    if count > MAX_CUDA_PARTICLES {
        return Err(CudaParticleError::Limit(format!(
            "particle count {count} exceeds MAX_CUDA_PARTICLES ({MAX_CUDA_PARTICLES})"
        )));
    }
    Ok(count)
}

fn checked_u32_count(count: usize) -> Result<u32, CudaParticleError> {
    u32::try_from(count).map_err(|_| {
        CudaParticleError::Limit(format!("particle count {count} does not fit into u32"))
    })
}

fn clamp01(value: f32) -> f32 {
    if value <= 0.0 {
        0.0
    } else if value >= 1.0 {
        1.0
    } else if value.is_nan() {
        0.0
    } else {
        value
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
fn write_particle_step_ptx_params_and_setup(ptx: &mut String) {
    ptx.push_str(".version 8.0\n");
    ptx.push_str(".target sm_80\n");
    ptx.push_str(".address_size 64\n\n");
    ptx.push_str(".visible .entry particle_step(\n");
    ptx.push_str("    .param .u64 pos_x_ptr,\n");
    ptx.push_str("    .param .u64 pos_y_ptr,\n");
    ptx.push_str("    .param .u64 pos_z_ptr,\n");
    ptx.push_str("    .param .u64 vel_x_ptr,\n");
    ptx.push_str("    .param .u64 vel_y_ptr,\n");
    ptx.push_str("    .param .u64 vel_z_ptr,\n");
    ptx.push_str("    .param .u64 age_ptr,\n");
    ptx.push_str("    .param .u64 lifetime_ptr,\n");
    ptx.push_str("    .param .u64 rotation_ptr,\n");
    ptx.push_str("    .param .u64 ang_vel_ptr,\n");
    ptx.push_str("    .param .u64 size_ptr,\n");
    ptx.push_str("    .param .u64 color_r_ptr,\n");
    ptx.push_str("    .param .u64 color_g_ptr,\n");
    ptx.push_str("    .param .u64 color_b_ptr,\n");
    ptx.push_str("    .param .u64 color_a_ptr,\n");
    ptx.push_str("    .param .u64 alive_ptr,\n");
    ptx.push_str("    .param .u32 n,\n");
    ptx.push_str("    .param .f32 dt,\n");
    ptx.push_str("    .param .f32 gx,\n");
    ptx.push_str("    .param .f32 gy,\n");
    ptx.push_str("    .param .f32 gz,\n");
    ptx.push_str("    .param .f32 drag,\n");
    ptx.push_str("    .param .f32 size_start,\n");
    ptx.push_str("    .param .f32 size_end,\n");
    ptx.push_str("    .param .f32 color_start_r,\n");
    ptx.push_str("    .param .f32 color_start_g,\n");
    ptx.push_str("    .param .f32 color_start_b,\n");
    ptx.push_str("    .param .f32 color_start_a,\n");
    ptx.push_str("    .param .f32 color_end_r,\n");
    ptx.push_str("    .param .f32 color_end_g,\n");
    ptx.push_str("    .param .f32 color_end_b,\n");
    ptx.push_str("    .param .f32 color_end_a\n");
    ptx.push_str(")\n{\n");
    ptx.push_str("    .reg .pred %p<16>;\n");
    ptx.push_str("    .reg .u32 %r<24>;\n");
    ptx.push_str("    .reg .u64 %rd<40>;\n");
    ptx.push_str("    .reg .f32 %f<96>;\n\n");

    ptx.push_str("    ld.param.u64 %rd1, [pos_x_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd2, [pos_y_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd3, [pos_z_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd4, [vel_x_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd5, [vel_y_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd6, [vel_z_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd7, [age_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd8, [lifetime_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd9, [rotation_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd10, [ang_vel_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd11, [size_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd12, [color_r_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd13, [color_g_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd14, [color_b_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd15, [color_a_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd16, [alive_ptr];\n");
    ptx.push_str("    ld.param.u32 %r1, [n];\n");
    ptx.push_str("    ld.param.f32 %f1, [dt];\n");
    ptx.push_str("    ld.param.f32 %f2, [gx];\n");
    ptx.push_str("    ld.param.f32 %f3, [gy];\n");
    ptx.push_str("    ld.param.f32 %f4, [gz];\n");
    ptx.push_str("    ld.param.f32 %f5, [drag];\n");
    ptx.push_str("    ld.param.f32 %f6, [size_start];\n");
    ptx.push_str("    ld.param.f32 %f7, [size_end];\n");
    ptx.push_str("    ld.param.f32 %f8, [color_start_r];\n");
    ptx.push_str("    ld.param.f32 %f9, [color_start_g];\n");
    ptx.push_str("    ld.param.f32 %f10, [color_start_b];\n");
    ptx.push_str("    ld.param.f32 %f11, [color_start_a];\n");
    ptx.push_str("    ld.param.f32 %f12, [color_end_r];\n");
    ptx.push_str("    ld.param.f32 %f13, [color_end_g];\n");
    ptx.push_str("    ld.param.f32 %f14, [color_end_b];\n");
    ptx.push_str("    ld.param.f32 %f15, [color_end_a];\n\n");

    ptx.push_str("    mov.u32 %r2, %ctaid.x;\n");
    ptx.push_str("    mov.u32 %r3, %ntid.x;\n");
    ptx.push_str("    mov.u32 %r4, %tid.x;\n");
    ptx.push_str("    mad.lo.s32 %r5, %r2, %r3, %r4;\n");
    ptx.push_str("    setp.ge.u32 %p0, %r5, %r1;\n");
    ptx.push_str("    @%p0 bra DONE;\n\n");

    ptx.push_str("    mul.wide.u32 %rd20, %r5, 4;\n");
    ptx.push_str("    add.u64 %rd21, %rd16, %rd20;\n");
    ptx.push_str("    ld.global.u32 %r6, [%rd21];\n");
    ptx.push_str("    setp.eq.u32 %p1, %r6, 0;\n");
    ptx.push_str("    @%p1 bra DONE;\n\n");
}

fn write_particle_step_ptx_kernel_body(ptx: &mut String) {
    // Load state.
    ptx.push_str("    add.u64 %rd22, %rd1, %rd20;\n");
    ptx.push_str("    add.u64 %rd23, %rd2, %rd20;\n");
    ptx.push_str("    add.u64 %rd24, %rd3, %rd20;\n");
    ptx.push_str("    add.u64 %rd25, %rd4, %rd20;\n");
    ptx.push_str("    add.u64 %rd26, %rd5, %rd20;\n");
    ptx.push_str("    add.u64 %rd27, %rd6, %rd20;\n");
    ptx.push_str("    add.u64 %rd28, %rd7, %rd20;\n");
    ptx.push_str("    add.u64 %rd29, %rd8, %rd20;\n");
    ptx.push_str("    add.u64 %rd30, %rd9, %rd20;\n");
    ptx.push_str("    add.u64 %rd31, %rd10, %rd20;\n");
    ptx.push_str("    add.u64 %rd32, %rd11, %rd20;\n");
    ptx.push_str("    add.u64 %rd33, %rd12, %rd20;\n");
    ptx.push_str("    add.u64 %rd34, %rd13, %rd20;\n");
    ptx.push_str("    add.u64 %rd35, %rd14, %rd20;\n");
    ptx.push_str("    add.u64 %rd36, %rd15, %rd20;\n");

    ptx.push_str("    ld.global.f32 %f20, [%rd22];\n");
    ptx.push_str("    ld.global.f32 %f21, [%rd23];\n");
    ptx.push_str("    ld.global.f32 %f22, [%rd24];\n");
    ptx.push_str("    ld.global.f32 %f23, [%rd25];\n");
    ptx.push_str("    ld.global.f32 %f24, [%rd26];\n");
    ptx.push_str("    ld.global.f32 %f25, [%rd27];\n");
    ptx.push_str("    ld.global.f32 %f26, [%rd28];\n");
    ptx.push_str("    ld.global.f32 %f27, [%rd29];\n");
    ptx.push_str("    ld.global.f32 %f28, [%rd30];\n");
    ptx.push_str("    ld.global.f32 %f29, [%rd31];\n");

    // velocity += (gravity - drag * velocity) * dt
    ptx.push_str("    mul.f32 %f30, %f5, %f23;\n");
    ptx.push_str("    sub.f32 %f30, %f2, %f30;\n");
    ptx.push_str("    fma.rn.f32 %f23, %f30, %f1, %f23;\n");
    ptx.push_str("    mul.f32 %f30, %f5, %f24;\n");
    ptx.push_str("    sub.f32 %f30, %f3, %f30;\n");
    ptx.push_str("    fma.rn.f32 %f24, %f30, %f1, %f24;\n");
    ptx.push_str("    mul.f32 %f30, %f5, %f25;\n");
    ptx.push_str("    sub.f32 %f30, %f4, %f30;\n");
    ptx.push_str("    fma.rn.f32 %f25, %f30, %f1, %f25;\n");

    // position += velocity * dt
    ptx.push_str("    fma.rn.f32 %f20, %f23, %f1, %f20;\n");
    ptx.push_str("    fma.rn.f32 %f21, %f24, %f1, %f21;\n");
    ptx.push_str("    fma.rn.f32 %f22, %f25, %f1, %f22;\n");

    // age += dt; rotation += angular_velocity * dt
    ptx.push_str("    add.f32 %f26, %f26, %f1;\n");
    ptx.push_str("    fma.rn.f32 %f28, %f29, %f1, %f28;\n");

    // if age >= lifetime -> dead
    ptx.push_str("    setp.ge.f32 %p2, %f26, %f27;\n");
    ptx.push_str("    @%p2 bra EXPIRED;\n");

    // t = clamp01(age / lifetime), defensive: if lifetime <= 0 -> t=1
    ptx.push_str("    setp.gt.f32 %p3, %f27, 0f00000000;\n");
    ptx.push_str("    mov.f32 %f31, 0f3F800000;\n");
    ptx.push_str("    @!%p3 bra T_READY;\n");
    ptx.push_str("    div.rn.f32 %f31, %f26, %f27;\n");
    ptx.push_str("    max.f32 %f31, %f31, 0f00000000;\n");
    ptx.push_str("    min.f32 %f31, %f31, 0f3F800000;\n");
    ptx.push_str("T_READY:\n");

    // size lerp
    ptx.push_str("    sub.f32 %f32, %f7, %f6;\n");
    ptx.push_str("    fma.rn.f32 %f32, %f32, %f31, %f6;\n");

    // color lerp + clamp01
    ptx.push_str("    sub.f32 %f33, %f12, %f8;\n");
    ptx.push_str("    fma.rn.f32 %f33, %f33, %f31, %f8;\n");
    ptx.push_str("    max.f32 %f33, %f33, 0f00000000;\n");
    ptx.push_str("    min.f32 %f33, %f33, 0f3F800000;\n");

    ptx.push_str("    sub.f32 %f34, %f13, %f9;\n");
    ptx.push_str("    fma.rn.f32 %f34, %f34, %f31, %f9;\n");
    ptx.push_str("    max.f32 %f34, %f34, 0f00000000;\n");
    ptx.push_str("    min.f32 %f34, %f34, 0f3F800000;\n");

    ptx.push_str("    sub.f32 %f35, %f14, %f10;\n");
    ptx.push_str("    fma.rn.f32 %f35, %f35, %f31, %f10;\n");
    ptx.push_str("    max.f32 %f35, %f35, 0f00000000;\n");
    ptx.push_str("    min.f32 %f35, %f35, 0f3F800000;\n");

    ptx.push_str("    sub.f32 %f36, %f15, %f11;\n");
    ptx.push_str("    fma.rn.f32 %f36, %f36, %f31, %f11;\n");
    ptx.push_str("    max.f32 %f36, %f36, 0f00000000;\n");
    ptx.push_str("    min.f32 %f36, %f36, 0f3F800000;\n");

    // Store active result.
    ptx.push_str("    st.global.f32 [%rd22], %f20;\n");
    ptx.push_str("    st.global.f32 [%rd23], %f21;\n");
    ptx.push_str("    st.global.f32 [%rd24], %f22;\n");
    ptx.push_str("    st.global.f32 [%rd25], %f23;\n");
    ptx.push_str("    st.global.f32 [%rd26], %f24;\n");
    ptx.push_str("    st.global.f32 [%rd27], %f25;\n");
    ptx.push_str("    st.global.f32 [%rd28], %f26;\n");
    ptx.push_str("    st.global.f32 [%rd30], %f28;\n");
    ptx.push_str("    st.global.f32 [%rd32], %f32;\n");
    ptx.push_str("    st.global.f32 [%rd33], %f33;\n");
    ptx.push_str("    st.global.f32 [%rd34], %f34;\n");
    ptx.push_str("    st.global.f32 [%rd35], %f35;\n");
    ptx.push_str("    st.global.f32 [%rd36], %f36;\n");
    ptx.push_str("    bra DONE;\n\n");

    ptx.push_str("EXPIRED:\n");
    // Store integrated values but mark dead; size/color keep previous values in memory
    // (CPU does not update them for expired particles).
    ptx.push_str("    st.global.f32 [%rd22], %f20;\n");
    ptx.push_str("    st.global.f32 [%rd23], %f21;\n");
    ptx.push_str("    st.global.f32 [%rd24], %f22;\n");
    ptx.push_str("    st.global.f32 [%rd25], %f23;\n");
    ptx.push_str("    st.global.f32 [%rd26], %f24;\n");
    ptx.push_str("    st.global.f32 [%rd27], %f25;\n");
    ptx.push_str("    st.global.f32 [%rd28], %f26;\n");
    ptx.push_str("    st.global.f32 [%rd30], %f28;\n");
    ptx.push_str("    mov.u32 %r7, 0;\n");
    ptx.push_str("    st.global.u32 [%rd21], %r7;\n");

    ptx.push_str("DONE:\n");
    ptx.push_str("    ret;\n");
    ptx.push_str("}\n");
}

fn build_particle_step_ptx() -> Vec<u8> {
    // PTX 8.0 / sm_80 kernel: one thread per particle slot.
    // Integrates alive slots in-place on SoA buffers.
    let mut ptx = String::new();
    write_particle_step_ptx_params_and_setup(&mut ptx);
    write_particle_step_ptx_kernel_body(&mut ptx);
    let mut bytes = ptx.into_bytes();
    bytes.push(0);
    bytes
}
/// CPU reference implementation of the same integration step as [`step_gpu`].
///
/// This is intended for parity tests and deterministic validation. It applies
/// the same formula/order as `ParticleSystem::update` for already-existing
/// slots and does not perform spawning or accumulator management.
pub fn cpu_step_reference(
    params: &GpuParticleStepParams,
    state: &GpuParticleState,
) -> Result<GpuParticleState, CudaParticleError> {
    params.validate()?;
    state.validate()?;

    let mut out = state.clone();
    let n = out.len();
    let dt = params.dt;
    let g = params.gravity;
    let drag = params.drag;

    for i in 0..n {
        if out.alive[i] == 0 {
            continue;
        }

        out.vel_x[i] += (g[0] - drag * out.vel_x[i]) * dt;
        out.vel_y[i] += (g[1] - drag * out.vel_y[i]) * dt;
        out.vel_z[i] += (g[2] - drag * out.vel_z[i]) * dt;

        out.pos_x[i] += out.vel_x[i] * dt;
        out.pos_y[i] += out.vel_y[i] * dt;
        out.pos_z[i] += out.vel_z[i] * dt;

        out.age[i] += dt;
        out.rotation[i] += out.angular_velocity[i] * dt;

        if out.age[i] >= out.lifetime[i] {
            out.alive[i] = 0;
            continue;
        }

        let t = if out.lifetime[i] > 0.0 {
            clamp01(out.age[i] / out.lifetime[i])
        } else {
            1.0
        };
        out.size[i] = lerp(params.size_start, params.size_end, t);
        out.color_r[i] = clamp01(lerp(params.color_start[0], params.color_end[0], t));
        out.color_g[i] = clamp01(lerp(params.color_start[1], params.color_end[1], t));
        out.color_b[i] = clamp01(lerp(params.color_start[2], params.color_end[2], t));
        out.color_a[i] = clamp01(lerp(params.color_start[3], params.color_end[3], t));
    }

    Ok(out)
}

/// Returns `true` when a CUDA device/driver is available for particle compute.
#[must_use]
pub fn cuda_particles_available() -> bool {
    matches!(platform_cuda::cuda_probe(), Ok(devices) if !devices.is_empty())
}

/// Probes CUDA availability and returns the first device name.
pub fn cuda_particles_probe() -> Result<String, CudaParticleError> {
    let devices = platform_cuda::cuda_probe()?;
    let device = devices
        .first()
        .ok_or_else(|| CudaParticleError::NotAvailable("CUDA device not found".to_owned()))?;
    Ok(device.name.clone())
}

struct DeviceParticleBuffers {
    pos_x: CudaBuffer,
    pos_y: CudaBuffer,
    pos_z: CudaBuffer,
    vel_x: CudaBuffer,
    vel_y: CudaBuffer,
    vel_z: CudaBuffer,
    age: CudaBuffer,
    lifetime: CudaBuffer,
    rotation: CudaBuffer,
    ang_vel: CudaBuffer,
    size: CudaBuffer,
    color_r: CudaBuffer,
    color_g: CudaBuffer,
    color_b: CudaBuffer,
    color_a: CudaBuffer,
    alive: CudaBuffer,
}

impl DeviceParticleBuffers {
    fn upload(ctx: &CudaContext, state: &GpuParticleState) -> Result<Self, CudaParticleError> {
        let n = state.len();
        let buffers = Self {
            pos_x: CudaBuffer::alloc_f32(ctx, n)?,
            pos_y: CudaBuffer::alloc_f32(ctx, n)?,
            pos_z: CudaBuffer::alloc_f32(ctx, n)?,
            vel_x: CudaBuffer::alloc_f32(ctx, n)?,
            vel_y: CudaBuffer::alloc_f32(ctx, n)?,
            vel_z: CudaBuffer::alloc_f32(ctx, n)?,
            age: CudaBuffer::alloc_f32(ctx, n)?,
            lifetime: CudaBuffer::alloc_f32(ctx, n)?,
            rotation: CudaBuffer::alloc_f32(ctx, n)?,
            ang_vel: CudaBuffer::alloc_f32(ctx, n)?,
            size: CudaBuffer::alloc_f32(ctx, n)?,
            color_r: CudaBuffer::alloc_f32(ctx, n)?,
            color_g: CudaBuffer::alloc_f32(ctx, n)?,
            color_b: CudaBuffer::alloc_f32(ctx, n)?,
            color_a: CudaBuffer::alloc_f32(ctx, n)?,
            alive: CudaBuffer::alloc_f32(ctx, n)?,
        };
        buffers.pos_x.copy_from_f32(&state.pos_x)?;
        buffers.pos_y.copy_from_f32(&state.pos_y)?;
        buffers.pos_z.copy_from_f32(&state.pos_z)?;
        buffers.vel_x.copy_from_f32(&state.vel_x)?;
        buffers.vel_y.copy_from_f32(&state.vel_y)?;
        buffers.vel_z.copy_from_f32(&state.vel_z)?;
        buffers.age.copy_from_f32(&state.age)?;
        buffers.lifetime.copy_from_f32(&state.lifetime)?;
        buffers.rotation.copy_from_f32(&state.rotation)?;
        buffers.ang_vel.copy_from_f32(&state.angular_velocity)?;
        buffers.size.copy_from_f32(&state.size)?;
        buffers.color_r.copy_from_f32(&state.color_r)?;
        buffers.color_g.copy_from_f32(&state.color_g)?;
        buffers.color_b.copy_from_f32(&state.color_b)?;
        buffers.color_a.copy_from_f32(&state.color_a)?;
        let alive_f32: Vec<f32> = state.alive.iter().map(|&v| v as f32).collect();
        buffers.alive.copy_from_f32(&alive_f32)?;
        Ok(buffers)
    }

    fn download(&self, n: usize) -> Result<GpuParticleState, CudaParticleError> {
        let mut out = GpuParticleState::with_capacity_slots(n)?;
        self.pos_x.copy_to_f32(&mut out.pos_x)?;
        self.pos_y.copy_to_f32(&mut out.pos_y)?;
        self.pos_z.copy_to_f32(&mut out.pos_z)?;
        self.vel_x.copy_to_f32(&mut out.vel_x)?;
        self.vel_y.copy_to_f32(&mut out.vel_y)?;
        self.vel_z.copy_to_f32(&mut out.vel_z)?;
        self.age.copy_to_f32(&mut out.age)?;
        self.lifetime.copy_to_f32(&mut out.lifetime)?;
        self.rotation.copy_to_f32(&mut out.rotation)?;
        self.ang_vel.copy_to_f32(&mut out.angular_velocity)?;
        self.size.copy_to_f32(&mut out.size)?;
        self.color_r.copy_to_f32(&mut out.color_r)?;
        self.color_g.copy_to_f32(&mut out.color_g)?;
        self.color_b.copy_to_f32(&mut out.color_b)?;
        self.color_a.copy_to_f32(&mut out.color_a)?;
        let mut alive_out = vec![0.0_f32; n];
        self.alive.copy_to_f32(&mut alive_out)?;
        for (dst, src) in out.alive.iter_mut().zip(alive_out.iter()) {
            // Kernel writes 0 or 1; be tolerant to float representation.
            *dst = u32::from(*src >= 0.5);
        }
        Ok(out)
    }

    fn launch_args<'a>(
        &'a self,
        n_u32: u32,
        params: &'a GpuParticleStepParams,
    ) -> [CudaArg<'a>; 32] {
        [
            CudaArg::DevicePtr(&self.pos_x),
            CudaArg::DevicePtr(&self.pos_y),
            CudaArg::DevicePtr(&self.pos_z),
            CudaArg::DevicePtr(&self.vel_x),
            CudaArg::DevicePtr(&self.vel_y),
            CudaArg::DevicePtr(&self.vel_z),
            CudaArg::DevicePtr(&self.age),
            CudaArg::DevicePtr(&self.lifetime),
            CudaArg::DevicePtr(&self.rotation),
            CudaArg::DevicePtr(&self.ang_vel),
            CudaArg::DevicePtr(&self.size),
            CudaArg::DevicePtr(&self.color_r),
            CudaArg::DevicePtr(&self.color_g),
            CudaArg::DevicePtr(&self.color_b),
            CudaArg::DevicePtr(&self.color_a),
            CudaArg::DevicePtr(&self.alive),
            CudaArg::U32(n_u32),
            CudaArg::F32(params.dt),
            CudaArg::F32(params.gravity[0]),
            CudaArg::F32(params.gravity[1]),
            CudaArg::F32(params.gravity[2]),
            CudaArg::F32(params.drag),
            CudaArg::F32(params.size_start),
            CudaArg::F32(params.size_end),
            CudaArg::F32(params.color_start[0]),
            CudaArg::F32(params.color_start[1]),
            CudaArg::F32(params.color_start[2]),
            CudaArg::F32(params.color_start[3]),
            CudaArg::F32(params.color_end[0]),
            CudaArg::F32(params.color_end[1]),
            CudaArg::F32(params.color_end[2]),
            CudaArg::F32(params.color_end[3]),
        ]
    }
}

/// Integrates particle slots on the CUDA GPU.
///
/// This performs the same per-slot integration formula as
/// [`cpu_step_reference`] / `ParticleSystem::update` (without spawning). All
/// `SoA` vectors are copied to device buffers, the kernel is launched with one
/// thread per particle slot (`256` threads/block), and the updated `SoA` state is
/// copied back.
///
/// Empty state returns an empty state without CUDA allocation/launch.
pub fn step_gpu(
    params: &GpuParticleStepParams,
    state: &GpuParticleState,
) -> Result<GpuParticleState, CudaParticleError> {
    params.validate()?;
    state.validate()?;

    let n = state.len();
    if n == 0 {
        return Ok(GpuParticleState::new());
    }

    let devices = platform_cuda::cuda_probe()?;
    if devices.is_empty() {
        return Err(CudaParticleError::NotAvailable(
            "CUDA device not found".to_owned(),
        ));
    }

    let n_u32 = checked_u32_count(n)?;
    let _ = checked_f32_buffer_len(n)?;
    let ctx = CudaContext::new()?;
    let buffers = DeviceParticleBuffers::upload(&ctx, state)?;

    let ptx = build_particle_step_ptx();
    let module = CudaModule::load_ptx(&ctx, &ptx)?;
    let kernel = CudaFunction::find(&module, "particle_step")?;
    let grid_x = (n_u32 + BLOCK_SIZE - 1) / BLOCK_SIZE;
    let args = buffers.launch_args(n_u32, params);
    kernel.launch((grid_x, 1, 1), (BLOCK_SIZE, 1, 1), 0, &args)?;

    let out = buffers.download(n)?;
    out.validate()?;
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::particles::{ParticleConfig, ParticleSystem};

    fn assert_cuda_available_for_real_run() {
        match cuda_particles_probe() {
            Ok(name) => eprintln!("CUDA particle test device: {name}"),
            Err(CudaParticleError::NotAvailable(msg)) => {
                panic!("CUDA must be available on this machine (RTX 3060 expected): {msg}")
            }
            Err(err) => panic!("CUDA probe failed unexpectedly: {err}"),
        }
    }

    fn sample_params() -> GpuParticleStepParams {
        GpuParticleStepParams {
            dt: 1.0 / 60.0,
            gravity: [0.0, -9.81, 0.0],
            drag: 0.25,
            size_start: 0.2,
            size_end: 0.01,
            color_start: [1.0, 0.8, 0.2, 1.0],
            color_end: [0.2, 0.1, 0.0, 0.0],
        }
    }

    fn make_state(count: usize) -> GpuParticleState {
        let mut state = GpuParticleState::with_capacity_slots(count).expect("state");
        for i in 0..count {
            let fi = i as f32;
            state.pos_x[i] = fi * 0.01;
            state.pos_y[i] = 1.0 + fi * 0.001;
            state.pos_z[i] = -fi * 0.02;
            state.vel_x[i] = 0.5 + (fi % 13.0) * 0.01;
            state.vel_y[i] = 2.0 - (fi % 7.0) * 0.03;
            state.vel_z[i] = -0.25 + (fi % 5.0) * 0.02;
            state.age[i] = (fi % 10.0) * 0.01;
            state.lifetime[i] = 1.0 + (fi % 9.0) * 0.1;
            state.rotation[i] = fi * 0.1;
            state.angular_velocity[i] = -1.0 + (fi % 11.0) * 0.2;
            state.size[i] = 0.2;
            state.color_r[i] = 1.0;
            state.color_g[i] = 0.8;
            state.color_b[i] = 0.2;
            state.color_a[i] = 1.0;
            state.alive[i] = u32::from(i % 5 != 0);
        }
        // Ensure at least one alive slot for small-size parity cases.
        if count > 0 {
            state.alive[0] = 1;
        }
        // A few expired-on-next-step cases.
        if count > 3 {
            state.alive[3] = 1;
            state.age[3] = 0.99;
            state.lifetime[3] = 1.0;
        }
        if count > 6 {
            state.alive[6] = 1;
            state.age[6] = 2.0;
            state.lifetime[6] = 2.0;
        }
        state
    }

    fn max_abs_diff_state(a: &GpuParticleState, b: &GpuParticleState) -> f32 {
        let mut max_diff = 0.0_f32;
        let n = a.len().min(b.len());
        for i in 0..n {
            let vals = [
                (a.pos_x[i] - b.pos_x[i]).abs(),
                (a.pos_y[i] - b.pos_y[i]).abs(),
                (a.pos_z[i] - b.pos_z[i]).abs(),
                (a.vel_x[i] - b.vel_x[i]).abs(),
                (a.vel_y[i] - b.vel_y[i]).abs(),
                (a.vel_z[i] - b.vel_z[i]).abs(),
                (a.age[i] - b.age[i]).abs(),
                (a.lifetime[i] - b.lifetime[i]).abs(),
                (a.rotation[i] - b.rotation[i]).abs(),
                (a.angular_velocity[i] - b.angular_velocity[i]).abs(),
                (a.size[i] - b.size[i]).abs(),
                (a.color_r[i] - b.color_r[i]).abs(),
                (a.color_g[i] - b.color_g[i]).abs(),
                (a.color_b[i] - b.color_b[i]).abs(),
                (a.color_a[i] - b.color_a[i]).abs(),
                ((a.alive[i] as f32) - (b.alive[i] as f32)).abs(),
            ];
            for v in vals {
                if v > max_diff {
                    max_diff = v;
                }
            }
        }
        max_diff
    }

    #[test]
    fn params_validation_rejects_invalid_values() {
        let mut p = sample_params();
        p.dt = f32::NAN;
        assert!(matches!(
            p.validate(),
            Err(CudaParticleError::InvalidInput(_))
        ));
        p = sample_params();
        p.dt = -0.1;
        assert!(matches!(
            p.validate(),
            Err(CudaParticleError::InvalidInput(_))
        ));
        p = sample_params();
        p.gravity[1] = f32::INFINITY;
        assert!(matches!(
            p.validate(),
            Err(CudaParticleError::InvalidInput(_))
        ));
        p = sample_params();
        p.drag = -1.0;
        assert!(matches!(
            p.validate(),
            Err(CudaParticleError::InvalidInput(_))
        ));
        p = sample_params();
        p.drag = f32::NAN;
        assert!(matches!(
            p.validate(),
            Err(CudaParticleError::InvalidInput(_))
        ));
        p = sample_params();
        p.size_start = -0.1;
        assert!(matches!(
            p.validate(),
            Err(CudaParticleError::InvalidInput(_))
        ));
        p = sample_params();
        p.color_end[2] = f32::NAN;
        assert!(matches!(
            p.validate(),
            Err(CudaParticleError::InvalidInput(_))
        ));
    }

    #[test]
    fn state_validation_rejects_bad_layout_and_values() {
        let mut s = make_state(4);
        s.pos_y.pop();
        assert!(matches!(
            s.validate(),
            Err(CudaParticleError::InvalidConfig(_))
        ));

        let mut s = make_state(2);
        s.alive[0] = 2;
        assert!(matches!(
            s.validate(),
            Err(CudaParticleError::InvalidConfig(_))
        ));

        let mut s = make_state(2);
        s.vel_x[1] = f32::NAN;
        assert!(matches!(
            s.validate(),
            Err(CudaParticleError::NonFiniteInput(_))
        ));

        let mut s = make_state(2);
        s.lifetime[0] = -1.0;
        assert!(matches!(
            s.validate(),
            Err(CudaParticleError::InvalidConfig(_))
        ));

        let mut s = make_state(2);
        s.age[0] = -0.01;
        assert!(matches!(
            s.validate(),
            Err(CudaParticleError::InvalidConfig(_))
        ));
    }

    #[test]
    fn state_rejects_too_many_particles() {
        let err = GpuParticleState::with_capacity_slots(MAX_CUDA_PARTICLES + 1).unwrap_err();
        assert!(matches!(err, CudaParticleError::Limit(_)));
    }

    #[test]
    fn empty_state_step_cpu_and_gpu_safe() {
        let params = sample_params();
        let state = GpuParticleState::new();
        let cpu = cpu_step_reference(&params, &state).expect("cpu empty");
        assert!(cpu.is_empty());

        // GPU path should also return empty without launch/panic; if CUDA is unavailable,
        // this still must not panic before the empty-state short-circuit.
        let gpu = step_gpu(&params, &state).expect("gpu empty");
        assert!(gpu.is_empty());
    }

    #[test]
    fn ptx_contains_entry_version_and_nul() {
        let ptx = build_particle_step_ptx();
        assert!(!ptx.is_empty());
        assert_eq!(ptx.last().copied(), Some(0));
        let text = String::from_utf8_lossy(&ptx[..ptx.len() - 1]);
        assert!(text.contains(".version 8.0"));
        assert!(text.contains(".target sm_80"));
        assert!(text.contains(".visible .entry particle_step"));
        assert!(text.contains("fma.rn.f32"));
    }

    #[test]
    fn cpu_reference_matches_manual_formula() {
        let params = GpuParticleStepParams {
            dt: 0.5,
            gravity: [0.0, -10.0, 0.0],
            drag: 2.0,
            size_start: 1.0,
            size_end: 0.0,
            color_start: [1.0, 1.0, 1.0, 1.0],
            color_end: [0.0, 0.0, 0.0, 0.0],
        };
        let mut state = GpuParticleState::with_capacity_slots(2).expect("state");
        state.pos_x[0] = 0.0;
        state.pos_y[0] = 10.0;
        state.pos_z[0] = 0.0;
        state.vel_x[0] = 1.0;
        state.vel_y[0] = 0.0;
        state.vel_z[0] = 0.0;
        state.age[0] = 0.0;
        state.lifetime[0] = 2.0;
        state.rotation[0] = 0.0;
        state.angular_velocity[0] = 3.0;
        state.size[0] = 1.0;
        state.color_r[0] = 1.0;
        state.color_g[0] = 1.0;
        state.color_b[0] = 1.0;
        state.color_a[0] = 1.0;
        state.alive[0] = 1;
        // dead slot should remain untouched
        state.pos_x[1] = 99.0;
        state.alive[1] = 0;

        let out = cpu_step_reference(&params, &state).expect("cpu");
        // v += (g - drag*v)*dt : x: (0 - 2*1)*0.5 = -1 => v=0; y: (-10 - 0)*0.5 = -5
        assert!((out.vel_x[0] - 0.0).abs() < 1e-6);
        assert!((out.vel_y[0] - (-5.0)).abs() < 1e-6);
        // p += v*dt : x: 0 + 0*0.5 = 0; y: 10 + (-5)*0.5 = 7.5
        assert!((out.pos_x[0] - 0.0).abs() < 1e-6);
        assert!((out.pos_y[0] - 7.5).abs() < 1e-6);
        assert!((out.age[0] - 0.5).abs() < 1e-6);
        assert!((out.rotation[0] - 1.5).abs() < 1e-6);
        assert_eq!(out.alive[0], 1);
        assert!((out.size[0] - 0.75).abs() < 1e-6);
        assert!((out.color_a[0] - 0.75).abs() < 1e-6);
        // dead unchanged
        assert!((out.pos_x[1] - 99.0).abs() < 1e-6);
        assert_eq!(out.alive[1], 0);
    }
    #[test]
    fn from_system_copies_full_pool() {
        let config = ParticleConfig {
            capacity: 8,
            emit_rate: 0.0,
            burst_count: 3,
            seed: 42,
            ..ParticleConfig::default()
        };
        let mut system = ParticleSystem::new(config).expect("system");
        system.emit_burst(3).expect("burst");
        let state = GpuParticleState::from_system(&system).expect("from_system");
        assert_eq!(state.len(), 8);
        let particles = system.particles();
        for i in 0..8 {
            assert_eq!(state.alive[i] == 1, particles[i].alive);
            assert!((state.pos_x[i] - particles[i].position[0]).abs() < 1e-7);
            assert!((state.vel_y[i] - particles[i].velocity[1]).abs() < 1e-7);
            assert!((state.age[i] - particles[i].age).abs() < 1e-7);
            assert!((state.lifetime[i] - particles[i].lifetime).abs() < 1e-7);
            assert!((state.rotation[i] - particles[i].rotation).abs() < 1e-7);
            assert!((state.angular_velocity[i] - particles[i].angular_velocity).abs() < 1e-7);
            assert!((state.size[i] - particles[i].size).abs() < 1e-7);
            assert!((state.color_a[i] - particles[i].color[3]).abs() < 1e-7);
        }
    }

    #[test]
    fn cuda_real_gpu_parity_and_timing() {
        assert_cuda_available_for_real_run();

        let sizes = [1usize, 7, 256, 257, 1024, 65536];
        let param_cases = [
            GpuParticleStepParams {
                dt: 1.0 / 60.0,
                gravity: [0.0, -9.81, 0.0],
                drag: 0.0,
                size_start: 0.2,
                size_end: 0.0,
                color_start: [1.0, 1.0, 1.0, 1.0],
                color_end: [1.0, 1.0, 1.0, 0.0],
            },
            GpuParticleStepParams {
                dt: 0.033,
                gravity: [0.0, -9.81, 0.0],
                drag: 4.5,
                size_start: 0.5,
                size_end: 0.1,
                color_start: [1.0, 0.5, 0.1, 1.0],
                color_end: [0.1, 0.0, 0.0, 0.0],
            },
            GpuParticleStepParams {
                dt: 0.016,
                gravity: [1.5, 2.0, -3.0],
                drag: 0.25,
                size_start: 0.1,
                size_end: 0.3,
                color_start: [0.0, 0.2, 1.0, 0.8],
                color_end: [1.0, 1.0, 0.0, 0.1],
            },
            GpuParticleStepParams {
                dt: 0.0,
                gravity: [0.0, -9.81, 0.0],
                drag: 1.0,
                size_start: 0.2,
                size_end: 0.0,
                color_start: [1.0, 1.0, 1.0, 1.0],
                color_end: [0.0, 0.0, 0.0, 0.0],
            },
        ];

        // Warmup / smoke.
        let warm_state = make_state(128);
        let warm_params = sample_params();
        let _ = step_gpu(&warm_params, &warm_state).expect("warmup gpu");

        let mut global_max_diff = 0.0_f32;
        for &n in &sizes {
            for (case_idx, params) in param_cases.iter().enumerate() {
                let state = make_state(n);
                let cpu = cpu_step_reference(params, &state).expect("cpu reference");

                let t0 = std::time::Instant::now();
                let gpu = step_gpu(params, &state).expect("gpu step");
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

                let diff = max_abs_diff_state(&cpu, &gpu);
                if diff > global_max_diff {
                    global_max_diff = diff;
                }
                eprintln!(
                    "parity n={n} case={case_idx} dt={} drag={} gravity={:?} max_abs_diff={} elapsed_ms={:.3}",
                    params.dt, params.drag, params.gravity, diff, elapsed_ms
                );

                // Tolerance: allow small FP differences (FMA / instruction selection),
                // but keep tight. Target <= 1e-4 abs.
                assert!(
                    diff <= 1e-4,
                    "parity failed n={n} case={case_idx}: max_abs_diff={diff}"
                );
                assert_eq!(cpu.alive, gpu.alive, "alive mismatch n={n} case={case_idx}");

                // Determinism for this case.
                let gpu2 = step_gpu(params, &state).expect("gpu step second");
                let diff2 = max_abs_diff_state(&gpu, &gpu2);
                eprintln!("determinism n={n} case={case_idx} max_abs_diff={diff2}");
                assert!(diff2 == 0.0, "non-deterministic GPU result: {diff2}");

                // Result differs from input for active dt (skip dt==0 case).
                if params.dt > 0.0 {
                    let input_diff = max_abs_diff_state(&state, &gpu);
                    assert!(
                        input_diff > 0.0,
                        "GPU result should differ from input for dt>0 n={n} case={case_idx}"
                    );
                }
            }
        }

        // Explicit multi-block check (already covered by 256/257/1024/65536) and report.
        let big = make_state(65536);
        let params = sample_params();
        let cpu_big = cpu_step_reference(&params, &big).expect("cpu big");
        let t0 = std::time::Instant::now();
        let gpu_big = step_gpu(&params, &big).expect("gpu big");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let diff_big = max_abs_diff_state(&cpu_big, &gpu_big);
        eprintln!(
            "BIG parity n=65536 dt={} drag={} gravity={:?} max_abs_diff={} elapsed_ms={:.3}",
            params.dt, params.drag, params.gravity, diff_big, ms
        );
        assert!(diff_big <= 1e-4, "big parity diff too large: {diff_big}");
        eprintln!("GLOBAL max_abs_diff across all cases: {global_max_diff}");
    }

    #[test]
    fn cuda_probe_reports_device_or_skips() {
        // This test must give a real answer on RTX 3060 machine.
        match cuda_particles_probe() {
            Ok(name) => {
                assert!(!name.trim().is_empty());
                eprintln!("CUDA particles probe device: {name}");
            }
            Err(CudaParticleError::NotAvailable(msg)) => {
                panic!("CUDA expected available on RTX 3060 machine: {msg}");
            }
            Err(err) => panic!("unexpected probe error: {err}"),
        }
    }
}
