//! CGA beer showcase: deterministic bubble simulation (CGA sphere primitives,
//! bubble merging) and an analytic CUDA/PTX renderer for a glass of beer.
//!
//! The same CGA sphere primitive is used everywhere:
//! - simulation bubbles collide/merge using [`crate::cga::sphere`] and
//!   [`crate::cga::distance_sphere_sphere`];
//! - rendering uploads `Cl(4,1,0)` sphere coefficients `e1..e5` to the GPU and
//!   the PTX kernel extracts geometry analytically (no meshes/triangles).
//!
//! This is a self-contained showcase module (zero dependencies, safe Rust;
//! FFI lives in `platform_cuda.rs`).

#![allow(clippy::all, clippy::pedantic)]

use std::fmt::{self, Write as _};
use std::path::Path;
use std::time::Instant;

use crate::cga;
use crate::image;
use crate::platform_cuda::{
    self, CudaArg, CudaBuffer, CudaContext, CudaError, CudaEvent, CudaFunction, CudaModule,
};

/// Maximum number of simulated bubbles.
pub const MAX_BUBBLES: usize = 512;
/// Maximum number of rendered spheres (bubbles + foam).
pub const MAX_RENDER_SPHERES: usize = 1024;
/// Maximum number of persistent foam cells (CGA spheres) on the beer head.
pub const MAX_FOAM_CELLS: usize = 320;
/// Maximum render dimension.
pub const MAX_DIMENSION: u32 = 4096;
/// Maximum pixels per frame.
pub const MAX_PIXELS: usize = 16_777_216;
/// Maximum animation frames.
pub const MAX_FRAMES: u32 = 10_000;
/// CUDA block size.
pub const BLOCK_SIZE: u32 = 256;
const SPHERE_STRIDE_F32: usize = 16;

/// Typed errors of the CGA beer simulation/renderer.
#[derive(Clone, Debug, PartialEq)]
pub enum BeerError {
    /// Invalid configuration or input.
    InvalidInput(String),
    /// Safety limit exceeded.
    Limit(String),
    /// CGA geometry error.
    Cga(String),
    /// CUDA unavailable.
    NotAvailable(String),
    /// CUDA runtime error.
    Cuda(String),
    /// Image encode error.
    Image(String),
    /// Filesystem error.
    Io(String),
}

impl fmt::Display for BeerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "некорректные данные пива: {msg}"),
            Self::Limit(msg) => write!(f, "превышен лимит пива: {msg}"),
            Self::Cga(msg) => write!(f, "ошибка CGA-геометрии: {msg}"),
            Self::NotAvailable(msg) => write!(f, "CUDA недоступна для рендера пива: {msg}"),
            Self::Cuda(msg) => write!(f, "ошибка CUDA при рендере пива: {msg}"),
            Self::Image(msg) => write!(f, "ошибка изображения: {msg}"),
            Self::Io(msg) => write!(f, "ошибка ввода-вывода: {msg}"),
        }
    }
}

impl std::error::Error for BeerError {}

impl From<CudaError> for BeerError {
    fn from(value: CudaError) -> Self {
        match value {
            CudaError::NotAvailable(msg) => Self::NotAvailable(msg),
            other => Self::Cuda(other.to_string()),
        }
    }
}

impl From<cga::CgaError> for BeerError {
    fn from(value: cga::CgaError) -> Self {
        Self::Cga(value.to_string())
    }
}

impl From<image::ImageError> for BeerError {
    fn from(value: image::ImageError) -> Self {
        Self::Image(value.to_string())
    }
}

impl From<std::io::Error> for BeerError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value.to_string())
    }
}

/// Simulation configuration (all lengths in scene units).
#[derive(Clone, Debug, PartialEq)]
pub struct BeerConfig {
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Outer glass radius.
    pub glass_radius: f32,
    /// Inner liquid cylinder radius.
    pub liquid_radius: f32,
    /// Liquid bottom height.
    pub liquid_bottom: f32,
    /// Liquid surface height.
    pub liquid_top: f32,
    /// Glass height.
    pub glass_height: f32,
    /// Fixed simulation step (seconds).
    pub dt: f32,
    /// Nucleation rate (bubbles per second).
    pub spawn_per_sec: f32,
    /// Maximum active bubbles.
    pub max_bubbles: usize,
    /// Minimum bubble radius.
    pub min_radius: f32,
    /// Maximum bubble radius.
    pub max_radius: f32,
    /// Buoyancy speed factor.
    pub buoyancy: f32,
    /// Drag coefficient (1/s).
    pub drag: f32,
    /// Lateral wobble acceleration.
    pub wobble: f32,
}

impl Default for BeerConfig {
    fn default() -> Self {
        Self {
            seed: 0xBEE7_2027,
            glass_radius: 0.42,
            liquid_radius: 0.385,
            liquid_bottom: 0.04,
            liquid_top: 0.95,
            glass_height: 1.25,
            dt: 1.0 / 60.0,
            spawn_per_sec: 260.0,
            max_bubbles: 420,
            min_radius: 0.0022,
            max_radius: 0.012,
            buoyancy: 1.0,
            drag: 5.0,
            wobble: 0.55,
        }
    }
}

impl BeerConfig {
    fn validate(&self) -> Result<(), BeerError> {
        let finite = [
            ("glass_radius", self.glass_radius),
            ("liquid_radius", self.liquid_radius),
            ("liquid_bottom", self.liquid_bottom),
            ("liquid_top", self.liquid_top),
            ("glass_height", self.glass_height),
            ("dt", self.dt),
            ("spawn_per_sec", self.spawn_per_sec),
            ("min_radius", self.min_radius),
            ("max_radius", self.max_radius),
            ("buoyancy", self.buoyancy),
            ("drag", self.drag),
            ("wobble", self.wobble),
        ];
        for (name, value) in finite {
            if !value.is_finite() {
                return Err(BeerError::InvalidInput(format!(
                    "{name} должно быть конечным числом"
                )));
            }
        }
        if self.glass_radius <= 0.02
            || self.liquid_radius <= 0.0
            || self.liquid_radius >= self.glass_radius
        {
            return Err(BeerError::InvalidInput(
                "ожидается 0 < liquid_radius < glass_radius".to_owned(),
            ));
        }
        if self.liquid_bottom <= 0.0
            || self.liquid_top <= self.liquid_bottom
            || self.glass_height <= self.liquid_top
        {
            return Err(BeerError::InvalidInput(
                "ожидается liquid_bottom < liquid_top < glass_height".to_owned(),
            ));
        }
        if !(0.0 < self.dt && self.dt <= 0.05) {
            return Err(BeerError::InvalidInput(
                "dt должно быть в диапазоне (0, 0.05]".to_owned(),
            ));
        }
        if !(0.0..=5000.0).contains(&self.spawn_per_sec) {
            return Err(BeerError::InvalidInput(
                "spawn_per_sec вне диапазона [0, 5000]".to_owned(),
            ));
        }
        if self.max_bubbles == 0 || self.max_bubbles > MAX_BUBBLES {
            return Err(BeerError::Limit(format!(
                "max_bubbles={} вне диапазона [1, {MAX_BUBBLES}]",
                self.max_bubbles
            )));
        }
        if self.min_radius < 0.001 || self.max_radius <= self.min_radius || self.max_radius > 0.2 {
            return Err(BeerError::InvalidInput(
                "радиусы пузырьков вне допустимого диапазона".to_owned(),
            ));
        }
        if !(0.0..=5.0).contains(&self.buoyancy)
            || !(0.1..=100.0).contains(&self.drag)
            || !(0.0..=2.0).contains(&self.wobble)
        {
            return Err(BeerError::InvalidInput(
                "buoyancy/drag/wobble вне допустимого диапазона".to_owned(),
            ));
        }
        Ok(())
    }
}

/// A gas bubble (the CGA sphere primitive used for collisions and rendering).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bubble {
    /// Center position.
    pub center: [f32; 3],
    /// Bubble radius.
    pub radius: f32,
    /// Velocity.
    pub velocity: [f32; 3],
    /// Deterministic wobble phase.
    pub wobble_phase: f32,
}

/// A persistent foam cell sitting on the beer head (rendered as a CGA sphere).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoamCell {
    /// Center position on/above the foam head.
    pub center: [f32; 3],
    /// Cell radius.
    pub radius: f32,
    /// Deterministic bobbing phase.
    pub phase: f32,
}

/// Per-step simulation statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepStats {
    /// Newly nucleated bubbles.
    pub spawned: usize,
    /// Pair tests performed via the CGA sphere primitive.
    pub pair_tests: usize,
    /// Detected bubble contacts.
    pub collisions: usize,
    /// Merges performed.
    pub merges: usize,
    /// Bubbles that burst at the liquid surface.
    pub pops: usize,
}

/// Deterministic PRNG (xorshift64*).
#[derive(Clone, Debug)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        let state = seed ^ 0x9E37_79B9_7F4A_7C15;
        Self {
            state: if state == 0 {
                0xD1B5_4A32_D192_ED03
            } else {
                state
            },
        }
    }

    fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        let out = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (out >> 32) as u32
    }

    fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 16_777_216.0
    }
}

/// Carbonated liquid simulation in a cylindrical glass.
#[derive(Clone, Debug)]
pub struct BeerSim {
    config: BeerConfig,
    rng: Rng,
    time: f32,
    bubbles: Vec<Bubble>,
    foam: Vec<FoamCell>,
    nucleation_sites: Vec<[f32; 2]>,
    spawn_accum: f32,
    total_merges: u64,
    total_pops: u64,
    total_spawned: u64,
}

impl BeerSim {
    /// Create a simulation and pre-fill it with deterministic bubbles.
    pub fn new(config: BeerConfig) -> Result<Self, BeerError> {
        config.validate()?;
        let rng = Rng::new(config.seed);
        let mut sim = Self {
            config,
            rng,
            time: 0.0,
            bubbles: Vec::new(),
            foam: Vec::new(),
            nucleation_sites: Vec::new(),
            spawn_accum: 0.0,
            total_merges: 0,
            total_pops: 0,
            total_spawned: 0,
        };
        sim.init_nucleation_sites();
        sim.prefill();
        Ok(sim)
    }

    /// Configuration reference.
    #[must_use]
    pub fn config(&self) -> &BeerConfig {
        &self.config
    }

    /// Simulation time (seconds).
    #[must_use]
    pub fn time(&self) -> f32 {
        self.time
    }

    /// Current bubbles.
    #[must_use]
    pub fn bubbles(&self) -> &[Bubble] {
        &self.bubbles
    }

    /// Current persistent foam cells on the head.
    #[must_use]
    pub fn foam_cells(&self) -> &[FoamCell] {
        &self.foam
    }

    /// Current foam head thickness (grows as popped bubbles feed the head).
    #[must_use]
    pub fn foam_height(&self) -> f32 {
        let growth = self.foam.len() as f32 * 0.00026;
        (0.065 + growth).clamp(0.065, 0.15)
    }

    fn init_nucleation_sites(&mut self) {
        let cfg = &self.config;
        let count = 14usize;
        let max_radial = (cfg.liquid_radius - 0.06).max(0.02);
        self.nucleation_sites.clear();
        for i in 0..count {
            let angle = (i as f32) * 2.399_963_1_f32 + self.rng.next_f32() * 0.4;
            let radial = ((i as f32 + 0.6) / count as f32).sqrt()
                * max_radial
                * (0.75 + 0.25 * self.rng.next_f32());
            self.nucleation_sites
                .push([radial * angle.cos(), radial * angle.sin()]);
        }
    }

    fn sample_nucleation_xy(&mut self, radius: f32) -> [f32; 2] {
        let cfg = &self.config;
        let site = if self.nucleation_sites.is_empty() {
            [0.0, 0.0]
        } else {
            let idx = (self.rng.next_u32() as usize) % self.nucleation_sites.len();
            self.nucleation_sites[idx]
        };
        let jitter_angle = self.rng.next_f32() * std::f32::consts::TAU;
        let jitter_r = self.rng.next_f32() * 0.030;
        let mut x = site[0] + jitter_angle.cos() * jitter_r;
        let mut z = site[1] + jitter_angle.sin() * jitter_r;
        let max_radial = (cfg.liquid_radius - radius - 0.004).max(0.001);
        let rr = (x * x + z * z).sqrt();
        if rr > max_radial && rr > 0.0 {
            let scale = max_radial / rr;
            x *= scale;
            z *= scale;
        }
        [x, z]
    }

    /// Total merges across the simulation.
    #[must_use]
    pub const fn total_merges(&self) -> u64 {
        self.total_merges
    }

    /// Total surface pops across the simulation.
    #[must_use]
    pub const fn total_pops(&self) -> u64 {
        self.total_pops
    }

    /// Total nucleated bubbles across the simulation.
    #[must_use]
    pub const fn total_spawned(&self) -> u64 {
        self.total_spawned
    }

    fn rise_speed(&self, radius: f32) -> f32 {
        let ratio = (radius / self.config.max_radius).clamp(0.0, 1.0).sqrt();
        self.config.buoyancy * (0.10 + 0.45 * ratio)
    }

    fn prefill(&mut self) {
        let cfg = self.config.clone();
        let target = (cfg.max_bubbles * 2 / 3).clamp(8, MAX_BUBBLES);
        for _ in 0..target {
            let r = cfg.min_radius + (cfg.min_radius * 2.2) * self.rng.next_f32();
            let r = r.clamp(cfg.min_radius, cfg.max_radius);
            let [x, z] = self.sample_nucleation_xy(r);
            let lo = cfg.liquid_bottom + r + 0.002;
            let hi = (cfg.liquid_top - r - 0.01).max(lo);
            let y = lo + self.rng.next_f32() * (hi - lo);
            let bubble = Bubble {
                center: [x, y, z],
                radius: r,
                velocity: [
                    (self.rng.next_f32() - 0.5) * 0.10,
                    self.rise_speed(r) * 0.6,
                    (self.rng.next_f32() - 0.5) * 0.10,
                ],
                wobble_phase: self.rng.next_f32() * std::f32::consts::TAU,
            };
            self.bubbles.push(bubble);
        }
        // Initial foam head cells (deterministic) so frame 0 already has a head.
        let initial_foam = 150usize.min(MAX_FOAM_CELLS);
        for _ in 0..initial_foam {
            let r = 0.008 + 0.014 * self.rng.next_f32();
            let max_radial = (cfg.liquid_radius - r - 0.006).max(0.001);
            let angle = self.rng.next_f32() * std::f32::consts::TAU;
            let rad = self.rng.next_f32().sqrt() * max_radial;
            let phase = self.rng.next_f32() * std::f32::consts::TAU;
            self.foam.push(FoamCell {
                center: [
                    rad * angle.cos(),
                    cfg.liquid_top + 0.06 + r * 0.4,
                    rad * angle.sin(),
                ],
                radius: r,
                phase,
            });
        }
    }

    fn spawn_bubble(&mut self, radius: f32) -> Bubble {
        let [x, z] = self.sample_nucleation_xy(radius);
        let liquid_bottom = self.config.liquid_bottom;
        let phase = self.rng.next_f32() * std::f32::consts::TAU;
        let rise = self.rise_speed(radius);
        Bubble {
            center: [x, liquid_bottom + radius + 0.002, z],
            radius,
            velocity: [
                (self.rng.next_f32() - 0.5) * 0.10,
                rise * 0.5,
                (self.rng.next_f32() - 0.5) * 0.10,
            ],
            wobble_phase: phase,
        }
    }

    /// Advance the simulation by one fixed `dt` step.
    pub fn step(&mut self) -> Result<StepStats, BeerError> {
        self.config.validate()?;
        let cfg = self.config.clone();
        let dt = cfg.dt;
        let mut stats = StepStats::default();

        self.spawn_nucleation(&cfg, dt, &mut stats);
        self.integrate_and_pop(&cfg, dt, &mut stats);
        self.update_foam(&cfg);
        self.resolve_collisions(&mut stats);

        self.time += dt;
        Ok(stats)
    }

    fn spawn_nucleation(&mut self, cfg: &BeerConfig, dt: f32, stats: &mut StepStats) {
        if cfg.spawn_per_sec <= 0.0 {
            return;
        }
        self.spawn_accum += cfg.spawn_per_sec * dt;
        while self.spawn_accum >= 1.0 {
            self.spawn_accum -= 1.0;
            if self.bubbles.len() >= cfg.max_bubbles {
                self.spawn_accum = 0.0;
                break;
            }
            let r =
                (cfg.min_radius + (cfg.min_radius * 1.8) * self.rng.next_f32()).min(cfg.max_radius);
            let bubble = self.spawn_bubble(r);
            self.bubbles.push(bubble);
            stats.spawned += 1;
            self.total_spawned += 1;
        }
    }

    fn integrate_and_pop(&mut self, cfg: &BeerConfig, dt: f32, stats: &mut StepStats) {
        let mut kept: Vec<Bubble> = Vec::with_capacity(self.bubbles.len());
        let mut popped_cells: Vec<FoamCell> = Vec::new();
        let drag_k = (cfg.drag * dt).clamp(0.0, 1.0);
        let lateral_damp = (2.0 * dt).clamp(0.0, 0.5);
        for mut bubble in self.bubbles.drain(..) {
            let phase = bubble.wobble_phase + self.time * 3.1 + bubble.center[1] * 4.0;
            let ax = cfg.wobble * phase.sin();
            let az = cfg.wobble * (phase * 0.83 + 1.3).cos();
            let target = cfg.buoyancy
                * (0.10 + 0.45 * (bubble.radius / cfg.max_radius).clamp(0.0, 1.0).sqrt());
            bubble.velocity[1] += (target - bubble.velocity[1]) * drag_k;
            bubble.velocity[0] = (bubble.velocity[0] + ax * dt) * (1.0 - lateral_damp);
            bubble.velocity[2] = (bubble.velocity[2] + az * dt) * (1.0 - lateral_damp);
            bubble.center[0] += bubble.velocity[0] * dt;
            bubble.center[1] += bubble.velocity[1] * dt;
            bubble.center[2] += bubble.velocity[2] * dt;

            let max_radial = (cfg.liquid_radius - bubble.radius).max(0.001);
            let radial =
                (bubble.center[0] * bubble.center[0] + bubble.center[2] * bubble.center[2]).sqrt();
            if radial > max_radial && radial > 0.0 {
                let scale = max_radial / radial;
                bubble.center[0] *= scale;
                bubble.center[2] *= scale;
                let nx = bubble.center[0] / max_radial;
                let nz = bubble.center[2] / max_radial;
                let vn = bubble.velocity[0] * nx + bubble.velocity[2] * nz;
                if vn > 0.0 {
                    bubble.velocity[0] -= 1.4 * vn * nx;
                    bubble.velocity[2] -= 1.4 * vn * nz;
                }
            }
            let floor_y = cfg.liquid_bottom + bubble.radius;
            if bubble.center[1] < floor_y {
                bubble.center[1] = floor_y;
                if bubble.velocity[1] < 0.0 {
                    bubble.velocity[1] = 0.0;
                }
            }
            if bubble.center[1] + bubble.radius >= cfg.liquid_top {
                stats.pops += 1;
                self.total_pops += 1;
                // A popping bubble feeds the foam head: a new CGA foam cell
                // appears at the surface position with the bubble's footprint.
                let r_foam = bubble.radius.clamp(0.008, 0.022);
                popped_cells.push(FoamCell {
                    center: [
                        bubble.center[0],
                        cfg.liquid_top + r_foam * 0.4,
                        bubble.center[2],
                    ],
                    radius: r_foam,
                    phase: bubble.wobble_phase,
                });
                continue;
            }
            kept.push(bubble);
        }
        self.bubbles = kept;
        if !popped_cells.is_empty() {
            self.foam.extend(popped_cells);
            if self.foam.len() > MAX_FOAM_CELLS {
                let drop = self.foam.len() - MAX_FOAM_CELLS;
                self.foam.drain(0..drop);
            }
        }
    }

    fn update_foam(&mut self, cfg: &BeerConfig) {
        // Foam cells bob gently on the head; the head thickness grows with
        // the number of cells (popped bubbles).
        let foam_h = (0.065 + self.foam.len() as f32 * 0.00026).clamp(0.065, 0.15);
        let time = self.time;
        for (idx, cell) in self.foam.iter_mut().enumerate() {
            let phase = cell.phase + time * 2.4 + idx as f32 * 0.37;
            let max_radial = (cfg.liquid_radius - cell.radius * 0.45).max(0.001);
            let radial = (cell.center[0] * cell.center[0] + cell.center[2] * cell.center[2]).sqrt();
            if radial > max_radial && radial > 0.0 {
                let scale = max_radial / radial;
                cell.center[0] *= scale;
                cell.center[2] *= scale;
            }
            let dome = 1.0 - (radial / cfg.liquid_radius).clamp(0.0, 1.0).powi(2);
            cell.center[1] = cfg.liquid_top
                + foam_h * (0.70 + 0.22 * dome)
                + cell.radius * 0.28
                + 0.0035 * phase.sin();
        }
    }

    fn resolve_collisions(&mut self, stats: &mut StepStats) {
        // Collisions + merging via the CGA sphere primitive.
        let n = self.bubbles.len();
        let mut removed = vec![false; n];
        let mut cga_spheres: Vec<Option<crate::ga::Cga3d>> = Vec::with_capacity(n);
        for bubble in &self.bubbles {
            cga_spheres.push(cga::sphere(bubble.center, bubble.radius).ok());
        }
        for i in 0..n {
            if removed[i] {
                continue;
            }
            let mut j = i + 1;
            while j < n {
                if removed[j] {
                    j += 1;
                    continue;
                }
                let ri = self.bubbles[i].radius;
                let rj = self.bubbles[j].radius;
                let rsum = ri + rj;
                let dx = self.bubbles[i].center[0] - self.bubbles[j].center[0];
                let dy = self.bubbles[i].center[1] - self.bubbles[j].center[1];
                let dz = self.bubbles[i].center[2] - self.bubbles[j].center[2];
                if dx * dx + dy * dy + dz * dz > rsum * rsum {
                    j += 1;
                    continue;
                }
                stats.pair_tests += 1;
                let dist = match (&cga_spheres[i], &cga_spheres[j]) {
                    (Some(a), Some(b)) => {
                        cga::distance_sphere_sphere(a, b).unwrap_or(f32::INFINITY)
                    }
                    _ => continue,
                };
                if dist <= 0.0 {
                    stats.collisions += 1;
                    let bj = self.bubbles[j];
                    let m1 = ri * ri * ri;
                    let m2 = rj * rj * rj;
                    let total = m1 + m2;
                    if total <= 0.0 {
                        j += 1;
                        continue;
                    }
                    let w1 = m1 / total;
                    let w2 = m2 / total;
                    let cap = (self.config.max_radius * 2.0).max(self.config.max_radius);
                    let bi = &mut self.bubbles[i];
                    bi.center = [
                        bi.center[0] * w1 + bj.center[0] * w2,
                        bi.center[1] * w1 + bj.center[1] * w2,
                        bi.center[2] * w1 + bj.center[2] * w2,
                    ];
                    bi.velocity = [
                        bi.velocity[0] * w1 + bj.velocity[0] * w2,
                        bi.velocity[1] * w1 + bj.velocity[1] * w2,
                        bi.velocity[2] * w1 + bj.velocity[2] * w2,
                    ];
                    let merged_radius = total.cbrt();
                    bi.radius = merged_radius.min(cap);
                    cga_spheres[i] = cga::sphere(bi.center, bi.radius).ok();
                    removed[j] = true;
                    stats.merges += 1;
                    self.total_merges += 1;
                }
                j += 1;
            }
        }
        if stats.merges > 0 {
            let mut compacted = Vec::with_capacity(n);
            for (idx, bubble) in self.bubbles.drain(..).enumerate() {
                if !removed[idx] {
                    compacted.push(bubble);
                }
            }
            self.bubbles = compacted;
        }
    }
}

/// Camera description for the beer renderer.
#[derive(Clone, Debug, PartialEq)]
pub struct BeerCamera {
    /// Eye position.
    pub origin: [f32; 3],
    /// Look-at point.
    pub target: [f32; 3],
    /// Up vector.
    pub up: [f32; 3],
    /// Vertical field of view in degrees.
    pub vfov_degrees: f32,
}

/// Render configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct BeerRenderConfig {
    /// Frame width.
    pub width: u32,
    /// Frame height.
    pub height: u32,
    /// Camera.
    pub camera: BeerCamera,
    /// Table plane height.
    pub floor_y: f32,
}

impl Default for BeerRenderConfig {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            camera: BeerCamera {
                origin: [0.16, 1.02, 2.45],
                target: [0.0, 0.60, 0.0],
                up: [0.0, 1.0, 0.0],
                vfov_degrees: 35.0,
            },
            floor_y: -0.02,
        }
    }
}

/// Per-frame render report.
#[derive(Clone, Debug, PartialEq)]
pub struct BeerReport {
    /// Frame width.
    pub width: u32,
    /// Frame height.
    pub height: u32,
    /// Pixels.
    pub pixels: usize,
    /// Total rendered spheres (bubbles + foam).
    pub sphere_count: usize,
    /// Bubble spheres.
    pub bubble_count: usize,
    /// Foam spheres.
    pub foam_count: usize,
    /// GPU kernel time (CUDA events), ms.
    pub gpu_kernel_ms: f32,
    /// Total GPU/readback time, ms.
    pub gpu_total_ms: f32,
    /// Wall time, ms.
    pub wall_ms: f32,
    /// Megapixels per second.
    pub mpix_per_sec: f64,
    /// Sphere tests per second.
    pub sphere_tests_per_sec: f64,
    /// Device buffer bytes.
    pub buffer_bytes: usize,
    /// GPU name.
    pub device_name: String,
    /// CUDA driver version.
    pub driver_version: i32,
}

/// Frame record of an animation render.
#[derive(Clone, Debug, PartialEq)]
pub struct BeerFrameRecord {
    /// Frame index.
    pub frame_index: u32,
    /// Written PNG path.
    pub path: std::path::PathBuf,
    /// Frame report.
    pub report: BeerReport,
    /// Simulation stats of the step after this frame.
    pub sim_stats: StepStats,
}

/// Animation render summary.
#[derive(Clone, Debug, PartialEq)]
pub struct BeerAnimationSummary {
    /// Frames rendered.
    pub frames: usize,
    /// Width.
    pub width: u32,
    /// Height.
    pub height: u32,
    /// Pixels per frame.
    pub pixels: usize,
    /// Average kernel ms.
    pub avg_kernel_ms: f64,
    /// Min kernel ms.
    pub min_kernel_ms: f64,
    /// Max kernel ms.
    pub max_kernel_ms: f64,
    /// FPS-equivalent from average kernel time.
    pub fps_equivalent: f64,
    /// Total wall time ms.
    pub total_wall_ms: f64,
    /// Average rendered sphere count.
    pub avg_spheres: f64,
    /// Total merges during animation.
    pub merges_total: u64,
    /// Total pops during animation.
    pub pops_total: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct RenderSphere {
    center: [f32; 3],
    radius: f32,
    color: [f32; 3],
    kind: u8,
}

fn vec3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn vec3_scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn vec3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn vec3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn vec3_norm(a: [f32; 3]) -> Result<[f32; 3], BeerError> {
    let len = vec3_dot(a, a).sqrt();
    if !len.is_finite() || len <= 1e-8 {
        return Err(BeerError::InvalidInput(
            "нулевой или нечисловой вектор".to_owned(),
        ));
    }
    Ok([a[0] / len, a[1] / len, a[2] / len])
}

fn validate_render_config(config: &BeerRenderConfig) -> Result<usize, BeerError> {
    if config.width == 0
        || config.height == 0
        || config.width > MAX_DIMENSION
        || config.height > MAX_DIMENSION
    {
        return Err(BeerError::Limit(format!(
            "размер кадра {}x{} вне диапазона [1, {MAX_DIMENSION}]",
            config.width, config.height
        )));
    }
    let pixels = (config.width as usize)
        .checked_mul(config.height as usize)
        .ok_or_else(|| BeerError::Limit("переполнение размера кадра".to_owned()))?;
    if pixels > MAX_PIXELS {
        return Err(BeerError::Limit(format!(
            "пикселей {pixels} больше лимита {MAX_PIXELS}"
        )));
    }
    let finite = [
        ("camera.origin[0]", config.camera.origin[0]),
        ("camera.origin[1]", config.camera.origin[1]),
        ("camera.origin[2]", config.camera.origin[2]),
        ("camera.target[0]", config.camera.target[0]),
        ("camera.target[1]", config.camera.target[1]),
        ("camera.target[2]", config.camera.target[2]),
        ("floor_y", config.floor_y),
    ];
    for (name, value) in finite {
        if !value.is_finite() {
            return Err(BeerError::InvalidInput(format!(
                "{name} должно быть конечным числом"
            )));
        }
    }
    if !(1.0 < config.camera.vfov_degrees && config.camera.vfov_degrees < 179.0) {
        return Err(BeerError::InvalidInput(
            "vfov_degrees должно быть в (1, 179)".to_owned(),
        ));
    }
    Ok(pixels)
}

fn build_render_spheres(sim: &BeerSim) -> Vec<RenderSphere> {
    let mut out = Vec::new();
    for b in sim.bubbles() {
        if out.len() >= MAX_RENDER_SPHERES.saturating_sub(MAX_FOAM_CELLS) {
            break;
        }
        out.push(RenderSphere {
            center: b.center,
            radius: b.radius,
            color: [1.0, 0.92, 0.72],
            kind: 0,
        });
    }
    for cell in sim.foam_cells() {
        if out.len() >= MAX_RENDER_SPHERES {
            break;
        }
        out.push(RenderSphere {
            center: cell.center,
            radius: cell.radius,
            color: [1.0, 0.97, 0.90],
            kind: 1,
        });
    }
    out
}

fn pack_render_spheres(spheres: &[RenderSphere]) -> Result<Vec<f32>, BeerError> {
    if spheres.len() > MAX_RENDER_SPHERES {
        return Err(BeerError::Limit(format!(
            "сфер {} больше лимита {MAX_RENDER_SPHERES}",
            spheres.len()
        )));
    }
    let mut out = Vec::with_capacity(spheres.len() * SPHERE_STRIDE_F32);
    for (idx, s) in spheres.iter().enumerate() {
        if !s.radius.is_finite() || s.radius <= 0.0 {
            return Err(BeerError::InvalidInput(format!(
                "сфера #{idx} имеет некорректный радиус"
            )));
        }
        for v in s.center.into_iter().chain(s.color) {
            if !v.is_finite() {
                return Err(BeerError::InvalidInput(format!(
                    "сфера #{idx} содержит нечисловое значение"
                )));
            }
        }
        let mv = cga::sphere(s.center, s.radius)?;
        let e1 = mv.coeff(1).map_err(|e| BeerError::Cga(e.to_string()))?;
        let e2 = mv.coeff(2).map_err(|e| BeerError::Cga(e.to_string()))?;
        let e3 = mv.coeff(4).map_err(|e| BeerError::Cga(e.to_string()))?;
        let e4 = mv.coeff(8).map_err(|e| BeerError::Cga(e.to_string()))?;
        let e5 = mv.coeff(16).map_err(|e| BeerError::Cga(e.to_string()))?;
        out.extend_from_slice(&[
            e1,
            e2,
            e3,
            e4,
            e5,
            s.color[0].clamp(0.0, 1.0),
            s.color[1].clamp(0.0, 1.0),
            s.color[2].clamp(0.0, 1.0),
            f32::from(s.kind),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]);
    }
    Ok(out)
}

fn fhex(v: f32) -> String {
    format!("0f{:08X}", v.to_bits())
}

fn build_beer_ptx() -> Vec<u8> {
    let mut p = String::new();
    let _ = writeln!(p, ".version 8.0");
    let _ = writeln!(p, ".target sm_80");
    let _ = writeln!(p, ".address_size 64\n");
    let _ = writeln!(
        p,
        ".visible .entry render_cga_beer(\n    .param .u64 cam_ptr,\n    .param .u64 scene_ptr,\n    .param .u64 spheres_ptr,\n    .param .u64 out_ptr,\n    .param .u32 n_pixels\n)\n{{"
    );
    let _ = writeln!(p, "    .reg .pred p_guard, p_skip, p_tmp, p_hit;");
    let _ = writeln!(
        p,
        "    .reg .u32 r_idx, r_px, r_py, r_style, r_n, r_i, r_kind, r_k;"
    );
    let _ = writeln!(
        p,
        "    .reg .u64 rd_cam, rd_scene, rd_sph, rd_out, rd_a, rd_b;"
    );
    let _ = writeln!(
        p,
        "    .reg .f32 f_ox, f_oy, f_oz, f_fx, f_fy, f_fz, f_rx, f_ry, f_rz, f_ux, f_uy, f_uz, f_w, f_h;"
    );
    let _ = writeln!(
        p,
        "    .reg .f32 f_glass_r, f_liq_r, f_liq_bot, f_liq_top, f_glass_h, f_floor_y, f_count;"
    );
    let _ = writeln!(
        p,
        "    .reg .f32 f_l1x, f_l1y, f_l1z, f_l2x, f_l2y, f_l2z, f_u, f_v, f_dx, f_dy, f_dz;"
    );
    let _ = writeln!(
        p,
        "    .reg .f32 f_col_r, f_col_g, f_col_b, f_best_t, f_sph_t, f_sph_r, f_sph_g, f_sph_b, f_nx, f_ny, f_nz, f_kind;"
    );
    let _ = writeln!(
        p,
        "    .reg .f32 f_liq_t0, f_liq_t1, f_t0, f_t1, f_t2, f_t3, f_t4, f_t5, f_t6, f_t7, f_t8, f_t9, f_t10, f_t11, f_t12, f_t13, f_t14, f_t15;"
    );
    let _ = writeln!(
        p,
        "    .reg .f32 f_cx, f_cy, f_cz, f_rad, f_e1, f_e2, f_e3, f_e4, f_e5, f_cr, f_cg, f_cb, f_alpha, f_inv;"
    );
    let _ = writeln!(p, "    .reg .f32 f_view_x, f_view_y, f_view_z, f_spec1, f_spec2, f_rim, f_light, f_trans_r, f_trans_g, f_trans_b, f_len;");
    let _ = writeln!(
        p,
        "    .reg .f32 f_foam_top, f_foam_r, f_foam_t, f_fnx, f_fny, f_fnz, f_fpx, f_fpy, f_fpz;"
    );

    // Entry + pixel ray.
    let _ = writeln!(p, "    ld.param.u64 rd_cam, [cam_ptr];");
    let _ = writeln!(p, "    ld.param.u64 rd_scene, [scene_ptr];");
    let _ = writeln!(p, "    ld.param.u64 rd_sph, [spheres_ptr];");
    let _ = writeln!(p, "    ld.param.u64 rd_out, [out_ptr];");
    let _ = writeln!(p, "    ld.param.u32 r_n, [n_pixels];");
    let _ = writeln!(p, "    mov.u32 r_idx, %ctaid.x;");
    let _ = writeln!(p, "    mov.u32 r_px, %ntid.x;");
    let _ = writeln!(p, "    mov.u32 r_py, %tid.x;");
    let _ = writeln!(p, "    mad.lo.s32 r_idx, r_idx, r_px, r_py;");
    let _ = writeln!(p, "    setp.ge.u32 p_guard, r_idx, r_n;");
    let _ = writeln!(p, "    @p_guard bra DONE;");

    let _ = writeln!(p, "    ld.global.f32 f_ox, [rd_cam+0];");
    let _ = writeln!(p, "    ld.global.f32 f_oy, [rd_cam+4];");
    let _ = writeln!(p, "    ld.global.f32 f_oz, [rd_cam+8];");
    let _ = writeln!(p, "    ld.global.f32 f_fx, [rd_cam+12];");
    let _ = writeln!(p, "    ld.global.f32 f_fy, [rd_cam+16];");
    let _ = writeln!(p, "    ld.global.f32 f_fz, [rd_cam+20];");
    let _ = writeln!(p, "    ld.global.f32 f_rx, [rd_cam+24];");
    let _ = writeln!(p, "    ld.global.f32 f_ry, [rd_cam+28];");
    let _ = writeln!(p, "    ld.global.f32 f_rz, [rd_cam+32];");
    let _ = writeln!(p, "    ld.global.f32 f_ux, [rd_cam+36];");
    let _ = writeln!(p, "    ld.global.f32 f_uy, [rd_cam+40];");
    let _ = writeln!(p, "    ld.global.f32 f_uz, [rd_cam+44];");
    let _ = writeln!(p, "    ld.global.f32 f_w, [rd_cam+48];");
    let _ = writeln!(p, "    ld.global.f32 f_h, [rd_cam+52];");
    let _ = writeln!(p, "    ld.global.f32 f_glass_r, [rd_scene+0];");
    let _ = writeln!(p, "    ld.global.f32 f_liq_r, [rd_scene+4];");
    let _ = writeln!(p, "    ld.global.f32 f_liq_bot, [rd_scene+8];");
    let _ = writeln!(p, "    ld.global.f32 f_liq_top, [rd_scene+12];");
    let _ = writeln!(p, "    ld.global.f32 f_glass_h, [rd_scene+16];");
    let _ = writeln!(p, "    ld.global.f32 f_floor_y, [rd_scene+20];");
    let _ = writeln!(p, "    ld.global.f32 f_count, [rd_scene+24];");
    let _ = writeln!(p, "    ld.global.f32 f_l1x, [rd_scene+32];");
    let _ = writeln!(p, "    ld.global.f32 f_l1y, [rd_scene+36];");
    let _ = writeln!(p, "    ld.global.f32 f_l1z, [rd_scene+40];");
    let _ = writeln!(p, "    ld.global.f32 f_l2x, [rd_scene+44];");
    let _ = writeln!(p, "    ld.global.f32 f_l2y, [rd_scene+48];");
    let _ = writeln!(p, "    ld.global.f32 f_l2z, [rd_scene+52];");
    let _ = writeln!(p, "    ld.global.f32 f_foam_top, [rd_scene+28];");
    let _ = writeln!(p, "    ld.global.f32 f_foam_r, [rd_scene+60];");

    // Pixel coords.
    let _ = writeln!(p, "    cvt.rzi.u32.f32 r_style, f_w;");
    let _ = writeln!(p, "    rem.u32 r_px, r_idx, r_style;");
    let _ = writeln!(p, "    div.u32 r_py, r_idx, r_style;");
    let _ = writeln!(p, "    cvt.rn.f32.u32 f_u, r_px;");
    let _ = writeln!(p, "    cvt.rn.f32.u32 f_v, r_py;");
    let _ = writeln!(p, "    add.f32 f_u, f_u, {};", fhex(0.5));
    let _ = writeln!(p, "    add.f32 f_v, f_v, {};", fhex(0.5));
    let _ = writeln!(p, "    div.rn.f32 f_u, f_u, f_w;");
    let _ = writeln!(p, "    div.rn.f32 f_v, f_v, f_h;");
    let _ = writeln!(p, "    add.f32 f_u, f_u, f_u;");
    let _ = writeln!(p, "    add.f32 f_v, f_v, f_v;");
    let _ = writeln!(p, "    sub.f32 f_u, f_u, {};", fhex(1.0));
    let _ = writeln!(p, "    sub.f32 f_v, {}, f_v;", fhex(1.0));

    // Ray direction.
    let _ = writeln!(p, "    mul.f32 f_t0, f_rx, f_u;");
    let _ = writeln!(p, "    mul.f32 f_t1, f_ry, f_u;");
    let _ = writeln!(p, "    mul.f32 f_t2, f_rz, f_u;");
    let _ = writeln!(p, "    fma.rn.f32 f_t0, f_ux, f_v, f_t0;");
    let _ = writeln!(p, "    fma.rn.f32 f_t1, f_uy, f_v, f_t1;");
    let _ = writeln!(p, "    fma.rn.f32 f_t2, f_uz, f_v, f_t2;");
    let _ = writeln!(p, "    add.f32 f_t0, f_fx, f_t0;");
    let _ = writeln!(p, "    add.f32 f_t1, f_fy, f_t1;");
    let _ = writeln!(p, "    add.f32 f_t2, f_fz, f_t2;");
    let _ = writeln!(p, "    mul.f32 f_t3, f_t0, f_t0;");
    let _ = writeln!(p, "    fma.rn.f32 f_t3, f_t1, f_t1, f_t3;");
    let _ = writeln!(p, "    fma.rn.f32 f_t3, f_t2, f_t2, f_t3;");
    let _ = writeln!(p, "    sqrt.rn.f32 f_t3, f_t3;");
    let _ = writeln!(p, "    rcp.rn.f32 f_t3, f_t3;");
    let _ = writeln!(p, "    mul.f32 f_dx, f_t0, f_t3;");
    let _ = writeln!(p, "    mul.f32 f_dy, f_t1, f_t3;");
    let _ = writeln!(p, "    mul.f32 f_dz, f_t2, f_t3;");

    // Background gradient + warm glow behind the glass.
    let _ = writeln!(p, "    sub.f32 f_t0, {}, f_v;", fhex(1.0));
    let _ = writeln!(p, "    mul.f32 f_t0, f_t0, {};", fhex(0.5)); // gy
    let _ = writeln!(p, "    sub.f32 f_t1, {}, f_t0;", fhex(1.0));
    let _ = writeln!(p, "    mul.f32 f_col_r, f_t1, {};", fhex(0.002));
    let _ = writeln!(p, "    mul.f32 f_col_g, f_t1, {};", fhex(0.003));
    let _ = writeln!(p, "    mul.f32 f_col_b, f_t1, {};", fhex(0.006));
    let _ = writeln!(p, "    fma.rn.f32 f_col_r, f_t0, {}, f_col_r;", fhex(0.010));
    let _ = writeln!(p, "    fma.rn.f32 f_col_g, f_t0, {}, f_col_g;", fhex(0.006));
    let _ = writeln!(p, "    fma.rn.f32 f_col_b, f_t0, {}, f_col_b;", fhex(0.004));
    let _ = writeln!(p, "    mul.f32 f_t2, f_u, f_u;");
    let _ = writeln!(p, "    mul.f32 f_t3, f_v, f_v;");
    let _ = writeln!(p, "    mul.f32 f_t2, f_t2, {};", fhex(0.75));
    let _ = writeln!(p, "    fma.rn.f32 f_t2, f_t3, {}, f_t2;", fhex(1.05));
    let _ = writeln!(p, "    mul.f32 f_t2, f_t2, {};", fhex(0.9));
    let _ = writeln!(p, "    sub.f32 f_t2, {}, f_t2;", fhex(1.0));
    let _ = writeln!(p, "    max.f32 f_t2, f_t2, {};", fhex(0.0));
    let _ = writeln!(p, "    mul.f32 f_t3, f_t2, f_t2;");
    let _ = writeln!(p, "    mul.f32 f_t2, f_t2, f_t3;"); // glow = t^3
    let _ = writeln!(p, "    fma.rn.f32 f_col_r, f_t2, {}, f_col_r;", fhex(0.07));
    let _ = writeln!(p, "    fma.rn.f32 f_col_g, f_t2, {}, f_col_g;", fhex(0.030));
    let _ = writeln!(p, "    fma.rn.f32 f_col_b, f_t2, {}, f_col_b;", fhex(0.006));
    let _ = writeln!(p, "    mov.f32 f_best_t, {};", fhex(f32::MAX));

    // Floor / table plane.
    let _ = writeln!(p, "    setp.ge.f32 p_tmp, f_dy, {};", fhex(-1e-5));
    let _ = writeln!(p, "    @p_tmp bra FLOOR_END;");
    let _ = writeln!(p, "    sub.f32 f_t0, f_floor_y, f_oy;");
    let _ = writeln!(p, "    div.rn.f32 f_t0, f_t0, f_dy;");
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_t0, {};", fhex(1e-4));
    let _ = writeln!(p, "    @p_tmp bra FLOOR_END;");
    let _ = writeln!(p, "    fma.rn.f32 f_t1, f_dx, f_t0, f_ox;");
    let _ = writeln!(p, "    fma.rn.f32 f_t2, f_dz, f_t0, f_oz;");
    let _ = writeln!(p, "    mov.f32 f_col_r, {};", fhex(0.018));
    let _ = writeln!(p, "    mov.f32 f_col_g, {};", fhex(0.014));
    let _ = writeln!(p, "    mov.f32 f_col_b, {};", fhex(0.011));
    let _ = writeln!(p, "    mul.f32 f_t3, f_t1, f_t1;");
    let _ = writeln!(p, "    fma.rn.f32 f_t3, f_t2, f_t2, f_t3;");
    let _ = writeln!(p, "    div.rn.f32 f_t3, f_t3, {};", fhex(0.26));
    let _ = writeln!(p, "    sub.f32 f_t3, {}, f_t3;", fhex(1.0));
    let _ = writeln!(p, "    max.f32 f_t3, f_t3, {};", fhex(0.0));
    let _ = writeln!(p, "    mul.f32 f_t3, f_t3, f_t3;");
    let _ = writeln!(p, "    fma.rn.f32 f_col_r, f_t3, {}, f_col_r;", fhex(0.28));
    let _ = writeln!(p, "    fma.rn.f32 f_col_g, f_t3, {}, f_col_g;", fhex(0.13));
    let _ = writeln!(p, "    fma.rn.f32 f_col_b, f_t3, {}, f_col_b;", fhex(0.028));
    let _ = writeln!(p, "    mov.f32 f_best_t, f_t0;");
    let _ = writeln!(p, "FLOOR_END:");

    // Liquid cylinder interval.
    let _ = writeln!(p, "    mov.f32 f_liq_t0, {};", fhex(0.0));
    let _ = writeln!(p, "    mov.f32 f_liq_t1, {};", fhex(0.0));
    let _ = writeln!(p, "    setp.eq.u32 p_tmp, r_kind, r_kind;"); // placeholder false? we use r_kind=0 below; use dedicated reg r_k=0
    let _ = writeln!(p, "    mov.u32 r_k, 0;"); // liq valid flag
    let _ = writeln!(p, "    mul.f32 f_t0, f_dx, f_dx;");
    let _ = writeln!(p, "    fma.rn.f32 f_t0, f_dz, f_dz, f_t0;"); // a
    let _ = writeln!(p, "    setp.le.f32 p_tmp, f_t0, {};", fhex(1e-9));
    let _ = writeln!(p, "    @p_tmp bra LIQ_END;");
    let _ = writeln!(p, "    mul.f32 f_t1, f_ox, f_dx;");
    let _ = writeln!(p, "    fma.rn.f32 f_t1, f_oz, f_dz, f_t1;"); // b
    let _ = writeln!(p, "    mul.f32 f_t2, f_ox, f_ox;");
    let _ = writeln!(p, "    fma.rn.f32 f_t2, f_oz, f_oz, f_t2;");
    let _ = writeln!(p, "    mul.f32 f_t3, f_liq_r, f_liq_r;");
    let _ = writeln!(p, "    sub.f32 f_t2, f_t2, f_t3;"); // c
    let _ = writeln!(p, "    mul.f32 f_t3, f_t1, f_t1;");
    let _ = writeln!(p, "    mul.f32 f_t4, f_t0, f_t2;");
    let _ = writeln!(p, "    sub.f32 f_t3, f_t3, f_t4;"); // disc
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_t3, {};", fhex(0.0));
    let _ = writeln!(p, "    @p_tmp bra LIQ_END;");
    let _ = writeln!(p, "    abs.f32 f_t4, f_dy;");
    let _ = writeln!(p, "    setp.le.f32 p_tmp, f_t4, {};", fhex(1e-7));
    let _ = writeln!(p, "    @p_tmp bra LIQ_END;");
    let _ = writeln!(p, "    sqrt.rn.f32 f_t4, f_t3;"); // sq
    let _ = writeln!(p, "    neg.f32 f_t5, f_t1;");
    let _ = writeln!(p, "    sub.f32 f_t6, f_t5, f_t4;");
    let _ = writeln!(p, "    div.rn.f32 f_t6, f_t6, f_t0;"); // ta
    let _ = writeln!(p, "    add.f32 f_t7, f_t5, f_t4;");
    let _ = writeln!(p, "    div.rn.f32 f_t7, f_t7, f_t0;"); // tb
    let _ = writeln!(p, "    sub.f32 f_t8, f_liq_bot, f_oy;");
    let _ = writeln!(p, "    div.rn.f32 f_t8, f_t8, f_dy;");
    let _ = writeln!(p, "    sub.f32 f_t9, f_liq_top, f_oy;");
    let _ = writeln!(p, "    div.rn.f32 f_t9, f_t9, f_dy;");
    let _ = writeln!(p, "    min.f32 f_t10, f_t8, f_t9;"); // lo
    let _ = writeln!(p, "    max.f32 f_t11, f_t8, f_t9;"); // hi
    let _ = writeln!(p, "    max.f32 f_t6, f_t6, f_t10;");
    let _ = writeln!(p, "    min.f32 f_t7, f_t7, f_t11;");
    let _ = writeln!(p, "    max.f32 f_t6, f_t6, {};", fhex(0.0));
    let _ = writeln!(p, "    setp.le.f32 p_tmp, f_t7, f_t6;");
    let _ = writeln!(p, "    @p_tmp bra LIQ_END;");
    let _ = writeln!(p, "    setp.le.f32 p_tmp, f_t7, {};", fhex(1e-4));
    let _ = writeln!(p, "    @p_tmp bra LIQ_END;");
    let _ = writeln!(p, "    mov.f32 f_liq_t0, f_t6;");
    let _ = writeln!(p, "    mov.f32 f_liq_t1, f_t7;");
    let _ = writeln!(p, "    mov.u32 r_k, 1;");
    let _ = writeln!(p, "LIQ_END:");

    // Foam slab (cream cylinder between liquid_top and foam_top) + top disk.
    let _ = writeln!(p, "    mov.f32 f_foam_t, {};", fhex(f32::MAX));
    let _ = writeln!(p, "    mov.f32 f_fnx, {};", fhex(0.0));
    let _ = writeln!(p, "    mov.f32 f_fny, {};", fhex(1.0));
    let _ = writeln!(p, "    mov.f32 f_fnz, {};", fhex(0.0));
    // Top disk.
    let _ = writeln!(p, "    setp.ge.f32 p_tmp, f_dy, {};", fhex(-1e-6));
    let _ = writeln!(p, "    @p_tmp bra FOAM_TOP_SKIP;");
    let _ = writeln!(p, "    sub.f32 f_t0, f_foam_top, f_oy;");
    let _ = writeln!(p, "    div.rn.f32 f_t0, f_t0, f_dy;");
    let _ = writeln!(p, "    setp.le.f32 p_tmp, f_t0, {};", fhex(1e-4));
    let _ = writeln!(p, "    @p_tmp bra FOAM_TOP_SKIP;");
    let _ = writeln!(p, "    fma.rn.f32 f_t1, f_dx, f_t0, f_ox;");
    let _ = writeln!(p, "    fma.rn.f32 f_t2, f_dz, f_t0, f_oz;");
    let _ = writeln!(p, "    mul.f32 f_t3, f_t1, f_t1;");
    let _ = writeln!(p, "    fma.rn.f32 f_t3, f_t2, f_t2, f_t3;");
    let _ = writeln!(p, "    mul.f32 f_t4, f_foam_r, f_foam_r;");
    let _ = writeln!(p, "    setp.gt.f32 p_tmp, f_t3, f_t4;");
    let _ = writeln!(p, "    @p_tmp bra FOAM_TOP_SKIP;");
    let _ = writeln!(p, "    mov.f32 f_foam_t, f_t0;");
    let _ = writeln!(p, "FOAM_TOP_SKIP:");
    // Side of the foam slab.
    let _ = writeln!(p, "    mul.f32 f_t0, f_dx, f_dx;");
    let _ = writeln!(p, "    fma.rn.f32 f_t0, f_dz, f_dz, f_t0;");
    let _ = writeln!(p, "    setp.le.f32 p_tmp, f_t0, {};", fhex(1e-9));
    let _ = writeln!(p, "    @p_tmp bra FOAM_SIDE_SKIP;");
    let _ = writeln!(p, "    mul.f32 f_t1, f_ox, f_dx;");
    let _ = writeln!(p, "    fma.rn.f32 f_t1, f_oz, f_dz, f_t1;");
    let _ = writeln!(p, "    mul.f32 f_t2, f_ox, f_ox;");
    let _ = writeln!(p, "    fma.rn.f32 f_t2, f_oz, f_oz, f_t2;");
    let _ = writeln!(p, "    mul.f32 f_t3, f_foam_r, f_foam_r;");
    let _ = writeln!(p, "    sub.f32 f_t2, f_t2, f_t3;");
    let _ = writeln!(p, "    mul.f32 f_t3, f_t1, f_t1;");
    let _ = writeln!(p, "    mul.f32 f_t4, f_t0, f_t2;");
    let _ = writeln!(p, "    sub.f32 f_t3, f_t3, f_t4;");
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_t3, {};", fhex(0.0));
    let _ = writeln!(p, "    @p_tmp bra FOAM_SIDE_SKIP;");
    let _ = writeln!(p, "    sqrt.rn.f32 f_t4, f_t3;");
    let _ = writeln!(p, "    neg.f32 f_t5, f_t1;");
    let _ = writeln!(p, "    sub.f32 f_t6, f_t5, f_t4;");
    let _ = writeln!(p, "    div.rn.f32 f_t6, f_t6, f_t0;");
    let _ = writeln!(p, "    setp.le.f32 p_tmp, f_t6, {};", fhex(1e-4));
    let _ = writeln!(p, "    @p_tmp bra FOAM_SIDE_TB;");
    let _ = writeln!(p, "    fma.rn.f32 f_t7, f_dy, f_t6, f_oy;");
    let _ = writeln!(p, "    sub.f32 f_t8, f_t7, f_liq_top;");
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_t8, {};", fhex(-0.04));
    let _ = writeln!(p, "    @p_tmp bra FOAM_SIDE_TB;");
    let _ = writeln!(p, "    setp.gt.f32 p_tmp, f_t7, f_foam_top;");
    let _ = writeln!(p, "    @p_tmp bra FOAM_SIDE_TB;");
    let _ = writeln!(p, "    setp.ge.f32 p_tmp, f_t6, f_foam_t;");
    let _ = writeln!(p, "    @p_tmp bra FOAM_SIDE_SKIP;");
    let _ = writeln!(p, "    mov.f32 f_foam_t, f_t6;");
    let _ = writeln!(p, "    fma.rn.f32 f_t8, f_dx, f_t6, f_ox;");
    let _ = writeln!(p, "    fma.rn.f32 f_t9, f_dz, f_t6, f_oz;");
    let _ = writeln!(p, "    rcp.rn.f32 f_t10, f_foam_r;");
    let _ = writeln!(p, "    mul.f32 f_fnx, f_t8, f_t10;");
    let _ = writeln!(p, "    mov.f32 f_fny, {};", fhex(0.0));
    let _ = writeln!(p, "    mul.f32 f_fnz, f_t9, f_t10;");
    let _ = writeln!(p, "    bra FOAM_SIDE_SKIP;");
    let _ = writeln!(p, "FOAM_SIDE_TB:");
    let _ = writeln!(p, "    add.f32 f_t6, f_t5, f_t4;");
    let _ = writeln!(p, "    div.rn.f32 f_t6, f_t6, f_t0;");
    let _ = writeln!(p, "    setp.le.f32 p_tmp, f_t6, {};", fhex(1e-4));
    let _ = writeln!(p, "    @p_tmp bra FOAM_SIDE_SKIP;");
    let _ = writeln!(p, "    fma.rn.f32 f_t7, f_dy, f_t6, f_oy;");
    let _ = writeln!(p, "    sub.f32 f_t8, f_t7, f_liq_top;");
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_t8, {};", fhex(-0.04));
    let _ = writeln!(p, "    @p_tmp bra FOAM_SIDE_SKIP;");
    let _ = writeln!(p, "    setp.gt.f32 p_tmp, f_t7, f_foam_top;");
    let _ = writeln!(p, "    @p_tmp bra FOAM_SIDE_SKIP;");
    let _ = writeln!(p, "    setp.ge.f32 p_tmp, f_t6, f_foam_t;");
    let _ = writeln!(p, "    @p_tmp bra FOAM_SIDE_SKIP;");
    let _ = writeln!(p, "    mov.f32 f_foam_t, f_t6;");
    let _ = writeln!(p, "    fma.rn.f32 f_t8, f_dx, f_t6, f_ox;");
    let _ = writeln!(p, "    fma.rn.f32 f_t9, f_dz, f_t6, f_oz;");
    let _ = writeln!(p, "    rcp.rn.f32 f_t10, f_foam_r;");
    let _ = writeln!(p, "    mul.f32 f_fnx, f_t8, f_t10;");
    let _ = writeln!(p, "    mov.f32 f_fny, {};", fhex(0.0));
    let _ = writeln!(p, "    mul.f32 f_fnz, f_t9, f_t10;");
    let _ = writeln!(p, "FOAM_SIDE_SKIP:");

    // Sphere loop (bubbles + foam), CGA coefficients -> analytic intersection.
    let _ = writeln!(p, "    cvt.rzi.u32.f32 r_n, f_count;");
    let _ = writeln!(p, "    mov.u32 r_i, 0;");
    let _ = writeln!(p, "    mov.f32 f_sph_t, {};", fhex(f32::MAX));
    let _ = writeln!(p, "    mov.u32 r_kind, 0;");
    let _ = writeln!(p, "    mov.f32 f_sph_r, {};", fhex(0.0));
    let _ = writeln!(p, "    mov.f32 f_sph_g, {};", fhex(0.0));
    let _ = writeln!(p, "    mov.f32 f_sph_b, {};", fhex(0.0));
    let _ = writeln!(p, "    mov.f32 f_nx, {};", fhex(0.0));
    let _ = writeln!(p, "    mov.f32 f_ny, {};", fhex(0.0));
    let _ = writeln!(p, "    mov.f32 f_nz, {};", fhex(0.0));
    let _ = writeln!(p, "SPH_LOOP:");
    let _ = writeln!(p, "    setp.ge.u32 p_tmp, r_i, r_n;");
    let _ = writeln!(p, "    @p_tmp bra SPH_END;");
    let _ = writeln!(p, "    mul.wide.u32 rd_a, r_i, 64;");
    let _ = writeln!(p, "    add.u64 rd_b, rd_sph, rd_a;");
    let _ = writeln!(p, "    ld.global.f32 f_e1, [rd_b+0];");
    let _ = writeln!(p, "    ld.global.f32 f_e2, [rd_b+4];");
    let _ = writeln!(p, "    ld.global.f32 f_e3, [rd_b+8];");
    let _ = writeln!(p, "    ld.global.f32 f_e4, [rd_b+12];");
    let _ = writeln!(p, "    ld.global.f32 f_e5, [rd_b+16];");
    let _ = writeln!(p, "    sub.f32 f_alpha, f_e4, f_e5;");
    let _ = writeln!(p, "    abs.f32 f_t0, f_alpha;");
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_t0, {};", fhex(1e-6));
    let _ = writeln!(p, "    @p_tmp bra SPH_NEXT;");
    let _ = writeln!(p, "    neg.f32 f_inv, f_alpha;");
    let _ = writeln!(p, "    rcp.rn.f32 f_inv, f_inv;");
    let _ = writeln!(p, "    mul.f32 f_cx, f_e1, f_inv;");
    let _ = writeln!(p, "    mul.f32 f_cy, f_e2, f_inv;");
    let _ = writeln!(p, "    mul.f32 f_cz, f_e3, f_inv;");
    let _ = writeln!(p, "    mul.f32 f_rad, f_e1, f_e1;");
    let _ = writeln!(p, "    fma.rn.f32 f_rad, f_e2, f_e2, f_rad;");
    let _ = writeln!(p, "    fma.rn.f32 f_rad, f_e3, f_e3, f_rad;");
    let _ = writeln!(p, "    fma.rn.f32 f_rad, f_e4, f_e4, f_rad;");
    let _ = writeln!(p, "    mul.f32 f_t0, f_e5, f_e5;");
    let _ = writeln!(p, "    sub.f32 f_rad, f_rad, f_t0;");
    let _ = writeln!(p, "    mul.f32 f_t0, f_inv, f_inv;");
    let _ = writeln!(p, "    mul.f32 f_rad, f_rad, f_t0;"); // r^2
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_rad, {};", fhex(0.0));
    let _ = writeln!(p, "    @p_tmp bra SPH_NEXT;");
    let _ = writeln!(p, "    sqrt.rn.f32 f_rad, f_rad;"); // radius
    let _ = writeln!(p, "    sub.f32 f_t0, f_ox, f_cx;");
    let _ = writeln!(p, "    sub.f32 f_t1, f_oy, f_cy;");
    let _ = writeln!(p, "    sub.f32 f_t2, f_oz, f_cz;");
    let _ = writeln!(p, "    mul.f32 f_t3, f_t0, f_dx;");
    let _ = writeln!(p, "    fma.rn.f32 f_t3, f_t1, f_dy, f_t3;");
    let _ = writeln!(p, "    fma.rn.f32 f_t3, f_t2, f_dz, f_t3;"); // b
    let _ = writeln!(p, "    mul.f32 f_t4, f_t0, f_t0;");
    let _ = writeln!(p, "    fma.rn.f32 f_t4, f_t1, f_t1, f_t4;");
    let _ = writeln!(p, "    fma.rn.f32 f_t4, f_t2, f_t2, f_t4;");
    let _ = writeln!(p, "    mul.f32 f_t5, f_rad, f_rad;");
    let _ = writeln!(p, "    sub.f32 f_t4, f_t4, f_t5;"); // cterm
    let _ = writeln!(p, "    mul.f32 f_t5, f_t3, f_t3;");
    let _ = writeln!(p, "    sub.f32 f_t5, f_t5, f_t4;"); // disc
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_t5, {};", fhex(0.0));
    let _ = writeln!(p, "    @p_tmp bra SPH_NEXT;");
    let _ = writeln!(p, "    sqrt.rn.f32 f_t5, f_t5;");
    let _ = writeln!(p, "    neg.f32 f_t6, f_t3;");
    let _ = writeln!(p, "    sub.f32 f_t7, f_t6, f_t5;");
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_t7, {};", fhex(1e-4));
    let _ = writeln!(p, "    @p_tmp bra SPH_FAR;");
    let _ = writeln!(p, "    bra SPH_HAVE_T;");
    let _ = writeln!(p, "SPH_FAR:");
    let _ = writeln!(p, "    add.f32 f_t7, f_t6, f_t5;");
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_t7, {};", fhex(1e-4));
    let _ = writeln!(p, "    @p_tmp bra SPH_NEXT;");
    let _ = writeln!(p, "SPH_HAVE_T:");
    let _ = writeln!(p, "    setp.ge.f32 p_tmp, f_t7, f_sph_t;");
    let _ = writeln!(p, "    @p_tmp bra SPH_NEXT;");
    let _ = writeln!(p, "    mov.f32 f_sph_t, f_t7;");
    let _ = writeln!(p, "    ld.global.f32 f_sph_r, [rd_b+20];");
    let _ = writeln!(p, "    ld.global.f32 f_sph_g, [rd_b+24];");
    let _ = writeln!(p, "    ld.global.f32 f_sph_b, [rd_b+28];");
    let _ = writeln!(p, "    ld.global.f32 f_kind, [rd_b+32];");
    let _ = writeln!(p, "    cvt.rzi.u32.f32 r_kind, f_kind;");
    let _ = writeln!(p, "    add.u32 r_kind, r_kind, 1;"); // 1 = bubble, 2 = foam
    let _ = writeln!(p, "    fma.rn.f32 f_t0, f_dx, f_t7, f_ox;");
    let _ = writeln!(p, "    fma.rn.f32 f_t1, f_dy, f_t7, f_oy;");
    let _ = writeln!(p, "    fma.rn.f32 f_t2, f_dz, f_t7, f_oz;");
    let _ = writeln!(p, "    sub.f32 f_t0, f_t0, f_cx;");
    let _ = writeln!(p, "    sub.f32 f_t1, f_t1, f_cy;");
    let _ = writeln!(p, "    sub.f32 f_t2, f_t2, f_cz;");
    let _ = writeln!(p, "    rcp.rn.f32 f_t3, f_rad;");
    let _ = writeln!(p, "    mul.f32 f_nx, f_t0, f_t3;");
    let _ = writeln!(p, "    mul.f32 f_ny, f_t1, f_t3;");
    let _ = writeln!(p, "    mul.f32 f_nz, f_t2, f_t3;");
    let _ = writeln!(p, "SPH_NEXT:");
    let _ = writeln!(p, "    add.u32 r_i, r_i, 1;");
    let _ = writeln!(p, "    bra SPH_LOOP;");
    let _ = writeln!(p, "SPH_END:");

    // Opaque base: nearest of foam slab / sphere, otherwise background/floor.
    let _ = writeln!(p, "    setp.eq.u32 p_tmp, r_kind, 0;");
    let _ = writeln!(p, "    @p_tmp bra MAYBE_FOAM;");
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_foam_t, f_sph_t;");
    let _ = writeln!(p, "    @p_tmp bra MAYBE_FOAM;");
    let _ = writeln!(p, "    bra HAVE_SPHERE;");
    let _ = writeln!(p, "MAYBE_FOAM:");
    let _ = writeln!(p, "    setp.ge.f32 p_tmp, f_foam_t, {};", fhex(1e30));
    let _ = writeln!(p, "    @p_tmp bra NO_SPHERE;");
    let _ = writeln!(p, "    bra SHADE_FOAM_SLAB;");
    let _ = writeln!(p, "HAVE_SPHERE:");
    let _ = writeln!(p, "    neg.f32 f_view_x, f_dx;");
    let _ = writeln!(p, "    neg.f32 f_view_y, f_dy;");
    let _ = writeln!(p, "    neg.f32 f_view_z, f_dz;");
    let _ = writeln!(p, "    mul.f32 f_t0, f_nx, f_l1x;");
    let _ = writeln!(p, "    fma.rn.f32 f_t0, f_ny, f_l1y, f_t0;");
    let _ = writeln!(p, "    fma.rn.f32 f_t0, f_nz, f_l1z, f_t0;");
    let _ = writeln!(p, "    max.f32 f_t0, f_t0, {};", fhex(0.0)); // nl1
    let _ = writeln!(p, "    mul.f32 f_t1, f_nx, f_l2x;");
    let _ = writeln!(p, "    fma.rn.f32 f_t1, f_ny, f_l2y, f_t1;");
    let _ = writeln!(p, "    fma.rn.f32 f_t1, f_nz, f_l2z, f_t1;");
    let _ = writeln!(p, "    max.f32 f_t1, f_t1, {};", fhex(0.0)); // nl2
    let _ = writeln!(p, "    mul.f32 f_t2, f_nx, f_view_x;");
    let _ = writeln!(p, "    fma.rn.f32 f_t2, f_ny, f_view_y, f_t2;");
    let _ = writeln!(p, "    fma.rn.f32 f_t2, f_nz, f_view_z, f_t2;");
    let _ = writeln!(p, "    abs.f32 f_t2, f_t2;");
    let _ = writeln!(p, "    sub.f32 f_t2, {}, f_t2;", fhex(1.0));
    let _ = writeln!(p, "    max.f32 f_t2, f_t2, {};", fhex(0.0));
    let _ = writeln!(p, "    mul.f32 f_t2, f_t2, f_t2;"); // rim
                                                          // half vectors with both lights
    let _ = writeln!(p, "    add.f32 f_t3, f_l1x, f_view_x;");
    let _ = writeln!(p, "    add.f32 f_t4, f_l1y, f_view_y;");
    let _ = writeln!(p, "    add.f32 f_t5, f_l1z, f_view_z;");
    let _ = writeln!(p, "    mul.f32 f_t6, f_t3, f_t3;");
    let _ = writeln!(p, "    fma.rn.f32 f_t6, f_t4, f_t4, f_t6;");
    let _ = writeln!(p, "    fma.rn.f32 f_t6, f_t5, f_t5, f_t6;");
    let _ = writeln!(p, "    sqrt.rn.f32 f_t6, f_t6;");
    let _ = writeln!(p, "    rcp.rn.f32 f_t6, f_t6;");
    let _ = writeln!(p, "    mul.f32 f_t3, f_t3, f_t6;");
    let _ = writeln!(p, "    mul.f32 f_t4, f_t4, f_t6;");
    let _ = writeln!(p, "    mul.f32 f_t5, f_t5, f_t6;");
    let _ = writeln!(p, "    mul.f32 f_spec1, f_nx, f_t3;");
    let _ = writeln!(p, "    fma.rn.f32 f_spec1, f_ny, f_t4, f_spec1;");
    let _ = writeln!(p, "    fma.rn.f32 f_spec1, f_nz, f_t5, f_spec1;");
    let _ = writeln!(p, "    max.f32 f_spec1, f_spec1, {};", fhex(1e-6));
    let _ = writeln!(p, "    lg2.approx.f32 f_spec1, f_spec1;");
    let _ = writeln!(p, "    mul.f32 f_spec1, f_spec1, {};", fhex(90.0));
    let _ = writeln!(p, "    ex2.approx.f32 f_spec1, f_spec1;");
    let _ = writeln!(p, "    add.f32 f_t3, f_l2x, f_view_x;");
    let _ = writeln!(p, "    add.f32 f_t4, f_l2y, f_view_y;");
    let _ = writeln!(p, "    add.f32 f_t5, f_l2z, f_view_z;");
    let _ = writeln!(p, "    mul.f32 f_t6, f_t3, f_t3;");
    let _ = writeln!(p, "    fma.rn.f32 f_t6, f_t4, f_t4, f_t6;");
    let _ = writeln!(p, "    fma.rn.f32 f_t6, f_t5, f_t5, f_t6;");
    let _ = writeln!(p, "    sqrt.rn.f32 f_t6, f_t6;");
    let _ = writeln!(p, "    rcp.rn.f32 f_t6, f_t6;");
    let _ = writeln!(p, "    mul.f32 f_t3, f_t3, f_t6;");
    let _ = writeln!(p, "    mul.f32 f_t4, f_t4, f_t6;");
    let _ = writeln!(p, "    mul.f32 f_t5, f_t5, f_t6;");
    let _ = writeln!(p, "    mul.f32 f_spec2, f_nx, f_t3;");
    let _ = writeln!(p, "    fma.rn.f32 f_spec2, f_ny, f_t4, f_spec2;");
    let _ = writeln!(p, "    fma.rn.f32 f_spec2, f_nz, f_t5, f_spec2;");
    let _ = writeln!(p, "    max.f32 f_spec2, f_spec2, {};", fhex(1e-6));
    let _ = writeln!(p, "    lg2.approx.f32 f_spec2, f_spec2;");
    let _ = writeln!(p, "    mul.f32 f_spec2, f_spec2, {};", fhex(70.0));
    let _ = writeln!(p, "    ex2.approx.f32 f_spec2, f_spec2;");
    let _ = writeln!(p, "    setp.eq.u32 p_tmp, r_kind, 2;");
    let _ = writeln!(p, "    @p_tmp bra SHADE_FOAM;");
    // Bubble shading.
    let _ = writeln!(p, "    mul.f32 f_light, f_t0, {};", fhex(0.62));
    let _ = writeln!(p, "    fma.rn.f32 f_light, f_t1, {}, f_light;", fhex(0.26));
    let _ = writeln!(p, "    add.f32 f_light, f_light, {};", fhex(0.34));
    let _ = writeln!(p, "    mul.f32 f_col_r, f_sph_r, f_light;");
    let _ = writeln!(p, "    mul.f32 f_col_g, f_sph_g, f_light;");
    let _ = writeln!(p, "    mul.f32 f_col_b, f_sph_b, f_light;");
    let _ = writeln!(p, "    fma.rn.f32 f_col_r, f_t2, {}, f_col_r;", fhex(0.90));
    let _ = writeln!(p, "    fma.rn.f32 f_col_g, f_t2, {}, f_col_g;", fhex(0.85));
    let _ = writeln!(p, "    fma.rn.f32 f_col_b, f_t2, {}, f_col_b;", fhex(0.68));
    let _ = writeln!(
        p,
        "    fma.rn.f32 f_col_r, f_spec1, {}, f_col_r;",
        fhex(0.80)
    );
    let _ = writeln!(
        p,
        "    fma.rn.f32 f_col_g, f_spec1, {}, f_col_g;",
        fhex(0.78)
    );
    let _ = writeln!(
        p,
        "    fma.rn.f32 f_col_b, f_spec1, {}, f_col_b;",
        fhex(0.70)
    );
    let _ = writeln!(p, "    bra SPH_SHADED;");
    let _ = writeln!(p, "SHADE_FOAM:");
    let _ = writeln!(p, "    mul.f32 f_light, f_t0, {};", fhex(0.88));
    let _ = writeln!(p, "    fma.rn.f32 f_light, f_t1, {}, f_light;", fhex(0.22));
    let _ = writeln!(p, "    add.f32 f_light, f_light, {};", fhex(0.55));
    let _ = writeln!(p, "    mul.f32 f_col_r, f_sph_r, f_light;");
    let _ = writeln!(p, "    mul.f32 f_col_g, f_sph_g, f_light;");
    let _ = writeln!(p, "    mul.f32 f_col_b, f_sph_b, f_light;");
    let _ = writeln!(
        p,
        "    fma.rn.f32 f_col_r, f_spec1, {}, f_col_r;",
        fhex(0.22)
    );
    let _ = writeln!(
        p,
        "    fma.rn.f32 f_col_g, f_spec1, {}, f_col_g;",
        fhex(0.20)
    );
    let _ = writeln!(
        p,
        "    fma.rn.f32 f_col_b, f_spec1, {}, f_col_b;",
        fhex(0.16)
    );
    let _ = writeln!(p, "SPH_SHADED:");
    // Beer attenuation in front of a sphere inside the liquid.
    let _ = writeln!(p, "    setp.eq.u32 p_tmp, r_k, 0;");
    let _ = writeln!(p, "    @p_tmp bra AFTER_SPHERE_TINT;");
    let _ = writeln!(p, "    setp.le.f32 p_tmp, f_sph_t, f_liq_t0;");
    let _ = writeln!(p, "    @p_tmp bra AFTER_SPHERE_TINT;");
    let _ = writeln!(p, "    min.f32 f_t0, f_sph_t, f_liq_t1;");
    let _ = writeln!(p, "    sub.f32 f_len, f_t0, f_liq_t0;");
    let _ = writeln!(p, "    max.f32 f_len, f_len, {};", fhex(0.0));
    let _ = writeln!(
        p,
        "    mul.f32 f_t0, f_len, {};",
        fhex(1.15 * std::f32::consts::LOG2_E)
    );
    let _ = writeln!(p, "    neg.f32 f_t0, f_t0;");
    let _ = writeln!(p, "    ex2.approx.f32 f_trans_r, f_t0;");
    let _ = writeln!(
        p,
        "    mul.f32 f_t0, f_len, {};",
        fhex(2.4 * std::f32::consts::LOG2_E)
    );
    let _ = writeln!(p, "    neg.f32 f_t0, f_t0;");
    let _ = writeln!(p, "    ex2.approx.f32 f_trans_g, f_t0;");
    let _ = writeln!(
        p,
        "    mul.f32 f_t0, f_len, {};",
        fhex(7.5 * std::f32::consts::LOG2_E)
    );
    let _ = writeln!(p, "    neg.f32 f_t0, f_t0;");
    let _ = writeln!(p, "    ex2.approx.f32 f_trans_b, f_t0;");
    let _ = writeln!(p, "    sub.f32 f_t1, {}, f_trans_r;", fhex(1.0));
    let _ = writeln!(p, "    sub.f32 f_t2, {}, f_trans_g;", fhex(1.0));
    let _ = writeln!(p, "    sub.f32 f_t3, {}, f_trans_b;", fhex(1.0));
    let _ = writeln!(p, "    mul.f32 f_col_r, f_col_r, f_trans_r;");
    let _ = writeln!(p, "    fma.rn.f32 f_col_r, f_t1, {}, f_col_r;", fhex(0.72));
    let _ = writeln!(p, "    mul.f32 f_col_g, f_col_g, f_trans_g;");
    let _ = writeln!(p, "    fma.rn.f32 f_col_g, f_t2, {}, f_col_g;", fhex(0.34));
    let _ = writeln!(p, "    mul.f32 f_col_b, f_col_b, f_trans_b;");
    let _ = writeln!(p, "    fma.rn.f32 f_col_b, f_t3, {}, f_col_b;", fhex(0.04));
    let _ = writeln!(p, "AFTER_SPHERE_TINT:");
    let _ = writeln!(p, "    bra COMPOSITE_DONE;");

    // No sphere: background/floor, then liquid volume tint.
    let _ = writeln!(p, "NO_SPHERE:");
    let _ = writeln!(p, "    setp.eq.u32 p_tmp, r_k, 0;");
    let _ = writeln!(p, "    @p_tmp bra COMPOSITE_DONE;");
    let _ = writeln!(p, "    sub.f32 f_len, f_liq_t1, f_liq_t0;");
    let _ = writeln!(
        p,
        "    mul.f32 f_t0, f_len, {};",
        fhex(1.15 * std::f32::consts::LOG2_E)
    );
    let _ = writeln!(p, "    neg.f32 f_t0, f_t0;");
    let _ = writeln!(p, "    ex2.approx.f32 f_trans_r, f_t0;");
    let _ = writeln!(
        p,
        "    mul.f32 f_t0, f_len, {};",
        fhex(2.4 * std::f32::consts::LOG2_E)
    );
    let _ = writeln!(p, "    neg.f32 f_t0, f_t0;");
    let _ = writeln!(p, "    ex2.approx.f32 f_trans_g, f_t0;");
    let _ = writeln!(
        p,
        "    mul.f32 f_t0, f_len, {};",
        fhex(7.5 * std::f32::consts::LOG2_E)
    );
    let _ = writeln!(p, "    neg.f32 f_t0, f_t0;");
    let _ = writeln!(p, "    ex2.approx.f32 f_trans_b, f_t0;");
    let _ = writeln!(p, "    sub.f32 f_t1, {}, f_trans_r;", fhex(1.0));
    let _ = writeln!(p, "    sub.f32 f_t2, {}, f_trans_g;", fhex(1.0));
    let _ = writeln!(p, "    sub.f32 f_t3, {}, f_trans_b;", fhex(1.0));
    let _ = writeln!(p, "    mul.f32 f_col_r, f_col_r, f_trans_r;");
    let _ = writeln!(p, "    fma.rn.f32 f_col_r, f_t1, {}, f_col_r;", fhex(1.75));
    let _ = writeln!(p, "    mul.f32 f_col_g, f_col_g, f_trans_g;");
    let _ = writeln!(p, "    fma.rn.f32 f_col_g, f_t2, {}, f_col_g;", fhex(0.30));
    let _ = writeln!(p, "    mul.f32 f_col_b, f_col_b, f_trans_b;");
    let _ = writeln!(p, "    fma.rn.f32 f_col_b, f_t3, {}, f_col_b;", fhex(0.03));
    let _ = writeln!(p, "COMPOSITE_DONE:");
    let _ = writeln!(p, "    bra GLASS_BEGIN;");
    let _ = writeln!(p, "SHADE_FOAM_SLAB:");
    // Creamy foam head shading with speckle texture and golden base.
    let _ = writeln!(p, "    neg.f32 f_view_x, f_dx;");
    let _ = writeln!(p, "    neg.f32 f_view_y, f_dy;");
    let _ = writeln!(p, "    neg.f32 f_view_z, f_dz;");
    let _ = writeln!(p, "    mul.f32 f_t0, f_fnx, f_l1x;");
    let _ = writeln!(p, "    fma.rn.f32 f_t0, f_fny, f_l1y, f_t0;");
    let _ = writeln!(p, "    fma.rn.f32 f_t0, f_fnz, f_l1z, f_t0;");
    let _ = writeln!(p, "    max.f32 f_t0, f_t0, {};", fhex(0.0));
    let _ = writeln!(p, "    mul.f32 f_t1, f_fnx, f_l2x;");
    let _ = writeln!(p, "    fma.rn.f32 f_t1, f_fny, f_l2y, f_t1;");
    let _ = writeln!(p, "    fma.rn.f32 f_t1, f_fnz, f_l2z, f_t1;");
    let _ = writeln!(p, "    max.f32 f_t1, f_t1, {};", fhex(0.0));
    let _ = writeln!(p, "    mul.f32 f_light, f_t0, {};", fhex(0.62));
    let _ = writeln!(p, "    fma.rn.f32 f_light, f_t1, {}, f_light;", fhex(0.22));
    let _ = writeln!(p, "    add.f32 f_light, f_light, {};", fhex(0.48));
    let _ = writeln!(p, "    mul.f32 f_col_r, f_light, {};", fhex(0.99));
    let _ = writeln!(p, "    mul.f32 f_col_g, f_light, {};", fhex(0.96));
    let _ = writeln!(p, "    mul.f32 f_col_b, f_light, {};", fhex(0.87));
    let _ = writeln!(p, "    mul.f32 f_t2, f_fnx, f_view_x;");
    let _ = writeln!(p, "    fma.rn.f32 f_t2, f_fny, f_view_y, f_t2;");
    let _ = writeln!(p, "    fma.rn.f32 f_t2, f_fnz, f_view_z, f_t2;");
    let _ = writeln!(p, "    abs.f32 f_t2, f_t2;");
    let _ = writeln!(p, "    sub.f32 f_t2, {}, f_t2;", fhex(1.0));
    let _ = writeln!(p, "    max.f32 f_t2, f_t2, {};", fhex(0.0));
    let _ = writeln!(p, "    mul.f32 f_t2, f_t2, f_t2;");
    let _ = writeln!(p, "    fma.rn.f32 f_col_r, f_t2, {}, f_col_r;", fhex(0.20));
    let _ = writeln!(p, "    fma.rn.f32 f_col_g, f_t2, {}, f_col_g;", fhex(0.20));
    let _ = writeln!(p, "    fma.rn.f32 f_col_b, f_t2, {}, f_col_b;", fhex(0.18));
    // Hit point for foam speckle (fine bubble foam texture).
    let _ = writeln!(p, "    fma.rn.f32 f_fpx, f_dx, f_foam_t, f_ox;");
    let _ = writeln!(p, "    fma.rn.f32 f_fpy, f_dy, f_foam_t, f_oy;");
    let _ = writeln!(p, "    fma.rn.f32 f_fpz, f_dz, f_foam_t, f_oz;");
    // Irregular hexagonal micro-foam cells (sum of three 120-degree waves):
    // stuck bubbles read as bumpy cream cells instead of a flat slab. The
    // pattern is applied on the upward-facing top surface only; the vertical
    // side of the head stays smooth cream.
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_fny, {};", fhex(0.5));
    let _ = writeln!(p, "    @p_tmp bra FOAM_HEX_SKIP;");
    let _ = writeln!(p, "    mul.f32 f_t3, f_fpx, {};", fhex(9.0));
    let _ = writeln!(p, "    fma.rn.f32 f_t3, f_fpz, {}, f_t3;", fhex(7.0));
    let _ = writeln!(p, "    sin.approx.f32 f_t3, f_t3;");
    let _ = writeln!(
        p,
        "    fma.rn.f32 f_t3, f_t3, {}, {};",
        fhex(0.6),
        fhex(0.0)
    );
    let _ = writeln!(p, "    fma.rn.f32 f_t3, f_fpx, {}, f_t3;", fhex(150.0));
    let _ = writeln!(p, "    mul.f32 f_t4, f_fpx, {};", fhex(5.0));
    let _ = writeln!(p, "    fma.rn.f32 f_t4, f_fpz, {}, f_t4;", fhex(-8.0));
    let _ = writeln!(p, "    sin.approx.f32 f_t4, f_t4;");
    let _ = writeln!(
        p,
        "    fma.rn.f32 f_t4, f_t4, {}, {};",
        fhex(0.6),
        fhex(0.0)
    );
    let _ = writeln!(p, "    fma.rn.f32 f_t4, f_fpz, {}, f_t4;", fhex(150.0));
    let _ = writeln!(p, "    mul.f32 f_t5, f_t3, {};", fhex(0.5));
    let _ = writeln!(p, "    fma.rn.f32 f_t5, f_t4, {}, f_t5;", fhex(0.866));
    let _ = writeln!(p, "    sin.approx.f32 f_t5, f_t5;");
    let _ = writeln!(p, "    mul.f32 f_t6, f_t3, {};", fhex(0.5));
    let _ = writeln!(p, "    neg.f32 f_t6, f_t6;");
    let _ = writeln!(p, "    fma.rn.f32 f_t6, f_t4, {}, f_t6;", fhex(0.866));
    let _ = writeln!(p, "    sin.approx.f32 f_t6, f_t6;");
    let _ = writeln!(p, "    sin.approx.f32 f_t3, f_t3;");
    let _ = writeln!(p, "    add.f32 f_t3, f_t3, f_t5;");
    let _ = writeln!(p, "    add.f32 f_t3, f_t3, f_t6;");
    let _ = writeln!(
        p,
        "    fma.rn.f32 f_t3, f_t3, {}, {};",
        fhex(0.075),
        fhex(0.93)
    );
    let _ = writeln!(p, "    max.f32 f_t3, f_t3, {};", fhex(0.80));
    let _ = writeln!(p, "    min.f32 f_t3, f_t3, {};", fhex(1.03));
    let _ = writeln!(p, "    mul.f32 f_col_r, f_col_r, f_t3;");
    let _ = writeln!(p, "    mul.f32 f_col_g, f_col_g, f_t3;");
    let _ = writeln!(p, "    mul.f32 f_col_b, f_col_b, f_t3;");
    let _ = writeln!(p, "FOAM_HEX_SKIP:");
    // Warm beer glow at the base of the head.
    let _ = writeln!(p, "    sub.f32 f_t5, f_fpy, f_liq_top;");
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_t5, {};", fhex(0.022));
    let _ = writeln!(p, "    @p_tmp bra FOAM_SLAB_GOLDEN;");
    let _ = writeln!(p, "    bra GLASS_BEGIN;");
    let _ = writeln!(p, "FOAM_SLAB_GOLDEN:");
    let _ = writeln!(p, "    mul.f32 f_col_r, f_col_r, {};", fhex(0.84));
    let _ = writeln!(p, "    mul.f32 f_col_g, f_col_g, {};", fhex(0.84));
    let _ = writeln!(p, "    mul.f32 f_col_b, f_col_b, {};", fhex(0.84));
    let _ = writeln!(p, "    add.f32 f_col_r, f_col_r, {};", fhex(0.15));
    let _ = writeln!(p, "    add.f32 f_col_g, f_col_g, {};", fhex(0.09));
    let _ = writeln!(p, "    add.f32 f_col_b, f_col_b, {};", fhex(0.02));
    let _ = writeln!(p, "GLASS_BEGIN:");
    let _ = writeln!(p, "    neg.f32 f_view_x, f_dx;");
    let _ = writeln!(p, "    neg.f32 f_view_y, f_dy;");
    let _ = writeln!(p, "    neg.f32 f_view_z, f_dz;");

    // Glass overlay (outer cylinder + fresnel rim + highlights).
    let _ = writeln!(p, "    mul.f32 f_t0, f_dx, f_dx;");
    let _ = writeln!(p, "    fma.rn.f32 f_t0, f_dz, f_dz, f_t0;"); // a
    let _ = writeln!(p, "    setp.le.f32 p_tmp, f_t0, {};", fhex(1e-9));
    let _ = writeln!(p, "    @p_tmp bra GLASS_END;");
    let _ = writeln!(p, "    mul.f32 f_t1, f_ox, f_dx;");
    let _ = writeln!(p, "    fma.rn.f32 f_t1, f_oz, f_dz, f_t1;"); // b
    let _ = writeln!(p, "    mul.f32 f_t2, f_ox, f_ox;");
    let _ = writeln!(p, "    fma.rn.f32 f_t2, f_oz, f_oz, f_t2;");
    let _ = writeln!(p, "    mul.f32 f_t3, f_glass_r, f_glass_r;");
    let _ = writeln!(p, "    sub.f32 f_t2, f_t2, f_t3;"); // c
    let _ = writeln!(p, "    mul.f32 f_t3, f_t1, f_t1;");
    let _ = writeln!(p, "    mul.f32 f_t4, f_t0, f_t2;");
    let _ = writeln!(p, "    sub.f32 f_t3, f_t3, f_t4;");
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_t3, {};", fhex(0.0));
    let _ = writeln!(p, "    @p_tmp bra GLASS_END;");
    let _ = writeln!(p, "    sqrt.rn.f32 f_t4, f_t3;");
    let _ = writeln!(p, "    neg.f32 f_t5, f_t1;");
    let _ = writeln!(p, "    sub.f32 f_t6, f_t5, f_t4;");
    let _ = writeln!(p, "    div.rn.f32 f_t6, f_t6, f_t0;");
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_t6, {};", fhex(1e-4));
    let _ = writeln!(p, "    @p_tmp bra GLASS_FAR;");
    let _ = writeln!(p, "    bra GLASS_HAVE_T;");
    let _ = writeln!(p, "GLASS_FAR:");
    let _ = writeln!(p, "    add.f32 f_t6, f_t5, f_t4;");
    let _ = writeln!(p, "    div.rn.f32 f_t6, f_t6, f_t0;");
    let _ = writeln!(p, "GLASS_HAVE_T:");
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_t6, {};", fhex(1e-4));
    let _ = writeln!(p, "    @p_tmp bra GLASS_END;");
    let _ = writeln!(p, "    fma.rn.f32 f_t7, f_dy, f_t6, f_oy;"); // py
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_t7, {};", fhex(0.0));
    let _ = writeln!(p, "    @p_tmp bra GLASS_END;");
    let _ = writeln!(p, "    setp.gt.f32 p_tmp, f_t7, f_glass_h;");
    let _ = writeln!(p, "    @p_tmp bra GLASS_END;");
    let _ = writeln!(p, "    fma.rn.f32 f_t8, f_dx, f_t6, f_ox;");
    let _ = writeln!(p, "    fma.rn.f32 f_t9, f_dz, f_t6, f_oz;");
    let _ = writeln!(p, "    rcp.rn.f32 f_t10, f_glass_r;");
    let _ = writeln!(p, "    mul.f32 f_t8, f_t8, f_t10;"); // nx
    let _ = writeln!(p, "    mul.f32 f_t9, f_t9, f_t10;"); // nz
    let _ = writeln!(p, "    mul.f32 f_t10, f_t8, f_dx;");
    let _ = writeln!(p, "    fma.rn.f32 f_t10, f_t9, f_dz, f_t10;");
    let _ = writeln!(p, "    abs.f32 f_t10, f_t10;");
    let _ = writeln!(p, "    sub.f32 f_t10, {}, f_t10;", fhex(1.0));
    let _ = writeln!(p, "    max.f32 f_t10, f_t10, {};", fhex(0.0));
    let _ = writeln!(p, "    mul.f32 f_t11, f_t10, f_t10;");
    let _ = writeln!(p, "    mul.f32 f_t12, f_t11, f_t10;"); // fres3
    let _ = writeln!(p, "    mul.f32 f_t13, f_t11, {};", fhex(0.12));
    let _ = writeln!(p, "    sub.f32 f_t13, {}, f_t13;", fhex(1.0));
    let _ = writeln!(p, "    mul.f32 f_col_r, f_col_r, f_t13;");
    let _ = writeln!(p, "    mul.f32 f_col_g, f_col_g, f_t13;");
    let _ = writeln!(p, "    mul.f32 f_col_b, f_col_b, f_t13;");
    let _ = writeln!(p, "    fma.rn.f32 f_col_r, f_t12, {}, f_col_r;", fhex(0.32));
    let _ = writeln!(p, "    fma.rn.f32 f_col_g, f_t12, {}, f_col_g;", fhex(0.40));
    let _ = writeln!(p, "    fma.rn.f32 f_col_b, f_t12, {}, f_col_b;", fhex(0.46));
    // Glass specular from two lights, horizontal normal (nx, 0, nz).
    let _ = writeln!(p, "    add.f32 f_t13, f_l1x, f_view_x;");
    let _ = writeln!(p, "    add.f32 f_t14, f_l1y, f_view_y;");
    let _ = writeln!(p, "    add.f32 f_t15, f_l1z, f_view_z;");
    let _ = writeln!(p, "    mul.f32 f_t13, f_t13, f_t13;");
    let _ = writeln!(p, "    mul.f32 f_t14, f_t14, f_t14;");
    let _ = writeln!(p, "    mul.f32 f_t15, f_t15, f_t15;");
    let _ = writeln!(p, "    add.f32 f_t13, f_t13, f_t14;");
    let _ = writeln!(p, "    add.f32 f_t13, f_t13, f_t15;");
    let _ = writeln!(p, "    sqrt.rn.f32 f_t13, f_t13;");
    let _ = writeln!(p, "    rcp.rn.f32 f_t13, f_t13;");
    let _ = writeln!(p, "    add.f32 f_t14, f_l1x, f_view_x;");
    let _ = writeln!(p, "    add.f32 f_t15, f_l1z, f_view_z;");
    let _ = writeln!(p, "    mul.f32 f_t14, f_t14, f_t8;");
    let _ = writeln!(p, "    fma.rn.f32 f_t14, f_t15, f_t9, f_t14;");
    let _ = writeln!(p, "    mul.f32 f_t14, f_t14, f_t13;");
    let _ = writeln!(p, "    max.f32 f_t14, f_t14, {};", fhex(1e-6));
    let _ = writeln!(p, "    lg2.approx.f32 f_t14, f_t14;");
    let _ = writeln!(p, "    mul.f32 f_t14, f_t14, {};", fhex(160.0));
    let _ = writeln!(p, "    ex2.approx.f32 f_t14, f_t14;");
    let _ = writeln!(p, "    add.f32 f_t15, f_l2x, f_view_x;");
    let _ = writeln!(p, "    add.f32 f_t1, f_l2y, f_view_y;");
    let _ = writeln!(p, "    add.f32 f_t2, f_l2z, f_view_z;");
    let _ = writeln!(p, "    mul.f32 f_t15, f_t15, f_t15;");
    let _ = writeln!(p, "    mul.f32 f_t1, f_t1, f_t1;");
    let _ = writeln!(p, "    mul.f32 f_t2, f_t2, f_t2;");
    let _ = writeln!(p, "    add.f32 f_t15, f_t15, f_t1;");
    let _ = writeln!(p, "    add.f32 f_t15, f_t15, f_t2;");
    let _ = writeln!(p, "    sqrt.rn.f32 f_t15, f_t15;");
    let _ = writeln!(p, "    rcp.rn.f32 f_t15, f_t15;");
    let _ = writeln!(p, "    add.f32 f_t1, f_l2x, f_view_x;");
    let _ = writeln!(p, "    add.f32 f_t2, f_l2z, f_view_z;");
    let _ = writeln!(p, "    mul.f32 f_t1, f_t1, f_t8;");
    let _ = writeln!(p, "    fma.rn.f32 f_t1, f_t2, f_t9, f_t1;");
    let _ = writeln!(p, "    mul.f32 f_t1, f_t1, f_t15;");
    let _ = writeln!(p, "    max.f32 f_t1, f_t1, {};", fhex(1e-6));
    let _ = writeln!(p, "    lg2.approx.f32 f_t1, f_t1;");
    let _ = writeln!(p, "    mul.f32 f_t1, f_t1, {};", fhex(140.0));
    let _ = writeln!(p, "    ex2.approx.f32 f_t1, f_t1;");
    let _ = writeln!(p, "    fma.rn.f32 f_col_r, f_t14, {}, f_col_r;", fhex(1.05));
    let _ = writeln!(p, "    fma.rn.f32 f_col_g, f_t14, {}, f_col_g;", fhex(1.01));
    let _ = writeln!(p, "    fma.rn.f32 f_col_b, f_t14, {}, f_col_b;", fhex(0.92));
    let _ = writeln!(p, "    fma.rn.f32 f_col_r, f_t1, {}, f_col_r;", fhex(0.60));
    let _ = writeln!(p, "    fma.rn.f32 f_col_g, f_t1, {}, f_col_g;", fhex(0.58));
    let _ = writeln!(p, "    fma.rn.f32 f_col_b, f_t1, {}, f_col_b;", fhex(0.52));
    // Top rim highlight and thick glass base.
    let _ = writeln!(p, "    sub.f32 f_t13, f_glass_h, f_t7;");
    let _ = writeln!(p, "    setp.lt.f32 p_tmp, f_t13, {};", fhex(0.025));
    let _ = writeln!(p, "    @p_tmp bra GLASS_RIM;");
    let _ = writeln!(p, "    bra GLASS_BASE;");
    let _ = writeln!(p, "GLASS_RIM:");
    let _ = writeln!(p, "    add.f32 f_col_r, f_col_r, {};", fhex(0.28));
    let _ = writeln!(p, "    add.f32 f_col_g, f_col_g, {};", fhex(0.31));
    let _ = writeln!(p, "    add.f32 f_col_b, f_col_b, {};", fhex(0.34));
    let _ = writeln!(p, "GLASS_BASE:");
    let _ = writeln!(p, "    setp.ge.f32 p_tmp, f_t7, {};", fhex(0.035));
    let _ = writeln!(p, "    @p_tmp bra GLASS_END;");
    let _ = writeln!(p, "    add.f32 f_col_r, f_col_r, {};", fhex(0.10));
    let _ = writeln!(p, "    add.f32 f_col_g, f_col_g, {};", fhex(0.12));
    let _ = writeln!(p, "    add.f32 f_col_b, f_col_b, {};", fhex(0.14));
    let _ = writeln!(p, "GLASS_END:");

    // Store linear RGBA.
    let _ = writeln!(p, "    max.f32 f_col_r, f_col_r, {};", fhex(0.0));
    let _ = writeln!(p, "    min.f32 f_col_r, f_col_r, {};", fhex(1.0));
    let _ = writeln!(p, "    max.f32 f_col_g, f_col_g, {};", fhex(0.0));
    let _ = writeln!(p, "    min.f32 f_col_g, f_col_g, {};", fhex(1.0));
    let _ = writeln!(p, "    max.f32 f_col_b, f_col_b, {};", fhex(0.0));
    let _ = writeln!(p, "    min.f32 f_col_b, f_col_b, {};", fhex(1.0));
    let _ = writeln!(p, "    mul.wide.u32 rd_a, r_idx, 16;");
    let _ = writeln!(p, "    add.u64 rd_b, rd_out, rd_a;");
    let _ = writeln!(p, "    st.global.f32 [rd_b+0], f_col_r;");
    let _ = writeln!(p, "    st.global.f32 [rd_b+4], f_col_g;");
    let _ = writeln!(p, "    st.global.f32 [rd_b+8], f_col_b;");
    let _ = writeln!(p, "    st.global.f32 [rd_b+12], {};", fhex(1.0));
    let _ = writeln!(p, "DONE:");
    let _ = writeln!(p, "    ret;");
    let _ = writeln!(p, "}}");
    let mut bytes = p.into_bytes();
    bytes.push(0);
    bytes
}

struct BeerRenderer {
    ctx: CudaContext,
    kernel: CudaFunction,
    gpu_name: String,
    driver_version: i32,
}

impl BeerRenderer {
    fn new() -> Result<Self, BeerError> {
        let devices = platform_cuda::cuda_probe()?;
        let device = devices
            .first()
            .ok_or_else(|| BeerError::NotAvailable("CUDA-устройство не найдено".to_owned()))?;
        let gpu_name = device.name.clone();
        let driver_version = platform_cuda::cuda_driver_version()?;
        let ctx = CudaContext::new()?;
        let module = CudaModule::load_ptx(&ctx, &build_beer_ptx())?;
        let kernel = CudaFunction::find(&module, "render_cga_beer")?;
        Ok(Self {
            ctx,
            kernel,
            gpu_name,
            driver_version,
        })
    }

    fn render(
        &self,
        render_cfg: &BeerRenderConfig,
        sim_cfg: &BeerConfig,
        foam_top: f32,
        foam_radius: f32,
        spheres: &[RenderSphere],
    ) -> Result<(Vec<u8>, BeerReport), BeerError> {
        let pixels = validate_render_config(render_cfg)?;
        let sphere_buf = pack_render_spheres(spheres)?;

        let forward = vec3_norm(vec3_sub(render_cfg.camera.target, render_cfg.camera.origin))?;
        let up = vec3_norm(render_cfg.camera.up)?;
        let right = vec3_norm(vec3_cross(forward, up))?;
        let up_ortho = vec3_norm(vec3_cross(right, forward))?;
        let aspect = render_cfg.width as f32 / render_cfg.height as f32;
        let tan_half = (render_cfg.camera.vfov_degrees.to_radians() * 0.5).tan();
        let right_scaled = vec3_scale(right, tan_half * aspect);
        let up_scaled = vec3_scale(up_ortho, tan_half);

        let mut cam_buf = [0.0f32; 16];
        cam_buf[0..3].copy_from_slice(&render_cfg.camera.origin);
        cam_buf[3..6].copy_from_slice(&forward);
        cam_buf[6..9].copy_from_slice(&right_scaled);
        cam_buf[9..12].copy_from_slice(&up_scaled);
        cam_buf[12] = render_cfg.width as f32;
        cam_buf[13] = render_cfg.height as f32;

        let light1 = vec3_norm([-0.45, 0.80, 0.55])?;
        let light2 = vec3_norm([0.75, 0.35, 0.35])?;
        let mut scene_buf = [0.0f32; 16];
        scene_buf[0] = sim_cfg.glass_radius;
        scene_buf[1] = sim_cfg.liquid_radius;
        scene_buf[2] = sim_cfg.liquid_bottom;
        scene_buf[3] = sim_cfg.liquid_top;
        scene_buf[4] = sim_cfg.glass_height;
        scene_buf[5] = render_cfg.floor_y;
        scene_buf[6] = spheres.len() as f32;
        scene_buf[7] = foam_top;
        scene_buf[8..11].copy_from_slice(&light1);
        scene_buf[11..14].copy_from_slice(&light2);
        scene_buf[15] = foam_radius;

        let out_len = pixels * 4;
        let mut out_host = vec![0.0f32; out_len];
        let wall_start = Instant::now();

        let cam_dev = CudaBuffer::alloc_f32(&self.ctx, cam_buf.len())?;
        let scene_dev = CudaBuffer::alloc_f32(&self.ctx, scene_buf.len())?;
        let spheres_dev = CudaBuffer::alloc_f32(&self.ctx, sphere_buf.len())?;
        let out_dev = CudaBuffer::alloc_f32(&self.ctx, out_len)?;
        cam_dev.copy_from_f32(&cam_buf)?;
        scene_dev.copy_from_f32(&scene_buf)?;
        spheres_dev.copy_from_f32(&sphere_buf)?;
        out_dev.copy_from_f32(&out_host)?;

        let total_threads = pixels as u32;
        let grid_x = (total_threads + BLOCK_SIZE - 1) / BLOCK_SIZE;
        let ev_start = CudaEvent::create(&self.ctx)?;
        let ev_end = CudaEvent::create(&self.ctx)?;
        ev_start.record()?;
        self.kernel.launch(
            (grid_x, 1, 1),
            (BLOCK_SIZE, 1, 1),
            0,
            &[
                CudaArg::DevicePtr(&cam_dev),
                CudaArg::DevicePtr(&scene_dev),
                CudaArg::DevicePtr(&spheres_dev),
                CudaArg::DevicePtr(&out_dev),
                CudaArg::U32(total_threads),
            ],
        )?;
        ev_end.record()?;
        ev_end.synchronize()?;
        let gpu_kernel_ms = ev_start.elapsed_ms(&ev_end)?;
        out_dev.copy_to_f32(&mut out_host)?;
        let gpu_total_ms = wall_start.elapsed().as_secs_f64() as f32 * 1000.0;

        // CPU post: vignette + sRGB gamma.
        let inv_gamma = 1.0 / 2.2;
        let mut rgba8 = Vec::with_capacity(out_len);
        for py in 0..render_cfg.height {
            for px in 0..render_cfg.width {
                let idx = ((py * render_cfg.width + px) * 4) as usize;
                let u = (px as f32 + 0.5) / render_cfg.width as f32 * 2.0 - 1.0;
                let v = (py as f32 + 0.5) / render_cfg.height as f32 * 2.0 - 1.0;
                let vig = (1.0 - 0.16 * (u * u + v * v)).clamp(0.0, 1.0);
                for ch in 0..3 {
                    let value = out_host[idx + ch];
                    let c = if value.is_finite() {
                        (value.clamp(0.0, 1.0) * vig).powf(inv_gamma)
                    } else {
                        0.0
                    };
                    rgba8.push((c * 255.0).round().clamp(0.0, 255.0) as u8);
                }
                rgba8.push(255);
            }
        }

        let bubble_count = spheres.iter().filter(|s| s.kind == 0).count();
        let foam_count = spheres.len() - bubble_count;
        let buffer_bytes = (cam_buf.len() + scene_buf.len() + sphere_buf.len() + out_len)
            * std::mem::size_of::<f32>();
        let sec_kernel = f64::from(gpu_kernel_ms) / 1000.0;
        let sec_wall = f64::from(gpu_total_ms.max(1e-3)) / 1000.0;
        let kernel_denom = if sec_kernel > 0.0 {
            sec_kernel
        } else {
            sec_wall
        };
        let report = BeerReport {
            width: render_cfg.width,
            height: render_cfg.height,
            pixels,
            sphere_count: spheres.len(),
            bubble_count,
            foam_count,
            gpu_kernel_ms,
            gpu_total_ms,
            wall_ms: gpu_total_ms,
            mpix_per_sec: (pixels as f64) / 1_000_000.0 / sec_wall,
            sphere_tests_per_sec: (pixels as f64) * (spheres.len() as f64) / kernel_denom,
            buffer_bytes,
            device_name: self.gpu_name.clone(),
            driver_version: self.driver_version,
        };
        Ok((rgba8, report))
    }
}

/// Render one frame from the current simulation state to RGBA8.
pub fn render_frame_rgba8(
    sim: &BeerSim,
    cfg: &BeerRenderConfig,
) -> Result<(Vec<u8>, BeerReport), BeerError> {
    let spheres = build_render_spheres(sim);
    let renderer = BeerRenderer::new()?;
    let foam_top = sim.config().liquid_top + sim.foam_height() * 0.65;
    let foam_radius = sim.config().liquid_radius * 0.997;
    renderer.render(cfg, sim.config(), foam_top, foam_radius, &spheres)
}

/// Render one frame to a PNG file.
pub fn render_frame_png(
    sim: &BeerSim,
    cfg: &BeerRenderConfig,
    path: impl AsRef<Path>,
) -> Result<BeerReport, BeerError> {
    let (rgba, report) = render_frame_rgba8(sim, cfg)?;
    let texture = crate::assets::TextureAsset::new(cfg.width, cfg.height, rgba)
        .map_err(|e| BeerError::Image(e.to_string()))?;
    image::save_png(path.as_ref(), &texture)?;
    Ok(report)
}

/// Render an animation: current sim state is frame 0, each next frame advances
/// the simulation by one step. PNG files are named `frame_%05d.png`.
pub fn render_animation(
    sim: &mut BeerSim,
    base: &BeerRenderConfig,
    frames: u32,
    out_dir: impl AsRef<Path>,
) -> Result<(Vec<BeerFrameRecord>, BeerAnimationSummary), BeerError> {
    if frames == 0 || frames > MAX_FRAMES {
        return Err(BeerError::Limit(format!(
            "количество кадров {frames} вне диапазона [1, {MAX_FRAMES}]"
        )));
    }
    let pixels = validate_render_config(base)?;
    let out_dir = out_dir.as_ref();
    std::fs::create_dir_all(out_dir)?;
    let renderer = BeerRenderer::new()?;
    let mut records = Vec::with_capacity(frames as usize);
    let mut total_wall_ms = 0.0f64;
    let mut total_kernel_ms = 0.0f64;
    let mut min_kernel_ms = f64::INFINITY;
    let mut max_kernel_ms = 0.0f64;
    let mut sphere_sum = 0.0f64;
    for frame_index in 0..frames {
        let spheres = build_render_spheres(sim);
        let foam_top = sim.config().liquid_top + sim.foam_height() * 0.65;
        let foam_radius = sim.config().liquid_radius * 0.997;
        let (rgba, report) =
            renderer.render(base, sim.config(), foam_top, foam_radius, &spheres)?;
        let texture = crate::assets::TextureAsset::new(base.width, base.height, rgba)
            .map_err(|e| BeerError::Image(e.to_string()))?;
        let path = out_dir.join(format!("frame_{frame_index:05}.png"));
        image::save_png(&path, &texture)?;
        let sim_stats = sim.step()?;
        total_wall_ms += f64::from(report.wall_ms);
        total_kernel_ms += f64::from(report.gpu_kernel_ms);
        min_kernel_ms = min_kernel_ms.min(f64::from(report.gpu_kernel_ms));
        max_kernel_ms = max_kernel_ms.max(f64::from(report.gpu_kernel_ms));
        sphere_sum += report.sphere_count as f64;
        records.push(BeerFrameRecord {
            frame_index,
            path,
            report,
            sim_stats,
        });
    }
    let frames_f = f64::from(frames);
    let avg_kernel_ms = total_kernel_ms / frames_f;
    let summary = BeerAnimationSummary {
        frames: frames as usize,
        width: base.width,
        height: base.height,
        pixels,
        avg_kernel_ms,
        min_kernel_ms: if min_kernel_ms.is_finite() {
            min_kernel_ms
        } else {
            0.0
        },
        max_kernel_ms,
        fps_equivalent: if avg_kernel_ms > 0.0 {
            1000.0 / avg_kernel_ms
        } else {
            0.0
        },
        total_wall_ms,
        avg_spheres: sphere_sum / frames_f,
        merges_total: sim.total_merges(),
        pops_total: sim.total_pops(),
    };
    Ok((records, summary))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn no_spawn_cfg(max: usize) -> BeerConfig {
        BeerConfig {
            spawn_per_sec: 0.0,
            max_bubbles: max,
            max_radius: 0.06,
            buoyancy: 0.0,
            wobble: 0.0,
            drag: 10.0,
            dt: 0.05,
            ..BeerConfig::default()
        }
    }

    #[test]
    fn sim_is_deterministic_by_seed() {
        let cfg = BeerConfig {
            max_bubbles: 80,
            ..BeerConfig::default()
        };
        let mut a = BeerSim::new(cfg.clone()).expect("sim a");
        let mut b = BeerSim::new(cfg).expect("sim b");
        let mut merges = 0;
        for _ in 0..90 {
            let sa = a.step().expect("step a");
            let sb = b.step().expect("step b");
            assert_eq!(sa, sb);
            merges += sa.merges;
        }
        assert_eq!(a.bubbles(), b.bubbles());
        assert_eq!(a.time(), b.time());
        assert!(merges > 0, "expected at least one merge in dense beer");
    }

    #[test]
    fn merge_conserves_volume_and_momentum() {
        let cfg = no_spawn_cfg(8);
        let mut sim = BeerSim::new(cfg).expect("sim");
        sim.bubbles.clear();
        let r1 = 0.03f32;
        let r2 = 0.04f32;
        sim.bubbles.push(Bubble {
            center: [0.0, 0.30, 0.0],
            radius: r1,
            velocity: [0.2, 0.0, 0.0],
            wobble_phase: 0.0,
        });
        sim.bubbles.push(Bubble {
            center: [r1 + r2 - 0.005, 0.30, 0.0],
            radius: r2,
            velocity: [-0.1, 0.0, 0.0],
            wobble_phase: 0.0,
        });
        let stats = sim.step().expect("step");
        assert_eq!(stats.merges, 1);
        assert_eq!(sim.bubbles().len(), 1);
        let merged = sim.bubbles()[0];
        let expected_r = (r1 * r1 * r1 + r2 * r2 * r2).cbrt();
        assert!((merged.radius - expected_r).abs() < 1e-5);
        let m1 = r1 * r1 * r1;
        let m2 = r2 * r2 * r2;
        let lateral_damp = (2.0 * 0.05_f32).clamp(0.0, 0.5);
        let v1 = 0.2 * (1.0 - lateral_damp);
        let v2 = -0.1 * (1.0 - lateral_damp);
        let expected_vx = (v1 * m1 + v2 * m2) / (m1 + m2);
        assert!((merged.velocity[0] - expected_vx).abs() < 1e-5);
        assert!(merged.radius > r1 && merged.radius > r2);
    }

    #[test]
    fn bubbles_rise_stay_in_glass_and_pop() {
        let cfg = BeerConfig {
            spawn_per_sec: 0.0,
            max_bubbles: 8,
            wobble: 0.0,
            ..BeerConfig::default()
        };
        let mut sim = BeerSim::new(cfg.clone()).expect("sim");
        sim.bubbles.clear();
        sim.bubbles.push(Bubble {
            center: [0.0, cfg.liquid_bottom + 0.05, 0.0],
            radius: 0.02,
            velocity: [0.0, 0.0, 0.0],
            wobble_phase: 0.0,
        });
        sim.bubbles.push(Bubble {
            center: [cfg.liquid_radius - 0.02, 0.4, 0.0],
            radius: 0.02,
            velocity: [0.5, 0.0, 0.0],
            wobble_phase: 0.0,
        });
        let y0 = sim.bubbles()[0].center[1];
        for _ in 0..20 {
            sim.step().expect("step");
        }
        for bubble in sim.bubbles() {
            let rr =
                (bubble.center[0] * bubble.center[0] + bubble.center[2] * bubble.center[2]).sqrt();
            assert!(rr <= cfg.liquid_radius - bubble.radius + 1e-4);
            assert!(bubble.center[1] >= cfg.liquid_bottom + bubble.radius - 1e-4);
        }
        if let Some(first) = sim.bubbles().first() {
            // It either rose or popped; if still inside, it must be higher.
            assert!(first.center[1] > y0);
        }
        // Put a bubble right under the surface -> it must pop.
        sim.bubbles.clear();
        sim.bubbles.push(Bubble {
            center: [0.0, cfg.liquid_top - 0.01, 0.0],
            radius: 0.02,
            velocity: [0.0, 0.2, 0.0],
            wobble_phase: 0.0,
        });
        let stats = sim.step().expect("step pop");
        assert_eq!(stats.pops, 1);
        assert!(sim.bubbles().is_empty());
    }

    #[test]
    fn nucleation_respects_limits_and_cga_distance_parity() {
        let cfg = BeerConfig {
            max_bubbles: 24,
            spawn_per_sec: 2000.0,
            ..BeerConfig::default()
        };
        let mut sim = BeerSim::new(cfg.clone()).expect("sim");
        sim.bubbles.clear();
        for _ in 0..10 {
            sim.step().expect("step");
        }
        assert!(!sim.bubbles().is_empty());
        assert!(sim.bubbles().len() <= cfg.max_bubbles);
        assert!(sim.total_spawned() > 0);

        let a = cga::sphere([0.0, 0.0, 0.0], 0.1).expect("a");
        let b = cga::sphere([0.15, 0.0, 0.0], 0.08).expect("b");
        let cga_d = cga::distance_sphere_sphere(&a, &b).expect("cga distance");
        let analytic = 0.15 - 0.1 - 0.08;
        assert!((cga_d - analytic).abs() < 1e-4);
        let overlap = cga::sphere([0.1, 0.0, 0.0], 0.08).expect("overlap");
        assert!(cga::distance_sphere_sphere(&a, &overlap).expect("dist") < 0.0);
    }

    #[test]
    fn config_and_input_errors_are_typed() {
        let mut cfg = BeerConfig::default();
        cfg.dt = 0.0;
        assert!(matches!(BeerSim::new(cfg), Err(BeerError::InvalidInput(_))));
        let mut cfg = BeerConfig::default();
        cfg.max_bubbles = 0;
        assert!(matches!(BeerSim::new(cfg), Err(BeerError::Limit(_))));
        let mut cfg = BeerConfig::default();
        cfg.glass_radius = f32::NAN;
        assert!(matches!(BeerSim::new(cfg), Err(BeerError::InvalidInput(_))));
        let mut rcfg = BeerRenderConfig::default();
        rcfg.width = 0;
        assert!(matches!(
            validate_render_config(&rcfg),
            Err(BeerError::Limit(_))
        ));
        let mut rcfg = BeerRenderConfig::default();
        rcfg.width = MAX_DIMENSION + 1;
        assert!(matches!(
            validate_render_config(&rcfg),
            Err(BeerError::Limit(_))
        ));
    }

    #[test]
    fn benchmark_smoke_no_instant() {
        let cfg = BeerConfig {
            max_bubbles: 96,
            ..BeerConfig::default()
        };
        let mut sim = BeerSim::new(cfg).expect("sim");
        let mut checksum = 0u64;
        for _ in 0..120 {
            let stats = sim.step().expect("step");
            checksum = checksum.wrapping_add(
                (stats.merges as u64) * 31 + (stats.pops as u64) * 17 + (stats.spawned as u64),
            );
        }
        assert!(checksum > 0);
        assert!(sim.total_merges() + sim.total_pops() > 0);
    }

    fn cuda_available() -> bool {
        match platform_cuda::cuda_probe() {
            Ok(devices) => !devices.is_empty(),
            Err(_) => false,
        }
    }

    #[test]
    fn render_png_metrics_and_determinism() {
        if !cuda_available() {
            eprintln!("SKIP: CUDA недоступна");
            return;
        }
        let cfg = BeerConfig {
            max_bubbles: 120,
            ..BeerConfig::default()
        };
        let mut sim = BeerSim::new(cfg).expect("sim");
        for _ in 0..30 {
            sim.step().expect("step");
        }
        let mut rcfg = BeerRenderConfig::default();
        rcfg.width = 192;
        rcfg.height = 128;
        let (rgba1, report1) = render_frame_rgba8(&sim, &rcfg).expect("render1");
        let (rgba2, _report2) = render_frame_rgba8(&sim, &rcfg).expect("render2");
        assert_eq!(rgba1, rgba2, "render must be deterministic");
        assert_eq!(report1.pixels, 192 * 128);
        assert_eq!(report1.bubble_count, sim.bubbles().len());
        assert!(report1.foam_count > 0);
        assert!(report1.gpu_kernel_ms >= 0.0);
        assert!(report1.sphere_tests_per_sec > 0.0);
        assert!(!report1.device_name.trim().is_empty());
        // Amber pixels (R > G > B with warm brightness) must exist.
        let mut amber = 0usize;
        let mut bright = 0usize;
        let mut first = [0u8; 3];
        let mut different = false;
        for (i, px) in rgba1.chunks_exact(4).enumerate() {
            if i == 0 {
                first = [px[0], px[1], px[2]];
            } else if [px[0], px[1], px[2]] != first {
                different = true;
            }
            let (r, g, b) = (px[0], px[1], px[2]);
            if r > g && g > b && r > 70 && r.saturating_sub(b) > 25 {
                amber += 1;
            }
            if r > 160 && g > 140 && b > 110 {
                bright += 1;
            }
        }
        assert!(different, "image must not be uniform");
        assert!(amber > 200, "expected amber beer pixels, got {amber}");
        assert!(bright > 10, "expected bright bubbles/foam, got {bright}");

        let out = std::env::temp_dir()
            .join("opencode")
            .join("cga_beer_test.png");
        let _ = std::fs::create_dir_all(out.parent().unwrap_or(Path::new(".")));
        let rep = render_frame_png(&sim, &rcfg, &out).expect("png");
        assert_eq!(rep.width, 192);
        let decoded = image::load_image(&out).expect("decode png");
        assert_eq!(decoded.width, 192);
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn bubbles_change_image() {
        if !cuda_available() {
            eprintln!("SKIP: CUDA недоступна");
            return;
        }
        let cfg = BeerConfig {
            max_bubbles: 40,
            ..BeerConfig::default()
        };
        let sim = BeerSim::new(cfg).expect("sim");
        let mut rcfg = BeerRenderConfig::default();
        rcfg.width = 96;
        rcfg.height = 64;
        let (with_bubbles, _) = render_frame_rgba8(&sim, &rcfg).expect("render");
        // Compare against a fresh simulation with a different seed.
        let other_cfg = BeerConfig {
            seed: sim.config().seed ^ 0x1234,
            max_bubbles: 40,
            spawn_per_sec: 0.0,
            ..BeerConfig::default()
        };
        let empty_sim = BeerSim::new(other_cfg).expect("sim2");
        let (changed, _) = render_frame_rgba8(&empty_sim, &rcfg).expect("render2");
        assert_ne!(with_bubbles, changed);
    }

    #[test]
    fn animation_renders_frames_and_simulates() {
        if !cuda_available() {
            eprintln!("SKIP: CUDA недоступна");
            return;
        }
        let cfg = BeerConfig {
            max_bubbles: 80,
            ..BeerConfig::default()
        };
        let mut sim = BeerSim::new(cfg).expect("sim");
        let mut rcfg = BeerRenderConfig::default();
        rcfg.width = 96;
        rcfg.height = 64;
        let dir = std::env::temp_dir()
            .join("opencode")
            .join(format!("cga_beer_anim_test_{}", std::process::id()));
        let (records, summary) = render_animation(&mut sim, &rcfg, 3, &dir).expect("anim");
        assert_eq!(records.len(), 3);
        assert_eq!(summary.frames, 3);
        assert!(summary.avg_kernel_ms >= 0.0);
        assert!(summary.avg_spheres > 0.0);
        for rec in &records {
            assert!(rec.path.is_file());
            let _ = std::fs::remove_file(&rec.path);
        }
        let _ = std::fs::remove_dir(&dir);
    }
}
