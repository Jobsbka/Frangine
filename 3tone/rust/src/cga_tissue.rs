//! Deterministic fixed-dt CGA soft-body/tissue R&D prototype (T-088).
//!
//! Scope:
//! - CPU-only, zero-dependency, fixed-dt mass-spring / PBD-like tissue simulation;
//! - distance and triangle-area constraints with fixed solver iterations;
//! - local/global CGA conformal deformers built from `crate::cga` (translator,
//!   rotator, dilator, sphere, `transform_point`);
//! - deterministic snapshot/restore and stable FNV-1a state hash.
//!
//! Non-goals (R&D spike): GPU, collision broadphase, self-collision, FEM,
//! production integration with render/physics pipelines, or adaptive dt.

use crate::cga::{self, CgaError};
use crate::ga::Cga3d;
use std::fmt;

/// Maximum number of tissue nodes accepted by the prototype.
pub const MAX_TISSUE_NODES: usize = 65_536;
/// Maximum number of distance constraints.
pub const MAX_TISSUE_LINKS: usize = 262_144;
/// Maximum number of area constraints.
pub const MAX_TISSUE_TRIS: usize = 131_072;
/// Maximum total simulated steps per instance.
pub const MAX_TISSUE_STEPS: u32 = 1_000_000;
/// Maximum PBD constraint iterations per step.
pub const MAX_CONSTRAINT_ITERATIONS: u32 = 256;
/// Default PBD constraint iterations per step.
pub const DEFAULT_CONSTRAINT_ITERATIONS: u32 = 8;
/// Maximum fixed dt in seconds.
pub const MAX_DT_SECONDS: f32 = 1.0;
/// Maximum absolute coordinate accepted for nodes and deformer parameters.
pub const MAX_ABS_COORDINATE: f32 = 1.0e6;
/// Maximum absolute force/gravity component and max mass.
pub const MAX_ABS_FORCE: f32 = 1.0e6;
/// Maximum absolute velocity after integration.
pub const MAX_ABS_VELOCITY: f32 = 1.0e6;
/// Maximum absolute deformer displacement.
pub const MAX_ABS_DISPLACEMENT: f32 = 1.0e6;

const DETERMINISM_HASH_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const DETERMINISM_HASH_PRIME: u64 = 0x0000_0100_0000_01b3;
const MIN_LINK_LENGTH: f32 = 1.0e-6;
const MIN_TRIANGLE_AREA: f32 = 1.0e-6;

/// Typed errors returned by the CGA tissue prototype.
#[derive(Clone, Debug, PartialEq)]
pub enum TissueError {
    /// Configuration is structurally invalid.
    InvalidConfig(&'static str),
    /// A numeric value is NaN or infinite.
    NonFinite(&'static str),
    /// A numeric value is outside the accepted range.
    OutOfRange(&'static str),
    /// A fixed prototype limit was exceeded.
    LimitExceeded {
        /// Name of the limited resource.
        resource: &'static str,
        /// Requested count.
        count: usize,
        /// Configured limit.
        limit: usize,
    },
    /// A node index is outside the node array.
    InvalidIndex {
        /// Index kind for diagnostics.
        kind: &'static str,
        /// Invalid index.
        index: usize,
        /// Actual node count.
        count: usize,
    },
    /// Geometry is degenerate (zero edge/area, duplicate node, etc.).
    Degenerate(&'static str),
    /// Underlying CGA operation failed.
    Cga(CgaError),
}

impl fmt::Display for TissueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "Некорректная конфигурация ткани: {msg}"),
            Self::NonFinite(ctx) => write!(f, "Неконечное значение в ткани ({ctx})"),
            Self::OutOfRange(msg) => {
                write!(f, "Значение вне допустимого диапазона ткани: {msg}")
            }
            Self::LimitExceeded {
                resource,
                count,
                limit,
            } => write!(f, "Превышен лимит ткани {resource}: {count} > {limit}"),
            Self::InvalidIndex { kind, index, count } => write!(
                f,
                "Некорректный индекс ткани ({kind}): {index} при размере {count}"
            ),
            Self::Degenerate(msg) => write!(f, "Вырожденная геометрия ткани: {msg}"),
            Self::Cga(err) => write!(f, "Ошибка CGA в ткани: {err}"),
        }
    }
}

impl std::error::Error for TissueError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Cga(err) => Some(err),
            _ => None,
        }
    }
}

impl From<CgaError> for TissueError {
    fn from(value: CgaError) -> Self {
        Self::Cga(value)
    }
}

fn ensure_finite(value: f32, ctx: &'static str) -> Result<f32, TissueError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(TissueError::NonFinite(ctx))
    }
}

fn ensure_finite_vec3(value: [f32; 3], ctx: &'static str) -> Result<[f32; 3], TissueError> {
    ensure_finite(value[0], ctx)?;
    ensure_finite(value[1], ctx)?;
    ensure_finite(value[2], ctx)?;
    Ok(value)
}

fn ensure_bounded_vec3(value: [f32; 3], ctx: &'static str) -> Result<[f32; 3], TissueError> {
    let value = ensure_finite_vec3(value, ctx)?;
    for component in value {
        if component.abs() > MAX_ABS_COORDINATE {
            return Err(TissueError::OutOfRange(ctx));
        }
    }
    Ok(value)
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale3(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

fn distance3(a: [f32; 3], b: [f32; 3]) -> f32 {
    norm3(sub3(a, b))
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn triangle_area(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    0.5 * norm3(cross3(ab, ac))
}

fn tetrahedron_signed_volume(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    dot3(a, cross3(b, c)) / 6.0
}

fn clamp_f32(value: f32, min: f32, max: f32) -> f32 {
    if value < min {
        min
    } else if value > max {
        max
    } else {
        value
    }
}

fn checked_f32(value: f64, ctx: &'static str) -> Result<f32, TissueError> {
    if value.is_finite() && value.abs() <= f64::from(f32::MAX) {
        Ok(value as f32)
    } else {
        Err(TissueError::NonFinite(ctx))
    }
}

fn hash_f32_bits(hash: &mut u64, value: f32) {
    for byte in value.to_bits().to_le_bytes() {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(DETERMINISM_HASH_PRIME);
    }
}

fn hash_u32(hash: &mut u64, value: u32) {
    for byte in value.to_le_bytes() {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(DETERMINISM_HASH_PRIME);
    }
}

fn hash_bool(hash: &mut u64, value: bool) {
    let byte = u8::from(value);
    *hash ^= u64::from(byte);
    *hash = hash.wrapping_mul(DETERMINISM_HASH_PRIME);
}

/// Initial node description for tissue construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TissueNode {
    /// Initial/rest position in metres.
    pub position: [f32; 3],
    /// Positive mass in kilograms.
    pub mass: f32,
    /// If true, node is an anchor and does not move.
    pub pinned: bool,
}

impl TissueNode {
    /// Validate and construct a node description.
    pub fn new(position: [f32; 3], mass: f32, pinned: bool) -> Result<Self, TissueError> {
        ensure_bounded_vec3(position, "node.position")?;
        ensure_finite(mass, "node.mass")?;
        if mass <= 0.0 || mass > MAX_ABS_FORCE {
            return Err(TissueError::OutOfRange("node.mass"));
        }
        Ok(Self {
            position,
            mass,
            pinned,
        })
    }
}

/// Distance constraint between two nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TissueLink {
    /// First node index.
    pub a: usize,
    /// Second node index.
    pub b: usize,
}

impl TissueLink {
    /// Create a distance link.
    pub fn new(a: usize, b: usize) -> Self {
        Self { a, b }
    }
}

/// Triangle area constraint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TissueTriangle {
    /// First node index.
    pub a: usize,
    /// Second node index.
    pub b: usize,
    /// Third node index.
    pub c: usize,
}

impl TissueTriangle {
    /// Create a triangle.
    pub fn new(a: usize, b: usize, c: usize) -> Self {
        Self { a, b, c }
    }
}

/// Construction config for [`TissueSim`].
#[derive(Clone, Debug, PartialEq)]
pub struct TissueConfig {
    /// Node definitions.
    pub nodes: Vec<TissueNode>,
    /// Distance links.
    pub links: Vec<TissueLink>,
    /// Optional triangle area constraints.
    pub triangles: Vec<TissueTriangle>,
    /// Gravity acceleration (m/s^2).
    pub gravity: [f32; 3],
    /// Velocity damping in [0, 1].
    pub damping: f32,
    /// Fixed simulation dt in seconds.
    pub dt_seconds: f32,
    /// Fixed PBD solver iterations per step.
    pub constraint_iterations: u32,
    /// Distance constraint stiffness in [0, 1].
    pub distance_stiffness: f32,
    /// Area constraint stiffness in [0, 1].
    pub area_stiffness: f32,
    /// Maximum allowed stretch ratio for distance constraints.
    pub max_stretch_ratio: f32,
    /// Maximum total steps before `step()` returns a limit error.
    pub max_steps: u32,
}

impl TissueConfig {
    /// Validate config limits and geometry.
    pub fn validate(&self) -> Result<(), TissueError> {
        if self.nodes.is_empty() {
            return Err(TissueError::InvalidConfig("нужен хотя бы один узел"));
        }
        if self.nodes.len() > MAX_TISSUE_NODES {
            return Err(TissueError::LimitExceeded {
                resource: "nodes",
                count: self.nodes.len(),
                limit: MAX_TISSUE_NODES,
            });
        }
        if self.links.len() > MAX_TISSUE_LINKS {
            return Err(TissueError::LimitExceeded {
                resource: "links",
                count: self.links.len(),
                limit: MAX_TISSUE_LINKS,
            });
        }
        if self.triangles.len() > MAX_TISSUE_TRIS {
            return Err(TissueError::LimitExceeded {
                resource: "triangles",
                count: self.triangles.len(),
                limit: MAX_TISSUE_TRIS,
            });
        }
        ensure_finite_vec3(self.gravity, "gravity")?;
        for component in self.gravity {
            if component.abs() > MAX_ABS_FORCE {
                return Err(TissueError::OutOfRange("gravity"));
            }
        }
        ensure_finite(self.damping, "damping")?;
        if !(0.0..=1.0).contains(&self.damping) {
            return Err(TissueError::OutOfRange("damping"));
        }
        ensure_finite(self.dt_seconds, "dt_seconds")?;
        if self.dt_seconds <= 0.0 || self.dt_seconds > MAX_DT_SECONDS {
            return Err(TissueError::OutOfRange("dt_seconds"));
        }
        if self.constraint_iterations == 0 || self.constraint_iterations > MAX_CONSTRAINT_ITERATIONS
        {
            return Err(TissueError::OutOfRange("constraint_iterations"));
        }
        ensure_finite(self.distance_stiffness, "distance_stiffness")?;
        if !(0.0..=1.0).contains(&self.distance_stiffness) {
            return Err(TissueError::OutOfRange("distance_stiffness"));
        }
        ensure_finite(self.area_stiffness, "area_stiffness")?;
        if !(0.0..=1.0).contains(&self.area_stiffness) {
            return Err(TissueError::OutOfRange("area_stiffness"));
        }
        ensure_finite(self.max_stretch_ratio, "max_stretch_ratio")?;
        if self.max_stretch_ratio < 1.0 || self.max_stretch_ratio > 100.0 {
            return Err(TissueError::OutOfRange("max_stretch_ratio"));
        }
        if self.max_steps == 0 || self.max_steps > MAX_TISSUE_STEPS {
            return Err(TissueError::OutOfRange("max_steps"));
        }
        self.validate_topology()
    }

    fn validate_topology(&self) -> Result<(), TissueError> {
        for node in &self.nodes {
            ensure_bounded_vec3(node.position, "node.position")?;
            ensure_finite(node.mass, "node.mass")?;
            if node.mass <= 0.0 || node.mass > MAX_ABS_FORCE {
                return Err(TissueError::OutOfRange("node.mass"));
            }
        }

        for (index, link) in self.links.iter().enumerate() {
            if link.a >= self.nodes.len() {
                return Err(TissueError::InvalidIndex {
                    kind: "link.a",
                    index,
                    count: self.nodes.len(),
                });
            }
            if link.b >= self.nodes.len() {
                return Err(TissueError::InvalidIndex {
                    kind: "link.b",
                    index,
                    count: self.nodes.len(),
                });
            }
            if link.a == link.b {
                return Err(TissueError::Degenerate("связь соединяет узел сам с собой"));
            }
            let rest = distance3(self.nodes[link.a].position, self.nodes[link.b].position);
            if !rest.is_finite() || rest <= MIN_LINK_LENGTH {
                return Err(TissueError::Degenerate("нулевая длина связи"));
            }
        }

        for (index, tri) in self.triangles.iter().enumerate() {
            for (kind, vertex) in [
                ("triangle.a", tri.a),
                ("triangle.b", tri.b),
                ("triangle.c", tri.c),
            ] {
                if vertex >= self.nodes.len() {
                    return Err(TissueError::InvalidIndex {
                        kind,
                        index,
                        count: self.nodes.len(),
                    });
                }
            }
            if tri.a == tri.b || tri.b == tri.c || tri.a == tri.c {
                return Err(TissueError::Degenerate(
                    "треугольник использует повторяющийся узел",
                ));
            }
            let area = triangle_area(
                self.nodes[tri.a].position,
                self.nodes[tri.b].position,
                self.nodes[tri.c].position,
            );
            if !area.is_finite() || area <= MIN_TRIANGLE_AREA {
                return Err(TissueError::Degenerate("нулевая площадь треугольника"));
            }
        }
        Ok(())
    }
}

/// Local/global CGA deformer specification.
#[derive(Clone, Debug, PartialEq)]
pub struct CgaDeformer {
    /// CGA conformal versor to apply (`translator/rotator/dilator` composition).
    pub versor: Cga3d,
    /// Influence center in metres.
    pub center: [f32; 3],
    /// Influence radius in metres; `<= 0` means global influence.
    pub radius: f32,
    /// Blend strength in [0, 1].
    pub strength: f32,
    /// Maximum displacement magnitude in metres.
    pub max_displacement: f32,
}

impl CgaDeformer {
    /// Validate deformer parameters.
    pub fn validate(&self) -> Result<(), TissueError> {
        if !self.versor.is_finite() {
            return Err(TissueError::NonFinite("deformer.versor"));
        }
        ensure_bounded_vec3(self.center, "deformer.center")?;
        ensure_finite(self.radius, "deformer.radius")?;
        if self.radius < 0.0 || self.radius > MAX_ABS_COORDINATE {
            return Err(TissueError::OutOfRange("deformer.radius"));
        }
        ensure_finite(self.strength, "deformer.strength")?;
        if !(0.0..=1.0).contains(&self.strength) {
            return Err(TissueError::OutOfRange("deformer.strength"));
        }
        ensure_finite(self.max_displacement, "deformer.max_displacement")?;
        if self.max_displacement < 0.0 || self.max_displacement > MAX_ABS_DISPLACEMENT {
            return Err(TissueError::OutOfRange("deformer.max_displacement"));
        }
        Ok(())
    }
}

/// Build a local/global translator deformer around a center.
pub fn translator_deformer(
    translation: [f32; 3],
    center: [f32; 3],
    radius: f32,
    strength: f32,
    max_displacement: f32,
) -> Result<CgaDeformer, TissueError> {
    let translation = ensure_bounded_vec3(translation, "translator.translation")?;
    let versor = cga::translator(translation[0], translation[1], translation[2])?;
    let deformer = CgaDeformer {
        versor,
        center,
        radius,
        strength,
        max_displacement,
    };
    deformer.validate()?;
    Ok(deformer)
}

/// Build a local/global rotator deformer around an axis passing through `center`.
pub fn rotator_deformer(
    center: [f32; 3],
    axis: [f32; 3],
    angle_radians: f32,
    radius: f32,
    strength: f32,
    max_displacement: f32,
) -> Result<CgaDeformer, TissueError> {
    ensure_finite(angle_radians, "rotator.angle")?;
    let versor = cga::rotate_about(center, axis, angle_radians)?;
    let deformer = CgaDeformer {
        versor,
        center,
        radius,
        strength,
        max_displacement,
    };
    deformer.validate()?;
    Ok(deformer)
}

/// Build a local/global dilator deformer around `center`.
pub fn dilator_deformer(
    center: [f32; 3],
    factor: f32,
    radius: f32,
    strength: f32,
    max_displacement: f32,
) -> Result<CgaDeformer, TissueError> {
    let versor = cga::dilator_about(center, factor)?;
    let deformer = CgaDeformer {
        versor,
        center,
        radius,
        strength,
        max_displacement,
    };
    deformer.validate()?;
    Ok(deformer)
}

/// Snapshot of mutable tissue state for deterministic restore.
#[derive(Clone, Debug, PartialEq)]
pub struct TissueSnapshot {
    positions: Vec<[f32; 3]>,
    velocities: Vec<[f32; 3]>,
    pinned: Vec<bool>,
    step_count: u32,
    last_max_stretch: f32,
    last_area_error: f32,
}

/// Aggregate runtime stats.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TissueStats {
    /// Number of nodes.
    pub node_count: usize,
    /// Number of distance links.
    pub link_count: usize,
    /// Number of area constraints.
    pub triangle_count: usize,
    /// Completed simulation steps.
    pub step_count: u32,
    /// Last observed maximum distance stretch ratio.
    pub max_stretch: f32,
    /// Last observed maximum absolute area error ratio.
    pub max_area_error: f32,
}

/// Energy/shape metrics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TissueEnergies {
    /// Kinetic energy (Joules in SI units, abstract units in prototype).
    pub kinetic: f32,
    /// Distance spring potential energy.
    pub spring_potential: f32,
    /// Total triangle area.
    pub total_area: f32,
    /// Signed mesh volume (meaningful for closed surfaces).
    pub signed_volume: f32,
    /// Sum of kinetic and spring potential.
    pub total_mechanical: f32,
}

/// Deterministic fixed-dt soft-body tissue prototype.
#[derive(Clone, Debug, PartialEq)]
pub struct TissueSim {
    positions: Vec<[f32; 3]>,
    velocities: Vec<[f32; 3]>,
    masses: Vec<f32>,
    inv_masses: Vec<f32>,
    pinned: Vec<bool>,
    links: Vec<TissueLink>,
    rest_lengths: Vec<f32>,
    triangles: Vec<TissueTriangle>,
    rest_areas: Vec<f32>,
    scratch_positions: Vec<[f32; 3]>,
    gravity: [f32; 3],
    damping: f32,
    dt_seconds: f32,
    constraint_iterations: u32,
    distance_stiffness: f32,
    area_stiffness: f32,
    max_stretch_ratio: f32,
    max_steps: u32,
    step_count: u32,
    last_max_stretch: f32,
    last_area_error: f32,
}

impl TissueSim {
    /// Build a tissue simulation from a validated config.
    pub fn new(config: TissueConfig) -> Result<Self, TissueError> {
        config.validate()?;

        let node_count = config.nodes.len();
        let mut positions = Vec::with_capacity(node_count);
        let mut velocities = Vec::with_capacity(node_count);
        let mut masses = Vec::with_capacity(node_count);
        let mut inv_masses = Vec::with_capacity(node_count);
        let mut pinned = Vec::with_capacity(node_count);
        for node in &config.nodes {
            positions.push(node.position);
            velocities.push([0.0, 0.0, 0.0]);
            masses.push(node.mass);
            if node.pinned {
                inv_masses.push(0.0);
            } else {
                inv_masses.push(1.0 / node.mass);
            }
            pinned.push(node.pinned);
        }

        let mut links = Vec::with_capacity(config.links.len());
        let mut rest_lengths = Vec::with_capacity(config.links.len());
        for link in &config.links {
            let rest = distance3(positions[link.a], positions[link.b]);
            if !rest.is_finite() || rest <= MIN_LINK_LENGTH {
                return Err(TissueError::Degenerate("нулевая длина связи"));
            }
            links.push(*link);
            rest_lengths.push(rest);
        }

        let mut triangles = Vec::with_capacity(config.triangles.len());
        let mut rest_areas = Vec::with_capacity(config.triangles.len());
        for tri in &config.triangles {
            let area = triangle_area(positions[tri.a], positions[tri.b], positions[tri.c]);
            if !area.is_finite() || area <= MIN_TRIANGLE_AREA {
                return Err(TissueError::Degenerate("нулевая площадь треугольника"));
            }
            triangles.push(*tri);
            rest_areas.push(area);
        }

        let scratch_positions = vec![[0.0_f32; 3]; node_count];

        let mut sim = Self {
            positions,
            velocities,
            masses,
            inv_masses,
            pinned,
            links,
            rest_lengths,
            triangles,
            rest_areas,
            scratch_positions,
            gravity: config.gravity,
            damping: config.damping,
            dt_seconds: config.dt_seconds,
            constraint_iterations: config.constraint_iterations,
            distance_stiffness: config.distance_stiffness,
            area_stiffness: config.area_stiffness,
            max_stretch_ratio: config.max_stretch_ratio,
            max_steps: config.max_steps,
            step_count: 0,
            last_max_stretch: 1.0,
            last_area_error: 0.0,
        };
        sim.last_max_stretch = sim.compute_max_stretch()?;
        sim.last_area_error = sim.compute_max_area_error()?;
        sim.validate_state("new")?;
        Ok(sim)
    }

    /// Current node positions.
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Current node velocities.
    pub fn velocities(&self) -> &[[f32; 3]] {
        &self.velocities
    }

    /// Pinned flags.
    pub fn pinned(&self) -> &[bool] {
        &self.pinned
    }

    /// Distance links.
    pub fn links(&self) -> &[TissueLink] {
        &self.links
    }

    /// Triangle constraints.
    pub fn triangles(&self) -> &[TissueTriangle] {
        &self.triangles
    }

    /// Number of completed steps.
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    /// Aggregate runtime stats.
    pub fn stats(&self) -> TissueStats {
        TissueStats {
            node_count: self.positions.len(),
            link_count: self.links.len(),
            triangle_count: self.triangles.len(),
            step_count: self.step_count,
            max_stretch: self.last_max_stretch,
            max_area_error: self.last_area_error,
        }
    }

    /// Energy and shape metrics.
    pub fn energies(&self) -> Result<TissueEnergies, TissueError> {
        let mut kinetic = 0.0f64;
        for i in 0..self.positions.len() {
            if self.pinned[i] {
                continue;
            }
            let v = self.velocities[i];
            let speed_sq = f64::from(v[0]) * f64::from(v[0])
                + f64::from(v[1]) * f64::from(v[1])
                + f64::from(v[2]) * f64::from(v[2]);
            kinetic += 0.5 * f64::from(self.masses[i]) * speed_sq;
        }

        let mut spring = 0.0f64;
        for i in 0..self.links.len() {
            let a = self.links[i].a;
            let b = self.links[i].b;
            let len = distance3(self.positions[a], self.positions[b]);
            let rest = self.rest_lengths[i];
            let delta = f64::from(len) - f64::from(rest);
            spring += 0.5 * delta * delta;
        }

        let mut area = 0.0f64;
        for tri in &self.triangles {
            let tri_area = triangle_area(
                self.positions[tri.a],
                self.positions[tri.b],
                self.positions[tri.c],
            );
            area += f64::from(tri_area);
        }

        let mut signed_volume = 0.0f64;
        for tri in &self.triangles {
            let vol = tetrahedron_signed_volume(
                self.positions[tri.a],
                self.positions[tri.b],
                self.positions[tri.c],
            );
            signed_volume += f64::from(vol);
        }

        let kinetic_f = checked_f32(kinetic, "energies.kinetic")?;
        let spring_f = checked_f32(spring, "energies.spring")?;
        let area_f = checked_f32(area, "energies.area")?;
        let volume_f = checked_f32(signed_volume, "energies.volume")?;
        let total = checked_f32(kinetic + spring, "energies.total")?;
        Ok(TissueEnergies {
            kinetic: kinetic_f,
            spring_potential: spring_f,
            total_area: area_f,
            signed_volume: volume_f,
            total_mechanical: total,
        })
    }

    /// Stable FNV-1a hash of mutable state for determinism checks.
    pub fn determinism_hash(&self) -> u64 {
        let mut hash = DETERMINISM_HASH_OFFSET;
        hash_u32(&mut hash, self.step_count);
        hash_u32(&mut hash, self.positions.len() as u32);
        hash_u32(&mut hash, self.links.len() as u32);
        hash_u32(&mut hash, self.triangles.len() as u32);
        for i in 0..self.positions.len() {
            let p = self.positions[i];
            hash_f32_bits(&mut hash, p[0]);
            hash_f32_bits(&mut hash, p[1]);
            hash_f32_bits(&mut hash, p[2]);
            let v = self.velocities[i];
            hash_f32_bits(&mut hash, v[0]);
            hash_f32_bits(&mut hash, v[1]);
            hash_f32_bits(&mut hash, v[2]);
            hash_bool(&mut hash, self.pinned[i]);
        }
        hash
    }

    /// Snapshot mutable state.
    pub fn snapshot(&self) -> TissueSnapshot {
        TissueSnapshot {
            positions: self.positions.clone(),
            velocities: self.velocities.clone(),
            pinned: self.pinned.clone(),
            step_count: self.step_count,
            last_max_stretch: self.last_max_stretch,
            last_area_error: self.last_area_error,
        }
    }

    /// Restore mutable state from a snapshot with shape validation.
    pub fn restore(&mut self, snapshot: &TissueSnapshot) -> Result<(), TissueError> {
        if snapshot.positions.len() != self.positions.len() {
            return Err(TissueError::InvalidConfig(
                "snapshot.positions size mismatch",
            ));
        }
        if snapshot.velocities.len() != self.velocities.len() {
            return Err(TissueError::InvalidConfig(
                "snapshot.velocities size mismatch",
            ));
        }
        if snapshot.pinned.len() != self.pinned.len() {
            return Err(TissueError::InvalidConfig("snapshot.pinned size mismatch"));
        }
        for p in &snapshot.positions {
            ensure_bounded_vec3(*p, "snapshot.position")?;
        }
        for v in &snapshot.velocities {
            let value = ensure_finite_vec3(*v, "snapshot.velocity")?;
            for component in value {
                if component.abs() > MAX_ABS_VELOCITY {
                    return Err(TissueError::OutOfRange("snapshot.velocity"));
                }
            }
        }
        ensure_finite(snapshot.last_max_stretch, "snapshot.last_max_stretch")?;
        ensure_finite(snapshot.last_area_error, "snapshot.last_area_error")?;

        self.positions.clone_from(&snapshot.positions);
        self.velocities.clone_from(&snapshot.velocities);
        self.pinned.clone_from(&snapshot.pinned);
        // Pinned nodes must not carry velocity and must keep zero inverse mass.
        for i in 0..self.pinned.len() {
            if self.pinned[i] {
                self.inv_masses[i] = 0.0;
                self.velocities[i] = [0.0, 0.0, 0.0];
            } else {
                self.inv_masses[i] = 1.0 / self.masses[i];
            }
        }
        self.step_count = snapshot.step_count;
        self.last_max_stretch = snapshot.last_max_stretch;
        self.last_area_error = snapshot.last_area_error;
        self.validate_state("restore")?;
        Ok(())
    }

    /// Pin/unpin node by index.
    pub fn set_pinned(&mut self, index: usize, pinned_flag: bool) -> Result<(), TissueError> {
        if index >= self.pinned.len() {
            return Err(TissueError::InvalidIndex {
                kind: "node",
                index,
                count: self.pinned.len(),
            });
        }
        self.pinned[index] = pinned_flag;
        if pinned_flag {
            self.inv_masses[index] = 0.0;
            self.velocities[index] = [0.0, 0.0, 0.0];
        } else {
            self.inv_masses[index] = 1.0 / self.masses[index];
        }
        Ok(())
    }

    /// Advance simulation by one fixed dt step.
    ///
    /// This method performs no heap allocations; it operates on preallocated
    /// simulation buffers.
    pub fn step(&mut self) -> Result<(), TissueError> {
        if self.step_count >= self.max_steps {
            return Err(TissueError::LimitExceeded {
                resource: "steps",
                count: (self.step_count as usize).saturating_add(1),
                limit: self.max_steps as usize,
            });
        }

        let dt = self.dt_seconds;
        let damping = self.damping;
        let gravity = self.gravity;

        // Integration (semi-implicit Euler): v += g*dt; v *= damping; x += v*dt.
        for i in 0..self.positions.len() {
            if self.pinned[i] {
                self.velocities[i] = [0.0, 0.0, 0.0];
                continue;
            }
            let mut vx = self.velocities[i][0] + gravity[0] * dt;
            let mut vy = self.velocities[i][1] + gravity[1] * dt;
            let mut vz = self.velocities[i][2] + gravity[2] * dt;
            vx *= damping;
            vy *= damping;
            vz *= damping;
            let velocity = [vx, vy, vz];
            for component in velocity {
                if !component.is_finite() || component.abs() > MAX_ABS_VELOCITY {
                    return Err(TissueError::OutOfRange("velocity"));
                }
            }
            let next = [
                self.positions[i][0] + velocity[0] * dt,
                self.positions[i][1] + velocity[1] * dt,
                self.positions[i][2] + velocity[2] * dt,
            ];
            self.positions[i] = ensure_bounded_vec3(next, "position")?;
            self.velocities[i] = velocity;
        }

        // Constraints (PBD-style position projection, fixed order for determinism).
        let iterations = self.constraint_iterations;
        for _ in 0..iterations {
            self.solve_distance_constraints()?;
            if !self.triangles.is_empty() && self.area_stiffness > 0.0 {
                self.solve_area_constraints()?;
            }
        }

        self.last_max_stretch = self.compute_max_stretch()?;
        self.last_area_error = self.compute_max_area_error()?;
        self.step_count = self.step_count.saturating_add(1);
        self.validate_state("step")?;
        Ok(())
    }

    fn solve_distance_constraints(&mut self) -> Result<(), TissueError> {
        for i in 0..self.links.len() {
            let a = self.links[i].a;
            let b = self.links[i].b;
            let pa = self.positions[a];
            let pb = self.positions[b];
            let delta = sub3(pb, pa);
            let len = norm3(delta);
            if !len.is_finite() {
                return Err(TissueError::NonFinite("constraint.length"));
            }
            if len <= 1.0e-8 {
                continue;
            }
            let rest = self.rest_lengths[i];
            let diff = (len - rest) / len;
            let w_a = self.inv_masses[a];
            let w_b = self.inv_masses[b];
            let w_sum = w_a + w_b;
            if w_sum <= 0.0 {
                continue;
            }
            let stiffness = self.distance_stiffness;
            let offset = scale3(delta, stiffness * diff);
            if w_a > 0.0 {
                let next_a = add3(pa, scale3(offset, w_a / w_sum));
                self.positions[a] = ensure_bounded_vec3(next_a, "position")?;
            }
            if w_b > 0.0 {
                let next_b = sub3(pb, scale3(offset, w_b / w_sum));
                self.positions[b] = ensure_bounded_vec3(next_b, "position")?;
            }
        }
        Ok(())
    }

    fn solve_area_constraints(&mut self) -> Result<(), TissueError> {
        for i in 0..self.triangles.len() {
            let tri = self.triangles[i];
            let a = tri.a;
            let b = tri.b;
            let c = tri.c;
            let pa = self.positions[a];
            let pb = self.positions[b];
            let pc = self.positions[c];
            let ab = sub3(pb, pa);
            let ac = sub3(pc, pa);
            let cross = cross3(ab, ac);
            let cross_len = norm3(cross);
            if !cross_len.is_finite() {
                return Err(TissueError::NonFinite("constraint.area_cross"));
            }
            if cross_len <= 1.0e-8 {
                continue;
            }
            let area = 0.5 * cross_len;
            let rest = self.rest_areas[i];
            let area_error = area - rest;
            let n = scale3(cross, 1.0 / cross_len);

            // Gradient of area with respect to points for triangle (a,b,c):
            // grad_a = 0.5 * cross(c-b, n), grad_b = 0.5 * cross(a-c, n), grad_c = 0.5 * cross(b-a, n)
            let grad_a = scale3(cross3(sub3(pc, pb), n), 0.5);
            let grad_b = scale3(cross3(sub3(pa, pc), n), 0.5);
            let grad_c = scale3(cross3(sub3(pb, pa), n), 0.5);

            let w_a = self.inv_masses[a];
            let w_b = self.inv_masses[b];
            let w_c = self.inv_masses[c];
            let denom = w_a * dot3(grad_a, grad_a)
                + w_b * dot3(grad_b, grad_b)
                + w_c * dot3(grad_c, grad_c);
            if !denom.is_finite() {
                return Err(TissueError::NonFinite("constraint.area_denom"));
            }
            if denom <= 1.0e-12 {
                continue;
            }
            let scale = (self.area_stiffness * area_error) / denom;
            if !scale.is_finite() {
                return Err(TissueError::NonFinite("constraint.area_scale"));
            }
            if w_a > 0.0 {
                let next = sub3(pa, scale3(grad_a, scale * w_a));
                self.positions[a] = ensure_bounded_vec3(next, "position")?;
            }
            if w_b > 0.0 {
                let next = sub3(pb, scale3(grad_b, scale * w_b));
                self.positions[b] = ensure_bounded_vec3(next, "position")?;
            }
            if w_c > 0.0 {
                let next = sub3(pc, scale3(grad_c, scale * w_c));
                self.positions[c] = ensure_bounded_vec3(next, "position")?;
            }
        }
        Ok(())
    }

    fn compute_max_stretch(&self) -> Result<f32, TissueError> {
        let mut max_stretch = 1.0_f32;
        for i in 0..self.links.len() {
            let a = self.links[i].a;
            let b = self.links[i].b;
            let len = distance3(self.positions[a], self.positions[b]);
            let rest = self.rest_lengths[i];
            if !len.is_finite() || !rest.is_finite() || rest <= MIN_LINK_LENGTH {
                return Err(TissueError::NonFinite("stretch"));
            }
            let stretch = len / rest;
            if !stretch.is_finite() {
                return Err(TissueError::NonFinite("stretch"));
            }
            if stretch > max_stretch {
                max_stretch = stretch;
            }
        }
        ensure_finite(max_stretch, "stretch")
    }

    fn compute_max_area_error(&self) -> Result<f32, TissueError> {
        let mut max_error = 0.0_f32;
        for i in 0..self.triangles.len() {
            let tri = self.triangles[i];
            let area = triangle_area(
                self.positions[tri.a],
                self.positions[tri.b],
                self.positions[tri.c],
            );
            let rest = self.rest_areas[i];
            if !area.is_finite() || !rest.is_finite() || rest <= MIN_TRIANGLE_AREA {
                return Err(TissueError::NonFinite("area_error"));
            }
            let rel = ((area - rest) / rest).abs();
            if !rel.is_finite() {
                return Err(TissueError::NonFinite("area_error"));
            }
            if rel > max_error {
                max_error = rel;
            }
        }
        ensure_finite(max_error, "area_error")
    }

    fn validate_state(&self, ctx: &'static str) -> Result<(), TissueError> {
        if self.positions.len() != self.velocities.len()
            || self.positions.len() != self.masses.len()
            || self.positions.len() != self.inv_masses.len()
            || self.positions.len() != self.pinned.len()
            || self.positions.len() != self.scratch_positions.len()
        {
            return Err(TissueError::InvalidConfig(ctx));
        }
        for i in 0..self.positions.len() {
            let pos = ensure_bounded_vec3(self.positions[i], "position")?;
            let vel = ensure_finite_vec3(self.velocities[i], "velocity")?;
            for component in vel {
                if component.abs() > MAX_ABS_VELOCITY {
                    return Err(TissueError::OutOfRange("velocity"));
                }
            }
            ensure_finite(self.masses[i], "mass")?;
            ensure_finite(self.inv_masses[i], "inv_mass")?;
            if self.pinned[i] {
                if self.inv_masses[i] != 0.0 {
                    return Err(TissueError::InvalidConfig("pinned inv_mass must be zero"));
                }
                if vel != [0.0, 0.0, 0.0] {
                    return Err(TissueError::InvalidConfig("pinned velocity must be zero"));
                }
            } else if self.inv_masses[i] <= 0.0 {
                return Err(TissueError::InvalidConfig(
                    "dynamic inv_mass must be positive",
                ));
            }
            let _ = pos;
        }
        if !self.last_max_stretch.is_finite() || self.last_max_stretch < 0.0 {
            return Err(TissueError::NonFinite("last_max_stretch"));
        }
        if !self.last_area_error.is_finite() || self.last_area_error < 0.0 {
            return Err(TissueError::NonFinite("last_area_error"));
        }
        Ok(())
    }

    /// Apply a local/global CGA conformal deformer.
    ///
    /// The deformer uses a CGA versor and `cga::transform_point` to transform
    /// nodes, with linear falloff inside `radius` and clamped displacement.
    /// `radius <= 0` means global influence. This method is transactional: on
    /// error the simulation state is unchanged.
    pub fn apply_cga_deformer(&mut self, deformer: &CgaDeformer) -> Result<usize, TissueError> {
        deformer.validate()?;
        if deformer.radius > 0.0 {
            // Validate the local influence region via CGA sphere construction.
            let _region = cga::sphere(deformer.center, deformer.radius)?;
        }

        let mut affected = 0_usize;
        for i in 0..self.positions.len() {
            let current = self.positions[i];
            self.scratch_positions[i] = current;
            if self.pinned[i] {
                continue;
            }

            let dist = distance3(current, deformer.center);
            if !dist.is_finite() {
                return Err(TissueError::NonFinite("deformer.distance"));
            }
            let weight = if deformer.radius <= 0.0 {
                deformer.strength
            } else if dist > deformer.radius {
                0.0
            } else {
                let falloff = 1.0 - (dist / deformer.radius);
                deformer.strength * clamp_f32(falloff, 0.0, 1.0)
            };

            if weight <= 0.0 {
                continue;
            }

            let cp = cga::point(current[0], current[1], current[2])?;
            let transformed = cga::transform_point(&deformer.versor, &cp)?;
            let target = cga::extract_point(&transformed)?;
            let target = ensure_bounded_vec3(target, "deformer.target")?;

            let mut displacement = sub3(lerp3(current, target, weight), current);
            let disp_len = norm3(displacement);
            if !disp_len.is_finite() {
                return Err(TissueError::NonFinite("deformer.displacement"));
            }
            if disp_len > deformer.max_displacement {
                if disp_len <= 1.0e-12 {
                    displacement = [0.0, 0.0, 0.0];
                } else {
                    displacement = scale3(displacement, deformer.max_displacement / disp_len);
                }
            }
            let next = add3(current, displacement);
            let next = ensure_bounded_vec3(next, "deformer.position")?;
            self.scratch_positions[i] = next;
            affected = affected.saturating_add(1);
        }

        // Commit only after all nodes were processed successfully.
        for i in 0..self.positions.len() {
            let next = self.scratch_positions[i];
            if next != self.positions[i] {
                self.positions[i] = next;
                // A deformer is an external positional edit; reset local velocity
                // to keep the next integration deterministic and avoid impulses.
                self.velocities[i] = [0.0, 0.0, 0.0];
            }
        }
        self.last_max_stretch = self.compute_max_stretch()?;
        self.last_area_error = self.compute_max_area_error()?;
        self.validate_state("apply_cga_deformer")?;
        Ok(affected)
    }
}

/// Build a rectangular cloth/grid tissue in the XY plane.
///
/// The grid has `cols * rows` nodes, structural/shear links, and two triangles
/// per quad. The top row is pinned when `pin_top_row` is true.
#[allow(clippy::too_many_arguments)]
pub fn build_grid_tissue(
    cols: usize,
    rows: usize,
    spacing: f32,
    mass: f32,
    pin_top_row: bool,
    gravity: [f32; 3],
    dt_seconds: f32,
    constraint_iterations: u32,
) -> Result<TissueSim, TissueError> {
    if cols < 2 || rows < 2 {
        return Err(TissueError::InvalidConfig(
            "grid requires cols>=2 and rows>=2",
        ));
    }
    ensure_finite(spacing, "grid.spacing")?;
    if spacing <= 0.0 || spacing > 1000.0 {
        return Err(TissueError::OutOfRange("grid.spacing"));
    }

    let mut nodes = Vec::with_capacity(cols * rows);
    for y in 0..rows {
        for x in 0..cols {
            let pos = [x as f32 * spacing, -(y as f32 * spacing), 0.0];
            let pinned_node = pin_top_row && y == 0;
            nodes.push(TissueNode::new(pos, mass, pinned_node)?);
        }
    }

    let mut links = Vec::new();
    let mut triangles = Vec::new();
    for y in 0..rows {
        for x in 0..cols {
            let idx = y * cols + x;
            if x + 1 < cols {
                links.push(TissueLink::new(idx, idx + 1));
            }
            if y + 1 < rows {
                links.push(TissueLink::new(idx, idx + cols));
            }
            if x + 1 < cols && y + 1 < rows {
                // Shear links for stability.
                links.push(TissueLink::new(idx, idx + cols + 1));
                links.push(TissueLink::new(idx + 1, idx + cols));
                let a = idx;
                let b = idx + 1;
                let c = idx + cols;
                let d = idx + cols + 1;
                triangles.push(TissueTriangle::new(a, c, b));
                triangles.push(TissueTriangle::new(b, c, d));
            }
        }
    }

    let config = TissueConfig {
        nodes,
        links,
        triangles,
        gravity,
        damping: 0.985,
        dt_seconds,
        constraint_iterations,
        distance_stiffness: 0.85,
        area_stiffness: 0.15,
        max_stretch_ratio: 4.0,
        max_steps: MAX_TISSUE_STEPS,
    };
    TissueSim::new(config)
}

/// Build a UV-sphere tissue (closed surface) with distance and area constraints.
///
/// The mesh is suitable for signed-volume drift checks.
pub fn build_uv_sphere_tissue(
    segments: usize,
    rings: usize,
    radius: f32,
    mass: f32,
    gravity: [f32; 3],
    dt_seconds: f32,
    constraint_iterations: u32,
) -> Result<TissueSim, TissueError> {
    if segments < 3 || rings < 2 {
        return Err(TissueError::InvalidConfig(
            "sphere requires segments>=3 and rings>=2",
        ));
    }
    ensure_finite(radius, "sphere.radius")?;
    if radius <= 0.0 || radius > 10_000.0 {
        return Err(TissueError::OutOfRange("sphere.radius"));
    }

    let mut nodes = Vec::new();
    // Top pole.
    nodes.push(TissueNode::new([0.0, radius, 0.0], mass, false)?);
    // Middle rings.
    for ring in 1..rings {
        let v = ring as f32 / rings as f32;
        let phi = core::f32::consts::PI * v;
        let y = radius * phi.cos();
        let r = radius * phi.sin();
        for seg in 0..segments {
            let u = seg as f32 / segments as f32;
            let theta = core::f32::consts::TAU * u;
            let x = r * theta.cos();
            let z = r * theta.sin();
            nodes.push(TissueNode::new([x, y, z], mass, false)?);
        }
    }
    // Bottom pole.
    nodes.push(TissueNode::new([0.0, -radius, 0.0], mass, false)?);

    let mut links = Vec::new();
    let mut triangles = Vec::new();

    let top = 0_usize;
    let bottom = nodes.len() - 1;
    let ring_start = 1_usize;

    let ring_index = |ring: usize, seg: usize| -> usize {
        ring_start + (ring - 1) * segments + (seg % segments)
    };

    // Top cap.
    for seg in 0..segments {
        let a = top;
        let b = ring_index(1, seg);
        let c = ring_index(1, seg + 1);
        links.push(TissueLink::new(a, b));
        links.push(TissueLink::new(b, c));
        triangles.push(TissueTriangle::new(a, b, c));
    }

    // Middle quads.
    for ring in 1..(rings - 1) {
        for seg in 0..segments {
            let a = ring_index(ring, seg);
            let b = ring_index(ring, seg + 1);
            let c = ring_index(ring + 1, seg);
            let d = ring_index(ring + 1, seg + 1);
            links.push(TissueLink::new(a, c));
            links.push(TissueLink::new(a, b));
            links.push(TissueLink::new(a, d));
            triangles.push(TissueTriangle::new(a, c, b));
            triangles.push(TissueTriangle::new(b, c, d));
        }
    }

    // Bottom cap.
    let last_ring = rings - 1;
    for seg in 0..segments {
        let a = ring_index(last_ring, seg);
        let b = ring_index(last_ring, seg + 1);
        let c = bottom;
        links.push(TissueLink::new(a, c));
        if last_ring == 1 {
            // link already added
        }
        links.push(TissueLink::new(a, b));
        triangles.push(TissueTriangle::new(a, c, b));
    }

    // Deduplicate links deterministically (small N for prototype).
    let mut deduped: Vec<TissueLink> = Vec::with_capacity(links.len());
    for link in links {
        let (min_i, max_i) = if link.a <= link.b {
            (link.a, link.b)
        } else {
            (link.b, link.a)
        };
        let normalized = TissueLink::new(min_i, max_i);
        let mut exists = false;
        for existing in &deduped {
            if existing.a == normalized.a && existing.b == normalized.b {
                exists = true;
                break;
            }
        }
        if !exists {
            deduped.push(normalized);
        }
    }

    let config = TissueConfig {
        nodes,
        links: deduped,
        triangles,
        gravity,
        damping: 0.995,
        dt_seconds,
        constraint_iterations,
        distance_stiffness: 0.9,
        area_stiffness: 0.2,
        max_stretch_ratio: 6.0,
        max_steps: MAX_TISSUE_STEPS,
    };
    TissueSim::new(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn vec3_close(a: [f32; 3], b: [f32; 3], eps: f32) -> bool {
        approx_eq(a[0], b[0], eps) && approx_eq(a[1], b[1], eps) && approx_eq(a[2], b[2], eps)
    }

    fn run_steps(sim: &mut TissueSim, steps: u32) -> Result<(), TissueError> {
        for _ in 0..steps {
            sim.step()?;
        }
        Ok(())
    }

    fn assert_state_finite(sim: &TissueSim) {
        for p in sim.positions() {
            assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
        }
        for v in sim.velocities() {
            assert!(v[0].is_finite() && v[1].is_finite() && v[2].is_finite());
        }
    }

    #[test]
    fn grid_config_is_valid_and_deterministic() {
        let mut a = build_grid_tissue(6, 5, 0.2, 1.0, true, [0.0, -9.81, 0.0], 1.0 / 120.0, 8)
            .expect("grid a");
        let mut b = build_grid_tissue(6, 5, 0.2, 1.0, true, [0.0, -9.81, 0.0], 1.0 / 120.0, 8)
            .expect("grid b");
        run_steps(&mut a, 60).expect("steps a");
        run_steps(&mut b, 60).expect("steps b");
        assert_eq!(a.positions(), b.positions());
        assert_eq!(a.velocities(), b.velocities());
        assert_eq!(a.determinism_hash(), b.determinism_hash());
        assert_eq!(a.step_count(), 60);
        assert_state_finite(&a);
    }

    #[test]
    fn typed_errors_limits_and_nan_are_rejected() {
        let bad_mass = TissueNode::new([0.0, 0.0, 0.0], f32::NAN, false).unwrap_err();
        assert!(matches!(bad_mass, TissueError::NonFinite("node.mass")));

        let bad_node = TissueNode::new([f32::INFINITY, 0.0, 0.0], 1.0, false).unwrap_err();
        assert!(matches!(bad_node, TissueError::NonFinite("node.position")));

        let config = TissueConfig {
            nodes: vec![
                TissueNode::new([0.0, 0.0, 0.0], 1.0, false).expect("n0"),
                TissueNode::new([1.0, 0.0, 0.0], 1.0, false).expect("n1"),
            ],
            links: vec![TissueLink::new(0, 2)],
            triangles: Vec::new(),
            gravity: [0.0, -9.81, 0.0],
            damping: 0.99,
            dt_seconds: 1.0 / 60.0,
            constraint_iterations: 4,
            distance_stiffness: 0.8,
            area_stiffness: 0.0,
            max_stretch_ratio: 4.0,
            max_steps: 10,
        };
        let err = TissueSim::new(config).unwrap_err();
        assert!(matches!(
            err,
            TissueError::InvalidIndex { kind: "link.b", .. }
        ));

        let mut sim =
            build_grid_tissue(2, 2, 1.0, 1.0, false, [0.0, 0.0, 0.0], 1.0 / 60.0, 2).expect("sim");
        sim.max_steps = 1;
        sim.step().expect("first");
        let limit = sim.step().unwrap_err();
        assert!(matches!(
            limit,
            TissueError::LimitExceeded {
                resource: "steps",
                ..
            }
        ));

        let bad_cfg = TissueConfig {
            nodes: vec![TissueNode::new([0.0, 0.0, 0.0], 1.0, false).expect("n")],
            links: Vec::new(),
            triangles: Vec::new(),
            gravity: [0.0, f32::NAN, 0.0],
            damping: 0.9,
            dt_seconds: 1.0 / 60.0,
            constraint_iterations: 1,
            distance_stiffness: 0.5,
            area_stiffness: 0.0,
            max_stretch_ratio: 2.0,
            max_steps: 1,
        };
        let err = bad_cfg.validate().unwrap_err();
        assert!(matches!(err, TissueError::NonFinite("gravity")));
    }

    #[test]
    fn cga_rotator_preserves_shape_and_local_deformer_is_bounded() {
        let mut sim = build_grid_tissue(7, 7, 0.1, 1.0, false, [0.0, 0.0, 0.0], 1.0 / 120.0, 6)
            .expect("grid");
        let before = sim.positions().to_vec();

        // Rigid rotation around center should preserve pairwise distances (shape).
        let center = [0.3, -0.3, 0.0];
        let deformer = rotator_deformer(
            center,
            [0.0, 0.0, 1.0],
            core::f32::consts::FRAC_PI_4,
            0.0,
            1.0,
            10.0,
        )
        .expect("rotator");
        let affected = sim.apply_cga_deformer(&deformer).expect("apply");
        assert_eq!(affected, before.len());
        let after = sim.positions().to_vec();

        let pairs = [(0usize, 1usize), (0, 8), (8, 9), (10, 20), (3, 30)];
        for (i, j) in pairs {
            let d0 = distance3(before[i], before[j]);
            let d1 = distance3(after[i], after[j]);
            assert!(approx_eq(d0, d1, 1.0e-3), "distance changed: {d0} vs {d1}");
        }
        // Dot product / angle preservation on a local triangle.
        let (a, b, c) = (0usize, 1usize, 7usize);
        let ab0 = sub3(before[b], before[a]);
        let ac0 = sub3(before[c], before[a]);
        let ab1 = sub3(after[b], after[a]);
        let ac1 = sub3(after[c], after[a]);
        let dot0 = dot3(ab0, ac0) / (norm3(ab0) * norm3(ac0));
        let dot1 = dot3(ab1, ac1) / (norm3(ab1) * norm3(ac1));
        assert!(
            approx_eq(dot0, dot1, 1.0e-3),
            "angle changed: {dot0} vs {dot1}"
        );

        // Local deformer changes region near center and keeps far points unchanged.
        let mut local = build_grid_tissue(7, 7, 0.1, 1.0, false, [0.0, 0.0, 0.0], 1.0 / 120.0, 6)
            .expect("grid");
        let base = local.positions().to_vec();
        let local_def = dilator_deformer(center, 1.4, 0.22, 1.0, 0.05).expect("dilator");
        let changed = local.apply_cga_deformer(&local_def).expect("local");
        assert!(changed > 0);
        let mut near_changed = false;
        let mut far_changed = false;
        for i in 0..base.len() {
            let d = distance3(base[i], center);
            let moved = !vec3_close(base[i], local.positions()[i], 1.0e-6);
            if d <= 0.15 {
                near_changed |= moved;
            }
            if d >= 0.45 {
                far_changed |= moved;
            }
        }
        assert!(near_changed, "near region should change");
        assert!(!far_changed, "far region must remain unchanged");
    }

    #[test]
    fn constraints_keep_stretch_bounded() {
        let mut sim = build_grid_tissue(8, 8, 0.1, 1.0, true, [0.0, -9.81, 0.0], 1.0 / 90.0, 10)
            .expect("grid");
        run_steps(&mut sim, 180).expect("steps");
        let stats = sim.stats();
        assert!(
            stats.max_stretch < 2.5,
            "stretch too large: {}",
            stats.max_stretch
        );
        assert!(
            stats.max_area_error < 2.0,
            "area error too large: {}",
            stats.max_area_error
        );
        assert_state_finite(&sim);
    }

    #[test]
    fn closed_sphere_volume_and_energy_drift_are_bounded() {
        let mut sim = build_uv_sphere_tissue(10, 6, 1.0, 1.0, [0.0, 0.0, 0.0], 1.0 / 120.0, 10)
            .expect("sphere");
        let e0 = sim.energies().expect("e0");
        let v0 = e0.signed_volume;
        run_steps(&mut sim, 240).expect("steps");
        let e1 = sim.energies().expect("e1");
        let volume_drift = ((e1.signed_volume - v0) / v0.abs().max(1.0e-6)).abs();
        assert!(
            volume_drift < 0.10,
            "volume drift too large: {volume_drift}"
        );
        assert!(e1.kinetic < 0.2, "kinetic energy drifted: {}", e1.kinetic);
        assert!(
            e1.spring_potential < 0.5,
            "spring energy drifted: {}",
            e1.spring_potential
        );
        assert_state_finite(&sim);
    }

    #[test]
    fn step_keeps_preallocated_buffer_capacities() {
        let mut sim =
            build_grid_tissue(6, 6, 0.1, 1.0, true, [0.0, -3.0, 0.0], 1.0 / 60.0, 6).expect("grid");
        let p_cap = sim.positions.capacity();
        let v_cap = sim.velocities.capacity();
        let s_cap = sim.scratch_positions.capacity();
        let deformer = translator_deformer([0.0, 0.01, 0.0], [0.2, -0.2, 0.0], 0.3, 0.5, 0.05)
            .expect("deformer");
        for _ in 0..120 {
            sim.step().expect("step");
            let _ = sim.apply_cga_deformer(&deformer).expect("deform");
        }
        assert_eq!(sim.positions.capacity(), p_cap);
        assert_eq!(sim.velocities.capacity(), v_cap);
        assert_eq!(sim.scratch_positions.capacity(), s_cap);
    }

    #[test]
    fn snapshot_restore_roundtrip() {
        let mut sim = build_grid_tissue(5, 5, 0.1, 1.0, true, [0.0, -9.81, 0.0], 1.0 / 60.0, 6)
            .expect("grid");
        run_steps(&mut sim, 25).expect("steps");
        let snap = sim.snapshot();
        run_steps(&mut sim, 10).expect("more steps");
        sim.restore(&snap).expect("restore");
        let mut fresh = build_grid_tissue(5, 5, 0.1, 1.0, true, [0.0, -9.81, 0.0], 1.0 / 60.0, 6)
            .expect("fresh");
        run_steps(&mut fresh, 25).expect("fresh steps");
        assert_eq!(sim.positions(), fresh.positions());
        assert_eq!(sim.velocities(), fresh.velocities());
        assert_eq!(sim.determinism_hash(), fresh.determinism_hash());
    }

    #[test]
    fn benchmark_smoke_fixed_workload() {
        let mut sim = build_grid_tissue(10, 10, 0.05, 1.0, true, [0.0, -9.81, 0.0], 1.0 / 120.0, 8)
            .expect("grid");
        let deformer = rotator_deformer([0.25, -0.25, 0.0], [0.0, 1.0, 0.0], 0.05, 0.25, 0.8, 0.02)
            .expect("deformer");
        run_steps(&mut sim, 100).expect("steps");
        let affected = sim.apply_cga_deformer(&deformer).expect("apply");
        assert!(affected > 0);
        let stats = sim.stats();
        let energies = sim.energies().expect("energies");
        assert!(stats.max_stretch.is_finite());
        assert!(energies.total_mechanical.is_finite());
        assert_state_finite(&sim);
    }
}
