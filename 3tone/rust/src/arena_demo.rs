//! Deterministic 3D arena game logic for the DEMO-002 playable demo.
//!
//! This module is a pure, headless simulation: it never reads wall-clock time,
//! never spawns threads, never allocates in [`ArenaRun::step`], and uses only
//! fixed-size arrays plus the engine's own `PGA3D` primitives from [`crate::ga`].
//!
//! # Mechanics
//!
//! The player controls a ship on the `XZ` arena plane (the `Y` coordinate is
//! fixed at [`PLAYER_Y`] = `0.6` world units), collects energy orbs, avoids
//! moving mines, and tries to reach [`TARGET_SCORE`] before the round timer
//! expires or all lives are lost.
//!
//! # Axes and geometry
//!
//! - `+X` is right and `+Z` is toward the viewer (positive `move_z` increases
//!   the player's `Z` coordinate); `+Y` is up.
//! - All entity positions are canonical `PGA3D` point trivectors
//!   ([`Pga3d::point`]) at a fixed height: player [`PLAYER_Y`], orbs
//!   [`ORB_Y`], hazards [`HAZARD_Y`] (all `0.6`). Distances are `PGA3D`
//!   trivector differences: `d(A, B) = |A - B|` via [`Pga3d::sub`] and
//!   [`Pga3d::norm_squared`]; for canonical points the homogeneous `w = 1`
//!   coefficients cancel, so this equals the Euclidean distance.
//! - The arena is the disk of radius [`ARENA_RADIUS`] around the origin in the
//!   `XZ` plane. The player's *center* is clamped to radius `ARENA_RADIUS`.
//!   Hazards keep their centers inside [`HAZARD_BOUND_RADIUS`] =
//!   `ARENA_RADIUS - HAZARD_RADIUS`, so the whole hazard body stays inside.
//!
//! # Step contract and update order
//!
//! [`ArenaRun::step`] validates `dt` and input **before** checking the phase:
//!
//! - `dt` must be finite, `> 0`, and `<= MAX_DELTA_TIME` (0.1 s), otherwise
//!   [`ArenaError::InvalidDeltaTime`] is returned.
//! - `move_x` and `move_z` must be finite, otherwise
//!   [`ArenaError::InvalidInput`] is returned. Finite components are clamped
//!   to `-1..=1`; if the resulting `(move_x, move_z)` length exceeds `1` it is
//!   normalised to length `1`, so diagonal input never exceeds walk speed.
//! - If the phase is not [`ArenaPhase::Running`], a valid call is a no-op
//!   returning `Ok(())`: state, timer, and step counter are unchanged.
//! - Validation and simulation are transactional: errors never mutate state.
//!
//! For a running step the following phases execute in this exact order:
//!
//! 1. **Cooldown**: `cooldown = max(0, cooldown - dt)` (values within
//!    `1e-6` s of zero snap to `0`).
//! 2. **Player movement**: target velocity is
//!    `direction * PLAYER_SPEED * (boost ? BOOST_MULTIPLIER : 1.0)` and is
//!    assigned directly (`velocity = target_velocity`, no inertia). The player
//!    moves by `Motor::translation(dx, 0, dz)` applied with
//!    [`Motor::apply_point`] to `(x, PLAYER_Y, z)`; `Y` stays fixed. If the
//!    new radial distance exceeds `ARENA_RADIUS`, position is projected onto
//!    the circle (`x, z *= ARENA_RADIUS / r`); velocity is left as the input
//!    target, so the player slides along the boundary.
//! 3. **Orb collection**: orbs are visited in index order. If the `PGA3D`
//!    distance between player and orb is `<= PLAYER_RADIUS + ORB_RADIUS`,
//!    `score` increases by `1` (checked, capped at `TARGET_SCORE`) and the orb
//!    is respawned deterministically via the run's LCG. When `score` reaches
//!    `TARGET_SCORE`, the phase becomes [`ArenaPhase::Won`], the remaining
//!    orbs are skipped, and hazard/dt checks below are skipped except for the
//!    timer advance.
//! 4. **Hazards** (only while still `Running`): each hazard moves in index
//!    order by `Motor::translation(vx * dt, 0, vz * dt)` applied to its point.
//!    If its radial distance from the origin exceeds `HAZARD_BOUND_RADIUS`,
//!    its velocity is reflected across the outward radial normal
//!    `n = (x / r, z / r)` as `v' = v - 2 * (v . n) * n` and its position is
//!    projected onto the boundary circle. After moving, if `cooldown <= 0`
//!    and the `PGA3D` distance to the player is
//!    `<= PLAYER_RADIUS + HAZARD_RADIUS`, then `lives -= 1` (saturating),
//!    the player is returned to the center with zero velocity, and `cooldown`
//!    is set to [`HIT_COOLDOWN`]. Because the cooldown is checked again for
//!    every hazard, multiple hazards cannot remove more than one life in the
//!    same step. When `lives == 0` the phase becomes [`ArenaPhase::Lost`] and
//!    the hazard loop stops.
//! 5. **Timer**: every step that started `Running` advances `elapsed += dt`
//!    and `time_left = max(0, time_left - dt)` (checked). If the phase is
//!    still `Running` and `time_left <= 0`, the phase becomes
//!    [`ArenaPhase::Lost`]. A win in phase 3 is never overridden by the timer.
//! 6. **Commit**: `steps` is incremented (checked) and the new state is
//!    committed.
//!
//! # Deterministic RNG and placement
//!
//! No `RandomState`, OS entropy, or clocks are used. Each run owns a 64-bit
//! LCG state initialised to `seed ^ 0x9E37_79B9_7F4A_7C15`, advanced as
//! `state = state * 6_364_136_223_846_793_005 + 1_442_695_040_888_963_407`
//! (wrapping). A uniform `f32` in `[0, 1)` is produced from the top 24 bits:
//! `(state >> 40) / 2^24`.
//!
//! - Initial orbs are spawned first (indices `0..ORB_COUNT`), then hazards
//!   (`0..HAZARD_COUNT`). Each spawn draws a random point on a disk of radius
//!   `ARENA_RADIUS - radius - SPAWN_EDGE_MARGIN` (angle first, then radius with
//!   `sqrt` for area uniformity), rejecting candidates that are closer than
//!   `PLAYER_RADIUS + other_radius + SPAWN_CLEARANCE` to the player or closer
//!   than `2 * other_radius + SPAWN_CLEARANCE` to an already placed entity.
//!   After `SPAWN_MAX_ATTEMPTS` failed draws a deterministic ring fallback
//!   (evenly spaced slots, offset by entity index) is scanned; the fallback
//!   prefers full separation, then player separation, then the last ring slot.
//!   Fallback guarantees staying inside the arena.
//! - A hazard's direction is drawn as a uniform angle and its velocity is
//!   `HAZARD_SPEED * (cos(angle), sin(angle))` in `(vx, vz)`.
//! - Orb respawn on collection uses the same rejection/fallback routine with
//!   the collected orb's index as ring offset and skips the collected slot.

use crate::ga::{GaError, Motor, Pga3d};
use std::fmt;

/// Arena disk radius in world units on the `XZ` plane.
pub const ARENA_RADIUS: f32 = 8.0;
/// Maximum player speed in world units per second without boost.
pub const PLAYER_SPEED: f32 = 6.0;
/// Speed multiplier applied while [`ArenaInput::boost`] is `true`.
pub const BOOST_MULTIPLIER: f32 = 1.6;
/// Player collision radius in world units.
pub const PLAYER_RADIUS: f32 = 0.55;
/// Orb collision radius in world units.
pub const ORB_RADIUS: f32 = 0.6;
/// Hazard collision radius in world units.
pub const HAZARD_RADIUS: f32 = 0.65;
/// Number of orbs present in a run (fixed-size array, no allocation).
pub const ORB_COUNT: usize = 6;
/// Number of hazards present in a run (fixed-size array, no allocation).
pub const HAZARD_COUNT: usize = 4;
/// Score required to win the round.
pub const TARGET_SCORE: u32 = 10;
/// Lives at the start of a round.
pub const START_LIVES: u32 = 3;
/// Round duration in seconds.
pub const ROUND_TIME: f32 = 45.0;
/// Largest accepted simulation step in seconds (`0 < dt <= 0.1`).
pub const MAX_DELTA_TIME: f32 = 0.1;
/// Fixed `Y` coordinate of the player's canonical point.
pub const PLAYER_Y: f32 = 0.6;
/// Fixed `Y` coordinate of orb canonical points.
pub const ORB_Y: f32 = 0.6;
/// Fixed `Y` coordinate of hazard canonical points.
pub const HAZARD_Y: f32 = 0.6;
/// Hazard speed in world units per second.
pub const HAZARD_SPEED: f32 = 2.2;
/// Maximum radial distance of a hazard center; keeps the hazard body inside
/// the arena (`ARENA_RADIUS - HAZARD_RADIUS`).
pub const HAZARD_BOUND_RADIUS: f32 = ARENA_RADIUS - HAZARD_RADIUS;
/// Invulnerability time in seconds after a hazard hit.
pub const HIT_COOLDOWN: f32 = 1.0;
/// Maximum random placement attempts before the deterministic ring fallback.
pub const SPAWN_MAX_ATTEMPTS: u32 = 32;

const SPAWN_CLEARANCE: f32 = 1.0;
const SPAWN_EDGE_MARGIN: f32 = 0.5;
const ORB_SPAWN_RADIUS: f32 = ARENA_RADIUS - ORB_RADIUS - SPAWN_EDGE_MARGIN;
const HAZARD_SPAWN_RADIUS: f32 = HAZARD_BOUND_RADIUS - SPAWN_EDGE_MARGIN;
const ORB_FALLBACK_SLOTS: usize = 32;
const HAZARD_FALLBACK_SLOTS: usize = 32;
const COOLDOWN_SNAP_EPSILON: f32 = 1e-6;
const SEED_MIX: u64 = 0x9E37_79B9_7F4A_7C15;
const LCG_MULTIPLIER: u64 = 6_364_136_223_846_793_005;
const LCG_INCREMENT: u64 = 1_442_695_040_888_963_407;

/// Lifecycle phase of an [`ArenaRun`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArenaPhase {
    /// The simulation accepts steps and updates state.
    Running,
    /// The target score was reached; further steps are no-ops.
    Won,
    /// Lives or round time ran out; further steps are no-ops.
    Lost,
}

/// Player input for a single simulation step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ArenaInput {
    /// Desired `X` movement in `-1..=1` (finite; clamped in `step`).
    pub move_x: f32,
    /// Desired `Z` movement in `-1..=1` (finite; clamped in `step`).
    pub move_z: f32,
    /// When `true`, speed is multiplied by [`BOOST_MULTIPLIER`].
    pub boost: bool,
}

/// Energy orb collected by the player.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Orb {
    /// Canonical `PGA3D` point at [`ORB_Y`].
    pub position: Pga3d,
}

/// Moving mine that costs a life on contact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hazard {
    /// Canonical `PGA3D` point at [`HAZARD_Y`].
    pub position: Pga3d,
    /// Velocity `(vx, vz)` on the `XZ` plane in world units per second.
    pub velocity: [f32; 2],
}

/// Typed errors returned by [`ArenaRun::step`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArenaError {
    /// A computed scalar or internal value was `NaN` or infinite.
    NonFinite,
    /// `dt` was not finite or was outside `0 < dt <= MAX_DELTA_TIME`.
    InvalidDeltaTime,
    /// An [`ArenaInput`] movement component was `NaN` or infinite.
    InvalidInput,
    /// A finite result exceeded the representable numeric range, or a counter
    /// overflowed.
    NumericOverflow,
    /// An underlying `PGA3D`/`Motor` operation failed.
    Ga(GaError),
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => f.write_str("arena value is NaN or infinite"),
            Self::InvalidDeltaTime => {
                f.write_str("arena delta time must be finite and in (0, 0.1] seconds")
            }
            Self::InvalidInput => f.write_str("arena input contains NaN or infinity"),
            Self::NumericOverflow => f.write_str("arena computation exceeded numeric range"),
            Self::Ga(error) => write!(f, "arena geometric algebra error: {error}"),
        }
    }
}

impl std::error::Error for ArenaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Ga(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GaError> for ArenaError {
    fn from(error: GaError) -> Self {
        Self::Ga(error)
    }
}

/// Complete deterministic state of one arena round.
#[derive(Clone, Debug, PartialEq)]
pub struct ArenaRun {
    phase: ArenaPhase,
    score: u32,
    lives: u32,
    time_left: f32,
    elapsed: f32,
    steps: u64,
    seed: u64,
    rng: u64,
    player_position: Pga3d,
    player_velocity: [f32; 3],
    orbs: [Orb; ORB_COUNT],
    hazards: [Hazard; HAZARD_COUNT],
    cooldown: f32,
}

impl ArenaRun {
    /// Create a fresh running round from `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut rng = seed ^ SEED_MIX;
        let player_position = make_point(0.0, PLAYER_Y, 0.0);
        let mut orbs = [Orb {
            position: Pga3d::zero(),
        }; ORB_COUNT];
        for index in 0..ORB_COUNT {
            orbs[index].position =
                spawn_orb_position(&mut rng, &player_position, &orbs, usize::MAX, index, index);
        }
        let mut hazards = [Hazard {
            position: Pga3d::zero(),
            velocity: [0.0, 0.0],
        }; HAZARD_COUNT];
        for index in 0..HAZARD_COUNT {
            hazards[index] = spawn_hazard(&mut rng, &player_position, &hazards, index, index);
        }
        Self {
            phase: ArenaPhase::Running,
            score: 0,
            lives: START_LIVES,
            time_left: ROUND_TIME,
            elapsed: 0.0,
            steps: 0,
            seed,
            rng,
            player_position,
            player_velocity: [0.0; 3],
            orbs,
            hazards,
            cooldown: 0.0,
        }
    }

    /// Alias for [`ArenaRun::new`] that starts a fresh round from `seed`.
    #[must_use]
    pub fn start(seed: u64) -> Self {
        Self::new(seed)
    }

    /// Reset all state and start a fresh round from `seed`.
    pub fn restart(&mut self, seed: u64) {
        *self = Self::new(seed);
    }

    /// Current lifecycle phase.
    #[must_use]
    pub fn phase(&self) -> ArenaPhase {
        self.phase
    }

    /// Whether the phase is [`ArenaPhase::Running`].
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.phase == ArenaPhase::Running
    }

    /// Current score, never above [`TARGET_SCORE`].
    #[must_use]
    pub fn score(&self) -> u32 {
        self.score
    }

    /// Remaining lives.
    #[must_use]
    pub fn lives(&self) -> u32 {
        self.lives
    }

    /// Remaining round time in seconds, clamped to `>= 0`.
    #[must_use]
    pub fn time_left(&self) -> f32 {
        self.time_left
    }

    /// Score required to win the round ([`TARGET_SCORE`]).
    #[must_use]
    pub fn target_score(&self) -> u32 {
        TARGET_SCORE
    }

    /// Simulated seconds advanced by running steps.
    #[must_use]
    pub fn elapsed(&self) -> f32 {
        self.elapsed
    }

    /// Player position as a canonical `PGA3D` point.
    #[must_use]
    pub fn player_position(&self) -> Pga3d {
        self.player_position
    }

    /// Player velocity `[vx, vy, vz]` in world units per second (`vy == 0`).
    #[must_use]
    pub fn player_velocity(&self) -> [f32; 3] {
        self.player_velocity
    }

    /// Current orb positions in index order.
    #[must_use]
    pub fn orbs(&self) -> &[Orb] {
        &self.orbs
    }

    /// Current hazards in index order.
    #[must_use]
    pub fn hazards(&self) -> &[Hazard] {
        &self.hazards
    }

    /// Seed that initialised the current run.
    #[must_use]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Number of successful running steps committed.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Advance the simulation by `dt` seconds with the given input.
    ///
    /// `dt` and `input` are validated before any no-op check. Valid steps on a
    /// non-running phase return `Ok(())` without changing state. Errors leave
    /// the state untouched.
    pub fn step(&mut self, dt: f32, input: &ArenaInput) -> Result<(), ArenaError> {
        validate_step(dt, input)?;
        if self.phase != ArenaPhase::Running {
            return Ok(());
        }
        let mut next = self.clone();
        next.advance(dt, *input)?;
        *self = next;
        Ok(())
    }

    fn advance(&mut self, dt: f32, input: ArenaInput) -> Result<(), ArenaError> {
        self.cooldown = decrement_cooldown(self.cooldown, dt)?;
        self.player_velocity = target_velocity(input)?;
        self.move_player(dt)?;
        self.collect_orbs()?;
        if self.phase == ArenaPhase::Running {
            self.update_hazards(dt)?;
        }
        self.advance_timer(dt)?;
        self.steps = self
            .steps
            .checked_add(1)
            .ok_or(ArenaError::NumericOverflow)?;
        Ok(())
    }

    fn move_player(&mut self, dt: f32) -> Result<(), ArenaError> {
        let current = self.player_position.extract_point(crate::ga::EPSILON)?;
        let delta_x = checked_f32(f64::from(self.player_velocity[0]) * f64::from(dt))?;
        let delta_z = checked_f32(f64::from(self.player_velocity[2]) * f64::from(dt))?;
        let motor = Motor::translation(delta_x, 0.0, delta_z)?;
        let moved = motor.apply_point([current[0], PLAYER_Y, current[2]])?;
        let mut x = moved[0];
        let mut z = moved[2];
        let candidate = make_point(x, PLAYER_Y, z);
        let origin = make_point(0.0, PLAYER_Y, 0.0);
        let radius = ga_distance(&candidate, &origin)?;
        let arena_radius = f64::from(ARENA_RADIUS);
        if radius > arena_radius {
            let scale = arena_radius / radius;
            x = checked_f32(f64::from(x) * scale)?;
            z = checked_f32(f64::from(z) * scale)?;
        }
        self.player_position = make_point(x, PLAYER_Y, z);
        Ok(())
    }

    fn collect_orbs(&mut self) -> Result<(), ArenaError> {
        let contact = f64::from(PLAYER_RADIUS) + f64::from(ORB_RADIUS);
        for index in 0..ORB_COUNT {
            let orb_position = self.orbs[index].position;
            let distance = ga_distance(&self.player_position, &orb_position)?;
            if distance <= contact {
                self.score = self.score.saturating_add(1).min(TARGET_SCORE);
                let respawn = spawn_orb_position(
                    &mut self.rng,
                    &self.player_position,
                    &self.orbs,
                    index,
                    ORB_COUNT,
                    index,
                );
                self.orbs[index].position = respawn;
                if self.score >= TARGET_SCORE {
                    self.phase = ArenaPhase::Won;
                    break;
                }
            }
        }
        Ok(())
    }

    fn update_hazards(&mut self, dt: f32) -> Result<(), ArenaError> {
        let contact = f64::from(PLAYER_RADIUS) + f64::from(HAZARD_RADIUS);
        let bound = f64::from(HAZARD_BOUND_RADIUS);
        let origin = make_point(0.0, HAZARD_Y, 0.0);
        for index in 0..HAZARD_COUNT {
            let hazard = self.hazards[index];
            let current = hazard.position.extract_point(crate::ga::EPSILON)?;
            let delta_x = checked_f32(f64::from(hazard.velocity[0]) * f64::from(dt))?;
            let delta_z = checked_f32(f64::from(hazard.velocity[1]) * f64::from(dt))?;
            let motor = Motor::translation(delta_x, 0.0, delta_z)?;
            let moved = motor.apply_point([current[0], HAZARD_Y, current[2]])?;
            let mut x = moved[0];
            let mut z = moved[2];
            let mut vx = hazard.velocity[0];
            let mut vz = hazard.velocity[1];
            let candidate = make_point(x, HAZARD_Y, z);
            let radius = ga_distance(&candidate, &origin)?;
            if radius > bound {
                let nx = checked_f32(f64::from(x) / radius)?;
                let nz = checked_f32(f64::from(z) / radius)?;
                let dot = f64::from(vx) * f64::from(nx) + f64::from(vz) * f64::from(nz);
                vx = checked_f32(f64::from(vx) - 2.0 * dot * f64::from(nx))?;
                vz = checked_f32(f64::from(vz) - 2.0 * dot * f64::from(nz))?;
                x = checked_f32(f64::from(nx) * bound)?;
                z = checked_f32(f64::from(nz) * bound)?;
            }
            let new_position = make_point(x, HAZARD_Y, z);
            self.hazards[index] = Hazard {
                position: new_position,
                velocity: [vx, vz],
            };
            if self.cooldown <= 0.0 {
                let distance = ga_distance(&self.player_position, &new_position)?;
                if distance <= contact {
                    self.lives = self.lives.saturating_sub(1);
                    self.player_position = make_point(0.0, PLAYER_Y, 0.0);
                    self.player_velocity = [0.0, 0.0, 0.0];
                    self.cooldown = HIT_COOLDOWN;
                    if self.lives == 0 {
                        self.phase = ArenaPhase::Lost;
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    fn advance_timer(&mut self, dt: f32) -> Result<(), ArenaError> {
        self.elapsed = checked_f32(f64::from(self.elapsed) + f64::from(dt))?;
        let remaining = f64::from(self.time_left) - f64::from(dt);
        self.time_left = if remaining <= 0.0 {
            0.0
        } else {
            checked_f32(remaining)?
        };
        if self.phase == ArenaPhase::Running && self.time_left <= 0.0 {
            self.phase = ArenaPhase::Lost;
        }
        Ok(())
    }
}

fn validate_step(dt: f32, input: &ArenaInput) -> Result<(), ArenaError> {
    if !dt.is_finite() || dt <= 0.0 || dt > MAX_DELTA_TIME {
        return Err(ArenaError::InvalidDeltaTime);
    }
    if !input.move_x.is_finite() || !input.move_z.is_finite() {
        return Err(ArenaError::InvalidInput);
    }
    Ok(())
}

fn target_velocity(input: ArenaInput) -> Result<[f32; 3], ArenaError> {
    let mx = f64::from(input.move_x.clamp(-1.0, 1.0));
    let mz = f64::from(input.move_z.clamp(-1.0, 1.0));
    let length = (mx * mx + mz * mz).sqrt();
    let (dx, dz) = if length > 1.0 {
        (mx / length, mz / length)
    } else {
        (mx, mz)
    };
    let speed = if input.boost {
        f64::from(PLAYER_SPEED) * f64::from(BOOST_MULTIPLIER)
    } else {
        f64::from(PLAYER_SPEED)
    };
    Ok([checked_f32(dx * speed)?, 0.0, checked_f32(dz * speed)?])
}

fn decrement_cooldown(current: f32, dt: f32) -> Result<f32, ArenaError> {
    if current <= 0.0 {
        return Ok(0.0);
    }
    let remaining = f64::from(current) - f64::from(dt);
    if remaining <= f64::from(COOLDOWN_SNAP_EPSILON) {
        Ok(0.0)
    } else {
        checked_f32(remaining)
    }
}

fn checked_f32(value: f64) -> Result<f32, ArenaError> {
    if value.is_nan() {
        return Err(ArenaError::NonFinite);
    }
    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
        return Err(ArenaError::NumericOverflow);
    }
    Ok(value as f32)
}

fn make_point(x: f32, y: f32, z: f32) -> Pga3d {
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Pga3d::zero();
    }
    Pga3d::point(x, y, z).unwrap_or_default()
}

fn ga_distance(a: &Pga3d, b: &Pga3d) -> Result<f64, ArenaError> {
    let difference = a.sub(b)?;
    let distance = difference.norm_squared().sqrt();
    if distance.is_finite() {
        Ok(distance)
    } else {
        Err(ArenaError::NonFinite)
    }
}

fn points_far_enough(a: &Pga3d, b: &Pga3d, minimum: f64) -> bool {
    ga_distance(a, b).is_ok_and(|distance| distance >= minimum)
}

fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(LCG_MULTIPLIER)
        .wrapping_add(LCG_INCREMENT);
    *state
}

fn lcg_unit(state: &mut u64) -> f32 {
    let bits = (lcg_next(state) >> 40) as u32;
    (bits as f32) * (1.0 / 16_777_216.0)
}

fn random_disk_point(rng: &mut u64, max_radius: f32, y: f32) -> Pga3d {
    let angle = lcg_unit(rng) * std::f32::consts::TAU;
    let radius = max_radius * lcg_unit(rng).sqrt();
    make_point(radius * angle.cos(), y, radius * angle.sin())
}

fn fallback_ring_point(slot: usize, slots: usize, radius: f32, y: f32) -> Pga3d {
    let angle = std::f32::consts::TAU * ((slot % slots) as f32 / slots as f32);
    make_point(radius * angle.cos(), y, radius * angle.sin())
}

fn orb_candidate_valid(
    candidate: &Pga3d,
    player: &Pga3d,
    orbs: &[Orb; ORB_COUNT],
    skip_index: usize,
    placed: usize,
) -> bool {
    let player_min = f64::from(PLAYER_RADIUS) + f64::from(ORB_RADIUS) + f64::from(SPAWN_CLEARANCE);
    if !points_far_enough(candidate, player, player_min) {
        return false;
    }
    let orb_min = 2.0 * f64::from(ORB_RADIUS) + f64::from(SPAWN_CLEARANCE);
    for (index, orb) in orbs.iter().enumerate() {
        if index == skip_index || index >= placed {
            continue;
        }
        if !points_far_enough(candidate, &orb.position, orb_min) {
            return false;
        }
    }
    true
}

fn spawn_orb_position(
    rng: &mut u64,
    player: &Pga3d,
    orbs: &[Orb; ORB_COUNT],
    skip_index: usize,
    placed: usize,
    orbit_offset: usize,
) -> Pga3d {
    for _ in 0..SPAWN_MAX_ATTEMPTS {
        let candidate = random_disk_point(rng, ORB_SPAWN_RADIUS, ORB_Y);
        if orb_candidate_valid(&candidate, player, orbs, skip_index, placed) {
            return candidate;
        }
    }
    let ring_radius = ORB_SPAWN_RADIUS * 0.75;
    let mut last = fallback_ring_point(orbit_offset, ORB_FALLBACK_SLOTS, ring_radius, ORB_Y);
    for slot in 0..ORB_FALLBACK_SLOTS {
        let candidate = fallback_ring_point(
            orbit_offset.wrapping_add(slot),
            ORB_FALLBACK_SLOTS,
            ring_radius,
            ORB_Y,
        );
        last = candidate;
        if orb_candidate_valid(&candidate, player, orbs, skip_index, placed) {
            return candidate;
        }
    }
    let player_min = f64::from(PLAYER_RADIUS) + f64::from(ORB_RADIUS) + f64::from(SPAWN_CLEARANCE);
    for slot in 0..ORB_FALLBACK_SLOTS {
        let candidate = fallback_ring_point(
            orbit_offset.wrapping_add(slot),
            ORB_FALLBACK_SLOTS,
            ring_radius,
            ORB_Y,
        );
        last = candidate;
        if points_far_enough(&candidate, player, player_min) {
            return candidate;
        }
    }
    last
}

fn hazard_candidate_valid(
    candidate: &Pga3d,
    player: &Pga3d,
    hazards: &[Hazard; HAZARD_COUNT],
    placed: usize,
) -> bool {
    let player_min =
        f64::from(PLAYER_RADIUS) + f64::from(HAZARD_RADIUS) + f64::from(SPAWN_CLEARANCE);
    if !points_far_enough(candidate, player, player_min) {
        return false;
    }
    let hazard_min = 2.0 * f64::from(HAZARD_RADIUS) + f64::from(SPAWN_CLEARANCE);
    for index in 0..placed {
        if !points_far_enough(candidate, &hazards[index].position, hazard_min) {
            return false;
        }
    }
    true
}

fn random_hazard_velocity(rng: &mut u64) -> [f32; 2] {
    let angle = lcg_unit(rng) * std::f32::consts::TAU;
    [HAZARD_SPEED * angle.cos(), HAZARD_SPEED * angle.sin()]
}

fn spawn_hazard(
    rng: &mut u64,
    player: &Pga3d,
    hazards: &[Hazard; HAZARD_COUNT],
    placed: usize,
    slot_offset: usize,
) -> Hazard {
    for _ in 0..SPAWN_MAX_ATTEMPTS {
        let candidate = random_disk_point(rng, HAZARD_SPAWN_RADIUS, HAZARD_Y);
        if hazard_candidate_valid(&candidate, player, hazards, placed) {
            return Hazard {
                position: candidate,
                velocity: random_hazard_velocity(rng),
            };
        }
    }
    let ring_radius = HAZARD_SPAWN_RADIUS * 0.75;
    let mut last = fallback_ring_point(slot_offset, HAZARD_FALLBACK_SLOTS, ring_radius, HAZARD_Y);
    for slot in 0..HAZARD_FALLBACK_SLOTS {
        let candidate = fallback_ring_point(
            slot_offset.wrapping_add(slot),
            HAZARD_FALLBACK_SLOTS,
            ring_radius,
            HAZARD_Y,
        );
        last = candidate;
        if hazard_candidate_valid(&candidate, player, hazards, placed) {
            return Hazard {
                position: candidate,
                velocity: random_hazard_velocity(rng),
            };
        }
    }
    let player_min =
        f64::from(PLAYER_RADIUS) + f64::from(HAZARD_RADIUS) + f64::from(SPAWN_CLEARANCE);
    for slot in 0..HAZARD_FALLBACK_SLOTS {
        let candidate = fallback_ring_point(
            slot_offset.wrapping_add(slot),
            HAZARD_FALLBACK_SLOTS,
            ring_radius,
            HAZARD_Y,
        );
        last = candidate;
        if points_far_enough(&candidate, player, player_min) {
            return Hazard {
                position: candidate,
                velocity: random_hazard_velocity(rng),
            };
        }
    }
    Hazard {
        position: last,
        velocity: random_hazard_velocity(rng),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga::EPSILON;

    fn point(x: f32, y: f32, z: f32) -> Pga3d {
        Pga3d::point(x, y, z).expect("test point must be finite")
    }

    fn coords(position: Pga3d) -> [f32; 3] {
        position
            .extract_point(EPSILON)
            .expect("canonical point must extract")
    }

    fn distance(a: Pga3d, b: Pga3d) -> f64 {
        ga_distance(&a, &b).expect("test distance must be finite")
    }

    fn assert_close(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}"
        );
    }

    fn isolate(run: &mut ArenaRun) {
        for orb in &mut run.orbs {
            orb.position = point(-7.0, ORB_Y, 0.0);
        }
        for hazard in &mut run.hazards {
            hazard.position = point(-7.0, HAZARD_Y, 0.0);
            hazard.velocity = [0.0, 0.0];
        }
    }

    fn assert_run_finite(run: &ArenaRun) {
        let player = coords(run.player_position());
        assert!(player.iter().all(|value| value.is_finite()));
        assert!(run.player_velocity().iter().all(|value| value.is_finite()));
        assert!(run.time_left().is_finite());
        assert!(run.elapsed().is_finite());
        for orb in run.orbs() {
            let position = coords(orb.position);
            assert!(position.iter().all(|value| value.is_finite()));
        }
        for hazard in run.hazards() {
            let position = coords(hazard.position);
            assert!(position.iter().all(|value| value.is_finite()));
            assert!(hazard.velocity.iter().all(|value| value.is_finite()));
        }
    }

    #[test]
    fn new_starts_valid_finite_round() {
        for seed in [0_u64, 1, 7, 42, 0xDEAD_BEEF_CAFE_BABE] {
            let run = ArenaRun::new(seed);
            assert_eq!(run.phase(), ArenaPhase::Running);
            assert!(run.is_running());
            assert_eq!(run.score(), 0);
            assert_eq!(run.lives(), START_LIVES);
            assert_eq!(run.time_left(), ROUND_TIME);
            assert_eq!(run.target_score(), TARGET_SCORE);
            assert_eq!(run.elapsed(), 0.0);
            assert_eq!(run.steps(), 0);
            assert_eq!(run.seed(), seed);
            assert_run_finite(&run);
            let player = coords(run.player_position());
            assert_close(player[0], 0.0, 1e-6);
            assert_close(player[1], PLAYER_Y, 1e-6);
            assert_close(player[2], 0.0, 1e-6);
            assert_eq!(run.player_velocity(), [0.0, 0.0, 0.0]);
            assert_eq!(run.orbs().len(), ORB_COUNT);
            assert_eq!(run.hazards().len(), HAZARD_COUNT);

            let player_point = run.player_position();
            let orb_origin = point(0.0, ORB_Y, 0.0);
            let orb_contact = f64::from(PLAYER_RADIUS) + f64::from(ORB_RADIUS);
            let orb_spacing = 2.0 * f64::from(ORB_RADIUS);
            for (index, orb) in run.orbs().iter().enumerate() {
                assert!(distance(orb.position, orb_origin) <= f64::from(ARENA_RADIUS));
                assert!(distance(orb.position, player_point) > orb_contact);
                for other in run.orbs().iter().skip(index + 1) {
                    assert!(distance(orb.position, other.position) >= orb_spacing);
                }
            }
            let hazard_origin = point(0.0, HAZARD_Y, 0.0);
            let hazard_contact = f64::from(PLAYER_RADIUS) + f64::from(HAZARD_RADIUS);
            let hazard_spacing = 2.0 * f64::from(HAZARD_RADIUS);
            for (index, hazard) in run.hazards().iter().enumerate() {
                assert!(distance(hazard.position, hazard_origin) <= f64::from(HAZARD_BOUND_RADIUS));
                assert!(distance(hazard.position, player_point) > hazard_contact);
                let speed = f64::from(hazard.velocity[0]).hypot(f64::from(hazard.velocity[1]));
                assert_close(speed as f32, HAZARD_SPEED, 1e-3);
                assert!(speed > 0.0);
                for other in run.hazards().iter().skip(index + 1) {
                    assert!(distance(hazard.position, other.position) >= hazard_spacing);
                }
            }
        }
    }

    #[test]
    fn start_and_restart_reset_state() {
        assert_eq!(ArenaRun::start(9), ArenaRun::new(9));
        let mut run = ArenaRun::new(5);
        isolate(&mut run);
        run.step(
            0.1,
            &ArenaInput {
                move_x: 1.0,
                move_z: 0.0,
                boost: true,
            },
        )
        .expect("valid step");
        assert!(run.steps() > 0);
        run.restart(9);
        assert_eq!(run, ArenaRun::new(9));
        assert_eq!(run.seed(), 9);
        assert_eq!(run.steps(), 0);
        assert_eq!(run.score(), 0);
        assert_eq!(run.lives(), START_LIVES);
    }

    #[test]
    fn movement_axes_velocity_and_diagonal_normalization() {
        let dt = 0.1;
        let mut run = ArenaRun::new(11);
        isolate(&mut run);
        run.step(
            dt,
            &ArenaInput {
                move_x: 1.0,
                move_z: 0.0,
                boost: false,
            },
        )
        .expect("valid step");
        let position = coords(run.player_position());
        assert_close(position[0], 0.6, 1e-4);
        assert_close(position[1], PLAYER_Y, 1e-6);
        assert_close(position[2], 0.0, 1e-4);
        assert_eq!(run.player_velocity(), [PLAYER_SPEED, 0.0, 0.0]);

        let mut run = ArenaRun::new(12);
        isolate(&mut run);
        run.step(
            dt,
            &ArenaInput {
                move_x: 0.0,
                move_z: 1.0,
                boost: false,
            },
        )
        .expect("valid step");
        let position = coords(run.player_position());
        assert_close(position[0], 0.0, 1e-4);
        assert_close(position[2], 0.6, 1e-4);
        assert_eq!(run.player_velocity(), [0.0, 0.0, PLAYER_SPEED]);

        let mut run = ArenaRun::new(13);
        isolate(&mut run);
        run.step(
            dt,
            &ArenaInput {
                move_x: -1.0,
                move_z: -1.0,
                boost: false,
            },
        )
        .expect("valid step");
        let position = coords(run.player_position());
        let expected = 0.6 / std::f32::consts::SQRT_2;
        assert_close(position[0], -expected, 1e-4);
        assert_close(position[2], -expected, 1e-4);
        let speed = run.player_velocity()[0].hypot(run.player_velocity()[2]);
        assert_close(speed, PLAYER_SPEED, 1e-4);

        let mut run = ArenaRun::new(14);
        isolate(&mut run);
        run.step(
            dt,
            &ArenaInput {
                move_x: 5.0,
                move_z: -9.0,
                boost: false,
            },
        )
        .expect("out-of-range finite input is clamped");
        let position = coords(run.player_position());
        let expected = 0.6 / std::f32::consts::SQRT_2;
        assert_close(position[0], expected, 1e-4);
        assert_close(position[2], -expected, 1e-4);
    }

    #[test]
    fn boost_multiplies_speed() {
        let input = ArenaInput {
            move_x: 1.0,
            move_z: 0.0,
            boost: false,
        };
        let mut normal = ArenaRun::new(21);
        isolate(&mut normal);
        normal.step(0.1, &input).expect("valid step");
        let mut boosted = ArenaRun::new(21);
        isolate(&mut boosted);
        boosted
            .step(
                0.1,
                &ArenaInput {
                    boost: true,
                    ..input
                },
            )
            .expect("valid step");
        let normal_x = coords(normal.player_position())[0];
        let boosted_x = coords(boosted.player_position())[0];
        assert_close(normal_x, 0.6, 1e-4);
        assert_close(boosted_x, 0.96, 1e-4);
        assert!(boosted_x > normal_x);
        assert_eq!(
            boosted.player_velocity(),
            [PLAYER_SPEED * BOOST_MULTIPLIER, 0.0, 0.0]
        );
    }

    #[test]
    fn player_is_clamped_to_arena_radius() {
        let mut run = ArenaRun::new(31);
        isolate(&mut run);
        let input = ArenaInput {
            move_x: 1.0,
            move_z: 0.0,
            boost: true,
        };
        for _ in 0..60 {
            run.step(0.1, &input).expect("valid step");
        }
        let position = coords(run.player_position());
        let origin = point(0.0, PLAYER_Y, 0.0);
        let radius = distance(run.player_position(), origin);
        assert!(radius <= f64::from(ARENA_RADIUS) + 1e-4);
        assert_close(radius as f32, ARENA_RADIUS, 1e-3);
        assert_close(position[0], ARENA_RADIUS, 1e-3);
        assert_close(position[2], 0.0, 1e-4);
        assert_eq!(run.phase(), ArenaPhase::Running);

        let mut diagonal = ArenaRun::new(32);
        isolate(&mut diagonal);
        let input = ArenaInput {
            move_x: 1.0,
            move_z: 1.0,
            boost: false,
        };
        for _ in 0..50 {
            diagonal.step(0.1, &input).expect("valid step");
        }
        let radius = distance(diagonal.player_position(), origin);
        assert!(radius <= f64::from(ARENA_RADIUS) + 1e-4);
        assert_close(radius as f32, ARENA_RADIUS, 1e-3);
    }

    #[test]
    fn invalid_dt_and_input_do_not_mutate_state() {
        let mut run = ArenaRun::new(41);
        isolate(&mut run);
        run.step(
            0.05,
            &ArenaInput {
                move_x: 0.5,
                move_z: 0.0,
                boost: false,
            },
        )
        .expect("valid step");
        let snapshot = run.clone();
        let input = ArenaInput {
            move_x: 1.0,
            move_z: 0.0,
            boost: true,
        };
        for dt in [
            0.0,
            -0.0,
            -0.1,
            0.11,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
        ] {
            assert_eq!(run.step(dt, &input), Err(ArenaError::InvalidDeltaTime));
            assert_eq!(run, snapshot);
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bad_x = ArenaInput {
                move_x: bad,
                move_z: 0.0,
                boost: false,
            };
            assert_eq!(run.step(0.05, &bad_x), Err(ArenaError::InvalidInput));
            assert_eq!(run, snapshot);
            let bad_z = ArenaInput {
                move_x: 0.0,
                move_z: bad,
                boost: false,
            };
            assert_eq!(run.step(0.05, &bad_z), Err(ArenaError::InvalidInput));
            assert_eq!(run, snapshot);
            assert_eq!(run.step(-1.0, &bad_x), Err(ArenaError::InvalidDeltaTime));
            assert_eq!(run, snapshot);
        }
        run.step(MAX_DELTA_TIME, &ArenaInput::default())
            .expect("upper dt boundary is accepted");
        assert_eq!(run.steps(), 2);
    }

    #[test]
    fn non_running_steps_are_noop_but_still_validate() {
        for phase in [ArenaPhase::Won, ArenaPhase::Lost] {
            let mut run = ArenaRun::new(51);
            isolate(&mut run);
            run.phase = phase;
            let snapshot = run.clone();
            run.step(
                0.05,
                &ArenaInput {
                    move_x: 1.0,
                    move_z: -1.0,
                    boost: true,
                },
            )
            .expect("valid no-op");
            assert_eq!(run, snapshot);
            assert_eq!(
                run.step(0.0, &ArenaInput::default()),
                Err(ArenaError::InvalidDeltaTime)
            );
            assert_eq!(run, snapshot);
            let bad = ArenaInput {
                move_x: f32::NAN,
                move_z: 0.0,
                boost: false,
            };
            assert_eq!(run.step(0.05, &bad), Err(ArenaError::InvalidInput));
            assert_eq!(run, snapshot);
        }
    }

    #[test]
    fn orb_collection_scores_and_respawns_safely() {
        let mut run = ArenaRun::new(61);
        isolate(&mut run);
        run.orbs[0].position = point(0.5, ORB_Y, 0.0);
        let other_orbs: [Pga3d; ORB_COUNT - 1] = {
            let mut array = [run.orbs[1].position; ORB_COUNT - 1];
            for (index, orb) in run.orbs.iter().skip(1).enumerate() {
                array[index] = orb.position;
            }
            array
        };
        run.step(0.05, &ArenaInput::default()).expect("valid step");
        assert_eq!(run.score(), 1);
        let respawn = run.orbs[0].position;
        let origin = point(0.0, ORB_Y, 0.0);
        assert!(distance(respawn, origin) <= f64::from(ORB_SPAWN_RADIUS) + 1e-3);
        let player = run.player_position();
        let player_min =
            f64::from(PLAYER_RADIUS) + f64::from(ORB_RADIUS) + f64::from(SPAWN_CLEARANCE);
        assert!(distance(respawn, player) >= player_min - 1e-3);
        let orb_min = 2.0 * f64::from(ORB_RADIUS) + f64::from(SPAWN_CLEARANCE);
        for other in other_orbs {
            assert!(distance(respawn, other) >= orb_min - 1e-3);
        }
        assert_run_finite(&run);
    }

    #[test]
    fn reaching_target_score_wins_and_stops_simulation() {
        let mut run = ArenaRun::new(71);
        isolate(&mut run);
        for _ in 0..TARGET_SCORE {
            run.orbs[0].position = point(0.2, ORB_Y, 0.0);
            run.step(0.05, &ArenaInput::default()).expect("valid step");
        }
        assert_eq!(run.score(), TARGET_SCORE);
        assert_eq!(run.phase(), ArenaPhase::Won);
        assert_eq!(run.lives(), START_LIVES);
        assert_eq!(run.steps(), u64::from(TARGET_SCORE));
        let snapshot = run.clone();
        run.step(
            0.05,
            &ArenaInput {
                move_x: 1.0,
                move_z: 0.0,
                boost: true,
            },
        )
        .expect("won no-op");
        assert_eq!(run, snapshot);
    }

    #[test]
    fn hazard_hit_costs_life_resets_player_and_respects_cooldown() {
        let mut run = ArenaRun::new(81);
        isolate(&mut run);
        run.player_position = point(2.0, PLAYER_Y, 0.0);
        run.player_velocity = [PLAYER_SPEED, 0.0, 0.0];
        run.hazards[0] = Hazard {
            position: point(2.1, HAZARD_Y, 0.0),
            velocity: [0.0, 0.0],
        };
        run.step(0.1, &ArenaInput::default()).expect("valid step");
        assert_eq!(run.lives(), START_LIVES - 1);
        assert_eq!(run.phase(), ArenaPhase::Running);
        let player = coords(run.player_position());
        assert_close(player[0], 0.0, 1e-5);
        assert_close(player[1], PLAYER_Y, 1e-5);
        assert_close(player[2], 0.0, 1e-5);
        assert_eq!(run.player_velocity(), [0.0, 0.0, 0.0]);
        assert!(run.cooldown > 0.0);

        let mut same_frame = ArenaRun::new(82);
        isolate(&mut same_frame);
        for hazard in &mut same_frame.hazards {
            hazard.position = point(0.0, HAZARD_Y, 0.0);
        }
        same_frame
            .step(0.1, &ArenaInput::default())
            .expect("valid step");
        assert_eq!(same_frame.lives(), START_LIVES - 1);
        assert_eq!(same_frame.phase(), ArenaPhase::Running);

        for _ in 0..5 {
            same_frame
                .step(0.1, &ArenaInput::default())
                .expect("valid step");
        }
        assert_eq!(same_frame.lives(), START_LIVES - 1);
        for _ in 0..10 {
            same_frame
                .step(0.1, &ArenaInput::default())
                .expect("valid step");
        }
        assert_eq!(same_frame.lives(), START_LIVES - 2);
        assert_eq!(same_frame.phase(), ArenaPhase::Running);
    }

    #[test]
    fn zero_lives_sets_lost_and_stops_simulation() {
        let mut run = ArenaRun::new(91);
        isolate(&mut run);
        run.lives = 1;
        run.hazards[0] = Hazard {
            position: point(0.0, HAZARD_Y, 0.0),
            velocity: [0.0, 0.0],
        };
        run.step(0.1, &ArenaInput::default()).expect("valid step");
        assert_eq!(run.lives(), 0);
        assert_eq!(run.phase(), ArenaPhase::Lost);
        assert!(run.time_left() < ROUND_TIME);
        assert_eq!(run.steps(), 1);
        let snapshot = run.clone();
        run.step(0.1, &ArenaInput::default()).expect("lost no-op");
        assert_eq!(run, snapshot);
        assert_eq!(
            run.step(
                0.1,
                &ArenaInput {
                    move_x: f32::NAN,
                    move_z: 0.0,
                    boost: false
                }
            ),
            Err(ArenaError::InvalidInput)
        );
        assert_eq!(run, snapshot);
    }

    #[test]
    fn hazards_reflect_at_boundary_and_stay_inside() {
        let mut run = ArenaRun::new(101);
        isolate(&mut run);
        run.hazards[0] = Hazard {
            position: point(HAZARD_BOUND_RADIUS - 0.05, HAZARD_Y, 0.0),
            velocity: [HAZARD_SPEED, 0.0],
        };
        run.step(0.1, &ArenaInput::default()).expect("valid step");
        let hazard = run.hazards[0];
        assert!(hazard.velocity[0] < 0.0);
        assert_close(hazard.velocity[0], -HAZARD_SPEED, 1e-3);
        let position = coords(hazard.position);
        assert_close(position[0], HAZARD_BOUND_RADIUS, 1e-3);
        assert_close(position[1], HAZARD_Y, 1e-5);
        let origin = point(0.0, HAZARD_Y, 0.0);
        assert!(distance(hazard.position, origin) <= f64::from(HAZARD_BOUND_RADIUS) + 1e-3);

        let mut long = ArenaRun::new(102);
        long.lives = 1000;
        let bound = f64::from(HAZARD_BOUND_RADIUS);
        let arena = f64::from(ARENA_RADIUS);
        for _ in 0..400 {
            long.step(0.1, &ArenaInput::default()).expect("valid step");
            assert_run_finite(&long);
            for hazard in long.hazards() {
                let radius = distance(hazard.position, origin);
                assert!(radius <= arena + 1e-3);
                assert!(radius <= bound + 1e-3);
            }
        }
        assert_eq!(long.phase(), ArenaPhase::Running);
    }

    #[test]
    fn timer_decrements_and_expiry_sets_lost() {
        let mut run = ArenaRun::new(111);
        isolate(&mut run);
        run.step(0.05, &ArenaInput::default()).expect("valid step");
        assert_close(run.time_left(), ROUND_TIME - 0.05, 1e-4);
        assert_close(run.elapsed(), 0.05, 1e-4);
        assert_eq!(run.steps(), 1);

        let mut expired = ArenaRun::new(112);
        isolate(&mut expired);
        expired.time_left = 0.05;
        expired
            .step(0.1, &ArenaInput::default())
            .expect("valid step");
        assert_eq!(expired.phase(), ArenaPhase::Lost);
        assert_eq!(expired.time_left(), 0.0);
        assert_close(expired.elapsed(), 0.1, 1e-4);
        let snapshot = expired.clone();
        expired
            .step(0.1, &ArenaInput::default())
            .expect("lost no-op");
        assert_eq!(expired, snapshot);

        let mut exact = ArenaRun::new(113);
        isolate(&mut exact);
        exact.time_left = MAX_DELTA_TIME;
        exact
            .step(MAX_DELTA_TIME, &ArenaInput::default())
            .expect("valid step");
        assert_eq!(exact.phase(), ArenaPhase::Lost);
        assert_eq!(exact.time_left(), 0.0);
    }

    #[test]
    fn deterministic_for_same_seed_and_differs_across_seeds() {
        fn input_for(step: u64) -> ArenaInput {
            let angle = (step % 20) as f32 * 0.3;
            ArenaInput {
                move_x: angle.sin(),
                move_z: angle.cos(),
                boost: step % 7 == 0,
            }
        }
        let mut first = ArenaRun::new(1234);
        let mut second = ArenaRun::new(1234);
        for step in 0..120 {
            let input = input_for(step);
            first.step(0.05, &input).expect("valid step");
            second.step(0.05, &input).expect("valid step");
            assert_eq!(first, second);
        }
        assert_run_finite(&first);
        let third = ArenaRun::new(1235);
        assert_ne!(first.orbs(), third.orbs());
        assert_ne!(first.hazards(), third.hazards());
    }

    #[test]
    fn error_contract_display_source_and_from_ga() {
        let ga_error = ArenaError::from(GaError::NonFinite);
        assert_eq!(ga_error, ArenaError::Ga(GaError::NonFinite));
        assert!(std::error::Error::source(&ga_error).is_some());
        assert!(ga_error.to_string().contains("geometric algebra"));
        for error in [
            ArenaError::NonFinite,
            ArenaError::InvalidDeltaTime,
            ArenaError::InvalidInput,
            ArenaError::NumericOverflow,
        ] {
            assert!(!error.to_string().is_empty());
            assert!(std::error::Error::source(&error).is_none());
        }
        assert!(ArenaError::InvalidDeltaTime
            .to_string()
            .contains("delta time"));
        assert!(ArenaError::InvalidInput.to_string().contains("NaN"));
        assert!(ArenaError::NumericOverflow.to_string().contains("numeric"));
    }
}
