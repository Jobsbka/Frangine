//! Deterministic procedural FX: fire/embers/dust/fireflies, resonance rings and
//! dynamic lighting for the courtyard. No RNG state and no allocations in the
//! particle generation loop (the instance buffer is reused with fixed capacity).

use threetone::particles::ParticleInstance;
use threetone::render::{normalize_direction, PointLight, RenderLighting};

use crate::gfx::{hash01, V3};
use crate::location::{
    WorldState, BELL_POS, BOOST_ZONE, BRAZIERS, BRAZIER_FIRE_Y, CRYSTAL_CENTER, POOL_CENTER,
    RUNE_POS, TORCHES,
};

pub const PARTICLE_CAPACITY: usize = 2048;
pub const MAX_POINT_LIGHTS: usize = 8;

const FIRE_PER_EMITTER: usize = 30;
const EMBERS_PER_EMITTER: usize = 13;
const DUST_COUNT: usize = 54;
const FIREFLY_COUNT: usize = 30;
const PORTAL_MOTES_IDLE: usize = 28;
const PORTAL_MOTES_ACTIVE: usize = 48;
const CRYSTAL_SPARKS: usize = 18;
const POOL_MOTES: usize = 18;
const PULSE_RING_SEGMENTS: usize = 36;
const BOOST_SPARKS: usize = 34;
const RUNE_SPARKS: usize = 18;

pub struct ParticleField {
    instances: Vec<ParticleInstance>,
    capacity: usize,
    overflowed: bool,
}

impl ParticleField {
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.clamp(1, PARTICLE_CAPACITY);
        Self {
            instances: Vec::with_capacity(capacity),
            capacity,
            overflowed: false,
        }
    }

    fn push(&mut self, position: V3, size: f32, rotation: f32, color: [f32; 4]) {
        if self.instances.len() >= self.capacity {
            self.overflowed = true;
            return;
        }
        if !position.iter().all(|v| v.is_finite())
            || !size.is_finite()
            || size <= 0.0
            || !rotation.is_finite()
            || color.iter().any(|v| !v.is_finite())
        {
            return;
        }
        let color = [
            color[0].clamp(0.0, 1.0),
            color[1].clamp(0.0, 1.0),
            color[2].clamp(0.0, 1.0),
            color[3].clamp(0.0, 1.0),
        ];
        self.instances.push(ParticleInstance {
            position,
            size,
            rotation,
            color,
        });
    }

    /// Rebuild the whole particle set for the current frame from deterministic time.
    /// Returns `(overflowed, instances)`; `overflowed` is true when the frame wanted more
    /// particles than the fixed capacity.
    #[allow(clippy::too_many_lines)]
    pub fn rebuild(&mut self, world: &WorldState, time: f32) -> (bool, &[ParticleInstance]) {
        self.instances.clear();
        self.overflowed = false;
        let t = if time.is_finite() { time.max(0.0) } else { 0.0 };

        // --- Fire + embers at braziers and wall torches -------------------
        let mut emitters: [V3; 4] = [
            [BRAZIERS[0][0], BRAZIER_FIRE_Y, BRAZIERS[0][2]],
            [BRAZIERS[1][0], BRAZIER_FIRE_Y, BRAZIERS[1][2]],
            [TORCHES[0][0], TORCHES[0][1] + 0.08, TORCHES[0][2] + 0.12],
            [TORCHES[1][0], TORCHES[1][1] + 0.08, TORCHES[1][2] + 0.12],
        ];
        for (emitter_idx, base) in emitters.iter_mut().enumerate() {
            let scale = if emitter_idx < 2 { 1.0 } else { 0.72 };
            emit_fire(self, *base, t, emitter_idx as u32 * 101 + 7, scale);
        }

        // --- Slow moonlit dust across the courtyard ----------------------
        for i in 0..DUST_COUNT {
            let seed = 0x3000 + i as u32 * 23;
            let phase = hash01(seed) * std::f32::consts::TAU;
            let speed = 0.05 + hash01(seed + 1) * 0.07;
            let base_x = (hash01(seed + 2) - 0.5) * 15.0;
            let base_z = (hash01(seed + 3) - 0.5) * 15.0;
            let y = 0.35 + hash01(seed + 4) * 3.0 + (t * 0.18 + phase).sin() * 0.12;
            let x = base_x + (t * speed + phase).cos() * 0.5;
            let z = base_z + (t * speed * 0.8 + phase * 1.7).sin() * 0.5;
            let twinkle = 0.55 + 0.45 * (t * (0.8 + hash01(seed + 5)) + phase).sin();
            let alpha = 0.16 * twinkle.clamp(0.0, 1.0);
            self.push(
                [x, y, z],
                0.035 + hash01(seed + 6) * 0.035,
                phase,
                [0.52, 0.66, 0.95, alpha],
            );
        }

        // --- Fireflies over the Lior crystals, pool and bell ------------
        for i in 0..FIREFLY_COUNT {
            let seed = 0x5000 + i as u32 * 37;
            let region = if i % 3 == 0 {
                [-6.2_f32, -4.6_f32]
            } else if i % 3 == 1 {
                [POOL_CENTER[0], POOL_CENTER[2]]
            } else {
                [BELL_POS[0], BELL_POS[2]]
            };
            let radius = 0.6 + hash01(seed) * 2.0;
            let phase = hash01(seed + 1) * std::f32::consts::TAU;
            let ang = phase + t * (0.25 + hash01(seed + 2) * 0.4);
            let x = region[0] + ang.cos() * radius;
            let z = region[1] + ang.sin() * radius * 0.8;
            let y = 0.45 + hash01(seed + 3) * 1.7 + (t * 1.1 + phase).sin() * 0.18;
            let blink = ((t * (1.3 + hash01(seed + 4)) + phase).sin() * 0.5 + 0.5).powf(2.4);
            let pink = i % 5 == 0;
            let color = if pink {
                [1.0, 0.62, 0.76, 0.25 + 0.7 * blink]
            } else {
                [0.46, 0.95, 0.82, 0.22 + 0.72 * blink]
            };
            self.push([x, y, z], 0.045 + 0.035 * blink, phase + t, color);
        }

        // --- Crystal shimmer near the Lior cluster ----------------------
        for i in 0..CRYSTAL_SPARKS {
            let seed = 0x6100 + i as u32 * 29;
            let age = fract(t * (0.35 + hash01(seed) * 0.35) + hash01(seed + 1));
            let ang = hash01(seed + 2) * std::f32::consts::TAU;
            let r = 0.35 + hash01(seed + 3) * 0.95;
            let x = CRYSTAL_CENTER[0] + ang.cos() * r;
            let z = CRYSTAL_CENTER[2] + ang.sin() * r * 0.85;
            let y = 0.25 + hash01(seed + 4) * 1.4 + age * 0.7;
            let alpha = (1.0 - age).powf(1.4) * (0.35 + 0.5 * world.crystal_boost);
            self.push(
                [x, y, z],
                0.04 + 0.035 * (1.0 - age),
                ang + t,
                [0.55, 0.98, 0.88, alpha],
            );
        }

        // --- Mirror pool motes, brighter with resonance -----------------
        let pool_energy = world.energy + world.portal_t * 0.4;
        for i in 0..POOL_MOTES {
            let seed = 0x6200 + i as u32 * 31;
            let phase = hash01(seed) * std::f32::consts::TAU;
            let ang = phase + t * (0.35 + hash01(seed + 1) * 0.4);
            let radius = 0.25 + hash01(seed + 2) * 1.0;
            let x = POOL_CENTER[0] + ang.cos() * radius;
            let z = POOL_CENTER[2] + ang.sin() * radius;
            let bob = (t * 1.4 + phase * 2.0).sin() * 0.05;
            let alpha = (0.12 + 0.55 * pool_energy).clamp(0.0, 0.8)
                * (0.6 + 0.4 * (t * 2.2 + phase).sin().abs());
            let color = if i % 4 == 0 {
                [1.0, 0.72, 0.84, alpha * 0.7]
            } else {
                [0.46, 0.92, 0.9, alpha]
            };
            self.push([x, 0.09 + bob, z], 0.05, ang, color);
        }

        // --- Portal swirl motes ------------------------------------------
        let portal_glow = world.portal_glow();
        let portal_motes =
            PORTAL_MOTES_IDLE + (PORTAL_MOTES_ACTIVE as f32 * world.portal_t) as usize;
        for i in 0..portal_motes.min(PORTAL_MOTES_IDLE + PORTAL_MOTES_ACTIVE) {
            let seed = 0x7000 + i as u32 * 41;
            let phase = hash01(seed) * std::f32::consts::TAU;
            let speed = 0.25 + hash01(seed + 1) * 0.5 + world.portal_t * 0.6;
            let ang = phase + t * speed * if i % 2 == 0 { 1.0 } else { -1.0 };
            let arm = 0.35 + hash01(seed + 2) * 1.1;
            let r = arm + (t * 0.35 + phase).sin() * 0.25;
            let cx = 0.0_f32;
            let cy = 1.78_f32;
            let x = cx + ang.cos() * r.clamp(0.2, 1.45);
            let y = cy + ang.sin() * r.clamp(0.2, 1.45);
            let z = -7.45 + (t * 0.6 + phase).sin() * 0.22 + world.portal_t * 0.35;
            let alpha = (0.16 + portal_glow * 0.75) * (0.55 + 0.45 * (t * 2.5 + phase).sin().abs());
            let color = if i % 3 == 0 {
                [0.72, 0.55, 0.98, alpha]
            } else {
                [0.42, 0.95, 0.85, alpha]
            };
            self.push([x, y, z], 0.055 + 0.045 * world.portal_t, ang, color);
        }

        // --- Rune hit sparks ---------------------------------------------
        for (index, flash) in world.rune_flash.iter().enumerate() {
            if *flash <= 0.0 {
                continue;
            }
            let base = [RUNE_POS[index][0], 1.75, RUNE_POS[index][2]];
            let progress = 1.0 - flash.clamp(0.0, 1.0);
            for i in 0..RUNE_SPARKS {
                let seed = 0x8000 + index as u32 * 211 + i as u32 * 17;
                let ang = hash01(seed) * std::f32::consts::TAU;
                let up = 0.4 + hash01(seed + 1) * 1.3;
                let radial = progress * (0.5 + hash01(seed + 2) * 1.1);
                let pos = [
                    base[0] + ang.cos() * radial,
                    base[1] + up * progress - 0.9 * progress * progress,
                    base[2] + ang.sin() * radial,
                ];
                let alpha = flash.powf(0.7) * 0.95;
                self.push(
                    pos,
                    0.06 + 0.05 * flash,
                    ang + t * 2.0,
                    [0.72, 1.0, 0.92, alpha],
                );
            }
        }

        // --- Resonance pulse rings (CGA sphere cage + ground ring) ------
        for pulse in &world.pulses {
            let fade = pulse.fade();
            let radius = pulse.radius().max(0.05);
            let alpha = (1.0 - fade).powf(0.65);
            let origin = pulse.origin;
            let two_pi = std::f32::consts::TAU;
            for ring in 0..5 {
                for i in 0..PULSE_RING_SEGMENTS {
                    let a = two_pi * i as f32 / PULSE_RING_SEGMENTS as f32
                        + t * if ring == 3 { 0.35 } else { 0.55 };
                    let (s, c) = a.sin_cos();
                    let (pos, color) = match ring {
                        // Equator of the expanding CGA sphere.
                        0 => (
                            [origin[0] + c * radius, origin[1], origin[2] + s * radius],
                            [0.48, 0.98, 0.90, alpha],
                        ),
                        // Vertical great circles (XY and ZY) form the sphere cage.
                        1 => (
                            [
                                origin[0] + c * radius,
                                origin[1] + s * radius * 0.9,
                                origin[2],
                            ],
                            [0.66, 0.95, 1.0, alpha * 0.9],
                        ),
                        2 => (
                            [
                                origin[0],
                                origin[1] + s * radius * 0.9,
                                origin[2] + c * radius,
                            ],
                            [0.46, 0.92, 0.96, alpha * 0.9],
                        ),
                        // Bright ground ring that shows the wave radius on the floor.
                        3 => (
                            [origin[0] + c * radius, 0.06, origin[2] + s * radius],
                            [0.90, 1.0, 0.96, alpha],
                        ),
                        // Inner golden echo ring for depth.
                        _ => (
                            [
                                origin[0] + c * radius * 0.94,
                                origin[1],
                                origin[2] + s * radius * 0.94,
                            ],
                            [1.0, 0.88, 0.55, alpha * 0.8],
                        ),
                    };
                    let size = if ring == 3 {
                        0.13 + 0.09 * (1.0 - fade)
                    } else {
                        0.10 + 0.09 * (1.0 - fade)
                    };
                    self.push(pos, size, a + t, color);
                }
            }
        }

        // --- Boost burst (shield toss / shoulder) ------------------------
        if world.boost_flash > 0.0 {
            let f = world.boost_flash.clamp(0.0, 1.0);
            let progress = 1.0 - f;
            for i in 0..BOOST_SPARKS {
                let seed = 0x9000 + i as u32 * 43;
                let ang = hash01(seed) * std::f32::consts::TAU;
                let radius = 0.2 + hash01(seed + 1) * 0.7;
                let y = 0.1 + progress * (1.2 + hash01(seed + 2) * 1.5);
                let pos = [
                    BOOST_ZONE[0] + ang.cos() * radius,
                    y,
                    BOOST_ZONE[2] + ang.sin() * radius,
                ];
                let pink = i % 2 == 0;
                let color = if pink {
                    [1.0, 0.66, 0.8, f.powf(0.8)]
                } else {
                    [1.0, 0.86, 0.5, f.powf(0.8)]
                };
                self.push(pos, 0.055 + 0.05 * f, ang + t * 2.5, color);
            }
        }
        (self.overflowed, &self.instances)
    }
}

fn fract(x: f32) -> f32 {
    x - x.floor()
}

fn emit_fire(field: &mut ParticleField, base: V3, time: f32, base_seed: u32, scale: f32) {
    for i in 0..FIRE_PER_EMITTER {
        let seed = base_seed + i as u32 * 19;
        let life = 0.55 + hash01(seed) * 0.45;
        let offset = hash01(seed + 1);
        let age = fract(time / life + offset);
        let spread = 0.16 * scale;
        let sway = (time * 2.7 + seed as f32 * 0.7).sin() * 0.05 * age;
        let x = base[0] + (hash01(seed + 2) - 0.5) * spread * (0.5 + age) + sway;
        let z = base[2] + (hash01(seed + 3) - 0.5) * spread * (0.5 + age);
        let y = base[1] + age * (0.72 + hash01(seed + 4) * 0.38) * scale;
        let flicker = 0.75 + 0.25 * (time * 11.0 + seed as f32).sin().abs();
        let size = (0.13 + 0.10 * (1.0 - age)) * scale * (0.65 + hash01(seed + 5) * 0.55);
        let color = fire_color(age);
        field.push(
            [x, y, z],
            size,
            time * (0.6 + hash01(seed + 6)) + offset * std::f32::consts::TAU,
            [
                color[0] * flicker,
                color[1] * flicker,
                color[2] * flicker,
                color[3],
            ],
        );
    }
    for i in 0..EMBERS_PER_EMITTER {
        let seed = base_seed + 0x400 + i as u32 * 23;
        let life = 1.1 + hash01(seed) * 1.1;
        let age = fract(time / life + hash01(seed + 1));
        let spread = 0.10 * scale;
        let swirl = age * 4.0 + seed as f32;
        let x = base[0] + (hash01(seed + 2) - 0.5) * spread + swirl.sin() * 0.16 * age;
        let z = base[2] + (hash01(seed + 3) - 0.5) * spread + swirl.cos() * 0.16 * age;
        let y = base[1] + age * (1.4 + hash01(seed + 4) * 0.9) * scale;
        let alpha = (1.0 - age).powf(0.8) * (0.55 + 0.45 * (time * 8.0 + seed as f32).sin().abs());
        field.push(
            [x, y, z],
            0.035 + 0.02 * (1.0 - age),
            swirl,
            [1.0, 0.78, 0.34, alpha],
        );
    }
}

fn fire_color(age: f32) -> [f32; 4] {
    let a = age.clamp(0.0, 1.0);
    let (r, g, b, alpha) = if a < 0.35 {
        let t = a / 0.35;
        (1.0, 0.90 - 0.25 * t, 0.62 - 0.36 * t, 0.70)
    } else if a < 0.75 {
        let t = (a - 0.35) / 0.4;
        (1.0, 0.65 - 0.36 * t, 0.26 - 0.16 * t, 0.62 - 0.24 * t)
    } else {
        let t = (a - 0.75) / 0.25;
        (
            0.95 - 0.55 * t,
            0.29 - 0.20 * t,
            0.10 - 0.06 * t,
            0.38 * (1.0 - t),
        )
    };
    [r, g, b, alpha]
}

fn flicker(time: f32, phase: f32) -> f32 {
    let value = 0.84 + 0.12 * (time * 9.3 + phase).sin() + 0.06 * (time * 21.7 + phase * 2.3).sin();
    value.clamp(0.58, 1.12)
}

/// Build the 8-slot point-light rig for the current world state.
pub fn build_lighting(world: &WorldState, time: f32) -> Result<RenderLighting, String> {
    let t = if time.is_finite() { time.max(0.0) } else { 0.0 };
    let direction = normalize_direction([-0.42, 0.82, 0.38])
        .ok_or_else(|| "некорректное направление лунного света".to_string())?;
    let mut lighting = RenderLighting {
        ambient: [0.20, 0.24, 0.34],
        direction,
        direction_color: [0.42, 0.52, 0.80],
        ..RenderLighting::default()
    };

    // 1-2: braziers (warm, flickering).
    let f0 = flicker(t, 0.3);
    let f1 = flicker(t, 2.1);
    add_light(
        &mut lighting,
        [BRAZIERS[0][0], BRAZIER_FIRE_Y + 0.45, BRAZIERS[0][2]],
        [1.30 * f0, 0.68 * f0, 0.30 * f0],
        6.4,
    )?;
    add_light(
        &mut lighting,
        [BRAZIERS[1][0], BRAZIER_FIRE_Y + 0.45, BRAZIERS[1][2]],
        [1.30 * f1, 0.68 * f1, 0.30 * f1],
        6.4,
    )?;

    // 3: warm lantern at the heavy gate.
    let fg = flicker(t, 4.4);
    add_light(
        &mut lighting,
        [7.35, 2.25, -2.8],
        [0.95 * fg, 0.62 * fg, 0.30 * fg],
        5.2,
    )?;

    // 4: Lior crystals (teal; brighter as resonance grows).
    let crystal = 0.65 + 0.75 * world.crystal_boost + 0.08 * (t * 2.3).sin();
    add_light(
        &mut lighting,
        [CRYSTAL_CENTER[0] + 0.25, 1.35, CRYSTAL_CENTER[2] + 0.15],
        [0.22 * crystal, 0.86 * crystal, 0.76 * crystal],
        6.6,
    )?;

    // 5: resonance bell (silver-teal pulse).
    let bell = 0.62 + 0.22 * (t * 3.1).sin() + 0.45 * world.energy;
    add_light(
        &mut lighting,
        [BELL_POS[0], 1.35, BELL_POS[2]],
        [0.34 * bell, 0.82 * bell, 0.76 * bell],
        4.8,
    )?;

    // 6: ancient Passage (teal/violet, wakes up with runes and portal).
    let portal = world.portal_glow();
    add_light(
        &mut lighting,
        [0.0, 2.0, -7.15],
        [
            (0.18 + 0.42 * portal) * (0.9 + 0.1 * (t * 4.0).sin()),
            0.24 + 0.86 * portal,
            0.34 + 0.78 * portal,
        ],
        7.8,
    )?;

    // 7: balcony / boost accent (pink-gold).
    let balcony = if world.boost_lit { 1.15 } else { 0.48 };
    add_light(
        &mut lighting,
        [7.2, 2.85, 1.7],
        [0.98 * balcony, 0.55 * balcony, 0.68 * balcony],
        5.0,
    )?;

    // 8: active resonance pulse light, else mirror-pool shimmer.
    let strongest = world.pulses.iter().max_by(|a, b| {
        a.fade()
            .partial_cmp(&b.fade())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if let Some(pulse) = strongest {
        let strength = (1.0 - pulse.fade()).powf(0.7) * 2.2;
        add_light(
            &mut lighting,
            [pulse.origin[0], pulse.origin[1] + 0.5, pulse.origin[2]],
            [0.35 * strength, 0.95 * strength, 0.82 * strength],
            7.0,
        )?;
    } else {
        let pool = 0.32 + world.energy * 0.45 + world.portal_t * 0.3;
        add_light(
            &mut lighting,
            [POOL_CENTER[0], 0.75, POOL_CENTER[2]],
            [0.22 * pool, 0.64 * pool, 0.72 * pool],
            4.6,
        )?;
    }

    if usize::from(lighting.point_light_count) > MAX_POINT_LIGHTS {
        return Err("превышен лимит точечных источников света".into());
    }
    lighting
        .validate()
        .map_err(|error| format!("некорректное освещение сцены: {error}"))?;
    Ok(lighting)
}

fn add_light(
    lighting: &mut RenderLighting,
    position: V3,
    color: V3,
    range: f32,
) -> Result<(), String> {
    lighting
        .with_point_light(PointLight {
            position,
            color,
            range,
        })
        .map_err(|error| format!("точечный свет: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn particle_field_is_deterministic_bounded_and_finite() {
        let world = WorldState::new();
        let mut field = ParticleField::new(512);
        let (_, first) = field.rebuild(&world, 1.25);
        let a = first.to_vec();
        let (_, second) = field.rebuild(&world, 1.25);
        let b = second.to_vec();
        assert_eq!(a.len(), b.len());
        assert_eq!(a[0], b[0]);
        assert!(!a.is_empty());
        assert!(a.len() <= 512);
        assert!(a.iter().all(|p| p.position.iter().all(|v| v.is_finite())
            && p.size.is_finite()
            && p.size >= 0.0
            && p.color
                .iter()
                .all(|c| c.is_finite() && (0.0..=1.0).contains(c))));
    }

    #[test]
    fn active_world_uses_pulses_runes_and_portal_particles() {
        let mut scene = crate::location::GameplayScene::build().expect("scene");
        let mut world = WorldState::new();
        let (knight, kitten) = crate::location::spawn_players();
        world
            .trigger_resonance(1, [kitten.position[0], 0.35, kitten.position[2]])
            .expect("pulse");
        for _ in 0..80 {
            let _ = world
                .update(1.0 / 60.0, &knight, &kitten, &mut scene)
                .expect("step");
        }
        let mut field = ParticleField::new(PARTICLE_CAPACITY);
        let (overflowed, frame) = field.rebuild(&world, 1.4);
        assert!(frame.len() > 200);
        assert!(!overflowed, "capacity must cover worst-case frame");
    }

    #[test]
    fn lighting_uses_eight_valid_point_lights() {
        let mut world = WorldState::new();
        let lighting = build_lighting(&world, 0.5).expect("lighting");
        assert_eq!(usize::from(lighting.point_light_count), 8);
        assert!(lighting.validate().is_ok());
        assert!(
            lighting.ambient[2] > lighting.ambient[0],
            "twilight blue ambient"
        );
        world.portal_t = 1.0;
        world.energy = 1.0;
        world.boost_lit = true;
        world.trigger_resonance(1, [0.0, 0.35, 0.0]).expect("pulse");
        let bright = build_lighting(&world, 1.0).expect("lighting");
        assert_eq!(usize::from(bright.point_light_count), 8);
        assert!(bright.validate().is_ok());
    }
}
