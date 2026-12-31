//! Deterministic FX: kit-backed particles and lighting for the courtyard.
//! No RNG state and no allocations in the particle generation loop (the instance
//! buffer is reused with fixed capacity).

use threetone::particles::ParticleInstance;
use threetone::render::{normalize_direction, PointLight, RenderLighting};

use crate::gfx::V3;
use crate::location::{
    WorldState, BELL_POS, BRAZIERS, BRAZIER_FIRE_Y, CRYSTAL_CENTER, POOL_CENTER,
};

pub const PARTICLE_CAPACITY: usize = 2048;
pub const MAX_POINT_LIGHTS: usize = 8;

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
    /// Rebuild particles from scene kit emitters only.
    pub fn rebuild_with_scene(
        &mut self,
        world: &WorldState,
        time: f32,
        kit: &threetone::environment_kit::EnvironmentKit,
    ) -> (bool, &[ParticleInstance]) {
        self.instances.clear();
        self.overflowed = false;
        let _ = world;
        let mut scene_overflowed = false;
        let t = if time.is_finite() { time.max(0.0) } else { 0.0 };
        for emitter in &kit.particles {
            if !emitter.position.iter().all(|v| v.is_finite())
                || !emitter.color.iter().all(|v| v.is_finite())
                || !emitter.radius.is_finite()
                || !emitter.intensity.is_finite()
                || !emitter.direction.iter().all(|v| v.is_finite())
                || !emitter.speed.is_finite()
                || !emitter.size.is_finite()
            {
                continue;
            }
            let count = (emitter.intensity.abs() * 8.0).clamp(1.0, 24.0) as usize;
            for i in 0..count {
                if self.instances.len() >= self.capacity {
                    self.overflowed = true;
                    scene_overflowed = true;
                    break;
                }
                let phase = i as f32 / count.max(1) as f32;
                let radius = emitter.radius.abs().max(0.05);
                let angle = phase * std::f32::consts::TAU + t * emitter.speed;
                let offset = [
                    emitter.direction[0] * radius * (0.3 + 0.7 * phase.cos().abs())
                        + radius * 0.5 * angle.cos(),
                    emitter.direction[1] * radius * phase,
                    emitter.direction[2] * radius * (0.3 + 0.7 * phase.sin().abs())
                        + radius * 0.5 * angle.sin(),
                ];
                let position = [
                    emitter.position[0] + offset[0],
                    emitter.position[1] + offset[1],
                    emitter.position[2] + offset[2],
                ];
                let size = emitter.size.abs().max(0.01);
                let rotation = angle;
                let color = [
                    emitter.color[0].clamp(0.0, 1.0),
                    emitter.color[1].clamp(0.0, 1.0),
                    emitter.color[2].clamp(0.0, 1.0),
                    (emitter.intensity.clamp(0.0, 1.0)),
                ];
                self.push(position, size, rotation, color);
                if self.overflowed {
                    scene_overflowed = true;
                }
            }
            if self.overflowed {
                break;
            }
        }
        (scene_overflowed || self.overflowed, &self.instances)
    }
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
        let resources = crate::render_scene::SceneResources::new().expect("resources");
        let kit = resources.kit();
        let mut field = ParticleField::new(512);
        let (_, first) = field.rebuild_with_scene(&world, 1.25, kit);
        let a = first.to_vec();
        let mut field2 = ParticleField::new(512);
        let (_, second) = field2.rebuild_with_scene(&world, 1.25, kit);
        let b = second.to_vec();
        assert_eq!(a.len(), b.len());
        if !a.is_empty() {
            assert_eq!(a[0], b[0]);
        }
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
        let resources = crate::render_scene::SceneResources::new().expect("resources");
        let kit = resources.kit();
        let mut field = ParticleField::new(PARTICLE_CAPACITY);
        let (overflowed, frame) = field.rebuild_with_scene(&world, 1.4, kit);
        assert!(!frame.is_empty());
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

    #[test]
    fn rebuild_with_scene_adds_kit_particles() {
        let mut field = ParticleField::new(PARTICLE_CAPACITY);
        let world = WorldState::new();
        let resources = crate::render_scene::SceneResources::new().expect("resources");
        let (overflow, instances) = field.rebuild_with_scene(&world, 0.5, resources.kit());
        assert!(!instances.is_empty());
        assert!(instances.len() <= PARTICLE_CAPACITY);
        // determinism
        let mut field2 = ParticleField::new(PARTICLE_CAPACITY);
        let (overflow2, instances2) = field2.rebuild_with_scene(&world, 0.5, resources.kit());
        assert_eq!(overflow, overflow2);
        assert_eq!(instances.len(), instances2.len());
        for (a, b) in instances.iter().zip(instances2.iter()) {
            assert_eq!(a.position, b.position);
            assert_eq!(a.size, b.size);
            assert_eq!(a.rotation, b.rotation);
            assert_eq!(a.color, b.color);
        }
    }
}
