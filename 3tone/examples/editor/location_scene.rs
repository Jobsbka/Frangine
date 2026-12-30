//! 3D viewport preview for a native location scene.
//!
//! Converts a validated [`NativeScene`] into an [`EnvironmentKit`], merges static
//! batches per material, generates procedural textures from the scene's material
//! declarations, derives up to eight point lights from kit anchors and renders
//! animated billboard particles where the backend supports particle batches.

use std::f32::consts::TAU;

use threetone::assets::TextureAsset;
use threetone::environment_kit::{
    generate_texture, material_spec, KitParticleKind, KitRng, MAX_KIT_TOTAL_INDICES,
};
use threetone::native_scene::{NativeScene, MAX_JSON_SAFE_INTEGER};
use threetone::particles::ParticleInstance;
use threetone::render::{
    identity, DrawCommand, Mat4, Material, PointLight, RenderLighting, Renderer,
    MAX_RENDER_POINT_LIGHTS,
};
use threetone::resource::{ResourceArena, ResourceHandle};

/// Resource handles for the location preview start above the base viewport scene
/// slots so the two handle sets never alias on the same renderer.
const LOCATION_HANDLE_BASE_SLOT: usize = 64;
/// Maximum particle instances generated from kit anchors.
const MAX_LOCATION_PARTICLES: usize = 2048;
/// Particles generated per emitter anchor.
const PARTICLES_PER_EMITTER: usize = 8;

/// Per-frame location inputs passed through the viewport scene.
pub struct LocationPreviewFrame<'a> {
    pub scene: &'a NativeScene,
    pub revision: u64,
    pub time: f32,
}

struct LocationBatch {
    mesh: ResourceHandle,
    material: ResourceHandle,
    index_count: u32,
}

struct LocationParticles {
    batch: ResourceHandle,
    material: ResourceHandle,
    base: Vec<ParticleInstance>,
    animated: Vec<ParticleInstance>,
    phases: Vec<f32>,
    speeds: Vec<f32>,
}

/// Owned GPU resources and lighting state for the location preview.
pub struct LocationViewport {
    uploaded_revision: u64,
    loaded: bool,
    handles: Vec<ResourceHandle>,
    batches: Vec<LocationBatch>,
    particles: Option<LocationParticles>,
    lighting: RenderLighting,
}

impl Default for LocationViewport {
    fn default() -> Self {
        Self::new()
    }
}

impl LocationViewport {
    /// Create an empty preview state (resources are uploaded on first active frame).
    #[must_use]
    pub fn new() -> Self {
        Self {
            uploaded_revision: 0,
            loaded: false,
            handles: Vec::new(),
            batches: Vec::new(),
            particles: None,
            lighting: RenderLighting::default(),
        }
    }

    fn release_handles(&mut self, renderer: &mut dyn Renderer) {
        for handle in self.handles.drain(..) {
            let _ = renderer.release_resource(handle);
        }
        self.batches.clear();
        self.particles = None;
        self.loaded = false;
    }

    /// Append draw commands for the location preview to `commands`.
    #[allow(clippy::too_many_arguments)]
    pub fn append_commands(
        &mut self,
        renderer: &mut dyn Renderer,
        frame: &LocationPreviewFrame<'_>,
        view: &Mat4,
        projection: &Mat4,
        commands: &mut Vec<DrawCommand>,
    ) -> Result<(), String> {
        self.ensure_uploaded(renderer, frame.scene, frame.revision)?;
        commands.push(DrawCommand::SetLighting(self.lighting));
        let _ = (view, projection);
        let model = identity();
        for batch in &self.batches {
            commands.push(DrawCommand::DrawIndexed {
                mesh: batch.mesh,
                material: batch.material,
                model,
                index_count: batch.index_count,
            });
        }
        if let Some(particles) = self.particles.as_mut() {
            let time = if frame.time.is_finite() {
                frame.time
            } else {
                0.0
            };
            for (index, base) in particles.base.iter().enumerate() {
                let phase = particles.phases.get(index).copied().unwrap_or(0.0);
                let speed = particles.speeds.get(index).copied().unwrap_or(1.0);
                let lift = (time * speed + phase).sin() * 0.12;
                let sway = (time * speed * 0.7 + phase * 1.7).cos() * 0.06;
                let mut color = base.color;
                color[3] = (base.color[3] * (0.72 + 0.28 * (time * speed * 1.3 + phase).sin()))
                    .clamp(0.0, 1.0);
                if let Some(slot) = particles.animated.get_mut(index) {
                    slot.position = [
                        base.position[0] + sway,
                        base.position[1] + lift,
                        base.position[2] + sway * 0.6,
                    ];
                    slot.color = color;
                    slot.rotation = base.rotation + time * speed * 0.5;
                }
            }
            let _ = renderer.update_particle_batch(particles.batch, &particles.animated);
            commands.push(DrawCommand::DrawParticles {
                buffer: particles.batch,
                material: particles.material,
                model,
                count: particles.animated.len() as u32,
                additive: true,
            });
        }
        Ok(())
    }

    fn ensure_uploaded(
        &mut self,
        renderer: &mut dyn Renderer,
        scene: &NativeScene,
        revision: u64,
    ) -> Result<(), String> {
        if self.loaded && self.uploaded_revision == revision {
            return Ok(());
        }
        self.release_handles(renderer);
        let kit = scene
            .build_kit()
            .map_err(|error| format!("сборка environment kit: {error}"))?;
        let merged = kit
            .merged_batches()
            .map_err(|error| format!("слияние батчей локации: {error}"))?;
        if merged.is_empty() {
            return Err("в локации нет пригодных для отрисовки мешей".into());
        }
        let mut arena = ResourceArena::new();
        for _ in 0..LOCATION_HANDLE_BASE_SLOT {
            arena
                .insert(())
                .map_err(|error| format!("аллокация ресурсов локации: {error}"))?;
        }
        let mut handles: Vec<ResourceHandle> = Vec::new();
        let mut batches = Vec::with_capacity(merged.len());
        let mut total_indices = 0_usize;
        for batch in &merged {
            total_indices = total_indices.saturating_add(batch.mesh.indices.len());
            if total_indices > MAX_KIT_TOTAL_INDICES {
                return Err("индексов локации больше лимита".into());
            }
            let declaration = scene.material(batch.material);
            let spec = material_spec(batch.material);
            let albedo = declaration.map_or(spec.albedo, |material| material.albedo);
            let texture_kind = declaration.map_or(spec.texture, |material| material.texture);
            let texture_size = declaration.map_or(64, |material| material.texture_size);
            let texture_seed = declaration.map_or(1, |material| material.texture_seed);
            let texture_handle = if let Some(kind) = texture_kind {
                let texture: TextureAsset = generate_texture(kind, texture_size, texture_seed)
                    .map_err(|error| format!("текстура {}: {error}", batch.material.id()))?;
                let handle = arena
                    .insert(())
                    .map_err(|error| format!("аллокация текстуры локации: {error}"))?;
                renderer.upload_texture(handle, &texture).map_err(|error| {
                    format!("загрузка текстуры {}: {error}", batch.material.id())
                })?;
                handles.push(handle);
                Some(handle)
            } else {
                None
            };
            let material = match texture_handle {
                Some(texture) => Material::with_texture(albedo, texture),
                None => Material::new(albedo),
            }
            .map_err(|error| format!("материал {}: {error}", batch.material.id()))?;
            let material_handle = arena
                .insert(())
                .map_err(|error| format!("аллокация материала локации: {error}"))?;
            renderer
                .upload_material(material_handle, &material)
                .map_err(|error| format!("загрузка материала {}: {error}", batch.material.id()))?;
            handles.push(material_handle);
            let mesh_handle = arena
                .insert(())
                .map_err(|error| format!("аллокация меша локации: {error}"))?;
            renderer
                .upload_mesh(mesh_handle, &batch.mesh)
                .map_err(|error| format!("загрузка меша {}: {error}", batch.material.id()))?;
            handles.push(mesh_handle);
            let index_count = u32::try_from(batch.mesh.indices.len())
                .map_err(|_| "число индексов меша локации превышает u32".to_string())?;
            batches.push(LocationBatch {
                mesh: mesh_handle,
                material: material_handle,
                index_count,
            });
        }

        // Dynamic lighting: twilight ambient + cool moon key + strongest kit lights.
        let mut lighting = RenderLighting {
            ambient: [0.23, 0.27, 0.36],
            direction: [-0.38, -0.82, -0.43],
            direction_color: [0.55, 0.62, 0.82],
            ..RenderLighting::default()
        };
        let mut lights: Vec<_> = kit.lights.iter().collect();
        lights.sort_by(|left, right| {
            right
                .intensity
                .partial_cmp(&left.intensity)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.id.cmp(&right.id))
        });
        for light in lights.into_iter().take(MAX_RENDER_POINT_LIGHTS) {
            let gain = light.intensity.max(0.0);
            let point = PointLight {
                position: light.position,
                color: [
                    (light.color[0] * gain).clamp(0.0, 1.6),
                    (light.color[1] * gain).clamp(0.0, 1.6),
                    (light.color[2] * gain).clamp(0.0, 1.6),
                ],
                range: light.range.max(0.1),
            };
            // Ignore a single invalid light instead of losing the whole preview.
            let _ = lighting.with_point_light(point);
        }

        // Billboard particles derived from anchor emitters (best-effort).
        let particles = build_particles(renderer, &mut arena, &mut handles, &kit.particles);

        self.handles = handles;
        self.batches = batches;
        self.particles = particles;
        self.lighting = lighting;
        self.uploaded_revision = revision;
        self.loaded = true;
        Ok(())
    }

    /// Release location preview resources.
    pub fn release(&mut self, renderer: &mut dyn Renderer) {
        self.release_handles(renderer);
        self.uploaded_revision = 0;
    }
}

fn hash_id(id: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in id.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash.min(MAX_JSON_SAFE_INTEGER)
}

fn build_particles(
    renderer: &mut dyn Renderer,
    arena: &mut ResourceArena<()>,
    handles: &mut Vec<ResourceHandle>,
    emitters: &[threetone::environment_kit::KitParticleEmitter],
) -> Option<LocationParticles> {
    if emitters.is_empty() {
        return None;
    }
    let mut base = Vec::new();
    let mut phases = Vec::new();
    let mut speeds = Vec::new();
    for (index, emitter) in emitters.iter().enumerate() {
        if base.len() >= MAX_LOCATION_PARTICLES {
            break;
        }
        let mut rng = KitRng::new(hash_id(&emitter.id) ^ (index as u64).wrapping_mul(0x9E37_79B9));
        let count = PARTICLES_PER_EMITTER.min(MAX_LOCATION_PARTICLES - base.len());
        let radius = emitter.radius.max(0.15);
        let gain = emitter.intensity.clamp(0.0, 2.0);
        for _ in 0..count {
            let offset = match emitter.kind {
                KitParticleKind::Fire | KitParticleKind::Embers => {
                    let angle = rng.range(0.0, TAU);
                    let dist = rng.range(0.0, radius * 0.55);
                    [
                        angle.cos() * dist,
                        rng.range(0.0, radius * 1.8),
                        angle.sin() * dist,
                    ]
                }
                KitParticleKind::Water => {
                    let angle = rng.range(0.0, TAU);
                    let dist = radius * rng.range(0.5, 1.05);
                    [
                        angle.cos() * dist,
                        rng.range(0.0, radius * 0.5),
                        angle.sin() * dist,
                    ]
                }
                KitParticleKind::Portal => {
                    let angle = rng.range(0.0, TAU);
                    let dist = radius * rng.range(0.55, 1.05);
                    [
                        angle.cos() * dist,
                        rng.range(0.3, radius * 1.6),
                        angle.sin() * dist * 0.5,
                    ]
                }
                KitParticleKind::Fireflies => {
                    let angle = rng.range(0.0, TAU);
                    let dist = radius * rng.range(0.2, 1.2);
                    [
                        angle.cos() * dist,
                        rng.range(0.2, radius * 1.5),
                        angle.sin() * dist,
                    ]
                }
            };
            base.push(ParticleInstance {
                position: [
                    emitter.position[0] + offset[0],
                    emitter.position[1] + offset[1],
                    emitter.position[2] + offset[2],
                ],
                size: (0.07 + radius * 0.05) * (0.75 + gain * 0.25),
                rotation: rng.range(0.0, TAU),
                color: [
                    emitter.color[0].clamp(0.0, 1.0),
                    emitter.color[1].clamp(0.0, 1.0),
                    emitter.color[2].clamp(0.0, 1.0),
                    0.82,
                ],
            });
            phases.push(rng.range(0.0, TAU));
            speeds.push(rng.range(0.6, 1.5));
        }
    }
    if base.is_empty() {
        return None;
    }
    let capacity = base.len();
    let particle_material = Material::new([1.0, 1.0, 1.0, 1.0]).ok()?;
    let material_handle = arena.insert(()).ok()?;
    if renderer
        .upload_material(material_handle, &particle_material)
        .is_err()
    {
        return None;
    }
    handles.push(material_handle);
    let batch_handle = arena.insert(()).ok()?;
    if renderer
        .upload_particle_batch(batch_handle, capacity)
        .is_err()
    {
        return None;
    }
    if renderer.update_particle_batch(batch_handle, &base).is_err() {
        return None;
    }
    handles.push(batch_handle);
    let animated = base.clone();
    Some(LocationParticles {
        batch: batch_handle,
        material: material_handle,
        base,
        animated,
        phases,
        speeds,
    })
}
