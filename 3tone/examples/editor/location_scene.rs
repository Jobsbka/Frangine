//! 3D viewport preview for a native location scene.
//!
//! Converts a validated [`NativeScene`] into an [`EnvironmentKit`], renders sky,
//! terrain, water, dynamic modules, and static batches with procedural textures,
//! and derives lighting, point lights, and animated billboard particles from
//! scene entities and kit anchors.

use std::collections::{BTreeMap, BTreeSet};
use std::f32::consts::TAU;

use threetone::assets::TextureAsset;
use threetone::environment_kit::{
    generate_texture, material_spec, BuiltKitDynamic, KitMaterial, KitParticleEmitter,
    KitParticleKind, KitRng, KitSky, MAX_KIT_TOTAL_INDICES, MAX_NATIVE_PARTICLES,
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
pub const MAX_LOCATION_PARTICLES: usize = MAX_NATIVE_PARTICLES;
/// Particles generated per emitter anchor.
const PARTICLES_PER_EMITTER: usize = 8;
/// Deterministic preview cycle speed for dynamic modules (open/close ping-pong).
const DYNAMIC_PREVIEW_SPEED: f32 = 0.4;

/// Per-frame location inputs passed through the viewport scene.
pub struct LocationPreviewFrame<'a> {
    pub scene: &'a NativeScene,
    pub revision: u64,
    pub time: f32,
    /// Editor-side hidden object ids (kept out of rendering and picking).
    pub hidden: &'a BTreeSet<String>,
}

struct LocationBatch {
    mesh: ResourceHandle,
    material: ResourceHandle,
    index_count: u32,
    model: Mat4,
    dynamic: Option<usize>,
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
    uploaded_hidden: Vec<String>,
    loaded: bool,
    handles: Vec<ResourceHandle>,
    batches: Vec<LocationBatch>,
    sky_batches: usize,
    dynamics: Vec<BuiltKitDynamic>,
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
            uploaded_hidden: Vec::new(),
            loaded: false,
            handles: Vec::new(),
            batches: Vec::new(),
            sky_batches: 0,
            dynamics: Vec::new(),
            particles: None,
            lighting: RenderLighting::default(),
        }
    }

    fn release_handles(&mut self, renderer: &mut dyn Renderer) {
        for handle in self.handles.drain(..) {
            let _ = renderer.release_resource(handle);
        }
        self.batches.clear();
        self.sky_batches = 0;
        self.dynamics.clear();
        self.particles = None;
        self.uploaded_hidden.clear();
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
        self.ensure_uploaded(renderer, frame.scene, frame.revision, frame.hidden)?;
        let _ = (view, projection);
        if self.sky_batches > 0 {
            // Sky dome/moon are authored as soft sky surfaces; render with a gentle
            // unlit-style ambient so the dusk palette reads without washing props.
            let sky_lighting = RenderLighting {
                ambient: [1.08, 1.04, 1.0],
                direction: [0.0, 1.0, 0.0],
                direction_color: [0.0, 0.0, 0.0],
                ..RenderLighting::default()
            };
            commands.push(DrawCommand::SetLighting(Box::new(sky_lighting)));
            for batch in &self.batches[..self.sky_batches] {
                commands.push(DrawCommand::DrawIndexed {
                    mesh: batch.mesh,
                    material: batch.material,
                    model: batch.model,
                    index_count: batch.index_count,
                });
            }
        }
        commands.push(DrawCommand::SetLighting(Box::new(self.lighting)));
        let time = if frame.time.is_finite() {
            frame.time
        } else {
            0.0
        };
        let mut dynamic_models = Vec::with_capacity(self.dynamics.len());
        for dynamic in &self.dynamics {
            let raw = (time * DYNAMIC_PREVIEW_SPEED + dynamic.phase).rem_euclid(2.0);
            let fraction = if raw <= 1.0 { raw } else { 2.0 - raw };
            let model = dynamic
                .transform_at(fraction)
                .ok()
                .and_then(|motor| motor.to_matrix().ok())
                .unwrap_or_else(identity);
            dynamic_models.push(model);
        }
        for batch in &self.batches[self.sky_batches..] {
            let model = match batch.dynamic {
                Some(index) => dynamic_models.get(index).copied().unwrap_or_else(identity),
                None => batch.model,
            };
            commands.push(DrawCommand::DrawIndexed {
                mesh: batch.mesh,
                material: batch.material,
                model,
                index_count: batch.index_count,
            });
        }
        if let Some(particles) = self.particles.as_mut() {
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
                model: identity(),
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
        hidden: &BTreeSet<String>,
    ) -> Result<(), String> {
        if self.loaded && self.uploaded_revision == revision && self.hidden_matches(hidden) {
            return Ok(());
        }
        self.release_handles(renderer);
        let kit = scene
            .build_kit()
            .map_err(|error| format!("сборка environment kit: {error}"))?;
        let mut dynamic_ids = scene.dynamic_object_ids();
        for id in hidden {
            dynamic_ids.insert(id.clone());
        }
        let merged = kit
            .merged_batches_excluding(&dynamic_ids)
            .map_err(|error| format!("слияние батчей локации: {error}"))?;
        let mut arena = ResourceArena::new();
        for _ in 0..LOCATION_HANDLE_BASE_SLOT {
            arena
                .insert(())
                .map_err(|error| format!("аллокация ресурсов локации: {error}"))?;
        }
        let mut handles: Vec<ResourceHandle> = Vec::new();
        let mut batches: Vec<LocationBatch> = Vec::new();
        let mut sky_batches = 0_usize;
        let mut material_cache: BTreeMap<KitMaterial, ResourceHandle> = BTreeMap::new();
        let mut total_indices = 0_usize;

        // 1. Sky dome and moon (drawn first).
        if let Some(sky) = &kit.sky {
            let sky_mesh_batches = sky
                .build_batches()
                .map_err(|error| format!("геометрия неба: {error}"))?;
            for batch in &sky_mesh_batches {
                let material = upload_material(
                    renderer,
                    &mut arena,
                    &mut handles,
                    scene,
                    Some(sky),
                    batch.material,
                    &mut material_cache,
                )?;
                let item = upload_mesh_batch(
                    renderer,
                    &mut arena,
                    &mut handles,
                    material,
                    &batch.mesh,
                    batch.material.id(),
                    identity(),
                    None,
                    &mut total_indices,
                )?;
                batches.push(item);
            }
            sky_batches = batches.len();
        }

        // 2. Terrain heightfield split by biome/slope materials.
        if let Some(terrain) = &kit.terrain {
            let mesh = terrain
                .build_mesh()
                .map_err(|error| format!("меш террейна: {error}"))?;
            for batch in &mesh.batches {
                let material = upload_material(
                    renderer,
                    &mut arena,
                    &mut handles,
                    scene,
                    kit.sky.as_ref(),
                    batch.material,
                    &mut material_cache,
                )?;
                let item = upload_mesh_batch(
                    renderer,
                    &mut arena,
                    &mut handles,
                    material,
                    &batch.mesh,
                    batch.material.id(),
                    identity(),
                    None,
                    &mut total_indices,
                )?;
                batches.push(item);
            }
        }

        // 3. Static object batches (dynamic ids excluded).
        for batch in &merged {
            let material = upload_material(
                renderer,
                &mut arena,
                &mut handles,
                scene,
                kit.sky.as_ref(),
                batch.material,
                &mut material_cache,
            )?;
            let item = upload_mesh_batch(
                renderer,
                &mut arena,
                &mut handles,
                material,
                &batch.mesh,
                batch.material.id(),
                identity(),
                None,
                &mut total_indices,
            )?;
            batches.push(item);
        }

        // 4. Water basins with tinted water surface material.
        for water in &kit.waters {
            let mesh = water
                .build_mesh()
                .map_err(|error| format!("меш воды {}: {error}", water.id))?;
            let (texture_kind, texture_size, texture_seed) =
                if let Some(decl) = scene.material(KitMaterial::Water) {
                    (decl.texture, decl.texture_size, decl.texture_seed)
                } else {
                    let spec = material_spec(KitMaterial::Water);
                    (spec.texture, 64, 1)
                };
            let texture_handle = if let Some(kind) = texture_kind {
                let texture = generate_texture(kind, texture_size, texture_seed)
                    .map_err(|error| format!("текстура воды: {error}"))?;
                let handle = arena
                    .insert(())
                    .map_err(|error| format!("аллокация текстуры воды: {error}"))?;
                renderer
                    .upload_texture(handle, &texture)
                    .map_err(|error| format!("загрузка текстуры воды: {error}"))?;
                handles.push(handle);
                Some(handle)
            } else {
                None
            };
            let albedo = [water.color[0], water.color[1], water.color[2], 1.0];
            let material = match texture_handle {
                Some(texture) => Material::with_texture(albedo, texture),
                None => Material::new(albedo),
            }
            .map_err(|error| format!("материал воды {}: {error}", water.id))?;
            let material_handle = arena
                .insert(())
                .map_err(|error| format!("аллокация материала воды: {error}"))?;
            renderer
                .upload_material(material_handle, &material)
                .map_err(|error| format!("загрузка материала воды: {error}"))?;
            handles.push(material_handle);
            let mesh_handle = arena
                .insert(())
                .map_err(|error| format!("аллокация меша воды: {error}"))?;
            renderer
                .upload_mesh(mesh_handle, &mesh)
                .map_err(|error| format!("загрузка меша воды {}: {error}", water.id))?;
            handles.push(mesh_handle);
            total_indices = total_indices.saturating_add(mesh.indices.len());
            if total_indices > MAX_KIT_TOTAL_INDICES {
                return Err("индексов локации больше лимита".into());
            }
            let index_count = u32::try_from(mesh.indices.len())
                .map_err(|_| "число индексов воды превышает u32".to_string())?;
            batches.push(LocationBatch {
                mesh: mesh_handle,
                material: material_handle,
                index_count,
                model: identity(),
                dynamic: None,
            });
        }

        // 5. Dynamic modules rendered in local space with animated transforms.
        for (dynamic_index, dynamic) in kit.dynamics.iter().enumerate() {
            let object = kit
                .objects
                .iter()
                .find(|object| object.id == dynamic.object_id)
                .ok_or_else(|| {
                    format!(
                        "динамический модуль {} ссылается на неизвестный объект {}",
                        dynamic.id, dynamic.object_id
                    )
                })?;
            if hidden.contains(&object.id) {
                continue;
            }
            for batch in &object.module.batches {
                let material = upload_material(
                    renderer,
                    &mut arena,
                    &mut handles,
                    scene,
                    kit.sky.as_ref(),
                    batch.material,
                    &mut material_cache,
                )?;
                let item = upload_mesh_batch(
                    renderer,
                    &mut arena,
                    &mut handles,
                    material,
                    &batch.mesh,
                    batch.material.id(),
                    identity(),
                    Some(dynamic_index),
                    &mut total_indices,
                )?;
                batches.push(item);
            }
        }

        if batches.is_empty() {
            return Err("в локации нет пригодных для отрисовки мешей".into());
        }

        // Dynamic lighting: authored moonlight/ambient/fog or twilight fallback.
        let mut lighting = match &kit.lighting {
            Some(lighting) => lighting.to_render_lighting(),
            None => RenderLighting {
                ambient: [0.20, 0.24, 0.34],
                direction: [-0.42, 0.62, -0.66],
                direction_color: [0.62, 0.72, 0.92],
                ..RenderLighting::default()
            },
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

        // Billboard particles derived from kit anchors and explicit scene emitters.
        let particles = build_particles(renderer, &mut arena, &mut handles, &kit.particles);

        self.handles = handles;
        self.batches = batches;
        self.sky_batches = sky_batches;
        self.dynamics = kit.dynamics;
        self.particles = particles;
        self.lighting = lighting;
        self.uploaded_revision = revision;
        self.uploaded_hidden = hidden.iter().cloned().collect();
        self.loaded = true;
        Ok(())
    }

    fn hidden_matches(&self, hidden: &BTreeSet<String>) -> bool {
        self.uploaded_hidden.len() == hidden.len()
            && self
                .uploaded_hidden
                .iter()
                .zip(hidden.iter())
                .all(|(left, right)| left == right)
    }

    /// Release location preview resources.
    pub fn release(&mut self, renderer: &mut dyn Renderer) {
        self.release_handles(renderer);
        self.uploaded_revision = 0;
        self.uploaded_hidden.clear();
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

#[allow(clippy::too_many_arguments)]
fn upload_material(
    renderer: &mut dyn Renderer,
    arena: &mut ResourceArena<()>,
    handles: &mut Vec<ResourceHandle>,
    scene: &NativeScene,
    sky: Option<&KitSky>,
    material: KitMaterial,
    cache: &mut BTreeMap<KitMaterial, ResourceHandle>,
) -> Result<ResourceHandle, String> {
    if let Some(handle) = cache.get(&material) {
        return Ok(*handle);
    }
    let declaration = scene.material(material);
    let spec = material_spec(material);
    let albedo = declaration.map_or(spec.albedo, |decl| decl.albedo);
    let texture_kind = declaration.map_or(spec.texture, |decl| decl.texture);
    let texture_size = declaration.map_or(64, |decl| decl.texture_size);
    let texture_seed = declaration.map_or(1, |decl| decl.texture_seed);
    let texture_handle = match (material, texture_kind) {
        (KitMaterial::Sky, _) => {
            let texture = match sky {
                Some(sky) => sky
                    .render_texture(texture_size)
                    .map_err(|error| format!("текстура неба: {error}"))?,
                None => generate_texture(
                    threetone::environment_kit::KitTextureKind::SkyNight,
                    texture_size,
                    texture_seed,
                )
                .map_err(|error| format!("текстура неба: {error}"))?,
            };
            let handle = arena
                .insert(())
                .map_err(|error| format!("аллокация текстуры неба: {error}"))?;
            renderer
                .upload_texture(handle, &texture)
                .map_err(|error| format!("загрузка текстуры неба: {error}"))?;
            handles.push(handle);
            Some(handle)
        }
        (_, Some(kind)) => {
            let texture: TextureAsset = generate_texture(kind, texture_size, texture_seed)
                .map_err(|error| format!("текстура {}: {error}", material.id()))?;
            let handle = arena
                .insert(())
                .map_err(|error| format!("аллокация текстуры локации: {error}"))?;
            renderer
                .upload_texture(handle, &texture)
                .map_err(|error| format!("загрузка текстуры {}: {error}", material.id()))?;
            handles.push(handle);
            Some(handle)
        }
        (_, None) => None,
    };
    let material_asset = match texture_handle {
        Some(texture) => Material::with_texture(albedo, texture),
        None => Material::new(albedo),
    }
    .map_err(|error| format!("материал {}: {error}", material.id()))?;
    let material_handle = arena
        .insert(())
        .map_err(|error| format!("аллокация материала локации: {error}"))?;
    renderer
        .upload_material(material_handle, &material_asset)
        .map_err(|error| format!("загрузка материала {}: {error}", material.id()))?;
    handles.push(material_handle);
    cache.insert(material, material_handle);
    Ok(material_handle)
}

#[allow(clippy::too_many_arguments)]
fn upload_mesh_batch(
    renderer: &mut dyn Renderer,
    arena: &mut ResourceArena<()>,
    handles: &mut Vec<ResourceHandle>,
    material: ResourceHandle,
    batch: &threetone::assets::MeshAsset,
    material_label: &str,
    model: Mat4,
    dynamic: Option<usize>,
    total_indices: &mut usize,
) -> Result<LocationBatch, String> {
    *total_indices = total_indices.saturating_add(batch.indices.len());
    if *total_indices > MAX_KIT_TOTAL_INDICES {
        return Err("индексов локации больше лимита".into());
    }
    let mesh_handle = arena
        .insert(())
        .map_err(|error| format!("аллокация меша локации: {error}"))?;
    renderer
        .upload_mesh(mesh_handle, batch)
        .map_err(|error| format!("загрузка меша {material_label}: {error}"))?;
    handles.push(mesh_handle);
    let index_count = u32::try_from(batch.indices.len())
        .map_err(|_| "число индексов меша локации превышает u32".to_string())?;
    Ok(LocationBatch {
        mesh: mesh_handle,
        material,
        index_count,
        model,
        dynamic,
    })
}

fn build_particles(
    renderer: &mut dyn Renderer,
    arena: &mut ResourceArena<()>,
    handles: &mut Vec<ResourceHandle>,
    emitters: &[KitParticleEmitter],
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
        let direction = emitter.direction;
        let dir_len = (direction[0] * direction[0]
            + direction[1] * direction[1]
            + direction[2] * direction[2])
            .sqrt();
        let dir = if dir_len.is_finite() && dir_len > 1e-6 {
            [
                direction[0] / dir_len,
                direction[1] / dir_len,
                direction[2] / dir_len,
            ]
        } else {
            [0.0, 1.0, 0.0]
        };
        let drift = radius * 0.12;
        for _ in 0..count {
            let offset = match emitter.kind {
                KitParticleKind::Fire | KitParticleKind::Embers | KitParticleKind::Spark => {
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
                KitParticleKind::Dust => {
                    let angle = rng.range(0.0, TAU);
                    let dist = radius * rng.range(0.1, 0.9);
                    [
                        angle.cos() * dist,
                        rng.range(0.0, radius * 0.45),
                        angle.sin() * dist,
                    ]
                }
                KitParticleKind::Smoke => {
                    let angle = rng.range(0.0, TAU);
                    let dist = radius * rng.range(0.0, 0.35);
                    [
                        angle.cos() * dist,
                        rng.range(0.1, radius * 1.15),
                        angle.sin() * dist,
                    ]
                }
                KitParticleKind::Mote => {
                    let angle = rng.range(0.0, TAU);
                    let dist = radius * rng.range(0.15, 1.1);
                    [
                        angle.cos() * dist,
                        rng.range(0.1, radius * 1.2),
                        angle.sin() * dist,
                    ]
                }
            };
            base.push(ParticleInstance {
                position: [
                    emitter.position[0] + offset[0] + dir[0] * drift,
                    emitter.position[1] + offset[1] + dir[1] * drift,
                    emitter.position[2] + offset[2] + dir[2] * drift,
                ],
                size: ((0.07 + radius * 0.05) * emitter.size * (0.75 + gain * 0.25))
                    .clamp(0.02, 0.6),
                rotation: rng.range(0.0, TAU),
                color: [
                    emitter.color[0].clamp(0.0, 1.0),
                    emitter.color[1].clamp(0.0, 1.0),
                    emitter.color[2].clamp(0.0, 1.0),
                    0.82,
                ],
            });
            phases.push(rng.range(0.0, TAU));
            speeds.push(rng.range(0.6, 1.5) * emitter.speed.max(0.05));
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

/// Collect deterministic counts of scene entities for diagnostics/tests.
#[must_use]
pub fn scene_entity_summary(scene: &NativeScene) -> String {
    let dynamic_ids: BTreeSet<String> = scene.dynamic_object_ids();
    format!(
        "объекты: {} (статических {}, динамических {}), материалы: {}, свет: {}, частицы: {}, террейн: {}, небо: {}, вода: {}, динамика: {}",
        scene.objects.len(),
        scene.objects.len().saturating_sub(dynamic_ids.len()),
        dynamic_ids.len(),
        scene.materials.len(),
        scene.lights.len(),
        scene.particles.len(),
        i32::from(scene.terrain.is_some()),
        i32::from(scene.sky.is_some()),
        scene.waters.len(),
        scene.dynamics.len(),
    )
}
