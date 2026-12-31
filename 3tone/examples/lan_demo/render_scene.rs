//! Kit-backed courtyard scene resources, GPU upload and frame recording.

use std::collections::{BTreeMap, BTreeSet};

use threetone::assets::{MeshAsset, TextureAsset};
use threetone::environment_kit::{
    generate_texture, material_spec, EnvironmentKit, KitMaterial, TerrainMesh,
};
use threetone::ga::Motor;
use threetone::native_scene::NativeScene;
use threetone::net::PlayerState;
use threetone::particles::ParticleInstance;
use threetone::render::{
    identity, reflected_view_matrix, reflected_view_projection, Camera, CommandBuffer, DrawCommand,
    Mat4, Material, ReflectionPlane, ReflectionSurfaceParams, RenderLighting, Renderer,
    MAX_RENDER_POINT_LIGHTS,
};
use threetone::resource::{ResourceArena, ResourceHandle};

use crate::characters::{
    CharacterAsset, CharacterMotion, CharacterSet, CHARACTER_KITTEN, CHARACTER_KNIGHT,
};
#[cfg(test)]
use crate::gfx::MeshBuilder;
use crate::gfx::{motor_pose, V3};
use crate::hud::{WINDOW_HEIGHT, WINDOW_WIDTH};
#[cfg(test)]
use crate::location::POOL_RADIUS;
use crate::location::{WorldState, POOL_CENTER, POOL_SURFACE_Y};

type DynamicGroupSource = (String, String, Vec<(MeshAsset, KitMaterial)>);

const SCENE_JSON: &str = include_str!("../editor/locations/dvor_u_prohoda.native.json");

#[cfg(test)]
const FULL_UV: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

const REFLECTION_WIDTH: u32 = 1280;
const REFLECTION_HEIGHT: u32 = 720;
const MAIN_CLEAR_COLOR: [f32; 4] = [0.035, 0.045, 0.085, 1.0];
const REFLECTION_CLIP_BIAS: f32 = 0.0015;

struct StaticBatch {
    mesh: ResourceHandle,
    material: ResourceHandle,
    indices: u32,
    include_in_reflection: bool,
}

struct DynamicGroup {
    dynamic_id: String,
    object_id: String,
    batches: Vec<(ResourceHandle, ResourceHandle, u32)>,
}

struct DynamicMesh {
    mesh: ResourceHandle,
    indices: u32,
}

struct DynamicHandles {
    knight: DynamicMesh,
    knight_body: DynamicMesh,
    kitten: DynamicMesh,
}

struct DynamicMaterials {
    knight: ResourceHandle,
    kitten: ResourceHandle,
    particle: ResourceHandle,
}

pub struct SceneResources {
    uploaded: bool,
    #[cfg(test)]
    scene: NativeScene,
    kit: EnvironmentKit,
    #[cfg(test)]
    dynamic_ids: Vec<String>,
    textures: Vec<TextureAsset>,
    texture_handles: Vec<ResourceHandle>,
    materials: Vec<Material>,
    material_handles: Vec<ResourceHandle>,
    pending_meshes: Vec<MeshAsset>,
    mesh_handles: Vec<ResourceHandle>,
    sky_batches: Vec<StaticBatch>,
    terrain_batches: Vec<StaticBatch>,
    static_batches: Vec<StaticBatch>,
    dynamic_groups: Vec<DynamicGroup>,
    pool_surface_mesh: ResourceHandle,
    pool_surface_indices: u32,
    mirror_material: ResourceHandle,
    reflection_material: ResourceHandle,
    dynamic_handles: DynamicHandles,
    dynamic_materials: DynamicMaterials,
    particle_batch: ResourceHandle,
    particle_support: bool,
    reflection_target: ResourceHandle,
    reflection_enabled: bool,
    characters: CharacterSet,
}

impl SceneResources {
    pub fn new() -> Result<Self, String> {
        let scene = NativeScene::from_json_str(SCENE_JSON)
            .map_err(|error| format!("загрузка native-сцены: {error}"))?;
        let kit = scene
            .build_kit()
            .map_err(|error| format!("сборка environment kit: {error}"))?;

        let dynamic_ids_set = scene.dynamic_object_ids();
        #[cfg(test)]
        let dynamic_ids: Vec<String> = dynamic_ids_set.iter().cloned().collect();

        let merged_static = kit
            .merged_batches_excluding(&dynamic_ids_set)
            .map_err(|error| format!("объединение статических батчей: {error}"))?;

        let terrain_mesh: Option<TerrainMesh> = match &kit.terrain {
            Some(terrain) => Some(
                terrain
                    .build_mesh()
                    .map_err(|error| format!("построение террейна: {error}"))?,
            ),
            None => None,
        };

        let sky_kit_batches = match &kit.sky {
            Some(sky) => sky
                .build_batches()
                .map_err(|error| format!("построение неба: {error}"))?,
            None => Vec::new(),
        };

        let water_meshes: Vec<MeshAsset> = kit
            .waters
            .iter()
            .map(|water| {
                water
                    .build_mesh()
                    .map_err(|error| format!("построение воды: {error}"))
            })
            .collect::<Result<Vec<_>, _>>()?;

        // Dynamic groups source.
        let mut dynamic_groups_src: Vec<DynamicGroupSource> = Vec::new();
        for dynamic in &kit.dynamics {
            let object = kit
                .objects
                .iter()
                .find(|object| object.id == dynamic.object_id)
                .ok_or_else(|| {
                    format!(
                        "динамический объект '{}' не найден в kit",
                        dynamic.object_id
                    )
                })?;
            let mut batches = Vec::new();
            for batch in &object.module.batches {
                let material = object.material.unwrap_or(batch.material);
                batches.push((batch.mesh.clone(), material));
            }
            dynamic_groups_src.push((dynamic.id.clone(), dynamic.object_id.clone(), batches));
        }

        // Used materials.
        let mut used: BTreeSet<KitMaterial> = BTreeSet::new();
        for batch in &merged_static {
            used.insert(batch.material);
        }
        if let Some(terrain) = &terrain_mesh {
            for batch in &terrain.batches {
                used.insert(batch.material);
            }
        }
        for batch in &sky_kit_batches {
            used.insert(batch.material);
        }
        used.insert(KitMaterial::Water);
        for (_, _, batches) in &dynamic_groups_src {
            for (_, material) in batches {
                used.insert(*material);
            }
        }
        for material in &scene.materials {
            used.insert(material.id);
        }

        // Textures + material declarations.
        let mut material_decls: Vec<(KitMaterial, [f32; 4])> = Vec::new();
        let mut textures: Vec<TextureAsset> = Vec::new();
        let mut texture_slot_for_material: BTreeMap<KitMaterial, Option<usize>> = BTreeMap::new();
        for kit_material in &used {
            let declaration = scene.material(*kit_material);
            let spec = material_spec(*kit_material);
            let albedo = declaration.map_or(spec.albedo, |material| material.albedo);
            let texture_kind = declaration.map_or(spec.texture, |material| material.texture);
            let texture_size = declaration.map_or(64u32, |material| material.texture_size);
            let texture_seed = declaration.map_or(1u64, |material| material.texture_seed);
            let tex_index = if let Some(kind) = texture_kind {
                let texture = if (*kit_material == KitMaterial::Sky
                    || *kit_material == KitMaterial::Moon)
                    && kit.sky.is_some()
                {
                    kit.sky
                        .as_ref()
                        .ok_or_else(|| "небо отсутствует".to_string())?
                        .render_texture(texture_size)
                        .map_err(|error| format!("текстура неба: {error}"))?
                } else {
                    generate_texture(kind, texture_size, texture_seed)
                        .map_err(|error| format!("текстура {}: {error}", kit_material.id()))?
                };
                let idx = textures.len();
                textures.push(texture);
                Some(idx)
            } else {
                None
            };
            texture_slot_for_material.insert(*kit_material, tex_index);
            material_decls.push((*kit_material, albedo));
        }

        // Mesh collection.
        let mut pending_meshes: Vec<MeshAsset> = Vec::new();
        let push_mesh = |mesh: MeshAsset, pending: &mut Vec<MeshAsset>| -> usize {
            let idx = pending.len();
            pending.push(mesh);
            idx
        };

        let mut static_mesh_indices: Vec<usize> = Vec::new();
        for batch in &merged_static {
            static_mesh_indices.push(push_mesh(batch.mesh.clone(), &mut pending_meshes));
        }

        let mut terrain_mesh_indices: Vec<usize> = Vec::new();
        if let Some(terrain) = &terrain_mesh {
            for batch in &terrain.batches {
                terrain_mesh_indices.push(push_mesh(batch.mesh.clone(), &mut pending_meshes));
            }
        }

        let mut sky_mesh_indices: Vec<usize> = Vec::new();
        for batch in &sky_kit_batches {
            sky_mesh_indices.push(push_mesh(batch.mesh.clone(), &mut pending_meshes));
        }

        let mut water_mesh_indices: Vec<usize> = Vec::new();
        for mesh in &water_meshes {
            water_mesh_indices.push(push_mesh(mesh.clone(), &mut pending_meshes));
        }

        let mut dynamic_mesh_indices: Vec<Vec<usize>> = Vec::new();
        for (_, _, batches) in &dynamic_groups_src {
            let mut indices = Vec::new();
            for (mesh, _) in batches {
                indices.push(push_mesh(mesh.clone(), &mut pending_meshes));
            }
            dynamic_mesh_indices.push(indices);
        }

        let mut arena = ResourceArena::new();
        let mut texture_handles = Vec::with_capacity(textures.len());
        for _ in 0..textures.len() {
            texture_handles.push(insert_handle(&mut arena)?);
        }
        let mut materials: Vec<Material> = Vec::with_capacity(material_decls.len());
        let mut material_handles = Vec::with_capacity(material_decls.len());
        let mut material_slot: BTreeMap<KitMaterial, usize> = BTreeMap::new();
        for (index, (kit_material, albedo)) in material_decls.iter().enumerate() {
            let tex_index = texture_slot_for_material
                .get(kit_material)
                .copied()
                .flatten();
            let material = if let Some(tex_index) = tex_index {
                let handle = *texture_handles
                    .get(tex_index)
                    .ok_or_else(|| "индекс текстуры материала вне диапазона".to_string())?;
                Material::with_texture(*albedo, handle)
                    .map_err(|error| format!("материал сцены: {error}"))?
            } else {
                Material::new(*albedo).map_err(|error| format!("материал сцены: {error}"))?
            };
            materials.push(material);
            material_handles.push(insert_handle(&mut arena)?);
            material_slot.insert(*kit_material, index);
        }

        let mut mesh_handles = Vec::with_capacity(pending_meshes.len());
        for _ in 0..pending_meshes.len() {
            mesh_handles.push(insert_handle(&mut arena)?);
        }

        let map_material_handle = |kit_material: KitMaterial,
                                   material_slot: &BTreeMap<KitMaterial, usize>,
                                   material_handles: &[ResourceHandle]|
         -> Result<ResourceHandle, String> {
            material_slot
                .get(&kit_material)
                .and_then(|idx| material_handles.get(*idx).copied())
                .ok_or_else(|| format!("дескриптор материала {} вне диапазона", kit_material.id()))
        };

        // Sky batches.
        let mut sky_batches = Vec::new();
        for (index, batch) in sky_kit_batches.iter().enumerate() {
            let mesh_handle = *mesh_handles
                .get(sky_mesh_indices[index])
                .ok_or_else(|| "дескриптор меша неба вне диапазона".to_string())?;
            let mat_idx = *material_slot
                .get(&batch.material)
                .ok_or_else(|| "индекс материала неба вне диапазона".to_string())?;
            let material_handle = *material_handles
                .get(mat_idx)
                .ok_or_else(|| "дескриптор материала неба вне диапазона".to_string())?;
            let indices = u32::try_from(batch.mesh.indices.len())
                .map_err(|_| "число индексов меша неба превышает u32".to_string())?;
            sky_batches.push(StaticBatch {
                mesh: mesh_handle,
                material: material_handle,
                indices,
                include_in_reflection: true,
            });
        }

        // Terrain batches.
        let mut terrain_batches = Vec::new();
        if let Some(terrain) = &terrain_mesh {
            for (index, batch) in terrain.batches.iter().enumerate() {
                let mesh_handle = *mesh_handles
                    .get(terrain_mesh_indices[index])
                    .ok_or_else(|| "дескриптор меша террейна вне диапазона".to_string())?;
                let mat_idx = *material_slot
                    .get(&batch.material)
                    .ok_or_else(|| "индекс материала террейна вне диапазона".to_string())?;
                let material_handle = *material_handles
                    .get(mat_idx)
                    .ok_or_else(|| "дескриптор материала террейна вне диапазона".to_string())?;
                let indices = u32::try_from(batch.mesh.indices.len())
                    .map_err(|_| "число индексов меша террейна превышает u32".to_string())?;
                terrain_batches.push(StaticBatch {
                    mesh: mesh_handle,
                    material: material_handle,
                    indices,
                    include_in_reflection: true,
                });
            }
        }

        // Static merged batches.
        let mut static_batches = Vec::new();
        for (index, batch) in merged_static.iter().enumerate() {
            let mesh_handle = *mesh_handles
                .get(static_mesh_indices[index])
                .ok_or_else(|| "дескриптор меша статического объекта вне диапазона".to_string())?;
            let mat_idx = *material_slot
                .get(&batch.material)
                .ok_or_else(|| "индекс материала статического объекта вне диапазона".to_string())?;
            let material_handle = *material_handles.get(mat_idx).ok_or_else(|| {
                "дескриптор материала статического объекта вне диапазона".to_string()
            })?;
            let indices = u32::try_from(batch.mesh.indices.len()).map_err(|_| {
                "число индексов меша статического объекта превышает u32".to_string()
            })?;
            static_batches.push(StaticBatch {
                mesh: mesh_handle,
                material: material_handle,
                indices,
                include_in_reflection: true,
            });
        }

        // Water.
        if water_mesh_indices.is_empty() {
            return Err("водные поверхности отсутствуют в сцене".to_string());
        }
        let water_mesh_handle = *mesh_handles
            .get(water_mesh_indices[0])
            .ok_or_else(|| "дескриптор меша воды вне диапазона".to_string())?;
        let water_indices = u32::try_from(water_meshes[0].indices.len())
            .map_err(|_| "число индексов меша воды превышает u32".to_string())?;
        let water_material =
            map_material_handle(KitMaterial::Water, &material_slot, &material_handles)?;

        // Dynamic groups handles.
        let mut dynamic_groups = Vec::new();
        for (gi, (dynamic_id, object_id, batches)) in dynamic_groups_src.iter().enumerate() {
            let mut handles = Vec::new();
            for (bi, (_, material)) in batches.iter().enumerate() {
                let mesh_handle =
                    *mesh_handles
                        .get(dynamic_mesh_indices[gi][bi])
                        .ok_or_else(|| {
                            "дескриптор меша динамического объекта вне диапазона".to_string()
                        })?;
                let mat_idx = *material_slot.get(material).ok_or_else(|| {
                    "индекс материала динамического объекта вне диапазона".to_string()
                })?;
                let material_handle = *material_handles.get(mat_idx).ok_or_else(|| {
                    "дескриптор материала динамического объекта вне диапазона".to_string()
                })?;
                let indices = u32::try_from(batches[bi].0.indices.len()).map_err(|_| {
                    "число индексов меша динамического объекта превышает u32".to_string()
                })?;
                handles.push((mesh_handle, material_handle, indices));
            }
            dynamic_groups.push(DynamicGroup {
                dynamic_id: dynamic_id.clone(),
                object_id: object_id.clone(),
                batches: handles,
            });
        }

        let reflection_material_handle = insert_handle(&mut arena)?;
        let mirror_material = water_material;
        let particle_batch = insert_handle(&mut arena)?;
        let reflection_target = insert_handle(&mut arena)?;

        let first_handle = *mesh_handles
            .first()
            .ok_or_else(|| "дескриптор меша вне диапазона".to_string())?;

        let characters = CharacterSet::load(&mut arena);

        let dynamic_handles = DynamicHandles {
            knight: DynamicMesh {
                mesh: match characters.get(CHARACTER_KNIGHT) {
                    Some(asset) => asset.handles.mesh,
                    None => first_handle,
                },
                indices: 0,
            },
            knight_body: DynamicMesh {
                mesh: match characters.get(CHARACTER_KNIGHT) {
                    Some(asset) => asset.handles.mesh,
                    None => first_handle,
                },
                indices: 0,
            },
            kitten: DynamicMesh {
                mesh: match characters.get(CHARACTER_KITTEN) {
                    Some(asset) => asset.handles.mesh,
                    None => first_handle,
                },
                indices: 0,
            },
        };

        let map_material_handle2 = |kit_material: KitMaterial| -> Result<ResourceHandle, String> {
            material_slot
                .get(&kit_material)
                .and_then(|idx| material_handles.get(*idx).copied())
                .ok_or_else(|| format!("дескриптор материала {} вне диапазона", kit_material.id()))
        };
        let dynamic_materials = DynamicMaterials {
            knight: match characters.get(CHARACTER_KNIGHT) {
                Some(asset) => asset.handles.material,
                None => map_material_handle2(KitMaterial::Metal)?,
            },
            kitten: match characters.get(CHARACTER_KITTEN) {
                Some(asset) => asset.handles.material,
                None => map_material_handle2(KitMaterial::Silver)?,
            },
            particle: map_material_handle2(KitMaterial::GlowTeal)?,
        };

        Ok(Self {
            uploaded: false,
            #[cfg(test)]
            scene,
            kit,
            #[cfg(test)]
            dynamic_ids,
            textures,
            texture_handles,
            materials,
            material_handles,
            pending_meshes,
            mesh_handles,
            sky_batches,
            terrain_batches,
            static_batches,
            dynamic_groups,
            pool_surface_mesh: water_mesh_handle,
            pool_surface_indices: water_indices,
            mirror_material,
            reflection_material: reflection_material_handle,
            dynamic_handles,
            dynamic_materials,
            particle_batch,
            particle_support: false,
            reflection_target,
            reflection_enabled: false,
            characters,
        })
    }

    pub fn reflection_active(&self) -> bool {
        self.reflection_enabled
    }

    pub fn scene_lighting(&self, world: &WorldState, time: f32) -> Result<RenderLighting, String> {
        let mut lighting = crate::fx::build_lighting(world, time)?;
        if let Some(kit_lighting) = &self.kit.lighting {
            let base = kit_lighting.to_render_lighting();
            lighting.ambient = base.ambient;
            lighting.direction = base.direction;
            lighting.direction_color = base.direction_color;
        }
        lighting.point_light_count = 0;
        lighting.point_lights.fill(threetone::render::PointLight {
            position: [0.0, 0.0, 0.0],
            color: [0.0, 0.0, 0.0],
            range: 1.0,
        });
        let mut count = 0u8;
        for light in &self.kit.lights {
            if count as usize >= MAX_RENDER_POINT_LIGHTS {
                break;
            }
            if !light.position.iter().all(|v| v.is_finite())
                || !light.color.iter().all(|v| v.is_finite())
                || !light.range.is_finite()
                || !light.intensity.is_finite()
            {
                continue;
            }
            let range = if light.range > 0.0 { light.range } else { 1.0 };
            let color = [
                light.color[0] * light.intensity.max(0.0),
                light.color[1] * light.intensity.max(0.0),
                light.color[2] * light.intensity.max(0.0),
            ];
            if !color.iter().all(|v| v.is_finite()) {
                continue;
            }
            lighting.point_lights[count as usize] = threetone::render::PointLight {
                position: light.position,
                color,
                range,
            };
            count += 1;
        }
        lighting.point_light_count = count;
        lighting
            .validate()
            .map_err(|error| format!("освещение сцены: {error}"))?;
        Ok(lighting)
    }

    pub fn reflection_size() -> (u32, u32) {
        (REFLECTION_WIDTH, REFLECTION_HEIGHT)
    }

    pub fn character_summary(&self) -> String {
        self.characters.summary()
    }

    pub fn has_rigged_character(&self, slot: usize) -> bool {
        self.characters.get(slot).is_some()
    }

    #[cfg(test)]
    pub fn scene(&self) -> &NativeScene {
        &self.scene
    }

    pub fn kit(&self) -> &EnvironmentKit {
        &self.kit
    }

    #[cfg(test)]
    pub fn dynamic_object_ids(&self) -> &[String] {
        &self.dynamic_ids
    }

    fn upload(&mut self, renderer: &mut dyn Renderer) -> Result<(), String> {
        if self.uploaded {
            return Ok(());
        }
        for (index, texture) in self.textures.iter().enumerate() {
            let handle = *self
                .texture_handles
                .get(index)
                .ok_or_else(|| "индекс текстуры вне диапазона".to_string())?;
            renderer
                .upload_texture(handle, texture)
                .map_err(|error| format!("загрузка текстуры сцены: {error}"))?;
        }
        for (index, mesh) in self.pending_meshes.iter().enumerate() {
            let handle = *self
                .mesh_handles
                .get(index)
                .ok_or_else(|| "индекс меша вне диапазона".to_string())?;
            renderer
                .upload_mesh(handle, mesh)
                .map_err(|error| format!("загрузка меша сцены: {error}"))?;
        }
        for (index, material) in self.materials.iter().enumerate() {
            let handle = *self
                .material_handles
                .get(index)
                .ok_or_else(|| "индекс материала вне диапазона".to_string())?;
            renderer
                .upload_material(handle, material)
                .map_err(|error| format!("загрузка материала сцены: {error}"))?;
        }
        renderer
            .upload_material(
                self.reflection_material,
                &Material::new([0.055, 0.165, 0.215, 1.0])?,
            )
            .map_err(|error| format!("загрузка материала отражения: {error}"))?;

        self.particle_support = match renderer
            .upload_particle_batch(self.particle_batch, crate::fx::PARTICLE_CAPACITY)
        {
            Ok(()) => true,
            Err(error)
                if error.contains("particle")
                    && (error.contains("does not support") || error.contains("unsupported")) =>
            {
                eprintln!("lan_demo: частицы не поддерживаются рендерером ({error}); FX отключены");
                false
            }
            Err(error) => return Err(format!("загрузка партикл-батча: {error}")),
        };
        self.reflection_enabled = match renderer.upload_render_target(
            self.reflection_target,
            REFLECTION_WIDTH,
            REFLECTION_HEIGHT,
        ) {
            Ok(()) => true,
            Err(error) => {
                eprintln!("lan_demo: planar reflection недоступен ({error}); используется стилизованный бассейн");
                false
            }
        };
        self.characters.upload(renderer);
        self.uploaded = true;
        Ok(())
    }

    pub fn render(
        &mut self,
        renderer: &mut dyn Renderer,
        world: &WorldState,
        time: f32,
        knight: &PlayerState,
        kitten: &PlayerState,
        local_slot: u8,
        hide_local_knight: bool,
        motion: CharacterMotion,
        camera: &Camera,
        particles: &[ParticleInstance],
        lighting: &RenderLighting,
        commands: &mut CommandBuffer,
    ) -> Result<(), String> {
        self.upload(renderer)?;
        self.characters
            .update_animation(Some(renderer), sanitize_time(time), motion);
        let mut particle_count = 0u32;
        if self.particle_support {
            if !particles.is_empty() {
                renderer
                    .update_particle_batch(self.particle_batch, particles)
                    .map_err(|error| format!("обновление частиц: {error}"))?;
            }
            particle_count = u32::try_from(particles.len())
                .map_err(|_| "число частиц превышает u32".to_string())?;
        }
        let fb = renderer.framebuffer_size();
        let main_viewport = if fb[0] > 0 && fb[1] > 0 {
            fb
        } else {
            [WINDOW_WIDTH, WINDOW_HEIGHT]
        };
        self.record_frame(
            world,
            time,
            knight,
            kitten,
            local_slot,
            hide_local_knight,
            camera,
            lighting,
            particle_count,
            main_viewport,
            commands,
        )?;
        match renderer.submit(commands.commands()) {
            Ok(()) => Ok(()),
            Err(error) if self.reflection_enabled => {
                eprintln!(
                    "lan_demo: planar reflection pass не выполнился ({error}); fallback на стилизованный бассейн"
                );
                self.reflection_enabled = false;
                self.record_frame(
                    world,
                    time,
                    knight,
                    kitten,
                    local_slot,
                    hide_local_knight,
                    camera,
                    lighting,
                    particle_count,
                    main_viewport,
                    commands,
                )?;
                renderer
                    .submit(commands.commands())
                    .map_err(|error| format!("отрисовка сцены: {error}"))
            }
            Err(error) => Err(format!("отрисовка сцены: {error}")),
        }
    }

    fn draw_sky(&self, commands: &mut CommandBuffer, reflection_pass: bool) -> Result<(), String> {
        for batch in &self.sky_batches {
            if reflection_pass && !batch.include_in_reflection {
                continue;
            }
            push_command(
                commands,
                DrawCommand::DrawIndexed {
                    mesh: batch.mesh,
                    material: batch.material,
                    model: identity(),
                    index_count: batch.indices,
                },
            )?;
        }
        Ok(())
    }

    fn draw_static(
        &self,
        commands: &mut CommandBuffer,
        reflection_pass: bool,
    ) -> Result<(), String> {
        for batch in &self.terrain_batches {
            if reflection_pass && !batch.include_in_reflection {
                continue;
            }
            push_command(
                commands,
                DrawCommand::DrawIndexed {
                    mesh: batch.mesh,
                    material: batch.material,
                    model: identity(),
                    index_count: batch.indices,
                },
            )?;
        }
        for batch in &self.static_batches {
            if reflection_pass && !batch.include_in_reflection {
                continue;
            }
            push_command(
                commands,
                DrawCommand::DrawIndexed {
                    mesh: batch.mesh,
                    material: batch.material,
                    model: identity(),
                    index_count: batch.indices,
                },
            )?;
        }
        Ok(())
    }

    fn draw_world(
        &self,
        commands: &mut CommandBuffer,
        world: &WorldState,
        t: f32,
        knight: &PlayerState,
        kitten: &PlayerState,
        local_slot: u8,
        hide_local_knight: bool,
        reflection_pass: bool,
        reflection_draw: Option<&ReflectionDraw>,
        particle_count: u32,
    ) -> Result<(), String> {
        // Dynamic groups.
        for group in &self.dynamic_groups {
            let dynamic = self.kit.dynamics.iter().find(|d| d.id == group.dynamic_id);
            let fraction = match group.dynamic_id.as_str() {
                "gate" => world.gate_t,
                "lever" => world.lever_t,
                "portal" => world.portal_t,
                "cat_latch" => {
                    if world.latch_unlocked {
                        1.0
                    } else {
                        0.0
                    }
                }
                "cat_flap_door" => world.flap_t,
                "pool_bridge" => world.bridge_t,
                _ => 0.0,
            };
            let mut transform = match dynamic {
                Some(d) => d
                    .transform_at(fraction)
                    .map_err(|error| format!("трансформ динамики: {error}"))?,
                None => {
                    // fallback to object transform from kit
                    self.kit
                        .objects
                        .iter()
                        .find(|o| o.id == group.object_id)
                        .map_or_else(Motor::identity, |o| o.transform)
                }
            };
            if group.dynamic_id == "bell" {
                let osc = Motor::translation(0.0, 0.05 * (t * 2.3).sin(), 0.0)
                    .map_err(|error| format!("анимация колокола: {error}"))?;
                transform = transform
                    .compose(&osc)
                    .map_err(|error| format!("анимация колокола: {error}"))?;
            }
            let model: Mat4 = transform.to_matrix().map_err(|e| e.to_string())?;
            for (mesh, material, indices) in &group.batches {
                push_command(
                    commands,
                    DrawCommand::DrawIndexed {
                        mesh: *mesh,
                        material: *material,
                        model,
                        index_count: *indices,
                    },
                )?;
            }
        }

        if reflection_pass {
            // no water in reflection pass
        } else if let Some(reflection) = reflection_draw {
            push_command(
                commands,
                DrawCommand::DrawPlanarReflection {
                    mesh: self.pool_surface_mesh,
                    material: self.reflection_material,
                    model: identity(),
                    index_count: self.pool_surface_indices,
                    reflection_texture: reflection.target,
                    reflection_view_projection: reflection.view_projection,
                    clip_plane: reflection.clip_plane,
                    params: reflection.params,
                },
            )?;
        } else {
            push_command(
                commands,
                DrawCommand::DrawIndexed {
                    mesh: self.pool_surface_mesh,
                    material: self.mirror_material,
                    model: identity(),
                    index_count: self.pool_surface_indices,
                },
            )?;
        }

        // Characters.
        let knight_fp_local = hide_local_knight && local_slot == 0;
        if knight_fp_local && !reflection_pass {
            if let Some(asset) = self.characters.get(CHARACTER_KNIGHT) {
                draw_skinned_character(commands, asset, knight.position, knight.yaw, 0.0, true)?;
            } else {
                let knight_pose = motor_pose(knight.position, knight.yaw, 0.0)?;
                let mesh = self.dynamic_handles.knight_body.mesh;
                let material = self.dynamic_materials.knight;
                push_command(
                    commands,
                    DrawCommand::DrawIndexed {
                        mesh,
                        material,
                        model: knight_pose.to_matrix().map_err(|e| e.to_string())?,
                        index_count: self.dynamic_handles.knight_body.indices,
                    },
                )?;
            }
        } else if let Some(asset) = self.characters.get(CHARACTER_KNIGHT) {
            draw_skinned_character(commands, asset, knight.position, knight.yaw, 0.0, false)?;
        } else {
            let knight_pose = motor_pose(knight.position, knight.yaw, 0.0)?;
            let mesh = self.dynamic_handles.knight.mesh;
            let material = self.dynamic_materials.knight;
            push_command(
                commands,
                DrawCommand::DrawIndexed {
                    mesh,
                    material,
                    model: knight_pose.to_matrix().map_err(|e| e.to_string())?,
                    index_count: self.dynamic_handles.knight.indices,
                },
            )?;
        }
        if let Some(asset) = self.characters.get(CHARACTER_KITTEN) {
            draw_skinned_character(commands, asset, kitten.position, kitten.yaw, 0.0, false)?;
        } else {
            let kitten_pose = motor_pose(
                [
                    kitten.position[0],
                    kitten.position[1] + 0.006 * (t * 3.0).sin(),
                    kitten.position[2],
                ],
                kitten.yaw,
                (-kitten.velocity_y * 0.015).clamp(-0.18, 0.18),
            )?;
            let mesh = self.dynamic_handles.kitten.mesh;
            let material = self.dynamic_materials.kitten;
            push_command(
                commands,
                DrawCommand::DrawIndexed {
                    mesh,
                    material,
                    model: kitten_pose.to_matrix().map_err(|e| e.to_string())?,
                    index_count: self.dynamic_handles.kitten.indices,
                },
            )?;
        }

        if self.particle_support {
            push_command(
                commands,
                DrawCommand::DrawParticles {
                    buffer: self.particle_batch,
                    material: self.dynamic_materials.particle,
                    model: identity(),
                    count: particle_count,
                    additive: true,
                },
            )?;
        }
        Ok(())
    }

    fn record_frame(
        &self,
        world: &WorldState,
        time: f32,
        knight: &PlayerState,
        kitten: &PlayerState,
        local_slot: u8,
        hide_local_knight: bool,
        camera: &Camera,
        lighting: &RenderLighting,
        particle_count: u32,
        main_viewport: [u32; 2],
        commands: &mut CommandBuffer,
    ) -> Result<(), String> {
        let t = sanitize_time(time);
        let main_view = *camera.view();
        let main_projection = *camera.projection();

        let (reflection_view, reflection_draw) = if self.reflection_enabled {
            let plane = pool_reflection_plane()?;
            let reflected_view = reflected_view_matrix(&main_view, &plane)?;
            let reflected_vp = reflected_view_projection(&main_view, &main_projection, &plane)?;
            let params = reflection_params(world, t)?;
            (
                Some(reflected_view),
                Some(ReflectionDraw {
                    target: self.reflection_target,
                    view_projection: reflected_vp,
                    clip_plane: pool_clip_plane(&plane),
                    params,
                }),
            )
        } else {
            (None, None)
        };

        commands.begin().map_err(|error| error.to_string())?;

        if let Some(reflected_view) = reflection_view {
            push_command(
                commands,
                DrawCommand::SetRenderTarget(Some(self.reflection_target)),
            )?;
            push_command(
                commands,
                DrawCommand::SetViewport {
                    x: 0,
                    y: 0,
                    width: REFLECTION_WIDTH,
                    height: REFLECTION_HEIGHT,
                },
            )?;
            push_command(
                commands,
                DrawCommand::SetCamera {
                    view: reflected_view,
                    projection: main_projection,
                },
            )?;
            push_command(
                commands,
                DrawCommand::Clear {
                    color: MAIN_CLEAR_COLOR,
                    depth: 1.0,
                },
            )?;
            let sky_lighting = RenderLighting {
                ambient: [1.65, 1.65, 1.65],
                direction: [0.0, 1.0, 0.0],
                direction_color: [0.0, 0.0, 0.0],
                ..RenderLighting::default()
            };
            push_command(commands, DrawCommand::SetLighting(sky_lighting))?;
            self.draw_sky(commands, true)?;
            push_command(commands, DrawCommand::SetLighting(*lighting))?;
            self.draw_static(commands, true)?;
            self.draw_world(
                commands,
                world,
                t,
                knight,
                kitten,
                local_slot,
                hide_local_knight,
                true,
                None,
                particle_count,
            )?;
        }

        push_command(commands, DrawCommand::SetRenderTarget(None))?;
        push_command(
            commands,
            DrawCommand::SetViewport {
                x: 0,
                y: 0,
                width: main_viewport[0],
                height: main_viewport[1],
            },
        )?;
        push_command(
            commands,
            DrawCommand::SetCamera {
                view: main_view,
                projection: main_projection,
            },
        )?;
        push_command(
            commands,
            DrawCommand::Clear {
                color: MAIN_CLEAR_COLOR,
                depth: 1.0,
            },
        )?;
        let sky_lighting = RenderLighting {
            ambient: [1.65, 1.65, 1.65],
            direction: [0.0, 1.0, 0.0],
            direction_color: [0.0, 0.0, 0.0],
            ..RenderLighting::default()
        };
        push_command(commands, DrawCommand::SetLighting(sky_lighting))?;
        self.draw_sky(commands, false)?;
        push_command(commands, DrawCommand::SetLighting(*lighting))?;
        self.draw_static(commands, false)?;
        self.draw_world(
            commands,
            world,
            t,
            knight,
            kitten,
            local_slot,
            hide_local_knight,
            false,
            reflection_draw.as_ref(),
            particle_count,
        )?;
        commands.end().map_err(|error| error.to_string())?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct ReflectionDraw {
    target: ResourceHandle,
    view_projection: Mat4,
    clip_plane: [f32; 4],
    params: ReflectionSurfaceParams,
}

fn sanitize_time(time: f32) -> f32 {
    if time.is_finite() {
        time.max(0.0)
    } else {
        0.0
    }
}

fn insert_handle(arena: &mut ResourceArena<()>) -> Result<ResourceHandle, String> {
    arena.insert(()).map_err(|error| error.to_string())
}

fn pool_reflection_plane() -> Result<ReflectionPlane, String> {
    ReflectionPlane::from_normal_point(
        [0.0, 1.0, 0.0],
        [POOL_CENTER[0], POOL_SURFACE_Y, POOL_CENTER[2]],
    )
    .map_err(|error| format!("плоскость отражения бассейна: {error}"))
}

fn pool_clip_plane(plane: &ReflectionPlane) -> [f32; 4] {
    let mut clip = plane.as_vec4();
    clip[3] += REFLECTION_CLIP_BIAS;
    clip
}

fn reflection_params(world: &WorldState, time: f32) -> Result<ReflectionSurfaceParams, String> {
    let t = sanitize_time(time);
    let energy = if world.energy.is_finite() {
        world.energy.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let portal = if world.portal_t.is_finite() {
        world.portal_t.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let pulse_boost = world
        .pulses
        .iter()
        .map(|pulse| (1.0 - pulse.fade()).clamp(0.0, 1.0).powf(1.3))
        .fold(0.0_f32, f32::max);
    let params = ReflectionSurfaceParams {
        tint: [
            (0.95 + 0.06 * portal).clamp(0.0, 1.5),
            (1.08 + 0.04 * energy).clamp(0.0, 1.5),
            1.18,
            1.0,
        ],
        distortion: (0.0022 + 0.0040 * energy + 0.0050 * portal + 0.010 * pulse_boost)
            .clamp(0.0, 0.02),
        distortion_phase: t * (0.5 + 0.4 * portal),
        fresnel: (0.30 + 0.08 * energy + 0.07 * portal).clamp(0.0, 0.75),
    };
    params
        .validate()
        .map_err(|error| format!("параметры отражения бассейна: {error}"))?;
    Ok(params)
}

#[allow(clippy::large_types_passed_by_value)]
fn push_command(commands: &mut CommandBuffer, command: DrawCommand) -> Result<(), String> {
    commands.push(command).map_err(|error| error.to_string())
}

fn draw_skinned_character(
    commands: &mut CommandBuffer,
    asset: &CharacterAsset,
    position: V3,
    yaw: f32,
    pitch: f32,
    fp_body: bool,
) -> Result<(), String> {
    let model = asset.model_matrix(position, yaw, pitch)?;
    let indices = if fp_body {
        asset.fp_index_count()
    } else {
        asset.full_index_count()?
    };
    push_command(
        commands,
        DrawCommand::DrawSkinned {
            mesh: asset.handles.mesh,
            material: asset.handles.material,
            model,
            index_count: indices,
            palette: asset.handles.palette,
        },
    )
}

#[cfg(test)]
fn build_pool_surface_mesh() -> Result<MeshAsset, String> {
    let mut builder = MeshBuilder::new();
    builder.push_disc(
        [POOL_CENTER[0], POOL_SURFACE_Y, POOL_CENTER[2]],
        [0.0, 1.0, 0.0],
        POOL_RADIUS,
        32,
        FULL_UV,
    )?;
    builder.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug)]
    struct SkinnedDraw {}

    #[derive(Clone, Debug)]
    struct IndexedDraw {}

    #[derive(Default)]
    struct MockRenderer {
        allow_target: bool,
        fail_planar_once: bool,
        uploaded_target: Option<(ResourceHandle, u32, u32)>,
        mirror_material: Option<ResourceHandle>,
        pool_surface_mesh: Option<ResourceHandle>,
        reflection_target_submissions: usize,
        planar_draws: usize,
        mirror_draws: usize,
        default_target_binds: usize,
        viewports: Vec<(u32, u32)>,
        submitted_frames: usize,
        skinned_draws: Vec<SkinnedDraw>,
        indexed_draws: Vec<IndexedDraw>,
        palette_updates: usize,
    }

    impl Renderer for MockRenderer {
        fn begin_frame(&mut self, _viewport: [u32; 2]) -> Result<(), String> {
            Ok(())
        }

        fn submit(&mut self, commands: &[DrawCommand]) -> Result<(), String> {
            if self.fail_planar_once
                && commands
                    .iter()
                    .any(|c| matches!(c, DrawCommand::DrawPlanarReflection { .. }))
            {
                self.fail_planar_once = false;
                return Err("simulated planar reflection shader failure".into());
            }
            self.submitted_frames += 1;
            for command in commands {
                match command {
                    DrawCommand::SetRenderTarget(Some(handle))
                        if self.uploaded_target.map(|(h, _, _)| h) == Some(*handle) =>
                    {
                        self.reflection_target_submissions += 1;
                    }
                    DrawCommand::SetRenderTarget(None) => {
                        self.default_target_binds += 1;
                    }
                    DrawCommand::SetViewport { width, height, .. } => {
                        self.viewports.push((*width, *height));
                    }
                    DrawCommand::DrawPlanarReflection { .. } => self.planar_draws += 1,
                    DrawCommand::DrawIndexed { mesh, material, .. }
                        if Some(*material) == self.mirror_material
                            && (self.pool_surface_mesh.is_none()
                                || Some(*mesh) == self.pool_surface_mesh) =>
                    {
                        self.mirror_draws += 1;
                    }
                    DrawCommand::DrawIndexed { .. } => {
                        self.indexed_draws.push(IndexedDraw {});
                    }
                    DrawCommand::DrawSkinned { .. } => {
                        self.skinned_draws.push(SkinnedDraw {});
                    }
                    _ => {}
                }
            }
            Ok(())
        }

        fn end_frame(&mut self) -> Result<(), String> {
            Ok(())
        }

        fn upload_texture(
            &mut self,
            _handle: ResourceHandle,
            _texture: &TextureAsset,
        ) -> Result<(), String> {
            Ok(())
        }

        fn upload_mesh(
            &mut self,
            _handle: ResourceHandle,
            _mesh: &MeshAsset,
        ) -> Result<(), String> {
            Ok(())
        }

        fn upload_material(
            &mut self,
            _handle: ResourceHandle,
            _material: &Material,
        ) -> Result<(), String> {
            Ok(())
        }

        fn upload_particle_batch(
            &mut self,
            _handle: ResourceHandle,
            _capacity: usize,
        ) -> Result<(), String> {
            Ok(())
        }

        fn upload_render_target(
            &mut self,
            handle: ResourceHandle,
            width: u32,
            height: u32,
        ) -> Result<(), String> {
            if self.allow_target {
                self.uploaded_target = Some((handle, width, height));
                Ok(())
            } else {
                Err("renderer does not support offscreen render targets".into())
            }
        }

        fn upload_skinned_mesh(
            &mut self,
            _handle: ResourceHandle,
            _mesh: &MeshAsset,
            _weights: &[threetone::skinning::SkinWeights],
        ) -> Result<(), String> {
            Ok(())
        }

        fn upload_skinned_palette(
            &mut self,
            _handle: ResourceHandle,
            _palette: &[Motor],
        ) -> Result<(), String> {
            Ok(())
        }

        fn update_skinned_palette(
            &mut self,
            _handle: ResourceHandle,
            _palette: &[Motor],
        ) -> Result<(), String> {
            self.palette_updates += 1;
            Ok(())
        }
    }

    fn test_camera() -> Camera {
        let mut camera = Camera::default();
        camera
            .set_perspective(
                75.0_f32.to_radians(),
                WINDOW_WIDTH as f32 / WINDOW_HEIGHT as f32,
                0.1,
                120.0,
            )
            .expect("perspective");
        camera
            .look_at([0.0, 1.8, 3.0], [0.0, 0.6, -2.4], [0.0, 1.0, 0.0])
            .expect("look_at");
        camera
    }

    fn test_players() -> (PlayerState, PlayerState) {
        (
            PlayerState {
                slot: 0,
                position: [-1.5, 0.0, 0.0],
                velocity_y: 0.0,
                yaw: 0.0,
                grounded: true,
            },
            PlayerState {
                slot: 1,
                position: [1.5, 0.0, 0.0],
                velocity_y: 0.0,
                yaw: 0.0,
                grounded: true,
            },
        )
    }

    #[test]
    fn scene_loads_native_kit() {
        let resources = SceneResources::new().expect("resources");
        assert!(!resources.scene().name.is_empty());
        assert!(!resources.kit().objects.is_empty());
        assert!(!resources.kit().terrain.is_none());
        assert!(!resources.kit().sky.is_none());
        assert!(!resources.kit().waters.is_empty());
        assert_eq!(
            resources.dynamic_object_ids(),
            resources
                .scene()
                .dynamic_object_ids()
                .iter()
                .cloned()
                .collect::<Vec<_>>()
                .as_slice()
        );
        assert!(!resources.textures.is_empty());
        assert!(!resources.sky_batches.is_empty());
        assert!(!resources.terrain_batches.is_empty());
        assert!(!resources.static_batches.is_empty());
    }

    #[test]
    fn dynamic_ids_match_scene() {
        let resources = SceneResources::new().expect("resources");
        let expected: Vec<String> = resources.scene().dynamic_object_ids().into_iter().collect();
        assert_eq!(resources.dynamic_object_ids(), expected.as_slice());
    }

    #[test]
    fn scene_lighting_matches_kit() {
        let resources = SceneResources::new().expect("resources");
        let world = WorldState::new();
        let lighting = resources.scene_lighting(&world, 0.5).expect("lighting");
        assert!(lighting.validate().is_ok());
        assert!(usize::from(lighting.point_light_count) <= MAX_RENDER_POINT_LIGHTS);
        if let Some(kit_lighting) = &resources.kit().lighting {
            let base = kit_lighting.to_render_lighting();
            assert_eq!(lighting.ambient, base.ambient);
            assert_eq!(lighting.direction, base.direction);
            assert_eq!(lighting.direction_color, base.direction_color);
        }
        let expected_count = resources.kit().lights.len().min(MAX_RENDER_POINT_LIGHTS);
        assert_eq!(usize::from(lighting.point_light_count), expected_count);
    }

    #[test]
    fn reflection_plane_params_and_water_mesh_are_valid() {
        let plane = pool_reflection_plane().expect("plane");
        assert!((plane.normal[0]).abs() < 1e-6);
        assert!((plane.normal[1] - 1.0).abs() < 1e-6);
        assert!((plane.normal[2]).abs() < 1e-6);
        let pool_point = [POOL_CENTER[0], POOL_SURFACE_Y, POOL_CENTER[2]];
        assert!(plane.signed_distance(pool_point).abs() < 1e-5);
        let clip = pool_clip_plane(&plane);
        assert!((clip[1] - 1.0).abs() < 1e-6);
        let mirrored = plane.reflect_point([POOL_CENTER[0], 1.0, POOL_CENTER[2]]);
        assert!((mirrored[1] - (2.0 * POOL_SURFACE_Y - 1.0)).abs() < 1e-5);

        let surface = build_pool_surface_mesh().expect("surface");
        assert!(surface
            .vertices
            .iter()
            .all(|v| (v.position[1] - POOL_SURFACE_Y).abs() < 1e-6));

        let calm = reflection_params(&WorldState::new(), 1.0).expect("calm");
        calm.validate().expect("calm valid");
        assert!(calm.distortion > 0.0 && calm.distortion < 0.02);
    }

    #[test]
    fn mock_render_reflection_and_fallback() {
        let mut resources = SceneResources::new().expect("resources");
        // reflection available
        let mut mock = MockRenderer {
            allow_target: true,
            fail_planar_once: false,
            mirror_material: Some(resources.mirror_material),
            pool_surface_mesh: Some(resources.pool_surface_mesh),
            ..MockRenderer::default()
        };
        let (knight, kitten) = test_players();
        let world = WorldState::new();
        let lighting = crate::fx::build_lighting(&world, 0.5).expect("lighting");
        let camera = test_camera();
        let mut commands = CommandBuffer::default();
        resources
            .render(
                &mut mock,
                &world,
                0.5,
                &knight,
                &kitten,
                0,
                false,
                CharacterMotion::default(),
                &camera,
                &[],
                &lighting,
                &mut commands,
            )
            .expect("render");
        assert!(resources.reflection_active());
        assert_eq!(mock.planar_draws, 1);
        assert!(mock.mirror_draws == 0);

        // fallback when target unavailable
        let mut resources2 = SceneResources::new().expect("resources");
        let mut mock2 = MockRenderer {
            allow_target: false,
            fail_planar_once: false,
            mirror_material: Some(resources2.mirror_material),
            pool_surface_mesh: Some(resources2.pool_surface_mesh),
            ..MockRenderer::default()
        };
        let mut commands2 = CommandBuffer::default();
        resources2
            .render(
                &mut mock2,
                &world,
                0.5,
                &knight,
                &kitten,
                0,
                false,
                CharacterMotion::default(),
                &camera,
                &[],
                &lighting,
                &mut commands2,
            )
            .expect("render fallback");
        assert!(!resources2.reflection_active());
        assert!(mock2.mirror_draws >= 1);

        // fallback when planar fails once
        let mut resources3 = SceneResources::new().expect("resources");
        let mut mock3 = MockRenderer {
            allow_target: true,
            fail_planar_once: true,
            mirror_material: Some(resources3.mirror_material),
            pool_surface_mesh: Some(resources3.pool_surface_mesh),
            ..MockRenderer::default()
        };
        let mut commands3 = CommandBuffer::default();
        resources3
            .render(
                &mut mock3,
                &world,
                0.5,
                &knight,
                &kitten,
                0,
                false,
                CharacterMotion::default(),
                &camera,
                &[],
                &lighting,
                &mut commands3,
            )
            .expect("render fallback2");
        assert!(!resources3.reflection_active());
        assert!(mock3.mirror_draws >= 1);

        let (target_w, target_h) = SceneResources::reflection_size();
        assert_eq!((target_w, target_h), (1280, 720));
    }

    #[test]
    fn scene_loading_is_deterministic() {
        let a = SceneResources::new().expect("a");
        let b = SceneResources::new().expect("b");
        assert_eq!(a.scene().name, b.scene().name);
        assert_eq!(a.kit().objects.len(), b.kit().objects.len());
        assert_eq!(a.sky_batches.len(), b.sky_batches.len());
        assert_eq!(a.terrain_batches.len(), b.terrain_batches.len());
        assert_eq!(a.static_batches.len(), b.static_batches.len());
        assert_eq!(a.dynamic_object_ids(), b.dynamic_object_ids());
        assert_eq!(a.textures.len(), b.textures.len());
    }

    #[test]
    fn lighting_and_particles_are_available() {
        let world = WorldState::new();
        let lighting = crate::fx::build_lighting(&world, 0.5).expect("lighting");
        assert!(usize::from(lighting.point_light_count) <= MAX_RENDER_POINT_LIGHTS);
        let resources = SceneResources::new().expect("resources");
        assert!(!resources.kit().lights.is_empty() || resources.kit().particles.is_empty());
        assert!(resources.kit().particles.len() <= threetone::environment_kit::MAX_KIT_PARTICLES);
    }
}
