//! Procedural courtyard geometry, materials, GPU upload and frame recording.
//!
//! Static masonry is merged into a handful of material batches (one draw call per
//! material); animated props (banners, lever, gate, portal disc/ring, bridge, cat flap,
//! bell, rune plaques, characters) are individual indexed draws. All meshes and
//! textures are generated in code — no external assets are required.

use std::f32::consts::PI;

use threetone::assets::{MeshAsset, TextureAsset};
use threetone::ga::Motor;
use threetone::net::PlayerState;
use threetone::particles::ParticleInstance;
use threetone::render::{
    identity, Camera, CommandBuffer, DrawCommand, Mat4, Material, RenderLighting, Renderer,
};
use threetone::resource::{ResourceArena, ResourceHandle};

use crate::gfx::{hex_rgb, motor_pose, normalize3, MeshBuilder, V3};
use crate::location::{
    bridge_lift, gate_lift, lever_angle, WorldState, BELL_POS, BOOST_ZONE, BRAZIERS, BRIDGE_CENTER,
    CAT_FLAP_HINGE, CAT_FLAP_Z, CRYSTAL_CENTER, FLOOR_HALF, GATE_X, GATE_Z, LEVER_PIVOT, LEVER_POS,
    NORTH_WALL_HEIGHT, POOL_CENTER, POOL_RADIUS, POOL_RUNE_RING_Y, PORTAL_APERTURE_CENTER,
    PORTAL_APERTURE_R, PORTAL_INNER_R, PORTAL_OUTER_R, PORTAL_RING_Z, PORTAL_SPRING_Y, PORTAL_Z,
    RUNE_POS, TORCHES, WALL_CENTER, WALL_HEIGHT,
};
use crate::textures::{
    ProceduralTextures, ATLAS_CLOTH, ATLAS_DARK, ATLAS_GOLD, ATLAS_STEEL, KITTEN_DARK, KITTEN_FUR,
    KITTEN_PINK, KITTEN_TEAL,
};

// Texture slots.
const TEX_PAVING: usize = 0;
const TEX_STONE_WALL: usize = 1;
const TEX_BASALT: usize = 2;
const TEX_WOOD: usize = 3;
const TEX_METAL: usize = 4;
const TEX_CLOTH_ARDEN: usize = 5;
const TEX_CLOTH_LIOR: usize = 6;
const TEX_CRYSTAL: usize = 7;
const TEX_PORTAL: usize = 8;
const TEX_RUNE_RING: usize = 9;
const TEX_MIRROR: usize = 10;
const TEX_GLOW: usize = 11;
const TEX_KNIGHT_ATLAS: usize = 12;
const TEX_KITTEN_ATLAS: usize = 13;

// Material slots.
const MAT_PAVING: usize = 0;
const MAT_STONE_WALL: usize = 1;
const MAT_BASALT: usize = 2;
const MAT_WOOD: usize = 3;
const MAT_METAL: usize = 4;
const MAT_GOLD: usize = 5;
const MAT_CLOTH_ARDEN: usize = 6;
const MAT_CLOTH_LIOR: usize = 7;
const MAT_CRYSTAL: usize = 8;
const MAT_PORTAL_IDLE: usize = 9;
const MAT_PORTAL_ACTIVE: usize = 10;
const MAT_RUNE: usize = 11;
const MAT_MIRROR: usize = 12;
const MAT_KNIGHT: usize = 13;
const MAT_KITTEN: usize = 14;
const MAT_PARTICLE: usize = 15;
const MAT_COALS: usize = 16;
const MAT_NEON: usize = 17;
const MAT_TEAL_GLOW: usize = 18;

const FULL_UV: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

fn texture_assets() -> Result<Vec<TextureAsset>, String> {
    let t = ProceduralTextures::build()?;
    Ok(vec![
        t.paving,
        t.stone_wall,
        t.basalt,
        t.wood,
        t.metal,
        t.cloth_arden,
        t.cloth_lior,
        t.crystal,
        t.portal,
        t.rune_ring,
        t.mirror,
        t.glow,
        t.knight_atlas,
        t.kitten_atlas,
    ])
}

struct MaterialDef {
    albedo: [f32; 4],
    texture: Option<usize>,
}

fn material_defs() -> Vec<MaterialDef> {
    let tint = |hex: u32, gain: f32, alpha: f32| -> [f32; 4] {
        let c = hex_rgb(hex);
        [c[0] * gain, c[1] * gain, c[2] * gain, alpha]
    };
    vec![
        MaterialDef {
            albedo: tint(0x00E8_ECF4, 0.98, 1.0),
            texture: Some(TEX_PAVING),
        },
        MaterialDef {
            albedo: tint(0x00E6_EAF2, 0.96, 1.0),
            texture: Some(TEX_STONE_WALL),
        },
        MaterialDef {
            albedo: tint(0x00E2_E6F2, 0.98, 1.0),
            texture: Some(TEX_BASALT),
        },
        MaterialDef {
            albedo: tint(0x00FF_F2E4, 1.02, 1.0),
            texture: Some(TEX_WOOD),
        },
        MaterialDef {
            albedo: tint(0x00DD_E6F2, 1.05, 1.0),
            texture: Some(TEX_METAL),
        },
        MaterialDef {
            albedo: tint(0x00FF_E2A8, 1.18, 1.0),
            texture: Some(TEX_METAL),
        },
        MaterialDef {
            albedo: tint(0x00FF_FFFF, 1.06, 1.0),
            texture: Some(TEX_CLOTH_ARDEN),
        },
        MaterialDef {
            albedo: tint(0x00FF_FFFF, 1.08, 1.0),
            texture: Some(TEX_CLOTH_LIOR),
        },
        MaterialDef {
            albedo: tint(0x00FF_FFFF, 1.55, 1.0),
            texture: Some(TEX_CRYSTAL),
        },
        MaterialDef {
            albedo: tint(0x009A_A8C0, 1.05, 1.0),
            texture: Some(TEX_PORTAL),
        },
        MaterialDef {
            albedo: tint(0x00FF_FFFF, 2.6, 1.0),
            texture: Some(TEX_PORTAL),
        },
        MaterialDef {
            albedo: tint(0x00FF_FFFF, 2.9, 1.0),
            texture: Some(TEX_RUNE_RING),
        },
        MaterialDef {
            albedo: tint(0x00DC_EBFF, 1.02, 1.0),
            texture: Some(TEX_MIRROR),
        },
        MaterialDef {
            albedo: [0.78, 0.82, 0.88, 1.0],
            texture: Some(TEX_KNIGHT_ATLAS),
        },
        MaterialDef {
            albedo: [0.84, 0.88, 0.92, 1.0],
            texture: Some(TEX_KITTEN_ATLAS),
        },
        MaterialDef {
            albedo: [1.0, 1.0, 1.0, 0.9],
            texture: Some(TEX_GLOW),
        },
        MaterialDef {
            albedo: [1.25, 0.38, 0.12, 1.0],
            texture: None,
        },
        MaterialDef {
            albedo: [0.42, 1.15, 0.98, 1.0],
            texture: None,
        },
        MaterialDef {
            albedo: [0.30, 0.95, 0.84, 1.0],
            texture: None,
        },
    ]
}

fn insert_handle(arena: &mut ResourceArena<()>) -> Result<ResourceHandle, String> {
    arena.insert(()).map_err(|error| error.to_string())
}

fn index_count(mesh: &MeshAsset) -> Result<u32, String> {
    u32::try_from(mesh.indices.len()).map_err(|_| "число индексов меша превышает u32".to_string())
}

struct StaticBatch {
    mesh: ResourceHandle,
    material: ResourceHandle,
    indices: u32,
}

struct DynamicMesh {
    mesh: ResourceHandle,
    indices: u32,
}

struct DynamicHandles {
    knight: DynamicMesh,
    kitten: DynamicMesh,
    banner_arden: DynamicMesh,
    banner_lior: DynamicMesh,
    lever_wood: DynamicMesh,
    lever_metal: DynamicMesh,
    gate_wood: DynamicMesh,
    gate_metal: DynamicMesh,
    portal_disc: DynamicMesh,
    portal_ring: DynamicMesh,
    pool_ring: DynamicMesh,
    rune_overlay: DynamicMesh,
    bridge: DynamicMesh,
    bridge_glow: DynamicMesh,
    cat_door: DynamicMesh,
    bell: DynamicMesh,
    bell_accent: DynamicMesh,
}

struct DynamicMaterials {
    knight: ResourceHandle,
    kitten: ResourceHandle,
    cloth_arden: ResourceHandle,
    cloth_lior: ResourceHandle,
    wood: ResourceHandle,
    metal: ResourceHandle,
    gold: ResourceHandle,
    basalt: ResourceHandle,
    portal_idle: ResourceHandle,
    portal_active: ResourceHandle,
    rune: ResourceHandle,
    neon: ResourceHandle,
    particle: ResourceHandle,
}

pub struct SceneResources {
    uploaded: bool,
    textures: Vec<TextureAsset>,
    texture_handles: Vec<ResourceHandle>,
    materials: Vec<Material>,
    material_handles: Vec<ResourceHandle>,
    pending_meshes: Vec<MeshAsset>,
    mesh_handles: Vec<ResourceHandle>,
    static_batches: Vec<StaticBatch>,
    dynamic_handles: DynamicHandles,
    dynamic_materials: DynamicMaterials,
    particle_batch: ResourceHandle,
    particle_support: bool,
}

fn push_mesh(
    arena: &mut ResourceArena<()>,
    meshes: &mut Vec<MeshAsset>,
    handles: &mut Vec<ResourceHandle>,
    mesh: MeshAsset,
) -> Result<(ResourceHandle, u32), String> {
    let indices = index_count(&mesh)?;
    let handle = insert_handle(arena)?;
    meshes.push(mesh);
    handles.push(handle);
    Ok((handle, indices))
}

impl SceneResources {
    pub fn new() -> Result<Self, String> {
        let textures = texture_assets()?;
        let defs = material_defs();
        let mut arena = ResourceArena::new();
        let mut texture_handles = Vec::with_capacity(textures.len());
        for _ in 0..textures.len() {
            texture_handles.push(insert_handle(&mut arena)?);
        }
        let mut materials = Vec::with_capacity(defs.len());
        let mut material_handles = Vec::with_capacity(defs.len());
        for def in &defs {
            let material = match def.texture {
                Some(index) => {
                    let handle = *texture_handles
                        .get(index)
                        .ok_or_else(|| "индекс текстуры материала вне диапазона".to_string())?;
                    Material::with_texture(def.albedo, handle)
                        .map_err(|error| format!("материал сцены: {error}"))?
                }
                None => {
                    Material::new(def.albedo).map_err(|error| format!("материал сцены: {error}"))?
                }
            };
            materials.push(material);
            material_handles.push(insert_handle(&mut arena)?);
        }

        let mut meshes: Vec<MeshAsset> = Vec::new();
        let mut mesh_handles: Vec<ResourceHandle> = Vec::new();

        // --- Static material batches -------------------------------------
        let mut batches = StaticBatches::new();
        build_courtyard(&mut batches)?;
        let mut static_batches = Vec::new();
        for (builder, mat_index, label) in batches.take() {
            if builder.vertex_count() == 0 {
                continue;
            }
            let mesh = builder
                .finish()
                .map_err(|error| format!("статическая партия «{label}»: {error}"))?;
            let (mesh_handle, indices) =
                push_mesh(&mut arena, &mut meshes, &mut mesh_handles, mesh)?;
            let material = *material_handles
                .get(mat_index)
                .ok_or_else(|| "индекс материала статической партии вне диапазона".to_string())?;
            static_batches.push(StaticBatch {
                mesh: mesh_handle,
                material,
                indices,
            });
        }

        // --- Dynamic meshes ----------------------------------------------
        let make_dyn = |arena: &mut ResourceArena<()>,
                        meshes: &mut Vec<MeshAsset>,
                        handles: &mut Vec<ResourceHandle>,
                        mesh: MeshAsset|
         -> Result<DynamicMesh, String> {
            let (mesh_handle, indices) = push_mesh(arena, meshes, handles, mesh)?;
            Ok(DynamicMesh {
                mesh: mesh_handle,
                indices,
            })
        };
        let (lever_wood_mesh, lever_metal_mesh) = build_lever_meshes()?;
        let (gate_wood_mesh, gate_metal_mesh) = build_gate_meshes()?;
        let (bridge_mesh, bridge_glow_mesh) = build_bridge_meshes()?;
        let (bell_mesh, bell_accent_mesh) = build_bell_meshes()?;
        let dynamic_handles = DynamicHandles {
            knight: make_dyn(
                &mut arena,
                &mut meshes,
                &mut mesh_handles,
                build_knight_mesh()?,
            )?,
            kitten: make_dyn(
                &mut arena,
                &mut meshes,
                &mut mesh_handles,
                build_kitten_mesh()?,
            )?,
            banner_arden: make_dyn(
                &mut arena,
                &mut meshes,
                &mut mesh_handles,
                build_banner_mesh(1.4, 2.2, 0.05, 0.6)?,
            )?,
            banner_lior: make_dyn(
                &mut arena,
                &mut meshes,
                &mut mesh_handles,
                build_banner_mesh(1.2, 1.9, 0.045, 0.5)?,
            )?,
            lever_wood: make_dyn(&mut arena, &mut meshes, &mut mesh_handles, lever_wood_mesh)?,
            lever_metal: make_dyn(&mut arena, &mut meshes, &mut mesh_handles, lever_metal_mesh)?,
            gate_wood: make_dyn(&mut arena, &mut meshes, &mut mesh_handles, gate_wood_mesh)?,
            gate_metal: make_dyn(&mut arena, &mut meshes, &mut mesh_handles, gate_metal_mesh)?,
            portal_disc: make_dyn(
                &mut arena,
                &mut meshes,
                &mut mesh_handles,
                build_portal_disc_mesh()?,
            )?,
            portal_ring: make_dyn(
                &mut arena,
                &mut meshes,
                &mut mesh_handles,
                build_portal_ring_mesh()?,
            )?,
            pool_ring: make_dyn(
                &mut arena,
                &mut meshes,
                &mut mesh_handles,
                build_pool_ring_mesh()?,
            )?,
            rune_overlay: make_dyn(
                &mut arena,
                &mut meshes,
                &mut mesh_handles,
                build_rune_overlay_mesh()?,
            )?,
            bridge: make_dyn(&mut arena, &mut meshes, &mut mesh_handles, bridge_mesh)?,
            bridge_glow: make_dyn(&mut arena, &mut meshes, &mut mesh_handles, bridge_glow_mesh)?,
            cat_door: make_dyn(
                &mut arena,
                &mut meshes,
                &mut mesh_handles,
                build_cat_door_mesh()?,
            )?,
            bell: make_dyn(&mut arena, &mut meshes, &mut mesh_handles, bell_mesh)?,
            bell_accent: make_dyn(&mut arena, &mut meshes, &mut mesh_handles, bell_accent_mesh)?,
        };
        let m = &material_handles;
        let dynamic_materials = DynamicMaterials {
            knight: m[MAT_KNIGHT],
            kitten: m[MAT_KITTEN],
            cloth_arden: m[MAT_CLOTH_ARDEN],
            cloth_lior: m[MAT_CLOTH_LIOR],
            wood: m[MAT_WOOD],
            metal: m[MAT_METAL],
            gold: m[MAT_GOLD],
            basalt: m[MAT_BASALT],
            portal_idle: m[MAT_PORTAL_IDLE],
            portal_active: m[MAT_PORTAL_ACTIVE],
            rune: m[MAT_RUNE],
            neon: m[MAT_NEON],
            particle: m[MAT_PARTICLE],
        };
        let particle_batch = insert_handle(&mut arena)?;

        Ok(Self {
            uploaded: false,
            textures,
            texture_handles,
            materials,
            material_handles,
            pending_meshes: meshes,
            mesh_handles,
            static_batches,
            dynamic_handles,
            dynamic_materials,
            particle_batch,
            particle_support: false,
        })
    }

    fn upload(&mut self, renderer: &mut dyn Renderer) -> Result<(), String> {
        if self.uploaded {
            return Ok(());
        }
        for (index, texture) in self.textures.iter().enumerate() {
            let handle = *self
                .texture_handles
                .get(index)
                .ok_or_else(|| "дескриптор текстуры вне диапазона".to_string())?;
            renderer
                .upload_texture(handle, texture)
                .map_err(|error| format!("загрузка текстуры сцены: {error}"))?;
        }
        for (index, mesh) in self.pending_meshes.iter().enumerate() {
            let handle = *self
                .mesh_handles
                .get(index)
                .ok_or_else(|| "дескриптор меша вне диапазона".to_string())?;
            renderer
                .upload_mesh(handle, mesh)
                .map_err(|error| format!("загрузка меша сцены: {error}"))?;
        }
        for (index, material) in self.materials.iter().enumerate() {
            let handle = *self
                .material_handles
                .get(index)
                .ok_or_else(|| "дескриптор материала вне диапазона".to_string())?;
            renderer
                .upload_material(handle, material)
                .map_err(|error| format!("загрузка материала сцены: {error}"))?;
        }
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
        self.uploaded = true;
        Ok(())
    }

    /// Upload resources if needed, update particles and submit one scene frame.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        renderer: &mut dyn Renderer,
        world: &WorldState,
        time: f32,
        knight: &PlayerState,
        kitten: &PlayerState,
        local_slot: u8,
        hide_local_knight: bool,
        camera: &Camera,
        particles: &[ParticleInstance],
        lighting: &RenderLighting,
        commands: &mut CommandBuffer,
    ) -> Result<(), String> {
        self.upload(renderer)?;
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
            commands,
        )?;
        renderer
            .submit(commands.commands())
            .map_err(|error| format!("отрисовка сцены: {error}"))
    }

    #[allow(clippy::too_many_arguments)]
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
        commands: &mut CommandBuffer,
    ) -> Result<(), String> {
        let t = if time.is_finite() { time.max(0.0) } else { 0.0 };
        commands.begin().map_err(|error| error.to_string())?;
        push_command(
            commands,
            DrawCommand::Clear {
                color: [0.035, 0.045, 0.085, 1.0],
                depth: 1.0,
            },
        )?;
        push_command(
            commands,
            DrawCommand::SetCamera {
                view: *camera.view(),
                projection: *camera.projection(),
            },
        )?;
        push_command(commands, DrawCommand::SetLighting(*lighting))?;

        for batch in &self.static_batches {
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

        let dh = &self.dynamic_handles;
        let dm = &self.dynamic_materials;

        // Swinging banners (rigid pendulums around their top anchors).
        let banner_sway = |phase: f32| -> f32 {
            -(0.12 + 0.10 * (t * 1.5 + phase).sin() + 0.04 * (t * 2.8 + phase * 1.7).sin())
        };
        for (index, anchor) in [[-4.8_f32, 3.95, -8.27], [4.8, 3.95, -8.27]]
            .iter()
            .enumerate()
        {
            let pose = pivot_pose(
                *anchor,
                0.0,
                [1.0, 0.0, 0.0],
                banner_sway(index as f32 * 1.4),
            )?;
            draw_mesh(commands, &dh.banner_arden, dm.cloth_arden, &pose)?;
        }
        for (index, anchor) in [[-8.16_f32, 3.24, -1.6], [-8.16, 3.24, -5.9]]
            .iter()
            .enumerate()
        {
            let pose = pivot_pose(
                *anchor,
                PI * 0.5,
                [1.0, 0.0, 0.0],
                banner_sway(2.3 + index as f32 * 1.3),
            )?;
            draw_mesh(commands, &dh.banner_lior, dm.cloth_lior, &pose)?;
        }

        // Lever arm.
        let lever_pose = pivot_pose(
            LEVER_PIVOT,
            0.0,
            [0.0, 0.0, 1.0],
            lever_angle(world.lever_t),
        )?;
        draw_mesh(commands, &dh.lever_wood, dm.wood, &lever_pose)?;
        draw_mesh(commands, &dh.lever_metal, dm.metal, &lever_pose)?;

        // Heavy gate (rises when Knight holds the lever and the latch is unlocked).
        let gate_pose = translation_pose([GATE_X, gate_lift(world.gate_t), GATE_Z])?;
        draw_mesh(commands, &dh.gate_wood, dm.wood, &gate_pose)?;
        draw_mesh(commands, &dh.gate_metal, dm.metal, &gate_pose)?;

        // Portal aperture: dark swirl idle + bright active layer.
        let idle_pose = translation_pose(PORTAL_APERTURE_CENTER)?
            .compose(&Motor::rotation([0.0, 0.0, 1.0], t * 0.10).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        draw_mesh(commands, &dh.portal_disc, dm.portal_idle, &idle_pose)?;
        if world.portal_t > 0.05 {
            let active_origin = [
                PORTAL_APERTURE_CENTER[0],
                PORTAL_APERTURE_CENTER[1],
                PORTAL_APERTURE_CENTER[2] + 0.03,
            ];
            let active_pose = translation_pose(active_origin)?
                .compose(&Motor::rotation([0.0, 0.0, 1.0], t * 0.55).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            draw_mesh(commands, &dh.portal_disc, dm.portal_active, &active_pose)?;
        }
        if world.all_runes_lit() || world.portal_t > 0.05 {
            let ring_pose = pivot_pose(
                [0.0, PORTAL_SPRING_Y, PORTAL_RING_Z + 0.02],
                0.0,
                [0.0, 0.0, 1.0],
                -t * 0.16,
            )?;
            draw_mesh(commands, &dh.portal_ring, dm.rune, &ring_pose)?;
        }
        if world.energy > 0.01 || world.portal_t > 0.01 {
            let pool_pose = pivot_pose(
                [POOL_CENTER[0], POOL_RUNE_RING_Y, POOL_CENTER[2]],
                0.0,
                [0.0, 1.0, 0.0],
                t * 0.22,
            )?;
            draw_mesh(commands, &dh.pool_ring, dm.rune, &pool_pose)?;
        }

        // Rune stone plaques + crystals light up when the resonance wave reaches them.
        for (index, pos) in RUNE_POS.iter().enumerate() {
            if !world.runes_lit[index] && world.rune_flash[index] <= 0.0 {
                continue;
            }
            let dir = normalize3([POOL_CENTER[0] - pos[0], 0.0, POOL_CENTER[2] - pos[2]]);
            let yaw = dir[0].atan2(dir[2]);
            let plaque_pos = [pos[0] + dir[0] * 0.26, 1.04, pos[2] + dir[2] * 0.26];
            let pose = motor_pose(plaque_pos, yaw, 0.0)?;
            draw_mesh(commands, &dh.rune_overlay, dm.rune, &pose)?;
        }

        // Runic bridge rising from below the floor.
        let bridge_pose = translation_pose([
            BRIDGE_CENTER[0],
            bridge_lift(world.bridge_t),
            BRIDGE_CENTER[2],
        ])?;
        draw_mesh(commands, &dh.bridge, dm.basalt, &bridge_pose)?;
        if world.bridge_t > 0.04 {
            draw_mesh(commands, &dh.bridge_glow, dm.neon, &bridge_pose)?;
        }

        // Cat flap door (hinged on the west wall).
        let flap_pose = pivot_pose(CAT_FLAP_HINGE, 0.0, [0.0, 1.0, 0.0], -world.flap_t * 1.35)?;
        draw_mesh(commands, &dh.cat_door, dm.wood, &flap_pose)?;

        // Resonance bell floating above its pedestal.
        let bell_pose = pivot_pose(
            [BELL_POS[0], 1.08 + 0.05 * (t * 2.3).sin(), BELL_POS[2]],
            0.0,
            [0.0, 1.0, 0.0],
            t * 0.7,
        )?;
        draw_mesh(commands, &dh.bell, dm.metal, &bell_pose)?;
        draw_mesh(commands, &dh.bell_accent, dm.gold, &bell_pose)?;

        // Characters.
        let knight_pose = motor_pose(knight.position, knight.yaw, 0.0)?;
        let kitten_pose = motor_pose(
            [
                kitten.position[0],
                kitten.position[1] + 0.006 * (t * 3.0).sin(),
                kitten.position[2],
            ],
            kitten.yaw,
            (-kitten.velocity_y * 0.015).clamp(-0.18, 0.18),
        )?;
        if !(hide_local_knight && local_slot == 0) {
            draw_mesh(commands, &dh.knight, dm.knight, &knight_pose)?;
        }
        draw_mesh(commands, &dh.kitten, dm.kitten, &kitten_pose)?;

        // Particles last (additive billboards, depth-tested without depth writes).
        if self.particle_support {
            push_command(
                commands,
                DrawCommand::DrawParticles {
                    buffer: self.particle_batch,
                    material: dm.particle,
                    model: identity(),
                    count: particle_count,
                    additive: true,
                },
            )?;
        }
        commands.end().map_err(|error| error.to_string())?;
        Ok(())
    }
}

fn translation_pose(pos: V3) -> Result<Motor, String> {
    Motor::translation(pos[0], pos[1], pos[2]).map_err(|error| error.to_string())
}

fn pivot_pose(anchor: V3, yaw: f32, axis: V3, angle: f32) -> Result<Motor, String> {
    let translation = translation_pose(anchor)?;
    let base = if yaw.abs() > 1e-7 {
        let rot_y = Motor::rotation([0.0, 1.0, 0.0], yaw).map_err(|error| error.to_string())?;
        translation
            .compose(&rot_y)
            .map_err(|error| error.to_string())?
    } else {
        translation
    };
    if angle.abs() <= 1e-7 {
        return Ok(base);
    }
    let rot = Motor::rotation(axis, angle).map_err(|error| error.to_string())?;
    base.compose(&rot).map_err(|error| error.to_string())
}

// `DrawCommand` is moved straight into `CommandBuffer::push` (no copy); passing it by
// value keeps the call sites concise and allocation-free.
#[allow(clippy::large_types_passed_by_value)]
fn push_command(commands: &mut CommandBuffer, command: DrawCommand) -> Result<(), String> {
    commands.push(command).map_err(|error| error.to_string())
}

fn draw_mesh(
    commands: &mut CommandBuffer,
    mesh: &DynamicMesh,
    material: ResourceHandle,
    pose: &Motor,
) -> Result<(), String> {
    let model: Mat4 = pose.to_matrix().map_err(|error| error.to_string())?;
    push_command(
        commands,
        DrawCommand::DrawIndexed {
            mesh: mesh.mesh,
            material,
            model,
            index_count: mesh.indices,
        },
    )
}

// ---------------------------------------------------------------------------
// Static courtyard geometry
// ---------------------------------------------------------------------------

struct StaticBatches {
    paving: MeshBuilder,
    wall: MeshBuilder,
    basalt: MeshBuilder,
    wood: MeshBuilder,
    metal: MeshBuilder,
    gold: MeshBuilder,
    crystal: MeshBuilder,
    mirror: MeshBuilder,
    coals: MeshBuilder,
    neon: MeshBuilder,
    teal_glow: MeshBuilder,
}

impl StaticBatches {
    fn new() -> Self {
        Self {
            paving: MeshBuilder::new(),
            wall: MeshBuilder::new(),
            basalt: MeshBuilder::new(),
            wood: MeshBuilder::new(),
            metal: MeshBuilder::new(),
            gold: MeshBuilder::new(),
            crystal: MeshBuilder::new(),
            mirror: MeshBuilder::new(),
            coals: MeshBuilder::new(),
            neon: MeshBuilder::new(),
            teal_glow: MeshBuilder::new(),
        }
    }

    fn take(self) -> Vec<(MeshBuilder, usize, &'static str)> {
        vec![
            (self.paving, MAT_PAVING, "мощение"),
            (self.wall, MAT_STONE_WALL, "стены"),
            (self.basalt, MAT_BASALT, "базальт"),
            (self.wood, MAT_WOOD, "дерево"),
            (self.metal, MAT_METAL, "металл"),
            (self.gold, MAT_GOLD, "золото"),
            (self.crystal, MAT_CRYSTAL, "кристаллы"),
            (self.mirror, MAT_MIRROR, "зеркало"),
            (self.coals, MAT_COALS, "угли"),
            (self.neon, MAT_NEON, "неон"),
            (self.teal_glow, MAT_TEAL_GLOW, "бирюзовое свечение"),
        ]
    }
}

fn build_courtyard(b: &mut StaticBatches) -> Result<(), String> {
    // --- Paving: floor slab + portal steps ------------------------------
    b.paving.push_box(
        [0.0, -0.2, 0.0],
        [FLOOR_HALF * 2.0, 0.4, FLOOR_HALF * 2.0],
        Some(2.2),
        FULL_UV,
    )?;
    b.paving
        .push_box([0.0, 0.05, -7.58], [3.2, 0.10, 0.42], Some(2.2), FULL_UV)?;
    b.paving
        .push_box([0.0, 0.09, -7.92], [3.2, 0.18, 0.36], Some(2.2), FULL_UV)?;

    // --- Perimeter walls -------------------------------------------------
    let wall_extent = 8.8_f32;
    let north_left_w = wall_extent - PORTAL_OUTER_R;
    b.wall.push_box(
        [
            -(PORTAL_OUTER_R + north_left_w * 0.5),
            NORTH_WALL_HEIGHT * 0.5,
            -WALL_CENTER,
        ],
        [north_left_w, NORTH_WALL_HEIGHT, 0.5],
        Some(1.8),
        FULL_UV,
    )?;
    b.wall.push_box(
        [
            (PORTAL_OUTER_R + north_left_w * 0.5),
            NORTH_WALL_HEIGHT * 0.5,
            -WALL_CENTER,
        ],
        [north_left_w, NORTH_WALL_HEIGHT, 0.5],
        Some(1.8),
        FULL_UV,
    )?;
    let arch_top = PORTAL_SPRING_Y + PORTAL_OUTER_R;
    b.wall.push_box(
        [0.0, (arch_top + NORTH_WALL_HEIGHT) * 0.5, -WALL_CENTER],
        [PORTAL_OUTER_R * 2.0, NORTH_WALL_HEIGHT - arch_top, 0.5],
        Some(1.8),
        FULL_UV,
    )?;
    // East wall with the heavy gate opening (z in [-3.9, -1.7], height 3.0).
    b.wall.push_box(
        [WALL_CENTER, WALL_HEIGHT * 0.5, (-wall_extent - 3.9) * 0.5],
        [0.5, WALL_HEIGHT, wall_extent - 3.9],
        Some(1.8),
        FULL_UV,
    )?;
    b.wall.push_box(
        [WALL_CENTER, WALL_HEIGHT * 0.5, (wall_extent - 1.7) * 0.5],
        [0.5, WALL_HEIGHT, wall_extent + 1.7],
        Some(1.8),
        FULL_UV,
    )?;
    b.wall.push_box(
        [WALL_CENTER, 3.2, GATE_Z],
        [0.5, 0.4, 2.2],
        Some(1.8),
        FULL_UV,
    )?;
    // West + south walls.
    b.wall.push_box(
        [-WALL_CENTER, WALL_HEIGHT * 0.5, 0.0],
        [0.5, WALL_HEIGHT, 17.6],
        Some(1.8),
        FULL_UV,
    )?;
    b.wall.push_box(
        [0.0, WALL_HEIGHT * 0.5, WALL_CENTER],
        [17.6, WALL_HEIGHT, 0.5],
        Some(1.8),
        FULL_UV,
    )?;

    // Battlements / merlons.
    for i in 0..11 {
        let x = -8.0 + i as f32 * 1.6;
        if x.abs() > 2.9 {
            b.wall.push_box(
                [x, NORTH_WALL_HEIGHT + 0.24, -WALL_CENTER],
                [0.85, 0.48, 0.62],
                Some(1.8),
                FULL_UV,
            )?;
        }
        b.wall.push_box(
            [x, WALL_HEIGHT + 0.22, WALL_CENTER],
            [0.85, 0.44, 0.62],
            Some(1.8),
            FULL_UV,
        )?;
    }
    for i in 0..11 {
        let z = -8.0 + i as f32 * 1.6;
        b.wall.push_box(
            [-WALL_CENTER, WALL_HEIGHT + 0.22, z],
            [0.62, 0.44, 0.85],
            Some(1.8),
            FULL_UV,
        )?;
        if (z - GATE_Z).abs() > 1.4 {
            b.wall.push_box(
                [WALL_CENTER, WALL_HEIGHT + 0.22, z],
                [0.62, 0.44, 0.85],
                Some(1.8),
                FULL_UV,
            )?;
        }
    }

    // Corner towers + basalt cone roofs + gold bands.
    for sx in [-1.0_f32, 1.0] {
        for sz in [-1.0_f32, 1.0] {
            let base = [sx * 7.85, 0.0, sz * 7.85];
            b.wall
                .push_cylinder(base, 0.95, 0.95, 5.0, 14, Some(1.7), FULL_UV)?;
            b.basalt
                .push_cone([base[0], 5.0, base[2]], 1.18, 1.35, 14, FULL_UV)?;
            b.gold.push_cylinder(
                [base[0], 4.55, base[2]],
                1.02,
                1.02,
                0.18,
                14,
                None,
                FULL_UV,
            )?;
        }
    }

    // South columns.
    for x in [-4.4_f32, 4.4] {
        b.wall
            .push_cylinder([x, 0.0, 8.0], 0.40, 0.36, 3.0, 12, Some(1.5), FULL_UV)?;
        b.wall
            .push_box([x, 0.14, 8.0], [1.0, 0.28, 1.0], Some(1.8), FULL_UV)?;
        b.wall
            .push_box([x, 3.08, 8.0], [0.95, 0.20, 0.95], Some(1.8), FULL_UV)?;
    }
    // Portal flanking columns.
    for x in [TORCHES[0][0], TORCHES[1][0]] {
        b.wall
            .push_cylinder([x, 0.0, -8.1], 0.38, 0.34, 4.4, 12, Some(1.6), FULL_UV)?;
        b.wall
            .push_box([x, 0.15, -8.1], [0.95, 0.30, 0.95], Some(1.8), FULL_UV)?;
        b.wall
            .push_box([x, 4.45, -8.1], [0.88, 0.20, 0.88], Some(1.8), FULL_UV)?;
    }

    // Balcony (shield toss / shoulder ledge) on the east wall.
    b.wall
        .push_box([7.55, 2.0, 1.7], [1.55, 0.28, 2.05], Some(1.6), FULL_UV)?;
    b.wall
        .push_box([7.5, 1.62, 1.0], [0.9, 0.5, 0.3], Some(1.6), FULL_UV)?;
    b.wall
        .push_box([7.5, 1.62, 2.4], [0.9, 0.5, 0.3], Some(1.6), FULL_UV)?;
    for z in [0.78_f32, 1.24, 1.7, 2.16, 2.62] {
        b.metal
            .push_box([6.86, 2.5, z], [0.07, 0.72, 0.07], None, FULL_UV)?;
    }
    b.metal
        .push_box([6.86, 2.84, 1.7], [0.08, 0.08, 2.0], None, FULL_UV)?;
    b.metal
        .push_box([8.24, 2.84, 1.7], [0.08, 0.08, 2.0], None, FULL_UV)?;

    // Mirror pool rim + gold studs.
    b.basalt.push_ring(
        [POOL_CENTER[0], 0.035, POOL_CENTER[2]],
        [0.0, 1.0, 0.0],
        POOL_RADIUS,
        POOL_RADIUS + 0.18,
        40,
        false,
        POOL_RADIUS + 0.18,
        FULL_UV,
    )?;
    for i in 0..8 {
        let ang = std::f32::consts::TAU * i as f32 / 8.0;
        let x = POOL_CENTER[0] + ang.cos() * (POOL_RADIUS + 0.09);
        let z = POOL_CENTER[2] + ang.sin() * (POOL_RADIUS + 0.09);
        b.gold
            .push_box([x, 0.055, z], [0.13, 0.045, 0.13], None, FULL_UV)?;
    }
    // Mirror disc itself.
    b.mirror.push_disc(
        [POOL_CENTER[0], 0.022, POOL_CENTER[2]],
        [0.0, 1.0, 0.0],
        POOL_RADIUS,
        40,
        FULL_UV,
    )?;

    // --- Portal (north wall): basalt arch, jambs, keystone --------------
    b.basalt.push_arch(
        0.0,
        PORTAL_SPRING_Y,
        PORTAL_Z,
        PORTAL_INNER_R,
        PORTAL_OUTER_R,
        1.1,
        11,
        FULL_UV,
    )?;
    let jamb_x = (PORTAL_INNER_R + PORTAL_OUTER_R) * 0.5;
    for sx in [-1.0_f32, 1.0] {
        b.basalt.push_box(
            [sx * jamb_x, PORTAL_SPRING_Y * 0.5, PORTAL_Z],
            [PORTAL_OUTER_R - PORTAL_INNER_R, PORTAL_SPRING_Y, 1.1],
            None,
            FULL_UV,
        )?;
        b.basalt.push_box(
            [sx * jamb_x, 0.14, PORTAL_Z + 0.05],
            [PORTAL_OUTER_R - PORTAL_INNER_R + 0.15, 0.28, 1.25],
            None,
            FULL_UV,
        )?;
    }
    b.gold.push_box(
        [
            0.0,
            PORTAL_SPRING_Y + PORTAL_OUTER_R - 0.12,
            PORTAL_Z + 0.58,
        ],
        [0.46, 0.68, 0.14],
        None,
        FULL_UV,
    )?;

    // Gate frame (basalt trim on the east wall) + gold keystone.
    b.basalt
        .push_box([8.26, 1.5, -4.05], [0.36, 3.0, 0.36], None, FULL_UV)?;
    b.basalt
        .push_box([8.26, 1.5, -1.55], [0.36, 3.0, 0.36], None, FULL_UV)?;
    b.basalt
        .push_box([8.26, 3.08, GATE_Z], [0.36, 0.18, 2.86], None, FULL_UV)?;
    b.gold
        .push_box([8.12, 3.16, GATE_Z], [0.14, 0.24, 0.32], None, FULL_UV)?;

    // Rune stones (basalt obelisks + gold caps).
    for pos in RUNE_POS {
        b.basalt
            .push_box([pos[0], 0.14, pos[2]], [0.78, 0.28, 0.78], None, FULL_UV)?;
        b.basalt
            .push_box([pos[0], 0.90, pos[2]], [0.46, 1.28, 0.46], None, FULL_UV)?;
        b.gold
            .push_box([pos[0], 1.56, pos[2]], [0.52, 0.08, 0.52], None, FULL_UV)?;
    }

    // Braziers (basalt pedestal, metal bowl, coals).
    for pos in BRAZIERS {
        b.basalt
            .push_box([pos[0], 0.38, pos[2]], [0.52, 0.76, 0.52], None, FULL_UV)?;
        b.basalt
            .push_box([pos[0], 0.08, pos[2]], [0.72, 0.16, 0.72], None, FULL_UV)?;
        b.metal
            .push_cylinder([pos[0], 0.76, pos[2]], 0.16, 0.48, 0.32, 12, None, FULL_UV)?;
        b.metal.push_ring(
            [pos[0], 1.085, pos[2]],
            [0.0, 1.0, 0.0],
            0.34,
            0.50,
            18,
            false,
            0.5,
            FULL_UV,
        )?;
        b.coals
            .push_disc([pos[0], 1.075, pos[2]], [0.0, 1.0, 0.0], 0.35, 14, FULL_UV)?;
    }

    // Wall torches on the portal columns.
    for pos in TORCHES {
        b.metal
            .push_box([pos[0], 2.36, -7.86], [0.10, 0.10, 0.30], None, FULL_UV)?;
        b.metal
            .push_cylinder([pos[0], 2.30, pos[2]], 0.08, 0.17, 0.16, 10, None, FULL_UV)?;
        b.coals
            .push_cone([pos[0], 2.44, pos[2]], 0.11, 0.22, 8, FULL_UV)?;
    }

    // Gate lantern.
    b.metal
        .push_box([7.95, 2.82, GATE_Z], [0.50, 0.06, 0.06], None, FULL_UV)?;
    b.metal
        .push_box([7.74, 2.68, GATE_Z], [0.04, 0.24, 0.04], None, FULL_UV)?;
    b.metal
        .push_box([7.74, 2.61, GATE_Z], [0.24, 0.05, 0.24], None, FULL_UV)?;
    b.coals
        .push_box([7.74, 2.46, GATE_Z], [0.18, 0.24, 0.18], None, FULL_UV)?;

    // Heavy lever station (pedestal + gold trim + flat iron gear).
    b.basalt.push_box(
        [LEVER_POS[0], 0.42, LEVER_POS[2]],
        [0.78, 0.84, 0.78],
        None,
        FULL_UV,
    )?;
    b.basalt.push_box(
        [LEVER_POS[0], 0.10, LEVER_POS[2]],
        [1.05, 0.20, 1.05],
        None,
        FULL_UV,
    )?;
    b.gold.push_box(
        [LEVER_POS[0], 0.88, LEVER_POS[2]],
        [0.90, 0.08, 0.90],
        None,
        FULL_UV,
    )?;
    b.metal.push_cylinder(
        [LEVER_POS[0], 0.92, LEVER_POS[2]],
        0.26,
        0.26,
        0.12,
        12,
        None,
        FULL_UV,
    )?;

    // Cat flap frame + teal glow behind the hinged door (west wall).
    b.teal_glow.push_box(
        [-8.285, 0.36, CAT_FLAP_Z],
        [0.02, 0.58, 0.58],
        None,
        FULL_UV,
    )?;
    b.metal.push_box(
        [-8.265, 0.70, CAT_FLAP_Z],
        [0.08, 0.08, 0.74],
        None,
        FULL_UV,
    )?;
    b.metal.push_box(
        [-8.265, 0.36, CAT_FLAP_Z - 0.33],
        [0.08, 0.62, 0.07],
        None,
        FULL_UV,
    )?;
    b.metal.push_box(
        [-8.265, 0.36, CAT_FLAP_Z + 0.33],
        [0.08, 0.62, 0.07],
        None,
        FULL_UV,
    )?;

    // Resonance bell pedestal.
    b.basalt.push_box(
        [BELL_POS[0], 0.28, BELL_POS[2]],
        [0.62, 0.56, 0.62],
        None,
        FULL_UV,
    )?;
    b.basalt.push_box(
        [BELL_POS[0], 0.07, BELL_POS[2]],
        [0.82, 0.14, 0.82],
        None,
        FULL_UV,
    )?;
    b.gold.push_box(
        [BELL_POS[0], 0.58, BELL_POS[2]],
        [0.68, 0.06, 0.68],
        None,
        FULL_UV,
    )?;

    // Lior crystal cluster (several leaning shards).
    let shards: [(V3, f32, f32, u32, f32, [f32; 2]); 9] = [
        (
            [CRYSTAL_CENTER[0] - 0.15, 0.0, CRYSTAL_CENTER[2] - 0.25],
            0.34,
            2.25,
            6,
            0.3,
            [0.12, -0.06],
        ),
        (
            [CRYSTAL_CENTER[0] + 0.35, 0.0, CRYSTAL_CENTER[2] - 0.45],
            0.26,
            1.55,
            6,
            1.1,
            [-0.08, 0.10],
        ),
        (
            [CRYSTAL_CENTER[0] - 0.55, 0.0, CRYSTAL_CENTER[2] + 0.15],
            0.24,
            1.45,
            5,
            2.0,
            [0.06, 0.08],
        ),
        (
            [CRYSTAL_CENTER[0] + 0.15, 0.0, CRYSTAL_CENTER[2] + 0.35],
            0.20,
            1.05,
            5,
            0.8,
            [-0.05, 0.12],
        ),
        (
            [CRYSTAL_CENTER[0] - 0.85, 0.0, CRYSTAL_CENTER[2] - 0.55],
            0.17,
            0.95,
            5,
            1.7,
            [0.10, 0.02],
        ),
        (
            [CRYSTAL_CENTER[0] + 0.72, 0.0, CRYSTAL_CENTER[2] + 0.10],
            0.15,
            0.80,
            6,
            2.5,
            [-0.04, 0.06],
        ),
        (
            [CRYSTAL_CENTER[0] + 0.0, 0.0, CRYSTAL_CENTER[2] + 0.05],
            0.30,
            0.55,
            5,
            0.5,
            [0.0, 0.0],
        ),
        ([-5.1, 0.0, -3.4], 0.16, 0.65, 5, 1.2, [0.05, 0.04]),
        (
            [BOOST_ZONE[0] - 0.25, 2.14, BOOST_ZONE[2] - 0.15],
            0.15,
            0.48,
            5,
            0.4,
            [0.0, 0.05],
        ),
    ];
    for (base, radius, height, sides, rot, lean) in shards {
        b.crystal
            .push_crystal(base, radius, height, sides, rot, lean, FULL_UV)?;
    }
    // Two small crystals on the balcony edge.
    b.crystal.push_crystal(
        [7.25, 2.14, 1.95],
        0.11,
        0.34,
        5,
        0.9,
        [-0.03, 0.02],
        FULL_UV,
    )?;

    // Crates, barrels, training dummy (south-east corner).
    b.wood
        .push_box([5.45, 0.35, 4.6], [0.70, 0.70, 0.70], Some(0.8), FULL_UV)?;
    b.wood
        .push_box([6.12, 0.30, 5.15], [0.60, 0.60, 0.60], Some(0.8), FULL_UV)?;
    b.wood
        .push_box([5.48, 0.98, 4.62], [0.55, 0.55, 0.55], Some(0.8), FULL_UV)?;
    let barrels: [(f32, f32, f32, f32); 3] = [
        (4.50, 0.30, 5.55, 0.78),
        (4.95, 0.28, 6.00, 0.72),
        (4.10, 0.27, 4.90, 0.70),
    ];
    for (x, r, z, h) in barrels {
        b.wood
            .push_cylinder([x, 0.0, z], r, r * 0.92, h, 12, None, FULL_UV)?;
        b.metal
            .push_cylinder([x, 0.16, z], r + 0.015, r + 0.015, 0.05, 12, None, FULL_UV)?;
        b.metal
            .push_cylinder([x, h - 0.2, z], r * 0.98, r * 0.98, 0.05, 12, None, FULL_UV)?;
    }
    // Dummy.
    b.wood
        .push_cylinder([2.9, 0.0, 4.9], 0.07, 0.06, 1.85, 8, None, FULL_UV)?;
    b.wood
        .push_box([2.9, 1.28, 4.9], [0.95, 0.09, 0.09], None, FULL_UV)?;
    b.wood
        .push_box([2.9, 1.25, 4.9], [0.42, 0.55, 0.26], None, FULL_UV)?;
    b.metal
        .push_box([2.9, 1.68, 4.9], [0.28, 0.28, 0.28], None, FULL_UV)?;
    b.metal
        .push_box([2.42, 1.31, 4.9], [0.18, 0.16, 0.20], None, FULL_UV)?;
    b.metal
        .push_box([3.38, 1.31, 4.9], [0.18, 0.16, 0.20], None, FULL_UV)?;

    Ok(())
}

// ---------------------------------------------------------------------------
// Dynamic mesh builders
// ---------------------------------------------------------------------------

fn part(builder: &mut MeshBuilder, center: V3, size: V3, uv: [f32; 4]) -> Result<(), String> {
    builder.push_box(center, size, None, uv)
}

fn build_knight_mesh() -> Result<MeshAsset, String> {
    let mut b = MeshBuilder::new();
    // Legs and boots.
    part(&mut b, [-0.17, 0.36, 0.0], [0.22, 0.72, 0.28], ATLAS_DARK)?;
    part(&mut b, [0.17, 0.36, 0.0], [0.22, 0.72, 0.28], ATLAS_DARK)?;
    part(&mut b, [-0.17, 0.74, 0.12], [0.22, 0.16, 0.10], ATLAS_STEEL)?;
    part(&mut b, [0.17, 0.74, 0.12], [0.22, 0.16, 0.10], ATLAS_STEEL)?;
    // Cuirass, belt and tabard.
    part(&mut b, [0.0, 1.12, 0.0], [0.62, 0.68, 0.36], ATLAS_STEEL)?;
    part(&mut b, [0.0, 0.82, 0.0], [0.66, 0.10, 0.40], ATLAS_GOLD)?;
    part(&mut b, [0.0, 0.55, 0.185], [0.32, 0.58, 0.05], ATLAS_CLOTH)?;
    part(&mut b, [0.0, 0.55, -0.185], [0.32, 0.58, 0.05], ATLAS_CLOTH)?;
    // Pauldrons, arms and gauntlets.
    for sx in [-1.0_f32, 1.0] {
        part(
            &mut b,
            [sx * 0.44, 1.44, 0.0],
            [0.30, 0.22, 0.44],
            ATLAS_STEEL,
        )?;
        part(
            &mut b,
            [sx * 0.44, 1.56, 0.0],
            [0.32, 0.06, 0.46],
            ATLAS_GOLD,
        )?;
        part(
            &mut b,
            [sx * 0.47, 1.10, 0.0],
            [0.17, 0.50, 0.22],
            ATLAS_STEEL,
        )?;
        part(
            &mut b,
            [sx * 0.47, 0.83, 0.02],
            [0.19, 0.18, 0.24],
            ATLAS_DARK,
        )?;
    }
    // Collar, helmet, visor, crest.
    part(&mut b, [0.0, 1.48, 0.0], [0.42, 0.09, 0.36], ATLAS_GOLD)?;
    part(&mut b, [0.0, 1.72, 0.0], [0.36, 0.36, 0.36], ATLAS_STEEL)?;
    part(&mut b, [0.0, 1.74, 0.185], [0.28, 0.08, 0.03], ATLAS_DARK)?;
    part(&mut b, [0.0, 1.94, 0.0], [0.12, 0.10, 0.40], ATLAS_GOLD)?;
    part(&mut b, [0.0, 2.02, -0.06], [0.12, 0.14, 0.32], ATLAS_CLOTH)?;
    // Shield on the left arm.
    part(&mut b, [-0.60, 1.08, 0.10], [0.10, 0.78, 0.56], ATLAS_CLOTH)?;
    part(&mut b, [-0.66, 1.08, 0.10], [0.035, 0.18, 0.18], ATLAS_GOLD)?;
    // Sword at the right hip.
    part(&mut b, [0.36, 0.75, -0.20], [0.06, 0.95, 0.10], ATLAS_STEEL)?;
    part(&mut b, [0.36, 1.24, -0.20], [0.24, 0.07, 0.12], ATLAS_GOLD)?;
    part(&mut b, [0.36, 1.34, -0.20], [0.06, 0.16, 0.06], ATLAS_DARK)?;
    b.finish()
}

fn build_kitten_mesh() -> Result<MeshAsset, String> {
    let mut b = MeshBuilder::new();
    // Body and head.
    part(&mut b, [0.0, 0.19, 0.0], [0.26, 0.22, 0.44], KITTEN_FUR)?;
    part(&mut b, [0.0, 0.33, 0.20], [0.28, 0.24, 0.24], KITTEN_FUR)?;
    // Ears (dark with pink inner).
    for sx in [-1.0_f32, 1.0] {
        part(
            &mut b,
            [sx * 0.085, 0.47, 0.19],
            [0.075, 0.11, 0.05],
            KITTEN_DARK,
        )?;
        part(
            &mut b,
            [sx * 0.085, 0.47, 0.218],
            [0.040, 0.060, 0.02],
            KITTEN_PINK,
        )?;
    }
    // Teal eyes with dark pupils, pink nose.
    for sx in [-1.0_f32, 1.0] {
        part(
            &mut b,
            [sx * 0.075, 0.35, 0.325],
            [0.055, 0.060, 0.015],
            KITTEN_TEAL,
        )?;
        part(
            &mut b,
            [sx * 0.075, 0.35, 0.334],
            [0.022, 0.045, 0.010],
            KITTEN_DARK,
        )?;
    }
    part(
        &mut b,
        [0.0, 0.305, 0.332],
        [0.040, 0.030, 0.015],
        KITTEN_PINK,
    )?;
    // Pink bow on the chest.
    part(
        &mut b,
        [0.0, 0.265, 0.240],
        [0.060, 0.060, 0.040],
        KITTEN_PINK,
    )?;
    for sx in [-1.0_f32, 1.0] {
        part(
            &mut b,
            [sx * 0.095, 0.265, 0.235],
            [0.100, 0.075, 0.040],
            KITTEN_PINK,
        )?;
        part(
            &mut b,
            [sx * 0.060, 0.200, 0.238],
            [0.040, 0.100, 0.030],
            KITTEN_PINK,
        )?;
    }
    // Paws.
    for sx in [-1.0_f32, 1.0] {
        part(
            &mut b,
            [sx * 0.085, 0.055, 0.16],
            [0.080, 0.11, 0.11],
            KITTEN_FUR,
        )?;
        part(
            &mut b,
            [sx * 0.085, 0.055, -0.15],
            [0.080, 0.11, 0.11],
            KITTEN_FUR,
        )?;
    }
    // Tail with a pink tip.
    part(&mut b, [0.0, 0.30, -0.27], [0.070, 0.070, 0.18], KITTEN_FUR)?;
    part(&mut b, [0.0, 0.43, -0.35], [0.060, 0.22, 0.060], KITTEN_FUR)?;
    part(
        &mut b,
        [0.0, 0.55, -0.35],
        [0.065, 0.07, 0.065],
        KITTEN_PINK,
    )?;
    b.finish()
}

fn build_banner_mesh(width: f32, height: f32, amp: f32, phase: f32) -> Result<MeshAsset, String> {
    let mut b = MeshBuilder::new();
    b.push_banner(width, height, 4, 8, amp, phase, FULL_UV)?;
    b.finish()
}

fn build_lever_meshes() -> Result<(MeshAsset, MeshAsset), String> {
    let mut wood = MeshBuilder::new();
    wood.push_box([0.0, 0.46, 0.0], [0.09, 0.92, 0.09], None, FULL_UV)?;
    let mut metal = MeshBuilder::new();
    metal.push_box([0.0, 0.95, 0.0], [0.26, 0.16, 0.26], None, FULL_UV)?;
    metal.push_box([0.0, 0.95, 0.0], [0.42, 0.07, 0.07], None, FULL_UV)?;
    metal.push_box([0.0, 0.25, 0.0], [0.11, 0.07, 0.11], None, FULL_UV)?;
    metal.push_box([0.0, 0.65, 0.0], [0.11, 0.07, 0.11], None, FULL_UV)?;
    metal.push_box([0.0, 0.05, 0.0], [0.20, 0.10, 0.20], None, FULL_UV)?;
    Ok((wood.finish()?, metal.finish()?))
}

fn build_gate_meshes() -> Result<(MeshAsset, MeshAsset), String> {
    let mut wood = MeshBuilder::new();
    wood.push_box([0.0, 1.375, 0.0], [0.14, 2.75, 2.2], Some(1.2), FULL_UV)?;
    let mut metal = MeshBuilder::new();
    for y in [0.32_f32, 1.375, 2.42] {
        metal.push_box([0.0, y, 0.0], [0.19, 0.16, 2.26], None, FULL_UV)?;
    }
    for z in [-0.75_f32, 0.75] {
        metal.push_box([0.0, 1.375, z], [0.18, 2.55, 0.14], None, FULL_UV)?;
    }
    metal.push_box([0.0, 1.35, 0.25], [0.22, 0.42, 0.42], None, FULL_UV)?;
    Ok((wood.finish()?, metal.finish()?))
}

fn build_portal_disc_mesh() -> Result<MeshAsset, String> {
    let mut b = MeshBuilder::new();
    // Local origin at the disc centre, facing +Z.
    b.push_disc(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        PORTAL_APERTURE_R,
        36,
        FULL_UV,
    )?;
    b.finish()
}

fn build_portal_ring_mesh() -> Result<MeshAsset, String> {
    let mut b = MeshBuilder::new();
    b.push_ring(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        1.68,
        2.14,
        48,
        true,
        2.14 * 0.5 / 0.45,
        FULL_UV,
    )?;
    b.finish()
}

fn build_pool_ring_mesh() -> Result<MeshAsset, String> {
    let mut b = MeshBuilder::new();
    b.push_ring(
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        0.92,
        1.34,
        40,
        true,
        1.34 * 0.5 / 0.44,
        FULL_UV,
    )?;
    b.finish()
}

fn build_rune_overlay_mesh() -> Result<MeshAsset, String> {
    let mut b = MeshBuilder::new();
    // Rune plaque facing +Z plus a small crystal on top.
    b.push_quad(
        [
            [-0.21, -0.36, 0.03],
            [0.21, -0.36, 0.03],
            [0.21, 0.36, 0.03],
            [-0.21, 0.36, 0.03],
        ],
        [0.0, 0.0, 1.0],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
    )?;
    b.push_crystal([0.0, 0.42, 0.0], 0.10, 0.34, 4, 0.6, [0.0, 0.0], FULL_UV)?;
    b.finish()
}

fn build_bridge_meshes() -> Result<(MeshAsset, MeshAsset), String> {
    let mut stone = MeshBuilder::new();
    let mut glow = MeshBuilder::new();
    // Local coordinates relative to BRIDGE_CENTER.
    for z_offset in [1.25_f32, 0.60, -0.05, -0.70] {
        stone.push_box([0.0, 0.02, z_offset], [1.8, 0.16, 0.56], Some(1.2), FULL_UV)?;
        glow.push_box([0.0, 0.105, z_offset], [0.14, 0.02, 0.44], None, FULL_UV)?;
    }
    Ok((stone.finish()?, glow.finish()?))
}

fn build_cat_door_mesh() -> Result<MeshAsset, String> {
    let mut b = MeshBuilder::new();
    // Local origin at the hinge (left edge), door spans +Z and +Y.
    b.push_box([0.0, 0.29, 0.29], [0.05, 0.58, 0.58], None, FULL_UV)?;
    b.finish()
}

fn build_bell_meshes() -> Result<(MeshAsset, MeshAsset), String> {
    let mut metal = MeshBuilder::new();
    metal.push_cylinder([0.0, -0.18, 0.0], 0.22, 0.10, 0.30, 12, None, FULL_UV)?;
    metal.push_cone([0.0, 0.12, 0.0], 0.10, 0.10, 10, FULL_UV)?;
    metal.push_box([0.0, -0.28, 0.0], [0.07, 0.10, 0.07], None, FULL_UV)?;
    metal.push_box([0.0, 0.25, 0.0], [0.05, 0.12, 0.05], None, FULL_UV)?;
    let mut gold = MeshBuilder::new();
    gold.push_cylinder([0.0, -0.06, 0.0], 0.17, 0.15, 0.06, 12, None, FULL_UV)?;
    gold.push_ring(
        [0.0, 0.26, 0.0],
        [0.0, 0.0, 1.0],
        0.08,
        0.13,
        12,
        false,
        0.13,
        FULL_UV,
    )?;
    Ok((metal.finish()?, gold.finish()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_resources_build_all_procedural_assets() {
        let resources = SceneResources::new().expect("resources");
        assert_eq!(resources.textures.len(), 14);
        assert_eq!(resources.materials.len(), 19);
        assert!(!resources.static_batches.is_empty());
        assert!(resources.static_batches.len() <= 12);
        assert!(resources.pending_meshes.len() >= 17);
        for texture in &resources.textures {
            assert!(texture.width > 0 && texture.height > 0);
            assert_eq!(
                texture.rgba8.len(),
                texture.width as usize * texture.height as usize * 4
            );
        }
        for mesh in &resources.pending_meshes {
            assert!(mesh.has_normals());
            assert!(!mesh.vertices.is_empty() && !mesh.indices.is_empty());
            assert!(mesh.vertices.iter().all(|v| v.uv[0] >= -1e-5
                && v.uv[0] <= 1.0 + 1e-5
                && v.uv[1] >= -1e-5
                && v.uv[1] <= 1.0 + 1e-5));
            if let Some(normals) = mesh.normals() {
                assert_eq!(normals.len(), mesh.vertices.len());
                assert!(normals
                    .iter()
                    .all(|n| (n[0] * n[0] + n[1] * n[1] + n[2] * n[2] - 1.0).abs() < 1e-3));
            }
        }
    }

    #[test]
    fn character_meshes_have_expected_scale() {
        let knight = build_knight_mesh().expect("knight");
        let (mut min_y, mut max_y) = (f32::MAX, f32::MIN);
        for v in &knight.vertices {
            min_y = min_y.min(v.position[1]);
            max_y = max_y.max(v.position[1]);
        }
        assert!(min_y >= -0.01 && min_y < 0.1);
        assert!(max_y > 1.9 && max_y < 2.3, "knight ~2 m, got {max_y}");
        let kitten = build_kitten_mesh().expect("kitten");
        let (mut kmin, mut kmax) = (f32::MAX, f32::MIN);
        for v in &kitten.vertices {
            kmin = kmin.min(v.position[1]);
            kmax = kmax.max(v.position[1]);
        }
        assert!(kmin >= -0.01);
        assert!(kmax > 0.35 && kmax < 0.75, "kitten small, got {kmax}");
    }
}
