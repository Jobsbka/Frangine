//! GL scene for DEMO-003 «Лунный кристалл»: procedural meshes/textures,
//! real GPU skinned humanoids, dynamic point lights, additive particles,
//! deterministic isometric follow camera and the software UI fallback path.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use threetone::assets::{MeshAsset, TextureAsset, Vertex3};
use threetone::fbx::{
    parse_fbx_animation, parse_fbx_hierarchy, FbxAnimationChannel, FbxAnimationProperty,
    FbxAnimationStack, FbxHierarchy, FbxRotationOrder, FBX_KTIME_TICKS_PER_SECOND,
};
use threetone::fbx_rig::parse_fbx_rig;
use threetone::ga::Motor;
use threetone::image::load_image;
use threetone::iso_world::Tile;
use threetone::mesh_import::MeshImportOptions;
use threetone::particles::{ParticleConfig, ParticleInstance, ParticleSystem};
use threetone::render::{
    identity, Camera, CommandBuffer, DrawCommand, Mat4, Material, PointLight, RenderLighting,
    Renderer,
};
use threetone::resource::{ResourceArena, ResourceHandle};
use threetone::skeleton::{Joint, JointLimits, Pose, RestJoint, SkeletonAsset};
use threetone::skinning::{SkinInstance, SkinWeights};
use threetone::ui_core::UiDrawList;
use threetone::ui_render;

use crate::game::{Game, Phase, DOOR_TILE};

/// Window width in pixels.
pub const VIEWPORT_WIDTH: u32 = 1280;
/// Window height in pixels.
pub const VIEWPORT_HEIGHT: u32 = 800;
const VIEWPORT_ASPECT: f32 = VIEWPORT_WIDTH as f32 / VIEWPORT_HEIGHT as f32;
const CAMERA_FOV: f32 = 0.65;
const CAMERA_NEAR: f32 = 0.2;
const CAMERA_FAR: f32 = 120.0;
const CAMERA_OFFSET: [f32; 3] = [9.0, 11.0, 9.0];

const TREE_POSITIONS: [[f32; 3]; 8] = [
    [10.4, 0.0, 1.6],
    [13.6, 0.0, 1.6],
    [14.3, 0.0, 3.4],
    [14.2, 0.0, 6.4],
    [10.3, 0.0, 9.5],
    [13.3, 0.0, 9.6],
    [1.4, 0.0, 6.4],
    [6.4, 0.0, 9.5],
];

const LANTERN_POSITIONS: [[f32; 3]; 4] = [
    [4.9, 0.0, 3.9],
    [7.3, 0.0, 4.05],
    [10.0, 0.0, 5.3],
    [11.5, 0.0, 7.2],
];

const LANTERN_PHASES: [f32; 4] = [0.0, 1.7, 3.1, 4.6];

const MUSHROOM_POSITIONS: [[f32; 3]; 5] = [
    [1.6, 0.0, 7.2],
    [4.4, 0.0, 10.2],
    [6.8, 0.0, 9.4],
    [10.6, 0.0, 2.4],
    [10.7, 0.0, 6.8],
];

const PEDESTAL_POSITION: [f32; 3] = [12.5, 0.0, 8.5];
const CRYSTAL_REST_Y: f32 = 1.08;
/// World position of the dedicated menu cat preview stage.
const MENU_CAT_POSITION: [f32; 3] = [5.2, 0.0, 5.2];
/// Height of the menu stage top surface (cat feet rest here).
const MENU_STAGE_TOP: f32 = 0.26;
const LANTERN_PARTICLE_CAPACITY: usize = 128;
const CRYSTAL_PARTICLE_CAPACITY: usize = 256;
const PARTICLES_CAPACITY: usize =
    LANTERN_PARTICLE_CAPACITY * LANTERN_POSITIONS.len() + CRYSTAL_PARTICLE_CAPACITY;

const MAX_POINT_LIGHTS: usize = 8;

const CAT_FBX_CANDIDATES: [&str; 2] = [
    "examples/3d/cat_rigged.fbx",
    "3tone/examples/3d/cat_rigged.fbx",
];
const CAT_ALBEDO_CANDIDATES: [&str; 2] = [
    "examples/3d/cat_rigged_albedo.png",
    "3tone/examples/3d/cat_rigged_albedo.png",
];

// ---------------------------------------------------------------------------
// Small vector helpers
// ---------------------------------------------------------------------------

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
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

fn normalize3(v: [f32; 3]) -> Result<[f32; 3], String> {
    let len = dot3(v, v).sqrt();
    if !len.is_finite() || len <= 1.0e-6 {
        return Err("процедурный меш содержит вырожденную грань".to_owned());
    }
    Ok([v[0] / len, v[1] / len, v[2] / len])
}

fn normalize_render_direction(v: [f32; 3]) -> Result<[f32; 3], String> {
    normalize3(v).map_err(|_| "некорректное направление лунного света".to_owned())
}

fn ga_translation(position: [f32; 3]) -> Result<Motor, String> {
    Motor::translation(position[0], position[1], position[2])
        .map_err(|error| format!("не удалось создать перенос модели: {error}"))
}

fn ga_rotation_y(angle: f32) -> Result<Motor, String> {
    Motor::rotation([0.0, 1.0, 0.0], angle)
        .map_err(|error| format!("не удалось создать поворот модели: {error}"))
}

fn ga_rotation_x(angle: f32) -> Result<Motor, String> {
    Motor::rotation([1.0, 0.0, 0.0], angle)
        .map_err(|error| format!("не удалось создать наклон модели: {error}"))
}

fn ga_rotation_z(angle: f32) -> Result<Motor, String> {
    Motor::rotation([0.0, 0.0, 1.0], angle)
        .map_err(|error| format!("не удалось создать наклон модели: {error}"))
}

fn compose_motor(first: &Motor, second: &Motor, context: &str) -> Result<Motor, String> {
    first
        .compose(second)
        .map_err(|error| format!("{context}: {error}"))
}

fn motor_matrix(motor: &Motor, context: &str) -> Result<Mat4, String> {
    motor
        .to_matrix()
        .map_err(|error| format!("{context}: {error}"))
}

fn translation_matrix(x: f32, y: f32, z: f32, context: &str) -> Result<Mat4, String> {
    let motor = ga_translation([x, y, z])?;
    motor_matrix(&motor, context)
}

#[allow(clippy::large_types_passed_by_value)] // DrawCommand is moved into CommandBuffer without cloning.
fn push_command(commands: &mut CommandBuffer, command: DrawCommand) -> Result<(), String> {
    commands.push(command).map_err(|error| error.to_string())
}

fn index_count(mesh: &MeshAsset) -> Result<u32, String> {
    u32::try_from(mesh.indices.len()).map_err(|_| "число индексов меша превышает u32".to_owned())
}

// ---------------------------------------------------------------------------
// Procedural mesh construction
// ---------------------------------------------------------------------------

struct MeshBuilder {
    vertices: Vec<Vertex3>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
}

impl MeshBuilder {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn push_quad(
        &mut self,
        corners: [[f32; 3]; 4],
        normal: [f32; 3],
        uvs: [[f32; 2]; 4],
    ) -> Result<(), String> {
        let base = u32::try_from(self.vertices.len())
            .map_err(|_| "число вершин меша превышает u32".to_owned())?;
        for (corner, uv) in corners.into_iter().zip(uvs) {
            self.vertices.push(Vertex3::new(corner, uv));
            self.normals.push(normal);
        }
        let indices = [
            base,
            base.wrapping_add(1),
            base.wrapping_add(2),
            base,
            base.wrapping_add(2),
            base.wrapping_add(3),
        ];
        self.indices.extend_from_slice(&indices);
        Ok(())
    }

    fn push_triangle_oriented(
        &mut self,
        a: [f32; 3],
        b: [f32; 3],
        c: [f32; 3],
        inside: [f32; 3],
        uvs: [[f32; 2]; 3],
    ) -> Result<(), String> {
        let mut normal = normalize3(cross3(sub3(b, a), sub3(c, a)))?;
        let centroid = scale3(add3(add3(a, b), c), 1.0 / 3.0);
        let outward = sub3(centroid, inside);
        let mut corners = [a, b, c];
        let mut corner_uvs = uvs;
        if dot3(normal, outward) < 0.0 {
            normal = scale3(normal, -1.0);
            corners.swap(1, 2);
            corner_uvs.swap(1, 2);
        }
        let base = u32::try_from(self.vertices.len())
            .map_err(|_| "число вершин меша превышает u32".to_owned())?;
        for (corner, uv) in corners.into_iter().zip(corner_uvs) {
            self.vertices.push(Vertex3::new(corner, uv));
            self.normals.push(normal);
        }
        let indices = [base, base.wrapping_add(1), base.wrapping_add(2)];
        self.indices.extend_from_slice(&indices);
        Ok(())
    }

    fn push_box(&mut self, center: [f32; 3], size: [f32; 3]) -> Result<(), String> {
        let hx = size[0] * 0.5;
        let hy = size[1] * 0.5;
        let hz = size[2] * 0.5;
        let c = center;
        let p = |x: f32, y: f32, z: f32| -> [f32; 3] { add3(c, [x, y, z]) };
        let uv = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        self.push_quad(
            [
                p(hx, -hy, -hz),
                p(hx, hy, -hz),
                p(hx, hy, hz),
                p(hx, -hy, hz),
            ],
            [1.0, 0.0, 0.0],
            uv,
        )?;
        self.push_quad(
            [
                p(-hx, -hy, hz),
                p(-hx, hy, hz),
                p(-hx, hy, -hz),
                p(-hx, -hy, -hz),
            ],
            [-1.0, 0.0, 0.0],
            uv,
        )?;
        self.push_quad(
            [
                p(-hx, hy, -hz),
                p(-hx, hy, hz),
                p(hx, hy, hz),
                p(hx, hy, -hz),
            ],
            [0.0, 1.0, 0.0],
            uv,
        )?;
        self.push_quad(
            [
                p(-hx, -hy, hz),
                p(-hx, -hy, -hz),
                p(hx, -hy, -hz),
                p(hx, -hy, hz),
            ],
            [0.0, -1.0, 0.0],
            uv,
        )?;
        self.push_quad(
            [
                p(-hx, -hy, hz),
                p(hx, -hy, hz),
                p(hx, hy, hz),
                p(-hx, hy, hz),
            ],
            [0.0, 0.0, 1.0],
            uv,
        )?;
        self.push_quad(
            [
                p(hx, -hy, -hz),
                p(-hx, -hy, -hz),
                p(-hx, hy, -hz),
                p(hx, hy, -hz),
            ],
            [0.0, 0.0, -1.0],
            uv,
        )?;
        Ok(())
    }

    fn push_cylinder(
        &mut self,
        radius: f32,
        y0: f32,
        y1: f32,
        segments: usize,
    ) -> Result<(), String> {
        if segments < 3 {
            return Err("цилиндр требует минимум трёх сегментов".to_owned());
        }
        let step = std::f32::consts::TAU / segments as f32;
        for i in 0..segments {
            let a0 = i as f32 * step;
            let a1 = (i + 1) as f32 * step;
            let mid = (a0 + a1) * 0.5;
            let p0 = [a0.cos() * radius, 0.0, a0.sin() * radius];
            let p1 = [a1.cos() * radius, 0.0, a1.sin() * radius];
            let corners = [
                [p0[0], y0, p0[2]],
                [p0[0], y1, p0[2]],
                [p1[0], y1, p1[2]],
                [p1[0], y0, p1[2]],
            ];
            let normal = [mid.cos(), 0.0, mid.sin()];
            let u0 = i as f32 / segments as f32;
            let u1 = (i + 1) as f32 / segments as f32;
            self.push_quad(
                corners,
                normal,
                [[u0, 1.0], [u0, 0.0], [u1, 0.0], [u1, 1.0]],
            )?;
        }
        Ok(())
    }

    fn finish(self) -> Result<MeshAsset, String> {
        let mesh = MeshAsset::new(self.vertices, self.indices)
            .map_err(|error| format!("некорректный процедурный меш: {error}"))?;
        mesh.with_normals(self.normals)
            .map_err(|error| format!("некорректные нормали меша: {error}"))
    }
}

fn tile_mesh() -> Result<MeshAsset, String> {
    let mut builder = MeshBuilder::new();
    builder.push_quad(
        [
            [-0.5, 0.0, -0.5],
            [-0.5, 0.0, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.0, -0.5],
        ],
        [0.0, 1.0, 0.0],
        [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
    )?;
    builder.finish()
}

fn box_mesh(center: [f32; 3], size: [f32; 3]) -> Result<MeshAsset, String> {
    let mut builder = MeshBuilder::new();
    builder.push_box(center, size)?;
    builder.finish()
}

fn layered_box_mesh(parts: &[([f32; 3], [f32; 3])]) -> Result<MeshAsset, String> {
    let mut builder = MeshBuilder::new();
    for (center, size) in parts {
        builder.push_box(*center, *size)?;
    }
    builder.finish()
}

fn cylinder_mesh(radius: f32, y0: f32, y1: f32, segments: usize) -> Result<MeshAsset, String> {
    let mut builder = MeshBuilder::new();
    builder.push_cylinder(radius, y0, y1, segments)?;
    builder.finish()
}

fn cone_mesh(radius: f32, y_base: f32, height: f32, segments: usize) -> Result<MeshAsset, String> {
    if segments < 3 {
        return Err("конус требует минимум трёх сегментов".to_owned());
    }
    let mut builder = MeshBuilder::new();
    let step = std::f32::consts::TAU / segments as f32;
    let apex = [0.0, y_base + height, 0.0];
    let inside = [0.0, y_base + height * 0.25, 0.0];
    for i in 0..segments {
        let a0 = i as f32 * step;
        let a1 = (i + 1) as f32 * step;
        let p0 = [a0.cos() * radius, y_base, a0.sin() * radius];
        let p1 = [a1.cos() * radius, y_base, a1.sin() * radius];
        let u0 = i as f32 / segments as f32;
        let u1 = (i + 1) as f32 / segments as f32;
        builder.push_triangle_oriented(p0, apex, p1, inside, [[u0, 1.0], [0.5, 0.0], [u1, 1.0]])?;
    }
    builder.finish()
}

fn octahedron_mesh(rx: f32, ry: f32, rz: f32) -> Result<MeshAsset, String> {
    let mut builder = MeshBuilder::new();
    let inside = [0.0, 0.0, 0.0];
    let top = [0.0, ry, 0.0];
    let bottom = [0.0, -ry, 0.0];
    let east = [rx, 0.0, 0.0];
    let west = [-rx, 0.0, 0.0];
    let south = [0.0, 0.0, rz];
    let north = [0.0, 0.0, -rz];
    let triangles = [
        [top, south, east],
        [top, east, north],
        [top, north, west],
        [top, west, south],
        [bottom, east, south],
        [bottom, north, east],
        [bottom, west, north],
        [bottom, south, west],
    ];
    for (index, tri) in triangles.iter().enumerate() {
        let shade = if index < 4 { 0.85 } else { 0.55 };
        builder.push_triangle_oriented(
            tri[0],
            tri[1],
            tri[2],
            inside,
            [[0.5, 0.0], [1.0, shade], [0.0, shade]],
        )?;
    }
    builder.finish()
}

fn ndc_quad_mesh(z: f32) -> Result<MeshAsset, String> {
    let mut builder = MeshBuilder::new();
    builder.push_quad(
        [
            [-1.0, -1.0, z],
            [1.0, -1.0, z],
            [1.0, 1.0, z],
            [-1.0, 1.0, z],
        ],
        [0.0, 0.0, 1.0],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
    )?;
    builder.finish()
}

fn push_humanoid_part(
    builder: &mut MeshBuilder,
    weights: &mut Vec<SkinWeights>,
    center: [f32; 3],
    size: [f32; 3],
    joint: u16,
) -> Result<(), String> {
    builder.push_box(center, size)?;
    while weights.len() < builder.vertices.len() {
        weights.push(SkinWeights::rigid(joint));
    }
    Ok(())
}

/// Build the skinned humanoid mesh (six rigid boxes bound to seven joints).
fn humanoid_mesh() -> Result<(MeshAsset, Vec<SkinWeights>), String> {
    let mut builder = MeshBuilder::new();
    let mut weights: Vec<SkinWeights> = Vec::new();

    // Joint order: 0 root, 1 torso, 2 head, 3 arm_l, 4 arm_r, 5 leg_l, 6 leg_r.
    push_humanoid_part(
        &mut builder,
        &mut weights,
        [0.0, 0.85, 0.0],
        [0.42, 0.56, 0.26],
        1,
    )?;
    push_humanoid_part(
        &mut builder,
        &mut weights,
        [0.0, 1.32, 0.0],
        [0.30, 0.30, 0.28],
        2,
    )?;
    push_humanoid_part(
        &mut builder,
        &mut weights,
        [0.275, 0.82, 0.0],
        [0.13, 0.46, 0.15],
        3,
    )?;
    push_humanoid_part(
        &mut builder,
        &mut weights,
        [-0.275, 0.82, 0.0],
        [0.13, 0.46, 0.15],
        4,
    )?;
    push_humanoid_part(
        &mut builder,
        &mut weights,
        [0.13, 0.275, 0.0],
        [0.16, 0.55, 0.18],
        5,
    )?;
    push_humanoid_part(
        &mut builder,
        &mut weights,
        [-0.13, 0.275, 0.0],
        [0.16, 0.55, 0.18],
        6,
    )?;

    let mesh = builder.finish()?;
    if weights.len() != mesh.vertices.len() {
        return Err("число весов скиннинга не совпадает с числом вершин".to_owned());
    }
    Ok((mesh, weights))
}

fn humanoid_skeleton() -> Result<SkeletonAsset, String> {
    let identity_joint =
        |name: &str, parent: Option<u16>, local: [f32; 3]| -> Result<RestJoint, String> {
            Ok(RestJoint {
                name: name.to_owned(),
                parent,
                rest_local: ga_translation(local)?,
                deform: true,
                socket: false,
                limits: JointLimits::default(),
            })
        };
    let rest = vec![
        identity_joint("root", None, [0.0, 0.0, 0.0])?,
        identity_joint("torso", Some(0), [0.0, 0.55, 0.0])?,
        identity_joint("head", Some(1), [0.0, 0.62, 0.0])?,
        identity_joint("arm_l", Some(1), [0.275, 0.5, 0.0])?,
        identity_joint("arm_r", Some(1), [-0.275, 0.5, 0.0])?,
        identity_joint("leg_l", Some(0), [0.13, 0.55, 0.0])?,
        identity_joint("leg_r", Some(0), [-0.13, 0.55, 0.0])?,
    ];
    SkeletonAsset::from_rest_pose(rest)
        .map_err(|error| format!("не удалось построить скелет персонажа: {error}"))
}

// ---------------------------------------------------------------------------
// Procedural textures
// ---------------------------------------------------------------------------

fn channel_u8(value: i32) -> u8 {
    u8::try_from(value.clamp(0, 255)).unwrap_or(0)
}

fn rgba_channels(r: i32, g: i32, b: i32) -> [u8; 4] {
    [channel_u8(r), channel_u8(g), channel_u8(b), 255]
}

fn hash_u8(x: usize, y: usize, seed: u32) -> u8 {
    let mut h = (x as u32).wrapping_mul(374_761_393)
        ^ (y as u32).wrapping_mul(668_265_263)
        ^ seed.wrapping_mul(1_274_126_177);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0xFF) as u8
}

fn make_texture(
    width: usize,
    height: usize,
    sample: impl Fn(usize, usize) -> [u8; 4],
) -> Result<TextureAsset, String> {
    let mut rgba8 = Vec::with_capacity(width.saturating_mul(height).saturating_mul(4));
    for y in 0..height {
        for x in 0..width {
            rgba8.extend_from_slice(&sample(x, y));
        }
    }
    let width_u32 = u32::try_from(width).map_err(|_| "ширина текстуры превышает u32".to_owned())?;
    let height_u32 =
        u32::try_from(height).map_err(|_| "высота текстуры превышает u32".to_owned())?;
    TextureAsset::new(width_u32, height_u32, rgba8)
        .map_err(|error| format!("некорректная процедурная текстура: {error}"))
}

fn make_grass_texture() -> Result<TextureAsset, String> {
    make_texture(64, 64, |x, y| {
        let n = i32::from(hash_u8(x, y, 1));
        let m = i32::from(hash_u8(x / 2 + 7, y / 2 + 3, 2));
        let blade = i32::from((x * 13 + y * 7) % 29 == 0) * 18;
        rgba_channels(
            34 + n / 7 + blade / 2,
            88 + n / 4 + m / 8 + blade,
            48 + n / 8 + blade / 3,
        )
    })
}

fn make_stone_texture() -> Result<TextureAsset, String> {
    make_texture(64, 64, |x, y| {
        let n = i32::from(hash_u8(x, y, 3)) - 128;
        let row = y / 16;
        let seam_x = (x + if row % 2 == 0 { 0 } else { 16 }) % 32;
        let mortar = x % 32 == 0 || y % 16 == 0 || seam_x == 0;
        let v = if mortar {
            -34
        } else {
            n / 10 + if (row + x / 32) % 2 == 0 { 8 } else { 0 }
        };
        rgba_channels(104 + v, 110 + v, 126 + v)
    })
}

fn make_water_texture() -> Result<TextureAsset, String> {
    make_texture(64, 64, |x, y| {
        let fx = x as f32 * 0.24;
        let fy = y as f32 * 0.31;
        let wave = (fx + fy * 0.5).sin() * 0.5 + (fy * 1.7 - fx * 0.4).sin() * 0.3;
        let n = i32::from(hash_u8(x / 2, y / 2, 5)) / 24;
        let hi = (wave * 22.0) as i32;
        rgba_channels(18 + hi / 2, 68 + hi + n, 108 + hi + n * 2)
    })
}

fn make_wall_texture() -> Result<TextureAsset, String> {
    make_texture(64, 64, |x, y| {
        let n = i32::from(hash_u8(x, y, 7)) - 128;
        let row = y / 16;
        let shifted_x = (x + if row % 2 == 0 { 0 } else { 16 }) % 32;
        let mortar = shifted_x == 0 || y % 16 == 0;
        let v = if mortar { -38 } else { n / 12 };
        rgba_channels(96 + v, 100 + v, 118 + v)
    })
}

fn make_wood_texture() -> Result<TextureAsset, String> {
    make_texture(64, 64, |x, y| {
        let grain = i32::from(hash_u8(x / 2, y * 3, 9)) - 128;
        let plank = x % 16 == 0;
        let v = if plank { -44 } else { grain / 9 };
        rgba_channels(116 + v, 78 + v, 44 + v / 2)
    })
}

fn make_bark_texture() -> Result<TextureAsset, String> {
    make_texture(64, 64, |x, y| {
        let streak = i32::from(hash_u8(x / 3, y / 2, 11)) - 128;
        let groove = x % 7 == 0;
        let v = if groove { -24 } else { streak / 10 };
        rgba_channels(74 + v, 52 + v, 32 + v / 2)
    })
}

fn make_leaf_texture() -> Result<TextureAsset, String> {
    make_texture(64, 64, |x, y| {
        let n = i32::from(hash_u8(x / 2, y / 2, 13)) - 128;
        let spot = i32::from(hash_u8(x / 4 + 9, y / 4 + 5, 15)) / 14;
        rgba_channels(28 + n / 8 + spot, 74 + n / 5 + spot, 48 + n / 10)
    })
}

fn make_cloth_texture() -> Result<TextureAsset, String> {
    make_texture(32, 32, |x, y| {
        let n = i32::from(hash_u8(x, y, 17)) - 128;
        let weave = if (x + y) % 2 == 0 { 10 } else { -10 };
        let v = 172 + n / 12 + weave;
        rgba_channels(v, v, v)
    })
}

fn make_crystal_texture() -> Result<TextureAsset, String> {
    make_texture(32, 32, |x, y| {
        let facet = ((x / 4 + y / 4) % 3) as i32 * 16;
        let sparkle = i32::from(hash_u8(x, y, 19)) / 16;
        rgba_channels(128 + facet + sparkle, 208 + facet / 2, 248)
    })
}

fn make_glow_texture() -> Result<TextureAsset, String> {
    make_texture(32, 32, |x, y| {
        let dx = (x as f32 + 0.5 - 16.0) / 16.0;
        let dy = (y as f32 + 0.5 - 16.0) / 16.0;
        let r2 = dx * dx + dy * dy;
        let alpha = if r2 < 1.0 { (1.0 - r2).powi(2) } else { 0.0 };
        [255, 255, 255, channel_u8((alpha * 255.0) as i32)]
    })
}

fn flip_texture_vertical(texture: &TextureAsset, context: &str) -> Result<TextureAsset, String> {
    let width = texture.width as usize;
    let height = texture.height as usize;
    let row_bytes = width
        .checked_mul(4)
        .ok_or_else(|| format!("{context}: переполнение ширины текстуры"))?;
    let expected = row_bytes
        .checked_mul(height)
        .ok_or_else(|| format!("{context}: переполнение размера текстуры"))?;
    if texture.rgba8.len() != expected {
        return Err(format!("{context}: некорректный размер пикселей текстуры"));
    }
    let mut flipped = vec![0_u8; expected];
    for y in 0..height {
        let source_start = y * row_bytes;
        let target_start = (height - 1 - y) * row_bytes;
        flipped[target_start..target_start + row_bytes]
            .copy_from_slice(&texture.rgba8[source_start..source_start + row_bytes]);
    }
    TextureAsset::new(texture.width, texture.height, flipped)
        .map_err(|error| format!("{context}: {error}"))
}

// ---------------------------------------------------------------------------
// Optional exported cat rig (`examples/3d/cat_rigged.fbx`, untracked asset)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct CatHandles {
    mesh: ResourceHandle,
    texture: ResourceHandle,
    material: ResourceHandle,
    palette: ResourceHandle,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CatTakeKind {
    Idle,
    Walk,
}

struct CatJointTrack {
    joint_index: usize,
    translation: FbxAnimationChannel,
    rotation: FbxAnimationChannel,
    rotation_order: FbxRotationOrder,
}

struct CatTake {
    name: String,
    start_seconds: f64,
    duration_seconds: f64,
    tracks: Vec<CatJointTrack>,
}

struct CatTakes {
    idle: CatTake,
    walk: CatTake,
}

struct CatAsset {
    mesh: MeshAsset,
    weights: Vec<SkinWeights>,
    skeleton: SkeletonAsset,
    mesh_bind_motor: Motor,
    albedo: TextureAsset,
    handles: CatHandles,
    takes: Option<CatTakes>,
}

fn find_cat_asset_paths() -> Option<(PathBuf, PathBuf)> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    for (fbx_relative, albedo_relative) in CAT_FBX_CANDIDATES.iter().zip(CAT_ALBEDO_CANDIDATES) {
        let fbx = manifest.join(fbx_relative);
        let albedo = manifest.join(albedo_relative);
        if fbx.is_file() && albedo.is_file() {
            return Some((fbx, albedo));
        }
    }
    None
}

fn find_cat_stack(
    animation: &threetone::fbx::FbxAnimation,
    kind: CatTakeKind,
) -> Option<&FbxAnimationStack> {
    let needle = match kind {
        CatTakeKind::Idle => "idle",
        CatTakeKind::Walk => "walk",
    };
    animation.stacks.iter().find(|stack| {
        let label = stack
            .name
            .rsplit('|')
            .next()
            .unwrap_or(stack.name.as_str())
            .trim()
            .to_ascii_lowercase();
        label.contains(needle)
    })
}

fn build_cat_take(
    stack: &FbxAnimationStack,
    hierarchy: &FbxHierarchy,
    skeleton: &SkeletonAsset,
) -> Result<CatTake, String> {
    if !stack.duration_seconds.is_finite() || stack.duration_seconds <= 0.0 {
        return Err(format!(
            "take «{}» имеет некорректную длительность {}",
            stack.name, stack.duration_seconds
        ));
    }
    if !stack.local_start_seconds.is_finite() {
        return Err(format!("take «{}» имеет некорректное начало", stack.name));
    }

    let mut model_to_joint: BTreeMap<i64, usize> = BTreeMap::new();
    let mut rotation_orders: Vec<FbxRotationOrder> = vec![FbxRotationOrder::Xyz; skeleton.len()];
    for model in &hierarchy.models {
        if let Some(joint_index) = skeleton.find_joint(&model.name) {
            let index = usize::from(joint_index);
            model_to_joint.insert(model.id, index);
            if let Some(slot) = rotation_orders.get_mut(index) {
                *slot = model.transform.rotation_order;
            }
        }
    }

    let mut translations: Vec<Option<FbxAnimationChannel>> = std::iter::repeat_with(|| None)
        .take(skeleton.len())
        .collect();
    let mut rotations: Vec<Option<FbxAnimationChannel>> = std::iter::repeat_with(|| None)
        .take(skeleton.len())
        .collect();
    for layer in &stack.layers {
        for channel in &layer.channels {
            let Some(&joint_index) = model_to_joint.get(&channel.target_model_id) else {
                continue;
            };
            match channel.property {
                FbxAnimationProperty::Translation => {
                    if translations[joint_index].is_some() {
                        return Err(format!(
                            "take «{}» содержит дублирующийся Translation-канал",
                            stack.name
                        ));
                    }
                    translations[joint_index] = Some(channel.clone());
                }
                FbxAnimationProperty::Rotation => {
                    if rotations[joint_index].is_some() {
                        return Err(format!(
                            "take «{}» содержит дублирующийся Rotation-канал",
                            stack.name
                        ));
                    }
                    rotations[joint_index] = Some(channel.clone());
                }
                FbxAnimationProperty::Scaling => {}
            }
        }
    }

    let start_ticks =
        (stack.local_start_seconds * FBX_KTIME_TICKS_PER_SECOND as f64).round() as i64;
    let mut tracks = Vec::with_capacity(skeleton.len());
    for joint_index in 0..skeleton.len() {
        let translation = translations[joint_index].take().ok_or_else(|| {
            format!(
                "take «{}» не содержит Translation для сустава {joint_index}",
                stack.name
            )
        })?;
        let rotation = rotations[joint_index].take().ok_or_else(|| {
            format!(
                "take «{}» не содержит Rotation для сустава {joint_index}",
                stack.name
            )
        })?;
        // Validate one sample up front so a bad take falls back to procedural
        // animation at load time instead of failing a rendered frame.
        let values = translation
            .sample_values_at(start_ticks)
            .map_err(|error| format!("take «{}»: Translation: {error}", stack.name))?;
        if values.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "take «{}» содержит неконечную Translation-позицию",
                stack.name
            ));
        }
        let rotation_order = rotation_orders[joint_index];
        let sampled_rotation = rotation
            .sample_euler_motor_at(start_ticks, rotation_order)
            .map_err(|error| format!("take «{}»: Rotation: {error}", stack.name))?
            .ok_or_else(|| format!("take «{}» не вернул Rotation-мотор", stack.name))?;
        if !sampled_rotation.multivector().is_finite() {
            return Err(format!(
                "take «{}» содержит неконечную Rotation-позу",
                stack.name
            ));
        }
        tracks.push(CatJointTrack {
            joint_index,
            translation,
            rotation,
            rotation_order,
        });
    }
    Ok(CatTake {
        name: stack.name.clone(),
        start_seconds: stack.local_start_seconds,
        duration_seconds: stack.duration_seconds,
        tracks,
    })
}

fn load_cat_takes(data: &[u8], skeleton: &SkeletonAsset) -> Result<CatTakes, String> {
    let animation =
        parse_fbx_animation(data).map_err(|error| format!("разбор анимаций FBX: {error}"))?;
    let hierarchy = parse_fbx_hierarchy(data).map_err(|error| format!("иерархия FBX: {error}"))?;
    let idle_stack = find_cat_stack(&animation, CatTakeKind::Idle)
        .ok_or_else(|| "в FBX нет take Idle".to_owned())?;
    let walk_stack = find_cat_stack(&animation, CatTakeKind::Walk)
        .ok_or_else(|| "в FBX нет take Walk".to_owned())?;
    let idle = build_cat_take(idle_stack, &hierarchy, skeleton)?;
    let walk = build_cat_take(walk_stack, &hierarchy, skeleton)?;
    Ok(CatTakes { idle, walk })
}

/// Load the exported cat rig when both untracked assets are present.
///
/// A clean checkout/CI without `examples/3d/cat_rigged.fbx` or its albedo gets
/// `Ok(None)` and keeps the procedural humanoid hero. When the FBX takes
/// `Idle`/`Walk` are missing or invalid the cat still loads and falls back to
/// the procedural bone animation.
fn load_cat_asset(arena: &mut ResourceArena<()>) -> Result<Option<CatAsset>, String> {
    let Some((fbx_path, albedo_path)) = find_cat_asset_paths() else {
        eprintln!("iso_rpg: ассеты кота не найдены; используется процедурный гуманоид");
        return Ok(None);
    };
    eprintln!("iso_rpg: загрузка рига кота из {}", fbx_path.display());
    let data = fs::read(&fbx_path)
        .map_err(|error| format!("не удалось прочитать {}: {error}", fbx_path.display()))?;
    let rig = parse_fbx_rig(&data, MeshImportOptions::identity()).map_err(|error| {
        format!(
            "не удалось разобрать риг кота {}: {error}",
            fbx_path.display()
        )
    })?;
    if rig.mesh.normals().is_none() {
        return Err("риг кота не содержит нормалей, необходимых для lit-скиннинга".to_owned());
    }
    let albedo = load_image(&albedo_path).map_err(|error| {
        format!(
            "не удалось загрузить альбедо кота {}: {error}",
            albedo_path.display()
        )
    })?;
    // Blender/FBX UV origin is bottom-left; the PNG stores rows top-down and
    // the GL upload maps row 0 to the bottom, so flip rows to align the base
    // color atlas with the mesh UVs under `MeshImportOptions::identity()`.
    let albedo = flip_texture_vertical(&albedo, "альбедо кота")?;
    let takes = match load_cat_takes(&data, &rig.skeleton) {
        Ok(takes) => {
            eprintln!(
                "iso_rpg: FBX-анимации кота загружены: «{}» ({:.2} с), «{}» ({:.2} с)",
                takes.idle.name,
                takes.idle.duration_seconds,
                takes.walk.name,
                takes.walk.duration_seconds
            );
            Some(takes)
        }
        Err(error) => {
            eprintln!(
                "iso_rpg: FBX-анимации кота недоступны ({error}); используется процедурная анимация"
            );
            None
        }
    };
    let handles = CatHandles {
        mesh: insert_handle(arena)?,
        texture: insert_handle(arena)?,
        material: insert_handle(arena)?,
        palette: insert_handle(arena)?,
    };
    eprintln!(
        "iso_rpg: риг кота загружен: костей {}, вершин {}, индексов {}, альбедо {}×{}",
        rig.skeleton.len(),
        rig.mesh.vertices.len(),
        rig.mesh.indices.len(),
        albedo.width,
        albedo.height
    );
    Ok(Some(CatAsset {
        mesh: rig.mesh,
        weights: rig.weights,
        skeleton: rig.skeleton,
        mesh_bind_motor: rig.mesh_bind_motor,
        albedo,
        handles,
        takes,
    }))
}

// ---------------------------------------------------------------------------
// Scene content, handles and materials
// ---------------------------------------------------------------------------

struct SceneContent {
    grass_texture: TextureAsset,
    stone_texture: TextureAsset,
    water_texture: TextureAsset,
    wall_texture: TextureAsset,
    wood_texture: TextureAsset,
    bark_texture: TextureAsset,
    leaf_texture: TextureAsset,
    cloth_texture: TextureAsset,
    crystal_texture: TextureAsset,
    glow_texture: TextureAsset,
    fallback_placeholder: TextureAsset,
    tile_mesh: MeshAsset,
    wall_mesh: MeshAsset,
    tree_trunk_mesh: MeshAsset,
    tree_canopy_mesh: MeshAsset,
    lantern_post_mesh: MeshAsset,
    lantern_head_mesh: MeshAsset,
    door_post_mesh: MeshAsset,
    door_leaf_mesh: MeshAsset,
    pedestal_mesh: MeshAsset,
    menu_stage_mesh: MeshAsset,
    crystal_mesh: MeshAsset,
    mushroom_stem_mesh: MeshAsset,
    mushroom_cap_mesh: MeshAsset,
    humanoid_mesh: MeshAsset,
    humanoid_weights: Vec<SkinWeights>,
    overlay_mesh: MeshAsset,
    skeleton: SkeletonAsset,
}

impl SceneContent {
    fn build() -> Result<Self, String> {
        let (humanoid_mesh, humanoid_weights) = humanoid_mesh()?;
        let skeleton = humanoid_skeleton()?;
        Ok(Self {
            grass_texture: make_grass_texture()?,
            stone_texture: make_stone_texture()?,
            water_texture: make_water_texture()?,
            wall_texture: make_wall_texture()?,
            wood_texture: make_wood_texture()?,
            bark_texture: make_bark_texture()?,
            leaf_texture: make_leaf_texture()?,
            cloth_texture: make_cloth_texture()?,
            crystal_texture: make_crystal_texture()?,
            glow_texture: make_glow_texture()?,
            fallback_placeholder: TextureAsset::new(1, 1, vec![6, 10, 20, 255])
                .map_err(|error| error.to_string())?,
            tile_mesh: tile_mesh()?,
            wall_mesh: box_mesh([0.0, 0.425, 0.0], [0.96, 0.85, 0.96])?,
            tree_trunk_mesh: cylinder_mesh(0.11, 0.0, 1.15, 7)?,
            tree_canopy_mesh: cone_mesh(0.58, 0.85, 1.25, 8)?,
            lantern_post_mesh: box_mesh([0.0, 0.62, 0.0], [0.10, 1.24, 0.10])?,
            lantern_head_mesh: box_mesh([0.0, 1.36, 0.0], [0.24, 0.26, 0.24])?,
            door_post_mesh: box_mesh([0.0, 0.54, 0.0], [0.16, 1.08, 0.16])?,
            // Local origin is the hinge at z = 0; the leaf extends along +Z.
            door_leaf_mesh: box_mesh([0.0, 0.0, 0.42], [0.12, 0.84, 0.76])?,
            pedestal_mesh: layered_box_mesh(&[
                ([0.0, 0.13, 0.0], [0.76, 0.26, 0.76]),
                ([0.0, 0.32, 0.0], [0.54, 0.12, 0.54]),
            ])?,
            menu_stage_mesh: layered_box_mesh(&[
                ([0.0, 0.06, 0.0], [2.1, 0.12, 1.7]),
                ([0.0, 0.19, 0.0], [1.7, 0.14, 1.3]),
            ])?,
            crystal_mesh: octahedron_mesh(0.17, 0.38, 0.17)?,
            mushroom_stem_mesh: cylinder_mesh(0.035, 0.0, 0.18, 5)?,
            mushroom_cap_mesh: cone_mesh(0.13, 0.16, 0.12, 6)?,
            humanoid_mesh,
            humanoid_weights,
            overlay_mesh: ndc_quad_mesh(-1.0)?,
            skeleton,
        })
    }
}

#[derive(Clone, Copy)]
struct SceneHandles {
    grass_texture: ResourceHandle,
    stone_texture: ResourceHandle,
    water_texture: ResourceHandle,
    wall_texture: ResourceHandle,
    wood_texture: ResourceHandle,
    bark_texture: ResourceHandle,
    leaf_texture: ResourceHandle,
    cloth_texture: ResourceHandle,
    crystal_texture: ResourceHandle,
    glow_texture: ResourceHandle,
    fallback_texture: ResourceHandle,
    tile_mesh: ResourceHandle,
    wall_mesh: ResourceHandle,
    tree_trunk_mesh: ResourceHandle,
    tree_canopy_mesh: ResourceHandle,
    lantern_post_mesh: ResourceHandle,
    lantern_head_mesh: ResourceHandle,
    door_post_mesh: ResourceHandle,
    door_leaf_mesh: ResourceHandle,
    pedestal_mesh: ResourceHandle,
    menu_stage_mesh: ResourceHandle,
    crystal_mesh: ResourceHandle,
    mushroom_stem_mesh: ResourceHandle,
    mushroom_cap_mesh: ResourceHandle,
    humanoid_mesh: ResourceHandle,
    overlay_mesh: ResourceHandle,
    grass_material: ResourceHandle,
    stone_material: ResourceHandle,
    water_material: ResourceHandle,
    wall_material: ResourceHandle,
    wood_material: ResourceHandle,
    bark_material: ResourceHandle,
    leaf_material: ResourceHandle,
    lantern_material: ResourceHandle,
    crystal_material: ResourceHandle,
    mushroom_stem_material: ResourceHandle,
    mushroom_cap_material: ResourceHandle,
    hero_material: ResourceHandle,
    elder_material: ResourceHandle,
    herbalist_material: ResourceHandle,
    particle_material: ResourceHandle,
    fallback_material: ResourceHandle,
    hero_palette: ResourceHandle,
    elder_palette: ResourceHandle,
    herbalist_palette: ResourceHandle,
    particle_batch: ResourceHandle,
}

struct SceneMaterials {
    grass: Material,
    stone: Material,
    water: Material,
    wall: Material,
    wood: Material,
    bark: Material,
    leaf: Material,
    lantern: Material,
    crystal: Material,
    mushroom_stem: Material,
    mushroom_cap: Material,
    hero: Material,
    elder: Material,
    herbalist: Material,
    particle: Material,
    fallback: Material,
}

fn textured_material(albedo: [f32; 4], texture: ResourceHandle) -> Result<Material, String> {
    Material::with_texture(albedo, texture)
}

impl SceneMaterials {
    fn build(handles: &SceneHandles) -> Result<Self, String> {
        Ok(Self {
            grass: textured_material([1.0, 1.0, 1.0, 1.0], handles.grass_texture)?,
            stone: textured_material([1.0, 1.0, 1.0, 1.0], handles.stone_texture)?,
            water: textured_material([0.82, 0.96, 1.0, 1.0], handles.water_texture)?,
            wall: textured_material([1.0, 1.0, 1.0, 1.0], handles.wall_texture)?,
            wood: textured_material([1.0, 1.0, 1.0, 1.0], handles.wood_texture)?,
            bark: textured_material([1.0, 1.0, 1.0, 1.0], handles.bark_texture)?,
            leaf: textured_material([1.0, 1.0, 1.0, 1.0], handles.leaf_texture)?,
            lantern: Material::new([2.2, 1.55, 0.45, 1.0])?,
            crystal: textured_material([1.35, 1.85, 2.35, 1.0], handles.crystal_texture)?,
            mushroom_stem: textured_material([0.9, 0.88, 0.8, 1.0], handles.cloth_texture)?,
            mushroom_cap: textured_material([0.95, 0.35, 0.35, 1.0], handles.cloth_texture)?,
            hero: textured_material([0.52, 0.78, 1.0, 1.0], handles.cloth_texture)?,
            elder: textured_material([0.9, 0.72, 1.0, 1.0], handles.cloth_texture)?,
            herbalist: textured_material([0.6, 0.92, 0.62, 1.0], handles.cloth_texture)?,
            particle: textured_material([1.0, 1.0, 1.0, 1.0], handles.glow_texture)?,
            fallback: textured_material([1.0, 1.0, 1.0, 1.0], handles.fallback_texture)?,
        })
    }
}

fn insert_handle(arena: &mut ResourceArena<()>) -> Result<ResourceHandle, String> {
    arena.insert(()).map_err(|error| error.to_string())
}

impl SceneHandles {
    fn create(arena: &mut ResourceArena<()>) -> Result<Self, String> {
        Ok(Self {
            grass_texture: insert_handle(arena)?,
            stone_texture: insert_handle(arena)?,
            water_texture: insert_handle(arena)?,
            wall_texture: insert_handle(arena)?,
            wood_texture: insert_handle(arena)?,
            bark_texture: insert_handle(arena)?,
            leaf_texture: insert_handle(arena)?,
            cloth_texture: insert_handle(arena)?,
            crystal_texture: insert_handle(arena)?,
            glow_texture: insert_handle(arena)?,
            fallback_texture: insert_handle(arena)?,
            tile_mesh: insert_handle(arena)?,
            wall_mesh: insert_handle(arena)?,
            tree_trunk_mesh: insert_handle(arena)?,
            tree_canopy_mesh: insert_handle(arena)?,
            lantern_post_mesh: insert_handle(arena)?,
            lantern_head_mesh: insert_handle(arena)?,
            door_post_mesh: insert_handle(arena)?,
            door_leaf_mesh: insert_handle(arena)?,
            pedestal_mesh: insert_handle(arena)?,
            menu_stage_mesh: insert_handle(arena)?,
            crystal_mesh: insert_handle(arena)?,
            mushroom_stem_mesh: insert_handle(arena)?,
            mushroom_cap_mesh: insert_handle(arena)?,
            humanoid_mesh: insert_handle(arena)?,
            overlay_mesh: insert_handle(arena)?,
            grass_material: insert_handle(arena)?,
            stone_material: insert_handle(arena)?,
            water_material: insert_handle(arena)?,
            wall_material: insert_handle(arena)?,
            wood_material: insert_handle(arena)?,
            bark_material: insert_handle(arena)?,
            leaf_material: insert_handle(arena)?,
            lantern_material: insert_handle(arena)?,
            crystal_material: insert_handle(arena)?,
            mushroom_stem_material: insert_handle(arena)?,
            mushroom_cap_material: insert_handle(arena)?,
            hero_material: insert_handle(arena)?,
            elder_material: insert_handle(arena)?,
            herbalist_material: insert_handle(arena)?,
            particle_material: insert_handle(arena)?,
            fallback_material: insert_handle(arena)?,
            hero_palette: insert_handle(arena)?,
            elder_palette: insert_handle(arena)?,
            herbalist_palette: insert_handle(arena)?,
            particle_batch: insert_handle(arena)?,
        })
    }
}

struct SceneResources {
    uploaded: bool,
    content: SceneContent,
    handles: SceneHandles,
    materials: SceneMaterials,
    cat: Option<CatAsset>,
    particle_support: bool,
}

impl SceneResources {
    fn new() -> Result<Self, String> {
        let content = SceneContent::build()?;
        let mut arena = ResourceArena::new();
        let handles = SceneHandles::create(&mut arena)?;
        let materials = SceneMaterials::build(&handles)?;
        let cat = load_cat_asset(&mut arena)?;
        Ok(Self {
            uploaded: false,
            content,
            handles,
            materials,
            cat,
            particle_support: false,
        })
    }

    fn upload(&mut self, renderer: &mut dyn Renderer) -> Result<(), String> {
        if self.uploaded {
            return Ok(());
        }
        let textures = [
            (self.handles.grass_texture, &self.content.grass_texture),
            (self.handles.stone_texture, &self.content.stone_texture),
            (self.handles.water_texture, &self.content.water_texture),
            (self.handles.wall_texture, &self.content.wall_texture),
            (self.handles.wood_texture, &self.content.wood_texture),
            (self.handles.bark_texture, &self.content.bark_texture),
            (self.handles.leaf_texture, &self.content.leaf_texture),
            (self.handles.cloth_texture, &self.content.cloth_texture),
            (self.handles.crystal_texture, &self.content.crystal_texture),
            (self.handles.glow_texture, &self.content.glow_texture),
            (
                self.handles.fallback_texture,
                &self.content.fallback_placeholder,
            ),
        ];
        for (handle, texture) in textures {
            renderer
                .upload_texture(handle, texture)
                .map_err(|error| format!("не удалось загрузить текстуру сцены: {error}"))?;
        }

        let meshes = [
            (self.handles.tile_mesh, &self.content.tile_mesh),
            (self.handles.wall_mesh, &self.content.wall_mesh),
            (self.handles.tree_trunk_mesh, &self.content.tree_trunk_mesh),
            (
                self.handles.tree_canopy_mesh,
                &self.content.tree_canopy_mesh,
            ),
            (
                self.handles.lantern_post_mesh,
                &self.content.lantern_post_mesh,
            ),
            (
                self.handles.lantern_head_mesh,
                &self.content.lantern_head_mesh,
            ),
            (self.handles.door_post_mesh, &self.content.door_post_mesh),
            (self.handles.door_leaf_mesh, &self.content.door_leaf_mesh),
            (self.handles.pedestal_mesh, &self.content.pedestal_mesh),
            (self.handles.menu_stage_mesh, &self.content.menu_stage_mesh),
            (self.handles.crystal_mesh, &self.content.crystal_mesh),
            (
                self.handles.mushroom_stem_mesh,
                &self.content.mushroom_stem_mesh,
            ),
            (
                self.handles.mushroom_cap_mesh,
                &self.content.mushroom_cap_mesh,
            ),
            (self.handles.overlay_mesh, &self.content.overlay_mesh),
        ];
        for (handle, mesh) in meshes {
            renderer
                .upload_mesh(handle, mesh)
                .map_err(|error| format!("не удалось загрузить меш сцены: {error}"))?;
        }

        let materials = [
            (self.handles.grass_material, &self.materials.grass),
            (self.handles.stone_material, &self.materials.stone),
            (self.handles.water_material, &self.materials.water),
            (self.handles.wall_material, &self.materials.wall),
            (self.handles.wood_material, &self.materials.wood),
            (self.handles.bark_material, &self.materials.bark),
            (self.handles.leaf_material, &self.materials.leaf),
            (self.handles.lantern_material, &self.materials.lantern),
            (self.handles.crystal_material, &self.materials.crystal),
            (
                self.handles.mushroom_stem_material,
                &self.materials.mushroom_stem,
            ),
            (
                self.handles.mushroom_cap_material,
                &self.materials.mushroom_cap,
            ),
            (self.handles.hero_material, &self.materials.hero),
            (self.handles.elder_material, &self.materials.elder),
            (self.handles.herbalist_material, &self.materials.herbalist),
            (self.handles.particle_material, &self.materials.particle),
            (self.handles.fallback_material, &self.materials.fallback),
        ];
        for (handle, material) in materials {
            renderer
                .upload_material(handle, material)
                .map_err(|error| format!("не удалось загрузить материал сцены: {error}"))?;
        }

        // Upload the skinned humanoid mesh and initial rest-pose palettes.
        let rest_pose = Pose::new(&self.content.skeleton);
        let mut skin = SkinInstance::new(
            &self.content.skeleton,
            self.content.humanoid_mesh.vertices.len(),
        );
        skin.update_palette(&self.content.skeleton, &rest_pose)
            .map_err(|error| format!("не удалось вычислить палитру скелета: {error}"))?;
        renderer
            .upload_skinned_mesh(
                self.handles.humanoid_mesh,
                &self.content.humanoid_mesh,
                &self.content.humanoid_weights,
            )
            .map_err(|error| format!("не удалось загрузить скиннинг-меш: {error}"))?;
        for palette in [
            self.handles.hero_palette,
            self.handles.elder_palette,
            self.handles.herbalist_palette,
        ] {
            renderer
                .upload_skinned_palette(palette, skin.palette())
                .map_err(|error| format!("не удалось загрузить палитру скиннинга: {error}"))?;
        }

        if let Some(cat) = &self.cat {
            renderer
                .upload_texture(cat.handles.texture, &cat.albedo)
                .map_err(|error| format!("не удалось загрузить текстуру кота: {error}"))?;
            let cat_material = Material::with_texture([1.0, 1.0, 1.0, 1.0], cat.handles.texture)
                .map_err(|error| format!("не удалось создать материал кота: {error}"))?;
            renderer
                .upload_material(cat.handles.material, &cat_material)
                .map_err(|error| format!("не удалось загрузить материал кота: {error}"))?;
            renderer
                .upload_skinned_mesh(cat.handles.mesh, &cat.mesh, &cat.weights)
                .map_err(|error| format!("не удалось загрузить скиннинг-меш кота: {error}"))?;
            let cat_rest = Pose::new(&cat.skeleton);
            let mut cat_skin = SkinInstance::new(&cat.skeleton, 0);
            cat_skin
                .update_palette(&cat.skeleton, &cat_rest)
                .map_err(|error| format!("не удалось вычислить палитру кота: {error}"))?;
            renderer
                .upload_skinned_palette(cat.handles.palette, cat_skin.palette())
                .map_err(|error| format!("не удалось загрузить палитру кота: {error}"))?;
        }

        self.particle_support = match renderer
            .upload_particle_batch(self.handles.particle_batch, PARTICLES_CAPACITY)
        {
            Ok(()) => true,
            Err(error)
                if error.contains("particle")
                    && (error.contains("does not support") || error.contains("unsupported")) =>
            {
                eprintln!(
                    "iso_rpg: рендерер не поддерживает пакетные частицы ({error}); частицы отключены"
                );
                false
            }
            Err(error) => return Err(format!("не удалось загрузить пакет частиц: {error}")),
        };
        self.uploaded = true;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Character rigs and animation
// ---------------------------------------------------------------------------

struct Rig {
    pose: Pose,
    skin: SkinInstance,
}

impl Rig {
    fn new(skeleton: &SkeletonAsset, vertex_count: usize) -> Self {
        Self {
            pose: Pose::new(skeleton),
            skin: SkinInstance::new(skeleton, vertex_count),
        }
    }
}

/// Apply deterministic idle/walk procedural animation and refresh the palette.
fn animate_rig(
    skeleton: &SkeletonAsset,
    rig: &mut Rig,
    time: f32,
    phase_offset: f32,
    moving: bool,
) -> Result<(), String> {
    let t = time + phase_offset;
    let stride = if moving { (t * 8.5).sin() } else { 0.0 };
    let bob = if moving {
        (t * 17.0).sin().abs() * 0.045
    } else {
        (t * 1.8).sin() * 0.014
    };
    for index in 0..skeleton.len() {
        let joint = skeleton
            .joint(index)
            .ok_or_else(|| "индекс сустава вне скелета".to_owned())?;
        let rest = joint.rest_local;
        let anim = match joint.name.as_str() {
            "root" => ga_translation([0.0, bob, 0.0])?,
            "torso" => {
                let lean = if moving {
                    0.09
                } else {
                    0.022 * (t * 1.8 + phase_offset).sin()
                };
                let sway = if moving { 0.05 * stride } else { 0.0 };
                let lean_motor = ga_rotation_x(lean)?;
                let sway_motor = ga_rotation_z(sway)?;
                compose_motor(&lean_motor, &sway_motor, "наклон корпуса")?
            }
            "head" => {
                let nod = 0.045 * (t * 1.3 + phase_offset).sin();
                let turn = 0.2 * (t * 0.7 + phase_offset).sin();
                let nod_motor = ga_rotation_x(nod)?;
                let turn_motor = ga_rotation_y(turn)?;
                compose_motor(&nod_motor, &turn_motor, "поворот головы")?
            }
            "arm_l" => {
                let swing = if moving {
                    0.68 * stride
                } else {
                    0.06 * (t * 1.8 + phase_offset).sin()
                };
                ga_rotation_x(swing)?
            }
            "arm_r" => {
                let swing = if moving {
                    -0.68 * stride
                } else {
                    -0.06 * (t * 1.8 + phase_offset).sin()
                };
                ga_rotation_x(swing)?
            }
            "leg_l" => {
                if moving {
                    ga_rotation_x(-0.56 * stride)?
                } else {
                    Motor::identity()
                }
            }
            "leg_r" => {
                if moving {
                    ga_rotation_x(0.56 * stride)?
                } else {
                    Motor::identity()
                }
            }
            _ => Motor::identity(),
        };
        let local = compose_motor(&rest, &anim, "локальная поза сустава")?;
        rig.pose
            .set_local(index, local)
            .map_err(|error| format!("не удалось задать позу сустава: {error}"))?;
    }
    rig.pose
        .update_world(skeleton)
        .map_err(|error| format!("не удалось обновить мировые позы: {error}"))?;
    rig.skin
        .update_palette(skeleton, &rig.pose)
        .map_err(|error| format!("не удалось обновить палитру скиннинга: {error}"))?;
    Ok(())
}

fn motor_rotation(axis: [f32; 3], angle: f32, context: &str) -> Result<Motor, String> {
    Motor::rotation(axis, angle).map_err(|error| format!("{context}: {error}"))
}

fn mesh_axis_for_world_axis(
    mesh_bind_motor: &Motor,
    world_axis: [f32; 3],
) -> Result<[f32; 3], String> {
    let inverse = mesh_bind_motor
        .inverse()
        .map_err(|error| format!("обратный bind-мотор кота: {error}"))?;
    inverse
        .transform_direction(world_axis)
        .map_err(|error| format!("преобразование оси кота: {error}"))
}

/// Convert a rotation around the joint pivot expressed in mesh-local axes into
/// the joint's local pose transform.
///
/// The bind motor is `T(pivot) * R`; rotating the joint around its own pivot
/// keeps the pivot fixed, so only the linear part `R` is conjugated:
/// `rest_local * (R^-1 * delta * R)`. Conjugating the full bind motor would add
/// a translation term `(delta * pivot - pivot)` and detach/stretch the limb.
fn local_pose_with_mesh_delta(joint: &Joint, delta: &Motor) -> Result<Motor, String> {
    let pivot = joint
        .bind_world
        .apply_point([0.0, 0.0, 0.0])
        .map_err(|error| format!("точка сустава {}: {error}", joint.name))?;
    let to_origin = Motor::translation(-pivot[0], -pivot[1], -pivot[2])
        .map_err(|error| format!("перенос сустава {}: {error}", joint.name))?;
    let linear = compose_motor(&to_origin, &joint.bind_world, "линейная часть bind-мотора")?;
    let inverse_linear = linear
        .inverse()
        .map_err(|error| format!("обратный поворот сустава {}: {error}", joint.name))?;
    let rotated = compose_motor(&inverse_linear, delta, "вращение кости кота")?;
    let local_delta = compose_motor(&rotated, &linear, "вращение кости кота")?;
    compose_motor(&joint.rest_local, &local_delta, "поза кости кота")
}

/// Procedural cat animation: the exported rig is in a T-pose, so the upper arms
/// are lowered first, then idle breathing/tail sway or a diagonal walk cycle is
/// layered on top. Axes are specified in Y-up world space and converted into
/// the cat's mesh-local bind space.
fn animate_cat_rig(
    skeleton: &SkeletonAsset,
    rig: &mut Rig,
    mesh_bind_motor: &Motor,
    time: f32,
    moving: bool,
) -> Result<(), String> {
    let t = time;
    let stride = if moving { (t * 9.0).sin() } else { 0.0 };
    let bob = if moving {
        (t * 18.0).sin().abs() * 0.035
    } else {
        (t * 1.8).sin() * 0.010
    };

    let axis_x = mesh_axis_for_world_axis(mesh_bind_motor, [1.0, 0.0, 0.0])?;
    let axis_y = mesh_axis_for_world_axis(mesh_bind_motor, [0.0, 1.0, 0.0])?;
    let axis_z = mesh_axis_for_world_axis(mesh_bind_motor, [0.0, 0.0, 1.0])?;
    let rot_x = |angle: f32| motor_rotation(axis_x, angle, "наклон кота вокруг X");
    let rot_y = |angle: f32| motor_rotation(axis_y, angle, "поворот кота вокруг Y");
    let rot_z = |angle: f32| motor_rotation(axis_z, angle, "поворот кота вокруг Z");

    for index in 0..skeleton.len() {
        let joint = skeleton
            .joint(index)
            .ok_or_else(|| "индекс сустава кота вне скелета".to_owned())?;
        let mut mesh_delta: Option<Motor> = None;
        let mut vertical_bob = 0.0_f32;
        match joint.name.as_str() {
            "root" => {
                vertical_bob = bob;
            }
            "hips" => {
                let sway = if moving {
                    0.05 * stride
                } else {
                    0.03 * (t * 1.4).sin()
                };
                mesh_delta = Some(rot_y(sway)?);
            }
            "spine" => {
                let lean = if moving {
                    0.10
                } else {
                    0.015 * (t * 1.8).sin()
                };
                mesh_delta = Some(rot_x(lean)?);
            }
            "chest" => {
                let lean = if moving {
                    0.06
                } else {
                    0.010 * (t * 1.8 + 0.4).sin()
                };
                let twist = if moving {
                    0.06 * stride
                } else {
                    0.020 * (t * 0.9).sin()
                };
                mesh_delta = Some(compose_motor(
                    &rot_x(lean)?,
                    &rot_y(twist)?,
                    "наклон груди кота",
                )?);
            }
            "neck" => {
                let nod = if moving { 0.04 } else { 0.03 * (t * 1.1).sin() };
                mesh_delta = Some(rot_x(nod)?);
            }
            "head" => {
                let turn = 0.18 * (t * 0.8 + 0.3).sin();
                let nod = 0.04 * (t * 1.3).sin();
                mesh_delta = Some(compose_motor(
                    &rot_y(turn)?,
                    &rot_x(nod)?,
                    "поворот головы кота",
                )?);
            }
            "upper_arm_l" => {
                // Rest arm extends to +X: -Z rotation lowers it along -Y.
                let lower = rot_z(-1.18)?;
                let swing = if moving {
                    0.42 * stride
                } else {
                    0.05 * (t * 1.8).sin()
                };
                mesh_delta = Some(compose_motor(
                    &rot_x(swing)?,
                    &lower,
                    "опускание левой руки кота",
                )?);
            }
            "forearm_l" => {
                let bend = rot_z(-0.28)?;
                let extra = if moving { -0.18 * stride.max(0.0) } else { 0.0 };
                mesh_delta = Some(compose_motor(
                    &rot_x(extra)?,
                    &bend,
                    "сгиб левого предплечья кота",
                )?);
            }
            "upper_arm_r" => {
                // Rest arm extends to -X: +Z rotation lowers it along -Y.
                let lower = rot_z(1.18)?;
                let swing = if moving {
                    -0.42 * stride
                } else {
                    -0.05 * (t * 1.8).sin()
                };
                mesh_delta = Some(compose_motor(
                    &rot_x(swing)?,
                    &lower,
                    "опускание правой руки кота",
                )?);
            }
            "forearm_r" => {
                let bend = rot_z(0.28)?;
                let extra = if moving {
                    -0.18 * (-stride).max(0.0)
                } else {
                    0.0
                };
                mesh_delta = Some(compose_motor(
                    &rot_x(extra)?,
                    &bend,
                    "сгиб правого предплечья кота",
                )?);
            }
            "thigh_l" => {
                let swing = if moving { -0.58 * stride } else { 0.0 };
                mesh_delta = Some(rot_x(swing)?);
            }
            "shin_l" => {
                let bend = if moving { 0.62 * stride.max(0.0) } else { 0.0 };
                mesh_delta = Some(rot_x(bend)?);
            }
            "thigh_r" => {
                let swing = if moving { 0.58 * stride } else { 0.0 };
                mesh_delta = Some(rot_x(swing)?);
            }
            "shin_r" => {
                let bend = if moving {
                    0.62 * (-stride).max(0.0)
                } else {
                    0.0
                };
                mesh_delta = Some(rot_x(bend)?);
            }
            "tail_1" => {
                let sway = 0.22 * (t * 1.6 + 0.2).sin() + if moving { 0.10 * stride } else { 0.0 };
                let lift = if moving { 0.10 } else { 0.04 * (t * 1.2).sin() };
                mesh_delta = Some(compose_motor(
                    &rot_y(sway)?,
                    &rot_x(lift)?,
                    "покачивание хвоста кота",
                )?);
            }
            "tail_2" => {
                let sway = 0.30 * (t * 1.6 + 0.7).sin();
                let lift = 0.05 * (t * 1.2 + 0.5).sin();
                mesh_delta = Some(compose_motor(
                    &rot_y(sway)?,
                    &rot_x(lift)?,
                    "покачивание кончика хвоста кота",
                )?);
            }
            _ => {}
        }

        let local = if let Some(delta) = mesh_delta {
            local_pose_with_mesh_delta(joint, &delta)?
        } else if vertical_bob != 0.0 {
            let offset = [
                axis_y[0] * vertical_bob,
                axis_y[1] * vertical_bob,
                axis_y[2] * vertical_bob,
            ];
            let translation = ga_translation(offset)?;
            compose_motor(&translation, &joint.rest_local, "покачивание кота")?
        } else {
            joint.rest_local
        };
        rig.pose
            .set_local(index, local)
            .map_err(|error| format!("не удалось задать позу кости кота: {error}"))?;
    }
    rig.pose
        .update_world(skeleton)
        .map_err(|error| format!("не удалось обновить мировые позы кота: {error}"))?;
    rig.skin
        .update_palette(skeleton, &rig.pose)
        .map_err(|error| format!("не удалось обновить палитру кота: {error}"))?;
    Ok(())
}

/// Sample an exported FBX take (Idle or Walk) onto the cat skeleton.
///
/// FBX animation channels are absolute local TRS values in the same units and
/// parent-relative space as the rig's `rest_local` transforms (the exporter's
/// unit scale is already folded into mesh/skeleton bind space, and the model
/// rotation order is taken from the FBX hierarchy). The take's local time range
/// is looped deterministically.
fn animate_cat_take(
    skeleton: &SkeletonAsset,
    rig: &mut Rig,
    takes: &CatTakes,
    kind: CatTakeKind,
    time: f32,
) -> Result<(), String> {
    let take = match kind {
        CatTakeKind::Idle => &takes.idle,
        CatTakeKind::Walk => &takes.walk,
    };
    if !time.is_finite() || !take.duration_seconds.is_finite() || take.duration_seconds <= 0.0 {
        return Err("некорректное время или длительность FBX-анимации кота".to_owned());
    }
    let local_time = f64::from(time).max(0.0).rem_euclid(take.duration_seconds);
    let seconds = take.start_seconds + local_time;
    let ticks = (seconds * FBX_KTIME_TICKS_PER_SECOND as f64).round() as i64;
    for track in &take.tracks {
        let values = track
            .translation
            .sample_values_at(ticks)
            .map_err(|error| format!("FBX Translation кота: {error}"))?;
        if values.iter().any(|value| !value.is_finite()) {
            return Err("FBX Translation кота содержит неконечное значение".to_owned());
        }
        let translation = Motor::translation(values[0], values[1], values[2])
            .map_err(|error| format!("перенос кости кота: {error}"))?;
        let rotation = track
            .rotation
            .sample_euler_motor_at(ticks, track.rotation_order)
            .map_err(|error| format!("FBX Rotation кота: {error}"))?
            .ok_or_else(|| "FBX-канал Rotation не вернул мотор".to_owned())?;
        let local = compose_motor(&translation, &rotation, "локальная поза FBX-анимации кота")?;
        rig.pose
            .set_local(track.joint_index, local)
            .map_err(|error| format!("не удалось задать позу кости кота: {error}"))?;
    }
    rig.pose
        .update_world(skeleton)
        .map_err(|error| format!("не удалось обновить мировые позы кота: {error}"))?;
    rig.skin
        .update_palette(skeleton, &rig.pose)
        .map_err(|error| format!("не удалось обновить палитру кота: {error}"))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Lighting and particles
// ---------------------------------------------------------------------------

fn lantern_flicker(time: f32, phase: f32) -> f32 {
    1.0 + 0.10 * (time * 7.3 + phase).sin() + 0.05 * (time * 13.7 + phase * 2.1).sin()
}

fn build_lighting(
    time: f32,
    crystal_visible: bool,
    phase: Phase,
) -> Result<RenderLighting, String> {
    let mut lighting = RenderLighting {
        ambient: [0.14, 0.17, 0.27],
        direction: normalize_render_direction([0.35, 0.82, 0.45])?,
        direction_color: [0.42, 0.5, 0.78],
        ..RenderLighting::default()
    };

    for (position, lantern_phase) in LANTERN_POSITIONS.iter().zip(LANTERN_PHASES) {
        let flicker = lantern_flicker(time, lantern_phase).max(0.55);
        lighting
            .with_point_light(PointLight {
                position: [position[0], 1.42, position[2]],
                color: [1.0 * flicker, 0.72 * flicker, 0.34 * flicker],
                range: 4.8,
            })
            .map_err(|error| format!("не удалось добавить свет фонаря: {error}"))?;
    }

    // Warm gate light at the doorway.
    lighting
        .with_point_light(PointLight {
            position: [DOOR_TILE.0 as f32 + 0.5, 1.3, DOOR_TILE.1 as f32 + 0.5],
            color: [0.85, 0.62, 0.32],
            range: 4.2,
        })
        .map_err(|error| format!("не удалось добавить свет калитки: {error}"))?;

    // Cold moon light above the crystal pedestal.
    let pulse = if crystal_visible || phase == Phase::Menu {
        0.9 + 0.14 * (time * 2.1).sin()
    } else {
        0.12
    };
    let crystal_bob = 0.06 * (time * 2.0).sin();
    lighting
        .with_point_light(PointLight {
            position: [12.5, 1.35 + crystal_bob, 8.5],
            color: [0.42 * pulse, 0.72 * pulse, 1.0 * pulse],
            range: 6.5,
        })
        .map_err(|error| format!("не удалось добавить свет кристалла: {error}"))?;

    if phase == Phase::Menu {
        // Dedicated cat preview key (warm) + rim (moonlight) fill the two
        // remaining point-light slots (6 world lights + 2 preview = 8 max).
        let flicker = 1.0 + 0.04 * (time * 3.1).sin();
        lighting
            .with_point_light(PointLight {
                position: [
                    MENU_CAT_POSITION[0] + 1.4,
                    MENU_STAGE_TOP + 1.6,
                    MENU_CAT_POSITION[2] + 1.8,
                ],
                color: [1.15 * flicker, 0.92 * flicker, 0.62 * flicker],
                range: 6.0,
            })
            .map_err(|error| format!("не удалось добавить свет превью: {error}"))?;
        lighting
            .with_point_light(PointLight {
                position: [
                    MENU_CAT_POSITION[0] - 1.3,
                    MENU_STAGE_TOP + 1.4,
                    MENU_CAT_POSITION[2] + 0.7,
                ],
                color: [0.36, 0.56, 0.98],
                range: 5.0,
            })
            .map_err(|error| format!("не удалось добавить свет превью: {error}"))?;
    }

    if usize::from(lighting.point_light_count) > MAX_POINT_LIGHTS {
        return Err("превышен лимит точечных источников света".to_owned());
    }
    lighting
        .validate()
        .map_err(|error| format!("некорректное освещение сцены: {error}"))?;
    Ok(lighting)
}

fn create_particle_configs() -> Vec<ParticleConfig> {
    let mut configs = Vec::with_capacity(LANTERN_POSITIONS.len() + 1);
    for (index, _) in LANTERN_POSITIONS.iter().enumerate() {
        configs.push(ParticleConfig {
            capacity: LANTERN_PARTICLE_CAPACITY,
            emit_rate: 30.0,
            burst_count: 8,
            lifetime_range: [0.45, 0.9],
            speed_range: [0.22, 0.6],
            direction: [0.0, 1.0, 0.0],
            cone_angle_degrees: 28.0,
            position_jitter: [0.05, 0.025, 0.05],
            gravity: [0.0, 0.35, 0.0],
            drag: 0.55,
            size_start: 0.10,
            size_end: 0.018,
            color_start: [1.0, 0.72, 0.28, 0.75],
            color_end: [1.0, 0.22, 0.05, 0.0],
            rotation_range: [0.0, std::f32::consts::TAU],
            angular_velocity_range: [-1.5, 1.5],
            seed: 0x1000 + index as u64,
        });
    }
    configs.push(ParticleConfig {
        capacity: CRYSTAL_PARTICLE_CAPACITY,
        emit_rate: 28.0,
        burst_count: 10,
        lifetime_range: [0.8, 1.6],
        speed_range: [0.18, 0.55],
        direction: [0.0, 1.0, 0.0],
        cone_angle_degrees: 55.0,
        position_jitter: [0.22, 0.16, 0.22],
        gravity: [0.0, 0.15, 0.0],
        drag: 0.4,
        size_start: 0.075,
        size_end: 0.012,
        color_start: [0.55, 0.85, 1.0, 0.72],
        color_end: [0.2, 0.45, 1.0, 0.0],
        rotation_range: [0.0, std::f32::consts::TAU],
        angular_velocity_range: [-1.2, 1.2],
        seed: 0x2000,
    });
    configs
}

// ---------------------------------------------------------------------------
// Recording helpers
// ---------------------------------------------------------------------------

fn is_path_tile(x: i32, y: i32) -> bool {
    let village_road = y == 4 && (1..=7).contains(&x);
    let garden_road = y == 4 && (9..=12).contains(&x);
    let crystal_walk = x == 12 && (5..=8).contains(&y);
    let plaza = (3..=6).contains(&x) && (2..=3).contains(&y);
    village_road || garden_road || crystal_walk || plaza
}

fn record_world(
    commands: &mut CommandBuffer,
    content: &SceneContent,
    handles: &SceneHandles,
    game: &Game,
    time: f32,
) -> Result<(), String> {
    let map = game.world().map();
    let tile_indices = index_count(&content.tile_mesh)?;
    let wall_indices = index_count(&content.wall_mesh)?;
    let trunk_indices = index_count(&content.tree_trunk_mesh)?;
    let canopy_indices = index_count(&content.tree_canopy_mesh)?;
    let post_indices = index_count(&content.lantern_post_mesh)?;
    let head_indices = index_count(&content.lantern_head_mesh)?;
    let door_post_indices = index_count(&content.door_post_mesh)?;
    let door_leaf_indices = index_count(&content.door_leaf_mesh)?;
    let pedestal_indices = index_count(&content.pedestal_mesh)?;
    let menu_stage_indices = index_count(&content.menu_stage_mesh)?;
    let crystal_indices = index_count(&content.crystal_mesh)?;
    let mushroom_stem_indices = index_count(&content.mushroom_stem_mesh)?;
    let mushroom_cap_indices = index_count(&content.mushroom_cap_mesh)?;

    for y in 0..map.height() as i32 {
        for x in 0..map.width() as i32 {
            match map.get(x, y) {
                Some(Tile::Wall) => {
                    let model = translation_matrix(x as f32 + 0.5, 0.0, y as f32 + 0.5, "стена")?;
                    push_command(
                        commands,
                        DrawCommand::DrawIndexed {
                            mesh: handles.wall_mesh,
                            material: handles.wall_material,
                            model,
                            index_count: wall_indices,
                        },
                    )?;
                }
                Some(Tile::Water) => {
                    let bob = 0.032 + 0.011 * (time * 1.6 + x as f32 * 0.7 + y as f32 * 0.55).sin();
                    let model = translation_matrix(x as f32 + 0.5, bob, y as f32 + 0.5, "вода")?;
                    push_command(
                        commands,
                        DrawCommand::DrawIndexed {
                            mesh: handles.tile_mesh,
                            material: handles.water_material,
                            model,
                            index_count: tile_indices,
                        },
                    )?;
                }
                Some(Tile::Floor | Tile::Door { .. } | Tile::Exit) => {
                    let stone =
                        is_path_tile(x, y) || matches!(map.get(x, y), Some(Tile::Door { .. }));
                    let (material, lift) = if stone {
                        (handles.stone_material, 0.012)
                    } else {
                        (handles.grass_material, 0.0)
                    };
                    let model = translation_matrix(x as f32 + 0.5, lift, y as f32 + 0.5, "пол")?;
                    push_command(
                        commands,
                        DrawCommand::DrawIndexed {
                            mesh: handles.tile_mesh,
                            material,
                            model,
                            index_count: tile_indices,
                        },
                    )?;
                }
                None => {}
            }
        }
    }

    if game.phase() == Phase::Menu {
        let stage_model = translation_matrix(
            MENU_CAT_POSITION[0],
            MENU_CAT_POSITION[1],
            MENU_CAT_POSITION[2],
            "сцена кота",
        )?;
        push_command(
            commands,
            DrawCommand::DrawIndexed {
                mesh: handles.menu_stage_mesh,
                material: handles.stone_material,
                model: stage_model,
                index_count: menu_stage_indices,
            },
        )?;
    }

    // Trees: trunk + low-poly canopy.
    for position in TREE_POSITIONS {
        let model = translation_matrix(position[0], position[1], position[2], "дерево")?;
        push_command(
            commands,
            DrawCommand::DrawIndexed {
                mesh: handles.tree_trunk_mesh,
                material: handles.bark_material,
                model,
                index_count: trunk_indices,
            },
        )?;
        push_command(
            commands,
            DrawCommand::DrawIndexed {
                mesh: handles.tree_canopy_mesh,
                material: handles.leaf_material,
                model,
                index_count: canopy_indices,
            },
        )?;
    }

    // Lanterns: wooden post + glowing head.
    for position in LANTERN_POSITIONS {
        let model = translation_matrix(position[0], position[1], position[2], "фонарь")?;
        push_command(
            commands,
            DrawCommand::DrawIndexed {
                mesh: handles.lantern_post_mesh,
                material: handles.wood_material,
                model,
                index_count: post_indices,
            },
        )?;
        push_command(
            commands,
            DrawCommand::DrawIndexed {
                mesh: handles.lantern_head_mesh,
                material: handles.lantern_material,
                model,
                index_count: head_indices,
            },
        )?;
    }

    // Garden gate: posts and a swinging leaf (rotated open when unlocked).
    let gate_position = game.world().entity(game.door_id()).map_or(
        [DOOR_TILE.0 as f32 + 0.5, 0.0, DOOR_TILE.1 as f32 + 0.5],
        |entity| entity.position,
    );
    let door_center_x = gate_position[0];
    let door_center_z = gate_position[2];
    for offset_z in [-0.42_f32, 0.42_f32] {
        let model = translation_matrix(
            door_center_x,
            0.0,
            door_center_z + offset_z,
            "столб калитки",
        )?;
        push_command(
            commands,
            DrawCommand::DrawIndexed {
                mesh: handles.door_post_mesh,
                material: handles.wood_material,
                model,
                index_count: door_post_indices,
            },
        )?;
    }
    let open_angle = if game.is_door_open() { 1.35 } else { 0.0 };
    let hinge = ga_translation([door_center_x, 0.45, door_center_z - 0.42])?;
    let swing = ga_rotation_y(open_angle)?;
    let leaf_pose = compose_motor(&hinge, &swing, "створка калитки")?;
    let leaf_model = motor_matrix(&leaf_pose, "створка калитки")?;
    push_command(
        commands,
        DrawCommand::DrawIndexed {
            mesh: handles.door_leaf_mesh,
            material: handles.wood_material,
            model: leaf_model,
            index_count: door_leaf_indices,
        },
    )?;

    // Crystal pedestal (position comes from the crystal entity in the world).
    let crystal_ground = game
        .world()
        .entity(game.crystal_id())
        .map_or(PEDESTAL_POSITION, |entity| entity.position);
    let pedestal_model =
        translation_matrix(crystal_ground[0], 0.0, crystal_ground[2], "пьедестал")?;
    push_command(
        commands,
        DrawCommand::DrawIndexed {
            mesh: handles.pedestal_mesh,
            material: handles.stone_material,
            model: pedestal_model,
            index_count: pedestal_indices,
        },
    )?;

    if game.is_crystal_available() {
        let bob = CRYSTAL_REST_Y + 0.07 * (time * 2.0).sin();
        let spin_y = ga_rotation_y(time * 1.25)?;
        let tilt_x = ga_rotation_x(0.12 * (time * 1.1).sin())?;
        let base = ga_translation([crystal_ground[0], bob, crystal_ground[2]])?;
        let pose = compose_motor(&base, &spin_y, "кристалл")?;
        let pose = compose_motor(&pose, &tilt_x, "кристалл")?;
        let model = motor_matrix(&pose, "кристалл")?;
        push_command(
            commands,
            DrawCommand::DrawIndexed {
                mesh: handles.crystal_mesh,
                material: handles.crystal_material,
                model,
                index_count: crystal_indices,
            },
        )?;
    }

    // Decorative mushrooms.
    for position in MUSHROOM_POSITIONS {
        let model = translation_matrix(position[0], position[1], position[2], "гриб")?;
        push_command(
            commands,
            DrawCommand::DrawIndexed {
                mesh: handles.mushroom_stem_mesh,
                material: handles.mushroom_stem_material,
                model,
                index_count: mushroom_stem_indices,
            },
        )?;
        push_command(
            commands,
            DrawCommand::DrawIndexed {
                mesh: handles.mushroom_cap_mesh,
                material: handles.mushroom_cap_material,
                model,
                index_count: mushroom_cap_indices,
            },
        )?;
    }
    Ok(())
}

fn entity_actor_motor(
    game: &Game,
    entity_id: threetone::iso_world::EntityId,
) -> Result<Motor, String> {
    let entity = game
        .world()
        .entity(entity_id)
        .ok_or_else(|| "сущность персонажа отсутствует в мире".to_owned())?;
    let translation = ga_translation([entity.position[0], entity.position[1], entity.position[2]])?;
    let rotation = ga_rotation_y(entity.facing_yaw())?;
    compose_motor(&translation, &rotation, "модель персонажа")
}

fn entity_model_matrix(
    game: &Game,
    entity_id: threetone::iso_world::EntityId,
) -> Result<Mat4, String> {
    let pose = entity_actor_motor(game, entity_id)?;
    motor_matrix(&pose, "модель персонажа")
}

fn record_menu_preview(
    commands: &mut CommandBuffer,
    content: &SceneContent,
    handles: &SceneHandles,
    cat: Option<&CatAsset>,
    time: f32,
) -> Result<(), String> {
    let yaw = time * 0.42;
    let translation = ga_translation([MENU_CAT_POSITION[0], MENU_STAGE_TOP, MENU_CAT_POSITION[2]])?;
    let rotation = ga_rotation_y(yaw)?;
    let actor = compose_motor(&translation, &rotation, "вращение кота в меню")?;
    if let Some(cat) = cat {
        let pose = compose_motor(&actor, &cat.mesh_bind_motor, "модель кота в меню")?;
        push_command(
            commands,
            DrawCommand::DrawSkinned {
                mesh: cat.handles.mesh,
                material: cat.handles.material,
                model: motor_matrix(&pose, "модель кота в меню")?,
                index_count: index_count(&cat.mesh)?,
                palette: cat.handles.palette,
            },
        )?;
    } else {
        push_command(
            commands,
            DrawCommand::DrawSkinned {
                mesh: handles.humanoid_mesh,
                material: handles.hero_material,
                model: motor_matrix(&actor, "модель героя в меню")?,
                index_count: index_count(&content.humanoid_mesh)?,
                palette: handles.hero_palette,
            },
        )?;
    }
    Ok(())
}

fn record_characters(
    commands: &mut CommandBuffer,
    content: &SceneContent,
    handles: &SceneHandles,
    cat: Option<&CatAsset>,
    game: &Game,
    time: f32,
) -> Result<(), String> {
    if game.phase() == Phase::Menu {
        return record_menu_preview(commands, content, handles, cat, time);
    }
    let humanoid_indices = index_count(&content.humanoid_mesh)?;
    let hero_character = if let Some(cat) = cat {
        let actor = entity_actor_motor(game, game.player_id())?;
        let pose = compose_motor(&actor, &cat.mesh_bind_motor, "модель кота")?;
        (
            cat.handles.mesh,
            cat.handles.palette,
            cat.handles.material,
            motor_matrix(&pose, "модель кота")?,
            index_count(&cat.mesh)?,
        )
    } else {
        (
            handles.humanoid_mesh,
            handles.hero_palette,
            handles.hero_material,
            entity_model_matrix(game, game.player_id())?,
            humanoid_indices,
        )
    };
    for (mesh, palette, material, model, indices) in [
        hero_character,
        (
            handles.humanoid_mesh,
            handles.elder_palette,
            handles.elder_material,
            entity_model_matrix(game, game.elder_id())?,
            humanoid_indices,
        ),
        (
            handles.humanoid_mesh,
            handles.herbalist_palette,
            handles.herbalist_material,
            entity_model_matrix(game, game.herbalist_id())?,
            humanoid_indices,
        ),
    ] {
        push_command(
            commands,
            DrawCommand::DrawSkinned {
                mesh,
                material,
                model,
                index_count: indices,
                palette,
            },
        )?;
    }
    Ok(())
}

fn record_scene_commands(
    commands: &mut CommandBuffer,
    resources: &SceneResources,
    game: &Game,
    time: f32,
    lighting: &RenderLighting,
    view: Mat4,
    projection: Mat4,
    particle_instances: &[ParticleInstance],
    include_particles: bool,
) -> Result<(), String> {
    commands
        .begin()
        .map_err(|error| format!("не удалось начать буфер команд: {error}"))?;
    push_command(
        commands,
        DrawCommand::Clear {
            color: [0.018, 0.026, 0.062, 1.0],
            depth: 1.0,
        },
    )?;
    push_command(commands, DrawCommand::SetCamera { view, projection })?;
    push_command(commands, DrawCommand::SetLighting(Box::new(*lighting)))?;
    record_world(commands, &resources.content, &resources.handles, game, time)?;
    record_characters(
        commands,
        &resources.content,
        &resources.handles,
        resources.cat.as_ref(),
        game,
        time,
    )?;
    if include_particles && resources.particle_support {
        let particle_count = u32::try_from(particle_instances.len())
            .map_err(|_| "число частиц превышает u32".to_owned())?;
        push_command(
            commands,
            DrawCommand::DrawParticles {
                buffer: resources.handles.particle_batch,
                material: resources.handles.particle_material,
                model: identity(),
                count: particle_count,
                additive: true,
            },
        )?;
    }
    commands
        .end()
        .map_err(|error| format!("не удалось завершить буфер команд: {error}"))
}

// ---------------------------------------------------------------------------
// RenderScene
// ---------------------------------------------------------------------------

/// Owns every GPU scene resource after the first upload and renders one frame.
pub struct RenderScene {
    time: f32,
    camera: Camera,
    camera_focus: [f32; 3],
    last_phase: Option<Phase>,
    resources: Option<SceneResources>,
    hero_rig: Rig,
    elder_rig: Rig,
    herbalist_rig: Rig,
    particle_systems: Vec<ParticleSystem>,
    particle_scratch: Vec<ParticleInstance>,
    particle_instances: Vec<ParticleInstance>,
    commands: CommandBuffer,
}

impl RenderScene {
    /// Build procedural assets, skeleton, rigs and particle systems.
    pub fn new() -> Result<Self, String> {
        let resources = SceneResources::new()?;
        let skeleton = &resources.content.skeleton;
        let vertex_count = resources.content.humanoid_mesh.vertices.len();
        let hero_rig = if let Some(cat) = &resources.cat {
            Rig::new(&cat.skeleton, 0)
        } else {
            Rig::new(skeleton, vertex_count)
        };
        let elder_rig = Rig::new(skeleton, vertex_count);
        let herbalist_rig = Rig::new(skeleton, vertex_count);

        let configs = create_particle_configs();
        let mut particle_systems = Vec::with_capacity(configs.len());
        for (index, config) in configs.into_iter().enumerate() {
            let mut system = ParticleSystem::new(config)
                .map_err(|error| format!("не удалось создать систему частиц: {error}"))?;
            let emitter = if let Some(position) = LANTERN_POSITIONS.get(index) {
                ga_translation([position[0], 1.42, position[2]])?
            } else {
                ga_translation([PEDESTAL_POSITION[0], 1.0, PEDESTAL_POSITION[2]])?
            };
            system
                .set_emitter_pose(emitter)
                .map_err(|error| format!("некорректная поза эмиттера частиц: {error}"))?;
            particle_systems.push(system);
        }

        let mut camera = Camera::default();
        camera
            .set_perspective(CAMERA_FOV, VIEWPORT_ASPECT, CAMERA_NEAR, CAMERA_FAR)
            .map_err(|error| format!("не удалось настроить проекцию камеры: {error}"))?;

        Ok(Self {
            time: 0.0,
            camera,
            camera_focus: [7.5, 0.0, 5.2],
            last_phase: None,
            resources: Some(resources),
            hero_rig,
            elder_rig,
            herbalist_rig,
            particle_systems,
            particle_scratch: vec![ParticleInstance::default(); CRYSTAL_PARTICLE_CAPACITY],
            particle_instances: Vec::with_capacity(PARTICLES_CAPACITY),
            commands: CommandBuffer::default(),
        })
    }

    fn update_camera(&mut self, game: &Game, dt: f32) -> Result<(), String> {
        let phase = game.phase();
        if self.last_phase == Some(Phase::Menu) && phase != Phase::Menu {
            let position = game.player_position();
            self.camera_focus = [position[0], 0.0, position[2]];
        }
        self.last_phase = Some(phase);

        if phase == Phase::Menu {
            // Dedicated close-up preview camera: cat (~1.07 m) is framed on
            // the right half of the screen while the menu panel occupies the
            // left; the cat itself slowly rotates on the stage.
            let cat_center = [
                MENU_CAT_POSITION[0],
                MENU_STAGE_TOP + 0.56,
                MENU_CAT_POSITION[2],
            ];
            let angle = 0.85 + 0.08 * (self.time * 0.22).sin();
            let distance = 3.9_f32;
            let eye = [
                cat_center[0] + distance * angle.cos(),
                cat_center[1] + 1.15,
                cat_center[2] + distance * angle.sin(),
            ];
            let forward = normalize3(sub3(cat_center, eye))
                .map_err(|error| format!("камера меню: {error}"))?;
            let right = normalize3(cross3(forward, [0.0, 1.0, 0.0]))
                .map_err(|error| format!("камера меню: {error}"))?;
            let target = [
                cat_center[0] - right[0] * 0.85,
                cat_center[1] - 0.05,
                cat_center[2] - right[2] * 0.85,
            ];
            self.camera
                .look_at(eye, target, [0.0, 1.0, 0.0])
                .map_err(|error| format!("не удалось настроить камеру меню: {error}"))?;
            return Ok(());
        }

        let position = game.player_position();
        let alpha = (dt * 6.0).clamp(0.0, 1.0);
        self.camera_focus[0] += (position[0] - self.camera_focus[0]) * alpha;
        self.camera_focus[2] += (position[2] - self.camera_focus[2]) * alpha;
        let center = [self.camera_focus[0], 0.45, self.camera_focus[2]];
        let eye = [
            center[0] + CAMERA_OFFSET[0],
            center[1] + CAMERA_OFFSET[1] - 0.45,
            center[2] + CAMERA_OFFSET[2],
        ];
        self.camera
            .look_at(eye, center, [0.0, 1.0, 0.0])
            .map_err(|error| format!("не удалось настроить камеру следования: {error}"))?;
        Ok(())
    }

    fn update_particles(
        &mut self,
        renderer: &mut dyn Renderer,
        game: &Game,
        dt: f32,
    ) -> Result<(), String> {
        let (handles, particle_support) = {
            let resources = self
                .resources
                .as_ref()
                .ok_or_else(|| "ресурсы сцены не инициализированы".to_owned())?;
            (resources.handles, resources.particle_support)
        };
        let menu_preview = game.phase() == Phase::Menu;
        let crystal_visible = menu_preview || game.is_crystal_available();
        let crystal_index = LANTERN_POSITIONS.len();
        let crystal_emitter = if menu_preview {
            ga_translation([
                MENU_CAT_POSITION[0],
                MENU_STAGE_TOP + 0.45,
                MENU_CAT_POSITION[2],
            ])?
        } else {
            ga_translation([PEDESTAL_POSITION[0], 1.0, PEDESTAL_POSITION[2]])?
        };

        {
            let Self {
                particle_systems,
                particle_scratch,
                particle_instances,
                ..
            } = self;
            particle_instances.clear();
            for (index, system) in particle_systems.iter_mut().enumerate() {
                if index == crystal_index {
                    if !crystal_visible {
                        system.reset();
                        continue;
                    }
                    system
                        .set_emitter_pose(crystal_emitter)
                        .map_err(|error| format!("некорректная поза эмиттера частиц: {error}"))?;
                }
                system
                    .update(dt)
                    .map_err(|error| format!("ошибка обновления частиц: {error}"))?;
                let capacity = system.capacity().min(particle_scratch.len());
                let count = system
                    .fill_render_instances(&mut particle_scratch[..capacity])
                    .map_err(|error| format!("ошибка вывода частиц: {error}"))?;
                particle_instances.extend_from_slice(&particle_scratch[..count]);
            }
        }

        if particle_support {
            renderer
                .update_particle_batch(handles.particle_batch, &self.particle_instances)
                .map_err(|error| format!("не удалось обновить пакет частиц: {error}"))?;
        }
        Ok(())
    }

    fn update_rigs(&mut self, renderer: &mut dyn Renderer, game: &Game) -> Result<(), String> {
        let time = self.time;
        let moving = game.is_player_moving();
        let resources = self
            .resources
            .as_ref()
            .ok_or_else(|| "ресурсы сцены не инициализированы".to_owned())?;
        let handles = resources.handles;
        let hero_palette = if let Some(cat) = &resources.cat {
            let take_kind = if moving && game.phase() != Phase::Menu {
                CatTakeKind::Walk
            } else {
                CatTakeKind::Idle
            };
            let mut animated = false;
            if let Some(takes) = &cat.takes {
                match animate_cat_take(&cat.skeleton, &mut self.hero_rig, takes, take_kind, time) {
                    Ok(()) => animated = true,
                    Err(error) => {
                        eprintln!(
                            "iso_rpg: ошибка FBX-анимации кота ({error}); используется процедурная анимация"
                        );
                    }
                }
            }
            if !animated {
                animate_cat_rig(
                    &cat.skeleton,
                    &mut self.hero_rig,
                    &cat.mesh_bind_motor,
                    time,
                    moving,
                )?;
            }
            cat.handles.palette
        } else {
            animate_rig(
                &resources.content.skeleton,
                &mut self.hero_rig,
                time,
                0.0,
                moving,
            )?;
            handles.hero_palette
        };
        let skeleton = &resources.content.skeleton;
        animate_rig(skeleton, &mut self.elder_rig, time, 1.9, false)?;
        animate_rig(skeleton, &mut self.herbalist_rig, time, 3.7, false)?;
        renderer
            .update_skinned_palette(hero_palette, self.hero_rig.skin.palette())
            .map_err(|error| format!("не удалось обновить палитру героя: {error}"))?;
        renderer
            .update_skinned_palette(handles.elder_palette, self.elder_rig.skin.palette())
            .map_err(|error| format!("не удалось обновить палитру старейшины: {error}"))?;
        renderer
            .update_skinned_palette(handles.herbalist_palette, self.herbalist_rig.skin.palette())
            .map_err(|error| format!("не удалось обновить палитру травницы: {error}"))?;
        Ok(())
    }

    /// Advance scene animation/particles, upload/refresh GPU state and submit
    /// the scene command buffer.
    pub fn update_and_render(
        &mut self,
        renderer: &mut dyn Renderer,
        game: &Game,
        dt: f32,
    ) -> Result<(), String> {
        {
            let resources = self
                .resources
                .as_mut()
                .ok_or_else(|| "ресурсы сцены не инициализированы".to_owned())?;
            if !resources.uploaded {
                resources.upload(renderer)?;
            }
        }

        let effective_dt = if game.phase() == Phase::Paused {
            0.0
        } else if dt.is_finite() && dt > 0.0 {
            dt.min(0.25)
        } else {
            0.0
        };
        self.time += effective_dt;

        self.update_particles(renderer, game, effective_dt)?;
        self.update_rigs(renderer, game)?;
        self.update_camera(game, effective_dt)?;

        let time = self.time;
        let lighting = build_lighting(time, game.is_crystal_available(), game.phase())?;
        let view = *self.camera.view();
        let projection = *self.camera.projection();

        let mut include_particles = true;
        loop {
            {
                let Self {
                    commands,
                    resources,
                    particle_instances,
                    ..
                } = self;
                let resources = resources
                    .as_ref()
                    .ok_or_else(|| "ресурсы сцены не инициализированы".to_owned())?;
                record_scene_commands(
                    commands,
                    resources,
                    game,
                    time,
                    &lighting,
                    view,
                    projection,
                    particle_instances,
                    include_particles,
                )?;
            }
            match renderer.submit(self.commands.commands()) {
                Ok(()) => return Ok(()),
                Err(error)
                    if include_particles
                        && error.contains("particle")
                        && error.contains("shader") =>
                {
                    eprintln!(
                        "iso_rpg: шейдер частиц недоступен в рендерере ({error}); частицы отключены"
                    );
                    if let Some(resources) = self.resources.as_mut() {
                        resources.particle_support = false;
                    }
                    include_particles = false;
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Software UI fallback: render the `UiDrawList` into an RGBA texture and
    /// draw it as a full-screen NDC quad (same path as `arena_demo`).
    pub fn submit_ui_fallback(
        &mut self,
        renderer: &mut dyn Renderer,
        list: &UiDrawList,
        atlases: &BTreeMap<u32, TextureAsset>,
    ) -> Result<(), String> {
        let texture = ui_render::render_to_texture(
            list,
            VIEWPORT_WIDTH,
            VIEWPORT_HEIGHT,
            atlases,
            [5, 8, 18, 255],
        )
        .map_err(|error| format!("не удалось отрисовать программный UI: {error}"))?;
        let (fallback_texture, overlay_mesh, fallback_material, overlay_indices) = {
            let resources = self
                .resources
                .as_ref()
                .ok_or_else(|| "ресурсы сцены не инициализированы".to_owned())?;
            (
                resources.handles.fallback_texture,
                resources.handles.overlay_mesh,
                resources.handles.fallback_material,
                index_count(&resources.content.overlay_mesh)?,
            )
        };
        renderer
            .upload_texture(fallback_texture, &texture)
            .map_err(|error| format!("не удалось загрузить текстуру UI: {error}"))?;
        self.commands
            .begin()
            .map_err(|error| format!("не удалось начать буфер команд UI: {error}"))?;
        push_command(
            &mut self.commands,
            DrawCommand::SetCamera {
                view: identity(),
                projection: identity(),
            },
        )?;
        push_command(
            &mut self.commands,
            DrawCommand::DrawIndexed {
                mesh: overlay_mesh,
                material: fallback_material,
                model: identity(),
                index_count: overlay_indices,
            },
        )?;
        self.commands
            .end()
            .map_err(|error| format!("не удалось завершить буфер команд UI: {error}"))?;
        renderer.submit(self.commands.commands())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedural_content_validates_mesh_weights_and_skeleton() {
        let content = SceneContent::build().expect("content builds");
        assert_eq!(content.skeleton.len(), 7);
        assert_eq!(content.skeleton.find_joint("root"), Some(0));
        assert!(content.skeleton.find_joint("torso").is_some());
        assert!(content.skeleton.find_joint("head").is_some());
        assert!(content.skeleton.find_joint("arm_l").is_some());
        assert!(content.skeleton.find_joint("arm_r").is_some());
        assert!(content.skeleton.find_joint("leg_l").is_some());
        assert!(content.skeleton.find_joint("leg_r").is_some());
        assert_eq!(
            content.humanoid_weights.len(),
            content.humanoid_mesh.vertices.len()
        );
        assert!(content.humanoid_mesh.normals().is_some());
        assert!(content.humanoid_mesh.vertices.len() >= 6 * 24);
        for weights in &content.humanoid_weights {
            weights
                .validate(content.skeleton.len())
                .expect("weight valid");
        }
        for mesh in [
            &content.tile_mesh,
            &content.wall_mesh,
            &content.tree_trunk_mesh,
            &content.tree_canopy_mesh,
            &content.lantern_post_mesh,
            &content.lantern_head_mesh,
            &content.door_post_mesh,
            &content.door_leaf_mesh,
            &content.pedestal_mesh,
            &content.crystal_mesh,
            &content.mushroom_stem_mesh,
            &content.mushroom_cap_mesh,
            &content.overlay_mesh,
        ] {
            assert!(!mesh.vertices.is_empty());
            assert!(!mesh.indices.is_empty());
            assert!(mesh.normals().is_some(), "lit meshes need normals");
        }
        for texture in [
            &content.grass_texture,
            &content.stone_texture,
            &content.water_texture,
            &content.wall_texture,
            &content.wood_texture,
            &content.bark_texture,
            &content.leaf_texture,
            &content.cloth_texture,
            &content.crystal_texture,
            &content.glow_texture,
        ] {
            assert!(texture.width > 0 && texture.height > 0);
            assert_eq!(
                texture.rgba8.len(),
                texture.width as usize * texture.height as usize * 4
            );
        }
    }

    #[test]
    fn lighting_has_at_most_eight_lights_and_is_finite_and_deterministic() {
        let a = build_lighting(1.25, true, Phase::Playing).expect("lighting");
        let b = build_lighting(1.25, true, Phase::Playing).expect("lighting");
        assert_eq!(a, b, "lighting is deterministic");
        assert!(usize::from(a.point_light_count) <= MAX_POINT_LIGHTS);
        assert_eq!(usize::from(a.point_light_count), 6);
        a.validate().expect("valid lighting");
        for light in a.point_lights.iter().take(usize::from(a.point_light_count)) {
            assert!(light.position.iter().all(|v| v.is_finite()));
            assert!(light.color.iter().all(|v| v.is_finite() && *v >= 0.0));
            assert!(light.range.is_finite() && light.range > 0.0);
        }
        // Collected crystal dims its cold light while remaining valid.
        let dim = build_lighting(1.25, false, Phase::Playing).expect("dim lighting");
        dim.validate().expect("valid dim lighting");
        let bright_light = a.point_lights[usize::from(a.point_light_count) - 1];
        let dim_light = dim.point_lights[usize::from(dim.point_light_count) - 1];
        assert!(bright_light.color[2] > dim_light.color[2]);
        // Flicker changes over time deterministically.
        let c = build_lighting(2.4, true, Phase::Playing).expect("lighting");
        assert_ne!(a.point_lights[0].color, c.point_lights[0].color);
        // Menu preview adds its two dedicated lights within the 8-light limit.
        let menu = build_lighting(1.25, false, Phase::Menu).expect("menu lighting");
        assert_eq!(usize::from(menu.point_light_count), 8);
        menu.validate().expect("valid menu lighting");
    }

    #[test]
    fn particle_systems_are_valid_and_emit_bounded_instances() {
        let configs = create_particle_configs();
        assert_eq!(configs.len(), LANTERN_POSITIONS.len() + 1);
        let total_capacity: usize = configs.iter().map(|config| config.capacity).sum();
        assert_eq!(total_capacity, PARTICLES_CAPACITY);
        let mut systems = Vec::new();
        for config in configs {
            config.validate().expect("valid particle config");
            systems.push(ParticleSystem::new(config).expect("particle system"));
        }
        for system in &mut systems {
            system.update(0.5).expect("update");
            assert!(system.alive_count() <= system.capacity());
        }
        let mut scratch = vec![ParticleInstance::default(); CRYSTAL_PARTICLE_CAPACITY];
        let mut total = 0usize;
        for system in &systems {
            let n = system
                .fill_render_instances(&mut scratch[..system.capacity()])
                .expect("fill");
            total += n;
            for instance in &scratch[..n] {
                assert!(instance.position.iter().all(|v| v.is_finite()));
                assert!(instance.size.is_finite() && instance.size >= 0.0);
                assert!(instance.color.iter().all(|v| v.is_finite()));
            }
        }
        assert!(total > 0, "half a second of emission produces particles");
        assert!(total <= PARTICLES_CAPACITY);
    }

    #[test]
    fn rig_animation_updates_palette_for_idle_and_walk() {
        let content = SceneContent::build().expect("content");
        let skeleton = &content.skeleton;
        let mut rig = Rig::new(skeleton, content.humanoid_mesh.vertices.len());
        animate_rig(skeleton, &mut rig, 0.4, 0.0, false).expect("idle pose");
        let idle_palette: Vec<Motor> = rig.skin.palette().to_vec();
        assert_eq!(idle_palette.len(), skeleton.len());
        assert!(idle_palette
            .iter()
            .all(|motor| motor.multivector().is_finite()));
        animate_rig(skeleton, &mut rig, 0.4, 0.0, true).expect("walk pose");
        let walk_palette: Vec<Motor> = rig.skin.palette().to_vec();
        assert_ne!(
            idle_palette, walk_palette,
            "walk cycle deforms the skeleton"
        );
        // Deterministic: repeating the same call yields the same palette.
        let mut rig_b = Rig::new(skeleton, content.humanoid_mesh.vertices.len());
        animate_rig(skeleton, &mut rig_b, 0.4, 0.0, true).expect("walk pose b");
        assert_eq!(walk_palette, rig_b.skin.palette());
    }

    fn cat_sample_world_bounds(cat: &CatAsset, rig: &Rig) -> Result<([f32; 3], [f32; 3]), String> {
        let palette = rig.skin.palette();
        let stride = (cat.mesh.vertices.len() / 400).max(1);
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for (index, vertex) in cat.mesh.vertices.iter().enumerate().step_by(stride) {
            let weights = cat
                .weights
                .get(index)
                .ok_or_else(|| "нет весов для вершины кота".to_owned())?;
            let skinned = threetone::skinning::skin_vertex(
                vertex.position,
                None,
                None,
                weights,
                palette,
                threetone::skinning::SkinningMode::Lbs,
            )
            .map_err(|error| format!("ошибка скиннинга кота: {error}"))?;
            let world = cat
                .mesh_bind_motor
                .apply_point(skinned.position)
                .map_err(|error| format!("bind-точка кота: {error}"))?;
            for axis in 0..3 {
                if !world[axis].is_finite() {
                    return Err("неконечная точка скиннинга кота".to_owned());
                }
                min[axis] = min[axis].min(world[axis]);
                max[axis] = max[axis].max(world[axis]);
            }
        }
        Ok((min, max))
    }

    #[test]
    fn cat_fbx_takes_idle_walk_are_sampled_when_assets_present() {
        if find_cat_asset_paths().is_none() {
            return;
        }
        let mut arena = ResourceArena::new();
        let cat = load_cat_asset(&mut arena)
            .expect("cat loads")
            .expect("assets exist");
        let takes = cat
            .takes
            .as_ref()
            .expect("FBX takes Idle/Walk must load from cat_rigged.fbx");
        assert!(takes.idle.name.to_ascii_lowercase().contains("idle"));
        assert!(takes.walk.name.to_ascii_lowercase().contains("walk"));
        assert!(
            (takes.idle.duration_seconds - 2.0).abs() < 0.01,
            "Idle duration {}",
            takes.idle.duration_seconds
        );
        assert!(
            (takes.walk.duration_seconds - 1.0).abs() < 0.01,
            "Walk duration {}",
            takes.walk.duration_seconds
        );
        assert_eq!(takes.idle.tracks.len(), cat.skeleton.len());
        assert_eq!(takes.walk.tracks.len(), cat.skeleton.len());

        let mut rig = Rig::new(&cat.skeleton, 0);
        for (kind, time) in [
            (CatTakeKind::Idle, 0.0_f32),
            (CatTakeKind::Idle, 0.55),
            (CatTakeKind::Idle, 1.4),
            (CatTakeKind::Walk, 0.0),
            (CatTakeKind::Walk, 0.25),
            (CatTakeKind::Walk, 0.5),
            (CatTakeKind::Walk, 0.75),
        ] {
            animate_cat_take(&cat.skeleton, &mut rig, takes, kind, time)
                .unwrap_or_else(|error| panic!("sample {kind:?} at {time}: {error}"));
            let (min, max) = cat_sample_world_bounds(&cat, &rig).expect("bounds");
            let height = max[1] - min[1];
            assert!(
                min[1] > -0.2 && max[1] < 1.35 && (0.8..=1.35).contains(&height),
                "{kind:?} at {time}: cat bounds look broken: min={min:?} max={max:?}"
            );
            assert!(
                (max[0] - min[0]) < 1.6 && (max[2] - min[2]) < 1.6,
                "{kind:?} at {time}: cat stretched horizontally: {min:?} {max:?}"
            );
            assert!(
                rig.skin
                    .palette()
                    .iter()
                    .all(|motor| motor.multivector().is_finite()),
                "non-finite palette"
            );
        }

        animate_cat_take(&cat.skeleton, &mut rig, takes, CatTakeKind::Idle, 0.3).expect("idle");
        let idle_palette: Vec<Motor> = rig.skin.palette().to_vec();
        animate_cat_take(&cat.skeleton, &mut rig, takes, CatTakeKind::Walk, 0.3).expect("walk");
        let walk_palette: Vec<Motor> = rig.skin.palette().to_vec();
        assert_ne!(
            idle_palette, walk_palette,
            "Idle and Walk takes must differ"
        );

        // Each take must actually animate over time, not freeze on one pose.
        animate_cat_take(&cat.skeleton, &mut rig, takes, CatTakeKind::Idle, 0.0).expect("idle 0");
        let idle_t0: Vec<Motor> = rig.skin.palette().to_vec();
        animate_cat_take(&cat.skeleton, &mut rig, takes, CatTakeKind::Idle, 0.55)
            .expect("idle 0.55");
        assert_ne!(idle_t0, rig.skin.palette(), "Idle must move between frames");
        animate_cat_take(&cat.skeleton, &mut rig, takes, CatTakeKind::Walk, 0.0).expect("walk 0");
        let walk_t0: Vec<Motor> = rig.skin.palette().to_vec();
        animate_cat_take(&cat.skeleton, &mut rig, takes, CatTakeKind::Walk, 0.25)
            .expect("walk 0.25");
        assert_ne!(walk_t0, rig.skin.palette(), "Walk must move between frames");

        // Loop wrap-around is deterministic and exact at the wrap point.
        animate_cat_take(&cat.skeleton, &mut rig, takes, CatTakeKind::Idle, 0.0).expect("idle 0");
        let idle_start: Vec<Motor> = rig.skin.palette().to_vec();
        animate_cat_take(&cat.skeleton, &mut rig, takes, CatTakeKind::Idle, 2.0).expect("idle 2");
        assert_eq!(idle_start, rig.skin.palette());
        animate_cat_take(&cat.skeleton, &mut rig, takes, CatTakeKind::Walk, 0.0).expect("walk 0");
        let walk_start: Vec<Motor> = rig.skin.palette().to_vec();
        animate_cat_take(&cat.skeleton, &mut rig, takes, CatTakeKind::Walk, 1.0).expect("walk 1");
        assert_eq!(walk_start, rig.skin.palette());

        // Missing/broken animation data is rejected (procedural fallback path).
        let procedural = SceneContent::build().expect("content").skeleton;
        assert!(load_cat_takes(&[], &procedural).is_err());
    }

    #[test]
    fn cat_fbx_takes_lower_arms_and_swing_legs_when_assets_present() {
        if find_cat_asset_paths().is_none() {
            return;
        }
        let mut arena = ResourceArena::new();
        let cat = load_cat_asset(&mut arena)
            .expect("cat loads")
            .expect("assets exist");
        let takes = cat.takes.as_ref().expect("FBX takes loaded");
        let mut rig = Rig::new(&cat.skeleton, 0);
        let joint_world = |rig: &Rig, name: &str| -> Result<[f32; 3], String> {
            let index = usize::from(
                cat.skeleton
                    .find_joint(name)
                    .ok_or_else(|| format!("missing joint {name}"))?,
            );
            let point = rig
                .pose
                .world_joint(index)
                .ok_or_else(|| format!("missing world joint {name}"))?
                .apply_point([0.0, 0.0, 0.0])
                .map_err(|error| format!("joint world {name}: {error}"))?;
            cat.mesh_bind_motor
                .apply_point(point)
                .map_err(|error| format!("bind point {name}: {error}"))
        };

        let mut walk_foot_z = Vec::new();
        for (kind, time) in [
            (CatTakeKind::Idle, 0.0_f32),
            (CatTakeKind::Idle, 0.5),
            (CatTakeKind::Idle, 1.4),
            (CatTakeKind::Walk, 0.0),
            (CatTakeKind::Walk, 0.25),
            (CatTakeKind::Walk, 0.5),
            (CatTakeKind::Walk, 0.75),
        ] {
            animate_cat_take(&cat.skeleton, &mut rig, takes, kind, time)
                .unwrap_or_else(|error| panic!("{kind:?} at {time}: {error}"));
            for side in ["l", "r"] {
                let hand = joint_world(&rig, &format!("hand_{side}")).expect("hand");
                let shoulder = joint_world(&rig, &format!("shoulder_{side}")).expect("shoulder");
                // Rest pose is a horizontal T-pose (hand at |x| ~0.51, y ~0.58);
                // both takes must drop the arms near the hips instead.
                assert!(
                    hand[1] < shoulder[1] - 0.20 && hand[1] < 0.45,
                    "{kind:?} at {time}: arm {side} is not lowered: hand={hand:?}, shoulder={shoulder:?}"
                );
                assert!(
                    (hand[0] - shoulder[0]).abs() < 0.32,
                    "{kind:?} at {time}: arm {side} still sticks out sideways: hand={hand:?}, shoulder={shoulder:?}"
                );
            }
            if kind == CatTakeKind::Walk {
                let foot_l = joint_world(&rig, "foot_l").expect("foot_l");
                let foot_r = joint_world(&rig, "foot_r").expect("foot_r");
                assert!(
                    foot_l.iter().all(|value| value.is_finite())
                        && foot_r.iter().all(|value| value.is_finite()),
                    "non-finite foot at {time}"
                );
                walk_foot_z.push((foot_l[2], foot_r[2]));
            }
        }
        let stride: f32 = walk_foot_z
            .iter()
            .map(|(left, right)| (left - right).abs())
            .fold(0.0, f32::max);
        assert!(
            stride > 0.12,
            "walk take must stride with alternating legs; max foot separation {stride}"
        );
    }

    #[test]
    fn cat_rig_and_procedural_animation_work_when_assets_present() {
        if find_cat_asset_paths().is_none() {
            return;
        }
        let mut arena = ResourceArena::new();
        let cat = load_cat_asset(&mut arena)
            .expect("cat rig loads")
            .expect("assets were found");
        assert_eq!(cat.skeleton.len(), 22);
        assert_eq!(cat.weights.len(), cat.mesh.vertices.len());
        assert!(!cat.mesh.indices.is_empty());
        assert_eq!((cat.albedo.width, cat.albedo.height), (1024, 1024));
        assert!(cat.mesh.normals().is_some());

        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for vertex in &cat.mesh.vertices {
            let world = cat
                .mesh_bind_motor
                .apply_point(vertex.position)
                .expect("bind point");
            min_y = min_y.min(world[1]);
            max_y = max_y.max(world[1]);
        }
        assert!(
            (max_y - min_y - 1.075).abs() < 0.02,
            "cat height in Y-up world is {} (min {min_y}, max {max_y})",
            max_y - min_y
        );
        assert!(min_y.abs() < 0.02, "cat feet are at y={min_y}");

        let hand_index = cat
            .skeleton
            .find_joint("hand_l")
            .expect("hand_l joint exists");
        let shoulder_index = cat
            .skeleton
            .find_joint("upper_arm_l")
            .expect("upper_arm_l joint exists");
        let mut rig = Rig::new(&cat.skeleton, 0);
        animate_cat_rig(&cat.skeleton, &mut rig, &cat.mesh_bind_motor, 0.35, false)
            .expect("idle cat pose");
        let hand_world = rig
            .pose
            .world_joint(usize::from(hand_index))
            .expect("hand world")
            .apply_point([0.0, 0.0, 0.0])
            .and_then(|point| cat.mesh_bind_motor.apply_point(point))
            .expect("hand world point");
        let shoulder_world = rig
            .pose
            .world_joint(usize::from(shoulder_index))
            .expect("shoulder world")
            .apply_point([0.0, 0.0, 0.0])
            .and_then(|point| cat.mesh_bind_motor.apply_point(point))
            .expect("shoulder world point");
        assert!(
            hand_world[1] < shoulder_world[1] - 0.2,
            "arms must be lowered from the T-pose: hand {hand_world:?}, shoulder {shoulder_world:?}"
        );
        assert!(
            hand_world[1] < 0.45,
            "hand should hang down: {hand_world:?}"
        );
        assert_eq!(rig.skin.palette().len(), 22);
        assert!(rig
            .skin
            .palette()
            .iter()
            .all(|motor| motor.multivector().is_finite()));
        let idle_palette: Vec<Motor> = rig.skin.palette().to_vec();
        animate_cat_rig(&cat.skeleton, &mut rig, &cat.mesh_bind_motor, 0.35, true)
            .expect("walking cat pose");
        let walk_palette: Vec<Motor> = rig.skin.palette().to_vec();
        assert_ne!(idle_palette, walk_palette, "cat walk cycle changes pose");
        assert!(walk_palette
            .iter()
            .all(|motor| motor.multivector().is_finite()));
    }

    #[test]
    fn path_tiles_cover_road_and_plaza() {
        assert!(is_path_tile(2, 4));
        assert!(is_path_tile(7, 4));
        assert!(is_path_tile(10, 4));
        assert!(is_path_tile(12, 8));
        assert!(is_path_tile(4, 2));
        assert!(!is_path_tile(1, 1));
        assert!(!is_path_tile(12, 9));
    }
}
