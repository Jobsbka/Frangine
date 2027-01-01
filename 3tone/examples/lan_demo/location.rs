//! «Двор у Прохода»: gameplay/GA scene, cooperative mechanism state and queries.
//!
//! The location is laid out around the existing NET-001 arena bounds (8 m half extent,
//! floor at `y = 0`). All mechanics are derived from the host-authoritative player
//! snapshots (positions, `grounded`, `velocity_y`) plus the local resonance pulse, so
//! both peers observe the same runes / gate / portal without changing the network
//! protocol. The host echoes a resonance pulse when the Kitten stands at the bell so
//! that both sides light the rune stones even though the `E` key is local input.

use threetone::cga::{CgaRay, CGA_RAY_T_EPSILON};
use threetone::environment_kit::{BuiltKitDynamic, EnvironmentKit, KitCollider, KitDynamicKind};
use threetone::ga::Motor;
use threetone::ga_scene::{GeometryId, Scene, SceneError, SceneHit, SceneQuery};
use threetone::net::PlayerState;
use threetone::third_person_camera::CameraState;

use crate::gfx::{dist_xz, normalize3, V3};

// ---------------------------------------------------------------------------
// Layout constants (shared with the mesh/texture builder)
// ---------------------------------------------------------------------------

/// Low ruined wall line of the reconstructed open courtyard (T-102A scene).
pub const WALL_CENTER: f32 = 8.45;
pub const POOL_CENTER: V3 = [0.0, 0.0, -2.4];
pub const POOL_RADIUS: f32 = 1.50;
/// Market/forge zone anchors (T-102A Composition v2: market right/rear, forge left/rear).
pub const MARKET_POS: V3 = [4.9, 0.0, 4.3];
pub const FORGE_POS: V3 = [-4.9, 0.0, 5.5];
/// Portal-column torches from the reconstructed scene.
pub const TORCHES: [V3; 2] = [[-2.12, 1.85, -6.92], [2.12, 1.85, -6.92]];
/// Open courtyard arena boundary hint for GA Vision / camera framing.
pub const ARENA_LIMIT: f32 = 8.4;
/// Half extent of the central paved `ArtbookPaving` plaza (3x3 tiles of 4 m at y=0).
pub const PLAZA_HALF_EXTENT: f32 = 6.0;

pub const LEVER_POS: V3 = [5.9, 0.0, -2.8];
pub const LEVER_PIVOT: V3 = [5.9, 1.05, -2.8];
pub const LEVER_ZONE_RADIUS: f32 = 1.55;

pub const GATE_X: f32 = 8.22;
pub const GATE_Z: f32 = -2.8;
pub const GATE_OPEN_LIFT: f32 = 2.35;

pub const CAT_FLAP_Z: f32 = -3.6;
pub const CAT_FLAP_ZONE: V3 = [-7.2, 0.0, CAT_FLAP_Z];
pub const CAT_FLAP_ZONE_RADIUS: f32 = 1.0;

/// Pedestal with the floating resonance bell (solid prop, off the walk line).
pub const BELL_POS: V3 = [-6.4, 0.0, -1.9];
/// Interaction spot in front of the bell where the Kitten channels the resonance.
pub const BELL_ZONE_CENTER: V3 = [-5.0, 0.0, -2.0];
pub const BELL_ZONE_RADIUS: f32 = 1.35;

pub const RUNE_POS: [V3; 3] = [[-5.8, 0.0, -5.8], [5.8, 0.0, -5.8], [0.0, 0.0, 5.9]];
pub const RUNE_RADIUS: f32 = 0.85;
pub const RUNE_LABELS: [&str; 3] = ["РУНА ЗАПАДА", "РУНА ВОСТОКА", "РУНА ЮГА"];

pub const BOOST_ZONE: V3 = [6.2, 0.0, 1.7];
pub const BOOST_ZONE_RADIUS: f32 = 1.55;
pub const BOOST_PLAYER_GAP: f32 = 1.7;
pub const BALCONY_POS: V3 = [7.45, 2.15, 1.7];

pub const BRAZIERS: [V3; 2] = [[-3.3, 0.0, -1.2], [3.3, 0.0, -1.2]];
pub const BRAZIER_FIRE_Y: f32 = 1.12;

pub const CRYSTAL_CENTER: V3 = [-6.4, 0.0, -4.6];
/// Height of the mirror-pool water surface (also the planar reflection plane).
pub const POOL_SURFACE_Y: f32 = 0.064;

pub const MAX_PULSES: usize = 6;
pub const PULSE_SPEED: f32 = 5.0;
/// A pulse cast at the resonance bell reaches every rune stone (the far north-east
/// rune is ~11.5 m from the bell zone; overlap begins at ~10.6 m). At 5 m/s the wave
/// takes ~2.1 s to cross the courtyard, which reads clearly in third person.
pub const PULSE_MAX_RADIUS: f32 = 12.0;
pub const PULSE_Y_OFFSET: f32 = 0.30;

/// Cat nook mini-location tunnel from the west cat flap into the courtyard.
/// Low passage: kitten (height 0.7 m) fits, knight (height 2.0 m) is blocked by the ceiling.
pub const BURROW_TUNNEL_MIN_X: f32 = -7.98;
pub const BURROW_TUNNEL_MAX_X: f32 = -5.25;
pub const BURROW_TUNNEL_MIN_Z: f32 = CAT_FLAP_Z - 0.74;
pub const BURROW_TUNNEL_MAX_Z: f32 = CAT_FLAP_Z + 0.74;
pub const BURROW_ROOM_MIN_X: f32 = -5.45;
pub const BURROW_ROOM_MAX_X: f32 = -5.25;
pub const BURROW_ROOM_MIN_Z: f32 = CAT_FLAP_Z - 0.75;
pub const BURROW_ROOM_MAX_Z: f32 = CAT_FLAP_Z + 0.75;
pub const BURROW_LATCH_POS: V3 = [-5.80, 0.0, CAT_FLAP_Z];
pub const BURROW_LATCH_RADIUS: f32 = 0.9;

// Geometry ids (stable, deterministic order).
pub const GEO_FLOOR: u32 = 0;
pub const GEO_KNIGHT: u32 = 1;
pub const GEO_KITTEN: u32 = 2;
pub const GEO_LEVER: u32 = 3;
pub const GEO_GATE: u32 = 4;
pub const GEO_PORTAL: u32 = 5;
pub const GEO_BELL: u32 = 6;
pub const GEO_CAT_FLAP: u32 = 7;
pub const GEO_RUNE_0: u32 = 8;
pub const GEO_RUNE_1: u32 = 9;
pub const GEO_RUNE_2: u32 = 10;
pub const GEO_BALCONY: u32 = 11;
pub const GEO_CRYSTALS: u32 = 12;
pub const GEO_BRAZIER_0: u32 = 13;
pub const GEO_BRAZIER_1: u32 = 14;
pub const GEO_CRATE: u32 = 15;
pub const GEO_BARREL: u32 = 16;
pub const GEO_DUMMY: u32 = 17;
pub const GEO_MARKET: u32 = 18;
pub const GEO_FORGE: u32 = 19;
pub const GEO_TORCH_0: u32 = 20;
pub const GEO_TORCH_1: u32 = 21;

// ---------------------------------------------------------------------------
// Targets and queries
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetKind {
    Floor,
    Knight,
    Kitten,
    Lever,
    Gate,
    Portal,
    Bell,
    CatFlap,
    RuneStone(usize),
    Balcony,
    Crystals,
    Brazier(usize),
    Crate,
    Barrel,
    Dummy,
    Market,
    Forge,
    Torch(usize),
}

impl TargetKind {
    #[must_use]
    pub fn is_interactive(self) -> bool {
        matches!(
            self,
            Self::Lever
                | Self::Gate
                | Self::Portal
                | Self::Bell
                | Self::CatFlap
                | Self::RuneStone(_)
                | Self::Balcony
        )
    }
}

#[derive(Clone, Debug)]
pub struct SceneTarget {
    pub id: GeometryId,
    pub kind: TargetKind,
    pub label: &'static str,
    pub anchor: V3,
    pub radius: f32,
    pub color: V3,
    /// Whether GA Vision draws a local axis triad at the anchor.
    pub show_axes: bool,
}

#[derive(Clone, Debug)]
pub struct GaZone {
    pub center: V3,
    pub radius: f32,
    pub color: V3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HitInfo {
    pub id: GeometryId,
    pub kind: TargetKind,
    pub label: &'static str,
    pub t: f32,
    pub point: V3,
    pub normal: V3,
}

pub struct GameplayScene {
    pub scene: Scene,
    pub camera_scene: Scene,
    pub targets: Vec<SceneTarget>,
    pub zones: Vec<GaZone>,
    camera_gate_open: bool,
    camera_gate_proxies: Vec<(GeometryId, V3, f32)>,
}

fn rgb_hex(hex: u32) -> V3 {
    crate::gfx::hex_rgb(hex)
}

fn add_target(
    scene: &mut Scene,
    targets: &mut Vec<SceneTarget>,
    id: u32,
    kind: TargetKind,
    label: &'static str,
    anchor: V3,
    radius: f32,
    color: V3,
    show_axes: bool,
) -> Result<(), String> {
    let gid = GeometryId(id);
    let pose = Motor::translation(anchor[0], anchor[1], anchor[2])
        .map_err(|error| format!("поза цели {label}: {error}"))?;
    scene
        .add_sphere(gid, pose, radius)
        .map_err(|error| format!("GA-сцена, цель {label}: {error}"))?;
    targets.push(SceneTarget {
        id: gid,
        kind,
        label,
        anchor,
        radius,
        color,
        show_axes,
    });
    Ok(())
}

fn add_camera_proxy(scene: &mut Scene, index: &mut u32, center: V3, radius: f32) -> GeometryId {
    let gid = GeometryId(*index);
    *index += 1;
    if let Ok(pose) = Motor::translation(center[0], center[1], center[2]) {
        let _ = scene.add_sphere(gid, pose, radius);
    }
    gid
}

/// Place overlapping camera proxy spheres along a rotated wall footprint.
#[allow(clippy::too_many_arguments)]
fn add_camera_wall(
    scene: &mut Scene,
    index: &mut u32,
    center: [f32; 2],
    yaw: f32,
    length: f32,
    height: f32,
    radius: f32,
) {
    if !center.iter().all(|value| value.is_finite())
        || !yaw.is_finite()
        || !length.is_finite()
        || !height.is_finite()
        || !radius.is_finite()
        || length <= 0.0
        || height <= 0.0
        || radius <= 0.0
    {
        return;
    }
    let (sin_y, cos_y) = yaw.sin_cos();
    let cols = ((length / (radius * 1.25)).ceil() as usize).max(2);
    let rows = ((height / (radius * 2.0)).ceil() as usize).max(1);
    for row in 0..rows {
        let y = height * (row as f32 + 0.5) / rows as f32;
        for col in 0..cols {
            let t = -length * 0.5 + length * col as f32 / (cols - 1) as f32;
            let x = center[0] + cos_y * t;
            let z = center[1] - sin_y * t;
            add_camera_proxy(scene, index, [x, y, z], radius);
        }
    }
}

/// Cover a rotated box footprint `(half_x, half_z)` and vertical range
/// `[base_y, base_y + height]` with overlapping proxy spheres kept inside the
/// object's player-collision bounds.
#[allow(clippy::too_many_arguments)]
fn add_camera_box_grid(
    scene: &mut Scene,
    index: &mut u32,
    center: V3,
    yaw: f32,
    half_x: f32,
    half_z: f32,
    base_y: f32,
    height: f32,
    radius: f32,
) {
    if !center.iter().all(|value| value.is_finite())
        || !yaw.is_finite()
        || !half_x.is_finite()
        || !half_z.is_finite()
        || !base_y.is_finite()
        || !height.is_finite()
        || !radius.is_finite()
        || half_x < 0.0
        || half_z < 0.0
        || height <= 0.0
        || radius <= 0.0
    {
        return;
    }
    let (sin_y, cos_y) = yaw.sin_cos();
    let inset = radius * 0.35;
    let axis_positions = |half: f32| -> Vec<f32> {
        let extent = (half - inset).max(0.0);
        if extent <= 1.0e-5 {
            return vec![0.0];
        }
        let count = ((2.0 * extent) / (radius * 1.4)).ceil() as usize + 1;
        (0..count)
            .map(|i| -extent + 2.0 * extent * i as f32 / (count - 1).max(1) as f32)
            .collect()
    };
    let xs = axis_positions(half_x);
    let zs = axis_positions(half_z);
    let mid_y = base_y + height * 0.5;
    let y_extent = (height * 0.5 - inset).max(0.0);
    let row_count = if y_extent <= 1.0e-5 {
        1
    } else {
        ((2.0 * y_extent) / (radius * 1.4)).ceil() as usize + 1
    };
    for row in 0..row_count {
        let y = if row_count == 1 {
            mid_y
        } else {
            mid_y - y_extent + 2.0 * y_extent * row as f32 / (row_count - 1) as f32
        };
        for &lx in &xs {
            for &lz in &zs {
                let x = center[0] + cos_y * lx + sin_y * lz;
                let z = center[2] - sin_y * lx + cos_y * lz;
                add_camera_proxy(scene, index, [x, y, z], radius);
            }
        }
    }
}

/// Deterministic proxy sphere grid for the closed heavy gate plane.
fn gate_camera_proxy_points() -> Vec<(V3, f32)> {
    let radius = 0.42_f32;
    let mut points = Vec::new();
    for y in [0.45_f32, 1.15, 1.85, 2.45] {
        for lx in [-1.15_f32, -0.58, 0.0, 0.58, 1.15] {
            points.push(([8.15, y, GATE_Z - lx], radius));
        }
    }
    points
}

impl GameplayScene {
    pub fn build() -> Result<Self, String> {
        let mut scene = Scene::new();
        // Floor plane y = 0 for ray hits and GA Vision hover points.
        scene
            .add_plane(
                GeometryId(GEO_FLOOR),
                Motor::identity(),
                [0.0, 1.0, 0.0],
                0.0,
            )
            .map_err(|error| format!("GA-сцена, пол: {error}"))?;
        let mut targets = Vec::new();
        let teal = rgb_hex(0x0077_E5CE);
        let gold = rgb_hex(0x00FF_D27A);
        let pink = rgb_hex(0x00F3_9DBA);
        let steel = rgb_hex(0x008F_B4FF);
        let silver = rgb_hex(0x00C5_CFD2);
        let warm = rgb_hex(0x00FF_9A52);
        let stone = rgb_hex(0x009A_A6B8);
        targets.push(SceneTarget {
            id: GeometryId(GEO_FLOOR),
            kind: TargetKind::Floor,
            label: "ПОЛ ДВОРА",
            anchor: [0.0, 0.0, 0.0],
            radius: 0.0,
            color: stone,
            show_axes: false,
        });

        add_target(
            &mut scene,
            &mut targets,
            GEO_KNIGHT,
            TargetKind::Knight,
            "РЫЦАРЬ",
            [-1.5, 1.0, 0.0],
            0.52,
            steel,
            true,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_KITTEN,
            TargetKind::Kitten,
            "КОТЁНОК",
            [1.5, 0.25, 0.0],
            0.30,
            pink,
            true,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_LEVER,
            TargetKind::Lever,
            "РЫЧАГ",
            [LEVER_POS[0] - 0.25, 1.25, LEVER_POS[2]],
            0.62,
            gold,
            true,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_GATE,
            TargetKind::Gate,
            "ВОРОТА",
            [GATE_X, 1.35, GATE_Z],
            1.35,
            gold,
            true,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_PORTAL,
            TargetKind::Portal,
            "ДРЕВНИЙ ПРОХОД",
            [0.0, 1.8, -7.45],
            1.85,
            teal,
            true,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_BELL,
            TargetKind::Bell,
            "КОЛОКОЛЬЧИК",
            [BELL_POS[0], 1.15, BELL_POS[2]],
            0.52,
            teal,
            true,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_CAT_FLAP,
            TargetKind::CatFlap,
            "КОШАЧИЙ ЛАЗ",
            [-8.05, 0.36, CAT_FLAP_Z],
            0.48,
            silver,
            true,
        )?;
        for (i, pos) in RUNE_POS.iter().enumerate() {
            let id = match i {
                0 => GEO_RUNE_0,
                1 => GEO_RUNE_1,
                _ => GEO_RUNE_2,
            };
            add_target(
                &mut scene,
                &mut targets,
                id,
                TargetKind::RuneStone(i),
                RUNE_LABELS[i],
                [pos[0], 1.0, pos[2]],
                RUNE_RADIUS,
                teal,
                true,
            )?;
        }
        add_target(
            &mut scene,
            &mut targets,
            GEO_BALCONY,
            TargetKind::Balcony,
            "УСТУП (ПЛЕЧО)",
            [BALCONY_POS[0] - 0.15, 2.35, BALCONY_POS[2]],
            1.05,
            gold,
            true,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_CRYSTALS,
            TargetKind::Crystals,
            "КРИСТАЛЛЫ ЛИОРА",
            [CRYSTAL_CENTER[0] + 0.1, 0.95, CRYSTAL_CENTER[2]],
            1.05,
            teal,
            true,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_BRAZIER_0,
            TargetKind::Brazier(0),
            "ЖАРОВНЯ ЗАПАД",
            [BRAZIERS[0][0], 1.05, BRAZIERS[0][2]],
            0.62,
            warm,
            false,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_BRAZIER_1,
            TargetKind::Brazier(1),
            "ЖАРОВНЯ ВОСТОК",
            [BRAZIERS[1][0], 1.05, BRAZIERS[1][2]],
            0.62,
            warm,
            false,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_CRATE,
            TargetKind::Crate,
            "ЯЩИКИ",
            [6.2, 0.45, 5.8],
            0.85,
            stone,
            false,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_BARREL,
            TargetKind::Barrel,
            "БОЧКИ",
            [5.3, 0.42, 6.4],
            0.62,
            stone,
            false,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_DUMMY,
            TargetKind::Dummy,
            "МАНЕКЕН",
            [-2.8, 1.05, 5.3],
            0.68,
            stone,
            true,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_MARKET,
            TargetKind::Market,
            "РЫНОК",
            [MARKET_POS[0], 1.25, MARKET_POS[2]],
            1.55,
            warm,
            false,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_FORGE,
            TargetKind::Forge,
            "КУЗНИЦА",
            [FORGE_POS[0], 1.25, FORGE_POS[2]],
            1.55,
            warm,
            false,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_TORCH_0,
            TargetKind::Torch(0),
            "ФАКЕЛ ЗАПАД",
            [TORCHES[0][0], TORCHES[0][1] + 0.35, TORCHES[0][2]],
            0.42,
            warm,
            false,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_TORCH_1,
            TargetKind::Torch(1),
            "ФАКЕЛ ВОСТОК",
            [TORCHES[1][0], TORCHES[1][1] + 0.35, TORCHES[1][2]],
            0.42,
            warm,
            false,
        )?;

        let zones = vec![
            GaZone {
                center: [LEVER_POS[0], 0.03, LEVER_POS[2]],
                radius: LEVER_ZONE_RADIUS,
                color: gold,
            },
            GaZone {
                center: [CAT_FLAP_ZONE[0], 0.03, CAT_FLAP_ZONE[2]],
                radius: CAT_FLAP_ZONE_RADIUS,
                color: silver,
            },
            GaZone {
                center: [BELL_ZONE_CENTER[0], 0.03, BELL_ZONE_CENTER[2]],
                radius: BELL_ZONE_RADIUS,
                color: teal,
            },
            GaZone {
                center: [BOOST_ZONE[0], 0.03, BOOST_ZONE[2]],
                radius: BOOST_ZONE_RADIUS,
                color: pink,
            },
            GaZone {
                center: [0.0, 0.03, -7.0],
                radius: 1.9,
                color: teal,
            },
            GaZone {
                center: [BURROW_LATCH_POS[0], 0.03, BURROW_LATCH_POS[2]],
                radius: BURROW_LATCH_RADIUS,
                color: teal,
            },
        ];

        // Camera collider proxies approximated from the current T-132/T-154 scene
        // layout (low perimeter walls, central portal, gatehouse/gate, market,
        // forge, terraces, Lior corner and props). Spheres stay inside each
        // object's player-collision footprint so the player pivot never starts
        // inside a proxy; a floor plane keeps the camera above ground.
        let mut camera_scene = Scene::new();
        camera_scene
            .add_plane(GeometryId(0), Motor::identity(), [0.0, 1.0, 0.0], 0.0)
            .map_err(|error| format!("камера, пол: {error}"))?;
        let mut proxy_id = 1u32;
        let wall_radius = 0.45_f32;
        // Perimeter low walls: (center x/z, yaw, length, height).
        let walls = [
            (
                [-8.45_f32, -6.4_f32],
                std::f32::consts::FRAC_PI_2,
                3.8_f32,
                1.28_f32,
            ),
            ([-8.45, 1.2], std::f32::consts::FRAC_PI_2, 4.0, 1.85),
            ([-8.45, 6.6], std::f32::consts::FRAC_PI_2, 3.2, 1.72),
            ([8.45, -5.8], std::f32::consts::FRAC_PI_2, 3.8, 1.28),
            ([8.45, -0.2], std::f32::consts::FRAC_PI_2, 3.6, 1.67),
            ([8.45, 5.8], std::f32::consts::FRAC_PI_2, 3.2, 1.08),
            ([-5.6, 8.5], 0.0, 3.4, 1.57),
            ([5.6, 8.5], 0.0, 3.4, 1.15),
            ([6.7, 7.3], -0.55, 2.48, 1.15),
            ([2.9, 8.15], 0.15, 2.8, 1.51),
        ];
        for (center, yaw, length, height) in walls {
            add_camera_wall(
                &mut camera_scene,
                &mut proxy_id,
                center,
                yaw,
                length,
                height,
                wall_radius,
            );
        }
        // Terraces (solid masonry tiers).
        add_camera_box_grid(
            &mut camera_scene,
            &mut proxy_id,
            [4.4, 0.0, 7.4],
            0.25,
            1.22,
            0.94,
            0.0,
            0.8,
            0.42,
        );
        add_camera_box_grid(
            &mut camera_scene,
            &mut proxy_id,
            [-8.8, 0.0, 8.0],
            -0.35,
            1.16,
            0.88,
            0.0,
            0.8,
            0.42,
        );
        add_camera_box_grid(
            &mut camera_scene,
            &mut proxy_id,
            [-7.6, 0.0, -10.8],
            0.0,
            1.33,
            1.01,
            0.0,
            0.85,
            0.45,
        );
        add_camera_box_grid(
            &mut camera_scene,
            &mut proxy_id,
            [7.8, 0.0, -11.2],
            0.0,
            1.33,
            1.01,
            0.0,
            0.85,
            0.45,
        );
        // Central portal: two piers leave the central arch passage open; lintel top.
        for sx in [-1.0_f32, 1.0] {
            for y in [0.65_f32, 1.35, 2.05, 2.75] {
                add_camera_proxy(&mut camera_scene, &mut proxy_id, [sx * 2.1, y, -7.45], 0.62);
            }
        }
        add_camera_proxy(&mut camera_scene, &mut proxy_id, [0.0, 3.45, -7.45], 0.85);
        // Market and forge (rotated per scene).
        add_camera_box_grid(
            &mut camera_scene,
            &mut proxy_id,
            [4.9, 0.0, 4.3],
            -2.65,
            1.29,
            0.84,
            0.0,
            2.24,
            0.52,
        );
        add_camera_box_grid(
            &mut camera_scene,
            &mut proxy_id,
            [-4.9, 0.0, 5.5],
            std::f32::consts::PI,
            1.20,
            0.85,
            0.0,
            3.05,
            0.52,
        );
        // Balcony platform/rails (open underneath).
        add_camera_box_grid(
            &mut camera_scene,
            &mut proxy_id,
            [7.3, 0.0, 1.7],
            -std::f32::consts::FRAC_PI_2,
            0.97,
            1.10,
            1.55,
            1.25,
            0.45,
        );
        // Lior corner buildings and props.
        add_camera_box_grid(
            &mut camera_scene,
            &mut proxy_id,
            [-5.6, 0.0, 0.4],
            0.0,
            1.08,
            0.56,
            0.0,
            2.1,
            0.45,
        );
        add_camera_box_grid(
            &mut camera_scene,
            &mut proxy_id,
            [-5.6, 0.0, 2.4],
            0.0,
            1.10,
            0.68,
            0.0,
            2.0,
            0.45,
        );
        add_camera_box_grid(
            &mut camera_scene,
            &mut proxy_id,
            [-7.2, 0.0, 4.4],
            0.0,
            0.98,
            0.80,
            0.0,
            3.7,
            0.48,
        );
        for y in [0.55_f32, 1.35, 2.15] {
            add_camera_proxy(&mut camera_scene, &mut proxy_id, [-7.4, y, 0.2], 0.32);
        }
        add_camera_proxy(&mut camera_scene, &mut proxy_id, [-6.4, 0.85, -4.6], 0.85);
        add_camera_proxy(&mut camera_scene, &mut proxy_id, [-6.4, 1.15, -1.9], 0.58);
        // Mirror pool basin (catches low camera dips) and north bridge deck.
        add_camera_proxy(&mut camera_scene, &mut proxy_id, [0.0, 0.2, -2.4], 1.25);
        for x in [-1.2_f32, 0.0, 1.2] {
            add_camera_proxy(&mut camera_scene, &mut proxy_id, [x, 0.35, -6.15], 0.35);
        }
        // Props: braziers, lamps, portal torches, lever, signposts, well, fountain.
        for pos in BRAZIERS {
            add_camera_proxy(
                &mut camera_scene,
                &mut proxy_id,
                [pos[0], 0.65, pos[2]],
                0.55,
            );
        }
        for pos in [[-4.4_f32, -5.6_f32], [4.4, -5.6], [-3.4, 4.4], [4.0, 2.8]] {
            for y in [0.55_f32, 1.4] {
                add_camera_proxy(&mut camera_scene, &mut proxy_id, [pos[0], y, pos[1]], 0.28);
            }
        }
        for pos in TORCHES {
            add_camera_proxy(
                &mut camera_scene,
                &mut proxy_id,
                [pos[0], pos[1] - 0.25, pos[2]],
                0.28,
            );
        }
        add_camera_proxy(
            &mut camera_scene,
            &mut proxy_id,
            [LEVER_POS[0], 1.0, LEVER_POS[2]],
            0.55,
        );
        add_camera_proxy(&mut camera_scene, &mut proxy_id, [3.1, 1.1, 5.8], 0.28);
        add_camera_proxy(&mut camera_scene, &mut proxy_id, [-2.8, 1.0, 5.3], 0.42);
        add_camera_proxy(&mut camera_scene, &mut proxy_id, [2.2, 0.55, 6.7], 0.80);
        add_camera_proxy(&mut camera_scene, &mut proxy_id, [6.2, 0.55, 5.8], 0.72);
        add_camera_proxy(&mut camera_scene, &mut proxy_id, [5.3, 0.45, 6.4], 0.68);
        add_camera_proxy(&mut camera_scene, &mut proxy_id, [-3.8, 0.45, 1.5], 0.52);
        add_camera_proxy(&mut camera_scene, &mut proxy_id, [7.3, 0.55, 7.5], 0.72);
        add_camera_proxy(&mut camera_scene, &mut proxy_id, [6.4, 0.4, -6.0], 0.85);
        // Outer tower silhouettes (camera can orbit near outer walls).
        add_camera_proxy(&mut camera_scene, &mut proxy_id, [-12.4, 5.0, -9.2], 2.6);
        add_camera_proxy(&mut camera_scene, &mut proxy_id, [12.8, 5.0, -9.4], 2.6);
        // Dynamic heavy gate proxies (closed = solid, open = removed).
        let mut gate_proxies = Vec::new();
        for (center, radius) in gate_camera_proxy_points() {
            let id = add_camera_proxy(&mut camera_scene, &mut proxy_id, center, radius);
            gate_proxies.push((id, center, radius));
        }

        Ok(Self {
            scene,
            camera_scene,
            targets,
            zones,
            camera_gate_open: false,
            camera_gate_proxies: gate_proxies,
        })
    }

    /// Synchronize the camera-only gate proxies with the gameplay gate state.
    /// Closed gates block the third-person camera; open gates leave the passage
    /// free (and the same proxy ids are restored deterministically on close).
    pub fn set_camera_gate_open(&mut self, open: bool) -> Result<(), String> {
        if self.camera_gate_open == open {
            return Ok(());
        }
        if open {
            for &(id, _, _) in &self.camera_gate_proxies {
                self.camera_scene
                    .remove(id)
                    .map_err(|error| format!("камера, открытие ворот: {error}"))?;
            }
        } else {
            for &(id, center, radius) in &self.camera_gate_proxies {
                let pose = Motor::translation(center[0], center[1], center[2])
                    .map_err(|error| format!("камера, ворота: {error}"))?;
                self.camera_scene
                    .add_sphere(id, pose, radius)
                    .map_err(|error| format!("камера, закрытие ворот: {error}"))?;
            }
        }
        self.camera_gate_open = open;
        Ok(())
    }

    #[must_use]
    pub fn target(&self, id: GeometryId) -> Option<&SceneTarget> {
        self.targets.iter().find(|t| t.id == id)
    }

    fn update_pose(&mut self, id: GeometryId, position: V3) -> Result<(), String> {
        if !position.iter().all(|v| v.is_finite()) {
            return Err("некорректная позиция динамической цели GA-сцены".into());
        }
        let pose = Motor::translation(position[0], position[1], position[2])
            .map_err(|error| format!("поза динамической цели: {error}"))?;
        self.scene
            .update_pose(id, pose)
            .map_err(|error| format!("обновление GA-сцены: {error}"))?;
        Ok(())
    }

    /// Update dynamic sphere poses (players, lever handle) from authoritative state.
    pub fn update_dynamic(
        &mut self,
        knight_pos: V3,
        kitten_pos: V3,
        lever_t: f32,
        gate_t: f32,
    ) -> Result<(), String> {
        let knight_y = knight_pos[1];
        self.update_pose(
            GeometryId(GEO_KNIGHT),
            [knight_pos[0], knight_y + 1.0, knight_pos[2]],
        )?;
        self.update_pose(
            GeometryId(GEO_KITTEN),
            [kitten_pos[0], kitten_pos[1] + 0.25, kitten_pos[2]],
        )?;
        let angle = lever_angle(lever_t);
        let arm = 0.92_f32;
        let handle_x = LEVER_PIVOT[0] - angle.sin() * arm;
        let handle_y = LEVER_PIVOT[1] + angle.cos() * arm;
        self.update_pose(GeometryId(GEO_LEVER), [handle_x, handle_y, LEVER_PIVOT[2]])?;
        self.update_pose(
            GeometryId(GEO_GATE),
            [GATE_X, 1.35 + gate_t * GATE_OPEN_LIFT * 0.5, GATE_Z],
        )?;
        if let Some(target) = self
            .targets
            .iter_mut()
            .find(|t| t.id == GeometryId(GEO_KNIGHT))
        {
            target.anchor = [knight_pos[0], knight_y + 1.0, knight_pos[2]];
        }
        if let Some(target) = self
            .targets
            .iter_mut()
            .find(|t| t.id == GeometryId(GEO_KITTEN))
        {
            target.anchor = [kitten_pos[0], kitten_pos[1] + 0.25, kitten_pos[2]];
        }
        if let Some(target) = self
            .targets
            .iter_mut()
            .find(|t| t.id == GeometryId(GEO_LEVER))
        {
            target.anchor = [handle_x, handle_y, LEVER_PIVOT[2]];
        }
        Ok(())
    }

    pub fn nearest_hit(
        &self,
        ray: &CgaRay,
        max_distance: f32,
    ) -> Result<Option<HitInfo>, SceneError> {
        let query = SceneQuery::new(&self.scene);
        let origin = ray.origin();
        // Forward-only hits; a target sphere surrounding the ray origin (e.g. a
        // third-person camera inside the large Portal/Market target volume) must
        // not produce a bogus "hit behind/around the camera" on its far side.
        for hit in query.ray_intersect(ray)? {
            if !hit.t.is_finite() || hit.t <= CGA_RAY_T_EPSILON || hit.t > max_distance {
                continue;
            }
            if let Some(target) = self.target(hit.id) {
                if target.radius > 0.0 {
                    let dx = origin[0] - target.anchor[0];
                    let dy = origin[1] - target.anchor[1];
                    let dz = origin[2] - target.anchor[2];
                    if dx * dx + dy * dy + dz * dz < target.radius * target.radius {
                        continue;
                    }
                }
            }
            if let Some(info) = self.hit_info(&hit) {
                return Ok(Some(info));
            }
        }
        Ok(None)
    }

    fn hit_info(&self, hit: &SceneHit) -> Option<HitInfo> {
        let target = self.target(hit.id)?;
        Some(HitInfo {
            id: hit.id,
            kind: target.kind,
            label: target.label,
            t: hit.t,
            point: hit.point,
            normal: hit.normal,
        })
    }

    /// Analytic CGA sphere-overlap query for the resonance wave front.
    pub fn sphere_overlap(&self, center: V3, radius: f32) -> Result<Vec<GeometryId>, SceneError> {
        SceneQuery::new(&self.scene).sphere_overlap(center, radius)
    }
}

/// Screen-space ray from a [`CharacterCamera`] state through the cursor position.
pub fn cursor_ray(
    camera: &CameraState,
    cursor_px: (f64, f64),
    width: f64,
    height: f64,
) -> Result<CgaRay, String> {
    if !cursor_px.0.is_finite()
        || !cursor_px.1.is_finite()
        || !width.is_finite()
        || !height.is_finite()
        || width <= 0.0
        || height <= 0.0
    {
        return Err("некорректные координаты курсора/окна".into());
    }
    let forward = normalize3([
        camera.target[0] - camera.eye[0],
        camera.target[1] - camera.eye[1],
        camera.target[2] - camera.eye[2],
    ]);
    let right_raw = [
        forward[1] * camera.up[2] - forward[2] * camera.up[1],
        forward[2] * camera.up[0] - forward[0] * camera.up[2],
        forward[0] * camera.up[1] - forward[1] * camera.up[0],
    ];
    let right = normalize3(right_raw);
    let up = normalize3([
        right[1] * forward[2] - right[2] * forward[1],
        right[2] * forward[0] - right[0] * forward[2],
        right[0] * forward[1] - right[1] * forward[0],
    ]);
    let ndc_x = ((cursor_px.0 / width) * 2.0 - 1.0).clamp(-1.0, 1.0);
    let ndc_y = (1.0 - (cursor_px.1 / height) * 2.0).clamp(-1.0, 1.0);
    let aspect = (width / height) as f32;
    let fov = if camera.fov_y_degrees.is_finite() {
        camera.fov_y_degrees.clamp(10.0, 170.0).to_radians()
    } else {
        1.0
    };
    let tan_half = (fov * 0.5).tan();
    let mut dir = [0.0_f32; 3];
    for i in 0..3 {
        dir[i] = forward[i]
            + right[i] * ndc_x as f32 * aspect * tan_half
            + up[i] * ndc_y as f32 * tan_half;
    }
    let dir = normalize3(dir);
    CgaRay::new(camera.eye, dir).map_err(|error| format!("луч камеры: {error}"))
}

// ---------------------------------------------------------------------------
// Cooperative mechanisms
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum WorldEvent {
    PulseStarted { slot: u8 },
    PulseHitRune { index: usize },
    RuneLit { index: usize },
    LeverEngaged,
    LeverReleased,
    LatchUnlocked,
    FlapOpened,
    FlapClosed,
    GateOpened,
    GateClosed,
    PortalActivated,
    PortalDeactivated,
    BoostTriggered,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Pulse {
    pub origin: V3,
    pub age: f32,
    pub speed: f32,
    pub max_radius: f32,
    pub slot: u8,
    pub hit_rune: [bool; 3],
}

impl Pulse {
    #[must_use]
    pub fn radius(&self) -> f32 {
        (self.age * self.speed).min(self.max_radius)
    }

    #[must_use]
    pub fn alive(&self) -> bool {
        self.age * self.speed < self.max_radius && self.age < 3.5
    }

    #[must_use]
    pub fn fade(&self) -> f32 {
        (self.age * self.speed / self.max_radius).clamp(0.0, 1.0)
    }
}

#[derive(Clone, Debug)]
pub struct WorldState {
    pub time: f32,
    pub runes_lit: [bool; 3],
    pub rune_flash: [f32; 3],
    pub energy: f32,
    pub bridge_t: f32,
    pub gate_t: f32,
    pub portal_t: f32,
    pub lever_t: f32,
    pub flap_t: f32,
    pub boost_flash: f32,
    pub crystal_boost: f32,
    pub lever_engaged: bool,
    pub flap_open: bool,
    pub latch_unlocked: bool,
    pub gate_open: bool,
    pub portal_active: bool,
    pub boost_lit: bool,
    pub pulses: Vec<Pulse>,
    pub pulses_spawned: u32,
    pub rune_hits: u32,
}

impl Default for WorldState {
    fn default() -> Self {
        Self {
            time: 0.0,
            runes_lit: [false; 3],
            rune_flash: [0.0; 3],
            energy: 0.0,
            bridge_t: 0.0,
            gate_t: 0.0,
            portal_t: 0.0,
            lever_t: 0.0,
            flap_t: 0.0,
            boost_flash: 0.0,
            crystal_boost: 0.0,
            lever_engaged: false,
            flap_open: false,
            latch_unlocked: false,
            gate_open: false,
            portal_active: false,
            boost_lit: false,
            pulses: Vec::new(),
            pulses_spawned: 0,
            rune_hits: 0,
        }
    }
}

#[must_use]
pub fn lever_angle(lever_t: f32) -> f32 {
    let t = lever_t.clamp(0.0, 1.0);
    -0.52 + 1.18 * t
}

#[must_use]
pub fn in_zone_xz(pos: V3, center: V3, radius: f32) -> bool {
    dist_xz(pos, center) <= radius
}

fn approach(current: f32, target: f32, max_delta: f32) -> f32 {
    if max_delta <= 0.0 || !max_delta.is_finite() {
        return current;
    }
    let diff = target - current;
    if diff.abs() <= max_delta {
        target
    } else {
        current + diff.signum() * max_delta
    }
}

impl WorldState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn runes_count(&self) -> usize {
        self.runes_lit.iter().filter(|lit| **lit).count()
    }

    #[must_use]
    pub fn all_runes_lit(&self) -> bool {
        self.runes_lit.iter().all(|lit| *lit)
    }

    #[must_use]
    pub fn portal_glow(&self) -> f32 {
        let runes = self.energy * 0.35;
        runes.max(self.portal_t)
    }

    /// Start an expanding CGA resonance pulse.
    pub fn trigger_resonance(&mut self, slot: u8, origin: V3) -> Result<(), String> {
        if !origin.iter().all(|v| v.is_finite()) {
            return Err("некорректный источник резонанса".into());
        }
        if self.pulses.len() >= MAX_PULSES {
            self.pulses.remove(0);
        }
        self.pulses.push(Pulse {
            origin,
            age: 0.0,
            speed: PULSE_SPEED,
            max_radius: PULSE_MAX_RADIUS,
            slot,
            hit_rune: [false; 3],
        });
        self.pulses_spawned = self.pulses_spawned.saturating_add(1);
        Ok(())
    }

    /// Unlocks the burrow latch when the Kitten performs the action in the burrow zone.
    #[must_use]
    pub fn try_unlock_latch(&mut self, slot: u8, position: V3) -> bool {
        if self.latch_unlocked || slot != 1 {
            return false;
        }
        if !position.iter().all(|v| v.is_finite()) {
            return false;
        }
        let in_burrow = in_zone_xz(position, CAT_FLAP_ZONE, CAT_FLAP_ZONE_RADIUS)
            || in_zone_xz(position, BURROW_LATCH_POS, BURROW_LATCH_RADIUS);
        if !in_burrow {
            return false;
        }
        self.latch_unlocked = true;
        true
    }

    /// Advance the world by a deterministic frame step and return emitted events.
    pub fn update(
        &mut self,
        delta_seconds: f32,
        knight: &PlayerState,
        kitten: &PlayerState,
        scene: &mut GameplayScene,
    ) -> Result<Vec<WorldEvent>, String> {
        let dt = if delta_seconds.is_finite() && delta_seconds > 0.0 {
            delta_seconds.min(0.25)
        } else {
            0.0
        };
        if !knight.position.iter().all(|v| v.is_finite())
            || !kitten.position.iter().all(|v| v.is_finite())
        {
            return Err("некорректная позиция игрока в мире".into());
        }
        self.time += dt;

        let mut events = Vec::new();

        // --- Lever (Knight holds it) -------------------------------------
        let lever_now = in_zone_xz(knight.position, LEVER_POS, LEVER_ZONE_RADIUS);
        if lever_now != self.lever_engaged {
            events.push(if lever_now {
                WorldEvent::LeverEngaged
            } else {
                WorldEvent::LeverReleased
            });
            self.lever_engaged = lever_now;
        }

        // --- Cat flap / burrow (Kitten can squeeze through) ----
        let flap_now = in_zone_xz(kitten.position, CAT_FLAP_ZONE, CAT_FLAP_ZONE_RADIUS)
            || in_zone_xz(kitten.position, BURROW_LATCH_POS, BURROW_LATCH_RADIUS);
        if flap_now != self.flap_open {
            events.push(if flap_now {
                WorldEvent::FlapOpened
            } else {
                WorldEvent::FlapClosed
            });
            self.flap_open = flap_now;
        }

        // --- Balcony boost (Knight + jumping Kitten in the boost zone) ---
        if !self.boost_lit
            && in_zone_xz(knight.position, BOOST_ZONE, BOOST_ZONE_RADIUS)
            && in_zone_xz(kitten.position, knight.position, BOOST_PLAYER_GAP)
            && !kitten.grounded
            && kitten.velocity_y > 0.5
        {
            self.boost_lit = true;
            self.boost_flash = 1.0;
            events.push(WorldEvent::BoostTriggered);
        }

        // --- Expanding CGA resonance pulses ------------------------------
        for pulse in &mut self.pulses {
            pulse.age += dt;
            let radius = pulse.radius();
            let hits = scene
                .sphere_overlap(pulse.origin, radius)
                .map_err(|error| format!("CGA-запрос резонанса: {error}"))?;
            for gid in hits {
                let Some(target) = scene.target(gid) else {
                    continue;
                };
                if let TargetKind::RuneStone(index) = target.kind {
                    if index < 3 && !pulse.hit_rune[index] {
                        pulse.hit_rune[index] = true;
                        if !self.runes_lit[index] {
                            self.runes_lit[index] = true;
                            self.rune_flash[index] = 1.0;
                            self.rune_hits = self.rune_hits.saturating_add(1);
                            events.push(WorldEvent::PulseHitRune { index });
                            events.push(WorldEvent::RuneLit { index });
                        }
                    }
                }
            }
        }
        self.pulses.retain(Pulse::alive);

        // --- Timers and latched targets ----------------------------------
        for flash in &mut self.rune_flash {
            *flash = (*flash - dt * 1.4).max(0.0);
        }
        self.boost_flash = (self.boost_flash - dt * 0.9).max(0.0);
        let lit_count = self.runes_count();
        self.energy = lit_count as f32 / 3.0;

        let lever_target = if self.lever_engaged { 1.0 } else { 0.0 };
        self.lever_t = approach(self.lever_t, lever_target, 3.2 * dt);
        let flap_target = if self.latch_unlocked { 1.0 } else { 0.0 };
        self.flap_t = approach(self.flap_t, flap_target, 4.5 * dt);
        self.bridge_t = approach(self.bridge_t, self.energy, 0.85 * dt);

        let gate_target = if self.lever_engaged && self.latch_unlocked {
            1.0
        } else {
            0.0
        };
        self.gate_t = approach(self.gate_t, gate_target, 2.4 * dt);
        let gate_open_now = self.gate_t >= 0.98;
        if gate_open_now != self.gate_open {
            events.push(if gate_open_now {
                WorldEvent::GateOpened
            } else {
                WorldEvent::GateClosed
            });
            self.gate_open = gate_open_now;
        }

        let portal_now = self.all_runes_lit() && self.gate_t >= 0.8;
        if portal_now != self.portal_active {
            events.push(if portal_now {
                WorldEvent::PortalActivated
            } else {
                WorldEvent::PortalDeactivated
            });
            self.portal_active = portal_now;
        }
        let portal_target = if self.portal_active { 1.0 } else { 0.0 };
        self.portal_t = approach(self.portal_t, portal_target, 1.8 * dt);

        let boost_part = if self.boost_lit { 0.25 } else { 0.0 };
        self.crystal_boost =
            (self.energy * 0.55 + self.portal_t * 0.45 + boost_part).clamp(0.0, 1.0);

        // Keep dynamic GA spheres in sync with the authoritative players.
        scene.update_dynamic(knight.position, kitten.position, self.lever_t, self.gate_t)?;
        Ok(events)
    }

    /// Knight-side hint (asymmetric perception: Knight reads mechanism/strength side).
    #[must_use]
    pub fn hint_for(&self, local_slot: u8, _knight: &PlayerState, kitten: &PlayerState) -> String {
        if local_slot == 0 {
            if !self.all_runes_lit() {
                format!(
                    "Рыцарь: руны {}/3 — Котёнку нужен «Резонанс» у Колокольчика (E). Рычаг у восточных ворот.",
                    self.runes_count()
                )
            } else if !self.latch_unlocked {
                "Рыцарь: руны горят! Котёнок должен пролезть в кошачий лаз (западная стена), затем встань к рычагу.".into()
            } else if !self.lever_engaged {
                "Рыцарь: зацеп ворот разблокирован Котёнком — встань к тяжёлому рычагу у восточных ворот.".into()
            } else if self.gate_t < 0.98 {
                "Рыцарь: держи рычаг — ворота поднимаются, мостик у Прохода сходится...".into()
            } else if self.portal_active {
                "Рыцарь: Древний Проход открыт! Резонанс Котёнка и твой рычаг сработали вместе."
                    .into()
            } else {
                "Рыцарь: ворота открыты. Котёнок, заверши резонанс у Прохода.".into()
            }
        } else if !self.all_runes_lit() {
            let near_bell = in_zone_xz(kitten.position, BELL_ZONE_CENTER, BELL_ZONE_RADIUS);
            if near_bell {
                format!(
                    "Котёнок: нажми E — волна резонанса зажжёт рунные камни (освещено {}/3).",
                    self.runes_count()
                )
            } else if self.latch_unlocked {
                format!(
                    "Котёнок: засов уже отперт! Вернись к Колокольчику и заверши резонанс (руны {}/3).",
                    self.runes_count()
                )
            } else if in_zone_xz(kitten.position, CAT_FLAP_ZONE, CAT_FLAP_ZONE_RADIUS + 0.6) {
                "Котёнок: это кошачий лаз! Пролезь в него, чтобы отпереть засов ворот.".into()
            } else {
                format!(
                    "Котёнок: подойди к Колокольчику в уголке Лиора и нажми E (руны {}/3).",
                    self.runes_count()
                )
            }
        } else if !self.latch_unlocked {
            if in_zone_xz(kitten.position, BURROW_LATCH_POS, BURROW_LATCH_RADIUS)
                || in_zone_xz(kitten.position, CAT_FLAP_ZONE, CAT_FLAP_ZONE_RADIUS)
            {
                "Котёнок: внутри норы — нажми E, чтобы отпереть засов ворот.".into()
            } else {
                "Котёнок: руны поют! Пролезь в кошачий лаз у западной стены и нажми E у засова."
                    .into()
            }
        } else if !self.gate_open {
            "Котёнок: засов открыт. Рыцарь, держи рычаг у восточных ворот — ворота поднимутся."
                .into()
        } else if self.portal_active {
            "Котёнок: Проход открыт! Волна резонанса отражается от зеркального бассейна.".into()
        } else {
            "Котёнок: ворота открыты, но Проход ещё дремлет — заверши резонанс у Колокольчика."
                .into()
        }
    }

    #[must_use]
    pub fn status_summary(&self) -> String {
        format!(
            "Руны {}/3 • Рычаг {} • Лаз {} • Ворота {} • Проход {}",
            self.runes_count(),
            if self.lever_engaged {
                "держится"
            } else {
                "—"
            },
            if self.latch_unlocked {
                "открыт"
            } else {
                "—"
            },
            if self.gate_open {
                "открыты"
            } else {
                "закрыты"
            },
            if self.portal_active {
                "ОТКРЫТ"
            } else {
                "спит"
            }
        )
    }
}

fn aabb_from_kit_collider(
    collider: &KitCollider,
    transform: &Motor,
) -> Option<([f32; 3], [f32; 3])> {
    match collider {
        KitCollider::Box {
            center,
            half_extents,
        } => {
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            for sx in [-1.0_f32, 1.0] {
                for sy in [-1.0_f32, 1.0] {
                    for sz in [-1.0_f32, 1.0] {
                        let local = [
                            center[0] + half_extents[0] * sx,
                            center[1] + half_extents[1] * sy,
                            center[2] + half_extents[2] * sz,
                        ];
                        let world = transform.apply_point(local).ok()?;
                        for i in 0..3 {
                            if world[i] < min[i] {
                                min[i] = world[i];
                            }
                            if world[i] > max[i] {
                                max[i] = world[i];
                            }
                        }
                    }
                }
            }
            if min.iter().any(|v| !v.is_finite()) || max.iter().any(|v| !v.is_finite()) {
                return None;
            }
            Some((min, max))
        }
        KitCollider::Sphere { center, radius } => {
            let world = transform.apply_point(*center).ok()?;
            let r = if radius.is_finite() && *radius > 0.0 {
                *radius
            } else {
                return None;
            };
            Some((
                [world[0] - r, world[1] - r, world[2] - r],
                [world[0] + r, world[1] + r, world[2] + r],
            ))
        }
    }
}

fn push_kit_collider(
    out: &mut Vec<threetone::net::WorldCollider>,
    collider: &KitCollider,
    transform: &Motor,
    blocks_knight: bool,
    blocks_kitten: bool,
) {
    if let Some((min, max)) = aabb_from_kit_collider(collider, transform) {
        out.push(threetone::net::WorldCollider::new(
            min[0],
            max[0],
            min[2],
            max[2],
            min[1].max(-1.0),
            max[1].min(8.0),
            blocks_knight,
            blocks_kitten,
        ));
    }
}

/// Fallback gate collider when no kit dynamic gate exists.
#[must_use]
pub fn build_gate_fallback_collider(gate_open: bool) -> Option<threetone::net::WorldCollider> {
    if gate_open {
        return None;
    }
    Some(threetone::net::WorldCollider::new(
        WALL_CENTER - 0.9,
        12.0,
        GATE_Z - 1.15,
        GATE_Z + 1.15,
        0.0,
        2.8,
        true,
        true,
    ))
}

/// Build deterministic world colliders from kit dynamics (gate/door/latch/props).
/// Uses `dynamic.collider_for(open)` so state matches the scene.
#[must_use]
pub fn build_dynamic_colliders(
    dynamics: &[BuiltKitDynamic],
    gate_open: bool,
    latch_unlocked: bool,
) -> Vec<threetone::net::WorldCollider> {
    let mut out = Vec::new();
    for dyn_obj in dynamics {
        let id = dyn_obj.object_id.as_str();
        let is_gate = dyn_obj.kind == KitDynamicKind::Gate || id.contains("gate");
        let is_cat_door = dyn_obj.kind == KitDynamicKind::Latch
            || id.contains("cat_flap")
            || id.contains("cat_nook_door")
            || id.contains("cat_latch")
            || id.contains("flap");
        let stateful = is_gate || is_cat_door;
        let open = if is_gate {
            gate_open
        } else if is_cat_door {
            latch_unlocked
        } else {
            false
        };
        let transform = dyn_obj
            .transform_at(if open { 1.0 } else { 0.0 })
            .unwrap_or(dyn_obj.base_transform);
        let (blocks_knight, blocks_kitten) = if is_cat_door {
            (true, !open)
        } else {
            (true, true)
        };
        if let Some(collider) = dyn_obj.collider_for(open) {
            push_kit_collider(&mut out, collider, &transform, blocks_knight, blocks_kitten);
        } else if !stateful {
            // State-independent dynamics (lever/bell/portal/runes) keep their base
            // collider; openable gate/latch/bridge modules drop it when open.
            if let Some(collider) = dyn_obj.collider_for(false) {
                push_kit_collider(&mut out, collider, &transform, blocks_knight, blocks_kitten);
            }
        }
    }
    out
}

/// Build deterministic static world colliders for the reconstructed T-102A scene.
///
/// Includes the low/ruined perimeter walls, terraces, Lior corner, market/forge
/// zones, torches/braziers/lamps, nook tunnel and core props. Dynamic
/// modules (gate, lever, bell, runes, cat latch/flap, pool bridge) are added by
/// [`build_dynamic_colliders`] / [`build_scene_colliders`], so state changes match
/// the native scene.
#[must_use]
#[allow(clippy::approx_constant)] // 3.14 is an authored collider bound, not mathematical pi.
pub fn build_world_colliders(
    _gate_open: bool,
    _latch_unlocked: bool,
) -> Vec<threetone::net::WorldCollider> {
    use threetone::net::WorldCollider as C;
    let mut out: Vec<C> = Vec::new();
    let mut add = |min_x: f32, max_x: f32, min_z: f32, max_z: f32, min_y: f32, max_y: f32| {
        out.push(C::new(min_x, max_x, min_z, max_z, min_y, max_y, true, true));
    };

    // --- Core landmarks -------------------------------------------------
    // Mirror pool (static basin; matches scene sphere collider radius 1.6).
    let pool_r = POOL_RADIUS;
    add(
        POOL_CENTER[0] - pool_r,
        POOL_CENTER[0] + pool_r,
        POOL_CENTER[2] - pool_r,
        POOL_CENTER[2] + pool_r,
        -0.5,
        0.35,
    );
    // Boost balcony (platform footprint; scene box at (7.3, 1.7)).
    add(6.05, 8.55, 0.5, 2.9, 0.0, 2.2);
    // Lever / bell / runes (dynamic kit colliders mirror these; kept for standalone
    // build_world_colliders callers/tests).
    add(
        LEVER_POS[0] - 0.5,
        LEVER_POS[0] + 0.5,
        LEVER_POS[2] - 0.5,
        LEVER_POS[2] + 0.5,
        0.0,
        1.4,
    );
    add(
        BELL_POS[0] - 0.5,
        BELL_POS[0] + 0.5,
        BELL_POS[2] - 0.5,
        BELL_POS[2] + 0.5,
        0.0,
        1.2,
    );
    for pos in RUNE_POS {
        add(
            pos[0] - 0.32,
            pos[0] + 0.32,
            pos[2] - 0.32,
            pos[2] + 0.32,
            0.0,
            1.1,
        );
    }

    // --- Lior corner ----------------------------------------------------
    add(
        CRYSTAL_CENTER[0] - 0.75,
        CRYSTAL_CENTER[0] + 0.75,
        CRYSTAL_CENTER[2] - 0.75,
        CRYSTAL_CENTER[2] + 0.75,
        0.0,
        1.5,
    );
    add(-7.72, -7.08, -0.12, 0.52, 0.0, 2.8); // root tree
    add(-6.8, -4.4, -0.7, 1.5, 0.0, 2.1); // gallery
    add(-6.86, -4.34, 1.39, 3.41, 0.0, 2.0); // potion shop
    add(-8.42, -5.98, 3.15, 5.65, 0.0, 3.7); // cat house

    // --- Market (right/rear) and forge (left/rear) ----------------------
    add(
        MARKET_POS[0] - 1.62,
        MARKET_POS[0] + 1.62,
        MARKET_POS[2] - 1.45,
        MARKET_POS[2] + 1.45,
        0.0,
        2.3,
    );
    add(
        FORGE_POS[0] - 1.3,
        FORGE_POS[0] + 1.3,
        FORGE_POS[2] - 0.85,
        FORGE_POS[2] + 0.85,
        0.0,
        2.3,
    );
    add(2.84, 3.36, 5.54, 6.06, 0.0, 2.2); // signpost
    add(-3.14, -2.46, 4.96, 5.64, 0.0, 1.2); // training dummy
    add(1.06, 3.34, 5.8, 7.6, 0.0, 1.0); // cart
    add(5.48, 6.92, 5.12, 6.48, 0.0, 0.85); // crates
    add(4.55, 6.05, 5.65, 7.15, 0.0, 0.8); // barrels
    add(-4.39, -3.21, 0.91, 2.09, 0.0, 0.85); // cat statue
    add(6.65, 7.95, 6.85, 8.15, 0.0, 1.5); // well
    add(5.58, 7.22, -6.82, -5.18, 0.0, 0.7); // small fountain basin

    // --- Lights / decor props -------------------------------------------
    for pos in BRAZIERS {
        add(
            pos[0] - 0.36,
            pos[0] + 0.36,
            pos[2] - 0.36,
            pos[2] + 0.36,
            0.0,
            0.95,
        );
    }
    for (x, z) in [(-4.4_f32, -5.6_f32), (4.4, -5.6), (-3.4, 4.4), (4.0, 2.8)] {
        add(x - 0.13, x + 0.13, z - 0.13, z + 0.13, 0.0, 2.3);
    }

    // --- Open ruined perimeter (low walls, terraces; auxiliary arches removed) ---
    // West side (gap around cat nook / Lior corner).
    add(-8.79, -8.11, -8.3, -4.5, 0.0, 1.3); // west_ruin_wall_n
    add(-8.79, -8.11, -0.7, 3.1, 0.0, 1.7); // west_ruin_wall_s
    add(-8.79, -8.11, 4.6, 8.6, 0.0, 2.0); // west_ruin_wall_far
                                           // East side around the gatehouse.
    add(8.11, 8.79, -7.7, -3.9, 0.0, 1.3); // east_gate_wall_n
    add(8.11, 8.79, -1.9, 1.5, 0.0, 1.56); // east_gate_wall_s
    add(8.11, 8.79, 3.8, 7.8, 0.0, 1.8); // east_wall_far_s
                                         // South low walls with central vista gap behind rune 2.
    add(-7.2, -4.0, 8.18, 8.82, 0.0, 1.5);
    add(4.0, 7.2, 8.18, 8.82, 0.0, 1.3);
    add(1.5, 4.3, 7.8, 8.5, 0.0, 1.5); // ruin_wall_south
    add(5.57, 7.83, 6.42, 8.18, 0.0, 1.1); // ruin_wall_se (low wall from T-132)
    add(3.1, 5.7, 6.3, 8.5, 0.0, 0.6); // arden_terrace_south
                                       // Outside tree silhouette (low wall corner).
    add(8.7, 9.3, 8.7, 9.3, 0.0, 2.6);

    // --- Cat nook mini-location (low tunnel: kitten fits, knight blocked by ceiling)
    let tunnel_x0 = BURROW_TUNNEL_MIN_X;
    let tunnel_x1 = BURROW_TUNNEL_MAX_X;
    let z0 = BURROW_TUNNEL_MIN_Z;
    let z1 = BURROW_TUNNEL_MAX_Z;
    // Low side walls.
    add(tunnel_x0, tunnel_x1, z0, z0 + 0.24, 0.0, 1.0);
    add(tunnel_x0, tunnel_x1, z1 - 0.24, z1, 0.0, 1.0);
    // Ceiling: blocks knight (height 2.0) but is above kitten (height 0.7).
    add(tunnel_x0, tunnel_x1, z0, z1, 0.75, 2.6);
    // Back wall of the chamber.
    add(
        BURROW_ROOM_MIN_X,
        BURROW_ROOM_MAX_X,
        BURROW_ROOM_MIN_Z,
        BURROW_ROOM_MAX_Z,
        0.0,
        2.0,
    );

    // Ensure all colliders are finite; drop invalid ones defensively.
    out.retain(|c| {
        [c.min_x, c.max_x, c.min_z, c.max_z, c.min_y, c.max_y]
            .iter()
            .all(|v| v.is_finite())
            && c.min_x <= c.max_x
            && c.min_z <= c.max_z
            && c.min_y <= c.max_y
    });
    out
}

/// Complete collider set for the reconstructed scene: static layout + kit dynamics
/// (gate/latch/open state) + fallback gate when the kit has no dynamic gate.
#[must_use]
pub fn build_scene_colliders(
    kit: &EnvironmentKit,
    gate_open: bool,
    latch_unlocked: bool,
) -> Vec<threetone::net::WorldCollider> {
    let mut colliders = build_world_colliders(gate_open, latch_unlocked);
    colliders.extend(build_dynamic_colliders(
        &kit.dynamics,
        gate_open,
        latch_unlocked,
    ));
    let has_gate_dyn = kit
        .dynamics
        .iter()
        .any(|dynamic| dynamic.object_id.contains("gate"));
    if !has_gate_dyn {
        if let Some(gate) = build_gate_fallback_collider(gate_open) {
            colliders.push(gate);
        }
    }
    colliders
}

/// Utility for tests: build a default scene with two players at spawn.
#[cfg(test)]
pub fn spawn_players() -> (PlayerState, PlayerState) {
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

/// Helper for unit tests: nearest interactive target under a screen ray.
#[cfg(test)]
pub fn pick_target(
    scene: &GameplayScene,
    camera: &CameraState,
    cursor: (f64, f64),
    width: f64,
    height: f64,
) -> Result<Option<HitInfo>, String> {
    let ray = cursor_ray(camera, cursor, width, height)?;
    scene
        .nearest_hit(&ray, 40.0)
        .map_err(|error| format!("GA-запрос выбора: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step_n(
        world: &mut WorldState,
        scene: &mut GameplayScene,
        knight: &PlayerState,
        kitten: &PlayerState,
        frames: usize,
    ) -> Vec<WorldEvent> {
        let mut all = Vec::new();
        for _ in 0..frames {
            if let Ok(mut events) = world.update(1.0 / 60.0, knight, kitten, scene) {
                all.append(&mut events);
            }
        }
        all
    }

    #[test]
    fn scene_builds_with_ga_targets_and_zones() {
        let scene = GameplayScene::build().expect("scene");
        assert!(scene.scene.len() >= 18);
        assert!(scene.target(GeometryId(GEO_PORTAL)).is_some());
        assert!(scene.target(GeometryId(GEO_LEVER)).is_some());
        assert!(scene.zones.len() >= 5);
        let floor = scene.target(GeometryId(GEO_FLOOR)).expect("floor");
        assert_eq!(floor.kind, TargetKind::Floor);
    }

    #[test]
    fn resonance_pulse_lights_all_rune_stones_analytically() {
        let mut scene = GameplayScene::build().expect("scene");
        let mut world = WorldState::new();
        let (knight, kitten) = spawn_players();
        // Pulse from the central spawn covers all three rune stones within 9 m.
        let origin = [
            kitten.position[0],
            kitten.position[1] + PULSE_Y_OFFSET,
            kitten.position[2],
        ];
        world.trigger_resonance(1, origin).expect("pulse");
        assert_eq!(world.pulses.len(), 1);
        let events = step_n(&mut world, &mut scene, &knight, &kitten, 230);
        assert!(world.runes_lit.iter().all(|lit| *lit));
        assert_eq!(world.rune_hits, 3);
        assert!(
            events
                .iter()
                .filter(|e| matches!(e, WorldEvent::RuneLit { .. }))
                .count()
                == 3
        );
        assert!(world.pulses.is_empty(), "pulse must expire");
        // Grown crystals after runes; bridge starts extending.
        assert!(world.crystal_boost > 0.5);
        assert!(world.bridge_t > 0.95);
    }

    #[test]
    fn pulse_only_reaches_runes_within_its_wave_radius() {
        let mut scene = GameplayScene::build().expect("scene");
        let mut world = WorldState::new();
        let (knight, kitten) = spawn_players();
        // Origin far from all runes (south-west corner): tiny max radius test via early step.
        let origin = [-7.0, 0.35, 6.5];
        world.trigger_resonance(1, origin).expect("pulse");
        world
            .update(1.0 / 60.0, &knight, &kitten, &mut scene)
            .expect("step");
        // Immediately after one frame the radius is ~0.125 m, no rune yet.
        assert!(!world.runes_lit.iter().any(|lit| *lit));
    }

    #[test]
    fn lever_plus_cat_flap_opens_gate_and_portal() {
        let mut scene = GameplayScene::build().expect("scene");
        let mut world = WorldState::new();
        let (mut knight, mut kitten) = spawn_players();
        // Light runes first.
        world
            .trigger_resonance(1, [kitten.position[0], 0.35, kitten.position[2]])
            .expect("pulse");
        step_n(&mut world, &mut scene, &knight, &kitten, 130);
        assert!(world.all_runes_lit());
        // Knight at lever, kitten not yet at flap -> gate stays closed.
        knight.position = [LEVER_POS[0] - 0.4, 0.0, LEVER_POS[2]];
        let events = step_n(&mut world, &mut scene, &knight, &kitten, 80);
        assert!(world.lever_engaged);
        assert!(!world.gate_open);
        assert!(events.iter().any(|e| matches!(e, WorldEvent::LeverEngaged)));
        // Kitten squeezes into the cat flap and unlocks latch with E/action -> gate rises, portal opens.
        kitten.position = [CAT_FLAP_ZONE[0], 0.0, CAT_FLAP_ZONE[2]];
        assert!(world.try_unlock_latch(1, kitten.position));
        let events = step_n(&mut world, &mut scene, &knight, &kitten, 180);
        assert!(world.latch_unlocked);
        assert!(world.gate_open);
        assert!(world.portal_active);
        assert!(events.iter().any(|e| matches!(e, WorldEvent::GateOpened)));
        assert!(events
            .iter()
            .any(|e| matches!(e, WorldEvent::PortalActivated)));
        assert!(world.portal_t > 0.9);
        // Knight leaves the lever -> gate closes, portal deactivates gracefully.
        knight.position = [0.0, 0.0, 0.0];
        step_n(&mut world, &mut scene, &knight, &kitten, 240);
        assert!(!world.gate_open);
        assert!(!world.portal_active);
    }

    #[test]
    fn boost_requires_both_players_and_jumping_kitten() {
        let mut scene = GameplayScene::build().expect("scene");
        let mut world = WorldState::new();
        let (mut knight, mut kitten) = spawn_players();
        knight.position = [BOOST_ZONE[0], 0.0, BOOST_ZONE[2]];
        kitten.position = [BOOST_ZONE[0] - 0.6, 0.0, BOOST_ZONE[2]];
        step_n(&mut world, &mut scene, &knight, &kitten, 10);
        assert!(!world.boost_lit, "grounded kitten must not trigger boost");
        kitten.grounded = false;
        kitten.velocity_y = 4.0;
        let events = step_n(&mut world, &mut scene, &knight, &kitten, 2);
        assert!(world.boost_lit);
        assert!(events
            .iter()
            .any(|e| matches!(e, WorldEvent::BoostTriggered)));
        // Without the knight in the zone the boost never triggers.
        let mut world2 = WorldState::new();
        knight.position = [0.0, 0.0, 0.0];
        kitten.position = [BOOST_ZONE[0] - 0.6, 0.0, BOOST_ZONE[2]];
        step_n(&mut world2, &mut scene, &knight, &kitten, 5);
        assert!(!world2.boost_lit);
    }

    #[test]
    fn ga_raycast_hits_portal_target_and_floor() {
        let scene = GameplayScene::build().expect("scene");
        // Ray from the spawn area straight toward the portal.
        let ray = CgaRay::new([0.0, 1.8, 0.0], [0.0, 0.0, -1.0]).expect("ray");
        let hit = scene.nearest_hit(&ray, 30.0).expect("query").expect("hit");
        assert_eq!(hit.kind, TargetKind::Portal);
        // Downward ray hits the floor plane.
        let ray_down = CgaRay::new([0.0, 2.0, 2.0], [0.0, -1.0, 0.0]).expect("ray");
        let hit = scene
            .nearest_hit(&ray_down, 30.0)
            .expect("query")
            .expect("hit");
        assert_eq!(hit.kind, TargetKind::Floor);
        assert!((hit.t - 2.0).abs() < 1e-4);
    }

    #[test]
    fn cursor_ray_selects_target_and_respects_viewport() {
        let scene = GameplayScene::build().expect("scene");
        let camera = CameraState {
            eye: [0.0, 1.8, 1.0],
            target: [0.0, 1.8, -5.0],
            up: [0.0, 1.0, 0.0],
            fov_y_degrees: 75.0,
            near: 0.1,
            desired_distance: 4.0,
            distance: 4.0,
            collision_fraction: 1.0,
            mode: threetone::third_person_camera::CameraMode::Normal,
            style: threetone::third_person_camera::CameraStyle::ThirdPerson,
            collided: false,
            head_offset: [0.0, 0.0, 0.0],
            viewmodel: threetone::third_person_camera::ViewmodelAnchors::knight_defaults(),
        };
        let hit = pick_target(&scene, &camera, (400.0, 300.0), 800.0, 600.0)
            .expect("pick")
            .expect("target");
        assert_eq!(hit.kind, TargetKind::Portal);
        let ray = cursor_ray(&camera, (f64::NAN, 0.0), 800.0, 600.0);
        assert!(ray.is_err());
    }

    #[test]
    fn hints_are_asymmetric_between_roles() {
        let world = WorldState::new();
        let (knight, kitten) = spawn_players();
        let host_hint = world.hint_for(0, &knight, &kitten);
        let guest_hint = world.hint_for(1, &knight, &kitten);
        assert!(host_hint.contains("Рыцарь"));
        assert!(guest_hint.contains("Котёнок"));
        assert_ne!(host_hint, guest_hint);
    }

    #[test]
    fn world_update_rejects_non_finite_positions() {
        let mut scene = GameplayScene::build().expect("scene");
        let mut world = WorldState::new();
        let (mut knight, kitten) = spawn_players();
        knight.position[0] = f32::NAN;
        assert!(world
            .update(1.0 / 60.0, &knight, &kitten, &mut scene)
            .is_err());
        let ok = Motor::translation(0.0, 0.0, 0.0);
        assert!(ok.is_ok());
    }

    #[test]
    fn try_unlock_latch_only_for_kitten_in_burrow_zone() {
        let mut world = WorldState::new();
        assert!(!world.latch_unlocked);
        // Wrong slot.
        assert!(!world.try_unlock_latch(0, CAT_FLAP_ZONE));
        assert!(!world.latch_unlocked);
        // Outside zone.
        assert!(!world.try_unlock_latch(1, [0.0, 0.0, 0.0]));
        assert!(!world.latch_unlocked);
        // Non-finite.
        assert!(!world.try_unlock_latch(1, [f32::NAN, 0.0, 0.0]));
        assert!(!world.latch_unlocked);
        // Success inside burrow room.
        assert!(world.try_unlock_latch(1, BURROW_LATCH_POS));
        assert!(world.latch_unlocked);
        // Second attempt does not re-trigger.
        assert!(!world.try_unlock_latch(1, BURROW_LATCH_POS));
    }

    #[test]
    fn world_colliders_match_reconstructed_scene_layout_and_states() {
        let closed = build_world_colliders(false, false);
        assert!(closed.len() > 30);
        // Old 8m high box walls / full-arena blocks are gone.
        for c in &closed {
            assert!(c.min_x <= c.max_x && c.min_z <= c.max_z && c.min_y <= c.max_y);
            assert!([c.min_x, c.max_x, c.min_z, c.max_z, c.min_y, c.max_y]
                .iter()
                .all(|v| v.is_finite()));
            assert!(c.max_y <= 3.8, "no 4.5m box walls: {:?}", c);
            assert!(c.min_x > -12.0 && c.max_x < 12.0);
        }
        let covers = |x: f32, z: f32, colliders: &[threetone::net::WorldCollider]| {
            colliders
                .iter()
                .any(|c| x >= c.min_x && x <= c.max_x && z >= c.min_z && z <= c.max_z)
        };
        // New market right/rear and forge left/rear footprints.
        assert!(covers(MARKET_POS[0], MARKET_POS[2], &closed));
        assert!(covers(FORGE_POS[0], FORGE_POS[2], &closed));
        // Pool basin and low perimeter walls remain; removed auxiliary arches
        // (north_arch_w/e, ruin_arch_se) leave no invisible obstacles.
        assert!(covers(0.0, POOL_CENTER[2], &closed));
        assert!(covers(8.45, -5.8, &closed));
        assert!(covers(-8.45, 1.2, &closed));
        assert!(!covers(-5.9, -8.2, &closed));
        assert!(!covers(5.9, -8.2, &closed));
        assert!(!covers(4.0, -8.2, &closed));
        // T-132 replaced ruin_arch_se with a low ruin_wall_se at the same spot.
        assert!(covers(6.7, 7.3, &closed));
        assert!(!covers(0.0, 0.0, &closed), "spawn centre stays free");
        // Gate fallback state.
        assert!(build_gate_fallback_collider(false).is_some());
        assert!(build_gate_fallback_collider(true).is_none());
        // Tunnel ceiling (min_y >= 0.75) blocks the 2 m knight; kitten is below it.
        assert!(closed.iter().any(|c| c.min_x <= BURROW_TUNNEL_MIN_X
            && c.max_x >= BURROW_TUNNEL_MAX_X
            && c.min_y >= 0.74
            && c.min_y < 0.8));
    }

    #[test]
    fn spawn_to_portal_route_is_free_without_auxiliary_arches() {
        use threetone::native_scene::NativeScene;
        let text = include_str!("../editor/locations/dvor_u_prohoda.native.json");
        let scene = NativeScene::from_json_str(text).expect("native scene");
        let kit = scene.build_kit().expect("kit");
        let colliders = build_scene_colliders(&kit, false, false);
        let blocked = |x: f32, z: f32| {
            colliders
                .iter()
                .any(|c| c.enabled && x >= c.min_x && x <= c.max_x && z >= c.min_z && z <= c.max_z)
        };
        // Both spawn points are free and there is a clear route around the mirror
        // pool to the portal interaction zone; removed auxiliary arches leave no
        // invisible walls on the central/north approach.
        for (spawn, side) in [([-1.5_f32, 0.0_f32], -2.2_f32), ([1.5, 0.0], 2.2)] {
            assert!(!blocked(spawn[0], spawn[1]), "spawn {spawn:?} blocked");
            let waypoints = [
                spawn,
                [side, -1.0],
                [side, -4.0],
                [side, -5.8],
                [side * 0.91, -6.85],
                [0.0, -7.0],
            ];
            for pair in waypoints.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                let steps = 24;
                for step in 0..=steps {
                    let t = step as f32 / steps as f32;
                    let x = a[0] + (b[0] - a[0]) * t;
                    let z = a[1] + (b[1] - a[1]) * t;
                    assert!(
                        !blocked(x, z),
                        "spawn-to-portal route blocked at ({x:.2},{z:.2})"
                    );
                }
            }
        }
        for (x, z) in [(-5.9_f32, -8.2_f32), (5.9, -8.2), (4.0, -8.2)] {
            assert!(
                !blocked(x, z),
                "removed north arch position ({x},{z}) must stay free"
            );
        }
        // ruin_arch_se was replaced by the low ruin_wall_se; it blocks only at
        // low height and leaves the spawn->portal central approach open.
        assert!(blocked(6.7, 7.3));
    }

    #[test]
    fn scene_kit_colliders_sync_gate_latch_and_landmarks() {
        use threetone::native_scene::NativeScene;
        let text = include_str!("../editor/locations/dvor_u_prohoda.native.json");
        let scene = NativeScene::from_json_str(text).expect("native scene");
        let kit = scene.build_kit().expect("kit");
        let dyn_ids: std::collections::BTreeSet<&str> =
            kit.dynamics.iter().map(|d| d.object_id.as_str()).collect();
        assert!(dyn_ids.contains("heavy_gate"));
        assert!(dyn_ids.contains("cat_latch_bar"));
        assert!(!dyn_ids.contains("lior_cat_nook"));
        let closed = build_scene_colliders(&kit, false, false);
        let open = build_scene_colliders(&kit, true, true);
        assert!(closed.len() > open.len());
        let covers_small = |x: f32, z: f32, colliders: &[threetone::net::WorldCollider]| {
            colliders.iter().any(|c| {
                c.enabled
                    && x >= c.min_x
                    && x <= c.max_x
                    && z >= c.min_z
                    && z <= c.max_z
                    && c.min_y <= 0.5
            })
        };
        // Closed gate blocks its opening; open gate does not.
        assert!(covers_small(8.15, GATE_Z, &closed));
        assert!(!covers_small(8.15, GATE_Z, &open));
        // Closed latch blocks the nook chamber; unlocked latch opens.
        assert!(covers_small(
            BURROW_LATCH_POS[0],
            BURROW_LATCH_POS[2],
            &closed
        ));
        assert!(!covers_small(
            BURROW_LATCH_POS[0],
            BURROW_LATCH_POS[2],
            &open
        ));
        // New market/forge positions are covered by static layout.
        assert!(covers_small(MARKET_POS[0], MARKET_POS[2], &closed));
        assert!(covers_small(FORGE_POS[0], FORGE_POS[2], &closed));
    }

    #[test]
    fn burrow_colliders_block_knight_but_allow_kitten() {
        use threetone::net::{simulate_player_step_with_colliders, MoveInput, PlayerState};
        let colliders = build_world_colliders(false, false);
        let mut knight = PlayerState {
            slot: 0,
            position: [-8.6, 0.0, CAT_FLAP_Z],
            velocity_y: 0.0,
            yaw: 0.0,
            grounded: true,
        };
        let mut kitten = PlayerState {
            slot: 1,
            position: [-8.6, 0.0, CAT_FLAP_Z],
            velocity_y: 0.0,
            yaw: 0.0,
            grounded: true,
        };
        // Enter the nook from the west cat-flap opening and move east through tunnel.
        let input = MoveInput::new(1.0, 0.0, false).expect("input");
        let mut kj = false;
        let mut cj = false;
        for _ in 0..240 {
            simulate_player_step_with_colliders(&mut knight, input, &mut kj, &colliders);
            simulate_player_step_with_colliders(&mut kitten, input, &mut cj, &colliders);
        }
        assert!(
            kitten.position[0] > -6.2,
            "kitten should crawl through the nook tunnel, got {}",
            kitten.position[0]
        );
        assert!(
            knight.position[0] < -8.2,
            "knight must be blocked by the low nook ceiling, got {}",
            knight.position[0]
        );
    }

    #[test]
    fn camera_proxies_match_scene_and_keep_open_spaces_clear() {
        use threetone::third_person_camera::CameraCollider;
        let mut scene = GameplayScene::build().expect("scene");
        let cast = |collider: &Scene, origin: V3, dir: V3, max: f32| {
            collider.raycast(origin, dir, max).expect("camera raycast")
        };
        // Spawn and central courtyard directions are clear for the default 4 m boom
        // (the Lior gallery is ~3.2 m west, so west/east checks use a 2 m boom).
        let spawn = [-1.5_f32, 1.65, 0.0];
        for dir in [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]] {
            assert!(
                cast(&scene.camera_scene, spawn, dir, 4.0).is_none(),
                "spawn camera ray {dir:?} must be clear"
            );
        }
        for dir in [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]] {
            assert!(
                cast(&scene.camera_scene, spawn, dir, 2.0).is_none(),
                "spawn short camera ray {dir:?} must be clear"
            );
        }
        // The central portal arch passage stays open; its piers and lintel block.
        assert!(cast(
            &scene.camera_scene,
            [0.0, 1.65, -5.0],
            [0.0, 0.0, -1.0],
            4.5
        )
        .is_none());
        assert!(cast(
            &scene.camera_scene,
            [2.1, 1.65, -5.0],
            [0.0, 0.0, -1.0],
            4.0
        )
        .is_some());
        // Perimeter walls, market, forge, terraces and balcony block the boom.
        assert!(cast(&scene.camera_scene, [-7.4, 1.0, 1.2], [-1.0, 0.0, 0.0], 2.0).is_some());
        assert!(cast(&scene.camera_scene, [8.0, 1.0, -5.8], [1.0, 0.0, 0.0], 2.0).is_some());
        assert!(cast(&scene.camera_scene, [4.9, 1.65, 0.0], [0.0, 0.0, 1.0], 8.0).is_some());
        assert!(cast(&scene.camera_scene, [-4.9, 1.65, 2.0], [0.0, 0.0, 1.0], 6.0).is_some());
        assert!(cast(&scene.camera_scene, [4.4, 1.65, 5.0], [0.0, 0.0, 1.0], 5.0).is_some());
        assert!(cast(&scene.camera_scene, [7.3, 1.65, -1.0], [0.0, 0.0, 1.0], 4.0).is_some());
        // Gate proxies are solid closed and removed while the gate is open.
        assert!(cast(&scene.camera_scene, [7.2, 1.65, -2.8], [1.0, 0.0, 0.0], 3.0).is_some());
        scene.set_camera_gate_open(true).expect("open gate");
        assert!(cast(&scene.camera_scene, [7.2, 1.65, -2.8], [1.0, 0.0, 0.0], 3.0).is_none());
        scene.set_camera_gate_open(false).expect("close gate");
        assert!(cast(&scene.camera_scene, [7.2, 1.65, -2.8], [1.0, 0.0, 0.0], 3.0).is_some());
        // Deterministic build: identical proxy count and hit distances.
        let other = GameplayScene::build().expect("scene2");
        assert_eq!(scene.camera_scene.len(), other.camera_scene.len());
        for (origin, dir) in [
            (spawn, [0.0, 0.0, 1.0]),
            ([2.1, 1.65, -5.0], [0.0, 0.0, -1.0]),
            ([4.9, 1.65, 0.0], [0.0, 0.0, 1.0]),
            ([7.2, 1.65, -2.8], [1.0, 0.0, 0.0]),
        ] {
            let a = cast(&scene.camera_scene, origin, dir, 8.0).map(|hit| hit.distance);
            let b = cast(&other.camera_scene, origin, dir, 8.0).map(|hit| hit.distance);
            assert_eq!(a, b, "camera collision must be deterministic");
        }
    }

    fn third_person_state(
        scene: &GameplayScene,
        position: V3,
        yaw: f32,
        pitch: f32,
    ) -> threetone::third_person_camera::CameraState {
        use threetone::third_person_camera::{CameraInput, CameraPreset, CharacterCamera};
        let mut camera = CharacterCamera::new(CameraPreset::knight()).expect("camera");
        let target = Motor::translation(position[0], position[1], position[2]).expect("target");
        camera
            .update(
                0.1,
                CameraInput {
                    yaw_delta: yaw,
                    pitch_delta: pitch,
                    reset: true,
                    ..CameraInput::default()
                },
                &target,
                &scene.camera_scene,
            )
            .expect("camera update")
    }

    #[test]
    fn third_person_camera_collides_with_new_scene_geometry() {
        use threetone::third_person_camera::CameraStyle;
        let mut scene = GameplayScene::build().expect("scene");
        let check = |position: V3, yaw: f32, expected_collision: bool, label: &str| {
            let state = third_person_state(&scene, position, yaw, 0.0);
            assert_eq!(state.style, CameraStyle::ThirdPerson);
            assert!(state.eye.iter().all(|value| value.is_finite()), "{label}");
            assert!(
                state.distance.is_finite() && state.distance >= 0.0,
                "{label}"
            );
            assert_eq!(state.collided, expected_collision, "{label}: {state:?}");
            if expected_collision {
                assert!(state.distance < state.desired_distance, "{label}");
                assert!(state.collision_fraction < 1.0, "{label}");
                // Eye must stay inside the courtyard, not behind the wall plane.
                assert!(
                    state.eye[0] > -8.35 && state.eye[0] < 8.35,
                    "{label}: {:?}",
                    state.eye
                );
            } else {
                assert!(
                    (state.distance - state.desired_distance).abs() < 1e-3,
                    "{label}"
                );
            }
        };
        // Open spawn/courtyard and the central portal arch passage.
        check([-1.5, 0.0, 0.0], 0.0, false, "spawn");
        check(
            [0.0, 0.0, -5.5],
            std::f32::consts::PI,
            false,
            "portal passage",
        );
        // West wall behind the player.
        check(
            [-7.4, 0.0, 1.2],
            -std::f32::consts::FRAC_PI_2,
            true,
            "west wall",
        );
        // Market, forge, south terrace, balcony and portal pillar.
        check([4.9, 0.0, 2.0], 0.0, true, "market");
        check([-4.9, 0.0, 3.5], 0.0, true, "forge");
        check([4.4, 0.0, 5.7], 0.0, true, "south terrace");
        check([7.3, 0.0, -0.5], 0.0, true, "balcony");
        check([2.1, 0.0, -5.8], std::f32::consts::PI, true, "portal pier");
        // Closed gate blocks; open gate frees the east passage.
        let closed =
            third_person_state(&scene, [7.0, 0.0, GATE_Z], std::f32::consts::FRAC_PI_2, 0.0);
        assert!(closed.collided, "closed gate must collide: {closed:?}");
        assert!(closed.distance < closed.desired_distance);
        scene.set_camera_gate_open(true).expect("open gate");
        let open = third_person_state(&scene, [7.0, 0.0, GATE_Z], std::f32::consts::FRAC_PI_2, 0.0);
        assert!(!open.collided, "open gate passage must be free: {open:?}");
        // Determinism of full camera+scene updates.
        let a = third_person_state(&scene, [4.9, 0.0, 2.0], 0.0, -0.1);
        let b = third_person_state(&scene, [4.9, 0.0, 2.0], 0.0, -0.1);
        assert_eq!(a, b);
    }

    #[test]
    fn third_person_aim_hits_portal_gate_market_and_forge() {
        let scene = GameplayScene::build().expect("scene");
        let pick = |player: V3, target: V3| -> Option<TargetKind> {
            let pivot = [player[0], player[1] + 1.65, player[2]];
            let dx = target[0] - pivot[0];
            let dy = target[1] - pivot[1];
            let dz = target[2] - pivot[2];
            let len = (dx * dx + dy * dy + dz * dz).sqrt();
            assert!(len > 1e-3);
            let dir = [dx / len, dy / len, dz / len];
            let pitch = dir[1].clamp(-1.0, 1.0).asin();
            let yaw = (-dir[0]).atan2(-dir[2]);
            let state = third_person_state(&scene, player, yaw, pitch);
            pick_target(&scene, &state, (400.0, 300.0), 800.0, 600.0)
                .expect("pick")
                .map(|hit| hit.kind)
        };
        assert_eq!(
            pick([0.0, 0.0, -1.5], [0.0, 1.8, -7.45]),
            Some(TargetKind::Portal)
        );
        assert_eq!(
            pick([5.0, 0.0, -4.8], [GATE_X, 1.35, GATE_Z]),
            Some(TargetKind::Gate)
        );
        assert_eq!(
            pick([4.9, 0.0, 0.8], [MARKET_POS[0], 1.25, MARKET_POS[2]]),
            Some(TargetKind::Market)
        );
        assert_eq!(
            pick([-1.5, 0.0, 1.0], [FORGE_POS[0], 1.25, FORGE_POS[2]]),
            Some(TargetKind::Forge)
        );
    }
}
