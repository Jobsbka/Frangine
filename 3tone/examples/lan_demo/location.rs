//! «Двор у Прохода»: gameplay/GA scene, cooperative mechanism state and queries.
//!
//! The location is laid out around the existing NET-001 arena bounds (8 m half extent,
//! floor at `y = 0`). All mechanics are derived from the host-authoritative player
//! snapshots (positions, `grounded`, `velocity_y`) plus the local resonance pulse, so
//! both peers observe the same runes / gate / portal without changing the network
//! protocol. The host echoes a resonance pulse when the Kitten stands at the bell so
//! that both sides light the rune stones even though the `E` key is local input.

use threetone::cga::CgaRay;
use threetone::ga::Motor;
use threetone::ga_scene::{GeometryId, Scene, SceneError, SceneHit, SceneQuery};
use threetone::net::PlayerState;
use threetone::third_person_camera::CameraState;

use crate::gfx::{dist_xz, normalize3, V3};

// ---------------------------------------------------------------------------
// Layout constants (shared with the mesh/texture builder)
// ---------------------------------------------------------------------------

pub const FLOOR_HALF: f32 = 8.7;
pub const WALL_CENTER: f32 = 8.55;
pub const WALL_HEIGHT: f32 = 3.4;
pub const NORTH_WALL_HEIGHT: f32 = 4.8;

pub const PORTAL_SPRING_Y: f32 = 1.8;
pub const PORTAL_INNER_R: f32 = 1.65;
pub const PORTAL_OUTER_R: f32 = 2.55;
pub const PORTAL_Z: f32 = -8.18;
pub const PORTAL_APERTURE_CENTER: V3 = [0.0, 1.75, -8.36];
pub const PORTAL_APERTURE_R: f32 = 1.62;
pub const PORTAL_RING_Z: f32 = -7.60;

pub const BRIDGE_CENTER: V3 = [0.0, 0.0, -6.35];
pub const POOL_CENTER: V3 = [0.0, 0.0, -2.4];
pub const POOL_RADIUS: f32 = 1.42;

pub const LEVER_POS: V3 = [5.9, 0.0, -2.8];
pub const LEVER_PIVOT: V3 = [5.9, 1.05, -2.8];
pub const LEVER_ZONE_RADIUS: f32 = 1.55;

pub const GATE_X: f32 = 8.22;
pub const GATE_Z: f32 = -2.8;
pub const GATE_OPEN_LIFT: f32 = 2.35;

pub const CAT_FLAP_Z: f32 = -3.6;
pub const CAT_FLAP_HINGE: V3 = [-8.16, 0.05, CAT_FLAP_Z - 0.32];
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
pub const TORCHES: [V3; 2] = [[-3.8, 2.45, -7.74], [3.8, 2.45, -7.74]];

pub const CRYSTAL_CENTER: V3 = [-6.4, 0.0, -4.6];
/// Height of the mirror-pool water surface (also the planar reflection plane).
pub const POOL_SURFACE_Y: f32 = 0.024;
pub const POOL_RUNE_RING_Y: f32 = 0.045;
pub const ARENA_LIMIT: f32 = 7.9;

pub const MAX_PULSES: usize = 6;
pub const PULSE_SPEED: f32 = 5.0;
/// A pulse cast at the resonance bell reaches every rune stone (the far north-east
/// rune is ~11.5 m from the bell zone; overlap begins at ~10.6 m). At 5 m/s the wave
/// takes ~2.1 s to cross the courtyard, which reads clearly in third person.
pub const PULSE_MAX_RADIUS: f32 = 12.0;
pub const PULSE_Y_OFFSET: f32 = 0.30;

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
pub const GEO_BANNER_ARDEN_0: u32 = 18;
pub const GEO_BANNER_ARDEN_1: u32 = 19;
pub const GEO_BANNER_LIOR_0: u32 = 20;
pub const GEO_BANNER_LIOR_1: u32 = 21;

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
    BannerArden(usize),
    BannerLior(usize),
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

fn add_camera_proxy(scene: &mut Scene, index: &mut u32, center: V3, radius: f32) {
    let gid = GeometryId(*index);
    *index += 1;
    if let Ok(pose) = Motor::translation(center[0], center[1], center[2]) {
        let _ = scene.add_sphere(gid, pose, radius);
    }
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
            [0.0, 1.8, -7.9],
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
            [-8.1, 0.36, CAT_FLAP_Z],
            0.42,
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
            [BALCONY_POS[0], BALCONY_POS[1] + 0.35, BALCONY_POS[2]],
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
            [5.85, 0.45, 4.85],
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
            [4.7, 0.42, 5.35],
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
            [2.9, 1.05, 4.9],
            0.68,
            stone,
            true,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_BANNER_ARDEN_0,
            TargetKind::BannerArden(0),
            "ЗНАМЯ АРДЕНА",
            [-4.8, 2.45, -8.2],
            1.1,
            rgb_hex(0x004C_7AFF),
            false,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_BANNER_ARDEN_1,
            TargetKind::BannerArden(1),
            "ЗНАМЯ АРДЕНА",
            [4.8, 2.45, -8.2],
            1.1,
            rgb_hex(0x004C_7AFF),
            false,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_BANNER_LIOR_0,
            TargetKind::BannerLior(0),
            "ЗНАМЯ ЛИОРА",
            [-8.18, 2.55, -1.6],
            1.05,
            teal,
            false,
        )?;
        add_target(
            &mut scene,
            &mut targets,
            GEO_BANNER_LIOR_1,
            TargetKind::BannerLior(1),
            "ЗНАМЯ ЛИОРА",
            [-8.18, 2.55, -5.9],
            1.05,
            teal,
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
                center: [0.0, 0.03, -6.5],
                radius: 1.9,
                color: teal,
            },
        ];

        // Camera collider proxies (walls, towers, large props) so third-person cameras
        // do not clip through masonry. Kept separate from the gameplay/GA scene.
        let mut camera_scene = Scene::new();
        let mut proxy_id = 1u32;
        for &z in &[-6.0, -3.0, 0.0, 3.0, 6.0] {
            add_camera_proxy(
                &mut camera_scene,
                &mut proxy_id,
                [WALL_CENTER + 0.2, 1.7, z],
                1.15,
            );
            add_camera_proxy(
                &mut camera_scene,
                &mut proxy_id,
                [-WALL_CENTER - 0.2, 1.7, z],
                1.15,
            );
            add_camera_proxy(
                &mut camera_scene,
                &mut proxy_id,
                [z, 1.7, WALL_CENTER + 0.2],
                1.15,
            );
            add_camera_proxy(
                &mut camera_scene,
                &mut proxy_id,
                [z, 1.9, -WALL_CENTER - 0.2],
                1.15,
            );
        }
        for sx in [-1.0_f32, 1.0] {
            for sz in [-1.0_f32, 1.0] {
                add_camera_proxy(
                    &mut camera_scene,
                    &mut proxy_id,
                    [sx * 7.75, 2.5, sz * 7.75],
                    1.05,
                );
            }
        }
        for pos in BRAZIERS {
            add_camera_proxy(
                &mut camera_scene,
                &mut proxy_id,
                [pos[0], 0.8, pos[2]],
                0.65,
            );
        }
        add_camera_proxy(&mut camera_scene, &mut proxy_id, [5.85, 0.7, 4.85], 1.0);
        add_camera_proxy(&mut camera_scene, &mut proxy_id, [2.9, 1.0, 4.9], 0.55);
        add_camera_proxy(
            &mut camera_scene,
            &mut proxy_id,
            [LEVER_POS[0], 1.0, LEVER_POS[2]],
            0.55,
        );

        Ok(Self {
            scene,
            camera_scene,
            targets,
            zones,
        })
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
        let Some(hit) = query.nearest_hit(ray)? else {
            return Ok(None);
        };
        if !hit.t.is_finite() || hit.t > max_distance {
            return Ok(None);
        }
        Ok(self.hit_info(&hit))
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
    pub echo_cooldown: f32,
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
            echo_cooldown: 0.0,
        }
    }
}

#[must_use]
pub fn lever_angle(lever_t: f32) -> f32 {
    let t = lever_t.clamp(0.0, 1.0);
    -0.52 + 1.18 * t
}

#[must_use]
pub fn gate_lift(gate_t: f32) -> f32 {
    gate_t.clamp(0.0, 1.0) * GATE_OPEN_LIFT
}

#[must_use]
pub fn bridge_lift(bridge_t: f32) -> f32 {
    -0.42 + 0.42 * bridge_t.clamp(0.0, 1.0)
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

    /// Host-side echo: the Knight's client cannot see the guest's `E` key, so when the
    /// Kitten stands near the resonance bell the host emits the same pulse from the
    /// Kitten's authoritative position (throttled). Both peers then latch the runes.
    pub fn host_echo_pulse(&mut self, kitten: &PlayerState) -> Option<Vec<WorldEvent>> {
        if self.all_runes_lit()
            || self.echo_cooldown > 0.0
            || !kitten.position.iter().all(|v| v.is_finite())
        {
            return None;
        }
        if !in_zone_xz(kitten.position, BELL_ZONE_CENTER, BELL_ZONE_RADIUS + 0.35) {
            return None;
        }
        let origin = [
            kitten.position[0],
            kitten.position[1] + PULSE_Y_OFFSET,
            kitten.position[2],
        ];
        if self.trigger_resonance(1, origin).is_err() {
            return None;
        }
        self.echo_cooldown = 1.6;
        Some(vec![WorldEvent::PulseStarted { slot: 1 }])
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
        if self.echo_cooldown > 0.0 {
            self.echo_cooldown = (self.echo_cooldown - dt).max(0.0);
        }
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

        // --- Cat flap (Kitten squeezes through, latch stays unlocked) ----
        let flap_now = in_zone_xz(kitten.position, CAT_FLAP_ZONE, CAT_FLAP_ZONE_RADIUS);
        if flap_now != self.flap_open {
            events.push(if flap_now {
                WorldEvent::FlapOpened
            } else {
                WorldEvent::FlapClosed
            });
            self.flap_open = flap_now;
        }
        if flap_now && !self.latch_unlocked {
            self.latch_unlocked = true;
            events.push(WorldEvent::LatchUnlocked);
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
            "Котёнок: руны поют! Пролезь в кошачий лаз у западной стены (зажмись в проёме).".into()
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
        // Kitten squeezes into the cat flap -> latch unlocks, gate rises, portal opens.
        kitten.position = [CAT_FLAP_ZONE[0], 0.0, CAT_FLAP_ZONE[2]];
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
    fn host_echo_triggers_only_near_bell_and_is_throttled() {
        let mut world = WorldState::new();
        let (_, mut kitten) = spawn_players();
        assert!(world.host_echo_pulse(&kitten).is_none());
        kitten.position = BELL_ZONE_CENTER;
        let events = world.host_echo_pulse(&kitten).expect("echo");
        assert_eq!(events, vec![WorldEvent::PulseStarted { slot: 1 }]);
        assert_eq!(world.pulses.len(), 1);
        assert!(world.host_echo_pulse(&kitten).is_none(), "cooldown");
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
}
