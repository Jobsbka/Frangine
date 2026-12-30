//! «GA Vision» overlay: projects the live CGA scene (spheres, ray hits, normals,
//! motor axes, interaction zones, arena bounds and the resonance pulse sphere) into
//! screen-space lines drawn through the engine UI renderer.

use threetone::cga::CgaRay;
use threetone::render::Mat4;
use threetone::ui_core::{Color, UiDrawList};

use crate::gfx::V3;
use crate::hud::{
    color_f32, screen_cross, screen_ring, world_line, SLOT_LABEL_BALCONY, SLOT_LABEL_BELL,
    SLOT_LABEL_BOUNDARY, SLOT_LABEL_CRYSTALS, SLOT_LABEL_FLAP, SLOT_LABEL_GATE, SLOT_LABEL_LEVER,
    SLOT_LABEL_PORTAL, SLOT_LABEL_RUNE_0, SLOT_LABEL_RUNE_1, SLOT_LABEL_RUNE_2,
};
use crate::location::{GameplayScene, HitInfo, TargetKind, WorldState, ARENA_LIMIT};

pub struct GaVisionInput<'a> {
    pub view: &'a Mat4,
    pub projection: &'a Mat4,
    pub eye: V3,
    pub scene: &'a GameplayScene,
    pub world: &'a WorldState,
    pub hover: Option<HitInfo>,
    pub ray: Option<CgaRay>,
    pub width: f32,
    pub height: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OverlayStats {
    pub lines: usize,
    pub spheres: usize,
    pub zones: usize,
    pub labels: usize,
}

struct OverlayCanvas<'a> {
    list: &'a mut UiDrawList,
    view: &'a Mat4,
    projection: &'a Mat4,
    width: f32,
    height: f32,
    stats: OverlayStats,
}

impl OverlayCanvas<'_> {
    fn line(&mut self, a: V3, b: V3, thickness: f32, color: Color) -> Result<(), String> {
        if world_line(
            self.list,
            self.view,
            self.projection,
            a,
            b,
            self.width,
            self.height,
            thickness,
            color,
        )? {
            self.stats.lines += 1;
        }
        Ok(())
    }

    fn ring3d(
        &mut self,
        center: V3,
        axis_a: V3,
        axis_b: V3,
        radius: f32,
        segments: usize,
        thickness: f32,
        color: Color,
    ) -> Result<(), String> {
        for i in 0..segments {
            let a0 = std::f32::consts::TAU * i as f32 / segments as f32;
            let a1 = std::f32::consts::TAU * (i + 1) as f32 / segments as f32;
            let point = |a: f32| -> V3 {
                [
                    center[0] + (axis_a[0] * a.cos() + axis_b[0] * a.sin()) * radius,
                    center[1] + (axis_a[1] * a.cos() + axis_b[1] * a.sin()) * radius,
                    center[2] + (axis_a[2] * a.cos() + axis_b[2] * a.sin()) * radius,
                ]
            };
            self.line(point(a0), point(a1), thickness, color)?;
        }
        Ok(())
    }

    fn sphere_rings(
        &mut self,
        center: V3,
        radius: f32,
        segments: usize,
        thickness: f32,
        color: Color,
        ring_count: usize,
    ) -> Result<(), String> {
        self.ring3d(
            center,
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            radius,
            segments,
            thickness,
            color,
        )?;
        if ring_count >= 2 {
            self.ring3d(
                center,
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                radius,
                segments,
                thickness,
                color,
            )?;
        }
        if ring_count >= 3 {
            self.ring3d(
                center,
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                radius,
                segments,
                thickness,
                color,
            )?;
        }
        Ok(())
    }

    fn axes(&mut self, anchor: V3, length: f32) -> Result<(), String> {
        self.line(
            anchor,
            [anchor[0] + length, anchor[1], anchor[2]],
            2.0,
            color_f32([1.0, 0.36, 0.36], 0.95),
        )?;
        self.line(
            anchor,
            [anchor[0], anchor[1] + length, anchor[2]],
            2.0,
            color_f32([0.42, 1.0, 0.52], 0.95),
        )?;
        self.line(
            anchor,
            [anchor[0], anchor[1], anchor[2] + length],
            2.0,
            color_f32([0.45, 0.62, 1.0], 0.95),
        )
    }

    fn project(&self, point: V3) -> Option<(f32, f32)> {
        crate::gfx::project_to_screen(self.view, self.projection, point, self.width, self.height)
            .map(|(x, y, _)| (x, y))
    }
}

/// Screen-space anchor `(slot, (x, y))` for a projected GA label.
pub type LabelAnchor = (usize, (f32, f32));

/// Draws the GA Vision overlay into `list` and returns label anchors for text.
pub fn draw_ga_vision(
    list: &mut UiDrawList,
    input: &GaVisionInput<'_>,
) -> Result<(OverlayStats, Vec<LabelAnchor>), String> {
    let mut canvas = OverlayCanvas {
        list,
        view: input.view,
        projection: input.projection,
        width: input.width,
        height: input.height,
        stats: OverlayStats::default(),
    };
    let mut labels: Vec<LabelAnchor> = Vec::new();

    // --- CGA scene spheres + motor axes ----------------------------------
    for target in &input.scene.targets {
        if target.kind == TargetKind::Floor {
            continue;
        }
        let is_hovered = input.hover.is_some_and(|hit| hit.id == target.id);
        let interactive = target.kind.is_interactive()
            || matches!(
                target.kind,
                TargetKind::Knight | TargetKind::Kitten | TargetKind::Crystals
            );
        // Decorative props stay in the CGA scene for queries/hover, but GA Vision only
        // draws their cages when hovered so the overlay stays readable.
        if !interactive && !is_hovered {
            continue;
        }
        let base = target.color;
        let boosted = if is_hovered { 1.25 } else { 1.0 };
        let color = color_f32(
            [base[0] * boosted, base[1] * boosted, base[2] * boosted],
            if is_hovered {
                1.0
            } else if interactive {
                0.82
            } else {
                0.34
            },
        );
        let segments = if interactive { 18 } else { 12 };
        let thickness = if is_hovered {
            2.6
        } else if interactive {
            1.6
        } else {
            1.0
        };
        canvas.sphere_rings(
            target.anchor,
            target.radius,
            segments,
            thickness,
            color,
            if interactive { 3 } else { 2 },
        )?;
        canvas.stats.spheres += 1;

        if target.show_axes && (interactive || target.radius >= 0.6) {
            let len = (target.radius * 0.85).clamp(0.35, 0.95);
            canvas.axes(target.anchor, len)?;
        }

        if let Some(slot) = label_slot(target.kind) {
            try_push_label(
                &mut labels,
                slot,
                target.anchor,
                input.view,
                input.projection,
                input.width,
                input.height,
            );
        }
    }

    // --- Interaction zones on the floor ----------------------------------
    let zone_segments = 30usize;
    for zone in &input.scene.zones {
        let color = color_f32(zone.color, 0.85);
        for i in 0..zone_segments {
            let a0 = std::f32::consts::TAU * i as f32 / zone_segments as f32;
            let a1 = std::f32::consts::TAU * (i + 1) as f32 / zone_segments as f32;
            let p0 = [
                zone.center[0] + a0.cos() * zone.radius,
                zone.center[1] + 0.03,
                zone.center[2] + a0.sin() * zone.radius,
            ];
            let p1 = [
                zone.center[0] + a1.cos() * zone.radius,
                zone.center[1] + 0.03,
                zone.center[2] + a1.sin() * zone.radius,
            ];
            canvas.line(p0, p1, 1.8, color)?;
        }
        for i in 0..4 {
            let ang = std::f32::consts::TAU * i as f32 / 4.0;
            let p0 = [
                zone.center[0] + ang.cos() * zone.radius * 0.72,
                0.05,
                zone.center[2] + ang.sin() * zone.radius * 0.72,
            ];
            let p1 = [
                zone.center[0] + ang.cos() * zone.radius * 0.98,
                0.05,
                zone.center[2] + ang.sin() * zone.radius * 0.98,
            ];
            canvas.line(p0, p1, 1.3, color)?;
        }
        canvas.stats.zones += 1;
    }

    // --- Safe arena boundary ---------------------------------------------
    let boundary_color = color_f32([1.0, 0.42, 0.62], 0.7);
    let y = 0.06;
    let corners = [
        [-ARENA_LIMIT, y, -ARENA_LIMIT],
        [ARENA_LIMIT, y, -ARENA_LIMIT],
        [ARENA_LIMIT, y, ARENA_LIMIT],
        [-ARENA_LIMIT, y, ARENA_LIMIT],
    ];
    for i in 0..4 {
        canvas.line(corners[i], corners[(i + 1) % 4], 2.0, boundary_color)?;
    }
    for corner in corners {
        let before = labels.len();
        try_push_label(
            &mut labels,
            SLOT_LABEL_BOUNDARY,
            corner,
            input.view,
            input.projection,
            input.width,
            input.height,
        );
        if labels.len() > before {
            break;
        }
    }

    // --- Resonance pulse sphere / rings ----------------------------------
    for pulse in &input.world.pulses {
        let fade = pulse.fade();
        let alpha = (1.0 - fade).clamp(0.0, 1.0);
        let radius = pulse.radius().max(0.08);
        let color = color_f32([0.42, 1.0, 0.86], 0.25 + 0.7 * alpha);
        let thickness = 1.6 + 1.4 * alpha;
        let origin = pulse.origin;
        let segments = 40usize;
        canvas.ring3d(
            origin,
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            radius,
            segments,
            thickness,
            color,
        )?;
        canvas.ring3d(
            origin,
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            radius,
            segments,
            thickness,
            color,
        )?;
        canvas.ring3d(
            origin,
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            radius,
            segments,
            thickness,
            color,
        )?;
        canvas.ring3d(
            origin,
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            radius,
            segments,
            thickness * 0.8,
            color_f32([1.0, 0.85, 0.55], 0.75 * alpha),
        )?;
        canvas.ring3d(
            origin,
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            radius * 0.92,
            segments,
            thickness * 0.7,
            color,
        )?;
        // Link the pulse origin to already lit rune stones as analytic proof.
        for (index, lit) in input.world.runes_lit.iter().enumerate() {
            if !*lit {
                continue;
            }
            let rune = crate::location::RUNE_POS[index];
            canvas.line(
                origin,
                [rune[0], 1.6, rune[2]],
                1.2 + alpha,
                color_f32([0.55, 1.0, 0.9], 0.25 + 0.45 * alpha),
            )?;
        }
    }

    // --- Cursor ray + hit point + normal ---------------------------------
    let ray_color = color_f32([1.0, 0.9, 0.6], 0.92);
    if let Some(hit) = input.hover {
        let origin = input.ray.as_ref().map_or(input.eye, CgaRay::origin);
        canvas.line(origin, hit.point, 1.8, ray_color)?;
        if let Some((sx, sy)) = canvas.project(hit.point) {
            screen_ring(canvas.list, (sx, sy), 11.0, 2.0, ray_color, 20)?;
            screen_cross(canvas.list, (sx, sy), 5.0, 1.8, ray_color)?;
        }
        let normal_end = [
            hit.point[0] + hit.normal[0] * 0.55,
            hit.point[1] + hit.normal[1] * 0.55,
            hit.point[2] + hit.normal[2] * 0.55,
        ];
        canvas.line(
            hit.point,
            normal_end,
            2.2,
            color_f32([1.0, 0.45, 0.45], 0.95),
        )?;
        if let Some((sx, sy)) = canvas.project(normal_end) {
            screen_cross(
                canvas.list,
                (sx, sy),
                3.5,
                1.6,
                color_f32([1.0, 0.45, 0.45], 0.95),
            )?;
        }
    } else if let Some(ray) = input.ray.as_ref() {
        let origin = ray.origin();
        let dir = ray.direction();
        let end = [
            origin[0] + dir[0] * 16.0,
            origin[1] + dir[1] * 16.0,
            origin[2] + dir[2] * 16.0,
        ];
        canvas.line(origin, end, 1.4, color_f32([1.0, 0.9, 0.6], 0.55))?;
    }

    canvas.stats.labels = labels.len();
    Ok((canvas.stats, labels))
}

/// Place a GA label anchor, skipping anchors that fall under HUD panels or collide
/// with an already placed label (keeps the overlay readable on a 1920×1080 window).
fn try_push_label(
    labels: &mut Vec<LabelAnchor>,
    slot: usize,
    world: V3,
    view: &Mat4,
    projection: &Mat4,
    width: f32,
    height: f32,
) {
    let Some((sx, sy, _)) = crate::gfx::project_to_screen(view, projection, world, width, height)
    else {
        return;
    };
    let x = sx + 14.0;
    let y = sy - 30.0;
    // Keep labels clear of the top panels (~33% of height) and the bottom hint panel.
    if x < 12.0 || x > width - 240.0 || y < height * 0.33 || y > height * 0.88 {
        return;
    }
    let overlaps = labels
        .iter()
        .any(|(_, (lx, ly))| (lx - x).abs() < 170.0 && (ly - y).abs() < 22.0);
    if overlaps {
        return;
    }
    labels.push((slot, (x, y)));
}

fn label_slot(kind: TargetKind) -> Option<usize> {
    match kind {
        TargetKind::Lever => Some(SLOT_LABEL_LEVER),
        TargetKind::Gate => Some(SLOT_LABEL_GATE),
        TargetKind::Portal => Some(SLOT_LABEL_PORTAL),
        TargetKind::Bell => Some(SLOT_LABEL_BELL),
        TargetKind::CatFlap => Some(SLOT_LABEL_FLAP),
        TargetKind::Balcony => Some(SLOT_LABEL_BALCONY),
        TargetKind::RuneStone(0) => Some(SLOT_LABEL_RUNE_0),
        TargetKind::RuneStone(1) => Some(SLOT_LABEL_RUNE_1),
        TargetKind::RuneStone(2) => Some(SLOT_LABEL_RUNE_2),
        TargetKind::Crystals => Some(SLOT_LABEL_CRYSTALS),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::location::{GameplayScene, WorldState};
    use threetone::render::Camera;

    fn test_camera() -> Camera {
        let mut camera = Camera::default();
        camera
            .set_perspective(75.0_f32.to_radians(), 1920.0 / 1080.0, 0.1, 80.0)
            .expect("perspective");
        camera
            .look_at([0.0, 1.8, 3.5], [0.0, 1.5, -5.0], [0.0, 1.0, 0.0])
            .expect("look_at");
        camera
    }

    #[test]
    fn ga_vision_draws_spheres_zones_and_labels() {
        let scene = GameplayScene::build().expect("scene");
        let world = WorldState::new();
        let camera = test_camera();
        let mut list = UiDrawList::new();
        let input = GaVisionInput {
            view: camera.view(),
            projection: camera.projection(),
            eye: [0.0, 1.8, 3.5],
            scene: &scene,
            world: &world,
            hover: None,
            ray: None,
            width: 1920.0,
            height: 1080.0,
        };
        let (stats, labels) = draw_ga_vision(&mut list, &input).expect("overlay");
        assert!(stats.spheres >= 10);
        assert!(stats.zones >= 5);
        assert!(stats.lines > 200);
        assert!(!labels.is_empty());
        assert!(!list.batches.is_empty());
        assert!(list.total_vertices() > 1000);

        let mut world = WorldState::new();
        let _ = world.trigger_resonance(1, [1.5, 0.35, 0.0]);
        let mut list_pulse = UiDrawList::new();
        let input_pulse = GaVisionInput {
            world: &world,
            ..input
        };
        let (stats_pulse, _) = draw_ga_vision(&mut list_pulse, &input_pulse).expect("overlay");
        assert!(stats_pulse.lines > stats.lines);
    }

    #[test]
    fn ga_vision_handles_hover_hit() {
        let scene = GameplayScene::build().expect("scene");
        let world = WorldState::new();
        let camera = test_camera();
        let ray = CgaRay::new([0.0, 1.8, 3.5], [0.0, 0.0, -1.0]).expect("ray");
        let hit = scene.nearest_hit(&ray, 40.0).expect("query");
        assert!(hit.is_some());
        let mut list = UiDrawList::new();
        let input = GaVisionInput {
            view: camera.view(),
            projection: camera.projection(),
            eye: [0.0, 1.8, 3.5],
            scene: &scene,
            world: &world,
            hover: hit,
            ray: Some(ray),
            width: 1920.0,
            height: 1080.0,
        };
        let (stats, _) = draw_ga_vision(&mut list, &input).expect("overlay");
        assert!(stats.lines > 50);
    }
}
