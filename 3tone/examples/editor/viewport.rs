//! Viewport direct-manipulation math: camera projection, ray picking, object
//! world bounds, gizmo layout/hit-testing and deterministic snap helpers.
//!
//! All functions are pure and validate finite inputs; UI/rendering layers feed
//! them the current [`ViewportState`] and a logical-pixel viewport rectangle so
//! editor picking matches the rendered 3D camera exactly.

use std::collections::BTreeMap;

use threetone::environment_kit::{
    build_module, KitBounds, KitModuleId, KitParams, MAX_PARAMS_SCALE, MIN_PARAMS_SCALE,
};
use threetone::ga::Motor;
use threetone::native_scene::NativeObject;
use threetone::ui_core::{Rect, Vec2};

use crate::model::{TransformSpace, ViewportState, ViewportTool};

/// Vertical field of view used by the editor 3D viewport and shared with picking.
pub const VIEWPORT_FOV_Y: f32 = 0.85;
/// Near plane distance used by the editor 3D camera.
pub const VIEWPORT_NEAR: f32 = 0.1;
/// Gizmo axis length on screen in logical pixels.
pub const GIZMO_PIXEL_LENGTH: f32 = 78.0;
/// Gizmo rotation ring radius on screen in logical pixels.
pub const GIZMO_RING_PIXELS: f32 = 64.0;
/// Screen hit tolerance for translate gizmo axes.
pub const MOVE_HIT_TOLERANCE: f32 = 8.0;
/// Screen hit tolerance for uniform scale gizmo axes.
pub const SCALE_HIT_TOLERANCE: f32 = 9.0;
/// Screen hit tolerance for rotation ring arcs.
pub const ROTATE_HIT_TOLERANCE: f32 = 7.0;
/// Rotation snapping step in degrees.
pub const ANGLE_SNAP_DEG: f32 = 15.0;
/// Uniform scale snapping step.
pub const SCALE_SNAP_STEP: f32 = 0.05;
/// Number of segments used to tessellate projected rotation rings.
const RING_SEGMENTS: usize = 40;

/// World coordinate axis used by the transform gizmo.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GizmoAxis {
    /// X axis (red).
    X,
    /// Y axis (green).
    Y,
    /// Z axis (blue).
    Z,
}

impl GizmoAxis {
    /// All axes in deterministic order.
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    /// Stable index in `0..3`.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }

    /// Unit vector in world space.
    #[must_use]
    pub const fn unit(self) -> [f32; 3] {
        match self {
            Self::X => [1.0, 0.0, 0.0],
            Self::Y => [0.0, 1.0, 0.0],
            Self::Z => [0.0, 0.0, 1.0],
        }
    }

    /// Short axis label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
        }
    }
}

/// Axis-aligned world-space bounds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds3 {
    /// Minimum corner.
    pub min: [f32; 3],
    /// Maximum corner.
    pub max: [f32; 3],
}

impl Bounds3 {
    /// Validate a kit bounds value into finite world bounds.
    #[must_use]
    pub fn from_kit(bounds: KitBounds) -> Option<Self> {
        let out = Self {
            min: bounds.min,
            max: bounds.max,
        };
        let finite = out
            .min
            .iter()
            .chain(out.max.iter())
            .all(|value| value.is_finite());
        if finite
            && out.min[0] <= out.max[0]
            && out.min[1] <= out.max[1]
            && out.min[2] <= out.max[2]
        {
            Some(out)
        } else {
            None
        }
    }

    /// Transform local bounds corners by a rigid motor and return world AABB.
    #[must_use]
    pub fn transformed(local: KitBounds, transform: &Motor) -> Option<Self> {
        if !local.is_valid() {
            return None;
        }
        let corners = [
            [local.min[0], local.min[1], local.min[2]],
            [local.max[0], local.min[1], local.min[2]],
            [local.min[0], local.max[1], local.min[2]],
            [local.max[0], local.max[1], local.min[2]],
            [local.min[0], local.min[1], local.max[2]],
            [local.max[0], local.min[1], local.max[2]],
            [local.min[0], local.max[1], local.max[2]],
            [local.max[0], local.max[1], local.max[2]],
        ];
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for corner in corners {
            let world = transform.apply_point(corner).ok()?;
            if world.iter().any(|value| !value.is_finite()) {
                return None;
            }
            for axis in 0..3 {
                min[axis] = min[axis].min(world[axis]);
                max[axis] = max[axis].max(world[axis]);
            }
        }
        Self::from_kit(KitBounds { min, max })
    }

    /// Bounds center.
    #[must_use]
    pub fn center(&self) -> [f32; 3] {
        [
            (self.min[0] + self.max[0]) * 0.5,
            (self.min[1] + self.max[1]) * 0.5,
            (self.min[2] + self.max[2]) * 0.5,
        ]
    }

    /// Half extents along each axis.
    #[must_use]
    pub fn half_extents(&self) -> [f32; 3] {
        [
            (self.max[0] - self.min[0]) * 0.5,
            (self.max[1] - self.min[1]) * 0.5,
            (self.max[2] - self.min[2]) * 0.5,
        ]
    }

    /// Eight corners in deterministic order.
    #[must_use]
    pub fn corners(&self) -> [[f32; 3]; 8] {
        [
            [self.min[0], self.min[1], self.min[2]],
            [self.max[0], self.min[1], self.min[2]],
            [self.min[0], self.max[1], self.min[2]],
            [self.max[0], self.max[1], self.min[2]],
            [self.min[0], self.min[1], self.max[2]],
            [self.max[0], self.min[1], self.max[2]],
            [self.min[0], self.max[1], self.max[2]],
            [self.max[0], self.max[1], self.max[2]],
        ]
    }
}

/// Key for the deterministic cache of generated module bounds.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct LocalBoundsKey {
    module: KitModuleId,
    seed: u64,
    scale: u32,
    variant: u8,
    moss: u32,
    glow: u32,
}

impl LocalBoundsKey {
    /// Build a cache key from module id and parameters.
    #[must_use]
    pub fn new(module: KitModuleId, params: &KitParams) -> Self {
        Self {
            module,
            seed: params.seed,
            scale: params.scale.to_bits(),
            variant: params.variant,
            moss: params.moss.to_bits(),
            glow: params.glow.to_bits(),
        }
    }
}

/// Cached local-module summary used for bounds and inspector anchor counts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalModuleInfo {
    /// Local-space bounds including `params.scale`.
    pub bounds: KitBounds,
    /// Number of anchors emitted by the module.
    pub anchors: usize,
}

/// Compute or fetch local module bounds/anchor count from the cache.
#[must_use]
pub fn module_info_cached(
    cache: &mut BTreeMap<LocalBoundsKey, LocalModuleInfo>,
    module: KitModuleId,
    params: &KitParams,
) -> Option<LocalModuleInfo> {
    let key = LocalBoundsKey::new(module, params);
    if let Some(info) = cache.get(&key) {
        return Some(*info);
    }
    let built = build_module(module, params).ok()?;
    if !built.bounds.is_valid() {
        return None;
    }
    let info = LocalModuleInfo {
        bounds: built.bounds,
        anchors: built.anchors.len(),
    };
    cache.insert(key, info);
    Some(info)
}

/// World-space AABB of one native scene object including `params.scale`.
#[must_use]
pub fn object_world_bounds(
    cache: &mut BTreeMap<LocalBoundsKey, LocalModuleInfo>,
    object: &NativeObject,
) -> Option<Bounds3> {
    if object.validate().is_err() {
        return None;
    }
    let info = module_info_cached(cache, object.module, &object.params)?;
    Bounds3::transformed(info.bounds, &object.transform)
}

/// A projected point on screen (logical viewport pixels).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projected {
    /// Logical screen position.
    pub screen: Vec2,
    /// Positive camera-space depth (distance along camera forward).
    pub depth: f32,
}

/// Camera-space ray expressed in world coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    /// Ray origin (camera eye).
    pub origin: [f32; 3],
    /// Unit ray direction.
    pub direction: [f32; 3],
}

/// Projection helper matching the 3D viewport camera exactly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewProjector {
    /// Logical viewport content rectangle.
    pub rect: Rect,
    /// Camera eye.
    pub eye: [f32; 3],
    /// Unit camera forward direction.
    pub forward: [f32; 3],
    /// Unit camera right direction.
    pub right: [f32; 3],
    /// Unit camera up direction.
    pub up: [f32; 3],
    /// Viewport aspect ratio.
    pub aspect: f32,
    /// `tan(fov_y / 2)`.
    pub tan_half: f32,
}

impl ViewProjector {
    /// Build a projector for the current viewport camera and content rectangle.
    #[must_use]
    pub fn new(rect: Rect, viewport: &ViewportState) -> Option<Self> {
        let width = rect.width();
        let height = rect.height();
        if !rect.min.is_finite()
            || !rect.max.is_finite()
            || !width.is_finite()
            || !height.is_finite()
            || width < 1.0
            || height < 1.0
        {
            return None;
        }
        let eye = viewport.eye();
        let target = viewport.target;
        if eye.iter().any(|value| !value.is_finite())
            || target.iter().any(|value| !value.is_finite())
        {
            return None;
        }
        let forward = normalize_vec3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]])?;
        let right = normalize_vec3(cross_vec3(forward, [0.0, 1.0, 0.0]))?;
        let up = cross_vec3(right, forward);
        let aspect = width / height;
        let tan_half = (VIEWPORT_FOV_Y * 0.5).tan();
        if !aspect.is_finite() || aspect <= 0.0 || !tan_half.is_finite() || tan_half <= 0.0 {
            return None;
        }
        Some(Self {
            rect,
            eye,
            forward,
            right,
            up,
            aspect,
            tan_half,
        })
    }

    /// Project a world point to logical viewport pixels.
    #[must_use]
    pub fn project(&self, point: [f32; 3]) -> Option<Projected> {
        if point.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let relative = [
            point[0] - self.eye[0],
            point[1] - self.eye[1],
            point[2] - self.eye[2],
        ];
        let depth = dot_vec3(relative, self.forward);
        if !depth.is_finite() || depth <= VIEWPORT_NEAR {
            return None;
        }
        let x_cam = dot_vec3(relative, self.right);
        let y_cam = dot_vec3(relative, self.up);
        let ndc_x = x_cam / (depth * self.tan_half * self.aspect);
        let ndc_y = y_cam / (depth * self.tan_half);
        if !ndc_x.is_finite() || !ndc_y.is_finite() {
            return None;
        }
        let x = self.rect.min.x + (ndc_x * 0.5 + 0.5) * self.rect.width();
        let y = self.rect.min.y + (0.5 - ndc_y * 0.5) * self.rect.height();
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        Some(Projected {
            screen: Vec2::new(x, y),
            depth,
        })
    }

    /// Build a world-space ray from a logical viewport pixel.
    #[must_use]
    pub fn ray(&self, cursor: Vec2) -> Option<Ray> {
        if !cursor.is_finite() || !self.rect.contains(cursor) {
            return None;
        }
        let nx = ((cursor.x - self.rect.min.x) / self.rect.width()) * 2.0 - 1.0;
        let ny = 1.0 - ((cursor.y - self.rect.min.y) / self.rect.height()) * 2.0;
        let direction = normalize_vec3([
            self.forward[0]
                + self.right[0] * nx * self.aspect * self.tan_half
                + self.up[0] * ny * self.tan_half,
            self.forward[1]
                + self.right[1] * nx * self.aspect * self.tan_half
                + self.up[1] * ny * self.tan_half,
            self.forward[2]
                + self.right[2] * nx * self.aspect * self.tan_half
                + self.up[2] * ny * self.tan_half,
        ])?;
        Some(Ray {
            origin: self.eye,
            direction,
        })
    }

    /// World units covered by one logical pixel at `point`'s depth.
    #[must_use]
    pub fn world_per_pixel(&self, point: [f32; 3]) -> Option<f32> {
        if point.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let relative = [
            point[0] - self.eye[0],
            point[1] - self.eye[1],
            point[2] - self.eye[2],
        ];
        let depth = dot_vec3(relative, self.forward);
        if !depth.is_finite() || depth <= VIEWPORT_NEAR {
            return None;
        }
        let value = (2.0 * depth * self.tan_half) / self.rect.height();
        (value.is_finite() && value > 0.0).then_some(value)
    }
}

/// Intersect a ray with an AABB, returning the nearest non-negative distance.
#[must_use]
pub fn ray_intersect_bounds(ray: &Ray, bounds: &Bounds3) -> Option<f32> {
    if !ray.origin.iter().all(|value| value.is_finite())
        || !ray.direction.iter().all(|value| value.is_finite())
        || !bounds.min.iter().all(|value| value.is_finite())
        || !bounds.max.iter().all(|value| value.is_finite())
    {
        return None;
    }
    let mut t_min = 0.0_f32;
    let mut t_max = f32::INFINITY;
    for axis in 0..3 {
        let origin = ray.origin[axis];
        let direction = ray.direction[axis];
        if direction.abs() < 1.0e-8 {
            if origin < bounds.min[axis] || origin > bounds.max[axis] {
                return None;
            }
        } else {
            let inverse = 1.0 / direction;
            let mut t1 = (bounds.min[axis] - origin) * inverse;
            let mut t2 = (bounds.max[axis] - origin) * inverse;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            t_min = t_min.max(t1);
            t_max = t_max.min(t2);
            if t_min > t_max {
                return None;
            }
        }
    }
    if t_min.is_finite() && t_min >= 0.0 {
        Some(t_min)
    } else if t_max.is_finite() && t_max >= 0.0 {
        Some(0.0)
    } else {
        None
    }
}

/// Pick the nearest bounds hit by `ray`; ties prefer the lowest index.
#[must_use]
pub fn pick_nearest_bounds(ray: &Ray, bounds: &[Option<Bounds3>]) -> Option<(usize, f32)> {
    let mut best: Option<(usize, f32)> = None;
    for (index, item) in bounds.iter().enumerate() {
        let Some(bounds) = item else {
            continue;
        };
        let Some(distance) = ray_intersect_bounds(ray, bounds) else {
            continue;
        };
        if !distance.is_finite() {
            continue;
        }
        let replace = match best {
            None => true,
            Some((_, current)) => distance < current,
        };
        if replace {
            best = Some((index, distance));
        }
    }
    best
}

/// Projected world bounds rectangle on screen, or `None` if any corner is
/// behind the camera.
#[must_use]
pub fn bounds_screen_rect(projector: &ViewProjector, bounds: &Bounds3) -> Option<Rect> {
    let mut min = Vec2::new(f32::INFINITY, f32::INFINITY);
    let mut max = Vec2::new(f32::NEG_INFINITY, f32::NEG_INFINITY);
    for corner in bounds.corners() {
        let projected = projector.project(corner)?;
        min = min.min(projected.screen);
        max = max.max(projected.screen);
    }
    if !min.is_finite() || !max.is_finite() || max.x <= min.x || max.y <= min.y {
        return None;
    }
    Rect::new(min, max).ok()
}

/// Screen-space layout of the transform gizmo for one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct GizmoFrame {
    /// Gizmo origin in world space (selected object position).
    pub origin_world: [f32; 3],
    /// World-space unit directions of the X/Y/Z axes (world or local).
    pub axes_world: [[f32; 3]; 3],
    /// Projected gizmo origin.
    pub origin: Vec2,
    /// Projected tips of the X/Y/Z axis segments.
    pub axis_tips: [Vec2; 3],
    /// World length of each axis segment at the gizmo origin depth.
    pub axis_length_world: f32,
    /// Projected rotation rings (empty unless tool is Rotate).
    pub rings: [Vec<Vec2>; 3],
}

impl GizmoFrame {
    /// Screen-space axis direction and length in pixels for `axis`.
    #[must_use]
    pub fn axis_screen(&self, axis: GizmoAxis) -> Option<(Vec2, f32)> {
        let tip = self.axis_tips[axis.index()];
        let delta = tip - self.origin;
        let length = delta.length();
        if !length.is_finite() || length < 1.0e-3 {
            return None;
        }
        Some((delta * (1.0 / length), length))
    }
}

/// Build the screen-space transform gizmo for a selected object's transform.
#[must_use]
pub fn build_gizmo_frame(
    projector: &ViewProjector,
    transform: &Motor,
    space: TransformSpace,
    tool: ViewportTool,
) -> Option<GizmoFrame> {
    if tool == ViewportTool::Select {
        return None;
    }
    let origin_world = transform.apply_point([0.0, 0.0, 0.0]).ok()?;
    if origin_world.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let quaternion = transform.to_quaternion().ok()?;
    let mut axes_world = [[0.0_f32; 3]; 3];
    for axis in GizmoAxis::ALL {
        let unit = axis.unit();
        let vector = match space {
            TransformSpace::World => unit,
            TransformSpace::Local => {
                let rotated = quaternion.rotate(threetone::math::Vector3 {
                    x: unit[0],
                    y: unit[1],
                    z: unit[2],
                });
                [rotated.x, rotated.y, rotated.z]
            }
        };
        axes_world[axis.index()] = normalize_vec3(vector)?;
    }
    let origin = projector.project(origin_world)?.screen;
    let world_per_pixel = projector.world_per_pixel(origin_world)?;
    let axis_length_world = world_per_pixel * GIZMO_PIXEL_LENGTH;
    if !axis_length_world.is_finite() || axis_length_world <= 0.0 {
        return None;
    }
    let mut axis_tips = [origin; 3];
    for axis in GizmoAxis::ALL {
        let direction = axes_world[axis.index()];
        let tip_world = [
            origin_world[0] + direction[0] * axis_length_world,
            origin_world[1] + direction[1] * axis_length_world,
            origin_world[2] + direction[2] * axis_length_world,
        ];
        axis_tips[axis.index()] = projector.project(tip_world)?.screen;
    }
    let mut rings: [Vec<Vec2>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    if tool == ViewportTool::Rotate {
        let ring_radius = axis_length_world * (GIZMO_RING_PIXELS / GIZMO_PIXEL_LENGTH);
        if ring_radius.is_finite() && ring_radius > 0.0 {
            for axis in GizmoAxis::ALL {
                let index = axis.index();
                let u = axes_world[(index + 1) % 3];
                let v = axes_world[(index + 2) % 3];
                let mut points = Vec::with_capacity(RING_SEGMENTS + 1);
                let mut valid = true;
                for step in 0..=RING_SEGMENTS {
                    let angle = std::f32::consts::TAU * (step as f32) / (RING_SEGMENTS as f32);
                    let (sin, cos) = angle.sin_cos();
                    let point = [
                        origin_world[0] + (u[0] * cos + v[0] * sin) * ring_radius,
                        origin_world[1] + (u[1] * cos + v[1] * sin) * ring_radius,
                        origin_world[2] + (u[2] * cos + v[2] * sin) * ring_radius,
                    ];
                    if let Some(projected) = projector.project(point) {
                        points.push(projected.screen);
                    } else {
                        valid = false;
                        break;
                    }
                }
                if valid && points.len() >= 2 {
                    rings[index] = points;
                }
            }
        }
    }
    Some(GizmoFrame {
        origin_world,
        axes_world,
        origin,
        axis_tips,
        axis_length_world,
        rings,
    })
}

/// Hit-test the active gizmo at `cursor`, returning the closest axis handle.
#[must_use]
pub fn hit_test_gizmo(frame: &GizmoFrame, tool: ViewportTool, cursor: Vec2) -> Option<GizmoAxis> {
    if !cursor.is_finite() {
        return None;
    }
    match tool {
        ViewportTool::Select => None,
        ViewportTool::Move | ViewportTool::Scale => {
            let tolerance = if tool == ViewportTool::Move {
                MOVE_HIT_TOLERANCE
            } else {
                SCALE_HIT_TOLERANCE
            };
            let mut best: Option<(GizmoAxis, f32)> = None;
            for axis in GizmoAxis::ALL {
                let tip = frame.axis_tips[axis.index()];
                let distance =
                    point_segment_distance(cursor, frame.origin, tip).min((cursor - tip).length());
                if distance <= tolerance && best.map_or(true, |(_, current)| distance < current) {
                    best = Some((axis, distance));
                }
            }
            best.map(|(axis, _)| axis)
        }
        ViewportTool::Rotate => {
            let mut best: Option<(GizmoAxis, f32)> = None;
            for axis in GizmoAxis::ALL {
                let ring = &frame.rings[axis.index()];
                if ring.len() < 2 {
                    continue;
                }
                let mut min_distance = f32::INFINITY;
                for pair in ring.windows(2) {
                    let distance = point_segment_distance(cursor, pair[0], pair[1]);
                    if distance < min_distance {
                        min_distance = distance;
                    }
                }
                if min_distance <= ROTATE_HIT_TOLERANCE
                    && best.map_or(true, |(_, current)| min_distance < current)
                {
                    best = Some((axis, min_distance));
                }
            }
            best.map(|(axis, _)| axis)
        }
    }
}

/// Snap a finite value to the nearest multiple of a positive step.
#[must_use]
pub fn snap_to_step(value: f32, step: f32) -> f32 {
    if !value.is_finite() {
        return value;
    }
    if !step.is_finite() || step <= 0.0 {
        return value;
    }
    let snapped = (value / step).round() * step;
    if snapped.is_finite() {
        snapped
    } else {
        value
    }
}

/// Normalize an angle into `(-pi, pi]`.
#[must_use]
pub fn wrap_angle(mut radians: f32) -> f32 {
    if !radians.is_finite() {
        return 0.0;
    }
    let tau = std::f32::consts::TAU;
    let pi = std::f32::consts::PI;
    radians = (radians + pi).rem_euclid(tau) - pi;
    if radians <= -pi {
        radians += tau;
    }
    radians
}

/// Compute a translated rigid motor from a move-axis drag.
///
/// `screen_axis` is the unit screen direction of the axis, `world_per_pixel`
/// converts screen pixels along that axis into world units, and `snap` stores
/// the optional world-space step. When `world_axis_index` is set, snapping
/// aligns the absolute world coordinate (grid snapping); otherwise the drag
/// delta itself is snapped (local-axis dragging).
#[must_use]
pub fn drag_move_transform(
    start_transform: &Motor,
    start_pos: [f32; 3],
    axis_world: [f32; 3],
    world_axis_index: Option<usize>,
    screen_axis: Vec2,
    world_per_pixel: f32,
    cursor_delta: Vec2,
    snap: Option<f32>,
) -> Option<Motor> {
    if !start_pos.iter().all(|value| value.is_finite())
        || !axis_world.iter().all(|value| value.is_finite())
        || !screen_axis.is_finite()
        || !cursor_delta.is_finite()
        || !world_per_pixel.is_finite()
        || world_per_pixel <= 0.0
    {
        return None;
    }
    let mut delta_world = cursor_delta.dot(screen_axis) * world_per_pixel;
    if let Some(step) = snap {
        if step.is_finite() && step > 0.0 {
            if let Some(index) = world_axis_index.filter(|index| *index < 3) {
                let snapped = snap_to_step(start_pos[index] + delta_world, step);
                delta_world = snapped - start_pos[index];
            } else {
                delta_world = snap_to_step(delta_world, step);
            }
        }
    }
    if !delta_world.is_finite() {
        return None;
    }
    let translation = Motor::translation(
        axis_world[0] * delta_world,
        axis_world[1] * delta_world,
        axis_world[2] * delta_world,
    )
    .ok()?;
    let transform = translation.compose(start_transform).ok()?;
    transform.apply_point([0.0, 0.0, 0.0]).ok()?;
    Some(transform)
}

/// Compute the rotation angle for a rotation-ring drag.
///
/// The angle follows the screen-space cursor sweep around the gizmo origin;
/// its sign is chosen so the ring rotates with the pointer for the camera side
/// the axis is facing. Optional `snap` is in radians (e.g. 15 degrees).
#[must_use]
pub fn drag_rotate_angle(
    origin: Vec2,
    start_cursor: Vec2,
    cursor: Vec2,
    axis_world: [f32; 3],
    camera_forward: [f32; 3],
    snap: Option<f32>,
) -> f32 {
    if !origin.is_finite()
        || !start_cursor.is_finite()
        || !cursor.is_finite()
        || !axis_world.iter().all(|value| value.is_finite())
        || !camera_forward.iter().all(|value| value.is_finite())
    {
        return 0.0;
    }
    let start = (-(start_cursor.y - origin.y)).atan2(start_cursor.x - origin.x);
    let current = (-(cursor.y - origin.y)).atan2(cursor.x - origin.x);
    let screen_delta = wrap_angle(current - start);
    let facing = dot_vec3(axis_world, camera_forward);
    let sign = if facing <= 0.0 { 1.0 } else { -1.0 };
    let mut angle = screen_delta * sign;
    if let Some(step) = snap {
        if step.is_finite() && step > 0.0 {
            angle = snap_to_step(angle, step);
        }
    }
    if angle.is_finite() {
        angle
    } else {
        0.0
    }
}

/// Rotate a rigid motor around a world-space pivot point.
#[must_use]
pub fn rotate_about_pivot(
    start_transform: &Motor,
    pivot: [f32; 3],
    axis_world: [f32; 3],
    angle: f32,
) -> Option<Motor> {
    if !pivot.iter().all(|value| value.is_finite())
        || !axis_world.iter().all(|value| value.is_finite())
        || !angle.is_finite()
    {
        return None;
    }
    let rotation = Motor::rotation(axis_world, angle).ok()?;
    let to_origin = Motor::translation(-pivot[0], -pivot[1], -pivot[2]).ok()?;
    let back = Motor::translation(pivot[0], pivot[1], pivot[2]).ok()?;
    let world = back.compose(&rotation).ok()?.compose(&to_origin).ok()?;
    let result = world.compose(start_transform).ok()?;
    result.apply_point([0.0, 0.0, 0.0]).ok()?;
    Some(result)
}

/// Compute the uniform scale for a scale-axis drag within kit limits.
#[must_use]
pub fn drag_uniform_scale(start_scale: f32, cursor_delta: Vec2, snap: Option<f32>) -> f32 {
    if !start_scale.is_finite() || !cursor_delta.is_finite() {
        return 1.0;
    }
    let raw_delta = (cursor_delta.x - cursor_delta.y) / 140.0;
    let exponent = raw_delta.clamp(-8.0, 8.0);
    let mut scale = start_scale * exponent.exp();
    if !scale.is_finite() {
        scale = start_scale;
    }
    if let Some(step) = snap {
        if step.is_finite() && step > 0.0 {
            scale = snap_to_step(scale, step);
        }
    }
    scale.clamp(MIN_PARAMS_SCALE, MAX_PARAMS_SCALE)
}

fn dot_vec3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross_vec3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize_vec3(value: [f32; 3]) -> Option<[f32; 3]> {
    let length = dot_vec3(value, value).sqrt();
    if !length.is_finite() || length <= f32::EPSILON {
        return None;
    }
    let out = [value[0] / length, value[1] / length, value[2] / length];
    out.iter()
        .all(|component| component.is_finite())
        .then_some(out)
}

fn point_segment_distance(point: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let length_squared = ab.length_squared();
    if !length_squared.is_finite() || length_squared <= 1.0e-8 {
        return (point - a).length();
    }
    let t = ((point - a).dot(ab) / length_squared).clamp(0.0, 1.0);
    let closest = a + ab * t;
    (point - closest).length()
}

#[cfg(test)]
mod tests {
    use super::*;
    use threetone::environment_kit::KitParams;
    use threetone::ga::Motor;
    use threetone::ui_core::Vec2;

    fn test_rect() -> Rect {
        Rect::new(Vec2::new(100.0, 60.0), Vec2::new(700.0, 500.0)).unwrap()
    }

    fn test_viewport() -> ViewportState {
        ViewportState {
            yaw: 0.72,
            pitch: 0.4,
            distance: 18.5,
            target: [0.0, 1.3, 0.0],
            ..ViewportState::default()
        }
    }

    fn bounds_at(center: [f32; 3], half: f32) -> Bounds3 {
        Bounds3 {
            min: [center[0] - half, center[1] - half, center[2] - half],
            max: [center[0] + half, center[1] + half, center[2] + half],
        }
    }

    #[test]
    fn projection_round_trips_through_ray() {
        let rect = test_rect();
        let viewport = test_viewport();
        let projector = ViewProjector::new(rect, &viewport).unwrap();
        let point = [1.5, 2.0, -0.75];
        let projected = projector.project(point).unwrap();
        assert!(rect.contains(projected.screen));
        let ray = projector.ray(projected.screen).unwrap();
        // Ray through the projected point must pass back through it.
        let to_point = [
            point[0] - ray.origin[0],
            point[1] - ray.origin[1],
            point[2] - ray.origin[2],
        ];
        let distance = dot_vec3(to_point, to_point).sqrt();
        let along = dot_vec3(to_point, ray.direction);
        assert!(
            (along - distance).abs() < 1.0e-3,
            "ray misses point: {along} vs {distance}"
        );
        // Points behind the camera and invalid rects are rejected.
        assert!(
            ViewProjector::new(Rect::new(Vec2::ZERO, Vec2::ZERO).unwrap(), &viewport).is_none()
        );
        assert!(projector.ray(Vec2::new(0.0, 0.0)).is_none());
        assert!(projector.project(projector.eye).is_none());
    }

    #[test]
    fn picking_returns_nearest_bounds_and_handles_misses() {
        let rect = test_rect();
        let viewport = test_viewport();
        let projector = ViewProjector::new(rect, &viewport).unwrap();
        let near = projector.project([0.0, 1.0, 0.0]).unwrap().screen;
        let ray = projector.ray(near).unwrap();
        let bounds = vec![
            Some(bounds_at([0.0, 1.0, 6.0], 0.5)),
            Some(bounds_at([0.0, 1.0, 0.0], 0.8)),
            Some(bounds_at([0.0, 1.0, -4.0], 0.5)),
        ];
        let (index, _) = pick_nearest_bounds(&ray, &bounds).unwrap();
        assert_eq!(index, 1, "nearest object along the ray wins");
        // Empty bounds list and ray away from objects miss.
        assert!(pick_nearest_bounds(&ray, &[None, None]).is_none());
        let miss_ray = Ray {
            origin: ray.origin,
            direction: [0.0, 1.0, 0.0],
        };
        assert!(pick_nearest_bounds(&miss_ray, &bounds).is_none());
        // Degenerate ray inputs are rejected without panicking.
        let bad = Ray {
            origin: [f32::NAN, 0.0, 0.0],
            direction: [0.0, 0.0, 1.0],
        };
        assert!(pick_nearest_bounds(&bad, &bounds).is_none());
    }

    #[test]
    fn object_world_bounds_include_transform_and_uniform_scale() {
        let object = NativeObject {
            id: "crate".to_string(),
            module: KitModuleId::ArdenCrate,
            material: None,
            transform: Motor::translation(3.0, 1.0, -2.0).unwrap(),
            layer: threetone::environment_kit::SceneLayer::Props,
            collider: None,
            params: KitParams {
                scale: 1.0,
                ..KitParams::default()
            },
        };
        let mut cache = BTreeMap::new();
        let base = object_world_bounds(&mut cache, &object).unwrap();
        let mut scaled_object = object.clone();
        scaled_object.params.scale = 2.0;
        let scaled = object_world_bounds(&mut cache, &scaled_object).unwrap();
        let mut translated = object.clone();
        translated.transform = Motor::translation(7.0, 1.0, -2.0).unwrap();
        let moved = object_world_bounds(&mut cache, &translated).unwrap();
        let base_center = base.center();
        let scaled_center = scaled.center();
        let moved_center = moved.center();
        // Moving the transform shifts world bounds by the same delta; the
        // module's own local origin need not be at its bounds center.
        assert!((moved_center[0] - base_center[0] - 4.0).abs() < 1.0e-4);
        assert!((moved_center[1] - base_center[1]).abs() < 1.0e-4);
        assert!((moved_center[2] - base_center[2]).abs() < 1.0e-4);
        // Uniform scale scales the offset from the placement origin by 2x.
        assert!((scaled_center[0] - 3.0 - (base_center[0] - 3.0) * 2.0).abs() < 1.0e-4);
        let base_size = base.half_extents();
        let scaled_size = scaled.half_extents();
        assert!(
            (scaled_size[0] / base_size[0] - 2.0).abs() < 1.0e-4,
            "bounds must follow params.scale"
        );
        assert!(scaled_size[1] > base_size[1]);
        assert!(
            module_info_cached(&mut cache, object.module, &object.params)
                .unwrap()
                .anchors
                <= 16
        );
    }

    #[test]
    fn gizmo_hit_testing_selects_move_rotate_and_scale_handles() {
        let rect = test_rect();
        let viewport = test_viewport();
        let projector = ViewProjector::new(rect, &viewport).unwrap();
        let transform = Motor::translation(0.0, 1.0, 0.0).unwrap();
        let move_frame = build_gizmo_frame(
            &projector,
            &transform,
            TransformSpace::World,
            ViewportTool::Move,
        )
        .unwrap();
        for axis in GizmoAxis::ALL {
            let tip = move_frame.axis_tips[axis.index()];
            assert_eq!(
                hit_test_gizmo(&move_frame, ViewportTool::Move, tip),
                Some(axis),
                "axis {} tip hit",
                axis.label()
            );
            let mid = move_frame.origin + (tip - move_frame.origin) * 0.75;
            assert_eq!(
                hit_test_gizmo(&move_frame, ViewportTool::Move, mid),
                Some(axis)
            );
        }
        assert!(hit_test_gizmo(&move_frame, ViewportTool::Move, Vec2::new(0.0, 0.0)).is_none());

        let rotate_frame = build_gizmo_frame(
            &projector,
            &transform,
            TransformSpace::World,
            ViewportTool::Rotate,
        )
        .unwrap();
        let mut checked = 0;
        for axis in GizmoAxis::ALL {
            for point in &rotate_frame.rings[axis.index()] {
                if hit_test_gizmo(&rotate_frame, ViewportTool::Rotate, *point) == Some(axis) {
                    checked += 1;
                    break;
                }
            }
        }
        assert!(checked >= 2, "rotation rings must be hittable");

        let scale_frame = build_gizmo_frame(
            &projector,
            &transform,
            TransformSpace::World,
            ViewportTool::Scale,
        )
        .unwrap();
        for axis in GizmoAxis::ALL {
            let tip = scale_frame.axis_tips[axis.index()];
            assert_eq!(
                hit_test_gizmo(&scale_frame, ViewportTool::Scale, tip),
                Some(axis)
            );
        }
        assert!(build_gizmo_frame(
            &projector,
            &transform,
            TransformSpace::World,
            ViewportTool::Select
        )
        .is_none());
    }

    #[test]
    fn gizmo_local_axes_follow_object_rotation() {
        let rect = test_rect();
        let viewport = test_viewport();
        let projector = ViewProjector::new(rect, &viewport).unwrap();
        let transform = Motor::rotation([0.0, 1.0, 0.0], std::f32::consts::FRAC_PI_2).unwrap();
        let frame = build_gizmo_frame(
            &projector,
            &transform,
            TransformSpace::Local,
            ViewportTool::Move,
        )
        .unwrap();
        let local_x = frame.axes_world[0];
        assert!(local_x[2] < -0.99 || local_x[0].abs() < 0.01);
        let frame_world = build_gizmo_frame(
            &projector,
            &transform,
            TransformSpace::World,
            ViewportTool::Move,
        )
        .unwrap();
        assert!((frame_world.axes_world[0][0] - 1.0).abs() < 1.0e-5);
    }

    #[test]
    fn snap_and_drag_math_are_bounded_and_deterministic() {
        assert_eq!(snap_to_step(0.63, 0.25), 0.75);
        assert_eq!(snap_to_step(-0.63, 0.25), -0.75);
        assert_eq!(snap_to_step(1.0, 0.0), 1.0);
        assert_eq!(snap_to_step(f32::NAN, 0.25).is_nan(), true);
        assert!((wrap_angle(3.5) - (3.5 - std::f32::consts::TAU)).abs() < 1.0e-5);

        let start = Motor::translation(0.0, 0.0, 0.0).unwrap();
        let moved = drag_move_transform(
            &start,
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            Some(0),
            Vec2::new(1.0, 0.0),
            0.01,
            Vec2::new(37.0, 0.0),
            Some(0.25),
        )
        .unwrap();
        let pos = moved.apply_point([0.0, 0.0, 0.0]).unwrap();
        assert!((pos[0] - 0.25).abs() < 1.0e-4);
        assert!(pos[1].abs() < 1.0e-5 && pos[2].abs() < 1.0e-5);

        let angle = drag_rotate_angle(
            Vec2::new(100.0, 100.0),
            Vec2::new(160.0, 100.0),
            Vec2::new(100.0, 40.0),
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            Some(ANGLE_SNAP_DEG.to_radians()),
        );
        assert!((angle.abs() - 90.0_f32.to_radians()).abs() < 1.0e-4);
        let rotated = rotate_about_pivot(
            &start,
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            std::f32::consts::FRAC_PI_2,
        )
        .unwrap();
        let center = rotated.apply_point([1.0, 0.0, 0.0]).unwrap();
        assert!((center[0] - 1.0).abs() < 1.0e-4);
        assert!(center[2].abs() < 1.0e-4);

        let scaled = drag_uniform_scale(1.0, Vec2::new(140.0, 0.0), Some(SCALE_SNAP_STEP));
        assert!((scaled - 2.7).abs() < 1.0e-4);
        assert_eq!(
            drag_uniform_scale(7.9, Vec2::new(1000.0, 0.0), None),
            MAX_PARAMS_SCALE
        );
        assert_eq!(
            drag_uniform_scale(0.2, Vec2::new(-1000.0, 0.0), None),
            MIN_PARAMS_SCALE
        );
        assert!(drag_uniform_scale(f32::NAN, Vec2::new(1.0, 0.0), None).is_finite());
    }

    #[test]
    fn screen_bounds_rect_projects_all_corners() {
        let rect = test_rect();
        let viewport = test_viewport();
        let projector = ViewProjector::new(rect, &viewport).unwrap();
        let bounds = bounds_at([0.0, 1.5, 0.0], 1.2);
        let screen = bounds_screen_rect(&projector, &bounds).unwrap();
        assert!(rect.contains(screen.center()));
        assert!(screen.width() > 0.0 && screen.height() > 0.0);
        let behind = bounds_at([0.0, 1.5, 30.0], 0.2);
        assert!(bounds_screen_rect(&projector, &behind).is_none());
    }
}
