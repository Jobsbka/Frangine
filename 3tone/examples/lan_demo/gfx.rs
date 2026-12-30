//! Procedural mesh building, palette helpers and projection math for the LAN demo.
//!
//! Everything here is deterministic and dependency-free. All meshes are built from
//! flat-shaded quads/triangles with explicit normals and UVs in `0..=1` (the GL2
//! backend samples textures with `GL_CLAMP_TO_EDGE`, so tiling is done geometrically
//! by subdividing faces instead of repeating UVs).

use threetone::assets::{MeshAsset, Vertex3};
use threetone::ga::Motor;
use threetone::render::Mat4;

pub type V3 = [f32; 3];
pub type V2 = [f32; 2];
pub type UvRect = [f32; 4]; // [u0, v0, u1, v1]

/// Parse a `#RRGGBB` colour into linear-ish sRGB floats `0..=1`.
pub fn hex_rgb(hex: u32) -> V3 {
    let r = ((hex >> 16) & 0xFF) as f32 / 255.0;
    let g = ((hex >> 8) & 0xFF) as f32 / 255.0;
    let b = (hex & 0xFF) as f32 / 255.0;
    [r, g, b]
}

pub fn dot3(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross3(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn len3(a: V3) -> f32 {
    dot3(a, a).sqrt()
}

pub fn normalize3(v: V3) -> V3 {
    let n = len3(v);
    if !n.is_finite() || n <= 1e-8 {
        [0.0, 1.0, 0.0]
    } else {
        [v[0] / n, v[1] / n, v[2] / n]
    }
}

pub fn lerp3(a: V3, b: V3, t: f32) -> V3 {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

pub fn dist_xz(a: V3, b: V3) -> f32 {
    let dx = a[0] - b[0];
    let dz = a[2] - b[2];
    (dx * dx + dz * dz).sqrt()
}

/// Deterministic hash in `0..1` for procedural variation (no RNG state).
pub fn hash01(seed: u32) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    x = x.wrapping_mul(0x297A_2D39);
    x ^= x >> 15;
    (x & 0x00FF_FFFF) as f32 / 16_777_216.0
}

/// Basis `(u, v)` such that `u x v = normal` (for `+Y`: `u=+X, v=-Z`).
pub fn basis_for_normal(normal: V3) -> (V3, V3) {
    let n = normalize3(normal);
    let reference = if n[1].abs() > 0.9 {
        [0.0, 0.0, -1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = normalize3(cross3(reference, n));
    let v = normalize3(cross3(n, u));
    (u, v)
}

// ---------------------------------------------------------------------------
// Mat4 helpers (column-major, matching threetone::render)
// ---------------------------------------------------------------------------

pub fn mat4_mul_vec4(m: &Mat4, v: [f32; 4]) -> [f32; 4] {
    let mut out = [0.0_f32; 4];
    let mut row = 0usize;
    while row < 4 {
        out[row] = m[row] * v[0] + m[4 + row] * v[1] + m[8 + row] * v[2] + m[12 + row] * v[3];
        row += 1;
    }
    out
}

/// Project a world point to top-left screen pixels. Returns `None` behind the camera.
pub fn project_to_screen(
    view: &Mat4,
    projection: &Mat4,
    point: V3,
    width: f32,
    height: f32,
) -> Option<(f32, f32, f32)> {
    let view_pos = mat4_mul_vec4(view, [point[0], point[1], point[2], 1.0]);
    let clip = mat4_mul_vec4(projection, view_pos);
    if !clip[0].is_finite() || !clip[1].is_finite() || !clip[3].is_finite() || clip[3] <= 1e-4 {
        return None;
    }
    let ndc_x = clip[0] / clip[3];
    let ndc_y = clip[1] / clip[3];
    let x = (ndc_x * 0.5 + 0.5) * width;
    let y = (1.0 - (ndc_y * 0.5 + 0.5)) * height;
    Some((x, y, clip[3]))
}

/// Liang–Barsky clip of a screen-space segment against `[0,w] x [0,h]`.
pub fn clip_segment(
    a: (f32, f32),
    b: (f32, f32),
    width: f32,
    height: f32,
) -> Option<((f32, f32), (f32, f32))> {
    if !a.0.is_finite() || !a.1.is_finite() || !b.0.is_finite() || !b.1.is_finite() {
        return None;
    }
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let mut t0 = 0.0_f32;
    let mut t1 = 1.0_f32;
    let checks = [
        (-dx, a.0),
        (dx, width - a.0),
        (-dy, a.1),
        (dy, height - a.1),
    ];
    for (p, q) in checks {
        if p.abs() <= 1e-9 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    Some((
        (a.0 + t0 * dx, a.1 + t0 * dy),
        (a.0 + t1 * dx, a.1 + t1 * dy),
    ))
}

// ---------------------------------------------------------------------------
// Motor helpers
// ---------------------------------------------------------------------------

/// Compose `translation(position) * rot_y(yaw) * rot_x(pitch)`.
pub fn motor_pose(position: V3, yaw: f32, pitch: f32) -> Result<Motor, String> {
    let translation =
        Motor::translation(position[0], position[1], position[2]).map_err(|e| e.to_string())?;
    let rot_y = Motor::rotation([0.0, 1.0, 0.0], yaw).map_err(|e| e.to_string())?;
    let composed = translation.compose(&rot_y).map_err(|e| e.to_string())?;
    if pitch.abs() <= 1e-7 {
        return Ok(composed);
    }
    let rot_x = Motor::rotation([1.0, 0.0, 0.0], pitch).map_err(|e| e.to_string())?;
    composed.compose(&rot_x).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// MeshBuilder
// ---------------------------------------------------------------------------

pub struct MeshBuilder {
    vertices: Vec<Vertex3>,
    normals: Vec<V3>,
    indices: Vec<u32>,
}

impl MeshBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            vertices: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn base_index(&self) -> Result<u32, String> {
        u32::try_from(self.vertices.len())
            .map_err(|_| "число вершин меша превышает u32".to_string())
    }

    fn check_finite(points: &[V3]) -> Result<(), String> {
        if points
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
        {
            return Err("некорректная вершина процедурного меша".into());
        }
        Ok(())
    }

    pub fn push_quad(&mut self, corners: [V3; 4], normal: V3, uvs: [V2; 4]) -> Result<(), String> {
        Self::check_finite(&corners)?;
        let n = normalize3(normal);
        let base = self.base_index()?;
        for (corner, uv) in corners.into_iter().zip(uvs) {
            self.vertices.push(Vertex3::new(corner, uv));
            self.normals.push(n);
        }
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        Ok(())
    }

    pub fn push_triangle(
        &mut self,
        corners: [V3; 3],
        normal: V3,
        uvs: [V2; 3],
    ) -> Result<(), String> {
        Self::check_finite(&corners)?;
        let n = normalize3(normal);
        let base = self.base_index()?;
        for (corner, uv) in corners.into_iter().zip(uvs) {
            self.vertices.push(Vertex3::new(corner, uv));
            self.normals.push(n);
        }
        self.indices.extend_from_slice(&[base, base + 1, base + 2]);
        Ok(())
    }

    /// Push a quad subdivided into `tu x tv` cells; each cell maps the full `uv_rect`.
    /// `corners` are `[bottom-left, bottom-right, top-right, top-left]`.
    pub fn push_quad_tiled(
        &mut self,
        corners: [V3; 4],
        normal: V3,
        tiles_u: u32,
        tiles_v: u32,
        uv_rect: UvRect,
    ) -> Result<(), String> {
        let tu = tiles_u.max(1);
        let tv = tiles_v.max(1);
        let p = |u: f32, v: f32| -> V3 {
            let bottom = lerp3(corners[0], corners[1], u);
            let top = lerp3(corners[3], corners[2], u);
            lerp3(bottom, top, v)
        };
        let [u0, v0, u1, v1] = uv_rect;
        let uvs = [[u0, v1], [u1, v1], [u1, v0], [u0, v0]];
        for i in 0..tu {
            for j in 0..tv {
                let ua = i as f32 / tu as f32;
                let ub = (i + 1) as f32 / tu as f32;
                let va = j as f32 / tv as f32;
                let vb = (j + 1) as f32 / tv as f32;
                let cell = [p(ua, va), p(ub, va), p(ub, vb), p(ua, vb)];
                self.push_quad(cell, normal, uvs)?;
            }
        }
        Ok(())
    }

    fn push_face(
        &mut self,
        corners: [V3; 4],
        normal: V3,
        width: f32,
        height: f32,
        tile_meters: Option<f32>,
        uv_rect: UvRect,
    ) -> Result<(), String> {
        let Some(tile) = tile_meters else {
            let [u0, v0, u1, v1] = uv_rect;
            return self.push_quad(corners, normal, [[u0, v1], [u1, v1], [u1, v0], [u0, v0]]);
        };
        let tu = ((width / tile).ceil() as u32).max(1);
        let tv = ((height / tile).ceil() as u32).max(1);
        self.push_quad_tiled(corners, normal, tu, tv, uv_rect)
    }

    /// Axis-aligned box centered at `center` with full extents `size`.
    /// `tile_meters = Some(t)` subdivides faces into `t`-metre cells (whole texture each);
    /// `None` maps `uv_rect` onto each face (atlas regions for characters).
    pub fn push_box(
        &mut self,
        center: V3,
        size: V3,
        tile_meters: Option<f32>,
        uv_rect: UvRect,
    ) -> Result<(), String> {
        if !center.iter().chain(size.iter()).all(|v| v.is_finite())
            || size.iter().any(|v| *v <= 0.0)
        {
            return Err("некорректные размеры процедурного бокса".into());
        }
        if let Some(t) = tile_meters {
            if !t.is_finite() || t <= 0.0 {
                return Err("некорректный шаг текстуры бокса".into());
            }
        }
        let hx = size[0] * 0.5;
        let hy = size[1] * 0.5;
        let hz = size[2] * 0.5;
        let c = center;
        let p = |x: f32, y: f32, z: f32| [c[0] + x, c[1] + y, c[2] + z];
        // (corners BL,BR,TR,TL, normal, width, height)
        let faces: [([V3; 4], V3, f32, f32); 6] = [
            (
                [
                    p(hx, -hy, hz),
                    p(hx, -hy, -hz),
                    p(hx, hy, -hz),
                    p(hx, hy, hz),
                ],
                [1.0, 0.0, 0.0],
                size[2],
                size[1],
            ),
            (
                [
                    p(-hx, -hy, -hz),
                    p(-hx, -hy, hz),
                    p(-hx, hy, hz),
                    p(-hx, hy, -hz),
                ],
                [-1.0, 0.0, 0.0],
                size[2],
                size[1],
            ),
            (
                [
                    p(-hx, hy, hz),
                    p(hx, hy, hz),
                    p(hx, hy, -hz),
                    p(-hx, hy, -hz),
                ],
                [0.0, 1.0, 0.0],
                size[0],
                size[2],
            ),
            (
                [
                    p(-hx, -hy, -hz),
                    p(hx, -hy, -hz),
                    p(hx, -hy, hz),
                    p(-hx, -hy, hz),
                ],
                [0.0, -1.0, 0.0],
                size[0],
                size[2],
            ),
            (
                [
                    p(-hx, -hy, hz),
                    p(hx, -hy, hz),
                    p(hx, hy, hz),
                    p(-hx, hy, hz),
                ],
                [0.0, 0.0, 1.0],
                size[0],
                size[1],
            ),
            (
                [
                    p(hx, -hy, -hz),
                    p(-hx, -hy, -hz),
                    p(-hx, hy, -hz),
                    p(hx, hy, -hz),
                ],
                [0.0, 0.0, -1.0],
                size[0],
                size[1],
            ),
        ];
        for (corners, normal, w, h) in faces {
            self.push_face(corners, normal, w, h, tile_meters, uv_rect)?;
        }
        Ok(())
    }

    /// Vertical frustum/cylinder without caps, from `base_center` along `+Y`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_cylinder(
        &mut self,
        base_center: V3,
        radius_bottom: f32,
        radius_top: f32,
        height: f32,
        segments: u32,
        tile_v: Option<f32>,
        uv_rect: UvRect,
    ) -> Result<(), String> {
        if !base_center.iter().all(|v| v.is_finite())
            || ![radius_bottom, radius_top, height]
                .iter()
                .all(|v| v.is_finite())
            || radius_bottom <= 0.0
            || radius_top < 0.0
            || height <= 0.0
            || segments < 3
        {
            return Err("некорректные параметры цилиндра".into());
        }
        let [u0, v0, u1, v1] = uv_rect;
        let slope = (radius_bottom - radius_top) / height;
        let seg = segments as f32;
        let ty = match tile_v {
            Some(t) if t > 0.0 => ((height / t).ceil() as u32).max(1),
            _ => 1,
        };
        for i in 0..segments {
            let a0 = std::f32::consts::TAU * i as f32 / seg;
            let a1 = std::f32::consts::TAU * (i + 1) as f32 / seg;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let r0 = radius_bottom;
            let r1 = radius_top;
            let b0 = [
                base_center[0] + c0 * r0,
                base_center[1],
                base_center[2] + s0 * r0,
            ];
            let b1 = [
                base_center[0] + c1 * r0,
                base_center[1],
                base_center[2] + s1 * r0,
            ];
            let t0 = [
                base_center[0] + c0 * r1,
                base_center[1] + height,
                base_center[2] + s0 * r1,
            ];
            let t1 = [
                base_center[0] + c1 * r1,
                base_center[1] + height,
                base_center[2] + s1 * r1,
            ];
            let normal = normalize3([(c0 + c1) * 0.5, slope.clamp(-0.99, 0.99), (s0 + s1) * 0.5]);
            let (su, eu) = if tile_v.is_some() {
                // One whole texture per segment around; repeat vertically in cells.
                (u0, u1)
            } else {
                (
                    u0 + (u1 - u0) * i as f32 / seg,
                    u0 + (u1 - u0) * (i + 1) as f32 / seg,
                )
            };
            for j in 0..ty {
                let fa = j as f32 / ty as f32;
                let fb = (j + 1) as f32 / ty as f32;
                // v increases downward in textures: top of cell uses v0, bottom uses v1.
                let vb = v0 + (v1 - v0) * fa;
                let vt = v0 + (v1 - v0) * fb;
                let bot_l = lerp3(b0, t0, fa);
                let bot_r = lerp3(b1, t1, fa);
                let top_r = lerp3(b1, t1, fb);
                let top_l = lerp3(b0, t0, fb);
                self.push_quad(
                    [bot_l, bot_r, top_r, top_l],
                    normal,
                    [[su, vb], [eu, vb], [eu, vt], [su, vt]],
                )?;
            }
        }
        Ok(())
    }

    /// Cone with apex at `base_center + [0, height, 0]` and base disc center `base_center`.
    pub fn push_cone(
        &mut self,
        base_center: V3,
        radius: f32,
        height: f32,
        segments: u32,
        uv_rect: UvRect,
    ) -> Result<(), String> {
        if !base_center.iter().all(|v| v.is_finite())
            || !radius.is_finite()
            || !height.is_finite()
            || radius <= 0.0
            || height <= 0.0
            || segments < 3
        {
            return Err("некорректные параметры конуса".into());
        }
        let [u0, v0, u1, v1] = uv_rect;
        let apex = [base_center[0], base_center[1] + height, base_center[2]];
        let seg = segments as f32;
        for i in 0..segments {
            let a0 = std::f32::consts::TAU * i as f32 / seg;
            let a1 = std::f32::consts::TAU * (i + 1) as f32 / seg;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let p0 = [
                base_center[0] + c0 * radius,
                base_center[1],
                base_center[2] + s0 * radius,
            ];
            let p1 = [
                base_center[0] + c1 * radius,
                base_center[1],
                base_center[2] + s1 * radius,
            ];
            let normal = normalize3([(c0 + c1) * height, radius, (s0 + s1) * height]);
            self.push_triangle(
                [p0, p1, apex],
                normal,
                [[u0, v1], [u1, v1], [(u0 + u1) * 0.5, v0]],
            )?;
        }
        Ok(())
    }

    /// Flat disc with planar UVs in `uv_rect` (center at `(u0+u1)/2`).
    pub fn push_disc(
        &mut self,
        center: V3,
        normal: V3,
        radius: f32,
        segments: u32,
        uv_rect: UvRect,
    ) -> Result<(), String> {
        if !center.iter().all(|v| v.is_finite())
            || !radius.is_finite()
            || radius <= 0.0
            || segments < 3
        {
            return Err("некорректные параметры диска".into());
        }
        let n = normalize3(normal);
        let (u, v) = basis_for_normal(n);
        let [u0, v0, u1, v1] = uv_rect;
        let cu = (u0 + u1) * 0.5;
        let cv = (v0 + v1) * 0.5;
        let ru = (u1 - u0) * 0.5;
        let rv = (v1 - v0) * 0.5;
        let point = |ang: f32| -> (V3, V2) {
            let (s, c) = ang.sin_cos();
            let p = [
                center[0] + (u[0] * c + v[0] * s) * radius,
                center[1] + (u[1] * c + v[1] * s) * radius,
                center[2] + (u[2] * c + v[2] * s) * radius,
            ];
            (p, [cu + c * ru, cv - s * rv])
        };
        let seg = segments as f32;
        let mut prev = point(0.0);
        for i in 0..segments {
            let ang = std::f32::consts::TAU * (i + 1) as f32 / seg;
            let next = point(ang);
            self.push_triangle([center, prev.0, next.0], n, [[cu, cv], prev.1, next.1])?;
            prev = next;
        }
        Ok(())
    }

    /// Flat annulus (ring) around `center` in the plane perpendicular to `normal`.
    ///
    /// With `uv_mode_planar = true`, UVs are planar and `uv_reference_outer` lets the
    /// caller map a radial slice of the texture (e.g. the glyph band of `rune_ring`)
    /// onto the annulus instead of the full circle.
    #[allow(clippy::too_many_arguments)]
    pub fn push_ring(
        &mut self,
        center: V3,
        normal: V3,
        inner_radius: f32,
        outer_radius: f32,
        segments: u32,
        uv_mode_planar: bool,
        uv_reference_outer: f32,
        uv_rect: UvRect,
    ) -> Result<(), String> {
        if !center.iter().all(|v| v.is_finite())
            || !inner_radius.is_finite()
            || !outer_radius.is_finite()
            || inner_radius < 0.0
            || outer_radius <= inner_radius
            || segments < 3
        {
            return Err("некорректные параметры кольца".into());
        }
        let n = normalize3(normal);
        let (u, v) = basis_for_normal(n);
        let [u0, v0, u1, v1] = uv_rect;
        let seg = segments as f32;
        let radial_uv = |ang: f32, r: f32| -> V2 {
            if uv_mode_planar {
                let scale = if uv_reference_outer.is_finite() && uv_reference_outer > 1e-4 {
                    uv_reference_outer
                } else {
                    outer_radius.max(1e-4)
                };
                let cu = (u0 + u1) * 0.5;
                let cv = (v0 + v1) * 0.5;
                let rr = (u1 - u0) * 0.5 * (r / scale);
                let rv = (v1 - v0) * 0.5 * (r / scale);
                let (s, c) = ang.sin_cos();
                [cu + c * rr, cv - s * rv]
            } else {
                let t = ((r - inner_radius) / (outer_radius - inner_radius)).clamp(0.0, 1.0);
                [
                    u0 + (u1 - u0) * (ang / std::f32::consts::TAU),
                    v0 + (v1 - v0) * t,
                ]
            }
        };
        for i in 0..segments {
            let a0 = std::f32::consts::TAU * i as f32 / seg;
            let a1 = std::f32::consts::TAU * (i + 1) as f32 / seg;
            let ring_point = |ang: f32, r: f32| -> V3 {
                let (s, c) = ang.sin_cos();
                [
                    center[0] + (u[0] * c + v[0] * s) * r,
                    center[1] + (u[1] * c + v[1] * s) * r,
                    center[2] + (u[2] * c + v[2] * s) * r,
                ]
            };
            let corners = [
                ring_point(a0, inner_radius),
                ring_point(a0, outer_radius),
                ring_point(a1, outer_radius),
                ring_point(a1, inner_radius),
            ];
            let uvs = [
                radial_uv(a0, inner_radius),
                radial_uv(a0, outer_radius),
                radial_uv(a1, outer_radius),
                radial_uv(a1, inner_radius),
            ];
            self.push_quad(corners, n, uvs)?;
        }
        Ok(())
    }

    /// Semicircular stone arch band in the XY plane at depth `z` (`center_x`, `spring_y`).
    #[allow(clippy::too_many_arguments)]
    pub fn push_arch(
        &mut self,
        center_x: f32,
        spring_y: f32,
        z: f32,
        inner_radius: f32,
        outer_radius: f32,
        depth: f32,
        segments: u32,
        uv_rect: UvRect,
    ) -> Result<(), String> {
        if !center_x.is_finite()
            || !spring_y.is_finite()
            || !z.is_finite()
            || !inner_radius.is_finite()
            || !outer_radius.is_finite()
            || !depth.is_finite()
            || inner_radius <= 0.0
            || outer_radius <= inner_radius
            || depth <= 0.0
            || segments < 2
        {
            return Err("некорректные параметры арки".into());
        }
        let [u0, v0, u1, v1] = uv_rect;
        let zf = z + depth * 0.5;
        let zb = z - depth * 0.5;
        let seg = segments as f32;
        let pt = |ang: f32, r: f32, zz: f32| -> V3 {
            [center_x + ang.cos() * r, spring_y + ang.sin() * r, zz]
        };
        for i in 0..segments {
            let a0 = std::f32::consts::PI * i as f32 / seg;
            let a1 = std::f32::consts::PI * (i + 1) as f32 / seg;
            let b0 = pt(a0, inner_radius, zf);
            let b1 = pt(a1, inner_radius, zf);
            let t0 = pt(a0, outer_radius, zf);
            let t1 = pt(a1, outer_radius, zf);
            self.push_quad(
                [b0, b1, t1, t0],
                [0.0, 0.0, 1.0],
                [[u0, v1], [u1, v1], [u1, v0], [u0, v0]],
            )?;
            // Back face.
            let bb0 = pt(a0, inner_radius, zb);
            let bb1 = pt(a1, inner_radius, zb);
            let bt0 = pt(a0, outer_radius, zb);
            let bt1 = pt(a1, outer_radius, zb);
            self.push_quad(
                [bb1, bb0, bt0, bt1],
                [0.0, 0.0, -1.0],
                [[u0, v1], [u1, v1], [u1, v0], [u0, v0]],
            )?;
            // Outer rim.
            let mid = (a0 + a1) * 0.5;
            let out_n = [mid.cos(), mid.sin(), 0.0];
            self.push_quad(
                [
                    pt(a0, outer_radius, zb),
                    pt(a1, outer_radius, zb),
                    pt(a1, outer_radius, zf),
                    pt(a0, outer_radius, zf),
                ],
                out_n,
                [[u0, v1], [u1, v1], [u1, v0], [u0, v0]],
            )?;
            // Inner rim.
            self.push_quad(
                [
                    pt(a0, inner_radius, zf),
                    pt(a1, inner_radius, zf),
                    pt(a1, inner_radius, zb),
                    pt(a0, inner_radius, zb),
                ],
                [-out_n[0], -out_n[1], 0.0],
                [[u0, v1], [u1, v1], [u1, v0], [u0, v0]],
            )?;
        }
        Ok(())
    }

    /// Faceted crystal shard: tapered prism rising from `base` to a pointed tip.
    #[allow(clippy::too_many_arguments)]
    pub fn push_crystal(
        &mut self,
        base: V3,
        radius: f32,
        height: f32,
        sides: u32,
        rot_y: f32,
        lean: V2,
        uv_rect: UvRect,
    ) -> Result<(), String> {
        if !base.iter().all(|v| v.is_finite())
            || !radius.is_finite()
            || !height.is_finite()
            || radius <= 0.0
            || height <= 0.0
            || sides < 3
        {
            return Err("некорректные параметры кристалла".into());
        }
        let [u0, v0, u1, v1] = uv_rect;
        let shoulder_h = height * 0.68;
        let shoulder_center = [
            base[0] + lean[0] * 0.6,
            base[1] + shoulder_h,
            base[2] + lean[1] * 0.6,
        ];
        let tip = [base[0] + lean[0], base[1] + height, base[2] + lean[1]];
        let seg = sides as f32;
        let ring = |center: V3, r: f32, i: u32| -> V3 {
            let a = rot_y + std::f32::consts::TAU * i as f32 / seg;
            let (s, c) = a.sin_cos();
            [center[0] + c * r, center[1], center[2] + s * r]
        };
        let mid_u = (u0 + u1) * 0.5;
        for i in 0..sides {
            let b0 = ring(base, radius * 0.72, i);
            let b1 = ring(base, radius * 0.72, i + 1);
            let s0 = ring(shoulder_center, radius, i);
            let s1 = ring(shoulder_center, radius, i + 1);
            let mid_r = (b0[0] + b1[0]) * 0.25 + s0[0] * 0.25 - base[0] * 0.0;
            let _ = mid_r;
            let n_side = normalize3([
                (s0[0] + s1[0]) * 0.5 - (base[0] + shoulder_center[0]) * 0.5,
                0.25,
                (s0[2] + s1[2]) * 0.5 - (base[2] + shoulder_center[2]) * 0.5,
            ]);
            self.push_quad(
                [b0, b1, s1, s0],
                n_side,
                [
                    [u0, v1],
                    [u1, v1],
                    [u1, (v0 + v1) * 0.5],
                    [u0, (v0 + v1) * 0.5],
                ],
            )?;
            let n_tip = normalize3([
                (s0[0] + s1[0]) * 0.5 - tip[0],
                (s0[1] + s1[1]) * 0.5 - tip[1],
                (s0[2] + s1[2]) * 0.5 - tip[2],
            ]);
            self.push_triangle(
                [s0, s1, tip],
                n_tip,
                [[u0, (v0 + v1) * 0.5], [u1, (v0 + v1) * 0.5], [mid_u, v0]],
            )?;
        }
        Ok(())
    }

    /// Hanging cloth banner in local space: top centre at origin, hangs down `-Y`,
    /// width along `X`, gentle baked wave along `+Z`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_banner(
        &mut self,
        width: f32,
        height: f32,
        cols: u32,
        rows: u32,
        wave_amp: f32,
        wave_phase: f32,
        uv_rect: UvRect,
    ) -> Result<(), String> {
        if !width.is_finite()
            || !height.is_finite()
            || width <= 0.0
            || height <= 0.0
            || cols == 0
            || rows == 0
            || !wave_amp.is_finite()
        {
            return Err("некорректные параметры знамени".into());
        }
        let [u0, v0, u1, v1] = uv_rect;
        let seg_w = width / cols as f32;
        let seg_h = height / rows as f32;
        for i in 0..cols {
            for j in 0..rows {
                let x0 = -width * 0.5 + seg_w * i as f32;
                let x1 = x0 + seg_w;
                let y0 = -seg_h * j as f32;
                let y1 = y0 - seg_h;
                let z_at = |x: f32, y: f32| -> f32 {
                    let depth = (-y / height).clamp(0.0, 1.0);
                    wave_amp * depth * (wave_phase + x * 2.6 + y * 1.4).sin()
                };
                let corners = [
                    [x0, y1, z_at(x0, y1)],
                    [x1, y1, z_at(x1, y1)],
                    [x1, y0, z_at(x1, y0)],
                    [x0, y0, z_at(x0, y0)],
                ];
                let normal = normalize3([z_at(x0, y0) - z_at(x1, y0), 0.05, seg_w]);
                let ua = u0 + (u1 - u0) * i as f32 / cols as f32;
                let ub = u0 + (u1 - u0) * (i + 1) as f32 / cols as f32;
                let va = v0 + (v1 - v0) * j as f32 / rows as f32;
                let vb = v0 + (v1 - v0) * (j + 1) as f32 / rows as f32;
                self.push_quad(corners, normal, [[ua, vb], [ub, vb], [ub, va], [ua, va]])?;
            }
        }
        Ok(())
    }

    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    pub fn finish(self) -> Result<MeshAsset, String> {
        if self.vertices.is_empty() || self.indices.is_empty() {
            return Err("пустой процедурный меш".into());
        }
        if self.normals.len() != self.vertices.len() {
            return Err("число нормалей не совпадает с числом вершин".into());
        }
        let mesh = MeshAsset::new(self.vertices, self.indices)
            .map_err(|error| format!("некорректный меш: {error}"))?;
        mesh.with_normals(self.normals)
            .map_err(|error| format!("некорректные нормали меша: {error}"))
    }
}

impl Default for MeshBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_maps_forward_point_to_screen_center() {
        let mut camera = threetone::render::Camera::default();
        camera
            .set_perspective(0.9, 16.0 / 9.0, 0.1, 100.0)
            .expect("projection");
        camera
            .look_at([0.0, 0.0, 5.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
            .expect("look_at");
        let proj = project_to_screen(
            camera.view(),
            camera.projection(),
            [0.0, 0.0, 0.0],
            800.0,
            450.0,
        )
        .expect("visible");
        assert!((proj.0 - 400.0).abs() < 0.01);
        assert!((proj.1 - 225.0).abs() < 0.01);
        assert!(project_to_screen(
            camera.view(),
            camera.projection(),
            [0.0, 0.0, 9.0],
            800.0,
            450.0
        )
        .is_none());
    }

    #[test]
    fn segment_clip_rejects_offscreen_lines() {
        assert!(clip_segment((-10.0, -10.0), (-20.0, -20.0), 100.0, 100.0).is_none());
        let clipped = clip_segment((-10.0, 50.0), (50.0, 50.0), 100.0, 100.0).expect("clip");
        assert!((clipped.0 .0 - 0.0).abs() < 1e-4);
        assert!((clipped.1 .0 - 50.0).abs() < 1e-4);
    }

    #[test]
    fn mesh_builder_produces_valid_boxes_and_crystals() {
        let mut b = MeshBuilder::new();
        b.push_box(
            [0.0, 0.5, 0.0],
            [1.0, 1.0, 1.0],
            Some(0.5),
            [0.0, 0.0, 1.0, 1.0],
        )
        .expect("box");
        b.push_cylinder(
            [0.0, 0.0, 0.0],
            0.4,
            0.3,
            1.2,
            10,
            Some(0.6),
            [0.0, 0.0, 1.0, 1.0],
        )
        .expect("cylinder");
        b.push_crystal(
            [1.0, 0.0, 0.0],
            0.2,
            1.0,
            6,
            0.3,
            [0.05, 0.0],
            [0.0, 0.0, 1.0, 1.0],
        )
        .expect("crystal");
        b.push_ring(
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            0.5,
            0.7,
            16,
            true,
            0.75,
            [0.0, 0.0, 1.0, 1.0],
        )
        .expect("ring");
        let mesh = b.finish().expect("mesh");
        assert!(mesh.has_normals());
        assert!(mesh.vertices.len() > 100);
        assert!(mesh.indices.len() % 3 == 0);
        let uv_ok = mesh.vertices.iter().all(|v| {
            v.uv[0] >= -1e-6 && v.uv[0] <= 1.0 + 1e-6 && v.uv[1] >= -1e-6 && v.uv[1] <= 1.0 + 1e-6
        });
        assert!(uv_ok, "UVs must stay within 0..=1 for GL_CLAMP_TO_EDGE");
    }

    #[test]
    fn mesh_builder_rejects_non_finite_input() {
        let mut b = MeshBuilder::new();
        assert!(b
            .push_box(
                [f32::NAN, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                None,
                [0.0, 0.0, 1.0, 1.0]
            )
            .is_err());
        assert!(b
            .push_cylinder([0.0; 3], 0.0, 1.0, 1.0, 8, None, [0.0, 0.0, 1.0, 1.0])
            .is_err());
    }
}
