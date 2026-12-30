//! Procedural RGBA textures for the courtyard showcase (all generated in code).
//!
//! Textures are small (64–128 px), deterministic and seamless where they are tiled.
//! The GL2 backend uses nearest filtering and `GL_CLAMP_TO_EDGE`, which gives a crisp
//! stylised pixel look and is why meshes tile by geometry rather than repeated UVs.

use threetone::assets::TextureAsset;

use crate::gfx::{hash01, UvRect};

// Shared atlas regions for characters (top-left origin).
pub const ATLAS_STEEL: UvRect = [0.0, 0.0, 0.5, 0.5];
pub const ATLAS_CLOTH: UvRect = [0.5, 0.0, 1.0, 0.5];
pub const ATLAS_GOLD: UvRect = [0.0, 0.5, 0.5, 1.0];
pub const ATLAS_DARK: UvRect = [0.5, 0.5, 1.0, 1.0];

pub const KITTEN_FUR: UvRect = [0.0, 0.0, 0.5, 0.5];
pub const KITTEN_DARK: UvRect = [0.5, 0.0, 1.0, 0.5];
pub const KITTEN_PINK: UvRect = [0.0, 0.5, 0.5, 1.0];
pub const KITTEN_TEAL: UvRect = [0.5, 0.5, 1.0, 1.0];

pub struct ProceduralTextures {
    pub paving: TextureAsset,
    pub stone_wall: TextureAsset,
    pub basalt: TextureAsset,
    pub wood: TextureAsset,
    pub metal: TextureAsset,
    pub cloth_arden: TextureAsset,
    pub cloth_lior: TextureAsset,
    pub crystal: TextureAsset,
    pub portal: TextureAsset,
    pub rune_ring: TextureAsset,
    pub mirror: TextureAsset,
    pub glow: TextureAsset,
    pub knight_atlas: TextureAsset,
    pub kitten_atlas: TextureAsset,
}

impl ProceduralTextures {
    pub fn build() -> Result<Self, String> {
        Ok(Self {
            paving: make_paving()?,
            stone_wall: make_stone_wall()?,
            basalt: make_basalt()?,
            wood: make_wood()?,
            metal: make_metal()?,
            cloth_arden: make_cloth_arden()?,
            cloth_lior: make_cloth_lior()?,
            crystal: make_crystal()?,
            portal: make_portal()?,
            rune_ring: make_rune_ring()?,
            mirror: make_mirror()?,
            glow: make_glow()?,
            knight_atlas: make_knight_atlas()?,
            kitten_atlas: make_kitten_atlas()?,
        })
    }
}

// ---------------------------------------------------------------------------
// Tiny deterministic canvas
// ---------------------------------------------------------------------------

struct Canvas {
    w: usize,
    h: usize,
    px: Vec<u8>,
}

impl Canvas {
    fn new(w: usize, h: usize, rgb: [u8; 3]) -> Self {
        let mut px = Vec::with_capacity(w * h * 4);
        for _ in 0..w * h {
            px.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
        }
        Self { w, h, px }
    }

    fn idx(&self, x: usize, y: usize) -> usize {
        ((y % self.h) * self.w + (x % self.w)) * 4
    }

    fn set(&mut self, x: i32, y: i32, rgb: [u8; 3]) {
        let xx = x.rem_euclid(self.w as i32) as usize;
        let yy = y.rem_euclid(self.h as i32) as usize;
        let i = (yy * self.w + xx) * 4;
        self.px[i] = rgb[0];
        self.px[i + 1] = rgb[1];
        self.px[i + 2] = rgb[2];
        self.px[i + 3] = 255;
    }

    fn blend(&mut self, x: i32, y: i32, rgb: [u8; 3], alpha: f32) {
        let a = alpha.clamp(0.0, 1.0);
        if a <= 0.0 {
            return;
        }
        let xx = x.rem_euclid(self.w as i32) as usize;
        let yy = y.rem_euclid(self.h as i32) as usize;
        let i = (yy * self.w + xx) * 4;
        for (channel, target) in rgb.iter().enumerate() {
            let old = f32::from(self.px[i + channel]);
            let new = old + (f32::from(*target) - old) * a;
            self.px[i + channel] = new.round().clamp(0.0, 255.0) as u8;
        }
    }

    fn fill_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3], alpha: f32) {
        for y in y0..y1 {
            for x in x0..x1 {
                self.blend(x, y, rgb, alpha);
            }
        }
    }

    fn line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3], alpha: f32) {
        let dx = (x1 - x0).abs();
        let dy = -(y1 - y0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        let mut x = x0;
        let mut y = y0;
        for _ in 0..(dx - dy + 2) {
            self.blend(x, y, rgb, alpha);
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    fn circle_ring(
        &mut self,
        cx: f32,
        cy: f32,
        radius: f32,
        thickness: f32,
        rgb: [u8; 3],
        alpha: f32,
    ) {
        let r0 = (radius - thickness * 0.5).max(0.0);
        let r1 = radius + thickness * 0.5;
        let limit = (r1 + 2.0) as i32;
        let cxi = cx as i32;
        let cyi = cy as i32;
        for y in (cyi - limit)..=(cyi + limit) {
            for x in (cxi - limit)..=(cxi + limit) {
                let dx = x as f32 + 0.5 - cx;
                let dy = y as f32 + 0.5 - cy;
                let d = (dx * dx + dy * dy).sqrt();
                if d >= r0 && d <= r1 {
                    self.blend(x, y, rgb, alpha);
                }
            }
        }
    }

    /// Apply multiplicative tonal noise to the whole canvas (seamless).
    fn add_grain(&mut self, seed: u32, period: f32, strength: f32) {
        for y in 0..self.h {
            for x in 0..self.w {
                let u = x as f32 / self.w as f32;
                let v = y as f32 / self.h as f32;
                let n = periodic_noise(u, v, period, period, seed);
                let n2 = periodic_noise(u, v, period * 4.0, period * 4.0, seed ^ 0x55AA);
                let factor = 1.0 + (n - 0.5) * strength + (n2 - 0.5) * strength * 0.45;
                let i = self.idx(x, y);
                for c in 0..3 {
                    let value = (f32::from(self.px[i + c]) * factor).clamp(0.0, 255.0);
                    self.px[i + c] = value.round() as u8;
                }
            }
        }
    }

    fn set_rgba(&mut self, x: usize, y: usize, rgba: [u8; 4]) {
        let i = (y % self.h * self.w + (x % self.w)) * 4;
        self.px[i..i + 4].copy_from_slice(&rgba);
    }

    fn finish(self) -> Result<TextureAsset, String> {
        TextureAsset::new(self.w as u32, self.h as u32, self.px)
            .map_err(|error| format!("процедурная текстура: {error}"))
    }
}

fn rgb(r: u8, g: u8, b: u8) -> [u8; 3] {
    [r, g, b]
}

/// Seamless value noise sampled at normalised coordinates with integer period.
fn periodic_noise(u: f32, v: f32, period_x: f32, period_y: f32, seed: u32) -> f32 {
    let x = u * period_x;
    let y = v * period_y;
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = x - x.floor();
    let fy = y - y.floor();
    let h = |ix: i32, iy: i32| -> f32 {
        let wx = ix.rem_euclid(period_x.round().max(1.0) as i32) as u32;
        let wy = iy.rem_euclid(period_y.round().max(1.0) as i32) as u32;
        hash01(seed ^ wx.wrapping_mul(0x9E37_79B1) ^ wy.wrapping_mul(0x85EB_CA77))
    };
    let a = h(x0, y0);
    let b = h(x0 + 1, y0);
    let c = h(x0, y0 + 1);
    let d = h(x0 + 1, y0 + 1);
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let top = a + (b - a) * sx;
    let bottom = c + (d - c) * sx;
    top + (bottom - top) * sy
}

// ---------------------------------------------------------------------------
// Textures
// ---------------------------------------------------------------------------

fn make_paving() -> Result<TextureAsset, String> {
    let size = 128usize;
    let cell = 32i32;
    let mut c = Canvas::new(size, size, rgb(52, 58, 68));
    // Flagstones with per-stone tone, bevels, mortar seams, cracks and moss.
    for gy in 0..4i32 {
        for gx in 0..4i32 {
            let seed = (gx as u32) * 17 + (gy as u32) * 53 + 7;
            let tone = 0.78 + hash01(seed) * 0.34;
            let base = [
                (86.0 * tone).min(255.0) as u8,
                (94.0 * tone).min(255.0) as u8,
                (108.0 * tone).min(255.0) as u8,
            ];
            let x0 = gx * cell;
            let y0 = gy * cell;
            c.fill_rect(x0 + 2, y0 + 2, x0 + cell - 2, y0 + cell - 2, base, 1.0);
            // Bevel: light top/left, dark bottom/right.
            c.fill_rect(
                x0 + 2,
                y0 + 2,
                x0 + cell - 2,
                y0 + 4,
                rgb(150, 160, 172),
                0.50,
            );
            c.fill_rect(
                x0 + 2,
                y0 + 2,
                x0 + 4,
                y0 + cell - 2,
                rgb(140, 150, 164),
                0.36,
            );
            c.fill_rect(
                x0 + 2,
                y0 + cell - 5,
                x0 + cell - 2,
                y0 + cell - 2,
                rgb(26, 30, 40),
                0.55,
            );
            c.fill_rect(
                x0 + cell - 5,
                y0 + 2,
                x0 + cell - 2,
                y0 + cell - 2,
                rgb(26, 30, 40),
                0.45,
            );
            // Inner mottling.
            let specks = 10 + (hash01(seed + 3) * 14.0) as i32;
            for s in 0..specks {
                let sx = x0 + 4 + (hash01(seed + s as u32 * 7 + 1) * (cell - 8) as f32) as i32;
                let sy = y0 + 4 + (hash01(seed + s as u32 * 11 + 5) * (cell - 8) as f32) as i32;
                let dark = hash01(seed + s as u32 * 13) > 0.5;
                if dark {
                    c.blend(sx, sy, rgb(30, 36, 46), 0.40);
                } else {
                    c.blend(sx, sy, rgb(160, 172, 184), 0.28);
                }
            }
            // A crack on some stones (kept inside the cell so tiling stays seamless).
            if hash01(seed + 91) > 0.62 {
                let cx = x0 + 8 + (hash01(seed + 92) * 12.0) as i32;
                let mut px = cx;
                for (step, py) in (0..(cell - 12)).zip((y0 + 5)..) {
                    c.blend(px, py, rgb(22, 26, 34), 0.55);
                    if step % 3 == 0 {
                        px += if hash01(seed + step as u32) > 0.5 {
                            1
                        } else {
                            -1
                        };
                    }
                }
            }
            // Moss in seams at some stones.
            if hash01(seed + 201) > 0.66 {
                let mx = x0 + (hash01(seed + 202) * cell as f32) as i32;
                for k in 0..7 {
                    c.blend(mx + (k / 3), y0 + 1 + (k % 3), rgb(46, 107, 95), 0.55);
                    c.blend(mx + 1 - (k / 4), y0 + 2 + (k % 2), rgb(119, 229, 206), 0.18);
                }
            }
        }
    }
    // Mortar grid lines (2 px dark) on top.
    for i in 0..4i32 {
        for k in 0..2 {
            for j in 0..size as i32 {
                c.blend(i * cell + k, j, rgb(18, 21, 28), 0.78);
                c.blend(j, i * cell + k, rgb(18, 21, 28), 0.78);
            }
        }
    }
    c.add_grain(0x1001, 8.0, 0.16);
    c.finish()
}

fn make_stone_wall() -> Result<TextureAsset, String> {
    let size = 128usize;
    let mut c = Canvas::new(size, size, rgb(30, 34, 42));
    let rows = 4i32;
    let row_h = 32i32;
    for row in 0..rows {
        let offset = if row % 2 == 0 { 0 } else { 16 };
        let widths = [48i32, 32, 48];
        let mut x = offset;
        let mut block_index = 0usize;
        while x < size as i32 + offset {
            let w = widths[(block_index + row as usize) % widths.len()];
            let seed = (row as u32) * 131 + block_index as u32 * 37 + 11;
            let tone = 0.76 + hash01(seed) * 0.36;
            let base = [
                (82.0 * tone).min(255.0) as u8,
                (87.0 * tone).min(255.0) as u8,
                (98.0 * tone).min(255.0) as u8,
            ];
            let x0 = x;
            let y0 = row * row_h;
            c.fill_rect(x0 + 2, y0 + 2, x0 + w - 2, y0 + row_h - 2, base, 1.0);
            c.fill_rect(x0 + 2, y0 + 2, x0 + w - 2, y0 + 4, rgb(148, 156, 168), 0.42);
            c.fill_rect(
                x0 + 2,
                y0 + row_h - 5,
                x0 + w - 2,
                y0 + row_h - 2,
                rgb(22, 26, 34),
                0.55,
            );
            // Stone speckle and occasional moss drip.
            for s in 0..(4 + (hash01(seed + 5) * 8.0) as i32) {
                let sx = x0 + 3 + (hash01(seed + s as u32 * 5 + 1) * (w - 6) as f32) as i32;
                let sy = y0 + 4 + (hash01(seed + s as u32 * 9 + 2) * (row_h - 9) as f32) as i32;
                c.blend(sx, sy, rgb(28, 33, 42), 0.35);
            }
            if hash01(seed + 77) > 0.72 {
                let mx = x0 + 5 + (hash01(seed + 78) * (w - 12) as f32) as i32;
                let len = 5 + (hash01(seed + 79) * 14.0) as i32;
                for k in 0..len {
                    let alpha = 0.42 * (1.0 - k as f32 / len as f32);
                    c.blend(mx, y0 + 2 + k, rgb(35, 100, 95), alpha);
                    c.blend(mx + 1, y0 + 3 + k, rgb(35, 100, 95), alpha * 0.6);
                }
            }
            x += w;
            block_index += 1;
        }
    }
    // Mortar lines.
    for row in 0..rows {
        for k in 0..2 {
            for x in 0..size as i32 {
                c.blend(x, row * row_h + k, rgb(18, 21, 28), 0.85);
            }
        }
    }
    c.add_grain(0x2002, 6.0, 0.18);
    c.finish()
}

fn make_basalt() -> Result<TextureAsset, String> {
    let size = 64usize;
    let mut c = Canvas::new(size, size, rgb(36, 33, 42));
    // Angular facets.
    for gy in 0..4_i32 {
        for gx in 0..4_i32 {
            let seed = (gx as u32) * 31 + (gy as u32) * 97 + 5;
            let tone = 0.72 + hash01(seed) * 0.55;
            let base = [
                (42.0 * tone).min(255.0) as u8,
                (38.0 * tone).min(255.0) as u8,
                (50.0 * tone).min(255.0) as u8,
            ];
            c.fill_rect(gx * 16, gy * 16, gx * 16 + 16, gy * 16 + 16, base, 0.85);
            let diag = rgb(
                (base[0]).saturating_add(16),
                (base[1]).saturating_add(16),
                (base[2]).saturating_add(20),
            );
            for k in 0..16 {
                c.blend(gx * 16 + k, gy * 16 + (16 - k), diag, 0.25);
            }
        }
    }
    // Teal veins.
    for k in 0..3 {
        let mut x = 4 + k * 21;
        let mut y = 0;
        for _ in 0..size {
            c.blend(x, y, rgb(35, 100, 95), 0.45);
            c.blend(x + 1, y, rgb(119, 229, 206), 0.14);
            y += 1;
            if hash01((x as u32) * 13 + (y as u32) * 7 + k as u32) > 0.68 {
                x += if hash01((y as u32) * 5 + k as u32) > 0.5 {
                    1
                } else {
                    -1
                };
            }
        }
    }
    c.add_grain(0x3003, 8.0, 0.24);
    c.finish()
}

fn make_wood() -> Result<TextureAsset, String> {
    let size = 64usize;
    let mut c = Canvas::new(size, size, rgb(78, 58, 40));
    for plank in 0..4 {
        let x0 = plank * 16;
        let seed = plank as u32 * 41 + 3;
        let tone = 0.82 + hash01(seed) * 0.34;
        let base = [
            (98.0 * tone).min(255.0) as u8,
            (72.0 * tone).min(255.0) as u8,
            (48.0 * tone).min(255.0) as u8,
        ];
        c.fill_rect(x0, 0, x0 + 16, size as i32, base, 1.0);
        // Grain lines.
        for y in 0..size {
            let wobble = ((y as f32 * 0.35 + hash01(seed) * 6.0).sin() * 2.0) as i32;
            c.blend(x0 + 4 + wobble, y as i32, rgb(52, 36, 24), 0.42);
            c.blend(x0 + 10 - wobble / 2, y as i32, rgb(128, 96, 64), 0.28);
        }
        // Plank seam and nails.
        for y in 0..size as i32 {
            c.blend(x0, y, rgb(30, 22, 16), 0.85);
            c.blend(x0 + 1, y, rgb(30, 22, 16), 0.45);
        }
        c.blend(x0 + 8, 5, rgb(189, 154, 88), 0.9);
        c.blend(x0 + 8, 58, rgb(189, 154, 88), 0.9);
    }
    c.add_grain(0x4004, 12.0, 0.12);
    c.finish()
}

fn make_metal() -> Result<TextureAsset, String> {
    let size = 64usize;
    let mut c = Canvas::new(size, size, rgb(150, 156, 164));
    // Brushed streaks.
    for y in 0..size as i32 {
        let seed = (y as u32) * 29 + 9;
        let shade = 0.72 + hash01(seed) * 0.45;
        for x in 0..size {
            let band = if (x + y as usize) % 17 == 0 {
                1.12
            } else {
                1.0
            };
            let v = (150.0 * shade * band).clamp(0.0, 255.0) as u8;
            c.set(
                x as i32,
                y,
                rgb(
                    v,
                    (f32::from(v) * 1.03).min(255.0) as u8,
                    (f32::from(v) * 1.08).min(255.0) as u8,
                ),
            );
        }
    }
    // Rivets along the border and a diagonal sheen.
    for &(rx, ry) in &[(6i32, 6i32), (57, 6), (6, 57), (57, 57), (32, 6), (32, 57)] {
        c.fill_rect(rx - 2, ry - 2, rx + 2, ry + 2, rgb(58, 64, 74), 0.9);
        c.fill_rect(rx - 1, ry - 1, rx + 1, ry + 1, rgb(206, 214, 222), 0.95);
        c.blend(rx + 1, ry + 1, rgb(40, 44, 52), 0.8);
    }
    for k in 0..24 {
        c.blend(12 + k, 40 - k * 2, rgb(232, 238, 246), 0.16);
    }
    c.finish()
}

fn make_cloth_arden() -> Result<TextureAsset, String> {
    let size = 64usize;
    let mut c = Canvas::new(size, size, rgb(34, 55, 80));
    // Woven field.
    for y in 0..size {
        for x in 0..size {
            let weave = if (x + y) % 2 == 0 { 1.06 } else { 0.94 };
            let i = c.idx(x, y);
            for ch in 0..3 {
                let v = (f32::from(c.px[i + ch]) * weave).clamp(0.0, 255.0);
                c.px[i + ch] = v as u8;
            }
        }
    }
    // Gold border.
    let gold = rgb(189, 154, 88);
    let gold_hi = rgb(238, 210, 142);
    for k in 0..4 {
        for i in 0..size as i32 {
            c.blend(i, k, gold, 0.95);
            c.blend(i, 63 - k, gold, 0.95);
            c.blend(k, i, gold, 0.95);
            c.blend(63 - k, i, gold, 0.95);
        }
    }
    for i in (6..60).step_by(8) {
        c.fill_rect(i - 1, 6, i + 1, 9, gold_hi, 0.9);
        c.fill_rect(i - 1, 55, i + 1, 58, gold_hi, 0.9);
    }
    // Heraldic sword + crown motif.
    c.fill_rect(31, 16, 34, 46, gold, 0.95);
    c.fill_rect(31, 16, 32, 46, gold_hi, 0.55);
    c.fill_rect(23, 31, 42, 34, gold, 0.95);
    for k in 0..5 {
        c.fill_rect(25 + k * 3, 12 + (k % 2), 27 + k * 3, 18, gold, 0.9);
    }
    c.fill_rect(30, 46, 35, 51, gold_hi, 0.9);
    c.finish()
}

fn make_cloth_lior() -> Result<TextureAsset, String> {
    let size = 64usize;
    let mut c = Canvas::new(size, size, rgb(35, 100, 95));
    // Scale/wave pattern in the field.
    for y in 0..size as i32 {
        for x in 0..size as i32 {
            let wave = ((x as f32 * 0.32).sin() + (y as f32 * 0.24).sin()) * 0.5;
            if wave > 0.35 {
                c.blend(x, y, rgb(20, 68, 66), 0.40);
            } else if wave < -0.55 {
                c.blend(x, y, rgb(80, 160, 150), 0.22);
            }
        }
    }
    // Silver border.
    let silver = rgb(197, 207, 210);
    let white = rgb(240, 246, 248);
    for k in 0..3 {
        for i in 0..size as i32 {
            c.blend(i, k, silver, 0.95);
            c.blend(i, 63 - k, silver, 0.95);
            c.blend(k, i, silver, 0.95);
            c.blend(63 - k, i, silver, 0.95);
        }
    }
    // Silver claw: three curved talons.
    for talon in 0..3 {
        let base_x = 22 + talon * 8;
        for t in 0..26 {
            let x =
                base_x + (t as f32 * 0.18).sin() as i32 * (if talon == 1 { 2 } else { -2 }) + t / 5;
            let y = 42 - t;
            c.blend(x, y, silver, 0.95);
            c.blend(x + 1, y, white, 0.75);
        }
    }
    // Pink ribbon accent near the bottom.
    let pink = rgb(243, 157, 186);
    for k in 0..5 {
        c.fill_rect(20, 46 + k, 44, 47 + k, pink, 0.82);
    }
    c.fill_rect(30, 44, 34, 54, pink, 0.95);
    c.finish()
}

fn make_crystal() -> Result<TextureAsset, String> {
    let size = 64usize;
    let mut c = Canvas::new(size, size, rgb(119, 229, 206));
    for y in 0..size {
        for x in 0..size {
            let u = x as f32 / size as f32;
            let v = y as f32 / size as f32;
            let facet = ((u * 5.0).sin() * 0.5 + (v * 3.0 + u * 2.0).sin() * 0.5).abs();
            let bright = 0.62 + facet * 0.36;
            let r = (60.0 * bright + 70.0 * (1.0 - v) * 0.4).min(255.0) as u8;
            let g = (226.0 * bright).min(255.0) as u8;
            let b = (206.0 * bright).min(255.0) as u8;
            c.set(x as i32, y as i32, rgb(r, g, b));
        }
    }
    // Bright edge highlights.
    for k in 0..size as i32 {
        c.blend(10 + k / 3, k, rgb(245, 255, 252), 0.35);
        c.blend(44 - k / 4, k, rgb(35, 100, 95), 0.30);
    }
    c.finish()
}

fn make_portal() -> Result<TextureAsset, String> {
    let size = 128usize;
    let mut c = Canvas::new(size, size, rgb(8, 20, 30));
    let cx = size as f32 * 0.5;
    let cy = size as f32 * 0.5;
    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 + 0.5 - cx;
            let dy = y as f32 + 0.5 - cy;
            let r = (dx * dx + dy * dy).sqrt() / (size as f32 * 0.5);
            if r > 0.98 {
                continue;
            }
            let ang = dy.atan2(dx);
            let swirl = (ang * 3.0 + r * 9.0).sin() * 0.5 + 0.5;
            let swirl2 = (ang * 5.0 - r * 14.0).sin() * 0.5 + 0.5;
            let core = (1.0 - r).max(0.0).powf(2.2);
            let teal = rgb(119, 229, 206);
            let blue = rgb(60, 130, 220);
            let violet = rgb(170, 110, 230);
            let base = rgb(8, 20, 32);
            let mix = |a: [u8; 3], b: [u8; 3], t: f32| -> [u8; 3] {
                [
                    (f32::from(a[0]) + (f32::from(b[0]) - f32::from(a[0])) * t) as u8,
                    (f32::from(a[1]) + (f32::from(b[1]) - f32::from(a[1])) * t) as u8,
                    (f32::from(a[2]) + (f32::from(b[2]) - f32::from(a[2])) * t) as u8,
                ]
            };
            let arm = mix(teal, blue, swirl);
            let arms = mix(arm, violet, swirl2 * 0.55);
            let strength = (core * 1.05 + swirl * swirl2 * 0.55 * (1.0 - r * 0.55)).clamp(0.0, 1.0);
            let col = mix(base, arms, strength);
            c.set(x as i32, y as i32, col);
        }
    }
    // Bright core star.
    for k in 0..20 {
        c.blend((cx as i32) - 10 + k, cy as i32, rgb(240, 255, 252), 0.65);
        c.blend(cx as i32, (cy as i32) - 10 + k, rgb(240, 255, 252), 0.65);
    }
    c.circle_ring(cx, cy, size as f32 * 0.455, 2.5, rgb(119, 229, 206), 0.85);
    c.finish()
}

fn make_rune_ring() -> Result<TextureAsset, String> {
    let size = 128usize;
    let mut c = Canvas::new(size, size, rgb(16, 24, 34));
    let cx = size as f32 * 0.5;
    let cy = size as f32 * 0.5;
    // Two concentric bands of glyphs.
    for band in 0..2 {
        let radius = if band == 0 {
            size as f32 * 0.40
        } else {
            size as f32 * 0.31
        };
        let glyphs = if band == 0 { 16 } else { 12 };
        c.circle_ring(cx, cy, radius + 4.0, 1.5, rgb(46, 107, 120), 0.8);
        c.circle_ring(cx, cy, radius - 4.0, 1.5, rgb(46, 107, 120), 0.8);
        for g in 0..glyphs {
            let ang = std::f32::consts::TAU * g as f32 / glyphs as f32
                + if band == 0 { 0.0 } else { 0.26 };
            let gx = (cx + ang.cos() * radius) as i32;
            let gy = (cy + ang.sin() * radius) as i32;
            let len_f = |v: f32| v as i32;
            let seed = (g as u32) * 37 + (band as u32) * 101 + 3;
            // Each rune is a random rune-like stroke cluster.
            let strokes = 3 + (hash01(seed) * 2.0) as i32;
            for s in 0..strokes {
                let a = hash01(seed + s as u32 * 11 + 1) * std::f32::consts::TAU;
                let len = 3.0 + hash01(seed + s as u32 * 13 + 2) * 3.0;
                let x0 = gx + len_f(a.cos() * 1.5);
                let y0 = gy + len_f(a.sin() * 1.5);
                let x1 = gx + len_f((a + 0.8).cos() * len);
                let y1 = gy + len_f((a + 0.8).sin() * len);
                c.line(x0, y0, x1, y1, rgb(119, 229, 206), 0.95);
                c.line(x0 + 1, y0, x1 + 1, y1, rgb(210, 255, 246), 0.7);
            }
        }
    }
    // Spokes between rings.
    for g in 0..8 {
        let ang = std::f32::consts::TAU * g as f32 / 8.0;
        let x0 = (cx + ang.cos() * size as f32 * 0.33) as i32;
        let y0 = (cy + ang.sin() * size as f32 * 0.33) as i32;
        let x1 = (cx + ang.cos() * size as f32 * 0.38) as i32;
        let y1 = (cy + ang.sin() * size as f32 * 0.38) as i32;
        c.line(x0, y0, x1, y1, rgb(119, 229, 206), 0.8);
    }
    c.finish()
}

fn make_mirror() -> Result<TextureAsset, String> {
    let size = 64usize;
    let mut c = Canvas::new(size, size, rgb(9, 28, 38));
    let cx = size as f32 * 0.5;
    let cy = size as f32 * 0.5;
    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 + 0.5 - cx;
            let dy = y as f32 + 0.5 - cy;
            let r = (dx * dx + dy * dy).sqrt() / (size as f32 * 0.5);
            if r > 1.0 {
                continue;
            }
            let ripple = (r * 26.0).sin() * 0.5 + 0.5;
            let depth = (1.0 - r * r).max(0.0);
            let base = [
                (10.0 + 16.0 * depth) as u8,
                (34.0 + 46.0 * depth + ripple * 8.0) as u8,
                (44.0 + 52.0 * depth + ripple * 10.0) as u8,
            ];
            c.set(x as i32, y as i32, base);
            if r > 0.86 && r < 0.94 {
                c.blend(x as i32, y as i32, rgb(197, 207, 210), 0.75);
            }
        }
    }
    // Faint inner rune ring and moon glint.
    c.circle_ring(cx, cy, size as f32 * 0.31, 1.4, rgb(119, 229, 206), 0.55);
    for k in 0..12 {
        let ang = std::f32::consts::TAU * k as f32 / 12.0;
        let gx = (cx + ang.cos() * size as f32 * 0.31) as i32;
        let gy = (cy + ang.sin() * size as f32 * 0.31) as i32;
        c.blend(gx, gy, rgb(230, 255, 250), 0.9);
        c.blend(gx + 1, gy, rgb(119, 229, 206), 0.7);
    }
    c.circle_ring(
        cx - 4.0,
        cy - 5.0,
        size as f32 * 0.12,
        1.2,
        rgb(180, 230, 240),
        0.35,
    );
    c.circle_ring(
        cx + 3.0,
        cy + 4.0,
        size as f32 * 0.08,
        1.0,
        rgb(243, 157, 186),
        0.30,
    );
    c.finish()
}

fn make_glow() -> Result<TextureAsset, String> {
    let size = 32usize;
    let mut c = Canvas::new(size, size, rgb(255, 255, 255));
    for y in 0..size {
        for x in 0..size {
            let dx = (x as f32 + 0.5 - size as f32 * 0.5) / (size as f32 * 0.5);
            let dy = (y as f32 + 0.5 - size as f32 * 0.5) / (size as f32 * 0.5);
            let r = (dx * dx + dy * dy).sqrt();
            let a = (1.0 - r).clamp(0.0, 1.0);
            let alpha = (a * a * (0.55 + 0.45 * a) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8;
            c.set_rgba(x, y, [255, 255, 255, alpha]);
        }
    }
    c.finish()
}

fn make_knight_atlas() -> Result<TextureAsset, String> {
    let size = 64usize;
    let mut c = Canvas::new(size, size, rgb(133, 140, 147));
    // Steel quadrant.
    for y in 0..32 {
        for x in 0..32 {
            let sheen = ((x + y) as f32 * 0.25).sin() * 10.0;
            let v = (152.0 + sheen).clamp(0.0, 255.0) as u8;
            c.set(
                x,
                y,
                rgb(
                    v,
                    (f32::from(v) * 1.04).min(255.0) as u8,
                    (f32::from(v) * 1.10).min(255.0) as u8,
                ),
            );
        }
    }
    for &(rx, ry) in &[(5i32, 5i32), (26, 5), (5, 26), (26, 26)] {
        c.fill_rect(rx - 1, ry - 1, rx + 2, ry + 2, rgb(72, 78, 88), 0.95);
        c.blend(rx, ry, rgb(210, 218, 226), 0.9);
    }
    // Arden blue cloth quadrant.
    for y in 0..32 {
        for x in 32..64 {
            let weave = if (x + y) % 2 == 0 { 1.04 } else { 0.94 };
            let col = rgb(
                (34.0 * weave) as u8,
                (55.0 * weave) as u8,
                (80.0 * weave) as u8,
            );
            c.set(x, y, col);
        }
    }
    for y in 0..32 {
        c.blend(33, y, rgb(189, 154, 88), 0.95);
        c.blend(62, y, rgb(189, 154, 88), 0.95);
    }
    for x in 36..60 {
        c.blend(x, 4, rgb(189, 154, 88), 0.8);
        c.blend(x, 27, rgb(189, 154, 88), 0.8);
    }
    // Gold quadrant.
    for y in 32..64 {
        for x in 0..32 {
            let streak = ((x as f32 * 0.6 + y as f32 * 0.3).sin() * 0.5 + 0.5) * 40.0;
            let col = rgb(
                (170.0 + streak).min(255.0) as u8,
                (136.0 + streak * 0.85).min(255.0) as u8,
                (70.0 + streak * 0.5).min(255.0) as u8,
            );
            c.set(x, y, col);
        }
    }
    c.fill_rect(0, 32, 32, 34, rgb(238, 210, 142), 0.6);
    // Dark leather/iron quadrant.
    for y in 32..64 {
        for x in 32..64 {
            let n = (hash01((x as u32) * 13 + (y as u32) * 29) * 18.0) as u8;
            c.set(x, y, rgb(30 + n, 34 + n, 42 + n));
        }
    }
    for k in 0..(32 * 2) {
        let x = 32 + k / 2;
        let y = 32 + k % 32;
        c.blend(x, y, rgb(58, 64, 74), 0.3);
    }
    c.finish()
}

fn make_kitten_atlas() -> Result<TextureAsset, String> {
    let size = 64usize;
    let mut c = Canvas::new(size, size, rgb(197, 207, 210));
    // Silver fur quadrant with soft stripes.
    for y in 0..32 {
        for x in 0..32 {
            let stripe = ((y as f32 * 0.55 + x as f32 * 0.1).sin() * 0.5 + 0.5) * 14.0;
            let v = (196.0 - stripe).clamp(0.0, 255.0) as u8;
            c.set(
                x,
                y,
                rgb(
                    v,
                    (f32::from(v) * 1.04).min(255.0) as u8,
                    (f32::from(v) * 1.06).min(255.0) as u8,
                ),
            );
        }
    }
    // Dark slate quadrant.
    for y in 0..32 {
        for x in 32..64 {
            let n = (hash01((x as u32) * 7 + (y as u32) * 19) * 14.0) as u8;
            c.set(x, y, rgb(70 + n, 78 + n, 92 + n));
        }
    }
    // Pink ribbon quadrant.
    for y in 32..64 {
        for x in 0..32 {
            let shine = ((x as f32 * 0.2 + y as f32 * 0.35).sin() * 0.5 + 0.5) * 28.0;
            c.set(
                x,
                y,
                rgb(
                    (236.0 + shine * 0.2).min(255.0) as u8,
                    (146.0 + shine).min(255.0) as u8,
                    (178.0 + shine).min(255.0) as u8,
                ),
            );
        }
    }
    for k in 0..32 {
        c.blend(5 + k * 22 / 32, 37, rgb(255, 214, 228), 0.8);
    }
    // Teal eye quadrant.
    for y in 32..64 {
        for x in 32..64 {
            let dx = x as f32 - 48.0;
            let dy = y as f32 - 48.0;
            let d = (dx * dx + dy * dy).sqrt();
            let core = (1.0 - d / 16.0).clamp(0.0, 1.0);
            let r = (70.0 + 60.0 * core) as u8;
            let g = (190.0 + 60.0 * core).min(255.0) as u8;
            let b = (170.0 + 70.0 * core).min(255.0) as u8;
            c.set(x, y, rgb(r, g, b));
        }
    }
    c.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_set_is_deterministic_and_complete() {
        let a = ProceduralTextures::build().expect("textures");
        let b = ProceduralTextures::build().expect("textures");
        assert_eq!(a.paving.rgba8, b.paving.rgba8);
        assert_eq!(a.knight_atlas.rgba8, b.knight_atlas.rgba8);
        assert_eq!(a.kitten_atlas.rgba8, b.kitten_atlas.rgba8);
        assert_eq!(a.paving.width, 128);
        assert_eq!(a.paving.rgba8.len(), 128 * 128 * 4);
        assert_eq!(a.glow.rgba8.len(), 32 * 32 * 4);
        // Glow sprite must have transparent corners and a bright centre alpha.
        let corner_alpha = a.glow.rgba8[3];
        let center_alpha = a.glow.rgba8[(16 * 32 + 16) * 4 + 3];
        assert!(corner_alpha < 16);
        assert!(center_alpha > 200);
    }

    #[test]
    fn textures_are_not_flat_fills() {
        let t = ProceduralTextures::build().expect("textures");
        let check_variety = |tex: &TextureAsset| {
            let first = &tex.rgba8[0..3];
            tex.rgba8.chunks_exact(4).any(|px| &px[0..3] != first)
        };
        assert!(check_variety(&t.paving));
        assert!(check_variety(&t.stone_wall));
        assert!(check_variety(&t.basalt));
        assert!(check_variety(&t.wood));
        assert!(check_variety(&t.cloth_arden));
        assert!(check_variety(&t.cloth_lior));
        assert!(check_variety(&t.crystal));
        assert!(check_variety(&t.portal));
        assert!(check_variety(&t.rune_ring));
        assert!(check_variety(&t.mirror));
        assert!(check_variety(&t.knight_atlas));
        assert!(check_variety(&t.kitten_atlas));
    }

    #[test]
    fn atlas_regions_are_inside_unit_square() {
        let rects = [
            ATLAS_STEEL,
            ATLAS_CLOTH,
            ATLAS_GOLD,
            ATLAS_DARK,
            KITTEN_FUR,
            KITTEN_DARK,
            KITTEN_PINK,
            KITTEN_TEAL,
        ];
        for r in rects {
            assert!(r[0] >= 0.0 && r[1] >= 0.0 && r[2] <= 1.0 && r[3] <= 1.0);
            assert!(r[2] > r[0] && r[3] > r[1]);
        }
    }
}
