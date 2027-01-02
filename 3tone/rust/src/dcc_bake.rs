//! UV atlas baking for DCC documents.
//!
//! This module rasterizes [`DccDocument`] triangle UVs into a deterministic
//! RGBA8 [`TextureAsset`] using procedural color sources. It is CPU-only,
//! zero-dependency, and safe: no FFI, no runtime allocations inside the
//! per-pixel loops beyond the output buffer prepared up front.

use std::error::Error;
use std::fmt;

use crate::assets::{AssetError, TextureAsset};
use crate::ga_dcc::DccDocument;
use crate::image::{self, ImageError};
use crate::mesh_edit::{MeshFace, MeshVertex, VertexId};

/// Maximum bake width or height in pixels.
pub const MAX_BAKE_DIMENSION: u32 = 4096;
/// Maximum total bake pixel count (width * height).
pub const MAX_BAKE_PIXELS: usize = 16_777_216; // 4096 * 4096
/// Maximum padding/dilation radius in pixels.
pub const MAX_BAKE_PADDING: u32 = 256;

/// Output texture size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BakeSize {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

impl BakeSize {
    /// Creates a validated bake size.
    pub fn new(width: u32, height: u32) -> Result<Self, DccBakeError> {
        let size = Self { width, height };
        size.validate()?;
        Ok(size)
    }

    /// Validates dimensions and total pixel limit.
    pub fn validate(self) -> Result<(), DccBakeError> {
        if self.width == 0 || self.height == 0 {
            return Err(DccBakeError::InvalidSize {
                width: self.width,
                height: self.height,
                reason: "width and height must be >= 1".to_owned(),
            });
        }
        if self.width > MAX_BAKE_DIMENSION || self.height > MAX_BAKE_DIMENSION {
            return Err(DccBakeError::InvalidSize {
                width: self.width,
                height: self.height,
                reason: format!("dimension exceeds MAX_BAKE_DIMENSION ({MAX_BAKE_DIMENSION})"),
            });
        }
        let pixels = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or_else(|| DccBakeError::LimitExceeded {
                name: "pixels".to_owned(),
                value: u64::from(self.width).saturating_mul(u64::from(self.height)),
                limit: MAX_BAKE_PIXELS as u64,
            })?;
        if pixels > MAX_BAKE_PIXELS {
            return Err(DccBakeError::LimitExceeded {
                name: "pixels".to_owned(),
                value: pixels as u64,
                limit: MAX_BAKE_PIXELS as u64,
            });
        }
        Ok(())
    }

    fn pixel_count(self) -> usize {
        // Safe after validate(); keep checked arithmetic for robustness.
        (self.width as usize)
            .checked_mul(self.height as usize)
            .unwrap_or(0)
    }
}

/// How UV coordinates outside `[0, 1]` are handled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UvOutside {
    /// Clamp UV coordinates to `[0, 1]` before sampling/rasterization.
    #[default]
    Clamp,
    /// Reject out-of-range UV coordinates as an error.
    Error,
}

/// Deterministic procedural color source for baking.
///
/// Colors are linear RGBA values in `[0.0, 1.0]` unless noted; bake clamps
/// and rejects non-finite components.
#[derive(Clone, Debug, PartialEq)]
pub enum BakeSource {
    /// Fill covered pixels with one constant color.
    Constant([f32; 4]),
    /// Pixel-space checkerboard. `cell_px` is the cell size in pixels.
    Checker {
        /// Checker cell size in pixels (>= 1).
        cell_px: u32,
        /// Color for even cells.
        color_a: [f32; 4],
        /// Color for odd cells.
        color_b: [f32; 4],
    },
    /// Horizontal gradient along U (`left` at u=0, `right` at u=1).
    GradientU {
        /// Color at u=0.
        left: [f32; 4],
        /// Color at u=1.
        right: [f32; 4],
    },
    /// Vertical gradient along V (`top` at v=0, `bottom` at v=1).
    GradientV {
        /// Color at v=0.
        top: [f32; 4],
        /// Color at v=1.
        bottom: [f32; 4],
    },
    /// Color selected by [`MeshFace::material_index()`].
    ///
    /// If the material index is outside the palette, it wraps modulo palette
    /// length (`index % colors.len()`), which is deterministic and convenient
    /// for small palettes.
    FacePalette {
        /// Palette colors.
        colors: Vec<[f32; 4]>,
    },
}

/// Baking options.
#[derive(Clone, Debug, PartialEq)]
pub struct BakeOptions {
    /// Output texture size.
    pub size: BakeSize,
    /// Procedural source.
    pub source: BakeSource,
    /// Background color for pixels not covered by any UV triangle.
    pub background: [f32; 4],
    /// Dilation radius in pixels applied after rasterization.
    pub padding_px: u32,
    /// If true, V is flipped so UV origin is bottom-left.
    pub flip_v: bool,
    /// Handling for UV coordinates outside `[0, 1]`.
    pub uv_outside: UvOutside,
}

impl BakeOptions {
    /// Validates options without borrowing a document.
    pub fn validate(&self) -> Result<(), DccBakeError> {
        self.size.validate()?;
        validate_color(self.background, "background")?;
        let max_padding = (self.size.width.min(self.size.height) / 4).min(MAX_BAKE_PADDING);
        if self.padding_px > max_padding {
            return Err(DccBakeError::LimitExceeded {
                name: "padding_px".to_owned(),
                value: u64::from(self.padding_px),
                limit: u64::from(max_padding),
            });
        }
        validate_source(&self.source)?;
        Ok(())
    }
}

/// Bake result.
#[derive(Clone, Debug)]
pub struct BakedTexture {
    /// Baked RGBA8 texture.
    pub texture: TextureAsset,
    /// Number of pixels covered by at least one triangle before dilation.
    pub filled_pixels: usize,
    /// Number of rasterized (non-degenerate, accepted) triangles.
    pub covered_triangles: usize,
    /// Number of triangles skipped because their UV area is degenerate.
    pub skipped_degenerate: usize,
    /// Number of UV coordinates clamped because they were outside `[0, 1]`.
    pub clamped_uv_components: usize,
    /// Number of pixels added by dilation/padding.
    pub padded_pixels: usize,
}

/// Errors produced by UV atlas baking.
#[derive(Debug)]
pub enum DccBakeError {
    /// Texture size is invalid.
    InvalidSize {
        /// Requested width.
        width: u32,
        /// Requested height.
        height: u32,
        /// Human-readable reason.
        reason: String,
    },
    /// A numeric/collection limit was exceeded.
    LimitExceeded {
        /// Limit name.
        name: String,
        /// Observed value.
        value: u64,
        /// Allowed limit.
        limit: u64,
    },
    /// A value was non-finite (NaN/Inf).
    NonFinite {
        /// Value name.
        name: String,
    },
    /// A UV coordinate/value was invalid.
    InvalidUv {
        /// Human-readable reason.
        reason: String,
    },
    /// UV data was missing where required.
    MissingUv {
        /// Human-readable reason.
        reason: String,
    },
    /// Source configuration is invalid.
    InvalidSource {
        /// Human-readable reason.
        reason: String,
    },
    /// Source mesh/document is invalid.
    InvalidMesh {
        /// Human-readable reason.
        reason: String,
    },
    /// Image encoding/IO failed.
    Image(ImageError),
}

impl fmt::Display for DccBakeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSize {
                width,
                height,
                reason,
            } => write!(f, "invalid bake size {width}x{height}: {reason}"),
            Self::LimitExceeded { name, value, limit } => {
                write!(f, "limit exceeded for {name}: {value} > {limit}")
            }
            Self::NonFinite { name } => write!(f, "non-finite value: {name}"),
            Self::InvalidUv { reason } => write!(f, "invalid UV: {reason}"),
            Self::MissingUv { reason } => write!(f, "missing UV: {reason}"),
            Self::InvalidSource { reason } => write!(f, "invalid bake source: {reason}"),
            Self::InvalidMesh { reason } => write!(f, "invalid mesh/document: {reason}"),
            Self::Image(err) => write!(f, "image error: {err}"),
        }
    }
}

impl Error for DccBakeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Image(err) => Some(err),
            _ => None,
        }
    }
}

impl From<ImageError> for DccBakeError {
    fn from(value: ImageError) -> Self {
        Self::Image(value)
    }
}

fn validate_color(color: [f32; 4], name: &str) -> Result<(), DccBakeError> {
    for (index, component) in color.iter().copied().enumerate() {
        if !component.is_finite() {
            return Err(DccBakeError::NonFinite {
                name: format!("{name}[{index}]"),
            });
        }
        if !(0.0..=1.0).contains(&component) {
            return Err(DccBakeError::InvalidSource {
                reason: format!("{name}[{index}] must be in 0.0..=1.0, got {component}"),
            });
        }
    }
    Ok(())
}

fn validate_source(source: &BakeSource) -> Result<(), DccBakeError> {
    match source {
        BakeSource::Constant(color) => validate_color(*color, "source.constant"),
        BakeSource::Checker {
            cell_px,
            color_a,
            color_b,
        } => {
            if *cell_px == 0 {
                return Err(DccBakeError::InvalidSource {
                    reason: "checker cell_px must be >= 1".to_owned(),
                });
            }
            validate_color(*color_a, "source.checker.color_a")?;
            validate_color(*color_b, "source.checker.color_b")?;
            Ok(())
        }
        BakeSource::GradientU { left, right } => {
            validate_color(*left, "source.gradient_u.left")?;
            validate_color(*right, "source.gradient_u.right")
        }
        BakeSource::GradientV { top, bottom } => {
            validate_color(*top, "source.gradient_v.top")?;
            validate_color(*bottom, "source.gradient_v.bottom")
        }
        BakeSource::FacePalette { colors } => {
            if colors.is_empty() {
                return Err(DccBakeError::InvalidSource {
                    reason: "face palette must not be empty".to_owned(),
                });
            }
            if colors.len() > 65_536 {
                return Err(DccBakeError::LimitExceeded {
                    name: "face_palette.colors".to_owned(),
                    value: colors.len() as u64,
                    limit: 65_536,
                });
            }
            for (index, color) in colors.iter().copied().enumerate() {
                validate_color(color, &format!("source.face_palette[{index}]"))?;
            }
            Ok(())
        }
    }
}

fn color_to_rgba8(color: [f32; 4]) -> [u8; 4] {
    // Components are validated to be finite and in 0..=1.
    let mut out = [0_u8; 4];
    for (dst, src) in out.iter_mut().zip(color.iter().copied()) {
        let scaled = (src * 255.0).round().clamp(0.0, 255.0);
        *dst = scaled as u8;
    }
    out
}

fn lerp_color(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
        a[3] + (b[3] - a[3]) * t,
    ]
}

fn source_color_for_pixel(
    source: &BakeSource,
    face: &MeshFace,
    x: u32,
    y: u32,
    _width: u32,
    _height: u32,
    uv: [f32; 2],
) -> [u8; 4] {
    let color = match source {
        BakeSource::Constant(color) => *color,
        BakeSource::Checker {
            cell_px,
            color_a,
            color_b,
        } => {
            let cell = *cell_px;
            let cx = x / cell;
            let cy = y / cell;
            if ((cx + cy) & 1) == 0 {
                *color_a
            } else {
                *color_b
            }
        }
        BakeSource::GradientU { left, right } => lerp_color(*left, *right, uv[0]),
        BakeSource::GradientV { top, bottom } => lerp_color(*top, *bottom, uv[1]),
        BakeSource::FacePalette { colors } => {
            if colors.is_empty() {
                [0.0, 0.0, 0.0, 1.0]
            } else {
                let idx = (face.material_index() as usize) % colors.len();
                colors[idx]
            }
        }
    };
    color_to_rgba8(color)
}

fn validate_uv(uv: [f32; 2], name: &str) -> Result<(), DccBakeError> {
    if !uv[0].is_finite() || !uv[1].is_finite() {
        return Err(DccBakeError::NonFinite {
            name: name.to_owned(),
        });
    }
    // UV coordinates are finite; range is handled by UvOutside policy.
    Ok(())
}

fn clamp01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

fn normalize_uv(
    uv: [f32; 2],
    uv_outside: UvOutside,
    clamped_uv_components: &mut usize,
    context: &str,
) -> Result<[f32; 2], DccBakeError> {
    validate_uv(uv, context)?;
    let mut out = uv;
    for i in 0..2 {
        if out[i] < 0.0 || out[i] > 1.0 {
            match uv_outside {
                UvOutside::Clamp => {
                    out[i] = clamp01(out[i]);
                    *clamped_uv_components = clamped_uv_components.saturating_add(1);
                }
                UvOutside::Error => {
                    return Err(DccBakeError::InvalidUv {
                        reason: format!("{context}[{i}] is outside 0.0..=1.0 ({})", out[i]),
                    });
                }
            }
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
struct UvPoint {
    x: f32,
    y: f32,
}

fn uv_to_pixel_space(uv: [f32; 2], width: u32, height: u32, flip_v: bool) -> UvPoint {
    let u = uv[0];
    let v = if flip_v { 1.0 - uv[1] } else { uv[1] };
    UvPoint {
        x: u * (width as f32),
        y: v * (height as f32),
    }
}

fn edge(a: UvPoint, b: UvPoint, c: UvPoint) -> f32 {
    (c.x - a.x) * (b.y - a.y) - (c.y - a.y) * (b.x - a.x)
}

fn is_top_left(a: UvPoint, b: UvPoint) -> bool {
    // In our pixel-space y grows downward.
    // Top edge: horizontal and directed to the left in screen space? Use standard rule:
    // top edge has dy == 0 and dx > 0; left edge has dy < 0.
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    dy < 0.0 || (dy == 0.0 && dx > 0.0)
}

fn point_in_triangle(p: UvPoint, a: UvPoint, b: UvPoint, c: UvPoint, area: f32) -> bool {
    // Normalize winding so area is positive.
    let (b2, c2, area2) = if area < 0.0 {
        (c, b, -area)
    } else {
        (b, c, area)
    };
    let _ = area2;
    // Barycentric edge functions for vertices a, b2, c2.
    let w0 = edge(b2, c2, p);
    let w1 = edge(c2, a, p);
    let w2 = edge(a, b2, p);

    // Top-left fill rule: include edge when edge function is zero and edge is top/left.
    let bias0 = w0 == 0.0 && is_top_left(b2, c2);
    let bias1 = w1 == 0.0 && is_top_left(c2, a);
    let bias2 = w2 == 0.0 && is_top_left(a, b2);

    (w0 > 0.0 || bias0) && (w1 > 0.0 || bias1) && (w2 > 0.0 || bias2)
}

fn triangle_bounds(
    a: UvPoint,
    b: UvPoint,
    c: UvPoint,
    width: u32,
    height: u32,
) -> Option<(u32, u32, u32, u32)> {
    let min_x = a.x.min(b.x).min(c.x).floor();
    let min_y = a.y.min(b.y).min(c.y).floor();
    let max_x = a.x.max(b.x).max(c.x).ceil();
    let max_y = a.y.max(b.y).max(c.y).ceil();
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return None;
    }
    let min_x = min_x.max(0.0) as i64;
    let min_y = min_y.max(0.0) as i64;
    let max_x = max_x.min((i64::from(width) - 1) as f32) as i64;
    let max_y = max_y.min((i64::from(height) - 1) as f32) as i64;
    if min_x > max_x || min_y > max_y {
        return None;
    }
    let min_x = min_x.clamp(0, i64::from(u32::MAX)) as u32;
    let min_y = min_y.clamp(0, i64::from(u32::MAX)) as u32;
    let max_x = max_x.clamp(0, i64::from(u32::MAX)) as u32;
    let max_y = max_y.clamp(0, i64::from(u32::MAX)) as u32;
    Some((min_x, min_y, max_x, max_y))
}

fn pixel_index(x: u32, y: u32, width: u32) -> Option<usize> {
    let y_off = (y as usize).checked_mul(width as usize)?;
    let idx = y_off.checked_add(x as usize)?;
    idx.checked_mul(4)
}

fn mesh_vertex(
    mesh: &crate::mesh_edit::EditableMesh,
    id: VertexId,
) -> Result<&MeshVertex, DccBakeError> {
    mesh.vertex(id).ok_or_else(|| DccBakeError::InvalidMesh {
        reason: format!("face references missing vertex {id}"),
    })
}

#[derive(Debug, Default)]
struct BakeCounters {
    filled_pixels: usize,
    covered_triangles: usize,
    skipped_degenerate: usize,
    clamped_uv_components: usize,
}

fn rasterize_triangle(
    options: &BakeOptions,
    face: &MeshFace,
    uvs: [[f32; 2]; 3],
    rgba: &mut [u8],
    covered: &mut [bool],
    counters: &mut BakeCounters,
) -> Result<(), DccBakeError> {
    let width = options.size.width;
    let height = options.size.height;
    let p0 = uv_to_pixel_space(uvs[0], width, height, options.flip_v);
    let p1 = uv_to_pixel_space(uvs[1], width, height, options.flip_v);
    let p2 = uv_to_pixel_space(uvs[2], width, height, options.flip_v);
    let area = edge(p0, p1, p2);
    if !area.is_finite() {
        return Err(DccBakeError::InvalidUv {
            reason: "triangle area is not finite".to_owned(),
        });
    }
    if area.abs() <= f32::EPSILON {
        counters.skipped_degenerate = counters.skipped_degenerate.saturating_add(1);
        return Ok(());
    }

    let Some((min_x, min_y, max_x, max_y)) = triangle_bounds(p0, p1, p2, width, height) else {
        return Ok(());
    };

    let mut triangle_covered = false;
    let mut y = min_y;
    while y <= max_y {
        let mut x = min_x;
        while x <= max_x {
            let p = UvPoint {
                x: (x as f32) + 0.5,
                y: (y as f32) + 0.5,
            };
            if point_in_triangle(p, p0, p1, p2, area) {
                let sample_uv = pixel_center_uv(x, y, width, height, options.flip_v);
                let color =
                    source_color_for_pixel(&options.source, face, x, y, width, height, sample_uv);
                if let Some(offset) = pixel_index(x, y, width) {
                    if offset + 4 <= rgba.len() {
                        let cov_idx = y as usize * width as usize + x as usize;
                        if !covered[cov_idx] {
                            counters.filled_pixels = counters.filled_pixels.saturating_add(1);
                        }
                        rgba[offset..offset + 4].copy_from_slice(&color);
                        covered[cov_idx] = true;
                        triangle_covered = true;
                    }
                }
            }
            if x == max_x {
                break;
            }
            x += 1;
        }
        if y == max_y {
            break;
        }
        y += 1;
    }
    if triangle_covered {
        counters.covered_triangles = counters.covered_triangles.saturating_add(1);
    }
    Ok(())
}

fn rasterize_mesh_faces(
    mesh: &crate::mesh_edit::EditableMesh,
    options: &BakeOptions,
    rgba: &mut [u8],
    covered: &mut [bool],
) -> Result<BakeCounters, DccBakeError> {
    let mut counters = BakeCounters::default();
    for (_face_id, face) in mesh.faces() {
        let verts = face.vertices();
        if verts.len() < 3 {
            return Err(DccBakeError::InvalidMesh {
                reason: "face has fewer than 3 vertices".to_owned(),
            });
        }
        let v0 = mesh_vertex(mesh, verts[0])?;
        let uv0 = normalize_uv(
            v0.uv,
            options.uv_outside,
            &mut counters.clamped_uv_components,
            "vertex uv",
        )?;
        for i in 1..(verts.len() - 1) {
            let v1 = mesh_vertex(mesh, verts[i])?;
            let v2 = mesh_vertex(mesh, verts[i + 1])?;
            let uv1 = normalize_uv(
                v1.uv,
                options.uv_outside,
                &mut counters.clamped_uv_components,
                "vertex uv",
            )?;
            let uv2 = normalize_uv(
                v2.uv,
                options.uv_outside,
                &mut counters.clamped_uv_components,
                "vertex uv",
            )?;
            rasterize_triangle(options, face, [uv0, uv1, uv2], rgba, covered, &mut counters)?;
        }
    }
    Ok(counters)
}

/// Bakes a procedural UV atlas texture for a DCC document.
///
/// Rasterization rules (deterministic, documented):
/// - Faces are traversed in [`EditableMesh::faces()`] order (`BTreeMap` order).
/// - Each face is triangulated as a fan `(v0, vi, vi+1)` matching
///   [`EditableMesh::to_mesh_asset`].
/// - A pixel is covered when its center `(x + 0.5, y + 0.5)` is inside a
///   triangle using barycentric edge tests with a top-left tie-break rule.
/// - Overlapping UV triangles are resolved by "last triangle in traversal
///   order wins".
/// - UV coordinates outside `[0, 1]` are clamped or rejected according to
///   [`BakeOptions::uv_outside`].
/// - Degenerate UV triangles (zero signed area) are skipped and counted.
/// - Optional dilation (`padding_px`) copies the nearest already-covered color
///   into empty pixels using a deterministic BFS in 4-neighborhood order
///   (right, left, down, up).
pub fn bake_uv_atlas(
    doc: &DccDocument,
    options: &BakeOptions,
) -> Result<BakedTexture, DccBakeError> {
    options.validate()?;
    doc.mesh()
        .validate_invariants()
        .map_err(|e| DccBakeError::InvalidMesh {
            reason: e.to_string(),
        })?;

    let width = options.size.width;
    let height = options.size.height;
    let pixel_count = options.size.pixel_count();
    let mut rgba = vec![0_u8; pixel_count.saturating_mul(4)];
    let bg = color_to_rgba8(options.background);
    for px in rgba.chunks_exact_mut(4) {
        px.copy_from_slice(&bg);
    }
    let mut covered = vec![false; pixel_count];

    let counters = rasterize_mesh_faces(doc.mesh(), options, &mut rgba, &mut covered)?;

    let mut padded_pixels: usize = 0;
    if options.padding_px > 0 {
        padded_pixels = dilate_rgba(&mut rgba, &mut covered, width, height, options.padding_px)?;
    }

    let texture = TextureAsset::new(width, height, rgba).map_err(map_asset_error)?;
    Ok(BakedTexture {
        texture,
        filled_pixels: counters.filled_pixels,
        covered_triangles: counters.covered_triangles,
        skipped_degenerate: counters.skipped_degenerate,
        clamped_uv_components: counters.clamped_uv_components,
        padded_pixels,
    })
}

fn pixel_center_uv(x: u32, y: u32, width: u32, height: u32, flip_v: bool) -> [f32; 2] {
    let u = ((x as f32) + 0.5) / (width as f32);
    let v_top = ((y as f32) + 0.5) / (height as f32);
    let v = if flip_v { 1.0 - v_top } else { v_top };
    [clamp01(u), clamp01(v)]
}

fn map_asset_error(err: AssetError) -> DccBakeError {
    match err {
        AssetError::InvalidDimensions => DccBakeError::InvalidSize {
            width: 0,
            height: 0,
            reason: "texture asset rejected dimensions".to_owned(),
        },
        AssetError::SizeLimit => DccBakeError::LimitExceeded {
            name: "texture_bytes".to_owned(),
            value: 0,
            limit: 0,
        },
        other => DccBakeError::InvalidMesh {
            reason: other.to_string(),
        },
    }
}

/// Dilates covered pixels into empty neighbors up to `radius` pixels.
///
/// Uses a deterministic BFS over 4-neighborhood in order: right, left, down, up.
/// Existing covered pixels are never overwritten.
fn dilate_rgba(
    rgba: &mut [u8],
    covered: &mut [bool],
    width: u32,
    height: u32,
    radius: u32,
) -> Result<usize, DccBakeError> {
    if radius == 0 {
        return Ok(0);
    }
    let max_padding = (width.min(height) / 4).min(MAX_BAKE_PADDING);
    if radius > max_padding {
        return Err(DccBakeError::LimitExceeded {
            name: "padding_px".to_owned(),
            value: u64::from(radius),
            limit: u64::from(max_padding),
        });
    }
    let w = width as usize;
    let h = height as usize;
    let total = w
        .checked_mul(h)
        .ok_or_else(|| DccBakeError::LimitExceeded {
            name: "pixels".to_owned(),
            value: u64::from(width).saturating_mul(u64::from(height)),
            limit: MAX_BAKE_PIXELS as u64,
        })?;
    if covered.len() != total || rgba.len() != total.saturating_mul(4) {
        return Err(DccBakeError::InvalidMesh {
            reason: "internal bake buffer size mismatch".to_owned(),
        });
    }

    let mut dist = vec![u16::MAX; total];
    let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    // Seed queue in deterministic scanline order.
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if covered[idx] {
                dist[idx] = 0;
                queue.push_back(idx);
            }
        }
    }

    let mut padded: usize = 0;
    let radius_u16 = u16::try_from(radius).unwrap_or(u16::MAX);
    while let Some(idx) = queue.pop_front() {
        let d = dist[idx];
        if d >= radius_u16 {
            continue;
        }
        let x = idx % w;
        let y = idx / w;
        let src_offset = idx * 4;
        let mut src = [0_u8; 4];
        if src_offset + 4 <= rgba.len() {
            src.copy_from_slice(&rgba[src_offset..src_offset + 4]);
        }
        let neighbors: [(isize, isize); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
        for (dx, dy) in neighbors {
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let nidx = (ny as usize) * w + (nx as usize);
            if dist[nidx] != u16::MAX {
                continue;
            }
            dist[nidx] = d + 1;
            if !covered[nidx] {
                let dst_offset = nidx * 4;
                if dst_offset + 4 <= rgba.len() {
                    rgba[dst_offset..dst_offset + 4].copy_from_slice(&src);
                    covered[nidx] = true;
                    padded = padded.saturating_add(1);
                }
            }
            queue.push_back(nidx);
        }
    }
    Ok(padded)
}

/// Bakes a UV atlas and encodes it as PNG bytes.
pub fn bake_uv_atlas_png(
    doc: &DccDocument,
    options: &BakeOptions,
) -> Result<(BakedTexture, Vec<u8>), DccBakeError> {
    let baked = bake_uv_atlas(doc, options)?;
    let png = image::encode_png(&baked.texture)?;
    Ok((baked, png))
}

/// Bakes a UV atlas and writes it as a PNG file.
pub fn bake_uv_atlas_to_png(
    doc: &DccDocument,
    options: &BakeOptions,
    path: impl AsRef<std::path::Path>,
) -> Result<BakedTexture, DccBakeError> {
    let (baked, png) = bake_uv_atlas_png(doc, options)?;
    std::fs::write(path, png).map_err(ImageError::Io)?;
    Ok(baked)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga_dcc::{DccDocument, DccPrimitive, UvAxis, UvProjection, UvProjectionOptions};
    use crate::mesh_edit::MeshVertex;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn uv_opts(scale: f32, offset: [f32; 2], wrap: bool) -> UvProjectionOptions {
        UvProjectionOptions {
            scale,
            offset,
            wrap,
        }
    }

    fn make_plane_doc() -> DccDocument {
        let mut doc = DccDocument::new("plane", "Plane").expect("doc");
        doc.set_primitive(&DccPrimitive::Plane {
            size: [2.0, 2.0],
            subdivisions_x: 1,
            subdivisions_y: 1,
        })
        .expect("plane");
        // Project UVs from XZ onto the XZ plane (axis Y).
        doc.project_uvs(
            UvProjection::Planar { axis: UvAxis::Y },
            uv_opts(1.0, [0.0, 0.0], false),
        )
        .expect("project uv");
        doc
    }

    fn pixel(tex: &TextureAsset, x: u32, y: u32) -> [u8; 4] {
        let idx = ((y * tex.width + x) as usize) * 4;
        [
            tex.rgba8[idx],
            tex.rgba8[idx + 1],
            tex.rgba8[idx + 2],
            tex.rgba8[idx + 3],
        ]
    }

    #[test]
    fn constant_bake_fills_plane_and_background() {
        let doc = make_plane_doc();
        let opts = BakeOptions {
            size: BakeSize::new(16, 16).expect("size"),
            source: BakeSource::Constant([1.0, 0.0, 0.0, 1.0]),
            background: [0.0, 0.0, 1.0, 1.0],
            padding_px: 0,
            flip_v: false,
            uv_outside: UvOutside::Clamp,
        };
        let baked = bake_uv_atlas(&doc, &opts).expect("bake");
        assert_eq!(baked.texture.width, 16);
        assert_eq!(baked.texture.height, 16);
        assert!(baked.covered_triangles >= 2);
        assert_eq!(baked.skipped_degenerate, 0);
        // Center should be red (covered).
        assert_eq!(pixel(&baked.texture, 8, 8), [255, 0, 0, 255]);
        // Corners of a full-UV plane should also be covered by top-left rule.
        assert_eq!(pixel(&baked.texture, 0, 0), [255, 0, 0, 255]);
        // No background expected inside full plane, but background is valid color.
        assert!(baked.filled_pixels > 0);
    }

    #[test]
    fn checker_gradient_and_face_palette_sources() {
        let _doc = make_plane_doc();
        // Build a custom mesh with material indices.
        let mut custom = DccDocument::new("m", "m").expect("doc");
        {
            let mesh = custom.mesh_mut();
            let _slot0 = mesh
                .add_material_slot(crate::mesh_edit::MaterialSlot::new("mat0", None).unwrap())
                .unwrap();
            let _slot1 = mesh
                .add_material_slot(crate::mesh_edit::MaterialSlot::new("mat1", None).unwrap())
                .unwrap();
            let v0 = mesh
                .add_vertex(MeshVertex::new([0.0, 0.0, 0.0], [0.0, 0.0], None).unwrap())
                .unwrap();
            let v1 = mesh
                .add_vertex(MeshVertex::new([1.0, 0.0, 0.0], [1.0, 0.0], None).unwrap())
                .unwrap();
            let v2 = mesh
                .add_vertex(MeshVertex::new([1.0, 1.0, 0.0], [1.0, 1.0], None).unwrap())
                .unwrap();
            let v3 = mesh
                .add_vertex(MeshVertex::new([0.0, 1.0, 0.0], [0.0, 1.0], None).unwrap())
                .unwrap();
            let f0 = mesh.add_face(vec![v0, v1, v2]).unwrap();
            let f1 = mesh.add_face(vec![v0, v2, v3]).unwrap();
            // Default mesh has one slot (index 0), so added slots are 1 and 2.
            // FacePalette uses index % colors.len(): 2%2=0 (red), 1%2=1 (blue).
            mesh.assign_face_material(&[f0], 2).unwrap();
            mesh.assign_face_material(&[f1], 1).unwrap();
        }

        let checker = bake_uv_atlas(
            &custom,
            &BakeOptions {
                size: BakeSize::new(8, 8).expect("size"),
                source: BakeSource::Checker {
                    cell_px: 4,
                    color_a: [1.0, 1.0, 1.0, 1.0],
                    color_b: [0.0, 0.0, 0.0, 1.0],
                },
                background: [0.5, 0.5, 0.5, 1.0],
                padding_px: 0,
                flip_v: false,
                uv_outside: UvOutside::Clamp,
            },
        )
        .expect("checker");
        assert_eq!(pixel(&checker.texture, 0, 0), [255, 255, 255, 255]);
        assert_eq!(pixel(&checker.texture, 4, 0), [0, 0, 0, 255]);
        assert_eq!(pixel(&checker.texture, 0, 4), [0, 0, 0, 255]);
        assert_eq!(pixel(&checker.texture, 4, 4), [255, 255, 255, 255]);

        let grad = bake_uv_atlas(
            &custom,
            &BakeOptions {
                size: BakeSize::new(8, 8).expect("size"),
                source: BakeSource::GradientU {
                    left: [0.0, 0.0, 0.0, 1.0],
                    right: [1.0, 0.0, 0.0, 1.0],
                },
                background: [0.0, 1.0, 0.0, 1.0],
                padding_px: 0,
                flip_v: false,
                uv_outside: UvOutside::Clamp,
            },
        )
        .expect("grad");
        let left = pixel(&grad.texture, 0, 4);
        let right = pixel(&grad.texture, 7, 4);
        assert!(left[0] < right[0]);

        let palette = bake_uv_atlas(
            &custom,
            &BakeOptions {
                size: BakeSize::new(16, 16).expect("size"),
                source: BakeSource::FacePalette {
                    colors: vec![[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]],
                },
                background: [0.0, 1.0, 0.0, 1.0],
                padding_px: 0,
                flip_v: false,
                uv_outside: UvOutside::Clamp,
            },
        )
        .expect("palette");
        // The two triangles split the quad diagonally (v0-v1-v2 and v0-v2-v3).
        // Pick points clearly inside each triangle.
        assert_eq!(pixel(&palette.texture, 12, 10), [255, 0, 0, 255]); // lower-right triangle (mat 0)
        assert_eq!(pixel(&palette.texture, 3, 5), [0, 0, 255, 255]); // upper-left triangle (mat 1)
    }

    #[test]
    fn degenerate_uv_triangle_is_skipped_and_background_remains() {
        let mut doc = DccDocument::new("d", "deg").expect("doc");
        {
            let mesh = doc.mesh_mut();
            let v0 = mesh
                .add_vertex(MeshVertex::new([0.0, 0.0, 0.0], [0.5, 0.5], None).unwrap())
                .unwrap();
            let v1 = mesh
                .add_vertex(MeshVertex::new([1.0, 0.0, 0.0], [0.5, 0.5], None).unwrap())
                .unwrap();
            let v2 = mesh
                .add_vertex(MeshVertex::new([0.0, 1.0, 0.0], [0.5, 0.5], None).unwrap())
                .unwrap();
            mesh.add_face(vec![v0, v1, v2]).unwrap();
        }
        let baked = bake_uv_atlas(
            &doc,
            &BakeOptions {
                size: BakeSize::new(8, 8).expect("size"),
                source: BakeSource::Constant([1.0, 0.0, 0.0, 1.0]),
                background: [0.0, 1.0, 0.0, 1.0],
                padding_px: 0,
                flip_v: false,
                uv_outside: UvOutside::Clamp,
            },
        )
        .expect("bake");
        assert_eq!(baked.skipped_degenerate, 1);
        assert_eq!(baked.covered_triangles, 0);
        assert_eq!(baked.filled_pixels, 0);
        assert_eq!(pixel(&baked.texture, 4, 4), [0, 255, 0, 255]);
    }

    #[test]
    fn overlap_is_deterministic_last_triangle_wins() {
        let mut doc = DccDocument::new("o", "overlap").expect("doc");
        {
            let mesh = doc.mesh_mut();
            // Same UV area, different materials; second should win.
            let a0 = mesh
                .add_vertex(MeshVertex::new([0.0, 0.0, 0.0], [0.0, 0.0], None).unwrap())
                .unwrap();
            let a1 = mesh
                .add_vertex(MeshVertex::new([1.0, 0.0, 0.0], [1.0, 0.0], None).unwrap())
                .unwrap();
            let a2 = mesh
                .add_vertex(MeshVertex::new([0.0, 1.0, 0.0], [0.0, 1.0], None).unwrap())
                .unwrap();
            let b0 = mesh
                .add_vertex(MeshVertex::new([0.0, 0.0, 0.1], [0.0, 0.0], None).unwrap())
                .unwrap();
            let b1 = mesh
                .add_vertex(MeshVertex::new([1.0, 0.0, 0.1], [1.0, 0.0], None).unwrap())
                .unwrap();
            let b2 = mesh
                .add_vertex(MeshVertex::new([0.0, 1.0, 0.1], [0.0, 1.0], None).unwrap())
                .unwrap();
            let fa = mesh.add_face(vec![a0, a1, a2]).unwrap();
            let fb = mesh.add_face(vec![b0, b1, b2]).unwrap();
            let _s1 = mesh
                .add_material_slot(crate::mesh_edit::MaterialSlot::new("m0", None).unwrap())
                .unwrap();
            let _s2 = mesh
                .add_material_slot(crate::mesh_edit::MaterialSlot::new("m1", None).unwrap())
                .unwrap();
            // slots: default 0, then 1, then 2
            // fa first (material 2 -> palette[0]=red), fb last (material 1 -> palette[1]=blue)
            mesh.assign_face_material(&[fa], 2).unwrap();
            mesh.assign_face_material(&[fb], 1).unwrap();
        }
        let opts = BakeOptions {
            size: BakeSize::new(16, 16).expect("size"),
            source: BakeSource::FacePalette {
                colors: vec![[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]],
            },
            background: [0.0, 1.0, 0.0, 1.0],
            padding_px: 0,
            flip_v: false,
            uv_outside: UvOutside::Clamp,
        };
        let a = bake_uv_atlas(&doc, &opts).expect("bake a");
        let b = bake_uv_atlas(&doc, &opts).expect("bake b");
        assert_eq!(a.texture.rgba8, b.texture.rgba8);
        // Overlapping area should be blue (last triangle in traversal order wins).
        assert_eq!(pixel(&a.texture, 2, 10), [0, 0, 255, 255]);
    }

    #[test]
    fn deterministic_bytes_and_png_roundtrip() {
        let doc = make_plane_doc();
        let opts = BakeOptions {
            size: BakeSize::new(32, 16).expect("size"),
            source: BakeSource::GradientV {
                top: [1.0, 1.0, 0.0, 1.0],
                bottom: [0.0, 1.0, 1.0, 1.0],
            },
            background: [0.0, 0.0, 0.0, 0.0],
            padding_px: 0,
            flip_v: false,
            uv_outside: UvOutside::Clamp,
        };
        let a = bake_uv_atlas(&doc, &opts).expect("a");
        let b = bake_uv_atlas(&doc, &opts).expect("b");
        assert_eq!(a.texture.rgba8, b.texture.rgba8);

        let (baked, png) = bake_uv_atlas_png(&doc, &opts).expect("png");
        let decoded = image::decode_png(&png).expect("decode");
        assert_eq!(decoded.width, baked.texture.width);
        assert_eq!(decoded.height, baked.texture.height);
        assert_eq!(decoded.rgba8, baked.texture.rgba8);

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("threetone_dcc_bake_{unique}"));
        fs::create_dir_all(&dir).expect("mkdir");
        let path: PathBuf = dir.join("atlas.png");
        let written = bake_uv_atlas_to_png(&doc, &opts, &path).expect("write");
        let bytes = fs::read(&path).expect("read");
        let decoded2 = image::decode_png(&bytes).expect("decode2");
        assert_eq!(decoded2.rgba8, written.texture.rgba8);
        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }

    #[test]
    fn padding_dilates_without_overwriting_covered_pixels() {
        let mut doc = DccDocument::new("p", "pad").expect("doc");
        {
            let mesh = doc.mesh_mut();
            // Small triangle in center UV area.
            let v0 = mesh
                .add_vertex(MeshVertex::new([0.0, 0.0, 0.0], [0.45, 0.45], None).unwrap())
                .unwrap();
            let v1 = mesh
                .add_vertex(MeshVertex::new([1.0, 0.0, 0.0], [0.55, 0.45], None).unwrap())
                .unwrap();
            let v2 = mesh
                .add_vertex(MeshVertex::new([0.5, 1.0, 0.0], [0.50, 0.55], None).unwrap())
                .unwrap();
            mesh.add_face(vec![v0, v1, v2]).unwrap();
        }
        let opts = BakeOptions {
            size: BakeSize::new(32, 32).expect("size"),
            source: BakeSource::Constant([1.0, 0.0, 0.0, 1.0]),
            background: [0.0, 0.0, 0.0, 0.0],
            padding_px: 2,
            flip_v: false,
            uv_outside: UvOutside::Clamp,
        };
        let baked = bake_uv_atlas(&doc, &opts).expect("bake");
        assert!(baked.filled_pixels > 0);
        assert!(baked.padded_pixels > 0);
        // A pixel far away should remain background.
        assert_eq!(pixel(&baked.texture, 0, 0), [0, 0, 0, 0]);
        // Center should be red.
        let center = pixel(&baked.texture, 16, 16);
        assert_eq!(center[0], 255);
        assert_eq!(center[3], 255);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        let doc = make_plane_doc();
        // Invalid size
        assert!(matches!(
            BakeSize::new(0, 10),
            Err(DccBakeError::InvalidSize { .. })
        ));
        assert!(matches!(
            BakeSize::new(5000, 1),
            Err(DccBakeError::InvalidSize { .. })
        ));

        // Bad padding
        let bad_pad = BakeOptions {
            size: BakeSize::new(16, 16).expect("size"),
            source: BakeSource::Constant([1.0, 0.0, 0.0, 1.0]),
            background: [0.0, 0.0, 0.0, 1.0],
            padding_px: 100,
            flip_v: false,
            uv_outside: UvOutside::Clamp,
        };
        assert!(matches!(
            bake_uv_atlas(&doc, &bad_pad),
            Err(DccBakeError::LimitExceeded { .. })
        ));

        // Non-finite color
        let bad_color = BakeOptions {
            size: BakeSize::new(8, 8).expect("size"),
            source: BakeSource::Constant([f32::NAN, 0.0, 0.0, 1.0]),
            background: [0.0, 0.0, 0.0, 1.0],
            padding_px: 0,
            flip_v: false,
            uv_outside: UvOutside::Clamp,
        };
        assert!(matches!(
            bake_uv_atlas(&doc, &bad_color),
            Err(DccBakeError::NonFinite { .. })
        ));

        // Invalid source
        let bad_source = BakeOptions {
            size: BakeSize::new(8, 8).expect("size"),
            source: BakeSource::FacePalette { colors: vec![] },
            background: [0.0, 0.0, 0.0, 1.0],
            padding_px: 0,
            flip_v: false,
            uv_outside: UvOutside::Clamp,
        };
        assert!(matches!(
            bake_uv_atlas(&doc, &bad_source),
            Err(DccBakeError::InvalidSource { .. })
        ));

        // Out-of-range UV with Error policy.
        let mut uv_doc = DccDocument::new("u", "uv").expect("doc");
        {
            let mesh = uv_doc.mesh_mut();
            let v0 = mesh
                .add_vertex(MeshVertex::new([0.0, 0.0, 0.0], [-0.1, 0.0], None).unwrap())
                .unwrap();
            let v1 = mesh
                .add_vertex(MeshVertex::new([1.0, 0.0, 0.0], [1.0, 0.0], None).unwrap())
                .unwrap();
            let v2 = mesh
                .add_vertex(MeshVertex::new([0.0, 1.0, 0.0], [0.0, 1.0], None).unwrap())
                .unwrap();
            mesh.add_face(vec![v0, v1, v2]).unwrap();
        }
        let err_uv = BakeOptions {
            size: BakeSize::new(8, 8).expect("size"),
            source: BakeSource::Constant([1.0, 0.0, 0.0, 1.0]),
            background: [0.0, 0.0, 0.0, 1.0],
            padding_px: 0,
            flip_v: false,
            uv_outside: UvOutside::Error,
        };
        assert!(matches!(
            bake_uv_atlas(&uv_doc, &err_uv),
            Err(DccBakeError::InvalidUv { .. })
        ));

        // NaN/Inf background color is rejected.
        let bad_bg = BakeOptions {
            size: BakeSize::new(8, 8).expect("size"),
            source: BakeSource::Constant([1.0, 0.0, 0.0, 1.0]),
            background: [0.0, f32::INFINITY, 0.0, 1.0],
            padding_px: 0,
            flip_v: false,
            uv_outside: UvOutside::Clamp,
        };
        assert!(matches!(
            bake_uv_atlas(&doc, &bad_bg),
            Err(DccBakeError::NonFinite { .. })
        ));
    }

    #[test]
    fn empty_mesh_produces_background_texture() {
        let doc = DccDocument::new("e", "empty").expect("doc");
        let baked = bake_uv_atlas(
            &doc,
            &BakeOptions {
                size: BakeSize::new(4, 4).expect("size"),
                source: BakeSource::Constant([1.0, 0.0, 0.0, 1.0]),
                background: [0.0, 0.0, 1.0, 1.0],
                padding_px: 0,
                flip_v: false,
                uv_outside: UvOutside::Clamp,
            },
        )
        .expect("empty bake");
        assert_eq!(baked.covered_triangles, 0);
        assert_eq!(baked.filled_pixels, 0);
        assert_eq!(pixel(&baked.texture, 0, 0), [0, 0, 255, 255]);
        assert_eq!(pixel(&baked.texture, 3, 3), [0, 0, 255, 255]);
    }

    #[test]
    fn flip_v_changes_vertical_orientation() {
        let mut doc = DccDocument::new("f", "flip").expect("doc");
        {
            let mesh = doc.mesh_mut();
            // Triangle covering bottom UV band only (v near 1 in UV space).
            let v0 = mesh
                .add_vertex(MeshVertex::new([0.0, 0.0, 0.0], [0.0, 0.8], None).unwrap())
                .unwrap();
            let v1 = mesh
                .add_vertex(MeshVertex::new([1.0, 0.0, 0.0], [1.0, 0.8], None).unwrap())
                .unwrap();
            let v2 = mesh
                .add_vertex(MeshVertex::new([0.5, 1.0, 0.0], [0.5, 1.0], None).unwrap())
                .unwrap();
            mesh.add_face(vec![v0, v1, v2]).unwrap();
        }
        let base = BakeOptions {
            size: BakeSize::new(16, 16).expect("size"),
            source: BakeSource::Constant([1.0, 0.0, 0.0, 1.0]),
            background: [0.0, 0.0, 0.0, 1.0],
            padding_px: 0,
            flip_v: false,
            uv_outside: UvOutside::Clamp,
        };
        let no_flip = bake_uv_atlas(&doc, &base).expect("no flip");
        let mut flip_opts = base.clone();
        flip_opts.flip_v = true;
        let flipped = bake_uv_atlas(&doc, &flip_opts).expect("flip");
        // The images should differ vertically.
        assert_ne!(no_flip.texture.rgba8, flipped.texture.rgba8);
    }
}
