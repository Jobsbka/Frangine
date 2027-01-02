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
use crate::ogon::{
    OgonDocument, OgonError, OgonGraph, OgonLimits, OgonMetadata, OgonNode, OgonParseOptions,
    OgonValue, OGON_VERSION,
};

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

// ---------------------------------------------------------------------------
// Texture paint core (T-338f)
// ---------------------------------------------------------------------------

/// Maximum paint canvas width or height in pixels (same limit as bake).
pub const MAX_PAINT_DIMENSION: u32 = MAX_BAKE_DIMENSION;
/// Maximum total paint canvas pixel count (width * height).
pub const MAX_PAINT_PIXELS: usize = MAX_BAKE_PIXELS;
/// Maximum brush radius in pixels.
pub const MAX_PAINT_RADIUS: f32 = 4096.0;
/// Maximum number of points in a single [`PaintStroke`].
pub const MAX_STROKE_POINTS: usize = 65_536;
/// Maximum number of generated dabs in a single [`apply_stroke`] call.
pub const MAX_STROKE_DABS: usize = 1_000_000;
/// Minimum stroke dab spacing in pixels (bounds the dab count).
pub const MIN_STROKE_SPACING: f32 = 0.25;
/// Maximum stroke dab spacing in pixels.
pub const MAX_STROKE_SPACING: f32 = 4096.0;
/// Maximum number of snapshots kept by a single [`PaintHistory`].
pub const MAX_HISTORY_SNAPSHOTS: usize = 128;
/// Maximum total snapshot payload memory kept by a single [`PaintHistory`].
pub const MAX_HISTORY_BYTES: usize = 256 * 1024 * 1024;
/// Maximum byte length of an OGON paint layer text payload.
pub const MAX_PAINT_OGON_BYTES: usize = 8 * 1024 * 1024;
/// Maximum raw little-endian `f32` pixel payload (width * height * 16 bytes)
/// accepted by the OGON paint layer codec.
pub const MAX_PAINT_OGON_PIXEL_BYTES: usize = 4 * 1024 * 1024;
/// Maximum UTF-8 byte length of a paint layer name.
pub const MAX_PAINT_LAYER_NAME_BYTES: usize = 256;
/// Default snapshot count for [`PaintHistory::default`].
pub const DEFAULT_HISTORY_SNAPSHOTS: usize = 16;
/// Default snapshot memory budget for [`PaintHistory::default`].
pub const DEFAULT_HISTORY_BYTES: usize = 64 * 1024 * 1024;
/// OGON metadata `format` value for [`PaintLayer`] documents.
pub const PAINT_LAYER_OGON_FORMAT: &str = "3tone.ga.dcc.paint_layer";
/// OGON metadata `schema` value for [`PaintLayer`] documents.
pub const PAINT_LAYER_OGON_SCHEMA: &str = "1";

const PAINT_LAYER_NODE_TYPE: &str = "PaintLayer";
const PAINT_LAYER_NODE_ID: &str = "layer";
const PAINT_LAYER_ENCODING: &str = "rgba32f-le";
const PAINT_LAYER_ATTR_KEYS: [&str; 7] = [
    "encoding", "height", "name", "opacity", "pixels", "visible", "width",
];
const STROKE_ENDPOINT_EPSILON: f64 = 1e-4;

/// Errors produced by the texture paint core.
#[derive(Debug)]
pub enum DccPaintError {
    /// Canvas dimensions are invalid or exceed limits.
    InvalidSize {
        /// Requested width.
        width: u32,
        /// Requested height.
        height: u32,
        /// Human-readable reason.
        reason: String,
    },
    /// Canvas contents are invalid (wrong length, out-of-range value, corrupt state).
    InvalidCanvas {
        /// Human-readable reason.
        reason: String,
    },
    /// Brush color/value is outside the accepted range.
    InvalidColor {
        /// Value name.
        name: String,
        /// Human-readable reason.
        reason: String,
    },
    /// Brush configuration is invalid.
    InvalidBrush {
        /// Human-readable reason.
        reason: String,
    },
    /// Stroke configuration is invalid.
    InvalidStroke {
        /// Human-readable reason.
        reason: String,
    },
    /// Paint layer metadata is invalid.
    InvalidLayer {
        /// Human-readable reason.
        reason: String,
    },
    /// History configuration is invalid.
    InvalidHistory {
        /// Human-readable reason.
        reason: String,
    },
    /// OGON source is structurally or semantically invalid.
    InvalidOgon {
        /// Human-readable reason.
        reason: String,
    },
    /// A value was non-finite (NaN/Inf).
    NonFinite {
        /// Value name.
        name: String,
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
    /// OGON parse/serialization failed.
    Ogon(OgonError),
    /// Image encoding failed.
    Image(ImageError),
    /// Filesystem I/O failed.
    Io(std::io::Error),
}

impl fmt::Display for DccPaintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSize {
                width,
                height,
                reason,
            } => write!(f, "invalid paint canvas size {width}x{height}: {reason}"),
            Self::InvalidCanvas { reason } => write!(f, "invalid paint canvas: {reason}"),
            Self::InvalidColor { name, reason } => {
                write!(f, "invalid paint color {name}: {reason}")
            }
            Self::InvalidBrush { reason } => write!(f, "invalid paint brush: {reason}"),
            Self::InvalidStroke { reason } => write!(f, "invalid paint stroke: {reason}"),
            Self::InvalidLayer { reason } => write!(f, "invalid paint layer: {reason}"),
            Self::InvalidHistory { reason } => write!(f, "invalid paint history: {reason}"),
            Self::InvalidOgon { reason } => write!(f, "invalid paint layer OGON: {reason}"),
            Self::NonFinite { name } => write!(f, "non-finite value: {name}"),
            Self::LimitExceeded { name, value, limit } => {
                write!(f, "limit exceeded for {name}: {value} > {limit}")
            }
            Self::Ogon(err) => write!(f, "OGON error: {err}"),
            Self::Image(err) => write!(f, "image error: {err}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl Error for DccPaintError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Ogon(err) => Some(err),
            Self::Image(err) => Some(err),
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<ImageError> for DccPaintError {
    fn from(value: ImageError) -> Self {
        Self::Image(value)
    }
}

impl From<OgonError> for DccPaintError {
    fn from(value: OgonError) -> Self {
        Self::Ogon(value)
    }
}

impl From<std::io::Error> for DccPaintError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

fn validate_paint_size(width: u32, height: u32) -> Result<usize, DccPaintError> {
    if width == 0 || height == 0 {
        return Err(DccPaintError::InvalidSize {
            width,
            height,
            reason: "width and height must be >= 1".to_owned(),
        });
    }
    if width > MAX_PAINT_DIMENSION || height > MAX_PAINT_DIMENSION {
        return Err(DccPaintError::InvalidSize {
            width,
            height,
            reason: format!("dimension exceeds MAX_PAINT_DIMENSION ({MAX_PAINT_DIMENSION})"),
        });
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| DccPaintError::LimitExceeded {
            name: "paint.pixels".to_owned(),
            value: u64::from(width).saturating_mul(u64::from(height)),
            limit: MAX_PAINT_PIXELS as u64,
        })?;
    if pixels > MAX_PAINT_PIXELS {
        return Err(DccPaintError::LimitExceeded {
            name: "paint.pixels".to_owned(),
            value: pixels as u64,
            limit: MAX_PAINT_PIXELS as u64,
        });
    }
    Ok(pixels)
}

fn validate_linear_color(color: [f32; 4], name: &str) -> Result<(), DccPaintError> {
    for (index, component) in color.iter().copied().enumerate() {
        if !component.is_finite() {
            return Err(DccPaintError::NonFinite {
                name: format!("{name}[{index}]"),
            });
        }
        if !(0.0..=1.0).contains(&component) {
            return Err(DccPaintError::InvalidColor {
                name: format!("{name}[{index}]"),
                reason: format!("must be in 0.0..=1.0, got {component}"),
            });
        }
    }
    Ok(())
}

fn validate_unit_value(
    value: f32,
    name: &str,
    ctor: fn(String) -> DccPaintError,
) -> Result<(), DccPaintError> {
    if !value.is_finite() {
        return Err(DccPaintError::NonFinite {
            name: name.to_owned(),
        });
    }
    if !(0.0..=1.0).contains(&value) {
        return Err(ctor(format!("{name} must be in 0.0..=1.0, got {value}")));
    }
    Ok(())
}

fn srgb_byte_to_linear(byte: u8) -> f32 {
    let c = f64::from(byte) / 255.0;
    let linear = if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    };
    linear as f32
}

fn linear_to_srgb_byte(value: f32) -> u8 {
    let c = f64::from(value).clamp(0.0, 1.0);
    let srgb = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (srgb * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Linear RGBA float canvas for texture painting.
///
/// Pixel channels are stored in linear `[0.0, 1.0]` (straight alpha, not
/// premultiplied). All operations validate the canvas before mutating it, so
/// an error never leaves partial changes. Row-major layout: `y * width + x`.
#[derive(Clone, Debug, PartialEq)]
pub struct PaintCanvas {
    /// Canvas width in pixels (`1..=MAX_PAINT_DIMENSION`).
    pub width: u32,
    /// Canvas height in pixels (`1..=MAX_PAINT_DIMENSION`).
    pub height: u32,
    /// Row-major linear RGBA pixels (`width * height` entries, finite `0..=1`).
    pub pixels: Vec<[f32; 4]>,
}

impl PaintCanvas {
    /// Creates a validated canvas from row-major linear RGBA pixels.
    pub fn new(width: u32, height: u32, pixels: Vec<[f32; 4]>) -> Result<Self, DccPaintError> {
        let expected = validate_paint_size(width, height)?;
        if pixels.len() != expected {
            return Err(DccPaintError::InvalidCanvas {
                reason: format!(
                    "pixel count mismatch: expected {expected} for {width}x{height}, got {}",
                    pixels.len()
                ),
            });
        }
        for (index, pixel) in pixels.iter().enumerate() {
            validate_canvas_pixel(index, *pixel)?;
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Creates a validated canvas filled with one linear RGBA color.
    pub fn new_filled(width: u32, height: u32, color: [f32; 4]) -> Result<Self, DccPaintError> {
        let count = validate_paint_size(width, height)?;
        validate_linear_color(color, "canvas.fill")?;
        Ok(Self {
            width,
            height,
            pixels: vec![color; count],
        })
    }

    /// Converts an RGBA8 sRGB [`TextureAsset`] into a linear float canvas.
    ///
    /// RGB channels are decoded from sRGB to linear; alpha stays linear
    /// (`alpha_byte / 255.0`).
    pub fn from_texture(texture: &TextureAsset) -> Result<Self, DccPaintError> {
        let count = validate_paint_size(texture.width, texture.height)?;
        let expected_bytes = count
            .checked_mul(4)
            .ok_or_else(|| DccPaintError::LimitExceeded {
                name: "paint.texture_bytes".to_owned(),
                value: u64::MAX,
                limit: MAX_PAINT_PIXELS.saturating_mul(4) as u64,
            })?;
        if texture.rgba8.len() != expected_bytes {
            return Err(DccPaintError::InvalidCanvas {
                reason: format!(
                    "texture byte length mismatch: expected {expected_bytes}, got {}",
                    texture.rgba8.len()
                ),
            });
        }
        let mut pixels = Vec::with_capacity(count);
        for px in texture.rgba8.chunks_exact(4) {
            pixels.push([
                srgb_byte_to_linear(px[0]),
                srgb_byte_to_linear(px[1]),
                srgb_byte_to_linear(px[2]),
                f32::from(px[3]) / 255.0,
            ]);
        }
        Self::new(texture.width, texture.height, pixels)
    }

    /// Converts the canvas into an RGBA8 sRGB [`TextureAsset`].
    ///
    /// Linear RGB channels are encoded to sRGB with rounding; alpha is
    /// linear and converted as `round(alpha * 255)`.
    pub fn to_texture(&self) -> Result<TextureAsset, DccPaintError> {
        self.validate()?;
        let mut rgba8 = Vec::with_capacity(self.pixels.len().saturating_mul(4));
        for pixel in &self.pixels {
            rgba8.push(linear_to_srgb_byte(pixel[0]));
            rgba8.push(linear_to_srgb_byte(pixel[1]));
            rgba8.push(linear_to_srgb_byte(pixel[2]));
            rgba8.push((pixel[3] * 255.0).round().clamp(0.0, 255.0) as u8);
        }
        TextureAsset::new(self.width, self.height, rgba8).map_err(|err| {
            DccPaintError::InvalidCanvas {
                reason: format!("texture asset rejected paint canvas: {err}"),
            }
        })
    }

    /// Validates dimensions, pixel count and every stored channel.
    pub fn validate(&self) -> Result<(), DccPaintError> {
        let expected = validate_paint_size(self.width, self.height)?;
        if self.pixels.len() != expected {
            return Err(DccPaintError::InvalidCanvas {
                reason: format!(
                    "pixel count mismatch: expected {expected} for {}x{}, got {}",
                    self.width,
                    self.height,
                    self.pixels.len()
                ),
            });
        }
        for (index, pixel) in self.pixels.iter().enumerate() {
            validate_canvas_pixel(index, *pixel)?;
        }
        Ok(())
    }

    /// Fills the whole canvas with a validated linear RGBA color.
    pub fn clear(&mut self, color: [f32; 4]) -> Result<(), DccPaintError> {
        self.validate()?;
        validate_linear_color(color, "canvas.clear")?;
        for pixel in &mut self.pixels {
            *pixel = color;
        }
        Ok(())
    }

    /// Encodes the canvas as an sRGB PNG byte stream using [`image::encode_png`].
    pub fn export_png(&self) -> Result<Vec<u8>, DccPaintError> {
        let texture = self.to_texture()?;
        image::encode_png(&texture).map_err(DccPaintError::from)
    }

    /// Atomically writes the canvas as an sRGB PNG file.
    ///
    /// The PNG is fully encoded and written to a unique temporary file in the
    /// destination directory, then renamed over `path`. On failure the
    /// temporary file is removed and any existing destination is left intact.
    pub fn save_png(&self, path: impl AsRef<std::path::Path>) -> Result<(), DccPaintError> {
        let bytes = self.export_png()?;
        write_png_atomic(path.as_ref(), &bytes)
    }
}

fn validate_canvas_pixel(index: usize, pixel: [f32; 4]) -> Result<(), DccPaintError> {
    for (channel, component) in pixel.iter().copied().enumerate() {
        if !component.is_finite() {
            return Err(DccPaintError::NonFinite {
                name: format!("canvas.pixels[{index}][{channel}]"),
            });
        }
        if !(0.0..=1.0).contains(&component) {
            return Err(DccPaintError::InvalidCanvas {
                reason: format!(
                    "canvas pixel {index} channel {channel} must be in 0.0..=1.0, got {component}"
                ),
            });
        }
    }
    Ok(())
}

static PAINT_TEMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn write_png_atomic(path: &std::path::Path, bytes: &[u8]) -> Result<(), DccPaintError> {
    use std::io::Write;
    use std::sync::atomic::Ordering;

    let file_name = path.file_name().ok_or_else(|| {
        DccPaintError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "destination path has no file name",
        ))
    })?;
    let parent = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let mut last_error: Option<std::io::Error> = None;
    let mut created: Option<(std::path::PathBuf, std::fs::File)> = None;
    for _ in 0..16 {
        let unique = PAINT_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut temp_name = std::ffi::OsString::from(".");
        temp_name.push(file_name);
        temp_name.push(format!(".tmp-{}-{unique}", std::process::id()));
        let temp_path = parent.join(temp_name);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
        {
            Ok(file) => {
                created = Some((temp_path, file));
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                last_error = Some(err);
            }
            Err(err) => return Err(DccPaintError::Io(err)),
        }
    }
    let Some((temp_path, mut file)) = created else {
        return Err(DccPaintError::Io(last_error.unwrap_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "could not create unique temporary PNG file",
            )
        })));
    };
    let write_result = file.write_all(bytes).and_then(|()| file.flush());
    drop(file);
    if let Err(err) = write_result {
        let _ = std::fs::remove_file(&temp_path);
        return Err(DccPaintError::Io(err));
    }
    if let Err(err) = std::fs::rename(&temp_path, path) {
        let _ = std::fs::remove_file(&temp_path);
        return Err(DccPaintError::Io(err));
    }
    Ok(())
}

/// Brush profile kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaintBrushKind {
    /// Radial smoothstep falloff controlled by [`PaintBrush::hardness`]:
    /// full strength inside `hardness * radius`, smoothly falling to zero at
    /// `radius`.
    SoftRound,
    /// Crisp round stamp: full strength for pixel centers inside `radius`,
    /// zero outside. `hardness` is validated but the profile is always hard
    /// (equivalent to `SoftRound` with hardness 1.0).
    HardRound,
}

/// Single brush dab description.
///
/// `center` is in pixel coordinates (pixel `(x, y)` has center
/// `(x + 0.5, y + 0.5)`, origin at top-left). Out-of-canvas centers are
/// allowed and clipped. All color components are linear RGBA in `0..=1`.
#[derive(Clone, Debug, PartialEq)]
pub struct PaintBrush {
    /// Falloff profile kind.
    pub kind: PaintBrushKind,
    /// Dab center in pixel coordinates.
    pub center: [f32; 2],
    /// Radius in pixels (`> 0`, `<= MAX_PAINT_RADIUS`).
    pub radius: f32,
    /// Hardness in `0..=1` (soft plateau fraction).
    pub hardness: f32,
    /// Brush opacity in `0..=1`.
    pub opacity: f32,
    /// Linear RGBA color in `0..=1`.
    pub color: [f32; 4],
}

impl PaintBrush {
    /// Creates a validated brush.
    pub fn new(
        kind: PaintBrushKind,
        center: [f32; 2],
        radius: f32,
        hardness: f32,
        opacity: f32,
        color: [f32; 4],
    ) -> Result<Self, DccPaintError> {
        let brush = Self {
            kind,
            center,
            radius,
            hardness,
            opacity,
            color,
        };
        brush.validate()?;
        Ok(brush)
    }

    /// Validates center, radius, hardness, opacity and color.
    pub fn validate(&self) -> Result<(), DccPaintError> {
        for (index, coordinate) in self.center.iter().copied().enumerate() {
            if !coordinate.is_finite() {
                return Err(DccPaintError::NonFinite {
                    name: format!("brush.center[{index}]"),
                });
            }
        }
        if !self.radius.is_finite() {
            return Err(DccPaintError::NonFinite {
                name: "brush.radius".to_owned(),
            });
        }
        if self.radius <= 0.0 {
            return Err(DccPaintError::InvalidBrush {
                reason: format!("brush.radius must be > 0, got {}", self.radius),
            });
        }
        if self.radius > MAX_PAINT_RADIUS {
            return Err(DccPaintError::LimitExceeded {
                name: "brush.radius".to_owned(),
                value: self.radius.ceil().max(0.0) as u64,
                limit: MAX_PAINT_RADIUS as u64,
            });
        }
        validate_unit_value(self.hardness, "brush.hardness", |reason| {
            DccPaintError::InvalidBrush { reason }
        })?;
        validate_unit_value(self.opacity, "brush.opacity", |reason| {
            DccPaintError::InvalidBrush { reason }
        })?;
        validate_linear_color(self.color, "brush.color")
    }
}

/// Multi-point stroke with distance-based dab interpolation.
///
/// `points` are pixel coordinates; the polyline is walked at `spacing` pixel
/// intervals with an endpoint dab. `brush` supplies the profile/color and its
/// `center` is overridden for every generated dab.
#[derive(Clone, Debug, PartialEq)]
pub struct PaintStroke {
    /// Brush template (center is ignored during stroke stamping).
    pub brush: PaintBrush,
    /// Polyline points in pixel coordinates.
    pub points: Vec<[f32; 2]>,
    /// Distance between dab centers along the path in pixels
    /// (`MIN_STROKE_SPACING..=MAX_STROKE_SPACING`).
    pub spacing: f32,
}

impl PaintStroke {
    /// Creates a validated stroke.
    pub fn new(
        brush: PaintBrush,
        points: Vec<[f32; 2]>,
        spacing: f32,
    ) -> Result<Self, DccPaintError> {
        let stroke = Self {
            brush,
            points,
            spacing,
        };
        stroke.validate()?;
        Ok(stroke)
    }

    /// Validates brush, point count/coordinates and spacing.
    pub fn validate(&self) -> Result<(), DccPaintError> {
        self.brush.validate()?;
        if self.points.is_empty() {
            return Err(DccPaintError::InvalidStroke {
                reason: "stroke must contain at least one point".to_owned(),
            });
        }
        if self.points.len() > MAX_STROKE_POINTS {
            return Err(DccPaintError::LimitExceeded {
                name: "stroke.points".to_owned(),
                value: self.points.len() as u64,
                limit: MAX_STROKE_POINTS as u64,
            });
        }
        for (index, point) in self.points.iter().enumerate() {
            for (axis, coordinate) in point.iter().copied().enumerate() {
                if !coordinate.is_finite() {
                    return Err(DccPaintError::NonFinite {
                        name: format!("stroke.points[{index}][{axis}]"),
                    });
                }
            }
        }
        if !self.spacing.is_finite() {
            return Err(DccPaintError::NonFinite {
                name: "stroke.spacing".to_owned(),
            });
        }
        if !(MIN_STROKE_SPACING..=MAX_STROKE_SPACING).contains(&self.spacing) {
            return Err(DccPaintError::InvalidStroke {
                reason: format!(
                    "stroke.spacing must be in {MIN_STROKE_SPACING}..={MAX_STROKE_SPACING}, got {}",
                    self.spacing
                ),
            });
        }
        Ok(())
    }
}

/// Summary of applied paint operations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PaintReport {
    /// Number of dabs stamped (1 for [`dab`], generated count for a stroke).
    pub dabs: usize,
    /// Total pixel updates applied with positive source alpha.
    pub pixels_touched: usize,
}

fn brush_falloff(kind: PaintBrushKind, t: f32, hardness: f32) -> f32 {
    if t >= 1.0 {
        return 0.0;
    }
    if kind == PaintBrushKind::HardRound {
        return 1.0;
    }
    let h = hardness;
    if t <= h {
        return 1.0;
    }
    let span = 1.0 - h;
    if span <= 0.0 {
        return 1.0;
    }
    let u = ((t - h) / span).clamp(0.0, 1.0);
    let smooth = u * u * (3.0 - 2.0 * u);
    (1.0 - smooth).clamp(0.0, 1.0)
}

fn blend_source_over(dst: [f32; 4], src_rgb: [f32; 3], src_a: f32) -> [f32; 4] {
    let src_a = src_a.clamp(0.0, 1.0);
    let dst_a = dst[3].clamp(0.0, 1.0);
    let inv = 1.0 - src_a;
    let out_a = (src_a + dst_a * inv).clamp(0.0, 1.0);
    if out_a <= 0.0 {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let mut out = [0.0_f32; 4];
    for channel in 0..3 {
        let value = (src_rgb[channel] * src_a + dst[channel] * dst_a * inv) / out_a;
        out[channel] = value.clamp(0.0, 1.0);
    }
    out[3] = out_a;
    out
}

fn stamp_dab_validated(canvas: &mut PaintCanvas, brush: &PaintBrush) -> usize {
    let width = canvas.width;
    let height = canvas.height;
    let bx = f64::from(brush.center[0]);
    let by = f64::from(brush.center[1]);
    let radius = f64::from(brush.radius);
    let min_x_f = bx - radius - 0.5;
    let max_x_f = bx + radius - 0.5;
    let min_y_f = by - radius - 0.5;
    let max_y_f = by + radius - 0.5;
    let max_x_pixel = f64::from(width.saturating_sub(1));
    let max_y_pixel = f64::from(height.saturating_sub(1));
    if max_x_f < 0.0 || max_y_f < 0.0 || min_x_f > max_x_pixel || min_y_f > max_y_pixel {
        return 0;
    }
    let min_x = min_x_f.max(0.0).floor().min(max_x_pixel) as u32;
    let max_x = max_x_f.min(max_x_pixel).ceil().max(0.0) as u32;
    let min_y = min_y_f.max(0.0).floor().min(max_y_pixel) as u32;
    let max_y = max_y_f.min(max_y_pixel).ceil().max(0.0) as u32;
    if min_x > max_x || min_y > max_y {
        return 0;
    }
    let radius_sq = brush.radius * brush.radius;
    let opacity = brush.opacity;
    let color_alpha = brush.color[3];
    let src_rgb = [brush.color[0], brush.color[1], brush.color[2]];
    let mut touched = 0_usize;
    for y in min_y..=max_y {
        let cy = (y as f32) + 0.5;
        for x in min_x..=max_x {
            let cx = (x as f32) + 0.5;
            let dx = cx - brush.center[0];
            let dy = cy - brush.center[1];
            let dist_sq = dx * dx + dy * dy;
            if dist_sq >= radius_sq {
                continue;
            }
            let t = dist_sq.sqrt() / brush.radius;
            let falloff = brush_falloff(brush.kind, t, brush.hardness);
            let src_a = (falloff * opacity * color_alpha).clamp(0.0, 1.0);
            if src_a <= 0.0 {
                continue;
            }
            let index = (y as usize) * (width as usize) + (x as usize);
            let Some(dst) = canvas.pixels.get(index).copied() else {
                continue;
            };
            canvas.pixels[index] = blend_source_over(dst, src_rgb, src_a);
            touched = touched.saturating_add(1);
        }
    }
    touched
}

/// Stamps a single brush dab onto `canvas` (source-over compositing).
///
/// Validates the canvas and brush completely before mutating; validation
/// errors leave the canvas untouched. Deterministic and bit-for-bit repeatable
/// for identical inputs.
pub fn dab(canvas: &mut PaintCanvas, brush: &PaintBrush) -> Result<PaintReport, DccPaintError> {
    canvas.validate()?;
    brush.validate()?;
    let touched = stamp_dab_validated(canvas, brush);
    Ok(PaintReport {
        dabs: 1,
        pixels_touched: touched,
    })
}

fn push_stroke_center(centers: &mut Vec<[f32; 2]>, center: [f32; 2]) -> Result<(), DccPaintError> {
    if !center[0].is_finite() || !center[1].is_finite() {
        return Err(DccPaintError::NonFinite {
            name: "stroke.dab.center".to_owned(),
        });
    }
    if centers.len() >= MAX_STROKE_DABS {
        return Err(DccPaintError::LimitExceeded {
            name: "stroke.dabs".to_owned(),
            value: (centers.len().saturating_add(1)) as u64,
            limit: MAX_STROKE_DABS as u64,
        });
    }
    centers.push(center);
    Ok(())
}

fn stroke_dab_centers(stroke: &PaintStroke) -> Result<Vec<[f32; 2]>, DccPaintError> {
    let mut centers = Vec::new();
    let points = &stroke.points;
    push_stroke_center(&mut centers, points[0])?;
    if points.len() == 1 {
        return Ok(centers);
    }
    let spacing = f64::from(stroke.spacing);
    let mut need = spacing;
    let mut last_emitted = points[0];
    for pair in points.windows(2) {
        let a = pair[0];
        let b = pair[1];
        let dx = f64::from(b[0]) - f64::from(a[0]);
        let dy = f64::from(b[1]) - f64::from(a[1]);
        let len = (dx * dx + dy * dy).sqrt();
        if !len.is_finite() || len <= 0.0 {
            continue;
        }
        let mut offset = 0.0_f64;
        loop {
            let remaining = len - offset;
            if need > remaining + 1e-9 {
                need -= remaining;
                if need < 0.0 {
                    need = spacing;
                }
                break;
            }
            offset += need;
            let u = (offset / len).clamp(0.0, 1.0);
            let center = [
                (f64::from(a[0]) + dx * u) as f32,
                (f64::from(a[1]) + dy * u) as f32,
            ];
            push_stroke_center(&mut centers, center)?;
            last_emitted = center;
            need = spacing;
            if offset >= len - 1e-9 {
                break;
            }
        }
    }
    let last = points[points.len().saturating_sub(1)];
    let tail_dx = f64::from(last[0]) - f64::from(last_emitted[0]);
    let tail_dy = f64::from(last[1]) - f64::from(last_emitted[1]);
    let tail = (tail_dx * tail_dx + tail_dy * tail_dy).sqrt();
    if tail > STROKE_ENDPOINT_EPSILON {
        push_stroke_center(&mut centers, last)?;
    }
    Ok(centers)
}

/// Applies a multi-point stroke to `canvas`.
///
/// The stroke is fully validated and all dab centers are generated before any
/// pixel is mutated, so validation/limit errors leave the canvas untouched.
/// Identical inputs produce bit-for-bit identical output.
pub fn apply_stroke(
    canvas: &mut PaintCanvas,
    stroke: &PaintStroke,
) -> Result<PaintReport, DccPaintError> {
    stroke.validate()?;
    canvas.validate()?;
    let centers = stroke_dab_centers(stroke)?;
    let mut template = stroke.brush.clone();
    let mut total_touched = 0_usize;
    for center in &centers {
        template.center = *center;
        total_touched = total_touched.saturating_add(stamp_dab_validated(canvas, &template));
    }
    Ok(PaintReport {
        dabs: centers.len(),
        pixels_touched: total_touched,
    })
}

/// Immutable snapshot of a [`PaintCanvas`] used by [`PaintHistory`].
#[derive(Clone, Debug, PartialEq)]
pub struct PaintSnapshot {
    width: u32,
    height: u32,
    pixels: Vec<[f32; 4]>,
}

impl PaintSnapshot {
    /// Captures a validated copy of `canvas`.
    pub fn from_canvas(canvas: &PaintCanvas) -> Result<Self, DccPaintError> {
        canvas.validate()?;
        Ok(Self {
            width: canvas.width,
            height: canvas.height,
            pixels: canvas.pixels.clone(),
        })
    }

    /// Snapshot width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Snapshot height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Row-major linear RGBA pixels.
    #[must_use]
    pub fn pixels(&self) -> &[[f32; 4]] {
        &self.pixels
    }

    /// Number of pixels in the snapshot.
    #[must_use]
    pub fn pixel_count(&self) -> usize {
        self.pixels.len()
    }

    /// Approximate payload size in bytes (`pixels * 16`).
    #[must_use]
    pub fn bytes_len(&self) -> usize {
        self.pixels.len().saturating_mul(16)
    }

    /// Overwrites `canvas` with the snapshot state.
    pub fn restore_to(&self, canvas: &mut PaintCanvas) -> Result<(), DccPaintError> {
        validate_paint_size(self.width, self.height)?;
        let expected = (self.width as usize).saturating_mul(self.height as usize);
        if self.pixels.len() != expected {
            return Err(DccPaintError::InvalidCanvas {
                reason: "snapshot pixel count mismatch".to_owned(),
            });
        }
        canvas.width = self.width;
        canvas.height = self.height;
        canvas.pixels.clone_from(&self.pixels);
        Ok(())
    }
}

/// Bounded undo/redo history of canvas snapshots.
///
/// `record`/`push` store the current state before an edit and clear the redo
/// stack. `undo` saves the current canvas into redo and restores the newest
/// undo snapshot; `redo` is symmetric. Both snapshot depth and payload bytes
/// are bounded; when limits are exceeded the oldest snapshots are evicted
/// deterministically (oldest undo entries first, then oldest redo entries).
#[derive(Debug)]
pub struct PaintHistory {
    undo: std::collections::VecDeque<PaintSnapshot>,
    redo: std::collections::VecDeque<PaintSnapshot>,
    max_snapshots: usize,
    max_bytes: usize,
    bytes: usize,
}

impl Default for PaintHistory {
    fn default() -> Self {
        Self::new(DEFAULT_HISTORY_SNAPSHOTS, DEFAULT_HISTORY_BYTES).unwrap_or_else(|_| Self {
            undo: std::collections::VecDeque::new(),
            redo: std::collections::VecDeque::new(),
            max_snapshots: DEFAULT_HISTORY_SNAPSHOTS,
            max_bytes: DEFAULT_HISTORY_BYTES,
            bytes: 0,
        })
    }
}

impl PaintHistory {
    /// Creates a history with explicit depth and memory byte limits.
    pub fn new(max_snapshots: usize, max_bytes: usize) -> Result<Self, DccPaintError> {
        if max_snapshots == 0 {
            return Err(DccPaintError::InvalidHistory {
                reason: "max_snapshots must be >= 1".to_owned(),
            });
        }
        if max_snapshots > MAX_HISTORY_SNAPSHOTS {
            return Err(DccPaintError::LimitExceeded {
                name: "history.max_snapshots".to_owned(),
                value: max_snapshots as u64,
                limit: MAX_HISTORY_SNAPSHOTS as u64,
            });
        }
        if max_bytes == 0 {
            return Err(DccPaintError::InvalidHistory {
                reason: "max_bytes must be >= 1".to_owned(),
            });
        }
        if max_bytes > MAX_HISTORY_BYTES {
            return Err(DccPaintError::LimitExceeded {
                name: "history.max_bytes".to_owned(),
                value: max_bytes as u64,
                limit: MAX_HISTORY_BYTES as u64,
            });
        }
        Ok(Self {
            undo: std::collections::VecDeque::new(),
            redo: std::collections::VecDeque::new(),
            max_snapshots,
            max_bytes,
            bytes: 0,
        })
    }

    /// Captures and pushes the current canvas state as an undo point.
    pub fn record(&mut self, canvas: &PaintCanvas) -> Result<(), DccPaintError> {
        let snapshot = PaintSnapshot::from_canvas(canvas)?;
        self.push(snapshot)
    }

    /// Pushes a snapshot as a new undo point, clearing redo.
    pub fn push(&mut self, snapshot: PaintSnapshot) -> Result<(), DccPaintError> {
        let snapshot_bytes = snapshot.bytes_len();
        if snapshot_bytes > self.max_bytes {
            return Err(DccPaintError::LimitExceeded {
                name: "history.snapshot_bytes".to_owned(),
                value: snapshot_bytes as u64,
                limit: self.max_bytes as u64,
            });
        }
        let mut cleared_bytes = 0_usize;
        for redo in self.redo.drain(..) {
            cleared_bytes = cleared_bytes.saturating_add(redo.bytes_len());
        }
        self.bytes = self.bytes.saturating_sub(cleared_bytes);
        self.bytes = self.bytes.saturating_add(snapshot_bytes);
        self.undo.push_back(snapshot);
        self.enforce_limits();
        Ok(())
    }

    /// Restores the newest undo snapshot and moves the current state to redo.
    ///
    /// Returns `Ok(false)` without mutation when the undo stack is empty.
    pub fn undo(&mut self, canvas: &mut PaintCanvas) -> Result<bool, DccPaintError> {
        if self.undo.is_empty() {
            return Ok(false);
        }
        let current = PaintSnapshot::from_canvas(canvas)?;
        let current_bytes = current.bytes_len();
        if current_bytes > self.max_bytes {
            return Err(DccPaintError::LimitExceeded {
                name: "history.snapshot_bytes".to_owned(),
                value: current_bytes as u64,
                limit: self.max_bytes as u64,
            });
        }
        let Some(snapshot) = self.undo.pop_back() else {
            return Ok(false);
        };
        self.bytes = self.bytes.saturating_sub(snapshot.bytes_len());
        self.bytes = self.bytes.saturating_add(current_bytes);
        self.redo.push_back(current);
        self.enforce_limits();
        snapshot.restore_to(canvas)?;
        Ok(true)
    }

    /// Restores the newest redo snapshot and moves the current state to undo.
    ///
    /// Returns `Ok(false)` without mutation when the redo stack is empty.
    pub fn redo(&mut self, canvas: &mut PaintCanvas) -> Result<bool, DccPaintError> {
        if self.redo.is_empty() {
            return Ok(false);
        }
        let current = PaintSnapshot::from_canvas(canvas)?;
        let current_bytes = current.bytes_len();
        if current_bytes > self.max_bytes {
            return Err(DccPaintError::LimitExceeded {
                name: "history.snapshot_bytes".to_owned(),
                value: current_bytes as u64,
                limit: self.max_bytes as u64,
            });
        }
        let Some(snapshot) = self.redo.pop_back() else {
            return Ok(false);
        };
        self.bytes = self.bytes.saturating_sub(snapshot.bytes_len());
        self.bytes = self.bytes.saturating_add(current_bytes);
        self.undo.push_back(current);
        self.enforce_limits();
        snapshot.restore_to(canvas)?;
        Ok(true)
    }

    fn enforce_limits(&mut self) {
        while self.undo.len().saturating_add(self.redo.len()) > self.max_snapshots
            || self.bytes > self.max_bytes
        {
            let removed = if let Some(front) = self.undo.pop_front() {
                Some(front)
            } else {
                self.redo.pop_front()
            };
            match removed {
                Some(snapshot) => {
                    self.bytes = self.bytes.saturating_sub(snapshot.bytes_len());
                }
                None => break,
            }
        }
    }

    /// Number of available undo snapshots.
    #[must_use]
    pub fn undo_depth(&self) -> usize {
        self.undo.len()
    }

    /// Number of available redo snapshots.
    #[must_use]
    pub fn redo_depth(&self) -> usize {
        self.redo.len()
    }

    /// Total snapshot payload bytes currently held.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.bytes
    }

    /// Drops all undo and redo snapshots.
    pub fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
        self.bytes = 0;
    }
}

/// Serialized texture paint layer.
///
/// The OGON codec (`3tone.ga.dcc.paint_layer`, schema 1) stores exact linear
/// `f32` RGBA pixels as little-endian `rgba32f-le` bytes in a single Base64
/// attribute, bounded by [`MAX_PAINT_OGON_PIXEL_BYTES`] and
/// [`MAX_PAINT_OGON_BYTES`].
#[derive(Clone, Debug, PartialEq)]
pub struct PaintLayer {
    /// Layer name (non-empty, <= [`MAX_PAINT_LAYER_NAME_BYTES`] UTF-8 bytes,
    /// no control characters).
    pub name: String,
    /// Layer pixel canvas.
    pub canvas: PaintCanvas,
    /// Layer opacity in `0..=1`.
    pub opacity: f32,
    /// Layer visibility flag.
    pub visible: bool,
}

impl PaintLayer {
    /// Creates a validated visible opaque layer.
    pub fn new(name: impl Into<String>, canvas: PaintCanvas) -> Result<Self, DccPaintError> {
        let layer = Self {
            name: name.into(),
            canvas,
            opacity: 1.0,
            visible: true,
        };
        layer.validate()?;
        Ok(layer)
    }

    /// Validates name, opacity and canvas.
    pub fn validate(&self) -> Result<(), DccPaintError> {
        validate_layer_name(&self.name)?;
        if !self.opacity.is_finite() {
            return Err(DccPaintError::NonFinite {
                name: "layer.opacity".to_owned(),
            });
        }
        if !(0.0..=1.0).contains(&self.opacity) {
            return Err(DccPaintError::InvalidLayer {
                reason: format!("layer.opacity must be in 0.0..=1.0, got {}", self.opacity),
            });
        }
        self.canvas.validate()
    }

    /// Serializes the layer into canonical strict OGON v1 text.
    pub fn to_ogon_string(&self) -> Result<String, DccPaintError> {
        self.validate()?;
        let pixel_bytes = self.canvas.pixels.len().checked_mul(16).ok_or_else(|| {
            DccPaintError::LimitExceeded {
                name: "paint_layer.ogon_pixel_bytes".to_owned(),
                value: u64::MAX,
                limit: MAX_PAINT_OGON_PIXEL_BYTES as u64,
            }
        })?;
        if pixel_bytes > MAX_PAINT_OGON_PIXEL_BYTES {
            return Err(DccPaintError::LimitExceeded {
                name: "paint_layer.ogon_pixel_bytes".to_owned(),
                value: pixel_bytes as u64,
                limit: MAX_PAINT_OGON_PIXEL_BYTES as u64,
            });
        }
        let mut raw = Vec::with_capacity(pixel_bytes);
        for pixel in &self.canvas.pixels {
            for channel in pixel {
                raw.extend_from_slice(&channel.to_le_bytes());
            }
        }
        let mut attributes = std::collections::BTreeMap::new();
        attributes.insert(
            "encoding".to_owned(),
            OgonValue::String(PAINT_LAYER_ENCODING.to_owned()),
        );
        attributes.insert(
            "height".to_owned(),
            OgonValue::Int(i64::from(self.canvas.height)),
        );
        attributes.insert("name".to_owned(), OgonValue::String(self.name.clone()));
        attributes.insert(
            "opacity".to_owned(),
            OgonValue::Float(f64::from(self.opacity)),
        );
        attributes.insert("pixels".to_owned(), OgonValue::Base64(raw));
        attributes.insert("visible".to_owned(), OgonValue::Bool(self.visible));
        attributes.insert(
            "width".to_owned(),
            OgonValue::Int(i64::from(self.canvas.width)),
        );
        let mut custom = std::collections::BTreeMap::new();
        custom.insert("format".to_owned(), PAINT_LAYER_OGON_FORMAT.to_owned());
        custom.insert("schema".to_owned(), PAINT_LAYER_OGON_SCHEMA.to_owned());
        let metadata = OgonMetadata {
            version: Some(OGON_VERSION.to_owned()),
            author: None,
            description: None,
            custom,
        };
        let mut graph = OgonGraph::new();
        let mut node = OgonNode::new(PAINT_LAYER_NODE_TYPE, PAINT_LAYER_NODE_ID);
        node.attributes = attributes;
        graph.add_node(node)?;
        let document = OgonDocument::from_graph(graph, metadata);
        let limits = paint_ogon_limits();
        let text = document.to_ogon_with_limits(&limits)?;
        if text.len() > MAX_PAINT_OGON_BYTES {
            return Err(DccPaintError::LimitExceeded {
                name: "paint_layer.ogon_bytes".to_owned(),
                value: text.len() as u64,
                limit: MAX_PAINT_OGON_BYTES as u64,
            });
        }
        Ok(text)
    }

    /// Parses and validates strict OGON v1 text produced by
    /// [`PaintLayer::to_ogon_string`].
    ///
    /// JSON, oversized input, wrong metadata/format/schema, extra nodes,
    /// edges/data/tables/templates/schemas, unknown/missing/wrongly typed
    /// attributes, invalid names/opacity and non-finite/out-of-range pixels
    /// are rejected with typed errors.
    pub fn from_ogon_string(text: &str) -> Result<Self, DccPaintError> {
        if text.len() > MAX_PAINT_OGON_BYTES {
            return Err(DccPaintError::LimitExceeded {
                name: "paint_layer.ogon_bytes".to_owned(),
                value: text.len() as u64,
                limit: MAX_PAINT_OGON_BYTES as u64,
            });
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(DccPaintError::InvalidOgon {
                reason: "paint layer OGON is empty".to_owned(),
            });
        }
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            return Err(DccPaintError::InvalidOgon {
                reason: "paint layer JSON is not accepted; expected OGON".to_owned(),
            });
        }
        let options = OgonParseOptions::default().with_limits(paint_ogon_limits());
        let document = OgonDocument::parse_with_options(text, &options)?;
        validate_paint_layer_metadata(&document.metadata)?;
        validate_paint_layer_document_shape(&document)?;
        let [node] = document.graph.nodes.as_slice() else {
            return Err(DccPaintError::InvalidOgon {
                reason: "paint layer OGON must contain exactly one PaintLayer node".to_owned(),
            });
        };
        validate_paint_layer_node(node)?;
        let name = parse_paint_layer_name(node)?;
        let width = paint_attr_u32(node, "width")?;
        let height = paint_attr_u32(node, "height")?;
        let pixel_count = validate_paint_size(width, height)?;
        let opacity = parse_paint_layer_opacity(node)?;
        let visible = required_paint_attr(node, "visible")?
            .as_bool()
            .ok_or_else(|| DccPaintError::InvalidOgon {
                reason: "paint layer attribute 'visible' must be a bool".to_owned(),
            })?;
        parse_paint_layer_encoding(node)?;
        let raw = required_paint_attr(node, "pixels")?
            .as_base64()
            .ok_or_else(|| DccPaintError::InvalidOgon {
                reason: "paint layer attribute 'pixels' must be Base64".to_owned(),
            })?;
        let pixels = decode_paint_pixels(pixel_count, raw)?;
        let canvas = PaintCanvas::new(width, height, pixels)?;
        let layer = Self {
            name,
            canvas,
            opacity,
            visible,
        };
        layer.validate()?;
        Ok(layer)
    }
}

fn validate_layer_name(name: &str) -> Result<(), DccPaintError> {
    if name.is_empty() {
        return Err(DccPaintError::InvalidLayer {
            reason: "layer name must not be empty".to_owned(),
        });
    }
    if name.len() > MAX_PAINT_LAYER_NAME_BYTES {
        return Err(DccPaintError::LimitExceeded {
            name: "layer.name".to_owned(),
            value: name.len() as u64,
            limit: MAX_PAINT_LAYER_NAME_BYTES as u64,
        });
    }
    if name.chars().any(char::is_control) {
        return Err(DccPaintError::InvalidLayer {
            reason: "layer name must not contain control characters".to_owned(),
        });
    }
    Ok(())
}

fn validate_paint_layer_document_shape(document: &OgonDocument) -> Result<(), DccPaintError> {
    if !document.schemas.is_empty()
        || !document.graph.edges.is_empty()
        || !document.graph.data_blocks.is_empty()
        || !document.graph.tables.is_empty()
        || !document.graph.templates.is_empty()
    {
        return Err(DccPaintError::InvalidOgon {
            reason: "paint layer OGON must not contain schemas/edges/data/tables/templates"
                .to_owned(),
        });
    }
    Ok(())
}

fn validate_paint_layer_node(node: &OgonNode) -> Result<(), DccPaintError> {
    if node.type_name != PAINT_LAYER_NODE_TYPE
        || node.id != PAINT_LAYER_NODE_ID
        || !node.tags.is_empty()
    {
        return Err(DccPaintError::InvalidOgon {
            reason: "paint layer OGON node must be PaintLayer id=layer without tags".to_owned(),
        });
    }
    for key in node.attributes.keys() {
        if !PAINT_LAYER_ATTR_KEYS.contains(&key.as_str()) {
            return Err(DccPaintError::InvalidOgon {
                reason: format!("unknown paint layer attribute '{key}'"),
            });
        }
    }
    Ok(())
}

fn parse_paint_layer_name(node: &OgonNode) -> Result<String, DccPaintError> {
    let name = required_paint_attr(node, "name")?
        .as_str()
        .ok_or_else(|| DccPaintError::InvalidOgon {
            reason: "paint layer attribute 'name' must be a string".to_owned(),
        })?
        .to_owned();
    validate_layer_name(&name)?;
    Ok(name)
}

fn parse_paint_layer_opacity(node: &OgonNode) -> Result<f32, DccPaintError> {
    let opacity_raw = required_paint_attr(node, "opacity")?
        .as_float()
        .ok_or_else(|| DccPaintError::InvalidOgon {
            reason: "paint layer attribute 'opacity' must be a float".to_owned(),
        })?;
    if !opacity_raw.is_finite() || !(0.0..=1.0).contains(&opacity_raw) {
        return Err(DccPaintError::InvalidLayer {
            reason: format!("layer.opacity must be in 0.0..=1.0, got {opacity_raw}"),
        });
    }
    let opacity = opacity_raw as f32;
    if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
        return Err(DccPaintError::InvalidLayer {
            reason: format!("layer.opacity must be in 0.0..=1.0, got {opacity_raw}"),
        });
    }
    Ok(opacity)
}

fn parse_paint_layer_encoding(node: &OgonNode) -> Result<(), DccPaintError> {
    let encoding = required_paint_attr(node, "encoding")?
        .as_str()
        .ok_or_else(|| DccPaintError::InvalidOgon {
            reason: "paint layer attribute 'encoding' must be a string".to_owned(),
        })?;
    if encoding != PAINT_LAYER_ENCODING {
        return Err(DccPaintError::InvalidOgon {
            reason: format!(
                "paint layer encoding must be {PAINT_LAYER_ENCODING:?}, got {encoding:?}"
            ),
        });
    }
    Ok(())
}

fn decode_paint_pixels(pixel_count: usize, raw: &[u8]) -> Result<Vec<[f32; 4]>, DccPaintError> {
    let expected_bytes =
        pixel_count
            .checked_mul(16)
            .ok_or_else(|| DccPaintError::LimitExceeded {
                name: "paint_layer.ogon_pixel_bytes".to_owned(),
                value: u64::MAX,
                limit: MAX_PAINT_OGON_PIXEL_BYTES as u64,
            })?;
    if expected_bytes > MAX_PAINT_OGON_PIXEL_BYTES {
        return Err(DccPaintError::LimitExceeded {
            name: "paint_layer.ogon_pixel_bytes".to_owned(),
            value: expected_bytes as u64,
            limit: MAX_PAINT_OGON_PIXEL_BYTES as u64,
        });
    }
    if raw.len() != expected_bytes {
        return Err(DccPaintError::InvalidOgon {
            reason: format!(
                "paint layer pixel data has {} bytes, expected {expected_bytes}",
                raw.len()
            ),
        });
    }
    let mut pixels = Vec::with_capacity(pixel_count);
    for chunk in raw.chunks_exact(16) {
        let mut pixel = [0.0_f32; 4];
        for (channel, part) in chunk.chunks_exact(4).enumerate() {
            let bytes = [part[0], part[1], part[2], part[3]];
            pixel[channel] = f32::from_le_bytes(bytes);
        }
        pixels.push(pixel);
    }
    Ok(pixels)
}

fn paint_ogon_limits() -> OgonLimits {
    OgonLimits {
        max_input_bytes: MAX_PAINT_OGON_BYTES,
        max_base64_bytes: MAX_PAINT_OGON_BYTES,
        ..OgonLimits::default()
    }
}

fn validate_paint_layer_metadata(metadata: &OgonMetadata) -> Result<(), DccPaintError> {
    if metadata.version.as_deref() != Some(OGON_VERSION) {
        return Err(DccPaintError::InvalidOgon {
            reason: format!("paint layer OGON must declare version {OGON_VERSION}"),
        });
    }
    if metadata.author.is_some() || metadata.description.is_some() {
        return Err(DccPaintError::InvalidOgon {
            reason: "paint layer OGON must not contain author/description metadata".to_owned(),
        });
    }
    if metadata.custom.len() != 2
        || metadata.custom.get("format").map(String::as_str) != Some(PAINT_LAYER_OGON_FORMAT)
        || metadata.custom.get("schema").map(String::as_str) != Some(PAINT_LAYER_OGON_SCHEMA)
    {
        return Err(DccPaintError::InvalidOgon {
            reason: format!(
                "paint layer OGON metadata must declare format {PAINT_LAYER_OGON_FORMAT:?} and schema {PAINT_LAYER_OGON_SCHEMA:?}"
            ),
        });
    }
    Ok(())
}

fn required_paint_attr<'a>(node: &'a OgonNode, key: &str) -> Result<&'a OgonValue, DccPaintError> {
    node.attributes
        .get(key)
        .ok_or_else(|| DccPaintError::InvalidOgon {
            reason: format!("paint layer OGON is missing attribute '{key}'"),
        })
}

fn paint_attr_u32(node: &OgonNode, key: &str) -> Result<u32, DccPaintError> {
    let value = required_paint_attr(node, key)?;
    let raw = value.as_int().ok_or_else(|| DccPaintError::InvalidOgon {
        reason: format!("paint layer attribute '{key}' must be an int"),
    })?;
    u32::try_from(raw).map_err(|_| DccPaintError::InvalidOgon {
        reason: format!("paint layer attribute '{key}' is out of range: {raw}"),
    })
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

#[cfg(test)]
mod paint_tests {
    use super::*;
    use crate::image;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn transparent_canvas(w: u32, h: u32) -> PaintCanvas {
        PaintCanvas::new(w, h, vec![[0.0, 0.0, 0.0, 0.0]; (w * h) as usize]).expect("canvas")
    }

    fn soft_brush(
        center: [f32; 2],
        radius: f32,
        hardness: f32,
        opacity: f32,
        color: [f32; 4],
    ) -> PaintBrush {
        PaintBrush::new(
            PaintBrushKind::SoftRound,
            center,
            radius,
            hardness,
            opacity,
            color,
        )
        .expect("brush")
    }

    fn hard_brush(center: [f32; 2], radius: f32, opacity: f32, color: [f32; 4]) -> PaintBrush {
        PaintBrush::new(
            PaintBrushKind::HardRound,
            center,
            radius,
            1.0,
            opacity,
            color,
        )
        .expect("brush")
    }

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() <= 1e-4,
            "expected {expected}, got {actual}"
        );
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("threetone_paint_{tag}_{unique}"));
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn canvas_new_from_texture_clear_and_validation() {
        let canvas = transparent_canvas(4, 3);
        assert_eq!(canvas.width, 4);
        assert_eq!(canvas.height, 3);
        assert_eq!(canvas.pixels.len(), 12);
        assert!(matches!(
            PaintCanvas::new(0, 1, vec![]),
            Err(DccPaintError::InvalidSize { .. })
        ));
        assert!(matches!(
            PaintCanvas::new(4097, 1, vec![]),
            Err(DccPaintError::InvalidSize { .. })
        ));
        assert!(matches!(
            PaintCanvas::new(4, 3, vec![[0.0; 4]; 11]),
            Err(DccPaintError::InvalidCanvas { .. })
        ));
        assert!(matches!(
            PaintCanvas::new(2, 1, vec![[f32::NAN, 0.0, 0.0, 1.0], [0.0; 4]]),
            Err(DccPaintError::NonFinite { .. })
        ));
        assert!(matches!(
            PaintCanvas::new(1, 1, vec![[1.5, 0.0, 0.0, 1.0]]),
            Err(DccPaintError::InvalidCanvas { .. })
        ));

        // RGBA8 sRGB -> linear float -> RGBA8 sRGB is byte exact.
        let mut rgba8 = Vec::with_capacity(256 * 2 * 4);
        for value in 0..256_u32 {
            let v = value as u8;
            rgba8.extend_from_slice(&[v, v, v, 255]);
        }
        for value in 0..256_u32 {
            let v = value as u8;
            rgba8.extend_from_slice(&[v, 255 - v, (value * 7) as u8, v]);
        }
        let texture = TextureAsset::new(256, 2, rgba8.clone()).expect("texture");
        let canvas = PaintCanvas::from_texture(&texture).expect("from texture");
        assert_eq!(canvas.width, 256);
        assert_eq!(canvas.height, 2);
        assert_close(canvas.pixels[128][0], 0.215_86);
        assert!(canvas.pixels[128][0] < 0.5);
        let round = canvas.to_texture().expect("to texture");
        assert_eq!(round.rgba8, rgba8);

        // Oversized texture dimensions are rejected.
        let big = TextureAsset {
            width: 4097,
            height: 1,
            rgba8: vec![0; 4097 * 4],
        };
        assert!(matches!(
            PaintCanvas::from_texture(&big),
            Err(DccPaintError::InvalidSize { .. })
        ));
        let broken = TextureAsset {
            width: 2,
            height: 2,
            rgba8: vec![0; 3],
        };
        assert!(matches!(
            PaintCanvas::from_texture(&broken),
            Err(DccPaintError::InvalidCanvas { .. })
        ));

        // clear fills with validated color; errors leave canvas untouched.
        let mut canvas = PaintCanvas::new_filled(2, 2, [0.25, 0.5, 0.75, 1.0]).expect("filled");
        assert_eq!(canvas.pixels[3], [0.25, 0.5, 0.75, 1.0]);
        assert!(matches!(
            PaintCanvas::new_filled(2, 2, [f32::NAN, 0.0, 0.0, 1.0]),
            Err(DccPaintError::NonFinite { .. })
        ));
        assert!(matches!(
            canvas.clear([f32::INFINITY, 0.0, 0.0, 1.0]),
            Err(DccPaintError::NonFinite { .. })
        ));
        assert_eq!(canvas.pixels[0], [0.25, 0.5, 0.75, 1.0]);
        canvas.clear([0.0; 4]).expect("clear");
        assert!(canvas.pixels.iter().all(|p| *p == [0.0; 4]));

        // Corrupted public fields are detected before conversion.
        canvas.pixels[0][0] = f32::NAN;
        assert!(matches!(
            canvas.to_texture(),
            Err(DccPaintError::NonFinite { .. })
        ));
    }

    #[test]
    fn dab_falloff_edges_and_clipping() {
        let mut canvas = transparent_canvas(16, 16);
        let brush = soft_brush([8.5, 8.5], 8.0, 0.0, 1.0, [1.0, 0.0, 0.0, 1.0]);
        let report = dab(&mut canvas, &brush).expect("dab");
        assert_eq!(report.dabs, 1);
        assert!(report.pixels_touched > 0);
        let center = canvas.pixels[8 * 16 + 8];
        assert_close(center[0], 1.0);
        assert_close(center[1], 0.0);
        assert_close(center[3], 1.0);
        // Distance 6 at radius 8 -> t=0.75 -> 1 - smoothstep(0.75) = 0.15625.
        let near_edge = canvas.pixels[8 * 16 + 14];
        assert_close(near_edge[3], 0.156_25);
        let closer_to_edge = canvas.pixels[8 * 16 + 15];
        assert!(closer_to_edge[3] > 0.0 && closer_to_edge[3] < near_edge[3]);
        assert_eq!(canvas.pixels[0], [0.0; 4]);

        // Hardness raises the plateau; HardRound is a crisp stamp.
        let mut soft = transparent_canvas(16, 16);
        let hard_profile = soft_brush([8.5, 8.5], 8.0, 1.0, 1.0, [1.0, 1.0, 1.0, 1.0]);
        soft_brush_stamp(&mut soft, &hard_profile);
        assert_close(soft.pixels[8 * 16 + 14][3], 1.0);

        let mut hard_canvas = transparent_canvas(8, 8);
        let hard = PaintBrush::new(
            PaintBrushKind::HardRound,
            [4.5, 4.5],
            3.0,
            0.0,
            1.0,
            [0.0, 0.0, 1.0, 1.0],
        )
        .expect("hard");
        let report = dab(&mut hard_canvas, &hard).expect("hard dab");
        assert!(report.pixels_touched > 0);
        assert_close(hard_canvas.pixels[4 * 8 + 4][3], 1.0);
        assert_close(hard_canvas.pixels[4 * 8 + 6][3], 1.0);
        assert_eq!(hard_canvas.pixels[4 * 8 + 7], [0.0; 4]);

        // Clipping: center on the corner and center outside the canvas.
        let mut corner = transparent_canvas(8, 8);
        let corner_brush = soft_brush([0.0, 0.0], 2.5, 0.0, 1.0, [0.0, 1.0, 0.0, 1.0]);
        let report = dab(&mut corner, &corner_brush).expect("corner");
        assert!(report.pixels_touched > 0);
        assert!(corner.pixels[0][3] > 0.0);
        assert_eq!(corner.pixels[7 * 8 + 7], [0.0; 4]);

        let mut outside = transparent_canvas(8, 8);
        let outside_brush = soft_brush([-5.0, 8.5], 2.0, 0.0, 1.0, [1.0; 4]);
        let report = dab(&mut outside, &outside_brush).expect("outside");
        assert_eq!(report.pixels_touched, 0);
        assert!(outside.pixels.iter().all(|p| *p == [0.0; 4]));

        // Large but valid radius is clipped to the canvas and touches all pixels.
        let mut large = transparent_canvas(8, 8);
        let large_brush = soft_brush([4.0, 4.0], 4000.0, 0.0, 1.0, [1.0; 4]);
        let report = dab(&mut large, &large_brush).expect("large");
        assert_eq!(report.pixels_touched, 64);
        assert!(large.pixels.iter().all(|p| p[3] > 0.0));
    }

    fn soft_brush_stamp(canvas: &mut PaintCanvas, brush: &PaintBrush) {
        dab(canvas, brush).expect("stamp");
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Large deterministic test scenario preserves ordered setup/rejection checks.
    fn dab_validation_rejects_invalid_inputs() {
        let mut canvas = PaintCanvas::new_filled(4, 4, [0.1, 0.2, 0.3, 0.4]).expect("canvas");
        let before = canvas.pixels.clone();
        let good = soft_brush([2.0, 2.0], 2.0, 0.5, 1.0, [1.0; 4]);
        let bad_cases: Vec<(PaintBrush, &str)> = vec![
            (
                PaintBrush {
                    radius: 0.0,
                    ..good.clone()
                },
                "InvalidBrush",
            ),
            (
                PaintBrush {
                    radius: -1.0,
                    ..good.clone()
                },
                "InvalidBrush",
            ),
            (
                PaintBrush {
                    radius: f32::NAN,
                    ..good.clone()
                },
                "NonFinite",
            ),
            (
                PaintBrush {
                    radius: f32::INFINITY,
                    ..good.clone()
                },
                "NonFinite",
            ),
            (
                PaintBrush {
                    hardness: -0.1,
                    ..good.clone()
                },
                "InvalidBrush",
            ),
            (
                PaintBrush {
                    hardness: 1.1,
                    ..good.clone()
                },
                "InvalidBrush",
            ),
            (
                PaintBrush {
                    opacity: -0.1,
                    ..good.clone()
                },
                "InvalidBrush",
            ),
            (
                PaintBrush {
                    opacity: 1.1,
                    ..good.clone()
                },
                "InvalidBrush",
            ),
            (
                PaintBrush {
                    color: [1.0, f32::NAN, 0.0, 1.0],
                    ..good.clone()
                },
                "NonFinite",
            ),
            (
                PaintBrush {
                    color: [1.0, 0.0, -0.1, 1.0],
                    ..good.clone()
                },
                "InvalidColor",
            ),
            (
                PaintBrush {
                    color: [1.0, 0.0, 1.1, 1.0],
                    ..good.clone()
                },
                "InvalidColor",
            ),
            (
                PaintBrush {
                    center: [f32::INFINITY, 1.0],
                    ..good.clone()
                },
                "NonFinite",
            ),
            (
                PaintBrush {
                    center: [f32::NAN, 1.0],
                    ..good.clone()
                },
                "NonFinite",
            ),
        ];
        for (brush, tag) in bad_cases {
            let result = dab(&mut canvas, &brush);
            assert!(result.is_err(), "case {tag} unexpectedly succeeded");
            match tag {
                "InvalidBrush" => {
                    assert!(matches!(result, Err(DccPaintError::InvalidBrush { .. })));
                }
                "NonFinite" => assert!(matches!(result, Err(DccPaintError::NonFinite { .. }))),
                "LimitExceeded" => {
                    assert!(matches!(result, Err(DccPaintError::LimitExceeded { .. })));
                }
                "InvalidColor" => {
                    assert!(matches!(result, Err(DccPaintError::InvalidColor { .. })));
                }
                _ => panic!("unexpected tag {tag}"),
            }
            assert_eq!(canvas.pixels, before);
        }
    }

    #[test]
    fn dab_transparency_corrupt_and_far_center() {
        let good = soft_brush([2.0, 2.0], 2.0, 0.5, 1.0, [1.0; 4]);
        let mut transparent = transparent_canvas(16, 16);
        let invisible = soft_brush([8.0, 8.0], 4.0, 0.0, 0.0, [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(
            dab(&mut transparent, &invisible)
                .expect("invisible")
                .pixels_touched,
            0
        );
        let clear_color = soft_brush([8.0, 8.0], 4.0, 0.0, 1.0, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(
            dab(&mut transparent, &clear_color)
                .expect("clear")
                .pixels_touched,
            0
        );
        assert!(transparent.pixels.iter().all(|p| *p == [0.0; 4]));

        let mut corrupt = transparent_canvas(4, 4);
        corrupt.pixels[5][1] = f32::NAN;
        let corrupt_before = corrupt.pixels.clone();
        assert!(matches!(
            dab(&mut corrupt, &good),
            Err(DccPaintError::NonFinite { .. })
        ));
        for (pixel, before_pixel) in corrupt.pixels.iter().zip(&corrupt_before) {
            for channel in 0..4 {
                assert_eq!(pixel[channel].to_bits(), before_pixel[channel].to_bits());
            }
        }

        let mut far = transparent_canvas(4, 4);
        let far_brush = soft_brush([1.0e6, 1.0e6], 2.0, 0.0, 1.0, [1.0; 4]);
        assert_eq!(dab(&mut far, &far_brush).expect("far").pixels_touched, 0);
    }

    #[test]
    fn dab_source_over_compositing_and_determinism() {
        // Opaque destination: RGB linear blend keeps alpha 1.
        let mut canvas = PaintCanvas::new_filled(8, 8, [0.0, 0.0, 1.0, 1.0]).expect("blue");
        let brush = hard_brush([4.5, 4.5], 3.0, 0.5, [1.0, 0.0, 0.0, 1.0]);
        dab(&mut canvas, &brush).expect("dab");
        let px = canvas.pixels[4 * 8 + 4];
        assert_close(px[0], 0.5);
        assert_close(px[1], 0.0);
        assert_close(px[2], 0.5);
        assert_close(px[3], 1.0);

        // Transparent destination: straight-alpha source-over accumulates alpha.
        let mut alpha = transparent_canvas(8, 8);
        let half_red = hard_brush([4.5, 4.5], 3.0, 1.0, [1.0, 0.0, 0.0, 0.5]);
        dab(&mut alpha, &half_red).expect("first");
        let first = alpha.pixels[4 * 8 + 4];
        assert_close(first[0], 1.0);
        assert_close(first[3], 0.5);
        dab(&mut alpha, &half_red).expect("second");
        let second = alpha.pixels[4 * 8 + 4];
        assert_close(second[0], 1.0);
        assert_close(second[3], 0.75);

        // Bit-for-bit determinism for identical input sequences.
        let mut a = PaintCanvas::new_filled(12, 12, [0.2, 0.4, 0.6, 0.5]).expect("a");
        let mut b = a.clone();
        let stroke_brush = soft_brush([5.5, 6.5], 4.0, 0.25, 0.8, [0.9, 0.1, 0.3, 0.7]);
        let report_a = dab(&mut a, &stroke_brush).expect("a dab");
        let report_b = dab(&mut b, &stroke_brush).expect("b dab");
        assert_eq!(report_a, report_b);
        assert_eq!(a.pixels, b.pixels);
    }

    #[test]
    fn stroke_interpolation_continuity_and_limits() {
        let brush = hard_brush([0.0, 0.0], 1.5, 1.0, [1.0, 0.0, 0.0, 1.0]);

        // Single point stamps exactly one dab.
        let mut single = transparent_canvas(16, 16);
        let one = PaintStroke::new(brush.clone(), vec![[5.5, 5.5]], 1.0).expect("stroke");
        let report = apply_stroke(&mut single, &one).expect("single");
        assert_eq!(report.dabs, 1);
        assert_close(single.pixels[5 * 16 + 5][3], 1.0);

        // Repeated identical points collapse to a single dab.
        let mut dup = transparent_canvas(16, 16);
        let duplicated =
            PaintStroke::new(brush.clone(), vec![[5.5, 5.5], [5.5, 5.5]], 1.0).expect("dup");
        assert_eq!(apply_stroke(&mut dup, &duplicated).expect("dup").dabs, 1);

        // Continuous horizontal line has no gaps.
        let mut line = transparent_canvas(32, 16);
        let horizontal =
            PaintStroke::new(brush.clone(), vec![[3.5, 8.5], [28.5, 8.5]], 1.0).expect("line");
        let report = apply_stroke(&mut line, &horizontal).expect("line apply");
        assert_eq!(report.dabs, 26);
        for x in 3..=28_u32 {
            assert!(line.pixels[(8 * 32 + x) as usize][3] > 0.9, "gap at x={x}");
        }
        assert_eq!(line.pixels[0], [0.0; 4]);

        // Endpoint dab is included when the path length is not a multiple of spacing.
        let mut endpoint = transparent_canvas(16, 8);
        let partial =
            PaintStroke::new(brush.clone(), vec![[3.5, 4.5], [10.5, 4.5]], 2.0).expect("partial");
        assert_eq!(
            apply_stroke(&mut endpoint, &partial)
                .expect("partial apply")
                .dabs,
            5
        );
        assert!(endpoint.pixels[4 * 16 + 10][3] > 0.0);

        // Multi-segment polyline covers both segments and joints.
        let mut poly = transparent_canvas(24, 24);
        let polyline = PaintStroke::new(
            hard_brush([0.0, 0.0], 2.0, 1.0, [0.0, 1.0, 0.0, 1.0]),
            vec![[2.5, 2.5], [20.5, 2.5], [20.5, 20.5]],
            1.0,
        )
        .expect("poly");
        apply_stroke(&mut poly, &polyline).expect("poly apply");
        assert_close(poly.pixels[2 * 24 + 10][3], 1.0);
        assert_close(poly.pixels[10 * 24 + 20][3], 1.0);
        assert_eq!(poly.pixels[10 * 24 + 10], [0.0; 4]);

        // Determinism across identical applications.
        let mut a = transparent_canvas(24, 24);
        let mut b = transparent_canvas(24, 24);
        let report_a = apply_stroke(&mut a, &polyline).expect("a");
        let report_b = apply_stroke(&mut b, &polyline).expect("b");
        assert_eq!(report_a, report_b);
        assert_eq!(a.pixels, b.pixels);
    }

    #[test]
    fn stroke_errors_leave_canvas_untouched() {
        let mut canvas = PaintCanvas::new_filled(8, 8, [0.3, 0.2, 0.1, 0.4]).expect("canvas");
        let before = canvas.pixels.clone();
        let brush = hard_brush([0.0, 0.0], 2.0, 1.0, [1.0, 0.0, 0.0, 1.0]);

        assert!(matches!(
            PaintStroke::new(brush.clone(), vec![], 1.0),
            Err(DccPaintError::InvalidStroke { .. })
        ));
        let too_many_points = PaintStroke {
            brush: brush.clone(),
            points: vec![[1.0, 1.0]; MAX_STROKE_POINTS + 1],
            spacing: 1.0,
        };
        assert!(matches!(
            apply_stroke(&mut canvas, &too_many_points),
            Err(DccPaintError::LimitExceeded { .. })
        ));
        let non_finite = PaintStroke {
            brush: brush.clone(),
            points: vec![[1.0, 1.0], [f32::NAN, 2.0]],
            spacing: 1.0,
        };
        assert!(matches!(
            apply_stroke(&mut canvas, &non_finite),
            Err(DccPaintError::NonFinite { .. })
        ));
        for spacing in [
            0.0_f32,
            -1.0,
            MIN_STROKE_SPACING - 0.1,
            MAX_STROKE_SPACING + 1.0,
        ] {
            let bad = PaintStroke {
                brush: brush.clone(),
                points: vec![[1.0, 1.0], [5.0, 1.0]],
                spacing,
            };
            assert!(matches!(
                apply_stroke(&mut canvas, &bad),
                Err(DccPaintError::InvalidStroke { .. })
            ));
        }
        let nan_spacing = PaintStroke {
            brush: brush.clone(),
            points: vec![[1.0, 1.0]],
            spacing: f32::NAN,
        };
        assert!(matches!(
            apply_stroke(&mut canvas, &nan_spacing),
            Err(DccPaintError::NonFinite { .. })
        ));
        let too_many_dabs =
            PaintStroke::new(brush.clone(), vec![[0.0, 0.0], [300_000.0, 0.0]], 0.25)
                .expect("valid stroke shape");
        assert!(matches!(
            apply_stroke(&mut canvas, &too_many_dabs),
            Err(DccPaintError::LimitExceeded { .. })
        ));
        let bad_brush = PaintStroke {
            brush: PaintBrush {
                radius: 0.0,
                ..brush
            },
            points: vec![[1.0, 1.0]],
            spacing: 1.0,
        };
        assert!(matches!(
            apply_stroke(&mut canvas, &bad_brush),
            Err(DccPaintError::InvalidBrush { .. })
        ));
        assert_eq!(canvas.pixels, before);
    }

    #[test]
    fn history_undo_redo_depth_and_errors() {
        let mut canvas = transparent_canvas(4, 4);
        let state_a = canvas.clone();
        let mut history = PaintHistory::new(4, 1_000_000).expect("history");
        history.record(&canvas).expect("record a");
        canvas.clear([1.0, 0.0, 0.0, 1.0]).expect("paint b");
        let state_b = canvas.clone();
        history.record(&canvas).expect("record b");
        canvas.clear([0.0, 0.0, 1.0, 1.0]).expect("paint c");
        let state_c = canvas.clone();

        assert!(history.undo(&mut canvas).expect("undo 1"));
        assert_eq!(canvas, state_b);
        assert_eq!(history.undo_depth(), 1);
        assert_eq!(history.redo_depth(), 1);
        assert!(history.undo(&mut canvas).expect("undo 2"));
        assert_eq!(canvas, state_a);
        assert_eq!(history.undo_depth(), 0);
        assert_eq!(history.redo_depth(), 2);
        assert!(!history.undo(&mut canvas).expect("undo empty"));
        assert_eq!(canvas, state_a);
        assert!(history.redo(&mut canvas).expect("redo 1"));
        assert_eq!(canvas, state_b);
        assert_eq!(history.undo_depth(), 1);
        assert_eq!(history.redo_depth(), 1);
        assert!(history.redo(&mut canvas).expect("redo 2"));
        assert_eq!(canvas, state_c);
        assert_eq!(history.redo_depth(), 0);
        assert!(!history.redo(&mut canvas).expect("redo empty"));

        // A new record clears redo.
        assert!(history.undo(&mut canvas).expect("undo before clear"));
        assert_eq!(history.redo_depth(), 1);
        history.record(&canvas).expect("record clears redo");
        assert_eq!(history.redo_depth(), 0);

        // Depth limit evicts the oldest undo snapshot.
        let mut depth = PaintHistory::new(2, 1_000_000).expect("depth");
        let mut c = transparent_canvas(2, 2);
        let s0 = c.clone();
        depth.record(&c).expect("s0");
        c.clear([0.1, 0.0, 0.0, 1.0]).expect("s1");
        let s1 = c.clone();
        depth.record(&c).expect("s1");
        c.clear([0.2, 0.0, 0.0, 1.0]).expect("s2");
        let s2 = c.clone();
        depth.record(&c).expect("s2");
        assert_eq!(depth.undo_depth(), 2);
        assert!(depth.undo(&mut c).expect("restore s2"));
        assert_eq!(c, s2);
        assert!(depth.undo(&mut c).expect("restore s1"));
        assert_eq!(c, s1);
        assert!(!depth.undo(&mut c).expect("s0 evicted"));
        let _ = s0;

        // Invalid configuration.
        assert!(matches!(
            PaintHistory::new(0, 1024),
            Err(DccPaintError::InvalidHistory { .. })
        ));
        assert!(matches!(
            PaintHistory::new(MAX_HISTORY_SNAPSHOTS + 1, 1024),
            Err(DccPaintError::LimitExceeded { .. })
        ));
        assert!(matches!(
            PaintHistory::new(1, 0),
            Err(DccPaintError::InvalidHistory { .. })
        ));
        assert!(matches!(
            PaintHistory::new(1, MAX_HISTORY_BYTES + 1),
            Err(DccPaintError::LimitExceeded { .. })
        ));
    }

    #[test]
    fn history_memory_limits_atomicity_and_corruption() {
        // 4x4 canvas snapshot = 16 * 16 = 256 bytes.
        let mut canvas = transparent_canvas(4, 4);
        let mut history = PaintHistory::new(2, 512).expect("history");
        let state_a = canvas.clone();
        history.record(&canvas).expect("record a");
        canvas.clear([1.0, 0.0, 0.0, 1.0]).expect("paint b");
        let state_b = canvas.clone();
        history.record(&canvas).expect("record b");
        assert_eq!(history.memory_bytes(), 512);
        canvas.clear([0.0, 0.0, 1.0, 1.0]).expect("paint c");
        assert!(history.undo(&mut canvas).expect("undo"));
        assert_eq!(canvas, state_b);
        assert_eq!(history.redo_depth(), 1);

        // Oversized snapshot push fails without clearing redo or changing bytes.
        let mut big = transparent_canvas(8, 8);
        let big_snapshot = PaintSnapshot::from_canvas(&big).expect("big snapshot");
        assert_eq!(big_snapshot.bytes_len(), 1024);
        let undo_before = history.undo_depth();
        let redo_before = history.redo_depth();
        let bytes_before = history.memory_bytes();
        assert!(matches!(
            history.push(big_snapshot),
            Err(DccPaintError::LimitExceeded { .. })
        ));
        assert_eq!(history.undo_depth(), undo_before);
        assert_eq!(history.redo_depth(), redo_before);
        assert_eq!(history.memory_bytes(), bytes_before);

        // A record that exceeds max_bytes fails without mutating history.
        let mut tiny_history = PaintHistory::new(2, 256).expect("tiny");
        assert!(matches!(
            tiny_history.record(&big),
            Err(DccPaintError::LimitExceeded { .. })
        ));
        assert_eq!(tiny_history.undo_depth(), 0);
        assert_eq!(tiny_history.memory_bytes(), 0);
        tiny_history.record(&canvas).expect("4x4 fits");
        assert_eq!(tiny_history.memory_bytes(), 256);
        big.clear([0.5, 0.5, 0.5, 1.0]).expect("clear big");

        // Corrupted canvas errors in undo/redo without mutating history or canvas.
        let mut corrupt = state_a.clone();
        corrupt.pixels[0][0] = f32::NAN;
        let undo_depth = history.undo_depth();
        let redo_depth = history.redo_depth();
        let memory = history.memory_bytes();
        assert!(matches!(
            history.undo(&mut corrupt),
            Err(DccPaintError::NonFinite { .. })
        ));
        assert!(corrupt.pixels[0][0].is_nan());
        assert_eq!(history.undo_depth(), undo_depth);
        assert_eq!(history.redo_depth(), redo_depth);
        assert_eq!(history.memory_bytes(), memory);
        assert!(matches!(
            history.redo(&mut corrupt),
            Err(DccPaintError::NonFinite { .. })
        ));
        assert_eq!(history.redo_depth(), redo_depth);

        // Default history is usable and clear drops everything.
        let mut default_history = PaintHistory::default();
        default_history.record(&state_a).expect("default record");
        assert_eq!(default_history.undo_depth(), 1);
        default_history.clear();
        assert_eq!(default_history.undo_depth(), 0);
        assert_eq!(default_history.memory_bytes(), 0);
    }

    #[test]
    fn ogon_roundtrip_and_basic_validation() {
        let mut pixels = Vec::new();
        for y in 0..3_u32 {
            for x in 0..4_u32 {
                pixels.push([
                    x as f32 / 3.0,
                    y as f32 / 2.0,
                    ((x + y) % 5) as f32 / 5.0,
                    1.0,
                ]);
            }
        }
        let canvas = PaintCanvas::new(4, 3, pixels).expect("canvas");
        let mut layer = PaintLayer::new("Слой — тест", canvas).expect("layer");
        layer.opacity = 0.75;
        layer.visible = false;
        let text = layer.to_ogon_string().expect("ogon");
        assert_eq!(text, layer.to_ogon_string().expect("ogon 2"));
        assert!(text.contains(PAINT_LAYER_OGON_FORMAT));
        assert!(text.contains("@PaintLayer layer"));
        assert!(text.contains("BASE64:"));
        let parsed = PaintLayer::from_ogon_string(&text).expect("parse");
        assert_eq!(parsed, layer);
        assert_eq!(parsed.to_ogon_string().expect("reserialize"), text);

        // Name/opacity validation.
        let base_canvas = PaintCanvas::new_filled(2, 2, [0.5; 4]).expect("base");
        assert!(matches!(
            PaintLayer::new("", base_canvas.clone()),
            Err(DccPaintError::InvalidLayer { .. })
        ));
        assert!(matches!(
            PaintLayer::new("bad\nname", base_canvas.clone()),
            Err(DccPaintError::InvalidLayer { .. })
        ));
        assert!(matches!(
            PaintLayer::new("x".repeat(MAX_PAINT_LAYER_NAME_BYTES + 1), base_canvas),
            Err(DccPaintError::LimitExceeded { .. })
        ));
        let mut bad_opacity = PaintLayer::new("ok", transparent_canvas(2, 2)).expect("ok");
        bad_opacity.opacity = 1.5;
        assert!(matches!(
            bad_opacity.to_ogon_string(),
            Err(DccPaintError::InvalidLayer { .. })
        ));
        bad_opacity.opacity = f32::NAN;
        assert!(matches!(
            bad_opacity.to_ogon_string(),
            Err(DccPaintError::NonFinite { .. })
        ));

        // JSON/empty rejection.
        for bad in ["", "   ", "{\"format\":\"3tone.ga.dcc.paint_layer\"}", "[]"] {
            assert!(matches!(
                PaintLayer::from_ogon_string(bad),
                Err(DccPaintError::InvalidOgon { .. })
            ));
        }
        assert!(matches!(
            PaintLayer::from_ogon_string(&" ".repeat(MAX_PAINT_OGON_BYTES + 1)),
            Err(DccPaintError::LimitExceeded { .. })
        ));
        assert!(PaintLayer::from_ogon_string(
            &text.replace(PAINT_LAYER_OGON_FORMAT, "3tone.ga.dcc.wrong")
        )
        .is_err());
        assert!(
            PaintLayer::from_ogon_string(&text.replace("@PaintLayer layer", "@Other layer"))
                .is_err()
        );
        assert!(PaintLayer::from_ogon_string(&text.replace("rgba32f-le", "rgba8")).is_err());
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Large deterministic test scenario preserves ordered setup/rejection checks.
    fn ogon_strictness_and_corrupt_payloads() {
        let mut pixels = Vec::new();
        for y in 0..3_u32 {
            for x in 0..4_u32 {
                pixels.push([
                    x as f32 / 3.0,
                    y as f32 / 2.0,
                    ((x + y) % 5) as f32 / 5.0,
                    1.0,
                ]);
            }
        }
        let canvas = PaintCanvas::new(4, 3, pixels).expect("canvas");
        let mut layer = PaintLayer::new("??> ??? ?? ?'????'", canvas).expect("layer");
        layer.opacity = 0.75;
        layer.visible = false;
        let text = layer.to_ogon_string().expect("ogon");

        // Build structured corrupt documents through the OGON API.
        let doc = OgonDocument::parse(&text).expect("doc");
        let corrupt_cases: Vec<OgonDocument> = vec![
            {
                let mut d = doc.clone();
                d.metadata
                    .custom
                    .insert("format".to_owned(), "bad".to_owned());
                d
            },
            {
                let mut d = doc.clone();
                d.metadata
                    .custom
                    .insert("schema".to_owned(), "2".to_owned());
                d
            },
            {
                let mut d = doc.clone();
                d.metadata.author = Some("someone".to_owned());
                d
            },
            {
                let mut d = doc.clone();
                d.metadata.custom.insert("extra".to_owned(), "1".to_owned());
                d
            },
            {
                let mut d = doc.clone();
                if let Some(node) = d.graph.nodes.first_mut() {
                    node.type_name = "Other".to_owned();
                }
                d
            },
            {
                let mut d = doc.clone();
                if let Some(node) = d.graph.nodes.first_mut() {
                    node.tags.push("tag".to_owned());
                }
                d
            },
            {
                let mut d = doc.clone();
                if let Some(node) = d.graph.nodes.first_mut() {
                    node.attributes.remove("encoding");
                }
                d
            },
            {
                let mut d = doc.clone();
                if let Some(node) = d.graph.nodes.first_mut() {
                    node.attributes
                        .insert("extra".to_owned(), OgonValue::Int(1));
                }
                d
            },
            {
                let mut d = doc.clone();
                if let Some(node) = d.graph.nodes.first_mut() {
                    node.attributes
                        .insert("opacity".to_owned(), OgonValue::Int(1));
                }
                d
            },
            {
                let mut d = doc.clone();
                if let Some(node) = d.graph.nodes.first_mut() {
                    node.attributes
                        .insert("width".to_owned(), OgonValue::Int(5));
                }
                d
            },
            {
                let mut d = doc.clone();
                if let Some(node) = d.graph.nodes.first_mut() {
                    node.attributes
                        .insert("pixels".to_owned(), OgonValue::Base64(vec![0; 16]));
                }
                d
            },
            {
                let mut d = doc.clone();
                d.graph
                    .add_node(OgonNode::new("Extra", "extra"))
                    .expect("extra node");
                d
            },
            {
                let mut d = doc.clone();
                d.graph.data_blocks.insert(
                    "block".to_owned(),
                    OgonValue::Object(std::collections::BTreeMap::new()),
                );
                d
            },
        ];
        for (index, bad_doc) in corrupt_cases.into_iter().enumerate() {
            let bad_text = bad_doc.to_ogon().expect("serialize corrupt doc");
            let err = PaintLayer::from_ogon_string(&bad_text)
                .expect_err(&format!("corrupt case {index} must fail"));
            assert!(
                matches!(
                    err,
                    DccPaintError::InvalidOgon { .. }
                        | DccPaintError::InvalidLayer { .. }
                        | DccPaintError::InvalidSize { .. }
                ),
                "unexpected error variant for case {index}"
            );
        }

        // Non-finite/out-of-range pixels inside the Base64 payload.
        for (raw_value, expect_non_finite) in [(f32::NAN, true), (1.5, false)] {
            let raw: Vec<u8> = raw_value.to_le_bytes().repeat(4);
            let mut d = doc.clone();
            if let Some(node) = d.graph.nodes.first_mut() {
                node.attributes
                    .insert("name".to_owned(), OgonValue::String("1x1".to_owned()));
                node.attributes
                    .insert("width".to_owned(), OgonValue::Int(1));
                node.attributes
                    .insert("height".to_owned(), OgonValue::Int(1));
                node.attributes
                    .insert("pixels".to_owned(), OgonValue::Base64(raw));
            }
            let bad_text = d.to_ogon().expect("serialize bad pixels");
            let err = PaintLayer::from_ogon_string(&bad_text).expect_err("bad pixel must fail");
            if expect_non_finite {
                assert!(matches!(err, DccPaintError::NonFinite { .. }));
            } else {
                assert!(matches!(err, DccPaintError::InvalidCanvas { .. }));
            }
        }
    }

    #[test]
    fn ogon_pixel_byte_limit_is_enforced() {
        let canvas = PaintCanvas::new(513, 512, vec![[0.0; 4]; 513 * 512]).expect("large canvas");
        let layer = PaintLayer::new("large", canvas).expect("large layer");
        assert!(matches!(
            layer.to_ogon_string(),
            Err(DccPaintError::LimitExceeded { .. })
        ));
        // 512x512 is exactly the 4 MiB raw pixel limit and still encodes.
        let max_canvas = PaintCanvas::new(512, 512, vec![[0.25, 0.5, 0.75, 1.0]; 512 * 512])
            .expect("max canvas");
        let max_layer = PaintLayer::new("max", max_canvas).expect("max layer");
        let text = max_layer.to_ogon_string().expect("max ogon");
        assert!(text.len() <= MAX_PAINT_OGON_BYTES);
        let parsed = PaintLayer::from_ogon_string(&text).expect("max parse");
        assert_eq!(parsed, max_layer);
    }

    #[test]
    fn png_export_save_roundtrip_and_cleanup() {
        let mut pixels = Vec::new();
        for y in 0..6_u32 {
            for x in 0..8_u32 {
                pixels.push([
                    x as f32 / 7.0,
                    y as f32 / 5.0,
                    ((x * 3 + y * 5) % 11) as f32 / 10.0,
                    if (x + y) % 2 == 0 { 1.0 } else { 0.5 },
                ]);
            }
        }
        let canvas = PaintCanvas::new(8, 6, pixels).expect("canvas");
        let texture = canvas.to_texture().expect("texture");
        let png = canvas.export_png().expect("export");
        assert_eq!(png, canvas.export_png().expect("export 2"));
        let decoded = image::decode_png(&png).expect("decode");
        assert_eq!(decoded.width, 8);
        assert_eq!(decoded.height, 6);
        assert_eq!(decoded.rgba8, texture.rgba8);

        let dir = temp_dir("png");
        let path = dir.join("layer.png");
        canvas.save_png(&path).expect("save");
        let bytes = fs::read(&path).expect("read");
        assert_eq!(bytes, png);
        let entries: Vec<_> = fs::read_dir(&dir)
            .expect("read_dir")
            .map(|entry| entry.expect("entry").file_name())
            .collect();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0], "layer.png");

        // Overwrite existing destination atomically and clean temp files.
        let mut updated = canvas.clone();
        updated.clear([0.5, 0.25, 0.75, 1.0]).expect("clear");
        updated.save_png(&path).expect("save overwrite");
        let bytes2 = fs::read(&path).expect("read 2");
        let decoded2 = image::decode_png(&bytes2).expect("decode 2");
        assert_eq!(decoded2.rgba8, updated.to_texture().expect("tex 2").rgba8);
        let entries2: Vec<_> = fs::read_dir(&dir)
            .expect("read_dir 2")
            .map(|entry| entry.expect("entry 2").file_name())
            .collect();
        assert_eq!(entries2.len(), 1);

        // Nonexistent parent directory is a typed I/O error.
        let missing = dir.join("missing").join("layer.png");
        assert!(matches!(
            canvas.save_png(&missing),
            Err(DccPaintError::Io(_))
        ));

        // Corrupted canvas is rejected before writing anything.
        let mut corrupt = canvas.clone();
        corrupt.pixels[0][0] = f32::NAN;
        assert!(matches!(
            corrupt.export_png(),
            Err(DccPaintError::NonFinite { .. })
        ));
        assert!(matches!(
            corrupt.save_png(&path),
            Err(DccPaintError::NonFinite { .. })
        ));

        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }
}
