//! Deterministic headless software rasterizer for [`UiDrawList`].
//!
//! This module turns the backend-independent draw list produced by `ui_core` into
//! an RGBA8 pixel buffer ([`UiSurface`]) or a [`TextureAsset`]. It is intended for
//! headless tests, screenshots, and as a reference implementation for the future
//! GPU UI adapter; it has no platform or renderer dependencies.
//!
//! # Color storage and blending
//! - [`UiSurface`] stores **straight (non-premultiplied) RGBA8** pixels in row-major
//!   order for direct texture/PNG export.
//! - Blending is performed in **premultiplied** floating point. For a source
//!   straight color `src_rgb` in `0..=1` and source alpha `src_a` in `0..=1`:
//!   `src_rgb_premul = src_rgb * src_a`, and the destination (straight RGBA8)
//!   pixel is converted on the fly to premultiplied `dst_rgb * dst_a`, `dst_a`:
//!   - `dst_rgb_premul_out = src_rgb * src_a + dst_rgb * dst_a * (1 - src_a)`
//!   - `dst_a_out = src_a + dst_a * (1 - src_a)`
//!
//!   The result is converted back to straight RGBA8:
//!   `rgb_out = dst_rgb_premul_out / dst_a_out` (or `0` when `dst_a_out == 0`)
//!   and `a_out = dst_a_out`.
//! - Quantization to 8 bits uses `round(value * 255)` (half away from zero),
//!   clamped to `0..=255`, separately for each channel after every blend step.
//!   A pixel with zero destination alpha contributes no color; its stored RGB is
//!   ignored for blending and the result is canonical `[0, 0, 0, 0]` when the
//!   blended alpha is zero. Zero-alpha source pixels leave the destination
//!   untouched.
//! - The interpolation of vertex colors is linear in *straight* RGBA space; the
//!   premultiplication happens after interpolation, immediately before blending.
//!
//! # Shaders and atlas sampling
//! - [`UiShader::Rect`] fills with the interpolated vertex color. The batch atlas
//!   id and vertex UVs are ignored; no atlas is required.
//! - [`UiShader::Text`] samples `batch.atlas_id` from the supplied atlas map,
//!   multiplies the interpolated vertex RGB by the sampled texel RGB (both
//!   straight), and multiplies the vertex alpha by the sampled texel alpha
//!   (`coverage = texel.a / 255`). For `FontAtlas` textures the texel RGB is
//!   white, so this equals tinting by the vertex color.
//! - [`UiShader::Sdf`] uses the exact same atlas/coverage path as
//!   [`UiShader::Text`]: sampled alpha acts as coverage and sampled RGB modulates
//!   the vertex color. There is no separate distance-field evaluation; missing
//!   atlases are rejected with [`UiRenderError::MissingAtlas`].
//! - Atlas sampling is **bilinear with clamp-to-edge**. UVs are clamped to
//!   `[0, 1]`, mapped to texel-center space `u * width - 0.5`,
//!   `v * height - 0.5`, and the four nearest texels are interpolated with
//!   out-of-range taps clamped to the edge texels. Texel centers are therefore
//!   at `(i + 0.5) / width`, `(j + 0.5) / height`, which makes an integer-sized
//!   quad with UV `0..=1` sample texels 1:1.
//! - Missing atlases for `Text` and `Sdf` batches return
//!   [`UiRenderError::MissingAtlas`] before any pixel is written.
//!
//! # Geometry, coverage, and ordering
//! - Batches are processed strictly in `list.batches` order. Overlapping
//!   geometry from later batches and later triangles overwrites/blends over
//!   earlier results, so submission order is preserved.
//! - Each batch's `scissor` is in physical pixels. Its bounds are validated
//!   (non-finite or inverted rectangles are [`UiRenderError::InvalidClip`]) and
//!   rounded outward to whole pixel cells (`floor(min)`, `ceil(max)`), then
//!   intersected with the surface bounds. An empty or completely out-of-surface
//!   clip skips the batch; pixels outside the effective clip are never modified.
//! - Indices are consumed in groups of three (`u32` triples). A batch whose index
//!   count is not a multiple of three is [`UiRenderError::InvalidBatch`]; every
//!   index must be within that batch's vertex array (otherwise
//!   [`UiRenderError::InvalidIndex`]); every vertex position and UV must be
//!   finite (otherwise [`UiRenderError::NonFiniteGeometry`]).
//! - A pixel is sampled at its center `(x + 0.5, y + 0.5)`. A triangle covers the
//!   center when all edge functions are non-negative (after normalizing the
//!   triangle to positive signed area, which accepts either winding). Centers
//!   exactly on an edge are accepted only for **top-left** edges (horizontal
//!   edges pointing in `+x`, and upward edges with `dy < 0` in the y-down pixel
//!   coordinate system). This guarantees that shared edges between adjacent
//!   triangles cover every pixel exactly once: no holes and no double blending.
//! - Zero-area (degenerate) triangles are skipped silently. Attribute
//!   interpolation is barycentric in `f64`; no heap allocation occurs per pixel
//!   or per triangle.
//!
//! # Validation and limits
//! - The whole draw list is validated before any pixel is modified, so an error
//!   leaves the surface byte-for-byte unchanged.
//! - Surface width and height must be in `1..=4096`, the pixel count must not
//!   exceed [`MAX_SURFACE_PIXELS`] (`8_388_608`, enough for 4K UHD), and all
//!   byte-size arithmetic is checked.
//! - The rasterizer is deterministic: identical inputs always produce identical
//!   output bytes, with no threads, randomness, or time dependence.

use std::collections::BTreeMap;
use std::fmt;

use crate::assets::{AssetError, TextureAsset};
use crate::ui_core::{ClipRect, Color, UiBatch, UiDrawList, UiError, UiShader, UiVertex};

/// Maximum supported surface width and height in pixels.
pub const MAX_SURFACE_DIMENSION: u32 = 4_096;

/// Maximum supported surface pixel count (32 MiB of RGBA8 data).
///
/// This allows 4K UHD (`3840x2160`) and `4096x2048` surfaces while rejecting
/// pathological allocations such as `4096x4096`.
pub const MAX_SURFACE_PIXELS: usize = 8_388_608;

/// Maximum supported surface byte length derived from [`MAX_SURFACE_PIXELS`].
pub const MAX_SURFACE_BYTES: usize = MAX_SURFACE_PIXELS * 4;

/// Defensive cap for batches accepted by the software renderer.
pub const MAX_RENDER_BATCHES: usize = 16_384;
/// Defensive cap for total vertices accepted by the software renderer.
pub const MAX_RENDER_VERTICES: usize = 262_144;
/// Defensive cap for total indices accepted by the software renderer.
pub const MAX_RENDER_INDICES: usize = 524_288;
/// Defensive cap for atlas width/height accepted by the software renderer.
pub const MAX_RENDER_ATLAS_DIM: u32 = 4_096;
/// Defensive cap for atlas pixel count accepted by the software renderer.
pub const MAX_RENDER_ATLAS_PIXELS: usize = 4_194_304;

/// Typed errors produced by the software UI renderer.
#[derive(Debug)]
pub enum UiRenderError {
    /// Surface width or height was zero or larger than [`MAX_SURFACE_DIMENSION`].
    InvalidSurfaceSize {
        /// Requested width.
        width: u32,
        /// Requested height.
        height: u32,
    },
    /// Pixel buffer length did not match the requested surface dimensions.
    InvalidSurfaceData {
        /// Expected byte length (`width * height * 4`).
        expected: usize,
        /// Supplied byte length.
        actual: usize,
    },
    /// A renderer limit or checked size computation was exceeded.
    LimitExceeded {
        /// Which limit was exceeded.
        what: &'static str,
        /// Enforced limit.
        limit: usize,
    },
    /// A `Text` or `Sdf` batch referenced an atlas id not present in the atlas map.
    MissingAtlas(u32),
    /// A batch was structurally malformed (for example, indices are not triples).
    InvalidBatch {
        /// Zero-based batch index.
        batch: usize,
        /// Static description of the violated batch invariant.
        reason: &'static str,
    },
    /// A batch index referenced a vertex outside `batch.vertices`.
    InvalidIndex {
        /// Zero-based batch index.
        batch: usize,
        /// Offending index value.
        index: u32,
        /// Number of vertices in the batch.
        vertex_count: usize,
    },
    /// A vertex contained a NaN or infinite position or UV coordinate.
    NonFiniteGeometry {
        /// Zero-based batch index.
        batch: usize,
        /// Zero-based vertex index within the batch.
        vertex: usize,
    },
    /// A batch scissor rectangle was non-finite or inverted.
    InvalidClip {
        /// Zero-based batch index.
        batch: usize,
    },
    /// Texture creation or conversion failed.
    Texture(AssetError),
    /// Underlying UI core error.
    Ui(UiError),
}

impl fmt::Display for UiRenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSurfaceSize { width, height } => write!(
                f,
                "недопустимый размер поверхности UI {width}x{height}: размеры должны быть в диапазоне 1..={MAX_SURFACE_DIMENSION}"
            ),
            Self::InvalidSurfaceData { expected, actual } => write!(
                f,
                "недопустимые пиксельные данные поверхности UI: ожидалось {expected} байт, получено {actual}"
            ),
            Self::LimitExceeded { what, limit } => {
                write!(f, "превышен лимит рендера UI: {what} (лимит {limit})")
            }
            Self::MissingAtlas(id) => write!(f, "отсутствует атлас UI {id}"),
            Self::InvalidBatch { batch, reason } => {
                write!(f, "недопустимый пакет UI {batch}: {reason}")
            }
            Self::InvalidIndex {
                batch,
                index,
                vertex_count,
            } => write!(
                f,
                "индекс {index} пакета UI {batch} вне диапазона для {vertex_count} вершин"
            ),
            Self::NonFiniteGeometry { batch, vertex } => write!(
                f,
                "нечисловая геометрия UI в пакете {batch}, вершина {vertex}"
            ),
            Self::InvalidClip { batch } => {
                write!(f, "недопустимый прямоугольник отсечения UI в пакете {batch}")
            }
            Self::Texture(error) => write!(f, "ошибка текстуры UI: {error}"),
            Self::Ui(error) => write!(f, "ошибка ядра UI: {error}"),
        }
    }
}

impl std::error::Error for UiRenderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Texture(error) => Some(error),
            Self::Ui(error) => Some(error),
            Self::InvalidSurfaceSize { .. }
            | Self::InvalidSurfaceData { .. }
            | Self::LimitExceeded { .. }
            | Self::MissingAtlas(_)
            | Self::InvalidBatch { .. }
            | Self::InvalidIndex { .. }
            | Self::NonFiniteGeometry { .. }
            | Self::InvalidClip { .. } => None,
        }
    }
}

impl From<AssetError> for UiRenderError {
    fn from(value: AssetError) -> Self {
        Self::Texture(value)
    }
}

impl From<UiError> for UiRenderError {
    fn from(value: UiError) -> Self {
        Self::Ui(value)
    }
}

/// Straight-alpha RGBA8 CPU surface rendered by the software UI renderer.
///
/// Pixels are stored row-major (`y * width + x`) as four bytes per pixel. Use
/// [`UiSurface::new`] or [`UiSurface::from_rgba8`] to construct a validated
/// surface; raw dimensions and storage are private so the size invariant always
/// holds.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UiSurface {
    width: u32,
    height: u32,
    rgba8: Vec<u8>,
}

impl UiSurface {
    /// Create a transparent-black surface with validated dimensions.
    ///
    /// Width and height must be in `1..=MAX_SURFACE_DIMENSION` and the total
    /// pixel count must not exceed [`MAX_SURFACE_PIXELS`].
    pub fn new(width: u32, height: u32) -> Result<Self, UiRenderError> {
        let byte_len = surface_byte_len(width, height)?;
        Ok(Self {
            width,
            height,
            rgba8: vec![0_u8; byte_len],
        })
    }

    /// Create a surface from existing straight RGBA8 data.
    ///
    /// Dimensions are validated exactly as in [`UiSurface::new`], and
    /// `rgba8.len()` must equal `width * height * 4`.
    pub fn from_rgba8(width: u32, height: u32, rgba8: Vec<u8>) -> Result<Self, UiRenderError> {
        let byte_len = surface_byte_len(width, height)?;
        if rgba8.len() != byte_len {
            return Err(UiRenderError::InvalidSurfaceData {
                expected: byte_len,
                actual: rgba8.len(),
            });
        }
        Ok(Self {
            width,
            height,
            rgba8,
        })
    }

    /// Width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Borrow the straight-alpha RGBA8 pixel buffer.
    #[must_use]
    pub fn rgba8(&self) -> &[u8] {
        &self.rgba8
    }

    /// Consume the surface and return its straight-alpha RGBA8 pixel buffer.
    #[must_use]
    pub fn into_rgba8(self) -> Vec<u8> {
        self.rgba8
    }

    /// Fill every pixel with `color` (stored verbatim as straight RGBA8).
    pub fn clear(&mut self, color: [u8; 4]) {
        for pixel in self.rgba8.chunks_exact_mut(4) {
            pixel.copy_from_slice(&color);
        }
    }

    /// Read one pixel as straight RGBA8, or `None` when out of bounds.
    #[must_use]
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        let offset = pixel_offset(self.width, self.height, x, y)?;
        let end = offset.checked_add(4)?;
        match self.rgba8.get(offset..end) {
            Some(&[r, g, b, a]) => Some([r, g, b, a]),
            _ => None,
        }
    }

    /// Convert the surface into a validated [`TextureAsset`].
    pub fn to_texture(&self) -> Result<TextureAsset, UiRenderError> {
        TextureAsset::new(self.width, self.height, self.rgba8.clone())
            .map_err(UiRenderError::Texture)
    }
}

fn surface_byte_len(width: u32, height: u32) -> Result<usize, UiRenderError> {
    if width == 0 || height == 0 || width > MAX_SURFACE_DIMENSION || height > MAX_SURFACE_DIMENSION
    {
        return Err(UiRenderError::InvalidSurfaceSize { width, height });
    }
    let pixel_limit_error = UiRenderError::LimitExceeded {
        what: "surface pixels",
        limit: MAX_SURFACE_PIXELS,
    };
    let width_usize = usize::try_from(width).map_err(|_| pixel_limit_error)?;
    let height_usize = usize::try_from(height).map_err(|_| UiRenderError::LimitExceeded {
        what: "surface pixels",
        limit: MAX_SURFACE_PIXELS,
    })?;
    let pixels = width_usize
        .checked_mul(height_usize)
        .ok_or(UiRenderError::LimitExceeded {
            what: "surface pixels",
            limit: MAX_SURFACE_PIXELS,
        })?;
    if pixels > MAX_SURFACE_PIXELS {
        return Err(UiRenderError::LimitExceeded {
            what: "surface pixels",
            limit: MAX_SURFACE_PIXELS,
        });
    }
    pixels.checked_mul(4).ok_or(UiRenderError::LimitExceeded {
        what: "surface bytes",
        limit: MAX_SURFACE_BYTES,
    })
}

fn pixel_offset(width: u32, height: u32, x: u32, y: u32) -> Option<usize> {
    if x >= width || y >= height {
        return None;
    }
    let width_usize = usize::try_from(width).ok()?;
    let x_usize = usize::try_from(x).ok()?;
    let y_usize = usize::try_from(y).ok()?;
    y_usize
        .checked_mul(width_usize)?
        .checked_add(x_usize)?
        .checked_mul(4)
}

/// Render `list` onto `surface` using the supplied atlas map.
///
/// The surface is not cleared; geometry is blended over existing pixels in
/// strict batch order. The entire list is validated before any pixel is written,
/// so errors leave `surface` unchanged.
pub fn render_draw_list(
    surface: &mut UiSurface,
    list: &UiDrawList,
    atlases: &BTreeMap<u32, TextureAsset>,
) -> Result<(), UiRenderError> {
    validate_draw_list(list, atlases)?;
    let width = surface.width;
    let height = surface.height;
    for batch in &list.batches {
        let Some(clip) = resolve_clip(batch.scissor, width, height) else {
            continue;
        };
        let atlas = match batch.shader {
            UiShader::Rect => None,
            UiShader::Text | UiShader::Sdf => match atlases.get(&batch.atlas_id) {
                Some(texture) => Some(texture),
                // Validation guarantees presence for Text/Sdf; skip defensively.
                None => continue,
            },
        };
        for triangle in batch.indices.chunks_exact(3) {
            let v0 = vertex_for_index(batch, triangle[0]);
            let v1 = vertex_for_index(batch, triangle[1]);
            let v2 = vertex_for_index(batch, triangle[2]);
            if let (Some(v0), Some(v1), Some(v2)) = (v0, v1, v2) {
                rasterize_triangle(surface, batch.shader, atlas, clip, [*v0, *v1, *v2]);
            }
        }
    }
    Ok(())
}

/// Render `list` into a new surface and return it as a [`TextureAsset`].
///
/// The new surface starts filled with `clear` (straight RGBA8) and is then
/// rendered with [`render_draw_list`].
pub fn render_to_texture(
    list: &UiDrawList,
    width: u32,
    height: u32,
    atlases: &BTreeMap<u32, TextureAsset>,
    clear: [u8; 4],
) -> Result<TextureAsset, UiRenderError> {
    let mut surface = UiSurface::new(width, height)?;
    surface.clear(clear);
    render_draw_list(&mut surface, list, atlases)?;
    surface.to_texture()
}

fn vertex_for_index(batch: &UiBatch, index: u32) -> Option<&UiVertex> {
    let index = usize::try_from(index).ok()?;
    batch.vertices.get(index)
}

fn validate_atlas_texture(texture: &TextureAsset) -> Result<(), UiRenderError> {
    if texture.width == 0
        || texture.height == 0
        || texture.width > MAX_RENDER_ATLAS_DIM
        || texture.height > MAX_RENDER_ATLAS_DIM
    {
        return Err(UiRenderError::InvalidBatch {
            batch: 0,
            reason: "atlas texture dimensions are invalid",
        });
    }
    let pixels = (texture.width as usize)
        .checked_mul(texture.height as usize)
        .ok_or(UiRenderError::LimitExceeded {
            what: "atlas pixels",
            limit: MAX_RENDER_ATLAS_PIXELS,
        })?;
    if pixels > MAX_RENDER_ATLAS_PIXELS {
        return Err(UiRenderError::LimitExceeded {
            what: "atlas pixels",
            limit: MAX_RENDER_ATLAS_PIXELS,
        });
    }
    let expected = pixels.checked_mul(4).ok_or(UiRenderError::LimitExceeded {
        what: "atlas bytes",
        limit: MAX_RENDER_ATLAS_PIXELS.saturating_mul(4),
    })?;
    if texture.rgba8.len() != expected {
        return Err(UiRenderError::InvalidBatch {
            batch: 0,
            reason: "atlas texture data length mismatch",
        });
    }
    Ok(())
}

fn validate_draw_list(
    list: &UiDrawList,
    atlases: &BTreeMap<u32, TextureAsset>,
) -> Result<(), UiRenderError> {
    if list.batches.len() > MAX_RENDER_BATCHES {
        return Err(UiRenderError::LimitExceeded {
            what: "batches",
            limit: MAX_RENDER_BATCHES,
        });
    }
    let mut total_vertices: usize = 0;
    let mut total_indices: usize = 0;
    for atlas in atlases.values() {
        validate_atlas_texture(atlas)?;
    }
    for (batch_index, batch) in list.batches.iter().enumerate() {
        validate_clip(batch.scissor, batch_index)?;
        let vertex_count =
            u32::try_from(batch.vertices.len()).map_err(|_| UiRenderError::InvalidBatch {
                batch: batch_index,
                reason: "vertex count exceeds u32 index space",
            })?;
        total_vertices = total_vertices.checked_add(batch.vertices.len()).ok_or(
            UiRenderError::LimitExceeded {
                what: "vertices",
                limit: MAX_RENDER_VERTICES,
            },
        )?;
        if total_vertices > MAX_RENDER_VERTICES {
            return Err(UiRenderError::LimitExceeded {
                what: "vertices",
                limit: MAX_RENDER_VERTICES,
            });
        }
        total_indices =
            total_indices
                .checked_add(batch.indices.len())
                .ok_or(UiRenderError::LimitExceeded {
                    what: "indices",
                    limit: MAX_RENDER_INDICES,
                })?;
        if total_indices > MAX_RENDER_INDICES {
            return Err(UiRenderError::LimitExceeded {
                what: "indices",
                limit: MAX_RENDER_INDICES,
            });
        }
        for (vertex_index, vertex) in batch.vertices.iter().enumerate() {
            if !vertex.pos.x.is_finite()
                || !vertex.pos.y.is_finite()
                || !vertex.uv.x.is_finite()
                || !vertex.uv.y.is_finite()
            {
                return Err(UiRenderError::NonFiniteGeometry {
                    batch: batch_index,
                    vertex: vertex_index,
                });
            }
        }
        if batch.indices.len() % 3 != 0 {
            return Err(UiRenderError::InvalidBatch {
                batch: batch_index,
                reason: "index count must be a multiple of 3",
            });
        }
        for &index in &batch.indices {
            if index >= vertex_count {
                return Err(UiRenderError::InvalidIndex {
                    batch: batch_index,
                    index,
                    vertex_count: batch.vertices.len(),
                });
            }
        }
        match batch.shader {
            UiShader::Rect => {}
            UiShader::Text | UiShader::Sdf => {
                if !atlases.contains_key(&batch.atlas_id) {
                    return Err(UiRenderError::MissingAtlas(batch.atlas_id));
                }
            }
        }
    }
    Ok(())
}

fn validate_clip(scissor: Option<ClipRect>, batch: usize) -> Result<(), UiRenderError> {
    if let Some(clip) = scissor {
        let rect = clip.rect();
        let finite = rect.min.x.is_finite()
            && rect.min.y.is_finite()
            && rect.max.x.is_finite()
            && rect.max.y.is_finite();
        if !finite || rect.max.x < rect.min.x || rect.max.y < rect.min.y {
            return Err(UiRenderError::InvalidClip { batch });
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PixelClip {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

fn resolve_clip(scissor: Option<ClipRect>, width: u32, height: u32) -> Option<PixelClip> {
    let Some(clip) = scissor else {
        return Some(PixelClip {
            x0: 0,
            y0: 0,
            x1: width,
            y1: height,
        });
    };
    let rect = clip.rect();
    if rect.max.x <= rect.min.x || rect.max.y <= rect.min.y {
        return None;
    }
    let width_f = f64::from(width);
    let height_f = f64::from(height);
    let x0 = f64::from(rect.min.x).floor().clamp(0.0, width_f);
    let x1 = f64::from(rect.max.x).ceil().clamp(0.0, width_f);
    let y0 = f64::from(rect.min.y).floor().clamp(0.0, height_f);
    let y1 = f64::from(rect.max.y).ceil().clamp(0.0, height_f);
    if !x0.is_finite() || !x1.is_finite() || !y0.is_finite() || !y1.is_finite() {
        return None;
    }
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    Some(PixelClip {
        x0: x0 as u32,
        y0: y0 as u32,
        x1: x1 as u32,
        y1: y1 as u32,
    })
}

#[derive(Clone, Copy, Debug)]
struct Triangle {
    vertices: [UiVertex; 3],
    x: [f64; 3],
    y: [f64; 3],
    area: f64,
    top_left: [bool; 3],
}

fn edge(ax: f64, ay: f64, bx: f64, by: f64, px: f64, py: f64) -> f64 {
    (bx - ax) * (py - ay) - (by - ay) * (px - ax)
}

fn is_top_left(ax: f64, ay: f64, bx: f64, by: f64) -> bool {
    let dx = bx - ax;
    let dy = by - ay;
    dy < 0.0 || (dy == 0.0 && dx > 0.0)
}

fn edge_inside(value: f64, top_left: bool) -> bool {
    if top_left {
        value >= 0.0
    } else {
        value > 0.0
    }
}

fn setup_triangle(mut vertices: [UiVertex; 3]) -> Option<Triangle> {
    let mut x = [
        f64::from(vertices[0].pos.x),
        f64::from(vertices[1].pos.x),
        f64::from(vertices[2].pos.x),
    ];
    let mut y = [
        f64::from(vertices[0].pos.y),
        f64::from(vertices[1].pos.y),
        f64::from(vertices[2].pos.y),
    ];
    let mut area = edge(x[0], y[0], x[1], y[1], x[2], y[2]);
    if !area.is_finite() || area == 0.0 {
        return None;
    }
    if area < 0.0 {
        vertices.swap(1, 2);
        x.swap(1, 2);
        y.swap(1, 2);
        area = -area;
    }
    let top_left = [
        is_top_left(x[1], y[1], x[2], y[2]),
        is_top_left(x[2], y[2], x[0], y[0]),
        is_top_left(x[0], y[0], x[1], y[1]),
    ];
    Some(Triangle {
        vertices,
        x,
        y,
        area,
        top_left,
    })
}

fn rasterize_triangle(
    surface: &mut UiSurface,
    shader: UiShader,
    atlas: Option<&TextureAsset>,
    clip: PixelClip,
    vertices: [UiVertex; 3],
) {
    let Some(triangle) = setup_triangle(vertices) else {
        return;
    };
    let min_x = triangle.x[0].min(triangle.x[1]).min(triangle.x[2]);
    let max_x = triangle.x[0].max(triangle.x[1]).max(triangle.x[2]);
    let min_y = triangle.y[0].min(triangle.y[1]).min(triangle.y[2]);
    let max_y = triangle.y[0].max(triangle.y[1]).max(triangle.y[2]);
    let clip_x0 = f64::from(clip.x0);
    let clip_x1 = f64::from(clip.x1);
    let clip_y0 = f64::from(clip.y0);
    let clip_y1 = f64::from(clip.y1);
    let start_x = (min_x - 0.5).floor().max(clip_x0).min(clip_x1) as u32;
    let end_x = (max_x + 0.5).ceil().max(clip_x0).min(clip_x1) as u32;
    let start_y = (min_y - 0.5).floor().max(clip_y0).min(clip_y1) as u32;
    let end_y = (max_y + 0.5).ceil().max(clip_y0).min(clip_y1) as u32;
    if start_x >= end_x || start_y >= end_y {
        return;
    }
    for py_index in start_y..end_y {
        let py = f64::from(py_index) + 0.5;
        for px_index in start_x..end_x {
            let px = f64::from(px_index) + 0.5;
            let e0 = edge(
                triangle.x[1],
                triangle.y[1],
                triangle.x[2],
                triangle.y[2],
                px,
                py,
            );
            if !edge_inside(e0, triangle.top_left[0]) {
                continue;
            }
            let e1 = edge(
                triangle.x[2],
                triangle.y[2],
                triangle.x[0],
                triangle.y[0],
                px,
                py,
            );
            if !edge_inside(e1, triangle.top_left[1]) {
                continue;
            }
            let e2 = edge(
                triangle.x[0],
                triangle.y[0],
                triangle.x[1],
                triangle.y[1],
                px,
                py,
            );
            if !edge_inside(e2, triangle.top_left[2]) {
                continue;
            }
            let weights = [e0 / triangle.area, e1 / triangle.area, e2 / triangle.area];
            shade_pixel(
                surface,
                shader,
                atlas,
                px_index,
                py_index,
                &triangle.vertices,
                weights,
            );
        }
    }
}

fn shade_pixel(
    surface: &mut UiSurface,
    shader: UiShader,
    atlas: Option<&TextureAsset>,
    x: u32,
    y: u32,
    vertices: &[UiVertex; 3],
    weights: [f64; 3],
) {
    let color = interpolate_color(vertices, weights);
    let (src_rgb, src_a) = match shader {
        UiShader::Rect => ([color[0], color[1], color[2]], color[3]),
        UiShader::Text | UiShader::Sdf => {
            let Some(texture) = atlas else {
                return;
            };
            let uv = interpolate_uv(vertices, weights);
            let texel = sample_bilinear(texture, uv[0], uv[1]);
            let coverage = (texel[3] / 255.0).clamp(0.0, 1.0);
            if coverage <= 0.0 {
                return;
            }
            let rgb = [
                color[0] * (texel[0] / 255.0),
                color[1] * (texel[1] / 255.0),
                color[2] * (texel[2] / 255.0),
            ];
            (rgb, color[3] * coverage)
        }
    };
    if src_a <= 0.0 {
        return;
    }
    blend_pixel(surface, x, y, src_rgb, src_a);
}

fn interpolate_color(vertices: &[UiVertex; 3], weights: [f64; 3]) -> [f64; 4] {
    let channel = |select: fn(Color) -> u8| -> f64 {
        let value = f64::from(select(vertices[0].color)) * weights[0]
            + f64::from(select(vertices[1].color)) * weights[1]
            + f64::from(select(vertices[2].color)) * weights[2];
        (value / 255.0).clamp(0.0, 1.0)
    };
    [
        channel(|color| color.r),
        channel(|color| color.g),
        channel(|color| color.b),
        channel(|color| color.a),
    ]
}

fn interpolate_uv(vertices: &[UiVertex; 3], weights: [f64; 3]) -> [f64; 2] {
    [
        f64::from(vertices[0].uv.x) * weights[0]
            + f64::from(vertices[1].uv.x) * weights[1]
            + f64::from(vertices[2].uv.x) * weights[2],
        f64::from(vertices[0].uv.y) * weights[0]
            + f64::from(vertices[1].uv.y) * weights[1]
            + f64::from(vertices[2].uv.y) * weights[2],
    ]
}

fn sample_bilinear(texture: &TextureAsset, u: f64, v: f64) -> [f64; 4] {
    let width = f64::from(texture.width);
    let height = f64::from(texture.height);
    let scaled_u = u.clamp(0.0, 1.0) * width - 0.5;
    let scaled_v = v.clamp(0.0, 1.0) * height - 0.5;
    let floor_u = scaled_u.floor();
    let floor_v = scaled_v.floor();
    let tx = scaled_u - floor_u;
    let ty = scaled_v - floor_v;
    let max_x = i64::from(texture.width.saturating_sub(1));
    let max_y = i64::from(texture.height.saturating_sub(1));
    let raw_x = floor_u as i64;
    let raw_y = floor_v as i64;
    let x0 = raw_x.clamp(0, max_x);
    let x1 = (raw_x + 1).clamp(0, max_x);
    let y0 = raw_y.clamp(0, max_y);
    let y1 = (raw_y + 1).clamp(0, max_y);
    let c00 = texel(texture, x0, y0);
    let c10 = texel(texture, x1, y0);
    let c01 = texel(texture, x0, y1);
    let c11 = texel(texture, x1, y1);
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    let mut result = [0.0_f64; 4];
    for (channel, value) in result.iter_mut().enumerate() {
        *value = c00[channel] * w00 + c10[channel] * w10 + c01[channel] * w01 + c11[channel] * w11;
    }
    result
}

fn texel(texture: &TextureAsset, x: i64, y: i64) -> [f64; 4] {
    let Ok(x_usize) = usize::try_from(x) else {
        return [0.0; 4];
    };
    let Ok(y_usize) = usize::try_from(y) else {
        return [0.0; 4];
    };
    let Some(width) = usize::try_from(texture.width).ok() else {
        return [0.0; 4];
    };
    let Some(pixel) = y_usize
        .checked_mul(width)
        .and_then(|row| row.checked_add(x_usize))
    else {
        return [0.0; 4];
    };
    let Some(offset) = pixel.checked_mul(4) else {
        return [0.0; 4];
    };
    let Some(end) = offset.checked_add(4) else {
        return [0.0; 4];
    };
    match texture.rgba8.get(offset..end) {
        Some(&[r, g, b, a]) => [f64::from(r), f64::from(g), f64::from(b), f64::from(a)],
        _ => [0.0; 4],
    }
}

fn quantize_channel(value: f64) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn blend_pixel(surface: &mut UiSurface, x: u32, y: u32, src_rgb: [f64; 3], src_a: f64) {
    let Some(offset) = pixel_offset(surface.width, surface.height, x, y) else {
        return;
    };
    let Some(end) = offset.checked_add(4) else {
        return;
    };
    let Some(pixel) = surface.rgba8.get_mut(offset..end) else {
        return;
    };
    let destination = [pixel[0], pixel[1], pixel[2], pixel[3]];
    let blended = blend_straight(destination, src_rgb, src_a);
    pixel.copy_from_slice(&blended);
}

fn blend_straight(dst: [u8; 4], src_rgb: [f64; 3], src_a: f64) -> [u8; 4] {
    let source_a = src_a.clamp(0.0, 1.0);
    if source_a <= 0.0 {
        return dst;
    }
    let destination_a = f64::from(dst[3]) / 255.0;
    if destination_a <= 0.0 {
        return [
            quantize_channel(src_rgb[0]),
            quantize_channel(src_rgb[1]),
            quantize_channel(src_rgb[2]),
            quantize_channel(source_a),
        ];
    }
    let inverse_source = 1.0 - source_a;
    let out_a = source_a + destination_a * inverse_source;
    if out_a <= 0.0 {
        return [0, 0, 0, 0];
    }
    let destination_rgb = [
        f64::from(dst[0]) / 255.0,
        f64::from(dst[1]) / 255.0,
        f64::from(dst[2]) / 255.0,
    ];
    let mut out_rgb = [0.0_f64; 3];
    for (channel, value) in out_rgb.iter_mut().enumerate() {
        let premultiplied =
            src_rgb[channel] * source_a + destination_rgb[channel] * destination_a * inverse_source;
        *value = premultiplied / out_a;
    }
    [
        quantize_channel(out_rgb[0]),
        quantize_channel(out_rgb[1]),
        quantize_channel(out_rgb[2]),
        quantize_channel(out_a),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui_core::{Rect, Vec2};

    fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Rect {
        Rect::new(Vec2::new(x0, y0), Vec2::new(x1, y1)).unwrap()
    }

    fn clip(x0: f32, y0: f32, x1: f32, y1: f32) -> ClipRect {
        ClipRect::new(rect(x0, y0, x1, y1)).unwrap()
    }

    fn vertex(x: f32, y: f32, u: f32, v: f32, color: Color) -> UiVertex {
        UiVertex::new(Vec2::new(x, y), Vec2::new(u, v), color, 0)
    }

    fn atlas_2x2(alphas: [u8; 4]) -> BTreeMap<u32, TextureAsset> {
        let mut rgba = Vec::with_capacity(16);
        for alpha in alphas {
            rgba.extend_from_slice(&[255, 255, 255, alpha]);
        }
        let mut atlases = BTreeMap::new();
        atlases.insert(1, TextureAsset::new(2, 2, rgba).unwrap());
        atlases
    }

    fn single_rect_list(area: Rect, color: Color, atlas_id: u32, shader: UiShader) -> UiDrawList {
        let mut list = UiDrawList::new();
        list.rect(area, color, atlas_id, shader).unwrap();
        list
    }

    fn assert_pixel_near(surface: &UiSurface, x: u32, y: u32, expected: [u8; 4]) {
        let actual = surface.pixel(x, y).unwrap();
        for channel in 0..4 {
            let difference = i32::from(actual[channel]) - i32::from(expected[channel]);
            assert!(
                difference.abs() <= 1,
                "pixel ({x},{y}) channel {channel}: actual {actual:?}, expected {expected:?}"
            );
        }
    }

    #[test]
    fn empty_list_preserves_clear_color() {
        let mut surface = UiSurface::new(3, 2).unwrap();
        surface.clear([10, 20, 30, 40]);
        let empty = UiDrawList::new();
        render_draw_list(&mut surface, &empty, &BTreeMap::new()).unwrap();
        assert_eq!(surface.width(), 3);
        assert_eq!(surface.height(), 2);
        assert_eq!(surface.rgba8().len(), 3 * 2 * 4);
        for pixel in surface.rgba8().chunks_exact(4) {
            assert_eq!(pixel, &[10, 20, 30, 40]);
        }
        assert_eq!(surface.pixel(0, 0), Some([10, 20, 30, 40]));
        assert_eq!(surface.pixel(2, 1), Some([10, 20, 30, 40]));
        assert_eq!(surface.pixel(3, 0), None);
        assert_eq!(surface.pixel(0, 2), None);
    }

    #[test]
    fn opaque_rect_fills_exact_pixels() {
        let mut surface = UiSurface::new(5, 5).unwrap();
        surface.clear([0, 0, 0, 0]);
        let list = single_rect_list(rect(1.0, 1.0, 4.0, 4.0), Color::RED, 0, UiShader::Rect);
        render_draw_list(&mut surface, &list, &BTreeMap::new()).unwrap();
        for y in 0..5 {
            for x in 0..5 {
                let inside = (1..4).contains(&x) && (1..4).contains(&y);
                let expected = if inside {
                    [255, 0, 0, 255]
                } else {
                    [0, 0, 0, 0]
                };
                assert_eq!(surface.pixel(x, y), Some(expected), "pixel ({x},{y})");
            }
        }
    }

    #[test]
    fn half_alpha_blends_over_opaque_background() {
        let mut surface = UiSurface::new(2, 2).unwrap();
        surface.clear([0, 0, 255, 255]);
        let list = single_rect_list(
            rect(0.0, 0.0, 2.0, 2.0),
            Color::new(255, 0, 0, 128),
            0,
            UiShader::Rect,
        );
        render_draw_list(&mut surface, &list, &BTreeMap::new()).unwrap();
        for y in 0..2 {
            for x in 0..2 {
                assert_pixel_near(&surface, x, y, [128, 0, 127, 255]);
            }
        }
    }

    #[test]
    fn batch_order_preserves_overlap_and_merges_adjacent_quads() {
        let mut ordered = UiDrawList::new();
        ordered
            .rect(rect(0.0, 0.0, 4.0, 4.0), Color::RED, 0, UiShader::Rect)
            .unwrap();
        ordered
            .rect(rect(1.0, 1.0, 4.0, 4.0), Color::BLUE, 1, UiShader::Rect)
            .unwrap();
        ordered
            .rect(rect(2.0, 2.0, 4.0, 4.0), Color::GREEN, 0, UiShader::Rect)
            .unwrap();
        assert_eq!(ordered.batches.len(), 3);
        let mut surface = UiSurface::new(4, 4).unwrap();
        surface.clear([0, 0, 0, 0]);
        render_draw_list(&mut surface, &ordered, &BTreeMap::new()).unwrap();
        assert_eq!(surface.pixel(0, 0), Some([255, 0, 0, 255]));
        assert_eq!(surface.pixel(1, 1), Some([0, 0, 255, 255]));
        assert_eq!(surface.pixel(2, 2), Some([0, 255, 0, 255]));
        assert_eq!(surface.pixel(3, 3), Some([0, 255, 0, 255]));
        assert_eq!(surface.pixel(1, 2), Some([0, 0, 255, 255]));

        let mut merged = UiDrawList::new();
        merged
            .rect(rect(0.0, 0.0, 2.0, 1.0), Color::RED, 0, UiShader::Rect)
            .unwrap();
        merged
            .rect(rect(2.0, 0.0, 4.0, 1.0), Color::RED, 0, UiShader::Rect)
            .unwrap();
        assert_eq!(merged.batches.len(), 1);
        assert_eq!(merged.batches[0].vertices.len(), 8);
        assert_eq!(merged.batches[0].indices.len(), 12);
        let mut strip = UiSurface::new(4, 1).unwrap();
        render_draw_list(&mut strip, &merged, &BTreeMap::new()).unwrap();
        for x in 0..4 {
            assert_eq!(strip.pixel(x, 0), Some([255, 0, 0, 255]));
        }
    }

    #[test]
    fn top_left_rule_covers_shared_diagonal_once() {
        let mut surface = UiSurface::new(3, 3).unwrap();
        surface.clear([0, 0, 0, 255]);
        let list = single_rect_list(
            rect(0.0, 0.0, 3.0, 3.0),
            Color::new(255, 255, 255, 128),
            0,
            UiShader::Rect,
        );
        render_draw_list(&mut surface, &list, &BTreeMap::new()).unwrap();
        for y in 0..3 {
            for x in 0..3 {
                assert_pixel_near(&surface, x, y, [128, 128, 128, 255]);
            }
        }

        let mut one = UiSurface::new(1, 1).unwrap();
        one.clear([0, 0, 0, 255]);
        let single = single_rect_list(
            rect(0.0, 0.0, 1.0, 1.0),
            Color::new(255, 255, 255, 128),
            0,
            UiShader::Rect,
        );
        render_draw_list(&mut one, &single, &BTreeMap::new()).unwrap();
        assert_pixel_near(&one, 0, 0, [128, 128, 128, 255]);
    }

    #[test]
    fn scissor_clips_partial_outside_nested_and_empty() {
        let mut partial = UiSurface::new(4, 4).unwrap();
        let mut list = UiDrawList::new();
        list.with_clip(clip(1.0, 1.0, 3.0, 3.0), |list| {
            list.rect(rect(0.0, 0.0, 4.0, 4.0), Color::RED, 0, UiShader::Rect)
        })
        .unwrap();
        render_draw_list(&mut partial, &list, &BTreeMap::new()).unwrap();
        for y in 0..4 {
            for x in 0..4 {
                let inside = (1..3).contains(&x) && (1..3).contains(&y);
                let expected = if inside {
                    [255, 0, 0, 255]
                } else {
                    [0, 0, 0, 0]
                };
                assert_eq!(partial.pixel(x, y), Some(expected), "pixel ({x},{y})");
            }
        }

        let mut outside = UiSurface::new(4, 4).unwrap();
        let mut outside_list = UiDrawList::new();
        outside_list
            .with_clip(clip(10.0, 10.0, 20.0, 20.0), |list| {
                list.rect(rect(0.0, 0.0, 4.0, 4.0), Color::RED, 0, UiShader::Rect)
            })
            .unwrap();
        render_draw_list(&mut outside, &outside_list, &BTreeMap::new()).unwrap();
        assert!(outside.rgba8().chunks_exact(4).all(|p| p == [0, 0, 0, 0]));

        let mut clamped = UiSurface::new(4, 4).unwrap();
        let mut clamped_list = UiDrawList::new();
        clamped_list
            .with_clip(clip(-5.0, -5.0, 2.0, 2.0), |list| {
                list.rect(rect(0.0, 0.0, 4.0, 4.0), Color::RED, 0, UiShader::Rect)
            })
            .unwrap();
        render_draw_list(&mut clamped, &clamped_list, &BTreeMap::new()).unwrap();
        assert_eq!(clamped.pixel(0, 0), Some([255, 0, 0, 255]));
        assert_eq!(clamped.pixel(1, 1), Some([255, 0, 0, 255]));
        assert_eq!(clamped.pixel(2, 0), Some([0, 0, 0, 0]));

        let mut nested = UiSurface::new(4, 4).unwrap();
        let mut nested_list = UiDrawList::new();
        nested_list
            .with_clip(clip(0.0, 0.0, 4.0, 4.0), |list| {
                list.with_clip(clip(1.0, 1.0, 2.0, 2.0), |list| {
                    list.rect(rect(0.0, 0.0, 4.0, 4.0), Color::GREEN, 0, UiShader::Rect)
                })
            })
            .unwrap();
        render_draw_list(&mut nested, &nested_list, &BTreeMap::new()).unwrap();
        assert_eq!(nested.pixel(1, 1), Some([0, 255, 0, 255]));
        assert_eq!(nested.pixel(0, 0), Some([0, 0, 0, 0]));
        assert_eq!(nested.pixel(2, 1), Some([0, 0, 0, 0]));

        let mut empty = UiSurface::new(4, 4).unwrap();
        let mut empty_list = UiDrawList::new();
        empty_list
            .with_clip(clip(1.0, 1.0, 1.0, 1.0), |list| {
                list.rect(rect(0.0, 0.0, 4.0, 4.0), Color::RED, 0, UiShader::Rect)
            })
            .unwrap();
        render_draw_list(&mut empty, &empty_list, &BTreeMap::new()).unwrap();
        assert!(empty.rgba8().chunks_exact(4).all(|p| p == [0, 0, 0, 0]));
    }

    #[test]
    fn fractional_scissor_rounds_outward() {
        let mut surface = UiSurface::new(4, 4).unwrap();
        let mut list = UiDrawList::new();
        list.with_clip(clip(1.2, 1.2, 2.2, 2.2), |list| {
            list.rect(rect(0.0, 0.0, 4.0, 4.0), Color::RED, 0, UiShader::Rect)
        })
        .unwrap();
        render_draw_list(&mut surface, &list, &BTreeMap::new()).unwrap();
        for y in 0..4 {
            for x in 0..4 {
                let inside = (1..3).contains(&x) && (1..3).contains(&y);
                let expected = if inside {
                    [255, 0, 0, 255]
                } else {
                    [0, 0, 0, 0]
                };
                assert_eq!(surface.pixel(x, y), Some(expected), "pixel ({x},{y})");
            }
        }
    }

    #[test]
    fn text_atlas_2x2_samples_exact_texels() {
        let mut surface = UiSurface::new(2, 2).unwrap();
        let atlases = atlas_2x2([255, 128, 64, 0]);
        let list = single_rect_list(rect(0.0, 0.0, 2.0, 2.0), Color::WHITE, 1, UiShader::Text);
        render_draw_list(&mut surface, &list, &atlases).unwrap();
        assert_eq!(surface.pixel(0, 0), Some([255, 255, 255, 255]));
        assert_eq!(surface.pixel(1, 0), Some([255, 255, 255, 128]));
        assert_eq!(surface.pixel(0, 1), Some([255, 255, 255, 64]));
        assert_eq!(surface.pixel(1, 1), Some([0, 0, 0, 0]));
    }

    #[test]
    fn text_atlas_4x4_gradient_samples_exact_texels() {
        let alphas: [u8; 16] = [
            0, 32, 64, 96, 128, 160, 192, 224, 255, 200, 150, 100, 50, 25, 12, 6,
        ];
        let mut rgba = Vec::with_capacity(16 * 4);
        for alpha in alphas {
            rgba.extend_from_slice(&[255, 255, 255, alpha]);
        }
        let mut atlases = BTreeMap::new();
        atlases.insert(3, TextureAsset::new(4, 4, rgba).unwrap());
        let mut surface = UiSurface::new(4, 4).unwrap();
        let list = single_rect_list(rect(0.0, 0.0, 4.0, 4.0), Color::WHITE, 3, UiShader::Text);
        render_draw_list(&mut surface, &list, &atlases).unwrap();
        for y in 0..4 {
            for x in 0..4 {
                let expected_alpha = alphas[(y * 4 + x) as usize];
                let actual = surface.pixel(x, y).unwrap();
                assert_eq!(actual[3], expected_alpha, "alpha at ({x},{y})");
                if expected_alpha == 0 {
                    assert_eq!(actual, [0, 0, 0, 0]);
                } else {
                    assert_eq!(&actual[..3], &[255, 255, 255]);
                }
            }
        }
    }

    #[test]
    fn text_bilinear_interpolates_and_clamps_uv() {
        let atlases = atlas_2x2([255, 0, 0, 0]);
        let mut surface = UiSurface::new(4, 4).unwrap();
        let list = single_rect_list(rect(0.0, 0.0, 4.0, 4.0), Color::WHITE, 1, UiShader::Text);
        render_draw_list(&mut surface, &list, &atlases).unwrap();
        assert_eq!(surface.pixel(1, 1), Some([255, 255, 255, 143]));
        assert_eq!(surface.pixel(0, 0), Some([255, 255, 255, 255]));

        let mut texel_atlases = BTreeMap::new();
        let mut rgba = Vec::new();
        for alpha in [10_u8, 20, 30, 40] {
            rgba.extend_from_slice(&[255, 255, 255, alpha]);
        }
        texel_atlases.insert(1, TextureAsset::new(2, 2, rgba).unwrap());
        let mut clamped = UiSurface::new(2, 2).unwrap();
        let vertices = [
            vertex(0.0, 0.0, 5.0, 5.0, Color::WHITE),
            vertex(2.0, 0.0, 5.0, 5.0, Color::WHITE),
            vertex(2.0, 2.0, 5.0, 5.0, Color::WHITE),
            vertex(0.0, 2.0, 5.0, 5.0, Color::WHITE),
        ];
        let mut list = UiDrawList::new();
        list.quad(1, UiShader::Text, vertices, [0, 1, 2, 0, 2, 3])
            .unwrap();
        render_draw_list(&mut clamped, &list, &texel_atlases).unwrap();
        for y in 0..2 {
            for x in 0..2 {
                assert_eq!(clamped.pixel(x, y), Some([255, 255, 255, 40]));
            }
        }
        let mut negative = UiSurface::new(2, 2).unwrap();
        let vertices = [
            vertex(0.0, 0.0, -1.0, -1.0, Color::WHITE),
            vertex(2.0, 0.0, -1.0, -1.0, Color::WHITE),
            vertex(2.0, 2.0, -1.0, -1.0, Color::WHITE),
            vertex(0.0, 2.0, -1.0, -1.0, Color::WHITE),
        ];
        let mut list = UiDrawList::new();
        list.quad(1, UiShader::Text, vertices, [0, 1, 2, 0, 2, 3])
            .unwrap();
        render_draw_list(&mut negative, &list, &texel_atlases).unwrap();
        for y in 0..2 {
            for x in 0..2 {
                assert_eq!(negative.pixel(x, y), Some([255, 255, 255, 10]));
            }
        }
    }

    #[test]
    fn text_modulates_vertex_color_and_coverage_blending() {
        let mut atlases = BTreeMap::new();
        atlases.insert(4, TextureAsset::new(1, 1, vec![100, 200, 50, 255]).unwrap());
        let mut surface = UiSurface::new(2, 2).unwrap();
        let list = single_rect_list(
            rect(0.0, 0.0, 2.0, 2.0),
            Color::new(255, 128, 0, 128),
            4,
            UiShader::Text,
        );
        render_draw_list(&mut surface, &list, &atlases).unwrap();
        assert_pixel_near(&surface, 0, 0, [100, 100, 0, 128]);

        let coverage_atlases = atlas_2x2([255, 0, 0, 0]);
        let mut blended = UiSurface::new(2, 2).unwrap();
        blended.clear([0, 0, 255, 255]);
        let list = single_rect_list(
            rect(0.0, 0.0, 2.0, 2.0),
            Color::new(255, 255, 255, 128),
            1,
            UiShader::Text,
        );
        render_draw_list(&mut blended, &list, &coverage_atlases).unwrap();
        assert_pixel_near(&blended, 0, 0, [128, 128, 255, 255]);
        assert_eq!(blended.pixel(1, 0), Some([0, 0, 255, 255]));
    }

    #[test]
    fn missing_atlas_errors_before_writing_pixels() {
        let mut surface = UiSurface::new(2, 2).unwrap();
        surface.clear([1, 2, 3, 4]);
        let before = surface.rgba8().to_vec();
        let mut list = UiDrawList::new();
        list.rect(rect(0.0, 0.0, 2.0, 2.0), Color::RED, 0, UiShader::Rect)
            .unwrap();
        list.rect(rect(0.0, 0.0, 2.0, 2.0), Color::WHITE, 7, UiShader::Text)
            .unwrap();
        let error = render_draw_list(&mut surface, &list, &BTreeMap::new()).unwrap_err();
        match error {
            UiRenderError::MissingAtlas(id) => assert_eq!(id, 7),
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(surface.rgba8(), before.as_slice());

        let sdf_list = single_rect_list(rect(0.0, 0.0, 2.0, 2.0), Color::WHITE, 9, UiShader::Sdf);
        let sdf_error = render_draw_list(&mut surface, &sdf_list, &BTreeMap::new()).unwrap_err();
        match sdf_error {
            UiRenderError::MissingAtlas(id) => assert_eq!(id, 9),
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn sdf_uses_atlas_alpha_and_modulates_color() {
        let mut surface = UiSurface::new(2, 2).unwrap();
        let atlases = atlas_2x2([255, 128, 64, 0]);
        let list = single_rect_list(
            rect(0.0, 0.0, 2.0, 2.0),
            Color::new(255, 128, 0, 255),
            1,
            UiShader::Sdf,
        );
        render_draw_list(&mut surface, &list, &atlases).unwrap();
        assert_eq!(surface.pixel(0, 0), Some([255, 128, 0, 255]));
        assert_eq!(surface.pixel(1, 0), Some([255, 128, 0, 128]));
        assert_eq!(surface.pixel(0, 1), Some([255, 128, 0, 64]));
        assert_eq!(surface.pixel(1, 1), Some([0, 0, 0, 0]));
    }

    #[test]
    fn surface_size_and_data_errors() {
        assert!(matches!(
            UiSurface::new(0, 1),
            Err(UiRenderError::InvalidSurfaceSize {
                width: 0,
                height: 1
            })
        ));
        assert!(matches!(
            UiSurface::new(1, 0),
            Err(UiRenderError::InvalidSurfaceSize {
                width: 1,
                height: 0
            })
        ));
        assert!(matches!(
            UiSurface::new(4097, 1),
            Err(UiRenderError::InvalidSurfaceSize { width: 4097, .. })
        ));
        assert!(matches!(
            UiSurface::new(1, 4097),
            Err(UiRenderError::InvalidSurfaceSize { height: 4097, .. })
        ));
        assert!(matches!(
            UiSurface::new(4096, 4096),
            Err(UiRenderError::LimitExceeded {
                what: "surface pixels",
                limit: MAX_SURFACE_PIXELS
            })
        ));
        assert_eq!(MAX_SURFACE_PIXELS, MAX_SURFACE_BYTES / 4);
        assert!(UiSurface::new(4096, 1).is_ok());
        assert!(UiSurface::new(1, 4096).is_ok());
        assert!(matches!(
            UiSurface::from_rgba8(1, 1, vec![0, 0, 0]),
            Err(UiRenderError::InvalidSurfaceData {
                expected: 4,
                actual: 3
            })
        ));
        assert!(matches!(
            UiSurface::from_rgba8(0, 1, Vec::new()),
            Err(UiRenderError::InvalidSurfaceSize { .. })
        ));
        assert!(matches!(
            render_to_texture(&UiDrawList::new(), 0, 4, &BTreeMap::new(), [0; 4]),
            Err(UiRenderError::InvalidSurfaceSize { .. })
        ));
    }

    #[test]
    fn malformed_batches_report_typed_errors_without_mutation() {
        let mut surface = UiSurface::new(2, 2).unwrap();
        surface.clear([9, 8, 7, 6]);
        let before = surface.rgba8().to_vec();
        let valid_vertices = vec![
            vertex(0.0, 0.0, 0.0, 0.0, Color::RED),
            vertex(2.0, 0.0, 0.0, 0.0, Color::RED),
            vertex(0.0, 2.0, 0.0, 0.0, Color::RED),
        ];

        let mut bad_index = UiDrawList::new();
        bad_index.batches.push(UiBatch {
            atlas_id: 0,
            scissor: None,
            shader: UiShader::Rect,
            vertices: valid_vertices.clone(),
            indices: vec![0, 1, 99],
        });
        let error = render_draw_list(&mut surface, &bad_index, &BTreeMap::new()).unwrap_err();
        match error {
            UiRenderError::InvalidIndex {
                batch,
                index,
                vertex_count,
            } => {
                assert_eq!(batch, 0);
                assert_eq!(index, 99);
                assert_eq!(vertex_count, 3);
            }
            other => panic!("unexpected error: {other:?}"),
        }

        let mut bad_triples = UiDrawList::new();
        bad_triples.batches.push(UiBatch {
            atlas_id: 0,
            scissor: None,
            shader: UiShader::Rect,
            vertices: valid_vertices.clone(),
            indices: vec![0, 1, 2, 0],
        });
        assert!(matches!(
            render_draw_list(&mut surface, &bad_triples, &BTreeMap::new()),
            Err(UiRenderError::InvalidBatch { batch: 0, .. })
        ));

        let mut non_finite = UiDrawList::new();
        non_finite
            .rect(rect(0.0, 0.0, 2.0, 2.0), Color::RED, 0, UiShader::Rect)
            .unwrap();
        non_finite.batches.push(UiBatch {
            atlas_id: 0,
            scissor: None,
            shader: UiShader::Rect,
            vertices: vec![
                vertex(0.0, 0.0, 0.0, 0.0, Color::RED),
                vertex(f32::NAN, 0.0, 0.0, 0.0, Color::RED),
                vertex(0.0, 2.0, 0.0, 0.0, Color::RED),
            ],
            indices: vec![0, 1, 2],
        });
        assert!(matches!(
            render_draw_list(&mut surface, &non_finite, &BTreeMap::new()),
            Err(UiRenderError::NonFiniteGeometry {
                batch: 1,
                vertex: 1
            })
        ));

        let mut infinite_uv = UiDrawList::new();
        infinite_uv.batches.push(UiBatch {
            atlas_id: 0,
            scissor: None,
            shader: UiShader::Rect,
            vertices: vec![
                vertex(0.0, 0.0, 0.0, 0.0, Color::RED),
                vertex(2.0, 0.0, f32::INFINITY, 0.0, Color::RED),
                vertex(0.0, 2.0, 0.0, 0.0, Color::RED),
            ],
            indices: vec![0, 1, 2],
        });
        assert!(matches!(
            render_draw_list(&mut surface, &infinite_uv, &BTreeMap::new()),
            Err(UiRenderError::NonFiniteGeometry {
                batch: 0,
                vertex: 1
            })
        ));
        assert_eq!(surface.rgba8(), before.as_slice());
    }

    #[test]
    fn degenerate_triangles_are_skipped_and_large_quads_clamp() {
        let mut surface = UiSurface::new(2, 2).unwrap();
        let mut degenerate = UiDrawList::new();
        degenerate.batches.push(UiBatch {
            atlas_id: 0,
            scissor: None,
            shader: UiShader::Rect,
            vertices: vec![
                vertex(0.0, 0.0, 0.0, 0.0, Color::RED),
                vertex(1.0, 1.0, 0.0, 0.0, Color::RED),
                vertex(2.0, 2.0, 0.0, 0.0, Color::RED),
            ],
            indices: vec![0, 1, 2],
        });
        render_draw_list(&mut surface, &degenerate, &BTreeMap::new()).unwrap();
        assert!(surface.rgba8().chunks_exact(4).all(|p| p == [0, 0, 0, 0]));

        let huge = single_rect_list(
            rect(-1.0e30, -1.0e30, 1.0e30, 1.0e30),
            Color::BLUE,
            0,
            UiShader::Rect,
        );
        render_draw_list(&mut surface, &huge, &BTreeMap::new()).unwrap();
        for y in 0..2 {
            for x in 0..2 {
                assert_eq!(surface.pixel(x, y), Some([0, 0, 255, 255]));
            }
        }
    }

    #[test]
    fn clockwise_winding_fills_triangle() {
        let mut surface = UiSurface::new(2, 2).unwrap();
        let mut list = UiDrawList::new();
        list.batches.push(UiBatch {
            atlas_id: 0,
            scissor: None,
            shader: UiShader::Rect,
            vertices: vec![
                vertex(0.0, 0.0, 0.0, 0.0, Color::RED),
                vertex(0.0, 2.0, 0.0, 0.0, Color::RED),
                vertex(2.0, 0.0, 0.0, 0.0, Color::RED),
            ],
            indices: vec![0, 1, 2],
        });
        render_draw_list(&mut surface, &list, &BTreeMap::new()).unwrap();
        assert_eq!(surface.pixel(0, 0), Some([255, 0, 0, 255]));
        assert_eq!(surface.pixel(1, 0), Some([0, 0, 0, 0]));
    }

    #[test]
    fn error_traits_and_sources_are_wired() {
        let missing = UiRenderError::MissingAtlas(42);
        let missing_text = missing.to_string();
        assert!(missing_text.contains("42"));
        assert!(missing_text.contains("атлас"));
        assert!(std::error::Error::source(&missing).is_none());

        let ui_error: UiRenderError = UiError::NonFiniteValue { context: "test" }.into();
        assert!(matches!(ui_error, UiRenderError::Ui(_)));
        let ui_text = ui_error.to_string();
        assert!(ui_text.contains("неконечное"));
        assert!(std::error::Error::source(&ui_error).is_some());

        let asset_error: UiRenderError = AssetError::InvalidDimensions.into();
        assert!(matches!(asset_error, UiRenderError::Texture(_)));
        assert!(!asset_error.to_string().is_empty());
        assert!(std::error::Error::source(&asset_error).is_some());

        let index_error = UiRenderError::InvalidIndex {
            batch: 1,
            index: 5,
            vertex_count: 3,
        };
        let index_text = index_error.to_string();
        assert!(index_text.contains("пакета UI 1"));
        assert!(index_text
            .chars()
            .any(|ch| ('\u{0410}'..='\u{044f}').contains(&ch) || ch == 'ё' || ch == 'Ё'));
        let clip_error = UiRenderError::InvalidClip { batch: 2 };
        assert!(clip_error.to_string().contains("пакете 2"));
        let data_error = UiRenderError::InvalidSurfaceData {
            expected: 4,
            actual: 0,
        };
        assert!(data_error.to_string().contains('4'));
    }

    #[test]
    fn surface_to_texture_and_render_to_texture_round_trip() {
        let mut surface = UiSurface::new(2, 1).unwrap();
        surface.clear([1, 2, 3, 4]);
        let texture = surface.to_texture().unwrap();
        assert_eq!(texture.width, 2);
        assert_eq!(texture.height, 1);
        assert_eq!(texture.rgba8, vec![1, 2, 3, 4, 1, 2, 3, 4]);
        let round_trip = TextureAsset::new(texture.width, texture.height, texture.rgba8.clone());
        assert!(round_trip.is_ok());
        assert_eq!(surface.into_rgba8().len(), 8);

        let mut list = UiDrawList::new();
        list.rect(rect(1.0, 0.0, 2.0, 2.0), Color::RED, 0, UiShader::Rect)
            .unwrap();
        let rendered = render_to_texture(&list, 2, 2, &BTreeMap::new(), [5, 6, 7, 8]).unwrap();
        assert_eq!(rendered.width, 2);
        assert_eq!(rendered.height, 2);
        let pixels: Vec<[u8; 4]> = rendered
            .rgba8
            .chunks_exact(4)
            .map(|p| [p[0], p[1], p[2], p[3]])
            .collect();
        assert_eq!(
            pixels,
            vec![
                [5, 6, 7, 8],
                [255, 0, 0, 255],
                [5, 6, 7, 8],
                [255, 0, 0, 255],
            ]
        );
    }

    #[test]
    fn rendering_is_deterministic_byte_for_byte() {
        let atlases = atlas_2x2([255, 128, 64, 32]);
        let mut list = UiDrawList::new();
        list.rect(
            rect(0.0, 0.0, 5.0, 4.0),
            Color::new(200, 10, 50, 180),
            0,
            UiShader::Rect,
        )
        .unwrap();
        list.with_clip(clip(1.0, 1.0, 4.0, 3.0), |list| {
            list.rect(rect(0.0, 0.0, 5.0, 4.0), Color::WHITE, 1, UiShader::Text)
        })
        .unwrap();
        let first = render_to_texture(&list, 5, 4, &atlases, [1, 2, 3, 4]).unwrap();
        let second = render_to_texture(&list, 5, 4, &atlases, [1, 2, 3, 4]).unwrap();
        assert_eq!(first.rgba8, second.rgba8);

        let mut surface_a = UiSurface::new(5, 4).unwrap();
        surface_a.clear([1, 2, 3, 4]);
        let mut surface_b = UiSurface::new(5, 4).unwrap();
        surface_b.clear([1, 2, 3, 4]);
        render_draw_list(&mut surface_a, &list, &atlases).unwrap();
        render_draw_list(&mut surface_b, &list, &atlases).unwrap();
        assert_eq!(surface_a.rgba8(), surface_b.rgba8());
        assert_eq!(surface_a.rgba8(), first.rgba8.as_slice());
    }

    #[test]
    fn rejects_non_finite_geometry() {
        let mut list = UiDrawList::new();
        list.batches.push(UiBatch {
            atlas_id: 0,
            shader: UiShader::Rect,
            scissor: None,
            vertices: vec![
                UiVertex::new(Vec2::new(f32::NAN, 0.0), Vec2::ZERO, Color::WHITE, 0),
                UiVertex::new(Vec2::new(1.0, 0.0), Vec2::ZERO, Color::WHITE, 0),
                UiVertex::new(Vec2::new(0.0, 1.0), Vec2::ZERO, Color::WHITE, 0),
            ],
            indices: vec![0, 1, 2],
        });
        let err = render_to_texture(&list, 2, 2, &BTreeMap::new(), [0, 0, 0, 0]).unwrap_err();
        assert!(matches!(err, UiRenderError::NonFiniteGeometry { .. }));

        let mut list2 = UiDrawList::new();
        list2.batches.push(UiBatch {
            atlas_id: 0,
            shader: UiShader::Rect,
            scissor: None,
            vertices: vec![
                UiVertex::new(Vec2::new(f32::INFINITY, 0.0), Vec2::ZERO, Color::WHITE, 0),
                UiVertex::new(Vec2::new(1.0, 0.0), Vec2::ZERO, Color::WHITE, 0),
                UiVertex::new(Vec2::new(0.0, 1.0), Vec2::ZERO, Color::WHITE, 0),
            ],
            indices: vec![0, 1, 2],
        });
        let err = render_to_texture(&list2, 2, 2, &BTreeMap::new(), [0, 0, 0, 0]).unwrap_err();
        assert!(matches!(err, UiRenderError::NonFiniteGeometry { .. }));
    }

    #[test]
    fn rejects_bad_atlas_and_limits() {
        let mut bad_atlas = BTreeMap::new();
        bad_atlas.insert(
            1,
            TextureAsset {
                width: 2,
                height: 2,
                rgba8: vec![255; 3],
            },
        );
        let mut list = UiDrawList::new();
        list.batches.push(UiBatch {
            atlas_id: 1,
            shader: UiShader::Text,
            scissor: None,
            vertices: vec![
                UiVertex::new(Vec2::new(0.0, 0.0), Vec2::new(0.0, 0.0), Color::WHITE, 0),
                UiVertex::new(Vec2::new(1.0, 0.0), Vec2::new(1.0, 0.0), Color::WHITE, 0),
                UiVertex::new(Vec2::new(0.0, 1.0), Vec2::new(0.0, 1.0), Color::WHITE, 0),
            ],
            indices: vec![0, 1, 2],
        });
        let err = render_to_texture(&list, 2, 2, &bad_atlas, [0, 0, 0, 0]).unwrap_err();
        assert!(matches!(err, UiRenderError::InvalidBatch { .. }));
    }

    #[test]
    fn benchmark_smoke_many_quads_deterministic() {
        let mut list = UiDrawList::new();
        for i in 0..512u32 {
            let x = (i % 64) as f32 * 2.0;
            let y = (i / 64) as f32 * 2.0;
            list.rect(
                rect(x, y, x + 2.0, y + 2.0),
                Color::new((i % 255) as u8, 10, 20, 200),
                0,
                UiShader::Rect,
            )
            .unwrap();
        }
        let t0 = std::time::Instant::now();
        let a = render_to_texture(&list, 128, 32, &BTreeMap::new(), [0, 0, 0, 0]).unwrap();
        let dt = t0.elapsed();
        let b = render_to_texture(&list, 128, 32, &BTreeMap::new(), [0, 0, 0, 0]).unwrap();
        assert_eq!(a.rgba8, b.rgba8);
        assert!(dt.as_secs() < 5, "render smoke too slow: {dt:?}");
    }
}
