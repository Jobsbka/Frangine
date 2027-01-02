//! Typed asset storage and checked binary mesh/texture formats.
//!
//! GPU resources are deliberately not cached here: this layer owns CPU-side asset data,
//! while renderer backends create and retire device resources on their owning thread.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use crate::ga::{GaError, Motor, EPSILON as GA_EPSILON};
use crate::image::{self, ImageError};
use crate::mesh_import::{convert_mesh, MeshImportError, MeshImportOptions};
use crate::pack::{PackError, PackKind, PackReader};

const TEXTURE_MAGIC: &[u8; 8] = b"3TEX\0\0\0\x01";
const MESH_MAGIC_V2: &[u8; 8] = b"3MSH\0\0\0\x02";
const MESH_MAGIC_V3: &[u8; 8] = b"3MSH\0\0\0\x03";
const MESH_MAGIC_V4: &[u8; 8] = b"3MSH\0\0\0\x04";
const MESH_HEADER_BYTES_V2: usize = 16;
const MESH_HEADER_BYTES_V3: usize = 20;
const MESH_HEADER_BYTES_V4: usize = 20;
const MESH_FLAG_NORMALS: u32 = 1;
const MESH_FLAG_COLORS: u32 = 2;
const MESH_FLAG_TANGENTS: u32 = 4;
const MESH_FLAGS_V3: u32 = MESH_FLAG_NORMALS;
const MESH_FLAGS_V4: u32 = MESH_FLAG_NORMALS | MESH_FLAG_COLORS | MESH_FLAG_TANGENTS;
const MAX_ASSET_BYTES: usize = 512 * 1024 * 1024;
pub(crate) const MAX_MESH_VERTICES: usize = MAX_ASSET_BYTES / 20;
pub(crate) const MAX_MESH_INDICES: usize = MAX_ASSET_BYTES / 4;
/// Maximum number of `3PAK` archives that may be mounted on one [`AssetManager`].
pub const MAX_MOUNTED_PACKS: usize = 256;

#[derive(Clone, Debug, PartialEq)]
/// RGBA8 CPU texture asset.
pub struct TextureAsset {
    /// Texture width in pixels.
    pub width: u32,
    /// Texture height in pixels.
    pub height: u32,
    /// Row-major RGBA8 pixel data (`width * height * 4` bytes).
    pub rgba8: Vec<u8>,
}

impl TextureAsset {
    /// Create a texture from validated dimensions and RGBA8 data.
    pub fn new(width: u32, height: u32, rgba8: Vec<u8>) -> Result<Self, AssetError> {
        let required = usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(AssetError::InvalidDimensions)?;
        if width == 0 || height == 0 || rgba8.len() != required {
            return Err(AssetError::InvalidDimensions);
        }
        if required > MAX_ASSET_BYTES {
            return Err(AssetError::SizeLimit);
        }
        Ok(Self {
            width,
            height,
            rgba8,
        })
    }

    /// Serialize this texture into the engine's versioned native binary format.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.encode()
    }

    /// Parse a texture from the engine's versioned native binary format.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AssetError> {
        Self::decode(bytes)
    }

    fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(16 + self.rgba8.len());
        bytes.extend_from_slice(TEXTURE_MAGIC);
        bytes.extend_from_slice(&self.width.to_le_bytes());
        bytes.extend_from_slice(&self.height.to_le_bytes());
        bytes.extend_from_slice(&self.rgba8);
        bytes
    }

    fn decode(bytes: &[u8]) -> Result<Self, AssetError> {
        if bytes.len() < 16 || bytes.len() > MAX_ASSET_BYTES {
            return Err(AssetError::InvalidFormat);
        }
        let magic = bytes.get(..8).ok_or(AssetError::InvalidFormat)?;
        if magic != TEXTURE_MAGIC {
            return Err(AssetError::InvalidFormat);
        }
        let width = read_u32_le(bytes, 8)?;
        let height = read_u32_le(bytes, 12)?;
        let pixels = bytes.get(16..).ok_or(AssetError::InvalidFormat)?;
        Self::new(width, height, pixels.to_vec())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
/// Vertex with position and texture coordinates.
pub struct Vertex3 {
    /// Vertex position.
    pub position: [f32; 3],
    /// Vertex texture coordinates.
    pub uv: [f32; 2],
}

impl Vertex3 {
    #[must_use]
    /// Create a vertex from position and UV.
    pub const fn new(position: [f32; 3], uv: [f32; 2]) -> Self {
        Self { position, uv }
    }
}

/// Validated mesh geometry with optional per-vertex normals, colors, and tangents.
///
/// `vertices` and `indices` stay public for compatibility; per-vertex attributes
/// are attached through [`Self::with_normals`], [`Self::with_colors`], and
/// [`Self::with_tangents`] so the one-value-per-vertex invariants are checked.
/// The native binary format is `3MSH` version 4 when colors or tangents are
/// present; version 3 is still written for meshes without them, and version 2,
/// 3, and 4 files remain readable.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshAsset {
    /// Mesh vertices in order.
    pub vertices: Vec<Vertex3>,
    normals: Option<Vec<[f32; 3]>>,
    colors: Option<Vec<[f32; 4]>>,
    tangents: Option<Vec<[f32; 4]>>,
    /// Triangle index list.
    pub indices: Vec<u32>,
}

impl MeshAsset {
    /// Create a mesh without normals.
    pub fn new(vertices: Vec<Vertex3>, indices: Vec<u32>) -> Result<Self, AssetError> {
        if vertices.len() > MAX_MESH_VERTICES || indices.len() > MAX_MESH_INDICES {
            return Err(AssetError::SizeLimit);
        }
        validate_mesh_data(&vertices, &indices)?;
        Ok(Self {
            vertices,
            normals: None,
            colors: None,
            tangents: None,
            indices,
        })
    }

    /// Attach one finite normal per vertex.
    ///
    /// `normals.len()` must equal `self.vertices.len()` and every component must be
    /// finite; otherwise `InvalidMesh` is returned without producing a mesh.
    pub fn with_normals(mut self, normals: Vec<[f32; 3]>) -> Result<Self, AssetError> {
        validate_normals(&normals, self.vertices.len())?;
        self.normals = Some(normals);
        Ok(self)
    }

    /// Attach one RGBA color per vertex.
    ///
    /// `colors.len()` must equal `self.vertices.len()`; every component must be
    /// finite and lie in `[0, 1]` (out-of-range or non-finite values are rejected
    /// with `AssetError::InvalidMesh`, never clamped). The mesh is returned
    /// unchanged if validation fails.
    pub fn with_colors(mut self, colors: Vec<[f32; 4]>) -> Result<Self, AssetError> {
        validate_colors(&colors, self.vertices.len())?;
        self.colors = Some(colors);
        Ok(self)
    }

    /// Attach one tangent vector per vertex.
    ///
    /// `tangents.len()` must equal `self.vertices.len()`. Every component must be
    /// finite, the `xyz` part must have length strictly greater than
    /// `GA_EPSILON` (1.0e-6), and `w` must be exactly `1.0` or `-1.0` (the glTF
    /// handedness sign); any violation returns `AssetError::InvalidMesh` without
    /// producing a mesh. Components are stored verbatim, not normalized.
    pub fn with_tangents(mut self, tangents: Vec<[f32; 4]>) -> Result<Self, AssetError> {
        validate_tangents(&tangents, self.vertices.len())?;
        self.tangents = Some(tangents);
        Ok(self)
    }

    /// Per-vertex normals, if the mesh carries them.
    #[must_use]
    pub fn normals(&self) -> Option<&[[f32; 3]]> {
        self.normals.as_deref()
    }

    /// Whether the mesh carries per-vertex normals.
    #[must_use]
    pub fn has_normals(&self) -> bool {
        self.normals.is_some()
    }

    /// Per-vertex RGBA colors, if the mesh carries them.
    #[must_use]
    pub fn colors(&self) -> Option<&[[f32; 4]]> {
        self.colors.as_deref()
    }

    /// Whether the mesh carries per-vertex colors.
    #[must_use]
    pub fn has_colors(&self) -> bool {
        self.colors.is_some()
    }

    /// Per-vertex tangents (`xyz` + handedness sign `w`), if the mesh carries them.
    #[must_use]
    pub fn tangents(&self) -> Option<&[[f32; 4]]> {
        self.tangents.as_deref()
    }

    /// Whether the mesh carries per-vertex tangents.
    #[must_use]
    pub fn has_tangents(&self) -> bool {
        self.tangents.is_some()
    }

    /// Return a transformed copy of this mesh using a `PGA3D` motor.
    ///
    /// Positions are transformed as affine points (`rotation + translation`).
    /// Normals, when present, are rotated as free directions (translation has no
    /// effect) and renormalized to unit length, so a zero or near-zero normal
    /// (`|n| <= GA_EPSILON`) is rejected with [`AssetError::Ga`] wrapping
    /// [`GaError::DegenerateNorm`]. Tangents, when present, have their `xyz`
    /// rotated as free directions and renormalized while `w` is preserved; colors,
    /// UV coordinates, and indices are copied verbatim. The source mesh is never
    /// mutated, and the result is validated as a complete [`MeshAsset`].
    ///
    /// Invalid source mesh data (non-finite positions/UVs/normals/colors/tangents,
    /// out-of-range indices, out-of-range colors, zero tangents, or invalid
    /// tangent `w`), meshes or indices over the asset size limits, and non-finite
    /// or out-of-range transformed values return typed errors without producing a
    /// partial mesh.
    pub fn transformed(&self, motor: &Motor) -> Result<MeshAsset, AssetError> {
        if self.vertices.len() > MAX_MESH_VERTICES || self.indices.len() > MAX_MESH_INDICES {
            return Err(AssetError::SizeLimit);
        }
        validate_mesh_data(&self.vertices, &self.indices)?;
        if let Some(normals) = self.normals.as_deref() {
            validate_normals(normals, self.vertices.len())?;
        }
        if let Some(colors) = self.colors.as_deref() {
            validate_colors(colors, self.vertices.len())?;
        }
        if let Some(tangents) = self.tangents.as_deref() {
            validate_tangents(tangents, self.vertices.len())?;
        }

        let mut vertices = Vec::new();
        vertices
            .try_reserve(self.vertices.len())
            .map_err(|_| AssetError::SizeLimit)?;
        for vertex in &self.vertices {
            let position = motor.apply_point(vertex.position)?;
            vertices.push(Vertex3::new(position, vertex.uv));
        }

        let mut indices = Vec::new();
        indices
            .try_reserve(self.indices.len())
            .map_err(|_| AssetError::SizeLimit)?;
        indices.extend_from_slice(&self.indices);

        let mut transformed_normals = None;
        if let Some(normals) = self.normals.as_deref() {
            let mut out = Vec::new();
            out.try_reserve(normals.len())
                .map_err(|_| AssetError::SizeLimit)?;
            for normal in normals {
                let rotated = motor.transform_direction(*normal)?;
                out.push(normalize_direction(rotated)?);
            }
            transformed_normals = Some(out);
        }

        let mut transformed_colors = None;
        if let Some(colors) = self.colors.as_deref() {
            let mut out = Vec::new();
            out.try_reserve(colors.len())
                .map_err(|_| AssetError::SizeLimit)?;
            out.extend_from_slice(colors);
            transformed_colors = Some(out);
        }

        let mut transformed_tangents = None;
        if let Some(tangents) = self.tangents.as_deref() {
            let mut out = Vec::new();
            out.try_reserve(tangents.len())
                .map_err(|_| AssetError::SizeLimit)?;
            for tangent in tangents {
                let rotated = motor.transform_direction([tangent[0], tangent[1], tangent[2]])?;
                let normalized = normalize_direction(rotated)?;
                out.push([normalized[0], normalized[1], normalized[2], tangent[3]]);
            }
            transformed_tangents = Some(out);
        }

        let mut mesh = MeshAsset::new(vertices, indices)?;
        if let Some(normals) = transformed_normals {
            mesh = mesh.with_normals(normals)?;
        }
        if let Some(colors) = transformed_colors {
            mesh = mesh.with_colors(colors)?;
        }
        if let Some(tangents) = transformed_tangents {
            mesh = mesh.with_tangents(tangents)?;
        }
        Ok(mesh)
    }

    /// Replace this mesh with its motor-transformed copy.
    ///
    /// The transformation is transactional: on error the mesh is left unchanged.
    pub fn transformed_in_place(&mut self, motor: &Motor) -> Result<(), AssetError> {
        let transformed = self.transformed(motor)?;
        *self = transformed;
        Ok(())
    }

    /// Return an engine-canonical copy of this mesh converted with `options`.
    ///
    /// Delegates to [`crate::mesh_import::convert_mesh`], which documents the
    /// canonical engine frame, per-system formulas, winding reversal, unit
    /// scaling, UV orientation, and error policy. The source mesh is never
    /// mutated.
    pub fn converted(&self, options: MeshImportOptions) -> Result<MeshAsset, AssetError> {
        convert_mesh(self, options)
    }

    /// Return a copy translated by `translation`, using [`Motor::translation`].
    pub fn translate(&self, translation: [f32; 3]) -> Result<MeshAsset, AssetError> {
        let motor = Motor::translation(translation[0], translation[1], translation[2])?;
        self.transformed(&motor)
    }

    /// Return a copy rotated right-handed around `axis` by `angle` radians.
    pub fn rotate(&self, axis: [f32; 3], angle: f32) -> Result<MeshAsset, AssetError> {
        let motor = Motor::rotation(axis, angle)?;
        self.transformed(&motor)
    }

    /// Parse a Wavefront OBJ text mesh.
    ///
    /// Supports `v`, `vt`, `vn`, and polygonal `f` records using 1-based or negative
    /// (relative to previously declared elements) indices in the `v`, `v/vt`, `v//vn`,
    /// and `v/vt/vn` forms. Polygons are triangulated as a fan around their first
    /// vertex. Every face reference emits one output vertex in face order; references
    /// without `vt` get `[0.0, 0.0]`. When every face reference has a `vn` normal, one
    /// normal per output vertex is stored; when no face reference has a normal, the mesh
    /// has no normals. Mixing references with and without a normal (within one face or
    /// across faces) is rejected with `InvalidMesh`. Comments and unknown directives
    /// are ignored; an OBJ without faces yields an empty mesh.
    pub fn from_obj(text: &str) -> Result<Self, AssetError> {
        Self::from_obj_with_options(text, MeshImportOptions::identity())
    }

    /// Parse a Wavefront OBJ text mesh and convert it with `options`.
    ///
    /// Parsing follows [`Self::from_obj`]; the parsed mesh is then converted
    /// by [`Self::converted`]. Parse errors are reported unchanged before
    /// option validation. Invalid import options return
    /// [`AssetError::MeshImport`].
    pub fn from_obj_with_options(
        text: &str,
        options: MeshImportOptions,
    ) -> Result<Self, AssetError> {
        let mesh = Self::from_obj_limited(text, MAX_ASSET_BYTES)?;
        mesh.converted(options)
    }

    fn from_obj_limited(text: &str, max_bytes: usize) -> Result<Self, AssetError> {
        if text.len() > max_bytes {
            return Err(AssetError::SizeLimit);
        }
        let mut state = ObjParseState::default();
        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or_default().trim();
            if line.is_empty() {
                continue;
            }
            let mut words = line.split_whitespace();
            let Some(directive) = words.next() else {
                continue;
            };
            state.parse_directive(directive, words)?;
        }
        let mut encoded_len = MESH_HEADER_BYTES_V3
            .checked_add(
                state
                    .vertices
                    .len()
                    .checked_mul(20)
                    .ok_or(AssetError::SizeLimit)?,
            )
            .and_then(|n| n.checked_add(state.indices.len().checked_mul(4)?))
            .ok_or(AssetError::SizeLimit)?;
        if state.out_normals.style == Some(true) {
            encoded_len = encoded_len
                .checked_add(
                    state
                        .out_normals
                        .out
                        .len()
                        .checked_mul(12)
                        .ok_or(AssetError::SizeLimit)?,
                )
                .ok_or(AssetError::SizeLimit)?;
        }
        if encoded_len > MAX_ASSET_BYTES {
            return Err(AssetError::SizeLimit);
        }
        let mesh = Self::new(state.vertices, state.indices)?;
        if state.out_normals.style == Some(true) {
            mesh.with_normals(state.out_normals.out)
        } else {
            Ok(mesh)
        }
    }

    /// Serialize this mesh into the engine's versioned native binary format.
    pub fn to_bytes(&self) -> Result<Vec<u8>, AssetError> {
        self.encode()
    }

    /// Parse a mesh from the engine's versioned native binary format.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AssetError> {
        Self::decode(bytes)
    }

    fn validate_for_encode(&self) -> Result<(), AssetError> {
        validate_mesh_data(&self.vertices, &self.indices)?;
        if let Some(normals) = self.normals.as_deref() {
            validate_normals(normals, self.vertices.len())?;
        }
        if let Some(colors) = self.colors.as_deref() {
            validate_colors(colors, self.vertices.len())?;
        }
        if let Some(tangents) = self.tangents.as_deref() {
            validate_tangents(tangents, self.vertices.len())?;
        }
        Ok(())
    }

    /// Encode the mesh into native `3MSH` version 4 (or version 3 when the mesh
    /// has neither colors nor tangents).
    ///
    /// Version 4 carries flag bits for normals, colors, and tangents; version 3
    /// is byte-identical to the historical layout and is emitted whenever colors
    /// and tangents are absent so existing consumers keep reading the same
    /// documents. Version 2 files remain readable by [`Self::from_bytes`].
    fn encode(&self) -> Result<Vec<u8>, AssetError> {
        self.validate_for_encode()?;
        let vertex_count = u32::try_from(self.vertices.len()).map_err(|_| AssetError::SizeLimit)?;
        let index_count = u32::try_from(self.indices.len()).map_err(|_| AssetError::SizeLimit)?;
        let has_normals = self.normals.is_some();
        let has_colors = self.colors.is_some();
        let has_tangents = self.tangents.is_some();
        let use_v4 = has_colors || has_tangents;
        let flags = (if has_normals { MESH_FLAG_NORMALS } else { 0 })
            | (if has_colors { MESH_FLAG_COLORS } else { 0 })
            | (if has_tangents { MESH_FLAG_TANGENTS } else { 0 });
        let header_len = if use_v4 {
            MESH_HEADER_BYTES_V4
        } else {
            MESH_HEADER_BYTES_V3
        };
        let mut byte_len = header_len
            .checked_add(
                self.vertices
                    .len()
                    .checked_mul(20)
                    .ok_or(AssetError::SizeLimit)?,
            )
            .and_then(|n| n.checked_add(self.indices.len().checked_mul(4)?))
            .ok_or(AssetError::SizeLimit)?;
        if has_normals {
            byte_len = byte_len
                .checked_add(
                    self.vertices
                        .len()
                        .checked_mul(12)
                        .ok_or(AssetError::SizeLimit)?,
                )
                .ok_or(AssetError::SizeLimit)?;
        }
        if has_colors {
            byte_len = byte_len
                .checked_add(
                    self.vertices
                        .len()
                        .checked_mul(16)
                        .ok_or(AssetError::SizeLimit)?,
                )
                .ok_or(AssetError::SizeLimit)?;
        }
        if has_tangents {
            byte_len = byte_len
                .checked_add(
                    self.vertices
                        .len()
                        .checked_mul(16)
                        .ok_or(AssetError::SizeLimit)?,
                )
                .ok_or(AssetError::SizeLimit)?;
        }
        if byte_len > MAX_ASSET_BYTES {
            return Err(AssetError::SizeLimit);
        }
        let mut bytes = Vec::with_capacity(byte_len);
        bytes.extend_from_slice(if use_v4 { MESH_MAGIC_V4 } else { MESH_MAGIC_V3 });
        bytes.extend_from_slice(&vertex_count.to_le_bytes());
        bytes.extend_from_slice(&index_count.to_le_bytes());
        bytes.extend_from_slice(&flags.to_le_bytes());
        for vertex in &self.vertices {
            for component in vertex.position.into_iter().chain(vertex.uv) {
                bytes.extend_from_slice(&component.to_le_bytes());
            }
        }
        for index in &self.indices {
            bytes.extend_from_slice(&index.to_le_bytes());
        }
        if let Some(normals) = self.normals.as_deref() {
            for normal in normals {
                for component in normal {
                    bytes.extend_from_slice(&component.to_le_bytes());
                }
            }
        }
        if let Some(colors) = self.colors.as_deref() {
            for color in colors {
                for component in color {
                    bytes.extend_from_slice(&component.to_le_bytes());
                }
            }
        }
        if let Some(tangents) = self.tangents.as_deref() {
            for tangent in tangents {
                for component in tangent {
                    bytes.extend_from_slice(&component.to_le_bytes());
                }
            }
        }
        Ok(bytes)
    }

    fn decode(bytes: &[u8]) -> Result<Self, AssetError> {
        if bytes.len() < MESH_HEADER_BYTES_V2 || bytes.len() > MAX_ASSET_BYTES {
            return Err(AssetError::InvalidFormat);
        }
        let magic = bytes.get(..4).ok_or(AssetError::InvalidFormat)?;
        if magic != b"3MSH" {
            return Err(AssetError::InvalidFormat);
        }
        let header = parse_mesh_header(bytes)?;
        let vertices_len =
            usize::try_from(read_u32_le(bytes, 8)?).map_err(|_| AssetError::SizeLimit)?;
        let indices_len =
            usize::try_from(read_u32_le(bytes, 12)?).map_err(|_| AssetError::SizeLimit)?;
        let mut expected = header
            .header_len
            .checked_add(vertices_len.checked_mul(20).ok_or(AssetError::SizeLimit)?)
            .and_then(|n| n.checked_add(indices_len.checked_mul(4)?))
            .ok_or(AssetError::SizeLimit)?;
        if header.has_normals {
            expected = expected
                .checked_add(vertices_len.checked_mul(12).ok_or(AssetError::SizeLimit)?)
                .ok_or(AssetError::SizeLimit)?;
        }
        if header.has_colors {
            expected = expected
                .checked_add(vertices_len.checked_mul(16).ok_or(AssetError::SizeLimit)?)
                .ok_or(AssetError::SizeLimit)?;
        }
        if header.has_tangents {
            expected = expected
                .checked_add(vertices_len.checked_mul(16).ok_or(AssetError::SizeLimit)?)
                .ok_or(AssetError::SizeLimit)?;
        }
        if expected != bytes.len() {
            return Err(AssetError::InvalidFormat);
        }
        let mut offset = header.header_len;
        let mut vertices = Vec::with_capacity(vertices_len);
        for _ in 0..vertices_len {
            let mut position = [0.0; 3];
            for component in &mut position {
                *component = read_f32_le(bytes, offset)?;
                offset = offset.checked_add(4).ok_or(AssetError::InvalidFormat)?;
            }
            let mut uv = [0.0; 2];
            for component in &mut uv {
                *component = read_f32_le(bytes, offset)?;
                offset = offset.checked_add(4).ok_or(AssetError::InvalidFormat)?;
            }
            vertices.push(Vertex3 { position, uv });
        }
        let mut indices = Vec::with_capacity(indices_len);
        for _ in 0..indices_len {
            indices.push(read_u32_le(bytes, offset)?);
            offset = offset.checked_add(4).ok_or(AssetError::InvalidFormat)?;
        }
        let mut mesh = Self::new(vertices, indices)?;
        if header.has_normals {
            let mut normals = Vec::with_capacity(vertices_len);
            for _ in 0..vertices_len {
                let mut normal = [0.0; 3];
                for component in &mut normal {
                    *component = read_f32_le(bytes, offset)?;
                    offset = offset.checked_add(4).ok_or(AssetError::InvalidFormat)?;
                }
                normals.push(normal);
            }
            mesh = mesh.with_normals(normals)?;
        }
        if header.has_colors {
            let mut colors = Vec::with_capacity(vertices_len);
            for _ in 0..vertices_len {
                let mut color = [0.0; 4];
                for component in &mut color {
                    *component = read_f32_le(bytes, offset)?;
                    offset = offset.checked_add(4).ok_or(AssetError::InvalidFormat)?;
                }
                colors.push(color);
            }
            mesh = mesh.with_colors(colors)?;
        }
        if header.has_tangents {
            let mut tangents = Vec::with_capacity(vertices_len);
            for _ in 0..vertices_len {
                let mut tangent = [0.0; 4];
                for component in &mut tangent {
                    *component = read_f32_le(bytes, offset)?;
                    offset = offset.checked_add(4).ok_or(AssetError::InvalidFormat)?;
                }
                tangents.push(tangent);
            }
            mesh = mesh.with_tangents(tangents)?;
        }
        Ok(mesh)
    }
}

struct MeshHeader {
    header_len: usize,
    has_normals: bool,
    has_colors: bool,
    has_tangents: bool,
}

fn parse_mesh_header(bytes: &[u8]) -> Result<MeshHeader, AssetError> {
    let magic = bytes.get(..8).ok_or(AssetError::InvalidFormat)?;
    if magic == MESH_MAGIC_V2 {
        return Ok(MeshHeader {
            header_len: MESH_HEADER_BYTES_V2,
            has_normals: false,
            has_colors: false,
            has_tangents: false,
        });
    }
    let (header_len, allowed_flags) = if magic == MESH_MAGIC_V3 {
        (MESH_HEADER_BYTES_V3, MESH_FLAGS_V3)
    } else if magic == MESH_MAGIC_V4 {
        (MESH_HEADER_BYTES_V4, MESH_FLAGS_V4)
    } else {
        return Err(AssetError::UnsupportedFormat);
    };
    if bytes.len() < header_len {
        return Err(AssetError::InvalidFormat);
    }
    let flags = read_u32_le(bytes, 16)?;
    if flags & !allowed_flags != 0 {
        return Err(AssetError::InvalidFormat);
    }
    Ok(MeshHeader {
        header_len,
        has_normals: flags & MESH_FLAG_NORMALS == MESH_FLAG_NORMALS,
        has_colors: flags & MESH_FLAG_COLORS == MESH_FLAG_COLORS,
        has_tangents: flags & MESH_FLAG_TANGENTS == MESH_FLAG_TANGENTS,
    })
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, AssetError> {
    let end = offset.checked_add(4).ok_or(AssetError::InvalidFormat)?;
    let slice = bytes.get(offset..end).ok_or(AssetError::InvalidFormat)?;
    let array: [u8; 4] = slice.try_into().map_err(|_| AssetError::InvalidFormat)?;
    Ok(u32::from_le_bytes(array))
}

fn read_f32_le(bytes: &[u8], offset: usize) -> Result<f32, AssetError> {
    let end = offset.checked_add(4).ok_or(AssetError::InvalidFormat)?;
    let slice = bytes.get(offset..end).ok_or(AssetError::InvalidFormat)?;
    let array: [u8; 4] = slice.try_into().map_err(|_| AssetError::InvalidFormat)?;
    Ok(f32::from_le_bytes(array))
}

pub(crate) fn validate_mesh_data(vertices: &[Vertex3], indices: &[u32]) -> Result<(), AssetError> {
    if vertices
        .iter()
        .flat_map(|v| v.position.into_iter().chain(v.uv))
        .any(|component| !component.is_finite())
    {
        return Err(AssetError::InvalidMesh);
    }
    if indices
        .iter()
        .any(|&index| !matches!(usize::try_from(index), Ok(i) if i < vertices.len()))
    {
        return Err(AssetError::InvalidMesh);
    }
    Ok(())
}

pub(crate) fn validate_normals(
    normals: &[[f32; 3]],
    vertex_count: usize,
) -> Result<(), AssetError> {
    if normals.len() != vertex_count
        || normals
            .iter()
            .any(|normal| normal.iter().any(|component| !component.is_finite()))
    {
        return Err(AssetError::InvalidMesh);
    }
    Ok(())
}

pub(crate) fn validate_colors(colors: &[[f32; 4]], vertex_count: usize) -> Result<(), AssetError> {
    if colors.len() != vertex_count
        || colors.iter().any(|color| {
            color
                .iter()
                .any(|component| !component.is_finite() || !(0.0..=1.0).contains(component))
        })
    {
        return Err(AssetError::InvalidMesh);
    }
    Ok(())
}

pub(crate) fn validate_tangents(
    tangents: &[[f32; 4]],
    vertex_count: usize,
) -> Result<(), AssetError> {
    if tangents.len() != vertex_count {
        return Err(AssetError::InvalidMesh);
    }
    for tangent in tangents {
        if tangent.iter().any(|component| !component.is_finite()) {
            return Err(AssetError::InvalidMesh);
        }
        let [x, y, z, w] = *tangent;
        if w != 1.0 && w != -1.0 {
            return Err(AssetError::InvalidMesh);
        }
        let length_squared =
            f64::from(x) * f64::from(x) + f64::from(y) * f64::from(y) + f64::from(z) * f64::from(z);
        let length = length_squared.sqrt();
        if !length.is_finite() || length <= f64::from(GA_EPSILON) {
            return Err(AssetError::InvalidMesh);
        }
    }
    Ok(())
}

pub(crate) fn normalize_direction(direction: [f32; 3]) -> Result<[f32; 3], GaError> {
    if direction.iter().any(|component| !component.is_finite()) {
        return Err(GaError::NonFinite);
    }
    let length_squared = f64::from(direction[0]) * f64::from(direction[0])
        + f64::from(direction[1]) * f64::from(direction[1])
        + f64::from(direction[2]) * f64::from(direction[2]);
    let length = length_squared.sqrt();
    if !length.is_finite() {
        return Err(GaError::NonFinite);
    }
    if length <= f64::from(GA_EPSILON) {
        return Err(GaError::DegenerateNorm);
    }
    let mut normalized = [0.0f32; 3];
    for (component, value) in direction.into_iter().enumerate() {
        let scaled = f64::from(value) / length;
        if !scaled.is_finite() || scaled.abs() > f64::from(f32::MAX) {
            return Err(GaError::NonFinite);
        }
        normalized[component] = scaled as f32;
    }
    Ok(normalized)
}

#[derive(Debug)]
/// Errors produced by asset loading, saving, and cache operations.
pub enum AssetError {
    /// Filesystem I/O error.
    Io(std::io::Error),
    /// Asset data or header is invalid.
    InvalidFormat,
    /// Asset format or version is not supported.
    UnsupportedFormat,
    /// Texture dimensions or data length are invalid.
    InvalidDimensions,
    /// Mesh topology or attributes are invalid.
    InvalidMesh,
    /// Asset exceeds the size limit.
    SizeLimit,
    /// Internal asset cache lock was poisoned.
    PoisonedLock,
    /// Image decoding or encoding error.
    Image(ImageError),
    /// Search path is not an existing directory.
    InvalidSearchPath(PathBuf),
    /// Geometric algebra conversion error.
    Ga(GaError),
    /// Pack reading or writing error.
    Pack(PackError),
    /// Mesh import error.
    MeshImport(MeshImportError),
}
impl fmt::Display for AssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "ошибка ввода-вывода ассета: {e}"),
            Self::InvalidFormat => f.write_str("недопустимый формат ассета"),
            Self::UnsupportedFormat => f.write_str("версия формата ассета не поддерживается"),
            Self::InvalidDimensions => f.write_str("недопустимые размеры ассета"),
            Self::InvalidMesh => f.write_str("недопустимые данные меша ассета"),
            Self::SizeLimit => f.write_str("ассет превышает ограничение размера"),
            Self::PoisonedLock => f.write_str("блокировка менеджера ассетов отравлена"),
            Self::Image(e) => write!(f, "ошибка изображения ассета: {e}"),
            Self::Ga(e) => write!(f, "ошибка геометрии ассета: {e}"),
            Self::Pack(e) => write!(f, "ошибка пакета ассета: {e}"),
            Self::MeshImport(e) => write!(f, "ошибка импорта меша ассета: {e}"),
            Self::InvalidSearchPath(path) => {
                write!(
                    f,
                    "путь поиска ассетов не является существующим каталогом: {}",
                    path.display()
                )
            }
        }
    }
}
impl std::error::Error for AssetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Image(error) => Some(error),
            Self::Ga(error) => Some(error),
            Self::Pack(error) => Some(error),
            Self::MeshImport(error) => Some(error),
            _ => None,
        }
    }
}
impl From<std::io::Error> for AssetError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}
impl From<ImageError> for AssetError {
    fn from(value: ImageError) -> Self {
        Self::Image(value)
    }
}
impl From<GaError> for AssetError {
    fn from(value: GaError) -> Self {
        Self::Ga(value)
    }
}
impl From<PackError> for AssetError {
    fn from(value: PackError) -> Self {
        Self::Pack(value)
    }
}
impl From<MeshImportError> for AssetError {
    fn from(value: MeshImportError) -> Self {
        Self::MeshImport(value)
    }
}

/// Metadata for one entry in a mounted `3PAK` archive.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PackEntryInfo {
    /// Entry name within the pack.
    pub name: String,
    /// Entry payload kind.
    pub kind: PackKind,
    /// Payload size in bytes.
    pub size: usize,
}

/// Internal cache key.
///
/// File-backed assets use `File(canonical path)`; pack-backed assets use
/// `Pack { pack: canonical pack path, entry }`. The two namespaces are disjoint by
/// construction, so pack entries can never collide with real files regardless of the
/// characters in a path or entry name.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum AssetKey {
    File(PathBuf),
    Pack { pack: PathBuf, entry: String },
}

impl AssetKey {
    fn is_from_pack(&self, pack: &Path) -> bool {
        matches!(self, Self::Pack { pack: owner, .. } if owner == pack)
    }
}

/// Thread-safe asset cache, pack mount table, and search-path resolver.
///
/// Texture and mesh caches are keyed by canonical file paths, so every file loading
/// method (native, image import, OBJ import, and the `load_*_auto` dispatchers) shares
/// one entry per source file and returns the same `Arc` for repeated loads. The two
/// caches are independent: saving a texture evicts any mesh cached at the same path and
/// vice versa.
///
/// `3PAK` archives can be mounted with [`Self::mount_pack`]. Pack-backed assets live
/// in the same texture/mesh caches under a separate key namespace keyed by the pair
/// `(canonical pack path, entry name)`, so they are counted by [`Self::texture_count`],
/// [`Self::mesh_count`], and [`Self::cache_len`] but never collide with file paths.
/// [`Self::pack_entries`], [`Self::load_pack_texture`], and [`Self::load_pack_mesh`]
/// auto-mount a pack that is not mounted yet; at most [`MAX_MOUNTED_PACKS`] packs may
/// be mounted at once (a further new mount fails with [`AssetError::SizeLimit`]).
///
/// Re-mounting an already mounted path replaces the reader and evicts cached assets
/// from the previous reader. [`Self::unmount_pack`] removes the mount and evicts its
/// cached assets. [`Self::clear_cache`] clears both caches while keeping mounts,
/// whereas [`Self::clear`] clears caches, search paths, and mounts.
///
/// All caches and tables are protected by `RwLock`s, so `AssetManager` is `Send + Sync`
/// and can be shared through `Arc`.
#[derive(Default)]
pub struct AssetManager {
    textures: RwLock<BTreeMap<AssetKey, Arc<TextureAsset>>>,
    meshes: RwLock<BTreeMap<AssetKey, Arc<MeshAsset>>>,
    search_paths: RwLock<Vec<PathBuf>>,
    packs: RwLock<BTreeMap<PathBuf, Arc<PackReader>>>,
}

impl AssetManager {
    #[must_use]
    /// Create an empty asset manager.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a directory to the ordered search path list used by [`Self::resolve_path`].
    ///
    /// The path must exist and be a directory; it is canonicalized before storage.
    /// Duplicate directories (including different spellings of the same canonical
    /// directory) are ignored, and existing entries keep their order.
    pub fn add_search_path(&self, path: impl AsRef<Path>) -> Result<(), AssetError> {
        let raw = path.as_ref();
        let canonical =
            fs::canonicalize(raw).map_err(|_| AssetError::InvalidSearchPath(raw.to_path_buf()))?;
        let metadata = fs::metadata(&canonical)
            .map_err(|_| AssetError::InvalidSearchPath(raw.to_path_buf()))?;
        if !metadata.is_dir() {
            return Err(AssetError::InvalidSearchPath(raw.to_path_buf()));
        }
        let mut paths = self
            .search_paths
            .write()
            .map_err(|_| AssetError::PoisonedLock)?;
        if !paths.iter().any(|existing| existing == &canonical) {
            paths.push(canonical);
        }
        Ok(())
    }

    /// Remove all configured search paths. Cached assets are left untouched.
    pub fn clear_search_paths(&self) -> Result<(), AssetError> {
        self.search_paths
            .write()
            .map_err(|_| AssetError::PoisonedLock)?
            .clear();
        Ok(())
    }

    /// Return a snapshot of the canonicalized search paths in priority order.
    pub fn search_paths(&self) -> Vec<PathBuf> {
        self.search_paths
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Resolve an asset path against the configured search paths.
    ///
    /// Returns the canonicalized path when `path` is an existing absolute path or an
    /// existing path relative to the current directory. Otherwise, search paths are
    /// tried in insertion order and the first existing regular file is returned
    /// (canonicalized). Returns `None` when no existing file matches. Poisoned lock
    /// state is treated as "no search paths" rather than panicking.
    pub fn resolve_path(&self, path: impl AsRef<Path>) -> Option<PathBuf> {
        let path = path.as_ref();
        if path.as_os_str().is_empty() {
            return None;
        }
        if path.is_absolute() {
            return canonical_existing_file(path);
        }
        if let Some(resolved) = canonical_existing_file(path) {
            return Some(resolved);
        }
        let search_paths = self
            .search_paths
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for directory in search_paths.iter() {
            if let Some(resolved) = canonical_existing_file(&directory.join(path)) {
                return Some(resolved);
            }
        }
        None
    }

    fn resolve_existing(&self, path: &Path) -> Result<PathBuf, AssetError> {
        self.resolve_path(path).ok_or_else(|| {
            AssetError::Io(io::Error::new(
                io::ErrorKind::NotFound,
                format!("asset path not found: {}", path.display()),
            ))
        })
    }

    fn cached_texture(&self, key: &AssetKey) -> Result<Option<Arc<TextureAsset>>, AssetError> {
        Ok(self
            .textures
            .read()
            .map_err(|_| AssetError::PoisonedLock)?
            .get(key)
            .cloned())
    }

    fn store_texture(
        &self,
        key: AssetKey,
        texture: Arc<TextureAsset>,
    ) -> Result<Arc<TextureAsset>, AssetError> {
        let mut textures = self
            .textures
            .write()
            .map_err(|_| AssetError::PoisonedLock)?;
        if let Some(existing) = textures.get(&key) {
            return Ok(Arc::clone(existing));
        }
        textures.insert(key, Arc::clone(&texture));
        Ok(texture)
    }

    fn cached_mesh(&self, key: &AssetKey) -> Result<Option<Arc<MeshAsset>>, AssetError> {
        Ok(self
            .meshes
            .read()
            .map_err(|_| AssetError::PoisonedLock)?
            .get(key)
            .cloned())
    }

    fn store_mesh(
        &self,
        key: AssetKey,
        mesh: Arc<MeshAsset>,
    ) -> Result<Arc<MeshAsset>, AssetError> {
        let mut meshes = self.meshes.write().map_err(|_| AssetError::PoisonedLock)?;
        if let Some(existing) = meshes.get(&key) {
            return Ok(Arc::clone(existing));
        }
        meshes.insert(key, Arc::clone(&mesh));
        Ok(mesh)
    }

    /// Load a native texture (`.3tex` binary format), resolving `path` through the
    /// search paths and sharing the canonical-path texture cache with every other
    /// texture loader.
    pub fn load_texture(&self, path: impl AsRef<Path>) -> Result<Arc<TextureAsset>, AssetError> {
        let path = self.resolve_existing(path.as_ref())?;
        let key = AssetKey::File(path.clone());
        if let Some(asset) = self.cached_texture(&key)? {
            return Ok(asset);
        }
        let texture = Arc::new(TextureAsset::decode(&read_limited(&path)?)?);
        self.store_texture(key, texture)
    }

    /// Load a texture, choosing the decoder from the file extension or magic bytes.
    ///
    /// `.png`, `.bmp`, and `.tga` files use the corresponding image decoder. Other
    /// extensions inspect magic bytes (`3TEX`, PNG signature, `BM`) and otherwise
    /// fall back to the native texture decoder. Results share the canonical-path
    /// cache with [`Self::load_texture`] and [`Self::load_texture_image`].
    pub fn load_texture_auto(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<Arc<TextureAsset>, AssetError> {
        let path = self.resolve_existing(path.as_ref())?;
        let key = AssetKey::File(path.clone());
        if let Some(asset) = self.cached_texture(&key)? {
            return Ok(asset);
        }
        let bytes = read_limited(&path)?;
        let texture = Arc::new(decode_texture_auto(&path, &bytes)?);
        self.store_texture(key, texture)
    }

    /// Load a native mesh (`.3msh` binary format), resolving `path` through the search
    /// paths and sharing the canonical-path mesh cache with every other mesh loader.
    pub fn load_mesh(&self, path: impl AsRef<Path>) -> Result<Arc<MeshAsset>, AssetError> {
        let path = self.resolve_existing(path.as_ref())?;
        let key = AssetKey::File(path.clone());
        if let Some(asset) = self.cached_mesh(&key)? {
            return Ok(asset);
        }
        let mesh = Arc::new(MeshAsset::decode(&read_limited(&path)?)?);
        self.store_mesh(key, mesh)
    }

    /// Import a Wavefront OBJ mesh from disk and cache it under the canonical source
    /// path. The on-disk file is not rewritten; use [`Self::save_mesh`] to persist the
    /// engine's native binary mesh format.
    pub fn load_mesh_obj(&self, path: impl AsRef<Path>) -> Result<Arc<MeshAsset>, AssetError> {
        let path = self.resolve_existing(path.as_ref())?;
        let key = AssetKey::File(path.clone());
        if let Some(asset) = self.cached_mesh(&key)? {
            return Ok(asset);
        }
        let bytes = read_limited(&path)?;
        let text = std::str::from_utf8(&bytes).map_err(|_| AssetError::InvalidMesh)?;
        let mesh = Arc::new(MeshAsset::from_obj(text)?);
        self.store_mesh(key, mesh)
    }

    /// Load a mesh, choosing the decoder from the file extension.
    ///
    /// `.obj` files use [`MeshAsset::from_obj`]; every other extension uses the native
    /// binary mesh decoder (validating its `3MSH` magic and version). Results share the
    /// canonical-path cache with [`Self::load_mesh`] and [`Self::load_mesh_obj`].
    pub fn load_mesh_auto(&self, path: impl AsRef<Path>) -> Result<Arc<MeshAsset>, AssetError> {
        let path = self.resolve_existing(path.as_ref())?;
        let key = AssetKey::File(path.clone());
        if let Some(asset) = self.cached_mesh(&key)? {
            return Ok(asset);
        }
        let bytes = read_limited(&path)?;
        let mesh = Arc::new(decode_mesh_auto(&path, &bytes)?);
        self.store_mesh(key, mesh)
    }

    /// Import an external image (PNG/BMP/TGA), convert it to RGBA8, and cache it under
    /// the canonical source path. The on-disk file is not rewritten; use
    /// [`Self::save_texture`] to persist the engine's native binary texture format.
    pub fn load_texture_image(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<Arc<TextureAsset>, AssetError> {
        let path = self.resolve_existing(path.as_ref())?;
        let key = AssetKey::File(path.clone());
        if let Some(asset) = self.cached_texture(&key)? {
            return Ok(asset);
        }
        let bytes = read_limited(&path)?;
        let texture = Arc::new(image::decode_image(&bytes)?);
        self.store_texture(key, texture)
    }

    /// Save a texture to the native asset file and update the cache.
    pub fn save_texture(
        &self,
        path: impl AsRef<Path>,
        texture: TextureAsset,
    ) -> Result<(), AssetError> {
        let path = path.as_ref();
        let bytes = texture.encode();
        write_asset(path, &bytes)?;
        // Canonicalize only after writing so a newly created file gets the same key as
        // subsequent loads (and evicts any mesh cached under the same canonical path).
        let key = AssetKey::File(cache_key(path));
        self.meshes
            .write()
            .map_err(|_| AssetError::PoisonedLock)?
            .remove(&key);
        self.textures
            .write()
            .map_err(|_| AssetError::PoisonedLock)?
            .insert(key, Arc::new(texture));
        Ok(())
    }
    /// Save a mesh to the native asset file and update the cache.
    pub fn save_mesh(&self, path: impl AsRef<Path>, mesh: MeshAsset) -> Result<(), AssetError> {
        let path = path.as_ref();
        let bytes = mesh.encode()?;
        write_asset(path, &bytes)?;
        let key = AssetKey::File(cache_key(path));
        self.textures
            .write()
            .map_err(|_| AssetError::PoisonedLock)?
            .remove(&key);
        self.meshes
            .write()
            .map_err(|_| AssetError::PoisonedLock)?
            .insert(key, Arc::new(mesh));
        Ok(())
    }

    /// Clear both the texture and mesh caches. Mounted packs and search paths are kept.
    pub fn clear_cache(&self) -> Result<(), AssetError> {
        let mut textures = self
            .textures
            .write()
            .map_err(|_| AssetError::PoisonedLock)?;
        let mut meshes = self.meshes.write().map_err(|_| AssetError::PoisonedLock)?;
        textures.clear();
        meshes.clear();
        Ok(())
    }

    /// Clear both caches, all search paths, and all mounted packs.
    ///
    /// Subsequent loads must re-add search paths or mount packs again; pack loads by
    /// absolute path still auto-mount.
    pub fn clear(&self) -> Result<(), AssetError> {
        let mut packs = self.packs.write().map_err(|_| AssetError::PoisonedLock)?;
        let mut textures = self
            .textures
            .write()
            .map_err(|_| AssetError::PoisonedLock)?;
        let mut meshes = self.meshes.write().map_err(|_| AssetError::PoisonedLock)?;
        let mut search_paths = self
            .search_paths
            .write()
            .map_err(|_| AssetError::PoisonedLock)?;
        packs.clear();
        textures.clear();
        meshes.clear();
        search_paths.clear();
        Ok(())
    }

    /// Number of cached textures.
    pub fn texture_count(&self) -> Result<usize, AssetError> {
        Ok(self
            .textures
            .read()
            .map_err(|_| AssetError::PoisonedLock)?
            .len())
    }

    /// Number of cached meshes.
    pub fn mesh_count(&self) -> Result<usize, AssetError> {
        Ok(self
            .meshes
            .read()
            .map_err(|_| AssetError::PoisonedLock)?
            .len())
    }

    /// Total number of cached entries across both caches.
    pub fn cache_len(&self) -> Result<usize, AssetError> {
        self.texture_count()?
            .checked_add(self.mesh_count()?)
            .ok_or(AssetError::SizeLimit)
    }

    /// Remove one texture from the cache if present, returning whether an entry was
    /// removed. The path is resolved like a load (canonicalized while the file exists).
    pub fn evict_texture(&self, path: impl AsRef<Path>) -> Result<bool, AssetError> {
        let key = AssetKey::File(self.eviction_key(path.as_ref()));
        Ok(self
            .textures
            .write()
            .map_err(|_| AssetError::PoisonedLock)?
            .remove(&key)
            .is_some())
    }

    /// Remove one mesh from the cache if present, returning whether an entry was
    /// removed. The path is resolved like a load (canonicalized while the file exists).
    pub fn evict_mesh(&self, path: impl AsRef<Path>) -> Result<bool, AssetError> {
        let key = AssetKey::File(self.eviction_key(path.as_ref()));
        Ok(self
            .meshes
            .write()
            .map_err(|_| AssetError::PoisonedLock)?
            .remove(&key)
            .is_some())
    }

    fn eviction_key(&self, path: &Path) -> PathBuf {
        self.resolve_path(path).unwrap_or_else(|| cache_key(path))
    }

    fn resolve_pack_path(&self, path: &Path) -> Result<PathBuf, AssetError> {
        self.resolve_path(path).ok_or_else(|| {
            AssetError::Pack(PackError::Io(io::Error::new(
                io::ErrorKind::NotFound,
                format!("asset pack not found: {}", path.display()),
            )))
        })
    }

    /// Ensure a resolved pack path is mounted, auto-mounting it on first use.
    ///
    /// Parse failures and the pack limit leave the mount table unchanged.
    fn ensure_pack(&self, resolved: &Path) -> Result<Arc<PackReader>, AssetError> {
        {
            let packs = self.packs.read().map_err(|_| AssetError::PoisonedLock)?;
            if let Some(pack) = packs.get(resolved) {
                return Ok(Arc::clone(pack));
            }
        }
        check_file_size_limit(resolved)?;
        let reader = Arc::new(PackReader::load_from_file(resolved)?);
        let mut packs = self.packs.write().map_err(|_| AssetError::PoisonedLock)?;
        if let Some(existing) = packs.get(resolved) {
            return Ok(Arc::clone(existing));
        }
        if packs.len() >= MAX_MOUNTED_PACKS {
            return Err(AssetError::SizeLimit);
        }
        packs.insert(resolved.to_path_buf(), Arc::clone(&reader));
        Ok(reader)
    }

    /// Mount a `3PAK` archive and return its entry count.
    ///
    /// The path is resolved through [`Self::resolve_path`] and stored under its
    /// canonical form. Mounting an already mounted path replaces the reader and evicts
    /// any cached textures/meshes loaded from the previous reader, so stale payloads
    /// are never served. Mounting a new path when [`MAX_MOUNTED_PACKS`] packs are
    /// already mounted fails with [`AssetError::SizeLimit`]. Parse and I/O failures are
    /// reported as [`AssetError::Pack`] and leave the mount table and caches unchanged.
    pub fn mount_pack(&self, path: impl AsRef<Path>) -> Result<usize, AssetError> {
        let resolved = self.resolve_pack_path(path.as_ref())?;
        check_file_size_limit(&resolved)?;
        let reader = Arc::new(PackReader::load_from_file(&resolved)?);
        let count = reader.len();
        // Lock order: packs -> textures -> meshes (never acquire packs while holding a
        // cache lock).
        let mut packs = self.packs.write().map_err(|_| AssetError::PoisonedLock)?;
        let mut textures = self
            .textures
            .write()
            .map_err(|_| AssetError::PoisonedLock)?;
        let mut meshes = self.meshes.write().map_err(|_| AssetError::PoisonedLock)?;
        if !packs.contains_key(&resolved) && packs.len() >= MAX_MOUNTED_PACKS {
            return Err(AssetError::SizeLimit);
        }
        packs.insert(resolved.clone(), reader);
        textures.retain(|key, _| !key.is_from_pack(&resolved));
        meshes.retain(|key, _| !key.is_from_pack(&resolved));
        Ok(count)
    }

    /// Unmount a `3PAK` archive, returning whether it was mounted.
    ///
    /// Cached textures and meshes loaded from this pack are evicted even if the pack
    /// was not present in the mount table. The path is resolved like a load (canonical
    /// while the file exists, otherwise the raw path is used). A later pack load by
    /// path auto-mounts again.
    pub fn unmount_pack(&self, path: impl AsRef<Path>) -> Result<bool, AssetError> {
        let key = self.eviction_key(path.as_ref());
        let mut packs = self.packs.write().map_err(|_| AssetError::PoisonedLock)?;
        let mut textures = self
            .textures
            .write()
            .map_err(|_| AssetError::PoisonedLock)?;
        let mut meshes = self.meshes.write().map_err(|_| AssetError::PoisonedLock)?;
        let removed = packs.remove(&key).is_some();
        textures.retain(|cache_key, _| !cache_key.is_from_pack(&key));
        meshes.retain(|cache_key, _| !cache_key.is_from_pack(&key));
        Ok(removed)
    }

    /// Return the canonical paths of all mounted packs in deterministic sorted order.
    pub fn mounted_packs(&self) -> Result<Vec<PathBuf>, AssetError> {
        let packs = self.packs.read().map_err(|_| AssetError::PoisonedLock)?;
        Ok(packs.keys().cloned().collect())
    }

    /// List the entries of a `3PAK` archive sorted by name.
    ///
    /// The pack is auto-mounted if it is not mounted yet (subject to
    /// [`MAX_MOUNTED_PACKS`]). Entry kind and payload size come from the validated
    /// pack index without decoding payloads.
    pub fn pack_entries(
        &self,
        pack_path: impl AsRef<Path>,
    ) -> Result<Vec<PackEntryInfo>, AssetError> {
        let resolved = self.resolve_pack_path(pack_path.as_ref())?;
        let pack = self.ensure_pack(&resolved)?;
        let mut entries = Vec::new();
        entries
            .try_reserve(pack.len())
            .map_err(|_| AssetError::SizeLimit)?;
        for name in pack.names() {
            let kind = pack
                .kind(name)
                .ok_or(AssetError::Pack(PackError::InvalidFormat))?;
            let size = pack
                .size(name)
                .ok_or(AssetError::Pack(PackError::InvalidFormat))?;
            entries.push(PackEntryInfo {
                name: name.to_owned(),
                kind,
                size,
            });
        }
        entries.sort_by(|left, right| left.name.cmp(&right.name));
        Ok(entries)
    }

    /// Load a texture entry from a `3PAK` archive and cache it.
    ///
    /// The pack is auto-mounted if it is not mounted yet. The cache key is the pair
    /// `(canonical pack path, entry)`, so repeated loads return the same `Arc`, and
    /// entries from different packs or with different names never alias. Missing
    /// entries, wrong kinds, and malformed payloads return [`AssetError::Pack`] and
    /// leave the cache untouched.
    pub fn load_pack_texture(
        &self,
        pack_path: impl AsRef<Path>,
        entry: &str,
    ) -> Result<Arc<TextureAsset>, AssetError> {
        let resolved = self.resolve_pack_path(pack_path.as_ref())?;
        let pack = self.ensure_pack(&resolved)?;
        let key = AssetKey::Pack {
            pack: resolved,
            entry: entry.to_owned(),
        };
        if let Some(asset) = self.cached_texture(&key)? {
            return Ok(asset);
        }
        let texture = Arc::new(pack.read_texture(entry)?);
        self.store_texture(key, texture)
    }

    /// Load a mesh entry from a `3PAK` archive and cache it.
    ///
    /// Follows the same auto-mount, cache-key, and error rules as
    /// [`Self::load_pack_texture`], using the mesh cache.
    pub fn load_pack_mesh(
        &self,
        pack_path: impl AsRef<Path>,
        entry: &str,
    ) -> Result<Arc<MeshAsset>, AssetError> {
        let resolved = self.resolve_pack_path(pack_path.as_ref())?;
        let pack = self.ensure_pack(&resolved)?;
        let key = AssetKey::Pack {
            pack: resolved,
            entry: entry.to_owned(),
        };
        if let Some(asset) = self.cached_mesh(&key)? {
            return Ok(asset);
        }
        let mesh = Arc::new(pack.read_mesh(entry)?);
        self.store_mesh(key, mesh)
    }
}

fn canonical_existing_file(path: &Path) -> Option<PathBuf> {
    let metadata = fs::metadata(path).ok()?;
    if !metadata.is_file() {
        return None;
    }
    fs::canonicalize(path).ok()
}

fn lowercase_extension(path: &Path) -> Option<String> {
    path.extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
}

fn decode_texture_auto(path: &Path, bytes: &[u8]) -> Result<TextureAsset, AssetError> {
    match lowercase_extension(path).as_deref() {
        Some("png") => return Ok(image::decode_png(bytes)?),
        Some("bmp") => return Ok(image::decode_bmp(bytes)?),
        Some("tga") => return Ok(image::decode_tga(bytes)?),
        _ => {}
    }
    if bytes.starts_with(b"3TEX") {
        return TextureAsset::decode(bytes);
    }
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Ok(image::decode_png(bytes)?);
    }
    if bytes.starts_with(b"BM") {
        return Ok(image::decode_bmp(bytes)?);
    }
    Err(AssetError::InvalidFormat)
}

fn decode_mesh_auto(path: &Path, bytes: &[u8]) -> Result<MeshAsset, AssetError> {
    if lowercase_extension(path).as_deref() == Some("obj") {
        let text = std::str::from_utf8(bytes).map_err(|_| AssetError::InvalidMesh)?;
        return MeshAsset::from_obj(text);
    }
    MeshAsset::decode(bytes)
}

fn write_asset(path: &Path, bytes: &[u8]) -> Result<(), AssetError> {
    if bytes.len() > MAX_ASSET_BYTES {
        return Err(AssetError::SizeLimit);
    }
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }
    let temp_path = temp_sibling_path(path);
    if let Err(error) = fs::write(&temp_path, bytes) {
        let _ = fs::remove_file(&temp_path);
        return Err(AssetError::Io(error));
    }
    if let Err(rename_error) = fs::rename(&temp_path, path) {
        // Windows cannot atomically replace an existing file via rename.
        if path.exists() {
            fs::remove_file(path).map_err(AssetError::Io)?;
            match fs::rename(&temp_path, path) {
                Ok(()) => return Ok(()),
                Err(error) => {
                    let _ = fs::remove_file(&temp_path);
                    return Err(AssetError::Io(error));
                }
            }
        }
        let _ = fs::remove_file(&temp_path);
        return Err(AssetError::Io(rename_error));
    }
    Ok(())
}

fn temp_sibling_path(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("asset");
    let pid = std::process::id();
    let mut candidate = path.with_file_name(format!(".{file_name}.{pid}.tmp"));
    if !candidate.exists() {
        return candidate;
    }
    for index in 0_u32..1024 {
        candidate = path.with_file_name(format!(".{file_name}.{pid}.{index}.tmp"));
        if !candidate.exists() {
            return candidate;
        }
    }
    path.with_file_name(format!(".{file_name}.{pid}.fallback.tmp"))
}

fn check_file_size_limit(path: &Path) -> Result<(), AssetError> {
    let metadata = fs::metadata(path)?;
    if metadata.len() > MAX_ASSET_BYTES as u64 {
        return Err(AssetError::SizeLimit);
    }
    Ok(())
}

fn read_limited(path: &Path) -> Result<Vec<u8>, AssetError> {
    check_file_size_limit(path)?;
    Ok(fs::read(path)?)
}
fn cache_key(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn parse_obj_f32(token: &str) -> Result<f32, AssetError> {
    let value: f32 = token.parse().map_err(|_| AssetError::InvalidMesh)?;
    if !value.is_finite() {
        return Err(AssetError::InvalidMesh);
    }
    Ok(value)
}

fn parse_obj_index(token: &str, count: usize) -> Result<usize, AssetError> {
    let raw: i64 = token.parse().map_err(|_| AssetError::InvalidMesh)?;
    if raw == 0 {
        return Err(AssetError::InvalidMesh);
    }
    let resolved = if raw > 0 {
        raw - 1
    } else {
        i64::try_from(count)
            .map_err(|_| AssetError::InvalidMesh)?
            .checked_add(raw)
            .ok_or(AssetError::InvalidMesh)?
    };
    let index = usize::try_from(resolved).map_err(|_| AssetError::InvalidMesh)?;
    if index >= count {
        return Err(AssetError::InvalidMesh);
    }
    Ok(index)
}

#[derive(Default)]
struct ObjNormals {
    style: Option<bool>,
    out: Vec<[f32; 3]>,
}

#[derive(Default)]
struct ObjParseState {
    positions: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    normals_store: Vec<[f32; 3]>,
    vertices: Vec<Vertex3>,
    out_normals: ObjNormals,
    indices: Vec<u32>,
}

impl ObjParseState {
    fn parse_directive(
        &mut self,
        directive: &str,
        words: std::str::SplitWhitespace<'_>,
    ) -> Result<(), AssetError> {
        match directive {
            "v" => {
                let coords = words.map(parse_obj_f32).collect::<Result<Vec<f32>, _>>()?;
                if !(3..=4).contains(&coords.len()) {
                    return Err(AssetError::InvalidMesh);
                }
                if self.positions.len() >= MAX_MESH_VERTICES {
                    return Err(AssetError::SizeLimit);
                }
                let x = *coords.first().ok_or(AssetError::InvalidMesh)?;
                let y = *coords.get(1).ok_or(AssetError::InvalidMesh)?;
                let z = *coords.get(2).ok_or(AssetError::InvalidMesh)?;
                self.positions.push([x, y, z]);
            }
            "vt" => {
                let coords = words.map(parse_obj_f32).collect::<Result<Vec<f32>, _>>()?;
                if coords.is_empty() || coords.len() > 3 {
                    return Err(AssetError::InvalidMesh);
                }
                if self.uvs.len() >= MAX_MESH_VERTICES {
                    return Err(AssetError::SizeLimit);
                }
                let u = *coords.first().ok_or(AssetError::InvalidMesh)?;
                let v = coords.get(1).copied().unwrap_or(0.0);
                self.uvs.push([u, v]);
            }
            "vn" => {
                let coords = words.map(parse_obj_f32).collect::<Result<Vec<f32>, _>>()?;
                if coords.len() != 3 {
                    return Err(AssetError::InvalidMesh);
                }
                if self.normals_store.len() >= MAX_MESH_VERTICES {
                    return Err(AssetError::SizeLimit);
                }
                let x = *coords.first().ok_or(AssetError::InvalidMesh)?;
                let y = *coords.get(1).ok_or(AssetError::InvalidMesh)?;
                let z = *coords.get(2).ok_or(AssetError::InvalidMesh)?;
                self.normals_store.push([x, y, z]);
            }
            "f" => {
                let refs: Vec<&str> = words.collect();
                parse_obj_face(
                    &refs,
                    &self.positions,
                    &self.uvs,
                    &self.normals_store,
                    &mut self.out_normals,
                    &mut self.vertices,
                    &mut self.indices,
                )?;
            }
            _ => {}
        }
        Ok(())
    }
}

fn parse_obj_face(
    refs: &[&str],
    positions: &[[f32; 3]],
    uvs: &[[f32; 2]],
    normals: &[[f32; 3]],
    out_normals: &mut ObjNormals,
    vertices: &mut Vec<Vertex3>,
    indices: &mut Vec<u32>,
) -> Result<(), AssetError> {
    if refs.len() < 3 {
        return Err(AssetError::InvalidMesh);
    }
    let added_indices = (refs.len() - 2)
        .checked_mul(3)
        .ok_or(AssetError::SizeLimit)?;
    let new_index_len = indices
        .len()
        .checked_add(added_indices)
        .ok_or(AssetError::SizeLimit)?;
    if new_index_len > MAX_MESH_INDICES {
        return Err(AssetError::SizeLimit);
    }
    let new_vertex_len = vertices
        .len()
        .checked_add(refs.len())
        .ok_or(AssetError::SizeLimit)?;
    if new_vertex_len > MAX_MESH_VERTICES {
        return Err(AssetError::SizeLimit);
    }
    vertices
        .try_reserve(refs.len())
        .map_err(|_| AssetError::SizeLimit)?;
    indices
        .try_reserve(added_indices)
        .map_err(|_| AssetError::SizeLimit)?;
    let mut parsed = Vec::new();
    parsed
        .try_reserve(refs.len())
        .map_err(|_| AssetError::SizeLimit)?;
    let mut face_has_normals: Option<bool> = None;
    for reference in refs.iter().copied() {
        let (position_index, uv_index, normal_index) =
            parse_obj_face_ref(reference, positions.len(), uvs.len(), normals.len())?;
        let has_normal = normal_index.is_some();
        match face_has_normals {
            None => face_has_normals = Some(has_normal),
            Some(expected) if expected != has_normal => {
                return Err(AssetError::InvalidMesh);
            }
            Some(_) => {}
        }
        parsed.push((position_index, uv_index, normal_index));
    }
    let face_has_normals = face_has_normals.unwrap_or(false);
    match out_normals.style {
        None => out_normals.style = Some(face_has_normals),
        Some(expected) if expected != face_has_normals => {
            return Err(AssetError::InvalidMesh);
        }
        Some(_) => {}
    }
    if face_has_normals {
        out_normals
            .out
            .try_reserve(refs.len())
            .map_err(|_| AssetError::SizeLimit)?;
    }
    let face_start = vertices.len();
    for (position_index, uv_index, normal_index) in parsed {
        let uv = match uv_index {
            Some(index) => *uvs.get(index).ok_or(AssetError::InvalidMesh)?,
            None => [0.0, 0.0],
        };
        let position = *positions
            .get(position_index)
            .ok_or(AssetError::InvalidMesh)?;
        vertices.push(Vertex3::new(position, uv));
        if let Some(normal_index) = normal_index {
            let normal = *normals.get(normal_index).ok_or(AssetError::InvalidMesh)?;
            out_normals.out.push(normal);
        }
    }
    let first = u32::try_from(face_start).map_err(|_| AssetError::SizeLimit)?;
    for i in 1..refs.len() - 1 {
        indices.push(first);
        indices.push(u32::try_from(face_start + i).map_err(|_| AssetError::SizeLimit)?);
        indices.push(u32::try_from(face_start + i + 1).map_err(|_| AssetError::SizeLimit)?);
    }
    Ok(())
}

fn parse_obj_face_ref(
    reference: &str,
    position_count: usize,
    uv_count: usize,
    normal_count: usize,
) -> Result<(usize, Option<usize>, Option<usize>), AssetError> {
    let mut parts = reference.split('/');
    let Some(position_token) = parts.next() else {
        return Err(AssetError::InvalidMesh);
    };
    if position_token.is_empty() {
        return Err(AssetError::InvalidMesh);
    }
    let position = parse_obj_index(position_token, position_count)?;
    let second = parts.next();
    let third = parts.next();
    if parts.next().is_some() {
        return Err(AssetError::InvalidMesh);
    }
    match (second, third) {
        (None, None) => Ok((position, None, None)),
        (Some(uv_token), None) => {
            if uv_token.is_empty() {
                return Err(AssetError::InvalidMesh);
            }
            Ok((position, Some(parse_obj_index(uv_token, uv_count)?), None))
        }
        (Some(uv_token), Some(normal_token)) => {
            if normal_token.is_empty() {
                return Err(AssetError::InvalidMesh);
            }
            let uv = if uv_token.is_empty() {
                None
            } else {
                Some(parse_obj_index(uv_token, uv_count)?)
            };
            let normal = Some(parse_obj_index(normal_token, normal_count)?);
            Ok((position, uv, normal))
        }
        (None, Some(_)) => Err(AssetError::InvalidMesh),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::PackWriter;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP_DIR: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = NEXT_TEMP_DIR.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "3tone_assets_{label}_{}_{}",
                std::process::id(),
                id
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn sample_texture(pixel: [u8; 4]) -> TextureAsset {
        TextureAsset::new(1, 1, pixel.to_vec()).unwrap()
    }

    fn sample_png() -> Vec<u8> {
        image::encode_png(&sample_texture([9, 8, 7, 6])).unwrap()
    }

    fn sample_bmp() -> Vec<u8> {
        // 1x1 top-down 24-bit BMP with a single RGB pixel (10, 20, 30).
        let mut bytes = vec![0_u8; 58];
        bytes[0..2].copy_from_slice(b"BM");
        bytes[2..6].copy_from_slice(&58_u32.to_le_bytes());
        bytes[10..14].copy_from_slice(&54_u32.to_le_bytes());
        bytes[14..18].copy_from_slice(&40_u32.to_le_bytes());
        bytes[18..22].copy_from_slice(&1_i32.to_le_bytes());
        bytes[22..26].copy_from_slice(&(-1_i32).to_le_bytes());
        bytes[26..28].copy_from_slice(&1_u16.to_le_bytes());
        bytes[28..30].copy_from_slice(&24_u16.to_le_bytes());
        bytes[34..38].copy_from_slice(&4_u32.to_le_bytes());
        bytes[54] = 30;
        bytes[55] = 20;
        bytes[56] = 10;
        bytes
    }

    fn sample_tga() -> Vec<u8> {
        let mut bytes = vec![0_u8; 21];
        bytes[2] = 2;
        bytes[12..14].copy_from_slice(&1_u16.to_le_bytes());
        bytes[14..16].copy_from_slice(&1_u16.to_le_bytes());
        bytes[16] = 24;
        bytes[17] = 0x20;
        bytes[18] = 30;
        bytes[19] = 20;
        bytes[20] = 10;
        bytes
    }

    fn sample_mesh() -> MeshAsset {
        MeshAsset::new(
            vec![
                Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
                Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
            ],
            vec![0, 1, 2],
        )
        .unwrap()
    }

    const SAMPLE_OBJ: &str = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/1 2/1 3/1\n";

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1.0e-5
    }

    #[test]
    fn validates_texture_layout_and_mesh_indices() {
        assert!(TextureAsset::new(2, 2, vec![0; 15]).is_err());
        let vertices = vec![Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0])];
        assert!(MeshAsset::new(vertices, vec![1]).is_err());
    }
    #[test]
    fn mesh_binary_round_trip_and_corruption_detection() {
        let mesh =
            MeshAsset::new(vec![Vertex3::new([1.0, 2.0, 3.0], [0.25, 0.75])], vec![0]).unwrap();
        assert!(!mesh.has_normals());
        assert_eq!(mesh.normals(), None);
        let bytes = mesh.encode().unwrap();
        assert_eq!(&bytes[..8], MESH_MAGIC_V3);
        assert_eq!(&bytes[16..20], &0_u32.to_le_bytes());
        assert_eq!(MeshAsset::decode(&bytes).unwrap(), mesh);
        assert!(MeshAsset::decode(&bytes[..bytes.len() - 1]).is_err());
    }

    #[test]
    fn mesh_v3_normals_round_trip_and_v2_backward_compatibility() {
        let mesh = sample_mesh()
            .with_normals(vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
            .unwrap();
        assert!(mesh.has_normals());
        assert_eq!(
            mesh.normals(),
            Some([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]].as_slice())
        );
        let bytes = mesh.to_bytes().unwrap();
        assert_eq!(&bytes[..8], MESH_MAGIC_V3);
        assert_eq!(&bytes[16..20], &MESH_FLAG_NORMALS.to_le_bytes());
        let decoded = MeshAsset::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, mesh);
        assert_eq!(decoded.normals(), mesh.normals());

        // A legacy version 2 body without a flags field decodes as a mesh without normals.
        let plain = sample_mesh();
        let mut v2 = Vec::new();
        v2.extend_from_slice(MESH_MAGIC_V2);
        v2.extend_from_slice(&(plain.vertices.len() as u32).to_le_bytes());
        v2.extend_from_slice(&(plain.indices.len() as u32).to_le_bytes());
        for vertex in &plain.vertices {
            for component in vertex.position.into_iter().chain(vertex.uv) {
                v2.extend_from_slice(&component.to_le_bytes());
            }
        }
        for index in &plain.indices {
            v2.extend_from_slice(&index.to_le_bytes());
        }
        let decoded_v2 = MeshAsset::decode(&v2).unwrap();
        assert_eq!(decoded_v2, plain);
        assert!(!decoded_v2.has_normals());
        assert_eq!(decoded_v2.normals(), None);
        assert!(matches!(
            MeshAsset::decode(&v2[..v2.len() - 1]),
            Err(AssetError::InvalidFormat)
        ));
    }

    #[test]
    fn mesh_rejects_bad_normals_and_corrupt_v3_headers() {
        let vertices = vec![
            Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
            Vertex3::new([1.0, 0.0, 0.0], [0.0, 0.0]),
        ];
        let base = MeshAsset::new(vertices, vec![0, 1, 0]).unwrap();
        assert!(matches!(
            base.clone().with_normals(vec![[0.0, 0.0, 1.0]]),
            Err(AssetError::InvalidMesh)
        ));
        assert!(matches!(
            base.clone()
                .with_normals(vec![[0.0, 0.0, 1.0], [f32::NAN, 0.0, 0.0]]),
            Err(AssetError::InvalidMesh)
        ));
        assert!(matches!(
            base.clone()
                .with_normals(vec![[0.0, 0.0, 1.0], [f32::INFINITY, 0.0, 0.0]]),
            Err(AssetError::InvalidMesh)
        ));
        let good = base
            .with_normals(vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
            .unwrap();
        let bytes = good.encode().unwrap();

        // Reserved flag bits are rejected.
        let mut bad_flags = bytes.clone();
        bad_flags[16..20].copy_from_slice(&2_u32.to_le_bytes());
        assert!(matches!(
            MeshAsset::decode(&bad_flags),
            Err(AssetError::InvalidFormat)
        ));

        // NaN in a stored normal is rejected on decode.
        let mut nan_normal = bytes.clone();
        let normal_offset =
            MESH_HEADER_BYTES_V3 + good.vertices.len() * 20 + good.indices.len() * 4;
        nan_normal[normal_offset..normal_offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(matches!(
            MeshAsset::decode(&nan_normal),
            Err(AssetError::InvalidMesh)
        ));

        // Truncated normal payload and missing trailing normals are rejected.
        assert!(matches!(
            MeshAsset::decode(&bytes[..bytes.len() - 1]),
            Err(AssetError::InvalidFormat)
        ));
        // Version 3 with the normal flag but without the flag/header bytes.
        let mut truncated_header = Vec::new();
        truncated_header.extend_from_slice(MESH_MAGIC_V3);
        truncated_header.extend_from_slice(&0_u32.to_le_bytes());
        truncated_header.extend_from_slice(&0_u32.to_le_bytes());
        assert!(matches!(
            MeshAsset::decode(&truncated_header),
            Err(AssetError::InvalidFormat)
        ));
    }

    #[test]
    fn mesh_rejects_nonfinite_uvs_and_old_format_versions() {
        let bad = vec![Vertex3::new([0.0, 0.0, 0.0], [f32::NAN, 0.0])];
        assert!(matches!(
            MeshAsset::new(bad, vec![0]),
            Err(AssetError::InvalidMesh)
        ));
        let mut old = Vec::new();
        old.extend_from_slice(b"3MSH\0\0\0\x01");
        old.extend_from_slice(&0_u32.to_le_bytes());
        old.extend_from_slice(&0_u32.to_le_bytes());
        assert!(matches!(
            MeshAsset::decode(&old),
            Err(AssetError::UnsupportedFormat)
        ));
        let mut unknown = old.clone();
        unknown[7] = 5;
        assert!(matches!(
            MeshAsset::decode(&unknown),
            Err(AssetError::UnsupportedFormat)
        ));
        let mut bad_vertices = sample_mesh();
        bad_vertices.vertices[0].position[1] = f32::NAN;
        assert!(matches!(
            bad_vertices.encode(),
            Err(AssetError::InvalidMesh)
        ));
    }

    #[test]
    fn mesh_colors_and_tangents_validate_ranges_and_lengths() {
        let base = sample_mesh();
        assert!(!base.has_colors());
        assert!(!base.has_tangents());
        assert_eq!(base.colors(), None);
        assert_eq!(base.tangents(), None);

        let colors = vec![
            [1.0, 0.5, 0.25, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.25, 0.75, 1.0, 1.0],
        ];
        let mesh = base.clone().with_colors(colors.clone()).unwrap();
        assert!(mesh.has_colors());
        assert_eq!(mesh.colors(), Some(colors.as_slice()));
        assert!(!mesh.has_tangents());

        // Wrong length, NaN/Inf, and out-of-range channels are rejected.
        assert!(matches!(
            base.clone().with_colors(vec![colors[0], colors[1]]),
            Err(AssetError::InvalidMesh)
        ));
        for bad_color in [
            [f32::NAN, 0.0, 0.0, 1.0],
            [0.0, f32::INFINITY, 0.0, 1.0],
            [-0.01, 0.0, 0.0, 1.0],
            [0.0, 1.01, 0.0, 1.0],
        ] {
            let mut bad = colors.clone();
            bad[1] = bad_color;
            assert!(matches!(
                base.clone().with_colors(bad),
                Err(AssetError::InvalidMesh)
            ));
        }

        let tangents = vec![
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, -1.0],
            [0.0, 0.0, 1.0, 1.0],
        ];
        let mesh = base.clone().with_tangents(tangents.clone()).unwrap();
        assert!(mesh.has_tangents());
        assert_eq!(mesh.tangents(), Some(tangents.as_slice()));
        assert!(!mesh.has_colors());
        assert!(matches!(
            base.clone().with_tangents(vec![tangents[0], tangents[1]]),
            Err(AssetError::InvalidMesh)
        ));
        for bad_tangent in [
            [f32::NAN, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 1.0e-7, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.5],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 2.0],
        ] {
            let mut bad = tangents.clone();
            bad[1] = bad_tangent;
            assert!(
                matches!(
                    base.clone().with_tangents(bad),
                    Err(AssetError::InvalidMesh)
                ),
                "expected rejection for {bad_tangent:?}"
            );
        }
    }

    #[test]
    fn mesh_v4_round_trip_preserves_colors_tangents_and_normals() {
        let d = std::f32::consts::FRAC_1_SQRT_2;
        let mesh = sample_mesh()
            .with_normals(vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
            .unwrap()
            .with_colors(vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 0.5],
                [0.0, 0.0, 1.0, 0.0],
            ])
            .unwrap()
            .with_tangents(vec![
                [d, d, 0.0, 1.0],
                [0.0, 1.0, 0.0, -1.0],
                [0.0, 0.0, 1.0, 1.0],
            ])
            .unwrap();
        let bytes = mesh.to_bytes().unwrap();
        assert_eq!(&bytes[..8], MESH_MAGIC_V4);
        assert_eq!(
            &bytes[16..20],
            &(MESH_FLAG_NORMALS | MESH_FLAG_COLORS | MESH_FLAG_TANGENTS).to_le_bytes()
        );
        let decoded = MeshAsset::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, mesh);
        assert_eq!(decoded.normals(), mesh.normals());
        assert_eq!(decoded.colors(), mesh.colors());
        assert_eq!(decoded.tangents(), mesh.tangents());

        // Colors-only and tangents-only meshes also use v4 with exact flag bits.
        let colors_only = sample_mesh()
            .with_colors(vec![[0.1, 0.2, 0.3, 0.4]; 3])
            .unwrap();
        let color_bytes = colors_only.to_bytes().unwrap();
        assert_eq!(&color_bytes[..8], MESH_MAGIC_V4);
        assert_eq!(&color_bytes[16..20], &MESH_FLAG_COLORS.to_le_bytes());
        assert_eq!(MeshAsset::from_bytes(&color_bytes).unwrap(), colors_only);

        let tangents_only = sample_mesh()
            .with_tangents(vec![[1.0, 0.0, 0.0, -1.0]; 3])
            .unwrap();
        let tangent_bytes = tangents_only.to_bytes().unwrap();
        assert_eq!(&tangent_bytes[..8], MESH_MAGIC_V4);
        assert_eq!(&tangent_bytes[16..20], &MESH_FLAG_TANGENTS.to_le_bytes());
        assert_eq!(
            MeshAsset::from_bytes(&tangent_bytes).unwrap(),
            tangents_only
        );

        // Meshes without colors/tangents keep emitting byte-compatible v3.
        let plain = sample_mesh()
            .with_normals(vec![[0.0, 0.0, 1.0]; 3])
            .unwrap();
        let plain_bytes = plain.to_bytes().unwrap();
        assert_eq!(&plain_bytes[..8], MESH_MAGIC_V3);
        assert_eq!(&plain_bytes[16..20], &MESH_FLAG_NORMALS.to_le_bytes());
    }

    #[test]
    fn mesh_v4_rejects_corruption_and_reserved_flags() {
        let mesh = sample_mesh()
            .with_colors(vec![[0.5, 0.5, 0.5, 1.0]; 3])
            .unwrap()
            .with_tangents(vec![[1.0, 0.0, 0.0, 1.0]; 3])
            .unwrap();
        let bytes = mesh.to_bytes().unwrap();
        // v4 rejects version-3-only flag masking: bit 3 is reserved.
        let mut bad_flags = bytes.clone();
        bad_flags[16..20].copy_from_slice(&8_u32.to_le_bytes());
        assert!(matches!(
            MeshAsset::decode(&bad_flags),
            Err(AssetError::InvalidFormat)
        ));
        // A v3 header with color/tangent bits set is invalid.
        let mut v3_flags = bytes.clone();
        v3_flags[..8].copy_from_slice(MESH_MAGIC_V3);
        assert!(matches!(
            MeshAsset::decode(&v3_flags),
            Err(AssetError::InvalidFormat)
        ));
        // Truncation and payload corruption are detected.
        assert!(matches!(
            MeshAsset::decode(&bytes[..bytes.len() - 1]),
            Err(AssetError::InvalidFormat)
        ));
        let mut out_of_range_color = bytes.clone();
        let color_offset = MESH_HEADER_BYTES_V4 + mesh.vertices.len() * 20 + mesh.indices.len() * 4;
        out_of_range_color[color_offset..color_offset + 4].copy_from_slice(&1.5_f32.to_le_bytes());
        assert!(matches!(
            MeshAsset::decode(&out_of_range_color),
            Err(AssetError::InvalidMesh)
        ));
        let mut zero_tangent = bytes;
        let tangent_offset = color_offset + mesh.vertices.len() * 16;
        zero_tangent[tangent_offset..tangent_offset + 12]
            .copy_from_slice(&[0.0_f32.to_le_bytes(); 3].concat());
        assert!(matches!(
            MeshAsset::decode(&zero_tangent),
            Err(AssetError::InvalidMesh)
        ));
    }

    #[test]
    fn transformed_mesh_preserves_colors_and_rotates_tangents() {
        let mesh = sample_mesh()
            .with_colors(vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 0.5],
                [0.0, 0.0, 1.0, 1.0],
            ])
            .unwrap()
            .with_tangents(vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, -1.0],
                [1.0, 1.0, 0.0, 1.0],
            ])
            .unwrap();
        let rotated = mesh
            .rotate([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2)
            .unwrap();
        assert_eq!(rotated.colors(), mesh.colors());
        let tangents = rotated.tangents().expect("tangents preserved");
        assert!(approx(tangents[0][0], 0.0) && approx(tangents[0][1], 1.0));
        assert_eq!(tangents[0][3], 1.0);
        assert!(approx(tangents[1][0], -1.0) && approx(tangents[1][1], 0.0));
        assert_eq!(tangents[1][3], -1.0);
        // Non-unit tangent xyz is normalized by rotation, w is untouched.
        let len = (tangents[2][0] * tangents[2][0] + tangents[2][1] * tangents[2][1]).sqrt();
        assert!(approx(len, 1.0));
        assert_eq!(tangents[2][3], 1.0);

        // Invalid stored attributes are rejected before transformation.
        let mut invalid = mesh.clone();
        invalid.colors = Some(vec![[2.0, 0.0, 0.0, 1.0]; 3]);
        assert!(matches!(
            invalid.rotate([0.0, 0.0, 1.0], 0.1),
            Err(AssetError::InvalidMesh)
        ));
        let mut invalid_tangent = mesh;
        invalid_tangent.tangents = Some(vec![[0.0, 0.0, 0.0, 1.0]; 3]);
        assert!(matches!(
            invalid_tangent.rotate([0.0, 0.0, 1.0], 0.1),
            Err(AssetError::InvalidMesh)
        ));
    }

    #[test]
    fn obj_parses_quad_with_uvs_into_two_triangles() {
        let obj = "\
# unit quad
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3 4/4
";
        let mesh = MeshAsset::from_obj(obj).unwrap();
        assert_eq!(
            mesh.vertices,
            vec![
                Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
                Vertex3::new([1.0, 1.0, 0.0], [1.0, 1.0]),
                Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
            ]
        );
        assert_eq!(mesh.indices, vec![0, 1, 2, 0, 2, 3]);
    }

    #[test]
    fn obj_triangulates_pentagon_with_fan() {
        let obj = "\
v 0 0 0
v 1 0 0
v 2 1 0
v 1 2 0
v 0 1 0
f 1 2 3 4 5
";
        let mesh = MeshAsset::from_obj(obj).unwrap();
        assert_eq!(mesh.vertices.len(), 5);
        assert_eq!(mesh.indices, vec![0, 1, 2, 0, 2, 3, 0, 3, 4]);
    }

    #[test]
    fn obj_parses_negative_indices_and_face_reference_forms() {
        let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
vt 0.25 0.5
vt 0.75
vt 1 1
vn 0 0 1
f -3/-3/-1 -2/-2/-1 -1/-1/-1
f 1//1 2//1 3//1
f 1/1/1 2/2/1 3/3/1
";
        let mesh = MeshAsset::from_obj(obj).unwrap();
        assert_eq!(mesh.vertices.len(), 9);
        assert_eq!(
            mesh.vertices[..3],
            [
                Vertex3::new([0.0, 0.0, 0.0], [0.25, 0.5]),
                Vertex3::new([1.0, 0.0, 0.0], [0.75, 0.0]),
                Vertex3::new([0.0, 1.0, 0.0], [1.0, 1.0]),
            ]
        );
        assert_eq!(
            mesh.vertices[3..6],
            [
                Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                Vertex3::new([1.0, 0.0, 0.0], [0.0, 0.0]),
                Vertex3::new([0.0, 1.0, 0.0], [0.0, 0.0]),
            ]
        );
        assert_eq!(mesh.indices, vec![0, 1, 2, 3, 4, 5, 6, 7, 8]);
        let normals = mesh.normals().unwrap();
        assert_eq!(normals.len(), 9);
        assert!(normals.iter().all(|normal| *normal == [0.0, 0.0, 1.0]));

        let uv_only = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0.25 0.5\nvt 0.75\nvt 1 1\nf 1/1 2/2 3/3\n";
        let mesh = MeshAsset::from_obj(uv_only).unwrap();
        assert!(!mesh.has_normals());
        assert_eq!(mesh.normals(), None);
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.indices, vec![0, 1, 2]);
    }

    #[test]
    fn obj_imports_vn_per_vertex_and_rejects_mixed_normal_references() {
        let obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
vt 0.25 0.5
vn 0 0 1
vn 0 1 0
f 1/1/1 2/1/2 3/1/1
f 1//2 2//1 3//2
";
        let mesh = MeshAsset::from_obj(obj).unwrap();
        assert!(mesh.has_normals());
        assert_eq!(
            mesh.normals().unwrap(),
            &[
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
            ]
        );

        // Normals declared but never referenced leave the mesh without normals.
        let unused = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1 2 3\n";
        let mesh = MeshAsset::from_obj(unused).unwrap();
        assert!(!mesh.has_normals());

        let mixed_faces = "\
v 0 0 0
v 1 0 0
v 0 1 0
vn 0 0 1
f 1//1 2//1 3//1
f 1 2 3
";
        assert!(matches!(
            MeshAsset::from_obj(mixed_faces),
            Err(AssetError::InvalidMesh)
        ));

        let mixed_within_face = "\
v 0 0 0
v 1 0 0
v 0 1 0
vn 0 0 1
f 1//1 2 3//1
";
        assert!(matches!(
            MeshAsset::from_obj(mixed_within_face),
            Err(AssetError::InvalidMesh)
        ));

        let mixed_uv_forms_with_normals = "\
v 0 0 0
v 1 0 0
v 0 1 0
vt 0.5 0.5
vn 0 0 1
f 1/1/1 2//1 3//1
";
        let mesh = MeshAsset::from_obj(mixed_uv_forms_with_normals).unwrap();
        assert_eq!(mesh.vertices[0].uv, [0.5, 0.5]);
        assert_eq!(mesh.vertices[1].uv, [0.0, 0.0]);
        assert!(mesh.has_normals());
    }

    #[test]
    fn obj_defaults_missing_uv_and_ignores_unknown_directives() {
        let obj = "\
o object
g group
s off
mtllib test.mtl
usemtl test
vp 0.5 0.5
l 1 2
p 1
v 1 2 3 4
v 2 2 3
v 1 3 3
f 1 2 3
";
        let mesh = MeshAsset::from_obj(obj).unwrap();
        assert_eq!(
            mesh.vertices,
            vec![
                Vertex3::new([1.0, 2.0, 3.0], [0.0, 0.0]),
                Vertex3::new([2.0, 2.0, 3.0], [0.0, 0.0]),
                Vertex3::new([1.0, 3.0, 3.0], [0.0, 0.0]),
            ]
        );
        assert_eq!(mesh.indices, vec![0, 1, 2]);
    }

    #[test]
    fn obj_empty_input_is_an_empty_mesh() {
        let mesh = MeshAsset::from_obj("").unwrap();
        assert!(mesh.vertices.is_empty());
        assert!(mesh.indices.is_empty());
        let mesh = MeshAsset::from_obj("# only comments\nmtllib x.mtl\no empty\n").unwrap();
        assert!(mesh.vertices.is_empty());
        assert!(mesh.indices.is_empty());
    }

    #[test]
    fn obj_rejects_invalid_indices_numbers_and_faces() {
        let bad_inputs = [
            // Index zero and out-of-range references.
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf -4 1 2",
            "f 1 2 3",
            // UV and normal references must exist and be in range.
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/0 2/1 3/1",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/2 2/1 3/1",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1//1 2//1 3//1",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//2 2//1 3//1",
            // Malformed face references and too few face vertices.
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/1 2/x 3/1",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1/ 2 3",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1/1/1/1 2/1/1 3/1/1",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf",
            // Malformed or non-finite values.
            "v 1 2",
            "v 1 2 3 4 5",
            "v nan 0 0",
            "v inf 0 0",
            "v 0 0 0\nv x 0 0",
            "v 0 0 0\nvt nan 0",
            "v 0 0 0\nvt inf",
            "v 0 0 0\nvt 0 x",
            "v 0 0 0\nvt",
            "v 0 0 0\nvn 0 0",
            "v 0 0 0\nvn 0 nan 0",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 99999999999999999999 1 2",
        ];
        for input in bad_inputs {
            assert!(
                matches!(MeshAsset::from_obj(input), Err(AssetError::InvalidMesh)),
                "expected InvalidMesh for {input:?}"
            );
        }
    }

    #[test]
    fn obj_enforces_size_limits() {
        let input = "v 0 0 0\n";
        assert!(matches!(
            MeshAsset::from_obj_limited(input, 4),
            Err(AssetError::SizeLimit)
        ));
        assert!(MeshAsset::from_obj_limited(input, input.len()).is_ok());
    }

    #[test]
    fn load_mesh_obj_parses_and_caches_canonical_path() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("3tone_mesh_obj_{}_{}.obj", std::process::id(), id));
        let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/1 2/1 3/1\n";
        fs::write(&path, obj).unwrap();
        let manager = AssetManager::new();
        let first = manager.load_mesh_obj(&path);
        let second = manager.load_mesh_obj(&path);
        let _ = fs::remove_file(&path);
        let first = first.unwrap();
        let second = second.unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(*first, MeshAsset::from_obj(obj).unwrap());
    }

    #[test]
    fn load_mesh_obj_rejects_non_utf8_and_invalid_obj() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "3tone_mesh_obj_bad_{}_{}.obj",
            std::process::id(),
            id
        ));
        fs::write(&path, [0xff_u8, 0xfe]).unwrap();
        let manager = AssetManager::new();
        let non_utf8 = manager.load_mesh_obj(&path);
        fs::write(&path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n").unwrap();
        let bad_mesh = manager.load_mesh_obj(&path);
        let _ = fs::remove_file(&path);
        assert!(matches!(non_utf8, Err(AssetError::InvalidMesh)));
        assert!(matches!(bad_mesh, Err(AssetError::InvalidMesh)));
    }

    #[test]
    fn search_paths_resolve_order_duplicates_absolute_and_missing() {
        let temp = TempDir::new("search");
        let first = temp.path().join("first");
        let second = temp.path().join("second");
        fs::create_dir_all(&first).unwrap();
        fs::create_dir_all(&second).unwrap();
        fs::write(first.join("shared.txt"), b"first").unwrap();
        fs::write(second.join("shared.txt"), b"second").unwrap();
        fs::write(second.join("only.txt"), b"only").unwrap();

        let manager = AssetManager::new();
        assert!(manager.search_paths().is_empty());
        manager.add_search_path(&first).unwrap();
        manager.add_search_path(&second).unwrap();
        manager.add_search_path(&first).unwrap();
        manager.add_search_path(first.join(".")).unwrap();

        let canonical_first = fs::canonicalize(&first).unwrap();
        let canonical_second = fs::canonicalize(&second).unwrap();
        assert_eq!(
            manager.search_paths(),
            vec![canonical_first.clone(), canonical_second.clone()]
        );

        assert_eq!(
            manager.resolve_path("shared.txt"),
            Some(canonical_first.join("shared.txt"))
        );
        assert_eq!(
            manager.resolve_path("only.txt"),
            Some(canonical_second.join("only.txt"))
        );
        assert_eq!(
            manager.resolve_path(second.join("shared.txt")),
            Some(canonical_second.join("shared.txt"))
        );
        assert_eq!(manager.resolve_path("definitely_missing_asset.txt"), None);
        assert_eq!(manager.resolve_path(""), None);

        manager.clear_search_paths().unwrap();
        assert!(manager.search_paths().is_empty());
        assert_eq!(manager.resolve_path("shared.txt"), None);
    }

    #[test]
    fn add_search_path_rejects_missing_paths_and_files() {
        let temp = TempDir::new("search_bad");
        let file = temp.path().join("not_a_directory.txt");
        fs::write(&file, b"x").unwrap();
        let manager = AssetManager::new();

        assert!(matches!(
            manager.add_search_path(temp.path().join("missing_dir")),
            Err(AssetError::InvalidSearchPath(_))
        ));
        assert!(matches!(
            manager.add_search_path(&file),
            Err(AssetError::InvalidSearchPath(_))
        ));
        assert!(manager.search_paths().is_empty());
        assert_eq!(
            manager.resolve_path(&file),
            Some(fs::canonicalize(&file).unwrap())
        );
        assert_eq!(manager.resolve_path(temp.path().join("missing.3tex")), None);
    }

    #[test]
    fn load_texture_auto_handles_native_image_formats_magic_and_errors() {
        let temp = TempDir::new("texture_auto");
        let native_texture = sample_texture([1, 2, 3, 4]);
        let native_path = temp.path().join("native.3tex");
        fs::write(&native_path, native_texture.encode()).unwrap();
        let png_path = temp.path().join("image.png");
        fs::write(&png_path, sample_png()).unwrap();
        let bmp_path = temp.path().join("image.bmp");
        fs::write(&bmp_path, sample_bmp()).unwrap();
        let tga_path = temp.path().join("image.tga");
        fs::write(&tga_path, sample_tga()).unwrap();
        let magic_png_path = temp.path().join("magic_png.dat");
        fs::write(&magic_png_path, sample_png()).unwrap();
        let magic_bmp_path = temp.path().join("magic_bmp.dat");
        fs::write(&magic_bmp_path, sample_bmp()).unwrap();
        let magic_native_path = temp.path().join("magic_native.bin");
        fs::write(&magic_native_path, native_texture.encode()).unwrap();
        let broken_png_path = temp.path().join("broken.png");
        fs::write(&broken_png_path, b"not a png").unwrap();
        let broken_bin_path = temp.path().join("broken.bin");
        fs::write(&broken_bin_path, b"not an asset").unwrap();

        let manager = AssetManager::new();
        let native = manager.load_texture_auto(&native_path).unwrap();
        assert_eq!(*native, native_texture);
        assert_eq!(manager.texture_count().unwrap(), 1);
        let native_again = manager.load_texture_auto(&native_path).unwrap();
        assert!(Arc::ptr_eq(&native, &native_again));
        let native_via_legacy = manager.load_texture(&native_path).unwrap();
        assert!(Arc::ptr_eq(&native, &native_via_legacy));
        assert_eq!(manager.texture_count().unwrap(), 1);

        let png = manager.load_texture_auto(&png_path).unwrap();
        assert_eq!(png.rgba8, vec![9, 8, 7, 6]);
        let png_via_image = manager.load_texture_image(&png_path).unwrap();
        assert!(Arc::ptr_eq(&png, &png_via_image));
        assert_eq!(manager.texture_count().unwrap(), 2);

        let bmp_via_image = manager.load_texture_image(&bmp_path).unwrap();
        assert_eq!(bmp_via_image.rgba8, vec![10, 20, 30, 255]);
        let bmp = manager.load_texture_auto(&bmp_path).unwrap();
        assert!(Arc::ptr_eq(&bmp_via_image, &bmp));
        let tga = manager.load_texture_auto(&tga_path).unwrap();
        assert_eq!(tga.rgba8, vec![10, 20, 30, 255]);
        let magic_png = manager.load_texture_auto(&magic_png_path).unwrap();
        assert_eq!(magic_png.rgba8, vec![9, 8, 7, 6]);
        let magic_bmp = manager.load_texture_auto(&magic_bmp_path).unwrap();
        assert_eq!(magic_bmp.rgba8, vec![10, 20, 30, 255]);
        let magic_native = manager.load_texture_auto(&magic_native_path).unwrap();
        assert_eq!(*magic_native, native_texture);
        let magic_native_again = manager.load_texture_auto(&magic_native_path).unwrap();
        assert!(Arc::ptr_eq(&magic_native, &magic_native_again));
        assert_eq!(manager.texture_count().unwrap(), 7);

        assert!(matches!(
            manager.load_texture_auto(&broken_png_path),
            Err(AssetError::Image(
                ImageError::InvalidFormat | ImageError::UnsupportedFormat
            ))
        ));
        assert!(matches!(
            manager.load_texture_auto(&broken_bin_path),
            Err(AssetError::InvalidFormat)
        ));
        assert!(matches!(
            manager.load_texture_auto(temp.path().join("missing.3tex")),
            Err(AssetError::Io(error)) if error.kind() == io::ErrorKind::NotFound
        ));
        assert_eq!(manager.texture_count().unwrap(), 7);
    }

    #[test]
    fn load_mesh_auto_handles_native_obj_magic_and_errors() {
        let temp = TempDir::new("mesh_auto");
        let native_mesh = sample_mesh();
        let native_path = temp.path().join("mesh.3msh");
        fs::write(&native_path, native_mesh.encode().unwrap()).unwrap();
        let magic_path = temp.path().join("magic.bin");
        fs::write(&magic_path, native_mesh.encode().unwrap()).unwrap();
        let obj_path = temp.path().join("shape.obj");
        fs::write(&obj_path, SAMPLE_OBJ).unwrap();
        let bad_bin_path = temp.path().join("bad.bin");
        fs::write(&bad_bin_path, b"garbage").unwrap();
        let bad_obj_path = temp.path().join("bad.obj");
        fs::write(&bad_obj_path, [0xff_u8, 0xfe]).unwrap();
        let old_version_path = temp.path().join("old.3msh");
        let mut old_version = b"3MSH\0\0\0\x01".to_vec();
        old_version.extend_from_slice(&0_u32.to_le_bytes());
        old_version.extend_from_slice(&0_u32.to_le_bytes());
        fs::write(&old_version_path, old_version).unwrap();

        let manager = AssetManager::new();
        let native = manager.load_mesh_auto(&native_path).unwrap();
        assert_eq!(*native, native_mesh);
        assert_eq!(manager.mesh_count().unwrap(), 1);
        let native_again = manager.load_mesh_auto(&native_path).unwrap();
        assert!(Arc::ptr_eq(&native, &native_again));
        let native_via_legacy = manager.load_mesh(&native_path).unwrap();
        assert!(Arc::ptr_eq(&native, &native_via_legacy));

        let magic = manager.load_mesh_auto(&magic_path).unwrap();
        assert_eq!(*magic, native_mesh);
        let magic_again = manager.load_mesh_auto(&magic_path).unwrap();
        assert!(Arc::ptr_eq(&magic, &magic_again));

        let obj = manager.load_mesh_auto(&obj_path).unwrap();
        assert_eq!(*obj, MeshAsset::from_obj(SAMPLE_OBJ).unwrap());
        let obj_via_legacy = manager.load_mesh_obj(&obj_path).unwrap();
        assert!(Arc::ptr_eq(&obj, &obj_via_legacy));
        assert_eq!(manager.mesh_count().unwrap(), 3);

        assert!(matches!(
            manager.load_mesh_auto(&bad_bin_path),
            Err(AssetError::InvalidFormat)
        ));
        assert!(matches!(
            manager.load_mesh_auto(&bad_obj_path),
            Err(AssetError::InvalidMesh)
        ));
        assert!(matches!(
            manager.load_mesh_auto(&old_version_path),
            Err(AssetError::UnsupportedFormat)
        ));
        assert!(matches!(
            manager.load_mesh_auto(temp.path().join("missing.3msh")),
            Err(AssetError::Io(error)) if error.kind() == io::ErrorKind::NotFound
        ));
        assert_eq!(manager.mesh_count().unwrap(), 3);
    }

    #[test]
    fn all_loaders_resolve_relative_paths_through_search_paths() {
        let temp = TempDir::new("resolve_load");
        let assets = temp.path().join("assets");
        fs::create_dir_all(&assets).unwrap();
        let native_texture = sample_texture([5, 6, 7, 8]);
        fs::write(assets.join("tex.3tex"), native_texture.encode()).unwrap();
        fs::write(assets.join("image.png"), sample_png()).unwrap();
        let native_mesh = sample_mesh();
        fs::write(assets.join("mesh.3msh"), native_mesh.encode().unwrap()).unwrap();
        fs::write(assets.join("shape.obj"), SAMPLE_OBJ).unwrap();

        let manager = AssetManager::new();
        manager.add_search_path(&assets).unwrap();
        let texture = manager.load_texture_auto("tex.3tex").unwrap();
        assert_eq!(*texture, native_texture);
        assert!(Arc::ptr_eq(
            &texture,
            &manager.load_texture("tex.3tex").unwrap()
        ));
        let png = manager.load_texture_image("image.png").unwrap();
        assert_eq!(png.rgba8, vec![9, 8, 7, 6]);
        assert!(Arc::ptr_eq(
            &png,
            &manager.load_texture_auto("image.png").unwrap()
        ));
        let mesh = manager.load_mesh_auto("mesh.3msh").unwrap();
        assert_eq!(*mesh, native_mesh);
        assert!(Arc::ptr_eq(&mesh, &manager.load_mesh("mesh.3msh").unwrap()));
        let obj = manager.load_mesh_auto("shape.obj").unwrap();
        assert_eq!(*obj, MeshAsset::from_obj(SAMPLE_OBJ).unwrap());
        assert!(Arc::ptr_eq(
            &obj,
            &manager.load_mesh_obj("shape.obj").unwrap()
        ));

        manager.clear_search_paths().unwrap();
        assert!(matches!(
            manager.load_texture_auto("tex.3tex"),
            Err(AssetError::Io(error)) if error.kind() == io::ErrorKind::NotFound
        ));
    }

    #[test]
    fn cache_management_counts_eviction_clear_and_isolation() {
        let temp = TempDir::new("cache");
        let texture_path = temp.path().join("tex.3tex");
        fs::write(&texture_path, sample_texture([1, 2, 3, 4]).encode()).unwrap();
        let mesh_path = temp.path().join("mesh.3msh");
        fs::write(&mesh_path, sample_mesh().encode().unwrap()).unwrap();

        let manager = AssetManager::new();
        assert_eq!(manager.cache_len().unwrap(), 0);
        manager.load_texture_auto(&texture_path).unwrap();
        manager.load_mesh_auto(&mesh_path).unwrap();
        assert_eq!(manager.texture_count().unwrap(), 1);
        assert_eq!(manager.mesh_count().unwrap(), 1);
        assert_eq!(manager.cache_len().unwrap(), 2);

        assert!(manager.evict_texture(&texture_path).unwrap());
        assert!(!manager.evict_texture(&texture_path).unwrap());
        assert_eq!(manager.texture_count().unwrap(), 0);
        assert_eq!(manager.mesh_count().unwrap(), 1);
        assert!(manager.evict_mesh(&mesh_path).unwrap());
        assert!(!manager.evict_mesh(&mesh_path).unwrap());
        assert_eq!(manager.cache_len().unwrap(), 0);

        manager.add_search_path(temp.path()).unwrap();
        manager.load_texture("tex.3tex").unwrap();
        manager.load_mesh("mesh.3msh").unwrap();
        manager.clear_cache().unwrap();
        assert_eq!(manager.texture_count().unwrap(), 0);
        assert_eq!(manager.mesh_count().unwrap(), 0);
        assert_eq!(manager.cache_len().unwrap(), 0);

        manager.load_texture("tex.3tex").unwrap();
        manager.clear_search_paths().unwrap();
        assert_eq!(manager.texture_count().unwrap(), 1);
        manager.clear_cache().unwrap();

        let shared_path = temp.path().join("shared.bin");
        manager
            .save_texture(&shared_path, sample_texture([4, 3, 2, 1]))
            .unwrap();
        assert_eq!(manager.texture_count().unwrap(), 1);
        assert_eq!(manager.mesh_count().unwrap(), 0);
        manager.save_mesh(&shared_path, sample_mesh()).unwrap();
        assert_eq!(manager.texture_count().unwrap(), 0);
        assert_eq!(manager.mesh_count().unwrap(), 1);
        assert_eq!(manager.cache_len().unwrap(), 1);
        manager
            .save_texture(&shared_path, sample_texture([8, 7, 6, 5]))
            .unwrap();
        assert_eq!(manager.texture_count().unwrap(), 1);
        assert_eq!(manager.mesh_count().unwrap(), 0);
    }

    fn assert_vec3_close(actual: [f32; 3], expected: [f32; 3]) {
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= 1e-5,
                "expected {expected:?}, got {actual:?}"
            );
        }
    }

    #[test]
    fn mesh_transformed_identity_rotation_translation_and_composition() {
        let mesh = sample_mesh();
        let original = mesh.clone();

        let identity = mesh.transformed(&Motor::identity()).unwrap();
        assert_eq!(identity, mesh);
        assert_eq!(mesh, original);
        assert!(!identity.has_normals());

        let rotation = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        let rotated = mesh.transformed(&rotation).unwrap();
        assert_vec3_close(rotated.vertices[0].position, [0.0, 0.0, 0.0]);
        assert_vec3_close(rotated.vertices[1].position, [0.0, 1.0, 0.0]);
        assert_vec3_close(rotated.vertices[2].position, [-1.0, 0.0, 0.0]);
        assert_eq!(rotated.indices, mesh.indices);
        for (new, old) in rotated.vertices.iter().zip(&mesh.vertices) {
            assert_eq!(new.uv, old.uv);
        }
        assert_eq!(mesh, original);

        let translation = Motor::translation(2.0, -3.0, 4.0).unwrap();
        let translated = mesh.transformed(&translation).unwrap();
        assert_vec3_close(translated.vertices[0].position, [2.0, -3.0, 4.0]);
        assert_vec3_close(translated.vertices[1].position, [3.0, -3.0, 4.0]);
        assert_vec3_close(translated.vertices[2].position, [2.0, -2.0, 4.0]);
        assert_eq!(translated.indices, mesh.indices);
        for (new, old) in translated.vertices.iter().zip(&mesh.vertices) {
            assert_eq!(new.uv, old.uv);
        }

        let combined = Motor::from_axis_angle(
            [0.0, 0.0, 1.0],
            std::f32::consts::FRAC_PI_2,
            [10.0, 20.0, 30.0],
        )
        .unwrap();
        let composed = mesh.transformed(&combined).unwrap();
        assert_vec3_close(composed.vertices[1].position, [10.0, 21.0, 30.0]);
        let combined_translation = Motor::translation(10.0, 20.0, 30.0).unwrap();
        let sequential = mesh.transformed(&rotation).unwrap();
        let sequential = sequential.transformed(&combined_translation).unwrap();
        let manual = combined_translation.compose(&rotation).unwrap();
        let manual = mesh.transformed(&manual).unwrap();
        for (actual, expected) in composed.vertices.iter().zip(&sequential.vertices) {
            assert_vec3_close(actual.position, expected.position);
            assert_eq!(actual.uv, expected.uv);
        }
        for (actual, expected) in composed.vertices.iter().zip(&manual.vertices) {
            assert_vec3_close(actual.position, expected.position);
            assert_eq!(actual.uv, expected.uv);
        }
        assert_eq!(mesh, original);

        assert_eq!(mesh.translate([2.0, -3.0, 4.0]).unwrap(), translated);
        assert_eq!(
            mesh.rotate([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2)
                .unwrap(),
            rotated
        );

        let mut in_place = mesh.clone();
        in_place.transformed_in_place(&rotation).unwrap();
        assert_eq!(in_place, rotated);
        assert_eq!(mesh, original);
    }

    #[test]
    fn mesh_transformed_rotates_and_normalizes_normals_ignoring_translation() {
        let mesh = sample_mesh()
            .with_normals(vec![[0.0, 0.0, 1.0]; 3])
            .unwrap();
        let original = mesh.clone();

        let rotation = Motor::rotation([1.0, 0.0, 0.0], std::f32::consts::FRAC_PI_2).unwrap();
        let rotated = mesh.transformed(&rotation).unwrap();
        let normals = rotated.normals().unwrap();
        assert_eq!(normals.len(), 3);
        for normal in normals {
            assert_vec3_close(*normal, [0.0, -1.0, 0.0]);
        }
        assert_eq!(mesh, original);

        let translation = Motor::translation(10.0, -20.0, 30.0).unwrap();
        let translated = mesh.transformed(&translation).unwrap();
        for normal in translated.normals().unwrap() {
            assert_vec3_close(*normal, [0.0, 0.0, 1.0]);
        }
        assert_vec3_close(translated.vertices[0].position, [10.0, -20.0, 30.0]);

        let scaled = sample_mesh()
            .with_normals(vec![
                [0.0, 0.0, 5.0],
                [f32::MAX, 0.0, 0.0],
                [0.0, -3.0, 0.0],
            ])
            .unwrap();
        let unit = scaled.transformed(&Motor::identity()).unwrap();
        let normals = unit.normals().unwrap();
        assert_vec3_close(normals[0], [0.0, 0.0, 1.0]);
        assert_vec3_close(normals[1], [1.0, 0.0, 0.0]);
        assert_vec3_close(normals[2], [0.0, -1.0, 0.0]);
    }

    #[test]
    fn mesh_transformed_rejects_invalid_data_and_degenerate_normals() {
        let mesh = sample_mesh();
        let identity = Motor::identity();

        let zero_normal = sample_mesh()
            .with_normals(vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
            .unwrap();
        assert!(matches!(
            zero_normal.transformed(&identity),
            Err(AssetError::Ga(GaError::DegenerateNorm))
        ));

        let mut nan_normal = sample_mesh()
            .with_normals(vec![[0.0, 0.0, 1.0]; 3])
            .unwrap();
        nan_normal.normals = Some(vec![[f32::NAN, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]);
        assert!(matches!(
            nan_normal.transformed(&identity),
            Err(AssetError::InvalidMesh)
        ));

        let mut nan_position = mesh.clone();
        nan_position.vertices[1].position[0] = f32::NAN;
        assert!(matches!(
            nan_position.transformed(&identity),
            Err(AssetError::InvalidMesh)
        ));

        let mut bad_index = mesh.clone();
        bad_index.indices[0] = 99;
        assert!(matches!(
            bad_index.transformed(&identity),
            Err(AssetError::InvalidMesh)
        ));

        let huge = MeshAsset::new(
            vec![Vertex3::new([f32::MAX, 0.0, 0.0], [0.0, 0.0])],
            vec![0],
        )
        .unwrap();
        let overflow = Motor::translation(f32::MAX, 0.0, 0.0).unwrap();
        assert!(matches!(
            huge.transformed(&overflow),
            Err(AssetError::Ga(GaError::NonFinite))
        ));

        assert!(matches!(
            mesh.translate([f32::NAN, 0.0, 0.0]),
            Err(AssetError::Ga(GaError::NonFinite))
        ));
        assert!(matches!(
            mesh.rotate([0.0, 0.0, 0.0], 1.0),
            Err(AssetError::Ga(GaError::DegenerateAxis))
        ));

        let mut untouched = huge.clone();
        assert!(matches!(
            untouched.transformed_in_place(&overflow),
            Err(AssetError::Ga(GaError::NonFinite))
        ));
        assert_eq!(untouched, huge);
    }

    #[test]
    fn asset_error_ga_display_and_conversion() {
        let error = AssetError::from(GaError::DegenerateNorm);
        assert!(matches!(error, AssetError::Ga(GaError::DegenerateNorm)));
        let message = error.to_string();
        assert!(message.contains("ошибка геометрии ассета"));
        assert!(message.contains("normalise"));
        assert!(AssetError::Ga(GaError::NonFinite)
            .to_string()
            .contains("non-finite"));
        let invalid_mesh = AssetError::InvalidMesh.to_string();
        assert!(invalid_mesh.contains("недопустимые данные меша"));
        assert!(invalid_mesh
            .chars()
            .any(|ch| ('\u{0410}'..='\u{044f}').contains(&ch) || ch == 'ё' || ch == 'Ё'));
    }

    #[test]
    fn pack_mount_list_and_load_cached_assets() {
        let temp = TempDir::new("pack_mount");
        let texture = sample_texture([11, 22, 33, 44]);
        let plain_mesh = sample_mesh();
        let normal_mesh = sample_mesh()
            .with_normals(vec![[0.0, 0.0, 1.0]; 3])
            .unwrap();
        let blob = vec![1_u8, 2, 3, 4, 5];
        let pack_path = temp.path().join("assets.3pak");
        let mut writer = PackWriter::new();
        writer.add_texture("tex/checker", &texture).unwrap();
        writer.add_mesh("mesh/plain", &plain_mesh).unwrap();
        writer.add_mesh("mesh/normal", &normal_mesh).unwrap();
        writer.add_blob("data/blob", blob.clone()).unwrap();
        writer.write_to_file(&pack_path).unwrap();

        let manager = AssetManager::new();
        assert_eq!(manager.mount_pack(&pack_path).unwrap(), 4);
        let canonical = fs::canonicalize(&pack_path).unwrap();
        assert_eq!(manager.mounted_packs().unwrap(), vec![canonical.clone()]);
        // Mounting the same path again replaces the mount without duplicating it.
        assert_eq!(manager.mount_pack(&pack_path).unwrap(), 4);
        assert_eq!(manager.mounted_packs().unwrap(), vec![canonical.clone()]);

        let entries = manager.pack_entries(&pack_path).unwrap();
        assert_eq!(
            entries,
            vec![
                PackEntryInfo {
                    name: "data/blob".to_owned(),
                    kind: PackKind::Blob,
                    size: blob.len(),
                },
                PackEntryInfo {
                    name: "mesh/normal".to_owned(),
                    kind: PackKind::Mesh,
                    size: normal_mesh.to_bytes().unwrap().len(),
                },
                PackEntryInfo {
                    name: "mesh/plain".to_owned(),
                    kind: PackKind::Mesh,
                    size: plain_mesh.to_bytes().unwrap().len(),
                },
                PackEntryInfo {
                    name: "tex/checker".to_owned(),
                    kind: PackKind::Texture,
                    size: texture.to_bytes().len(),
                },
            ]
        );

        let loaded_texture = manager
            .load_pack_texture(&pack_path, "tex/checker")
            .unwrap();
        assert_eq!(*loaded_texture, texture);
        assert_eq!(manager.texture_count().unwrap(), 1);
        assert_eq!(manager.mesh_count().unwrap(), 0);
        assert_eq!(manager.cache_len().unwrap(), 1);
        let again = manager
            .load_pack_texture(&pack_path, "tex/checker")
            .unwrap();
        assert!(Arc::ptr_eq(&loaded_texture, &again));
        assert_eq!(manager.texture_count().unwrap(), 1);

        let loaded_plain = manager.load_pack_mesh(&pack_path, "mesh/plain").unwrap();
        assert_eq!(*loaded_plain, plain_mesh);
        assert!(!loaded_plain.has_normals());
        let loaded_normal = manager.load_pack_mesh(&pack_path, "mesh/normal").unwrap();
        assert_eq!(*loaded_normal, normal_mesh);
        assert_eq!(loaded_normal.normals(), normal_mesh.normals());
        assert!(Arc::ptr_eq(
            &loaded_normal,
            &manager.load_pack_mesh(&pack_path, "mesh/normal").unwrap()
        ));
        assert_eq!(manager.texture_count().unwrap(), 1);
        assert_eq!(manager.mesh_count().unwrap(), 2);
        assert_eq!(manager.cache_len().unwrap(), 3);

        manager.clear_cache().unwrap();
        assert_eq!(manager.texture_count().unwrap(), 0);
        assert_eq!(manager.mesh_count().unwrap(), 0);
        assert_eq!(manager.cache_len().unwrap(), 0);
        assert_eq!(manager.mounted_packs().unwrap(), vec![canonical]);

        let reloaded = manager
            .load_pack_texture(&pack_path, "tex/checker")
            .unwrap();
        assert_eq!(*reloaded, texture);
        assert!(!Arc::ptr_eq(&loaded_texture, &reloaded));
        assert!(Arc::ptr_eq(
            &reloaded,
            &manager
                .load_pack_texture(&pack_path, "tex/checker")
                .unwrap()
        ));
    }

    #[test]
    fn pack_loads_auto_mount_and_report_typed_errors_without_cache_pollution() {
        let temp = TempDir::new("pack_errors");
        let texture = sample_texture([7, 8, 9, 10]);
        let pack_path = temp.path().join("auto.3pak");
        let mut writer = PackWriter::new();
        writer.add_texture("tex/one", &texture).unwrap();
        writer.add_mesh("mesh/one", &sample_mesh()).unwrap();
        writer.add_blob("blob/one", vec![1, 2]).unwrap();
        writer.write_to_file(&pack_path).unwrap();
        let canonical = fs::canonicalize(&pack_path).unwrap();

        let manager = AssetManager::new();
        let entries = manager.pack_entries(&pack_path).unwrap();
        assert_eq!(entries.len(), 3);
        assert_eq!(manager.mounted_packs().unwrap(), vec![canonical.clone()]);

        assert_eq!(
            *manager.load_pack_texture(&pack_path, "tex/one").unwrap(),
            texture
        );
        assert_eq!(manager.texture_count().unwrap(), 1);
        assert_eq!(manager.mesh_count().unwrap(), 0);

        assert!(matches!(
            manager.load_pack_texture(&pack_path, "missing"),
            Err(AssetError::Pack(PackError::EntryNotFound(name))) if name == "missing"
        ));
        assert!(matches!(
            manager.load_pack_texture(&pack_path, ""),
            Err(AssetError::Pack(PackError::EntryNotFound(name))) if name.is_empty()
        ));
        assert!(matches!(
            manager.load_pack_mesh(&pack_path, "tex/one"),
            Err(AssetError::Pack(PackError::WrongKind {
                entry,
                expected: PackKind::Mesh,
            })) if entry == "tex/one"
        ));
        assert!(matches!(
            manager.load_pack_texture(&pack_path, "mesh/one"),
            Err(AssetError::Pack(PackError::WrongKind {
                expected: PackKind::Texture,
                ..
            }))
        ));
        assert!(matches!(
            manager.load_pack_mesh(&pack_path, "blob/one"),
            Err(AssetError::Pack(PackError::WrongKind {
                expected: PackKind::Mesh,
                ..
            }))
        ));
        assert_eq!(manager.texture_count().unwrap(), 1);
        assert_eq!(manager.mesh_count().unwrap(), 0);
        assert_eq!(manager.mounted_packs().unwrap(), vec![canonical.clone()]);
        let missing = temp.path().join("missing.3pak");
        assert!(matches!(
            manager.mount_pack(&missing),
            Err(AssetError::Pack(PackError::Io(error))) if error.kind() == io::ErrorKind::NotFound
        ));
        assert!(matches!(
            manager.load_pack_texture(&missing, "x"),
            Err(AssetError::Pack(PackError::Io(error))) if error.kind() == io::ErrorKind::NotFound
        ));
        assert!(matches!(
            manager.pack_entries(&missing),
            Err(AssetError::Pack(PackError::Io(error))) if error.kind() == io::ErrorKind::NotFound
        ));
        assert_eq!(manager.mounted_packs().unwrap(), vec![canonical]);

        // Auto-mount also works through load_pack_mesh, and synthetic keys never
        // resolve as filesystem paths.
        let fresh = AssetManager::new();
        let mesh = fresh.load_pack_mesh(&pack_path, "mesh/one").unwrap();
        assert_eq!(*mesh, sample_mesh());
        assert_eq!(fresh.mounted_packs().unwrap().len(), 1);
        assert_eq!(fresh.mesh_count().unwrap(), 1);
        assert_eq!(fresh.texture_count().unwrap(), 0);
        assert_eq!(fresh.resolve_path("3pak://auto.3pak#tex/one"), None);
    }

    #[test]
    fn pack_rejects_corrupt_archives_without_mounting() {
        let temp = TempDir::new("pack_corrupt");
        let pack_path = temp.path().join("valid.3pak");
        let mut writer = PackWriter::new();
        writer
            .add_texture("tex/one", &sample_texture([7, 8, 9, 10]))
            .unwrap();
        writer.write_to_file(&pack_path).unwrap();
        let valid = fs::read(&pack_path).unwrap();

        let manager = AssetManager::new();
        assert_eq!(manager.mount_pack(&pack_path).unwrap(), 1);
        let canonical = fs::canonicalize(&pack_path).unwrap();
        manager.load_pack_texture(&pack_path, "tex/one").unwrap();
        assert_eq!(manager.texture_count().unwrap(), 1);

        // Garbage, truncated, and checksum-corrupt packs are rejected and not mounted.
        let garbage = temp.path().join("garbage.3pak");
        fs::write(&garbage, b"not a pack").unwrap();
        assert!(matches!(
            manager.mount_pack(&garbage),
            Err(AssetError::Pack(PackError::InvalidFormat))
        ));
        assert!(matches!(
            manager.load_pack_texture(&garbage, "tex/one"),
            Err(AssetError::Pack(PackError::InvalidFormat))
        ));
        let truncated = temp.path().join("truncated.3pak");
        fs::write(&truncated, &valid[..valid.len() - 1]).unwrap();
        assert!(matches!(
            manager.mount_pack(&truncated),
            Err(AssetError::Pack(PackError::InvalidFormat))
        ));
        let mut corrupt = valid;
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0xff;
        let corrupt_path = temp.path().join("corrupt.3pak");
        fs::write(&corrupt_path, &corrupt).unwrap();
        assert!(matches!(
            manager.mount_pack(&corrupt_path),
            Err(AssetError::Pack(PackError::ChecksumMismatch(name))) if name == "tex/one"
        ));
        assert_eq!(manager.mounted_packs().unwrap(), vec![canonical]);
        assert_eq!(manager.texture_count().unwrap(), 1);
        assert_eq!(manager.mesh_count().unwrap(), 0);
    }

    #[test]
    fn pack_unmount_replacement_and_clear_policies() {
        let temp = TempDir::new("pack_lifecycle");
        let first_tex = sample_texture([1, 1, 1, 1]);
        let second_tex = sample_texture([2, 2, 2, 2]);
        let pack_path = temp.path().join("life.3pak");
        let build = |texture: &TextureAsset| {
            let mut writer = PackWriter::new();
            writer.add_texture("tex", texture).unwrap();
            writer.add_mesh("mesh", &sample_mesh()).unwrap();
            writer
        };
        build(&first_tex).write_to_file(&pack_path).unwrap();

        let manager = AssetManager::new();
        manager.add_search_path(temp.path()).unwrap();
        assert_eq!(manager.mount_pack("life.3pak").unwrap(), 2);
        let first = manager.load_pack_texture("life.3pak", "tex").unwrap();
        assert_eq!(*first, first_tex);
        let first_mesh = manager.load_pack_mesh(&pack_path, "mesh").unwrap();
        assert_eq!(*first_mesh, sample_mesh());
        assert_eq!(manager.cache_len().unwrap(), 2);

        // Re-mounting the same path replaces the pack and evicts stale cached assets.
        build(&second_tex).write_to_file(&pack_path).unwrap();
        assert_eq!(manager.mount_pack(&pack_path).unwrap(), 2);
        assert_eq!(manager.cache_len().unwrap(), 0);
        let second = manager.load_pack_texture(&pack_path, "tex").unwrap();
        assert_eq!(*second, second_tex);
        assert!(!Arc::ptr_eq(&first, &second));
        manager.load_pack_mesh(&pack_path, "mesh").unwrap();

        assert!(manager.unmount_pack(&pack_path).unwrap());
        assert!(manager.mounted_packs().unwrap().is_empty());
        assert_eq!(manager.cache_len().unwrap(), 0);
        assert!(!manager.unmount_pack(&pack_path).unwrap());
        assert!(!manager
            .unmount_pack(temp.path().join("never.3pak"))
            .unwrap());
        // A pack load after unmount auto-mounts again.
        let remounted = manager.load_pack_texture(&pack_path, "tex").unwrap();
        assert_eq!(*remounted, second_tex);
        assert_eq!(manager.mounted_packs().unwrap().len(), 1);

        // clear_cache keeps packs mounted; clear drops packs and search paths too.
        manager.load_pack_mesh(&pack_path, "mesh").unwrap();
        manager.clear_cache().unwrap();
        assert_eq!(manager.cache_len().unwrap(), 0);
        assert_eq!(manager.mounted_packs().unwrap().len(), 1);
        manager.load_pack_texture(&pack_path, "tex").unwrap();
        assert_eq!(manager.texture_count().unwrap(), 1);

        manager.clear().unwrap();
        assert_eq!(manager.cache_len().unwrap(), 0);
        assert!(manager.mounted_packs().unwrap().is_empty());
        assert!(manager.search_paths().is_empty());
        assert!(matches!(
            manager.load_pack_texture("life.3pak", "tex"),
            Err(AssetError::Pack(PackError::Io(error))) if error.kind() == io::ErrorKind::NotFound
        ));
        assert_eq!(
            *manager.load_pack_texture(&pack_path, "tex").unwrap(),
            second_tex
        );
        assert_eq!(manager.mounted_packs().unwrap().len(), 1);
    }

    #[test]
    fn pack_limit_rejects_new_mounts_but_allows_replacement() {
        let temp = TempDir::new("pack_limit");
        let manager = AssetManager::new();
        let mut mounted = Vec::new();
        for index in 0..=MAX_MOUNTED_PACKS {
            let path = temp.path().join(format!("pack_{index}.3pak"));
            let mut writer = PackWriter::new();
            writer
                .add_blob("entry", vec![u8::try_from(index).unwrap_or(0)])
                .unwrap();
            writer.write_to_file(&path).unwrap();
            if index < MAX_MOUNTED_PACKS {
                assert_eq!(manager.mount_pack(&path).unwrap(), 1);
                mounted.push(path);
            } else {
                assert!(matches!(
                    manager.mount_pack(&path),
                    Err(AssetError::SizeLimit)
                ));
                assert_eq!(manager.mounted_packs().unwrap().len(), MAX_MOUNTED_PACKS);
                // Auto-mount on load obeys the same limit.
                assert!(matches!(
                    manager.load_pack_texture(&path, "entry"),
                    Err(AssetError::SizeLimit)
                ));
                assert_eq!(manager.mounted_packs().unwrap().len(), MAX_MOUNTED_PACKS);
                // Replacing an already mounted pack does not count as a new mount.
                assert_eq!(manager.mount_pack(&mounted[0]).unwrap(), 1);
                assert_eq!(manager.mounted_packs().unwrap().len(), MAX_MOUNTED_PACKS);
            }
        }
        assert_eq!(manager.mounted_packs().unwrap().len(), MAX_MOUNTED_PACKS);
    }

    #[test]
    fn pack_error_conversions_display_source_and_manager_traits() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<AssetManager>();
        assert_send_sync::<Arc<AssetManager>>();

        let error = AssetError::from(PackError::EntryNotFound("tex/a".to_owned()));
        assert!(
            matches!(&error, AssetError::Pack(PackError::EntryNotFound(name)) if name == "tex/a")
        );
        let display = error.to_string();
        assert_eq!(
            display,
            "ошибка пакета ассета: запись пакета не найдена: tex/a"
        );
        assert!(display
            .chars()
            .any(|ch| ('\u{0410}'..='\u{044f}').contains(&ch) || ch == 'ё' || ch == 'Ё'));
        assert!(std::error::Error::source(&error).is_some());

        let io_error = AssetError::from(io::Error::new(io::ErrorKind::NotFound, "nope"));
        assert!(std::error::Error::source(&io_error).is_some());
        let ga_error = AssetError::from(GaError::NonFinite);
        assert!(std::error::Error::source(&ga_error).is_some());
        assert!(std::error::Error::source(&AssetError::InvalidFormat).is_none());

        // PackError still wraps asset failures (boxed) and exposes its source.
        let wrapped = PackError::from(AssetError::InvalidFormat);
        assert!(matches!(wrapped, PackError::Asset(_)));
        assert!(wrapped.to_string().contains("ошибка ассета пакета"));
        assert!(std::error::Error::source(&wrapped).is_some());

        let manager = AssetManager::default();
        assert!(manager.mounted_packs().unwrap().is_empty());
        assert_eq!(manager.cache_len().unwrap(), 0);
    }

    #[test]
    fn texture_decode_rejects_truncated_and_oversized_buffers() {
        assert!(matches!(
            TextureAsset::from_bytes(&[0u8; 8]),
            Err(AssetError::InvalidFormat)
        ));
        let mut bytes = sample_texture([1, 2, 3, 4]).encode();
        bytes.pop();
        assert!(matches!(
            TextureAsset::from_bytes(&bytes),
            Err(AssetError::InvalidDimensions)
        ));
    }

    #[test]
    fn mesh_new_rejects_size_limits_and_decode_rejects_truncated() {
        let too_many_indices = vec![0u32; MAX_MESH_INDICES + 1];
        let err = MeshAsset::new(
            vec![Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0])],
            too_many_indices,
        );
        assert!(matches!(err, Err(AssetError::SizeLimit)));

        let mut bytes = sample_mesh().encode().unwrap();
        bytes.truncate(bytes.len() - 1);
        assert!(matches!(
            MeshAsset::from_bytes(&bytes),
            Err(AssetError::InvalidFormat)
        ));
    }

    #[test]
    fn save_texture_and_mesh_use_atomic_write_without_temp_leftovers() {
        let temp = TempDir::new("atomic_save");
        let manager = AssetManager::new();
        let texture_path = temp.path().join("nested/tex.3tex");
        let mesh_path = temp.path().join("nested/mesh.3msh");
        let texture = sample_texture([10, 20, 30, 40]);
        let mesh = sample_mesh();

        manager
            .save_texture(&texture_path, texture.clone())
            .unwrap();
        manager.save_mesh(&mesh_path, mesh.clone()).unwrap();

        let loaded_texture = manager.load_texture(&texture_path).unwrap();
        let loaded_mesh = manager.load_mesh(&mesh_path).unwrap();
        assert_eq!(*loaded_texture, texture);
        assert_eq!(*loaded_mesh, mesh);

        // Overwrite should replace content without leaving temp siblings behind.
        let texture2 = sample_texture([1, 2, 3, 4]);
        let mesh2 =
            MeshAsset::new(vec![Vertex3::new([9.0, 8.0, 7.0], [0.0, 1.0])], vec![0]).unwrap();
        manager
            .save_texture(&texture_path, texture2.clone())
            .unwrap();
        manager.save_mesh(&mesh_path, mesh2.clone()).unwrap();
        assert_eq!(*manager.load_texture(&texture_path).unwrap(), texture2);
        assert_eq!(*manager.load_mesh(&mesh_path).unwrap(), mesh2);

        let leftovers: Vec<String> = fs::read_dir(texture_path.parent().unwrap())
            .unwrap()
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".tmp"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "temp files left behind: {leftovers:?}"
        );
    }

    #[test]
    fn resolve_and_eviction_handle_empty_missing_and_relative_paths() {
        let temp = TempDir::new("resolve_hardening");
        let manager = AssetManager::new();
        assert_eq!(manager.resolve_path(""), None);
        assert_eq!(manager.resolve_path("missing.asset"), None);
        assert!(!manager.evict_texture("missing.3tex").unwrap());
        assert!(!manager.evict_mesh("missing.3msh").unwrap());

        let texture_path = temp.path().join("a.3tex");
        let mesh_path = temp.path().join("b.3msh");
        manager
            .save_texture(&texture_path, sample_texture([5, 6, 7, 8]))
            .unwrap();
        manager.save_mesh(&mesh_path, sample_mesh()).unwrap();
        assert_eq!(manager.cache_len().unwrap(), 2);
        assert!(manager.evict_texture(&texture_path).unwrap());
        assert!(manager.evict_mesh(&mesh_path).unwrap());
        assert_eq!(manager.cache_len().unwrap(), 0);
    }

    #[test]
    fn pack_invalid_paths_and_entries_return_typed_errors() {
        let temp = TempDir::new("pack_hardening");
        let manager = AssetManager::new();
        let missing = temp.path().join("missing.3pak");

        let mount_err = manager.mount_pack(&missing).unwrap_err();
        assert!(matches!(
            mount_err,
            AssetError::Pack(PackError::Io(ref error)) if error.kind() == io::ErrorKind::NotFound
        ));

        let entries_err = manager.pack_entries(&missing).unwrap_err();
        assert!(matches!(
            entries_err,
            AssetError::Pack(PackError::Io(ref error)) if error.kind() == io::ErrorKind::NotFound
        ));

        let tex_err = manager.load_pack_texture(&missing, "tex").unwrap_err();
        assert!(matches!(
            tex_err,
            AssetError::Pack(PackError::Io(ref error)) if error.kind() == io::ErrorKind::NotFound
        ));

        let mesh_err = manager.load_pack_mesh(&missing, "mesh").unwrap_err();
        assert!(matches!(
            mesh_err,
            AssetError::Pack(PackError::Io(ref error)) if error.kind() == io::ErrorKind::NotFound
        ));

        // Existing but corrupt pack must not be mounted.
        let corrupt = temp.path().join("corrupt.3pak");
        fs::write(&corrupt, b"not a pack").unwrap();
        assert!(matches!(
            manager.mount_pack(&corrupt),
            Err(AssetError::Pack(PackError::InvalidFormat))
        ));
        assert!(manager.mounted_packs().unwrap().is_empty());
        assert_eq!(manager.cache_len().unwrap(), 0);
    }

    #[test]
    fn load_texture_image_uses_limited_decode_path() {
        let temp = TempDir::new("texture_image_hardening");
        let manager = AssetManager::new();
        let png_path = temp.path().join("ok.png");
        fs::write(&png_path, sample_png()).unwrap();
        let loaded = manager.load_texture_image(&png_path).unwrap();
        assert_eq!(loaded.width, 1);
        assert_eq!(loaded.height, 1);
        assert_eq!(manager.texture_count().unwrap(), 1);

        let bad_path = temp.path().join("bad.png");
        fs::write(&bad_path, b"not an image").unwrap();
        let err = manager.load_texture_image(&bad_path).unwrap_err();
        assert!(matches!(err, AssetError::Image(_)));
        assert_eq!(manager.texture_count().unwrap(), 1);
    }

    #[test]
    fn benchmark_smoke_asset_cache_and_decode_deterministic() {
        let temp = TempDir::new("asset_bench_smoke");
        let manager = AssetManager::new();
        let texture_path = temp.path().join("bench.3tex");
        let mesh_path = temp.path().join("bench.3msh");
        let texture = sample_texture([9, 8, 7, 6]);
        let mesh = sample_mesh();
        fs::write(&texture_path, texture.encode()).unwrap();
        fs::write(&mesh_path, mesh.encode().unwrap()).unwrap();

        let mut checksum: u64 = 0;
        for _ in 0..64 {
            let tex = manager.load_texture_auto(&texture_path).unwrap();
            let msh = manager.load_mesh_auto(&mesh_path).unwrap();
            checksum = checksum
                .wrapping_mul(131)
                .wrapping_add(u64::from(tex.width));
            checksum = checksum
                .wrapping_mul(131)
                .wrapping_add(u64::from(tex.rgba8[0]));
            checksum = checksum
                .wrapping_mul(131)
                .wrapping_add(msh.vertices.len() as u64);
            checksum = checksum
                .wrapping_mul(131)
                .wrapping_add(msh.indices.len() as u64);
        }

        // Deterministic expected fold for the same inputs.
        let mut expected: u64 = 0;
        for _ in 0..64 {
            expected = expected.wrapping_mul(131).wrapping_add(1);
            expected = expected.wrapping_mul(131).wrapping_add(9);
            expected = expected.wrapping_mul(131).wrapping_add(3);
            expected = expected.wrapping_mul(131).wrapping_add(3);
        }
        assert_eq!(checksum, expected);
        assert_eq!(manager.texture_count().unwrap(), 1);
        assert_eq!(manager.mesh_count().unwrap(), 1);
    }
}
