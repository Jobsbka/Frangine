//! Typed asset storage and checked binary mesh/texture formats.
//!
//! GPU resources are deliberately not cached here: this layer owns CPU-side asset data,
//! while renderer backends create and retire device resources on their owning thread.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use crate::image::{self, ImageError};

const TEXTURE_MAGIC: &[u8; 8] = b"3TEX\0\0\0\x01";
const MESH_MAGIC: &[u8; 8] = b"3MSH\0\0\0\x02";
const MAX_ASSET_BYTES: usize = 512 * 1024 * 1024;
const MAX_MESH_VERTICES: usize = MAX_ASSET_BYTES / 20;
const MAX_MESH_INDICES: usize = MAX_ASSET_BYTES / 4;

#[derive(Clone, Debug, PartialEq)]
pub struct TextureAsset {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

impl TextureAsset {
    pub fn new(width: u32, height: u32, rgba8: Vec<u8>) -> Result<Self, AssetError> {
        let required = usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(AssetError::InvalidDimensions)?;
        if width == 0 || height == 0 || rgba8.len() != required {
            return Err(AssetError::InvalidDimensions);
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
        if bytes.len() < 16 || &bytes[..8] != TEXTURE_MAGIC {
            return Err(AssetError::InvalidFormat);
        }
        let width = u32::from_le_bytes(
            bytes[8..12]
                .try_into()
                .map_err(|_| AssetError::InvalidFormat)?,
        );
        let height = u32::from_le_bytes(
            bytes[12..16]
                .try_into()
                .map_err(|_| AssetError::InvalidFormat)?,
        );
        Self::new(width, height, bytes[16..].to_vec())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex3 {
    pub position: [f32; 3],
    pub uv: [f32; 2],
}

impl Vertex3 {
    #[must_use]
    pub const fn new(position: [f32; 3], uv: [f32; 2]) -> Self {
        Self { position, uv }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MeshAsset {
    pub vertices: Vec<Vertex3>,
    pub indices: Vec<u32>,
}

impl MeshAsset {
    pub fn new(vertices: Vec<Vertex3>, indices: Vec<u32>) -> Result<Self, AssetError> {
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
        Ok(Self { vertices, indices })
    }

    /// Parse a Wavefront OBJ text mesh.
    ///
    /// Supports `v`, `vt`, `vn` (validated but discarded), and polygonal `f` records
    /// using 1-based or negative (relative to previously declared elements) indices in
    /// the `v`, `v/vt`, `v//vn`, and `v/vt/vn` forms. Polygons are triangulated as a
    /// fan around their first vertex. Every face reference emits one output vertex in
    /// face order; references without `vt` get `[0.0, 0.0]`. Comments and unknown
    /// directives are ignored; an OBJ without faces yields an empty mesh.
    pub fn from_obj(text: &str) -> Result<Self, AssetError> {
        Self::from_obj_limited(text, MAX_ASSET_BYTES)
    }

    fn from_obj_limited(text: &str, max_bytes: usize) -> Result<Self, AssetError> {
        if text.len() > max_bytes {
            return Err(AssetError::SizeLimit);
        }
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut uvs: Vec<[f32; 2]> = Vec::new();
        let mut normal_count: usize = 0;
        let mut vertices: Vec<Vertex3> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or_default().trim();
            if line.is_empty() {
                continue;
            }
            let mut words = line.split_whitespace();
            let Some(directive) = words.next() else {
                continue;
            };
            match directive {
                "v" => {
                    let coords = words.map(parse_obj_f32).collect::<Result<Vec<f32>, _>>()?;
                    if !(3..=4).contains(&coords.len()) {
                        return Err(AssetError::InvalidMesh);
                    }
                    if positions.len() >= MAX_MESH_VERTICES {
                        return Err(AssetError::SizeLimit);
                    }
                    positions.push([coords[0], coords[1], coords[2]]);
                }
                "vt" => {
                    let coords = words.map(parse_obj_f32).collect::<Result<Vec<f32>, _>>()?;
                    if coords.is_empty() || coords.len() > 3 {
                        return Err(AssetError::InvalidMesh);
                    }
                    if uvs.len() >= MAX_MESH_VERTICES {
                        return Err(AssetError::SizeLimit);
                    }
                    let v = coords.get(1).copied().unwrap_or(0.0);
                    uvs.push([coords[0], v]);
                }
                "vn" => {
                    let coords = words.map(parse_obj_f32).collect::<Result<Vec<f32>, _>>()?;
                    if coords.len() != 3 {
                        return Err(AssetError::InvalidMesh);
                    }
                    normal_count = normal_count
                        .checked_add(1)
                        .filter(|&count| count <= MAX_MESH_VERTICES)
                        .ok_or(AssetError::SizeLimit)?;
                }
                "f" => {
                    let refs: Vec<&str> = words.collect();
                    parse_obj_face(
                        &refs,
                        &positions,
                        &uvs,
                        normal_count,
                        &mut vertices,
                        &mut indices,
                    )?;
                }
                _ => {}
            }
        }
        let encoded_len = 16_usize
            .checked_add(
                vertices
                    .len()
                    .checked_mul(20)
                    .ok_or(AssetError::SizeLimit)?,
            )
            .and_then(|n| n.checked_add(indices.len().checked_mul(4)?))
            .ok_or(AssetError::SizeLimit)?;
        if encoded_len > MAX_ASSET_BYTES {
            return Err(AssetError::SizeLimit);
        }
        Self::new(vertices, indices)
    }

    /// Serialize this mesh into the engine's versioned native binary format.
    pub fn to_bytes(&self) -> Result<Vec<u8>, AssetError> {
        self.encode()
    }

    /// Parse a mesh from the engine's versioned native binary format.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AssetError> {
        Self::decode(bytes)
    }

    fn encode(&self) -> Result<Vec<u8>, AssetError> {
        let vertex_count = u32::try_from(self.vertices.len()).map_err(|_| AssetError::SizeLimit)?;
        let index_count = u32::try_from(self.indices.len()).map_err(|_| AssetError::SizeLimit)?;
        let byte_len = 16_usize
            .checked_add(
                self.vertices
                    .len()
                    .checked_mul(20)
                    .ok_or(AssetError::SizeLimit)?,
            )
            .and_then(|n| n.checked_add(self.indices.len().checked_mul(4)?))
            .ok_or(AssetError::SizeLimit)?;
        if byte_len > MAX_ASSET_BYTES {
            return Err(AssetError::SizeLimit);
        }
        let mut bytes = Vec::with_capacity(byte_len);
        bytes.extend_from_slice(MESH_MAGIC);
        bytes.extend_from_slice(&vertex_count.to_le_bytes());
        bytes.extend_from_slice(&index_count.to_le_bytes());
        for vertex in &self.vertices {
            for component in vertex.position.into_iter().chain(vertex.uv) {
                bytes.extend_from_slice(&component.to_le_bytes());
            }
        }
        for index in &self.indices {
            bytes.extend_from_slice(&index.to_le_bytes());
        }
        Ok(bytes)
    }

    fn decode(bytes: &[u8]) -> Result<Self, AssetError> {
        if bytes.len() < 16 || bytes.len() > MAX_ASSET_BYTES || &bytes[..4] != b"3MSH" {
            return Err(AssetError::InvalidFormat);
        }
        if &bytes[..8] != MESH_MAGIC {
            return Err(AssetError::UnsupportedFormat);
        }
        let vertices_len = u32::from_le_bytes(
            bytes[8..12]
                .try_into()
                .map_err(|_| AssetError::InvalidFormat)?,
        ) as usize;
        let indices_len = u32::from_le_bytes(
            bytes[12..16]
                .try_into()
                .map_err(|_| AssetError::InvalidFormat)?,
        ) as usize;
        let expected = 16_usize
            .checked_add(vertices_len.checked_mul(20).ok_or(AssetError::SizeLimit)?)
            .and_then(|n| n.checked_add(indices_len.checked_mul(4)?))
            .ok_or(AssetError::SizeLimit)?;
        if expected != bytes.len() {
            return Err(AssetError::InvalidFormat);
        }
        let mut offset = 16;
        let mut vertices = Vec::with_capacity(vertices_len);
        for _ in 0..vertices_len {
            let mut position = [0.0; 3];
            for component in &mut position {
                *component = f32::from_le_bytes(
                    bytes[offset..offset + 4]
                        .try_into()
                        .map_err(|_| AssetError::InvalidFormat)?,
                );
                offset += 4;
            }
            let mut uv = [0.0; 2];
            for component in &mut uv {
                *component = f32::from_le_bytes(
                    bytes[offset..offset + 4]
                        .try_into()
                        .map_err(|_| AssetError::InvalidFormat)?,
                );
                offset += 4;
            }
            vertices.push(Vertex3 { position, uv });
        }
        let mut indices = Vec::with_capacity(indices_len);
        for _ in 0..indices_len {
            indices.push(u32::from_le_bytes(
                bytes[offset..offset + 4]
                    .try_into()
                    .map_err(|_| AssetError::InvalidFormat)?,
            ));
            offset += 4;
        }
        Self::new(vertices, indices)
    }
}

#[derive(Debug)]
pub enum AssetError {
    Io(std::io::Error),
    InvalidFormat,
    UnsupportedFormat,
    InvalidDimensions,
    InvalidMesh,
    SizeLimit,
    PoisonedLock,
    Image(ImageError),
}
impl fmt::Display for AssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "asset I/O error: {e}"),
            Self::UnsupportedFormat => f.write_str("asset format version is not supported"),
            Self::Image(e) => write!(f, "asset image error: {e}"),
            other => write!(f, "asset error: {other:?}"),
        }
    }
}
impl std::error::Error for AssetError {}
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

/// Thread-safe asset cache. Cache keys are canonicalized where possible, preventing
/// equivalent relative paths from creating duplicate entries.
#[derive(Default)]
pub struct AssetManager {
    textures: RwLock<BTreeMap<PathBuf, Arc<TextureAsset>>>,
    meshes: RwLock<BTreeMap<PathBuf, Arc<MeshAsset>>>,
}

impl AssetManager {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn load_texture(&self, path: impl AsRef<Path>) -> Result<Arc<TextureAsset>, AssetError> {
        let key = cache_key(path.as_ref());
        if let Some(asset) = self
            .textures
            .read()
            .map_err(|_| AssetError::PoisonedLock)?
            .get(&key)
            .cloned()
        {
            return Ok(asset);
        }
        let texture = Arc::new(TextureAsset::decode(&read_limited(&key)?)?);
        self.textures
            .write()
            .map_err(|_| AssetError::PoisonedLock)?
            .insert(key, Arc::clone(&texture));
        Ok(texture)
    }

    pub fn load_mesh(&self, path: impl AsRef<Path>) -> Result<Arc<MeshAsset>, AssetError> {
        let key = cache_key(path.as_ref());
        if let Some(asset) = self
            .meshes
            .read()
            .map_err(|_| AssetError::PoisonedLock)?
            .get(&key)
            .cloned()
        {
            return Ok(asset);
        }
        let mesh = Arc::new(MeshAsset::decode(&read_limited(&key)?)?);
        self.meshes
            .write()
            .map_err(|_| AssetError::PoisonedLock)?
            .insert(key, Arc::clone(&mesh));
        Ok(mesh)
    }

    /// Import a Wavefront OBJ mesh from disk and cache it under the canonical source
    /// path. The on-disk file is not rewritten; use [`Self::save_mesh`] to persist the
    /// engine's native binary mesh format.
    pub fn load_mesh_obj(&self, path: impl AsRef<Path>) -> Result<Arc<MeshAsset>, AssetError> {
        let key = cache_key(path.as_ref());
        if let Some(asset) = self
            .meshes
            .read()
            .map_err(|_| AssetError::PoisonedLock)?
            .get(&key)
            .cloned()
        {
            return Ok(asset);
        }
        let bytes = read_limited(&key)?;
        let text = std::str::from_utf8(&bytes).map_err(|_| AssetError::InvalidMesh)?;
        let mesh = Arc::new(MeshAsset::from_obj(text)?);
        self.meshes
            .write()
            .map_err(|_| AssetError::PoisonedLock)?
            .insert(key, Arc::clone(&mesh));
        Ok(mesh)
    }

    /// Import an external image (PNG/BMP/TGA), convert it to RGBA8, and cache it under
    /// the source path. The on-disk file is not rewritten; use [`Self::save_texture`]
    /// to persist the engine's native binary texture format.
    pub fn load_texture_image(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<Arc<TextureAsset>, AssetError> {
        let key = cache_key(path.as_ref());
        if let Some(asset) = self
            .textures
            .read()
            .map_err(|_| AssetError::PoisonedLock)?
            .get(&key)
            .cloned()
        {
            return Ok(asset);
        }
        let texture = Arc::new(image::load_image(&key)?);
        self.textures
            .write()
            .map_err(|_| AssetError::PoisonedLock)?
            .insert(key, Arc::clone(&texture));
        Ok(texture)
    }

    pub fn save_texture(
        &self,
        path: impl AsRef<Path>,
        texture: TextureAsset,
    ) -> Result<(), AssetError> {
        let key = cache_key(path.as_ref());
        let bytes = texture.encode();
        write_asset(&key, &bytes)?;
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
    pub fn save_mesh(&self, path: impl AsRef<Path>, mesh: MeshAsset) -> Result<(), AssetError> {
        let key = cache_key(path.as_ref());
        let bytes = mesh.encode()?;
        write_asset(&key, &bytes)?;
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
    pub fn clear(&self) -> Result<(), AssetError> {
        self.textures
            .write()
            .map_err(|_| AssetError::PoisonedLock)?
            .clear();
        self.meshes
            .write()
            .map_err(|_| AssetError::PoisonedLock)?
            .clear();
        Ok(())
    }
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
    fs::write(path, bytes)?;
    Ok(())
}

fn read_limited(path: &Path) -> Result<Vec<u8>, AssetError> {
    let metadata = fs::metadata(path)?;
    if metadata.len() > MAX_ASSET_BYTES as u64 {
        return Err(AssetError::SizeLimit);
    }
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

fn parse_obj_face(
    refs: &[&str],
    positions: &[[f32; 3]],
    uvs: &[[f32; 2]],
    normal_count: usize,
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
    let face_start = vertices.len();
    for reference in refs.iter().copied() {
        let (position_index, uv_index) =
            parse_obj_face_ref(reference, positions.len(), uvs.len(), normal_count)?;
        let uv = uv_index.map_or([0.0, 0.0], |index| uvs[index]);
        vertices.push(Vertex3::new(positions[position_index], uv));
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
) -> Result<(usize, Option<usize>), AssetError> {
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
        (None, None) => Ok((position, None)),
        (Some(uv_token), None) => {
            if uv_token.is_empty() {
                return Err(AssetError::InvalidMesh);
            }
            Ok((position, Some(parse_obj_index(uv_token, uv_count)?)))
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
            parse_obj_index(normal_token, normal_count)?;
            Ok((position, uv))
        }
        (None, Some(_)) => Err(AssetError::InvalidMesh),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let bytes = mesh.encode().unwrap();
        assert_eq!(MeshAsset::decode(&bytes).unwrap(), mesh);
        assert!(MeshAsset::decode(&bytes[..bytes.len() - 1]).is_err());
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
f 1/1 2/2 3/3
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
}
