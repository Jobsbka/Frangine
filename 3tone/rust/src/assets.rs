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
}
