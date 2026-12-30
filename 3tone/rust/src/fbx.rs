//! Strict binary FBX 7.x mesh and material importer.
//!
//! This module parses a documented subset of the binary FBX container (magic
//! `Kaydara FBX Binary  \x00\x1a\x00`, versions `7100..=7700`).
//! [`parse_fbx_meshes`] extracts `Objects/Geometry` nodes whose subtype is
//! `"Mesh"` into [`MeshAsset`]s. [`parse_fbx_materials`] extracts `Material`,
//! `Texture`, and `Video` objects, their connections, and zero-copy references
//! to embedded `Video/Content` blobs. ASCII FBX, FBX 6.x, skeletons, animations,
//! skins, and embedded media other than `Video/Content` are intentionally
//! unsupported.
//!
//! # Supported binary layout
//!
//! - Node headers for versions below `7500` use 32-bit `end_offset`,
//!   `num_properties`, `property_list_len` and a `u8` name length (`13` fixed
//!   bytes); versions `7500` and above use 64-bit fields (`25` fixed bytes).
//!   Leaf nodes may end directly after their properties (no child list); nodes
//!   with children terminate the child list with a zero-filled header
//!   (`13`/`25` bytes) that ends exactly at `end_offset`.
//! - Properties: `Y` (`i16`), `C` (bool `u8`, strictly `0`/`1`), `I` (`i32`),
//!   `F` (`f32`), `D` (`f64`), `L` (`i64`), `S` (length-prefixed bytes),
//!   `R` (length-prefixed raw bytes), and arrays `f`/`d`/`l`/`i`/`b` with
//!   encoding `0` (raw) or `1` (`zlib`, inflated through [`crate::image`]'s
//!   strict `inflate` with `max_output` equal to the declared array byte size).
//! - Geometry: `Vertices` (`double[]`, multiple of 3) and
//!   `PolygonVertexIndex` (`int[]`; a negative value `v` terminates a polygon
//!   and denotes control point `-v - 1`). Polygons are fan-triangulated from
//!   their first corner; every polygon corner becomes one output vertex.
//! - Normals: optional `LayerElementNormal` with `Normal`/`Normals`
//!   (`double[]`, multiple of 3) and mapping `ByPolygonVertex` or
//!   `ByControlPoint`/`ByVertice`, reference `Direct` or `IndexToDirect`
//!   (index array `NormalsIndex`, `NormalIndex`, or `Index`).
//! - UVs: optional `LayerElementUV` with `UV` (`double[]`, multiple of 2),
//!   the same mappings, and `UVIndex`/`Index` for `IndexToDirect`. Without a
//!   UV layer every output vertex gets `[0.0, 0.0]`. Without a normal layer
//!   the mesh has no normals.
//! - Transforms: `Objects/Model` nodes carry optional `Lcl Translation`,
//!   `Lcl Rotation` (degrees, XYZ) and `Lcl Scaling`, either as direct child
//!   nodes or as `Properties70`/`Properties60` `P` records. `Connections` `C`
//!   records with type `"OO"` link a `Geometry` id (child) to a `Model` id
//!   (parent). Transforms are returned as metadata and are **not** baked into
//!   vertices. Missing connections or properties yield `[0, 0, 0]` translation
//!   and rotation and `[1, 1, 1]` scale.
//! - Names: taken from the `Geometry` object name property, cut at the first
//!   NUL byte (dropping suffixes such as `\x00\x01Geometry`), with control
//!   characters removed, trimmed, and limited to 128 characters. Empty names
//!   fall back to `mesh_<index>` (zero-based mesh order).
//! - Materials: [`parse_fbx_materials`] reads `Objects/Material` nodes (name
//!   and optional `Properties70`/`Properties60` `DiffuseColor` of three numeric
//!   values), `Objects/Texture` nodes (name plus optional textual `FileName`,
//!   `Filename`, or `RelativeFilename` as a direct child or
//!   `Properties70`/`Properties60` record), and `Objects/Video` nodes (name
//!   plus optional child `Content` carrying an `R` raw property).
//!   `Connections` `C` records with kind `OP` link a `Texture` id (child) to a
//!   `Material` id (parent) with a property name such as `"DiffuseColor"`;
//!   `OO` records link a `Video` id (child) to a `Texture` id (parent).
//!   Duplicate `OO` or `OP` links are ignored, links to unknown object ids are
//!   skipped, and orphan textures/videos are ignored. When several distinct
//!   videos link to one texture, the first valid `OO` connection wins.
//!   Materials are returned in `Objects` order; textures are listed in `OP`
//!   connection order. If a texture has no file name, the connected video's
//!   `FileName`/`Filename`/`RelativeFilename` is used as a fallback. Raw blob
//!   payloads are never copied: [`FbxBlobRef`] stores the byte range in the
//!   original input and [`blob_bytes`] slices it. Material, texture, video, and
//!   property names are cut at the first NUL byte, decoded leniently as UTF-8,
//!   stripped of control characters, trimmed, and limited to 128 Unicode
//!   scalar values; empty material/texture names fall back to `material_<i>` /
//!   `texture_<i>` (zero-based object order), while missing or empty video
//!   names yield `None`.
//!
//! # Conversion and limits
//!
//! Extracted meshes are validated by [`MeshAsset::new`] /
//! [`MeshAsset::with_normals`] and then converted with
//! [`MeshAsset::converted`] using the supplied [`MeshImportOptions`]
//! (axis/handedness/units/UV flip/winding via the T-061 GA path). Source data
//! is never mutated.
//!
//! Hard limits (violations return [`FbxError::LimitExceeded`] unless noted):
//! file size [`MAX_FBX_FILE_BYTES`] (256 MiB), node nesting depth
//! [`MAX_FBX_DEPTH`] (64), total nodes [`MAX_FBX_NODES`] (65 536), total
//! properties [`MAX_FBX_PROPERTIES`] (1 000 000, at most 65 536 per node),
//! node name length [`MAX_FBX_NODE_NAME_LEN`] (128 bytes), string property
//! length [`MAX_FBX_BLOB_BYTES`] (1 MiB), decoded array bytes
//! [`MAX_FBX_ARRAY_BYTES`] (128 MiB), mesh count [`MAX_FBX_MESHES`] (64),
//! material/texture/video counts [`MAX_FBX_MATERIALS`] (256,
//! [`FbxError::TooManyMaterials`]) and [`MAX_FBX_TEXTURES`] /
//! [`MAX_FBX_VIDEOS`] (1024 each, [`FbxError::LimitExceeded`]), and the asset
//! vertex/index limits (`MAX_MESH_VERTICES`/`MAX_MESH_INDICES`).
//! Raw `R` properties (embedded media such as `Video/Content`) are bounds-checked
//! against the property region and represented by an [`FbxBlobRef`] offset and
//! length in the original input without copying, so large blobs do not allocate
//! memory or fail the string blob limit.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::assets::{AssetError, MeshAsset, Vertex3, MAX_MESH_INDICES, MAX_MESH_VERTICES};
use crate::image::{self, ImageError};
use crate::mesh_import::MeshImportOptions;

/// Exact 23-byte signature at the start of every binary FBX 7.x file.
pub const FBX_BINARY_MAGIC: &[u8; 23] = b"Kaydara FBX Binary  \x00\x1a\x00";
/// Lowest accepted binary FBX version.
pub const MIN_FBX_VERSION: u32 = 7100;
/// Highest accepted binary FBX version.
pub const MAX_FBX_VERSION: u32 = 7700;
/// First version using 64-bit node offsets.
pub const FBX_64BIT_VERSION: u32 = 7500;

/// Maximum accepted input file size in bytes (256 MiB).
pub const MAX_FBX_FILE_BYTES: usize = 256 * 1024 * 1024;
/// Maximum node nesting depth.
pub const MAX_FBX_DEPTH: usize = 64;
/// Maximum number of nodes in one file.
pub const MAX_FBX_NODES: usize = 65_536;
/// Maximum number of properties across the whole file.
pub const MAX_FBX_PROPERTIES: usize = 1_000_000;
/// Maximum number of properties on a single node.
pub const MAX_FBX_PROPERTIES_PER_NODE: usize = 65_536;
/// Maximum node name length in bytes.
pub const MAX_FBX_NODE_NAME_LEN: usize = 128;
/// Maximum `S` string property payload length in bytes.
///
/// Raw `R` payloads (for example embedded media `Content`) are bounds-checked
/// and skipped without copying, so they are not subject to this limit.
pub const MAX_FBX_BLOB_BYTES: usize = 1024 * 1024;
/// Maximum decoded byte length of a single array property.
pub const MAX_FBX_ARRAY_BYTES: usize = 128 * 1024 * 1024;
/// Maximum number of mesh geometries extracted from one file.
pub const MAX_FBX_MESHES: usize = 64;
/// Maximum sanitized mesh name length in Unicode scalar values.
pub const MAX_FBX_MESH_NAME_CHARS: usize = 128;
/// Maximum sanitized material, texture, video, and property name length in
/// Unicode scalar values.
pub const MAX_FBX_NAME_CHARS: usize = 128;
/// Maximum number of `Material` objects extracted by [`parse_fbx_materials`].
pub const MAX_FBX_MATERIALS: usize = 256;
/// Maximum number of `Texture` objects inspected by [`parse_fbx_materials`].
pub const MAX_FBX_TEXTURES: usize = 1024;
/// Maximum number of `Video` objects inspected by [`parse_fbx_materials`].
pub const MAX_FBX_VIDEOS: usize = 1024;

/// One imported mesh with its FBX object name and local model transform.
///
/// `translation`, `rotation_degrees` (XYZ Euler degrees) and `scale` are raw
/// metadata from the connected `Model` node; they are not applied to `mesh`.
#[derive(Clone, Debug, PartialEq)]
pub struct FbxMesh {
    /// Sanitized geometry object name (`mesh_<index>` when absent).
    pub name: String,
    /// Converted mesh in the canonical engine frame.
    pub mesh: MeshAsset,
    /// `Lcl Translation` of the connected model, default `[0, 0, 0]`.
    pub translation: [f32; 3],
    /// `Lcl Rotation` in degrees (XYZ order) of the connected model, default `[0, 0, 0]`.
    pub rotation_degrees: [f32; 3],
    /// `Lcl Scaling` of the connected model, default `[1, 1, 1]`.
    pub scale: [f32; 3],
}

/// Zero-copy reference to a raw (`R`) FBX property payload.
///
/// `offset` is the byte position of the first payload byte in the input buffer
/// passed to [`parse_fbx_meshes`] or [`parse_fbx_materials`], and `length` is
/// the declared payload length in bytes. The parser never copies `R` payloads;
/// use [`blob_bytes`] to borrow the payload slice from that original buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FbxBlobRef {
    /// Byte offset of the payload in the original FBX input buffer.
    pub offset: usize,
    /// Payload length in bytes.
    pub length: usize,
}

/// Borrows the byte range `blob` from the original FBX buffer `data`.
///
/// This is a zero-copy subslice of `data`. Returns [`FbxError::InvalidFormat`]
/// if `blob.offset + blob.length` overflows `usize`, or [`FbxError::Truncated`]
/// if the range extends past the end of `data`.
pub fn blob_bytes(data: &[u8], blob: FbxBlobRef) -> Result<&[u8], FbxError> {
    let end = blob
        .offset
        .checked_add(blob.length)
        .ok_or(FbxError::InvalidFormat)?;
    data.get(blob.offset..end).ok_or(FbxError::Truncated)
}

/// One texture linked to an FBX material, with optional embedded image blob.
#[derive(Clone, Debug, PartialEq)]
pub struct FbxMaterialTexture {
    /// Sanitized `Texture` object name (`texture_<i>` fallback).
    pub texture_name: String,
    /// Property name of the `OP` link to the material, such as `"DiffuseColor"`.
    pub connection_property: Option<String>,
    /// `FileName`/`Filename`/`RelativeFilename` of the texture (or connected
    /// video fallback) when present and non-empty after sanitization.
    pub file_name: Option<String>,
    /// Sanitized `Video` object name when a video is linked to the texture.
    pub video_name: Option<String>,
    /// Range of the connected video's `Content` raw property in the original
    /// input buffer; `None` when no video or no raw `Content` exists.
    pub blob: Option<FbxBlobRef>,
}

/// One FBX material with its `OP`-linked textures.
#[derive(Clone, Debug, PartialEq)]
pub struct FbxMaterial {
    /// Sanitized `Material` object name (`material_<i>` fallback).
    pub name: String,
    /// `Properties70`/`Properties60` `DiffuseColor` when present.
    pub diffuse_color: Option<[f32; 3]>,
    /// Linked textures in `OP` connection order, duplicates removed.
    pub textures: Vec<FbxMaterialTexture>,
}

/// Typed errors returned by [`parse_fbx_meshes`] and [`parse_fbx_materials`].
#[derive(Debug)]
pub enum FbxError {
    /// The file does not start with [`FBX_BINARY_MAGIC`].
    InvalidMagic,
    /// The binary FBX version is outside `7100..=7700`.
    UnsupportedVersion(u32),
    /// The input ended before a declared header, property, array, or terminator.
    Truncated,
    /// Structural violation (bad offsets, lengths, names, or mapping).
    InvalidFormat,
    /// Unknown property type byte.
    UnsupportedProperty(u8),
    /// Unknown array encoding id.
    UnsupportedEncoding(u32),
    /// Compressed array failed `zlib`/`inflate` validation or size checks.
    Decompression,
    /// A parser limit was exceeded.
    LimitExceeded,
    /// Malformed geometry data (indices, polygons, mapping arrays).
    InvalidGeometry,
    /// No `Geometry` node with subtype `"Mesh"` was found.
    MissingGeometry,
    /// More than [`MAX_FBX_MESHES`] mesh geometries were present.
    TooManyMeshes,
    /// More than [`MAX_FBX_MATERIALS`] material objects were present.
    TooManyMaterials,
    /// Non-finite or out-of-`f32`-range numeric data.
    NonFinite,
    /// A bounded buffer allocation failed.
    AllocationFailed,
    /// Mesh asset validation/conversion failed.
    Asset(AssetError),
}

impl fmt::Display for FbxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => f.write_str("invalid FBX binary magic header"),
            Self::UnsupportedVersion(version) => write!(
                f,
                "unsupported FBX version {version}: expected {MIN_FBX_VERSION}..={MAX_FBX_VERSION}"
            ),
            Self::Truncated => f.write_str("truncated FBX data"),
            Self::InvalidFormat => f.write_str("invalid FBX binary structure"),
            Self::UnsupportedProperty(kind) => {
                write!(f, "unsupported FBX property type 0x{kind:02x}")
            }
            Self::UnsupportedEncoding(encoding) => {
                write!(f, "unsupported FBX array encoding {encoding}")
            }
            Self::Decompression => f.write_str("FBX compressed array decompression failed"),
            Self::LimitExceeded => f.write_str("FBX input exceeds parser limits"),
            Self::InvalidGeometry => f.write_str("invalid FBX geometry data"),
            Self::MissingGeometry => f.write_str("FBX file contains no mesh geometry"),
            Self::TooManyMeshes => write!(
                f,
                "FBX file contains more than {MAX_FBX_MESHES} mesh geometries"
            ),
            Self::TooManyMaterials => write!(
                f,
                "FBX file contains more than {MAX_FBX_MATERIALS} materials"
            ),
            Self::NonFinite => f.write_str("FBX data contains a non-finite or out-of-range number"),
            Self::AllocationFailed => f.write_str("FBX allocation failed"),
            Self::Asset(error) => write!(f, "FBX mesh asset error: {error}"),
        }
    }
}

impl std::error::Error for FbxError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Asset(error) => Some(error),
            _ => None,
        }
    }
}

impl From<AssetError> for FbxError {
    fn from(value: AssetError) -> Self {
        Self::Asset(value)
    }
}

#[derive(Debug)]
enum FbxProperty {
    Bool,
    I16,
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    String(Vec<u8>),
    Raw(FbxBlobRef),
    ArrayF32(Vec<f32>),
    ArrayF64(Vec<f64>),
    ArrayI32(Vec<i32>),
    ArrayI64,
    ArrayBool,
}

impl FbxProperty {
    fn as_string_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::String(bytes) => Some(bytes),
            _ => None,
        }
    }

    fn as_i64(&self) -> Option<i64> {
        match self {
            Self::I64(value) => Some(*value),
            Self::I32(value) => Some(i64::from(*value)),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F64(value) => Some(*value),
            Self::F32(value) => Some(f64::from(*value)),
            Self::I64(value) => Some(*value as f64),
            Self::I32(value) => Some(f64::from(*value)),
            _ => None,
        }
    }
}

#[derive(Debug)]
struct FbxNode {
    name: String,
    properties: Vec<FbxProperty>,
    children: Vec<FbxNode>,
}

impl FbxNode {
    fn child(&self, name: &str) -> Option<&Self> {
        self.children.iter().find(|node| node.name == name)
    }

    fn first_f64_array(&self) -> Option<&[f64]> {
        match self.properties.first() {
            Some(FbxProperty::ArrayF64(values)) => Some(values),
            _ => None,
        }
    }

    fn first_i32_array(&self) -> Option<&[i32]> {
        match self.properties.first() {
            Some(FbxProperty::ArrayI32(values)) => Some(values),
            _ => None,
        }
    }

    fn first_string_bytes(&self) -> Option<&[u8]> {
        self.properties
            .first()
            .and_then(FbxProperty::as_string_bytes)
    }

    fn first_string_property(&self) -> Option<&[u8]> {
        self.properties
            .iter()
            .find_map(FbxProperty::as_string_bytes)
    }

    fn first_raw_blob(&self) -> Option<FbxBlobRef> {
        self.properties.iter().find_map(|property| match property {
            FbxProperty::Raw(blob) => Some(*blob),
            _ => None,
        })
    }
}

struct FbxReader<'a> {
    data: &'a [u8],
    version: u32,
    node_count: usize,
    property_count: usize,
}

struct NodeHeader {
    end_offset: usize,
    num_props: usize,
    properties_start: usize,
    properties_end: usize,
    name: String,
}

impl FbxReader<'_> {
    const fn uses_64bit_headers(&self) -> bool {
        self.version >= FBX_64BIT_VERSION
    }

    const fn fixed_header_size(&self) -> usize {
        if self.uses_64bit_headers() {
            25
        } else {
            13
        }
    }

    fn parse_root(&mut self) -> Result<Vec<FbxNode>, FbxError> {
        let mut pos = FBX_BINARY_MAGIC.len() + 4;
        let mut nodes = Vec::new();
        let limit = self.data.len();
        self.parse_node_list(&mut pos, limit, 1, &mut nodes, false)?;
        Ok(nodes)
    }

    fn parse_node_list(
        &mut self,
        pos: &mut usize,
        limit: usize,
        depth: usize,
        nodes: &mut Vec<FbxNode>,
        require_end: bool,
    ) -> Result<(), FbxError> {
        if depth > MAX_FBX_DEPTH {
            return Err(FbxError::LimitExceeded);
        }
        let data = self.data;
        loop {
            let node_start = *pos;
            let header_size = self.fixed_header_size();
            let header = take(data, pos, header_size, limit)?;
            if header.iter().all(|byte| *byte == 0) {
                if require_end && *pos != limit {
                    return Err(FbxError::InvalidFormat);
                }
                return Ok(());
            }
            let node_header = self.parse_node_header(header, node_start, limit)?;
            self.node_count = self
                .node_count
                .checked_add(1)
                .ok_or(FbxError::LimitExceeded)?;
            if self.node_count > MAX_FBX_NODES {
                return Err(FbxError::LimitExceeded);
            }
            if node_header.num_props > node_header.properties_end - node_header.properties_start {
                return Err(FbxError::InvalidFormat);
            }
            self.property_count = self
                .property_count
                .checked_add(node_header.num_props)
                .ok_or(FbxError::LimitExceeded)?;
            if self.property_count > MAX_FBX_PROPERTIES {
                return Err(FbxError::LimitExceeded);
            }

            let mut properties = Vec::new();
            properties
                .try_reserve(node_header.num_props)
                .map_err(|_| FbxError::AllocationFailed)?;
            let mut property_pos = node_header.properties_start;
            for _ in 0..node_header.num_props {
                let property =
                    self.parse_property(&mut property_pos, node_header.properties_end)?;
                properties.push(property);
            }
            if property_pos != node_header.properties_end {
                return Err(FbxError::InvalidFormat);
            }

            let mut children = Vec::new();
            let mut child_pos = node_header.properties_end;
            if node_header.end_offset > node_header.properties_end {
                self.parse_node_list(
                    &mut child_pos,
                    node_header.end_offset,
                    depth + 1,
                    &mut children,
                    true,
                )?;
                if child_pos != node_header.end_offset {
                    return Err(FbxError::InvalidFormat);
                }
            }
            nodes
                .try_reserve(1)
                .map_err(|_| FbxError::AllocationFailed)?;
            nodes.push(FbxNode {
                name: node_header.name,
                properties,
                children,
            });
            *pos = node_header.end_offset;
            if *pos > limit {
                return Err(FbxError::InvalidFormat);
            }
        }
    }

    fn parse_node_header(
        &self,
        header: &[u8],
        node_start: usize,
        limit: usize,
    ) -> Result<NodeHeader, FbxError> {
        let (end_raw, props_raw, props_len_raw, name_len) = if self.uses_64bit_headers() {
            (
                read_u64(header, 0)?,
                read_u64(header, 8)?,
                read_u64(header, 16)?,
                read_u8(header, 24)?,
            )
        } else {
            (
                u64::from(read_u32(header, 0)?),
                u64::from(read_u32(header, 4)?),
                u64::from(read_u32(header, 8)?),
                read_u8(header, 12)?,
            )
        };
        if name_len == 0 {
            return Err(FbxError::InvalidFormat);
        }
        let name_len = usize::from(name_len);
        if name_len > MAX_FBX_NODE_NAME_LEN {
            return Err(FbxError::LimitExceeded);
        }
        let end_offset = usize::try_from(end_raw).map_err(|_| FbxError::LimitExceeded)?;
        let num_props = usize::try_from(props_raw).map_err(|_| FbxError::LimitExceeded)?;
        let props_len = usize::try_from(props_len_raw).map_err(|_| FbxError::LimitExceeded)?;
        if num_props > MAX_FBX_PROPERTIES_PER_NODE {
            return Err(FbxError::LimitExceeded);
        }
        if end_offset > self.data.len() {
            return Err(FbxError::Truncated);
        }
        if end_offset > limit {
            return Err(FbxError::InvalidFormat);
        }
        if end_offset <= node_start {
            return Err(FbxError::InvalidFormat);
        }
        let mut cursor = node_start
            .checked_add(header.len())
            .ok_or(FbxError::InvalidFormat)?;
        let properties_start = cursor
            .checked_add(name_len)
            .ok_or(FbxError::InvalidFormat)?;
        let properties_end = properties_start
            .checked_add(props_len)
            .ok_or(FbxError::InvalidFormat)?;
        if properties_end > end_offset {
            return Err(FbxError::InvalidFormat);
        }
        let body_len = end_offset
            .checked_sub(properties_end)
            .ok_or(FbxError::InvalidFormat)?;
        if body_len != 0 && body_len < self.fixed_header_size() {
            return Err(FbxError::InvalidFormat);
        }
        let name_bytes = take(self.data, &mut cursor, name_len, end_offset)?;
        let name_text = std::str::from_utf8(name_bytes).map_err(|_| FbxError::InvalidFormat)?;
        if name_text.is_empty() || name_text.chars().any(char::is_control) {
            return Err(FbxError::InvalidFormat);
        }
        let mut name = String::new();
        name.try_reserve(name_text.len())
            .map_err(|_| FbxError::AllocationFailed)?;
        name.push_str(name_text);
        Ok(NodeHeader {
            end_offset,
            num_props,
            properties_start,
            properties_end,
            name,
        })
    }

    fn parse_property(&self, pos: &mut usize, limit: usize) -> Result<FbxProperty, FbxError> {
        let data = self.data;
        let type_byte = *take(data, pos, 1, limit)?
            .first()
            .ok_or(FbxError::Truncated)?;
        match type_byte {
            b'Y' => {
                let _ = read_i16(take(data, pos, 2, limit)?, 0)?;
                Ok(FbxProperty::I16)
            }
            b'C' => {
                let value = read_u8(take(data, pos, 1, limit)?, 0)?;
                match value {
                    0 | 1 => Ok(FbxProperty::Bool),
                    _ => Err(FbxError::InvalidFormat),
                }
            }
            b'I' => Ok(FbxProperty::I32(read_i32(take(data, pos, 4, limit)?, 0)?)),
            b'F' => Ok(FbxProperty::F32(read_f32(take(data, pos, 4, limit)?, 0)?)),
            b'D' => Ok(FbxProperty::F64(read_f64(take(data, pos, 8, limit)?, 0)?)),
            b'L' => Ok(FbxProperty::I64(read_i64(take(data, pos, 8, limit)?, 0)?)),
            b'S' => {
                let bytes = self.read_blob(pos, limit)?;
                Ok(FbxProperty::String(bytes))
            }
            b'R' => {
                let length = usize::try_from(read_u32(take(data, pos, 4, limit)?, 0)?)
                    .map_err(|_| FbxError::LimitExceeded)?;
                let offset = *pos;
                let _ = take(data, pos, length, limit)?;
                Ok(FbxProperty::Raw(FbxBlobRef { offset, length }))
            }
            b'f' | b'd' | b'l' | b'i' | b'b' => self.parse_array(pos, limit, type_byte),
            other => Err(FbxError::UnsupportedProperty(other)),
        }
    }

    fn read_blob(&self, pos: &mut usize, limit: usize) -> Result<Vec<u8>, FbxError> {
        let length = usize::try_from(read_u32(take(self.data, pos, 4, limit)?, 0)?)
            .map_err(|_| FbxError::LimitExceeded)?;
        if length > MAX_FBX_BLOB_BYTES {
            return Err(FbxError::LimitExceeded);
        }
        let bytes = take(self.data, pos, length, limit)?;
        copy_bytes(bytes)
    }

    fn parse_array(
        &self,
        pos: &mut usize,
        limit: usize,
        kind: u8,
    ) -> Result<FbxProperty, FbxError> {
        let data = self.data;
        let array_len = read_u32(take(data, pos, 4, limit)?, 0)?;
        let encoding = read_u32(take(data, pos, 4, limit)?, 0)?;
        let data_len = read_u32(take(data, pos, 4, limit)?, 0)?;
        let elements = usize::try_from(array_len).map_err(|_| FbxError::LimitExceeded)?;
        let data_len = usize::try_from(data_len).map_err(|_| FbxError::LimitExceeded)?;
        if data_len > MAX_FBX_ARRAY_BYTES {
            return Err(FbxError::LimitExceeded);
        }
        let element_size = match kind {
            b'f' | b'i' => 4,
            b'd' | b'l' => 8,
            b'b' => 1,
            _ => return Err(FbxError::UnsupportedProperty(kind)),
        };
        let output_len = elements
            .checked_mul(element_size)
            .ok_or(FbxError::LimitExceeded)?;
        if output_len > MAX_FBX_ARRAY_BYTES {
            return Err(FbxError::LimitExceeded);
        }
        let payload = take(data, pos, data_len, limit)?;
        match encoding {
            0 => {
                if data_len != output_len {
                    return Err(FbxError::InvalidFormat);
                }
                decode_array(kind, payload, elements)
            }
            1 => {
                let raw =
                    image::zlib_decompress_limited(payload, output_len).map_err(
                        |error| match error {
                            ImageError::LimitExceeded => FbxError::LimitExceeded,
                            ImageError::InvalidFormat
                            | ImageError::UnsupportedFormat
                            | ImageError::Io(_) => FbxError::Decompression,
                        },
                    )?;
                if raw.len() != output_len {
                    return Err(FbxError::Decompression);
                }
                decode_array(kind, &raw, elements)
            }
            other => Err(FbxError::UnsupportedEncoding(other)),
        }
    }
}

fn decode_array(kind: u8, bytes: &[u8], elements: usize) -> Result<FbxProperty, FbxError> {
    match kind {
        b'f' => Ok(FbxProperty::ArrayF32(decode_f32(bytes, elements)?)),
        b'd' => Ok(FbxProperty::ArrayF64(decode_f64(bytes, elements)?)),
        b'l' => Ok(FbxProperty::ArrayI64),
        b'i' => Ok(FbxProperty::ArrayI32(decode_i32_array(bytes, elements)?)),
        b'b' => {
            validate_bool_array(bytes, elements)?;
            Ok(FbxProperty::ArrayBool)
        }
        other => Err(FbxError::UnsupportedProperty(other)),
    }
}

fn decode_f32(bytes: &[u8], elements: usize) -> Result<Vec<f32>, FbxError> {
    let mut out = Vec::new();
    out.try_reserve(elements)
        .map_err(|_| FbxError::AllocationFailed)?;
    for chunk in bytes.chunks_exact(4) {
        let raw: [u8; 4] = chunk.try_into().map_err(|_| FbxError::InvalidFormat)?;
        out.push(f32::from_le_bytes(raw));
    }
    if out.len() != elements {
        return Err(FbxError::InvalidFormat);
    }
    Ok(out)
}

fn decode_f64(bytes: &[u8], elements: usize) -> Result<Vec<f64>, FbxError> {
    let mut out = Vec::new();
    out.try_reserve(elements)
        .map_err(|_| FbxError::AllocationFailed)?;
    for chunk in bytes.chunks_exact(8) {
        let raw: [u8; 8] = chunk.try_into().map_err(|_| FbxError::InvalidFormat)?;
        out.push(f64::from_le_bytes(raw));
    }
    if out.len() != elements {
        return Err(FbxError::InvalidFormat);
    }
    Ok(out)
}

fn decode_i32_array(bytes: &[u8], elements: usize) -> Result<Vec<i32>, FbxError> {
    let mut out = Vec::new();
    out.try_reserve(elements)
        .map_err(|_| FbxError::AllocationFailed)?;
    for chunk in bytes.chunks_exact(4) {
        let raw: [u8; 4] = chunk.try_into().map_err(|_| FbxError::InvalidFormat)?;
        out.push(i32::from_le_bytes(raw));
    }
    if out.len() != elements {
        return Err(FbxError::InvalidFormat);
    }
    Ok(out)
}

fn validate_bool_array(bytes: &[u8], elements: usize) -> Result<(), FbxError> {
    if bytes.len() != elements || bytes.iter().any(|byte| *byte > 1) {
        return Err(FbxError::InvalidFormat);
    }
    Ok(())
}

fn take<'a>(
    data: &'a [u8],
    pos: &mut usize,
    len: usize,
    limit: usize,
) -> Result<&'a [u8], FbxError> {
    let end = pos.checked_add(len).ok_or(FbxError::InvalidFormat)?;
    if end > data.len() {
        return Err(FbxError::Truncated);
    }
    if end > limit {
        return Err(FbxError::InvalidFormat);
    }
    let slice = data.get(*pos..end).ok_or(FbxError::Truncated)?;
    *pos = end;
    Ok(slice)
}

fn read_u8(bytes: &[u8], offset: usize) -> Result<u8, FbxError> {
    bytes.get(offset).copied().ok_or(FbxError::Truncated)
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, FbxError> {
    let end = offset.checked_add(2).ok_or(FbxError::InvalidFormat)?;
    let raw: [u8; 2] = bytes
        .get(offset..end)
        .ok_or(FbxError::Truncated)?
        .try_into()
        .map_err(|_| FbxError::InvalidFormat)?;
    Ok(u16::from_le_bytes(raw))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, FbxError> {
    let end = offset.checked_add(4).ok_or(FbxError::InvalidFormat)?;
    let raw: [u8; 4] = bytes
        .get(offset..end)
        .ok_or(FbxError::Truncated)?
        .try_into()
        .map_err(|_| FbxError::InvalidFormat)?;
    Ok(u32::from_le_bytes(raw))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, FbxError> {
    let end = offset.checked_add(8).ok_or(FbxError::InvalidFormat)?;
    let raw: [u8; 8] = bytes
        .get(offset..end)
        .ok_or(FbxError::Truncated)?
        .try_into()
        .map_err(|_| FbxError::InvalidFormat)?;
    Ok(u64::from_le_bytes(raw))
}

fn read_i16(bytes: &[u8], offset: usize) -> Result<i16, FbxError> {
    Ok(read_u16(bytes, offset)? as i16)
}

fn read_i32(bytes: &[u8], offset: usize) -> Result<i32, FbxError> {
    Ok(read_u32(bytes, offset)? as i32)
}

fn read_i64(bytes: &[u8], offset: usize) -> Result<i64, FbxError> {
    Ok(read_u64(bytes, offset)? as i64)
}

fn read_f32(bytes: &[u8], offset: usize) -> Result<f32, FbxError> {
    Ok(f32::from_bits(read_u32(bytes, offset)?))
}

fn read_f64(bytes: &[u8], offset: usize) -> Result<f64, FbxError> {
    Ok(f64::from_bits(read_u64(bytes, offset)?))
}

fn copy_bytes(bytes: &[u8]) -> Result<Vec<u8>, FbxError> {
    let mut out = Vec::new();
    out.try_reserve(bytes.len())
        .map_err(|_| FbxError::AllocationFailed)?;
    out.extend_from_slice(bytes);
    Ok(out)
}

fn push_checked<T>(vector: &mut Vec<T>, value: T) -> Result<(), FbxError> {
    vector
        .try_reserve(1)
        .map_err(|_| FbxError::AllocationFailed)?;
    vector.push(value);
    Ok(())
}

fn finite_f32(value: f64) -> Result<f32, FbxError> {
    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
        return Err(FbxError::NonFinite);
    }
    Ok(value as f32)
}

#[derive(Clone, Copy)]
enum LayerMapping {
    ByPolygonVertex,
    ByControlPoint,
}

#[derive(Clone, Copy)]
enum LayerReference {
    Direct,
    IndexToDirect,
}

struct PolygonSpan {
    start: usize,
    count: usize,
}

fn required_string_child<'a>(node: &'a FbxNode, name: &str) -> Result<&'a str, FbxError> {
    let child = node.child(name).ok_or(FbxError::InvalidGeometry)?;
    let bytes = child
        .first_string_bytes()
        .ok_or(FbxError::InvalidGeometry)?;
    std::str::from_utf8(bytes).map_err(|_| FbxError::InvalidGeometry)
}

fn parse_mapping(node: &FbxNode) -> Result<LayerMapping, FbxError> {
    let value = required_string_child(node, "MappingInformationType")?;
    match value {
        "ByPolygonVertex" => Ok(LayerMapping::ByPolygonVertex),
        "ByControlPoint" | "ByVertice" => Ok(LayerMapping::ByControlPoint),
        _ => Err(FbxError::InvalidGeometry),
    }
}

fn parse_reference(node: &FbxNode) -> Result<LayerReference, FbxError> {
    let value = required_string_child(node, "ReferenceInformationType")?;
    match value {
        "Direct" => Ok(LayerReference::Direct),
        "IndexToDirect" => Ok(LayerReference::IndexToDirect),
        _ => Err(FbxError::InvalidGeometry),
    }
}

fn index_array_child<'a>(node: &'a FbxNode, names: &[&str]) -> Result<&'a [i32], FbxError> {
    for name in names {
        if let Some(child) = node.child(name) {
            return child.first_i32_array().ok_or(FbxError::InvalidGeometry);
        }
    }
    Err(FbxError::InvalidGeometry)
}

fn checked_index(value: i32, value_count: usize) -> Result<usize, FbxError> {
    let index = usize::try_from(value).map_err(|_| FbxError::InvalidGeometry)?;
    if index >= value_count {
        return Err(FbxError::InvalidGeometry);
    }
    Ok(index)
}

fn mapping_unit(
    mapping: LayerMapping,
    corner: usize,
    corner_points: &[u32],
) -> Result<usize, FbxError> {
    match mapping {
        LayerMapping::ByPolygonVertex => Ok(corner),
        LayerMapping::ByControlPoint => {
            let control = corner_points.get(corner).ok_or(FbxError::InvalidGeometry)?;
            usize::try_from(*control).map_err(|_| FbxError::InvalidGeometry)
        }
    }
}

fn layer_units(mapping: LayerMapping, control_count: usize, total_corners: usize) -> usize {
    match mapping {
        LayerMapping::ByPolygonVertex => total_corners,
        LayerMapping::ByControlPoint => control_count,
    }
}

fn extract_uv_layer(
    geometry: &FbxNode,
    control_count: usize,
    corner_points: &[u32],
) -> Result<Option<Vec<[f32; 2]>>, FbxError> {
    let Some(layer) = geometry.child("LayerElementUV") else {
        return Ok(None);
    };
    let uv_node = layer.child("UV").ok_or(FbxError::InvalidGeometry)?;
    let values = uv_node.first_f64_array().ok_or(FbxError::InvalidGeometry)?;
    if values.len() % 2 != 0 {
        return Err(FbxError::InvalidGeometry);
    }
    for &value in values {
        finite_f32(value)?;
    }
    let value_count = values.len() / 2;
    let mapping = parse_mapping(layer)?;
    let reference = parse_reference(layer)?;
    let total_corners = corner_points.len();
    let units = layer_units(mapping, control_count, total_corners);
    let indices = match reference {
        LayerReference::Direct => {
            if value_count != units {
                return Err(FbxError::InvalidGeometry);
            }
            None
        }
        LayerReference::IndexToDirect => {
            let indices = index_array_child(layer, &["UVIndex", "Index"])?;
            if indices.len() != units {
                return Err(FbxError::InvalidGeometry);
            }
            for &raw in indices {
                checked_index(raw, value_count)?;
            }
            Some(indices)
        }
    };
    let mut result = Vec::new();
    result
        .try_reserve(total_corners)
        .map_err(|_| FbxError::AllocationFailed)?;
    for corner in 0..total_corners {
        let unit = mapping_unit(mapping, corner, corner_points)?;
        let value_index = if let Some(list) = indices {
            let raw = list.get(unit).copied().ok_or(FbxError::InvalidGeometry)?;
            checked_index(raw, value_count)?
        } else {
            if unit >= value_count {
                return Err(FbxError::InvalidGeometry);
            }
            unit
        };
        let base = value_index
            .checked_mul(2)
            .ok_or(FbxError::InvalidGeometry)?;
        let u = values.get(base).copied().ok_or(FbxError::InvalidGeometry)?;
        let v = values
            .get(base + 1)
            .copied()
            .ok_or(FbxError::InvalidGeometry)?;
        result.push([finite_f32(u)?, finite_f32(v)?]);
    }
    Ok(Some(result))
}

fn normal_values(layer: &FbxNode) -> Result<&[f64], FbxError> {
    for name in ["Normal", "Normals"] {
        if let Some(child) = layer.child(name) {
            return child.first_f64_array().ok_or(FbxError::InvalidGeometry);
        }
    }
    Err(FbxError::InvalidGeometry)
}

fn extract_normal_layer(
    geometry: &FbxNode,
    control_count: usize,
    corner_points: &[u32],
) -> Result<Option<Vec<[f32; 3]>>, FbxError> {
    let Some(layer) = geometry.child("LayerElementNormal") else {
        return Ok(None);
    };
    let values = normal_values(layer)?;
    if values.len() % 3 != 0 {
        return Err(FbxError::InvalidGeometry);
    }
    for &value in values {
        finite_f32(value)?;
    }
    let value_count = values.len() / 3;
    let mapping = parse_mapping(layer)?;
    let reference = parse_reference(layer)?;
    let total_corners = corner_points.len();
    let units = layer_units(mapping, control_count, total_corners);
    let indices = match reference {
        LayerReference::Direct => {
            if value_count != units {
                return Err(FbxError::InvalidGeometry);
            }
            None
        }
        LayerReference::IndexToDirect => {
            let indices = index_array_child(layer, &["NormalsIndex", "NormalIndex", "Index"])?;
            if indices.len() != units {
                return Err(FbxError::InvalidGeometry);
            }
            for &raw in indices {
                checked_index(raw, value_count)?;
            }
            Some(indices)
        }
    };
    let mut result = Vec::new();
    result
        .try_reserve(total_corners)
        .map_err(|_| FbxError::AllocationFailed)?;
    for corner in 0..total_corners {
        let unit = mapping_unit(mapping, corner, corner_points)?;
        let value_index = if let Some(list) = indices {
            let raw = list.get(unit).copied().ok_or(FbxError::InvalidGeometry)?;
            checked_index(raw, value_count)?
        } else {
            if unit >= value_count {
                return Err(FbxError::InvalidGeometry);
            }
            unit
        };
        let base = value_index
            .checked_mul(3)
            .ok_or(FbxError::InvalidGeometry)?;
        let x = values.get(base).copied().ok_or(FbxError::InvalidGeometry)?;
        let y = values
            .get(base + 1)
            .copied()
            .ok_or(FbxError::InvalidGeometry)?;
        let z = values
            .get(base + 2)
            .copied()
            .ok_or(FbxError::InvalidGeometry)?;
        result.push([finite_f32(x)?, finite_f32(y)?, finite_f32(z)?]);
    }
    Ok(Some(result))
}

fn parse_polygons(
    raw_indices: &[i32],
    control_count: usize,
) -> Result<(Vec<u32>, Vec<PolygonSpan>, usize), FbxError> {
    let mut corner_points = Vec::new();
    let mut spans = Vec::new();
    let mut polygon_start = 0_usize;
    let mut total_indices = 0_usize;
    for &raw in raw_indices {
        let terminates = raw < 0;
        let control = if terminates {
            -i64::from(raw) - 1
        } else {
            i64::from(raw)
        };
        let control = usize::try_from(control).map_err(|_| FbxError::InvalidGeometry)?;
        if control >= control_count {
            return Err(FbxError::InvalidGeometry);
        }
        if corner_points.len() >= MAX_MESH_VERTICES {
            return Err(FbxError::LimitExceeded);
        }
        let control_u32 = u32::try_from(control).map_err(|_| FbxError::InvalidGeometry)?;
        push_checked(&mut corner_points, control_u32)?;
        if terminates {
            let count = corner_points.len() - polygon_start;
            if count < 3 {
                return Err(FbxError::InvalidGeometry);
            }
            validate_polygon(&corner_points, polygon_start, count)?;
            let added = (count - 2).checked_mul(3).ok_or(FbxError::LimitExceeded)?;
            total_indices = total_indices
                .checked_add(added)
                .ok_or(FbxError::LimitExceeded)?;
            if total_indices > MAX_MESH_INDICES {
                return Err(FbxError::LimitExceeded);
            }
            push_checked(
                &mut spans,
                PolygonSpan {
                    start: polygon_start,
                    count,
                },
            )?;
            polygon_start = corner_points.len();
        }
    }
    if polygon_start != corner_points.len() {
        return Err(FbxError::InvalidGeometry);
    }
    Ok((corner_points, spans, total_indices))
}

fn validate_polygon(corner_points: &[u32], start: usize, count: usize) -> Result<(), FbxError> {
    let first = *corner_points.get(start).ok_or(FbxError::InvalidGeometry)?;
    let mut previous = *corner_points
        .get(start + 1)
        .ok_or(FbxError::InvalidGeometry)?;
    for offset in 2..count {
        let current = *corner_points
            .get(start + offset)
            .ok_or(FbxError::InvalidGeometry)?;
        if first == previous || previous == current || first == current {
            return Err(FbxError::InvalidGeometry);
        }
        previous = current;
    }
    Ok(())
}

fn convert_control_points(geometry: &FbxNode) -> Result<(Vec<[f32; 3]>, usize), FbxError> {
    let vertices_node = geometry
        .child("Vertices")
        .ok_or(FbxError::InvalidGeometry)?;
    let values = vertices_node
        .first_f64_array()
        .ok_or(FbxError::InvalidGeometry)?;
    if values.len() % 3 != 0 {
        return Err(FbxError::InvalidGeometry);
    }
    let control_count = values.len() / 3;
    let mut points = Vec::new();
    points
        .try_reserve(control_count)
        .map_err(|_| FbxError::AllocationFailed)?;
    for chunk in values.chunks_exact(3) {
        let first = *chunk.first().ok_or(FbxError::InvalidGeometry)?;
        let x = finite_f32(first)?;
        let y = finite_f32(*chunk.get(1).ok_or(FbxError::InvalidGeometry)?)?;
        let z = finite_f32(*chunk.get(2).ok_or(FbxError::InvalidGeometry)?)?;
        points.push([x, y, z]);
    }
    Ok((points, control_count))
}

fn build_mesh(geometry: &FbxNode, options: MeshImportOptions) -> Result<MeshAsset, FbxError> {
    let (control_points, control_count) = convert_control_points(geometry)?;
    let polygon_node = geometry
        .child("PolygonVertexIndex")
        .ok_or(FbxError::InvalidGeometry)?;
    let raw_indices = polygon_node
        .first_i32_array()
        .ok_or(FbxError::InvalidGeometry)?;
    let (corner_points, spans, total_indices) = parse_polygons(raw_indices, control_count)?;
    let uvs = extract_uv_layer(geometry, control_count, &corner_points)?;
    let normals = extract_normal_layer(geometry, control_count, &corner_points)?;
    let total_corners = corner_points.len();
    let mut vertices = Vec::new();
    vertices
        .try_reserve(total_corners)
        .map_err(|_| FbxError::AllocationFailed)?;
    for (corner, control) in corner_points.iter().enumerate() {
        let control = usize::try_from(*control).map_err(|_| FbxError::InvalidGeometry)?;
        let position = *control_points
            .get(control)
            .ok_or(FbxError::InvalidGeometry)?;
        let uv = match &uvs {
            Some(values) => *values.get(corner).ok_or(FbxError::InvalidGeometry)?,
            None => [0.0, 0.0],
        };
        vertices.push(Vertex3::new(position, uv));
    }
    let mut indices = Vec::new();
    indices
        .try_reserve(total_indices)
        .map_err(|_| FbxError::AllocationFailed)?;
    for span in &spans {
        let base = u32::try_from(span.start).map_err(|_| FbxError::LimitExceeded)?;
        for offset in 1..span.count - 1 {
            let b = base
                .checked_add(u32::try_from(offset).map_err(|_| FbxError::LimitExceeded)?)
                .ok_or(FbxError::LimitExceeded)?;
            let c = b.checked_add(1).ok_or(FbxError::LimitExceeded)?;
            indices.push(base);
            indices.push(b);
            indices.push(c);
        }
    }
    if indices.len() != total_indices {
        return Err(FbxError::InvalidGeometry);
    }
    let mesh = MeshAsset::new(vertices, indices).map_err(FbxError::Asset)?;
    let mesh = match normals {
        Some(values) => mesh.with_normals(values).map_err(FbxError::Asset)?,
        None => mesh,
    };
    mesh.converted(options).map_err(FbxError::Asset)
}

fn first_integer(node: &FbxNode) -> Option<i64> {
    node.properties.iter().find_map(FbxProperty::as_i64)
}

fn mesh_geometry_parts(node: &FbxNode) -> Option<(Option<i64>, Option<&[u8]>)> {
    let mut subtype_index = None;
    for (index, property) in node.properties.iter().enumerate() {
        if property.as_string_bytes().is_some() {
            subtype_index = Some(index);
        }
    }
    let subtype_index = subtype_index?;
    let subtype = node.properties.get(subtype_index)?.as_string_bytes()?;
    if subtype != b"Mesh" {
        return None;
    }
    let name = node
        .properties
        .get(..subtype_index)?
        .iter()
        .rev()
        .find_map(FbxProperty::as_string_bytes);
    Some((first_integer(node), name))
}

fn sanitize_mesh_name(raw: Option<&[u8]>, mesh_index: usize) -> Result<String, FbxError> {
    let fallback = || format!("mesh_{mesh_index}");
    let Some(raw) = raw else {
        return Ok(fallback());
    };
    let cut = raw.iter().position(|byte| *byte == 0).unwrap_or(raw.len());
    let prefix = raw.get(..cut).ok_or(FbxError::InvalidFormat)?;
    let text = std::str::from_utf8(prefix).map_err(|_| FbxError::InvalidFormat)?;
    let mut cleaned = String::new();
    let mut count = 0_usize;
    for character in text.chars() {
        if character.is_control() {
            continue;
        }
        if count >= MAX_FBX_MESH_NAME_CHARS {
            break;
        }
        cleaned.push(character);
        count += 1;
    }
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return Ok(fallback());
    }
    let mut out = String::new();
    out.try_reserve(trimmed.len())
        .map_err(|_| FbxError::AllocationFailed)?;
    out.push_str(trimmed);
    Ok(out)
}

fn sanitize_optional_name(raw: &[u8]) -> Result<Option<String>, FbxError> {
    let cut = raw.iter().position(|byte| *byte == 0).unwrap_or(raw.len());
    let prefix = raw.get(..cut).ok_or(FbxError::InvalidFormat)?;
    let text = String::from_utf8_lossy(prefix);
    let mut cleaned = String::new();
    cleaned
        .try_reserve(text.len().min(MAX_FBX_NAME_CHARS * 4))
        .map_err(|_| FbxError::AllocationFailed)?;
    let mut count = 0_usize;
    for character in text.chars() {
        if character.is_control() {
            continue;
        }
        if count >= MAX_FBX_NAME_CHARS {
            break;
        }
        cleaned.push(character);
        count += 1;
    }
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let mut out = String::new();
    out.try_reserve(trimmed.len())
        .map_err(|_| FbxError::AllocationFailed)?;
    out.push_str(trimmed);
    Ok(Some(out))
}

fn sanitize_object_name(raw: Option<&[u8]>, fallback: &str) -> Result<String, FbxError> {
    if let Some(bytes) = raw {
        if let Some(name) = sanitize_optional_name(bytes)? {
            return Ok(name);
        }
    }
    let mut out = String::new();
    out.try_reserve(fallback.len())
        .map_err(|_| FbxError::AllocationFailed)?;
    out.push_str(fallback);
    Ok(out)
}

#[derive(Clone, Copy)]
struct ModelTransform {
    translation: [f32; 3],
    rotation_degrees: [f32; 3],
    scale: [f32; 3],
}

impl Default for ModelTransform {
    fn default() -> Self {
        Self {
            translation: [0.0, 0.0, 0.0],
            rotation_degrees: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
}

fn vec3_f64(values: &[f64]) -> Result<[f32; 3], FbxError> {
    if values.len() != 3 {
        return Err(FbxError::InvalidFormat);
    }
    let x = *values.first().ok_or(FbxError::InvalidFormat)?;
    let y = *values.get(1).ok_or(FbxError::InvalidFormat)?;
    let z = *values.get(2).ok_or(FbxError::InvalidFormat)?;
    Ok([finite_f32(x)?, finite_f32(y)?, finite_f32(z)?])
}

fn vec3_f32(values: &[f32]) -> Result<[f32; 3], FbxError> {
    if values.len() != 3 {
        return Err(FbxError::InvalidFormat);
    }
    let x = *values.first().ok_or(FbxError::InvalidFormat)?;
    let y = *values.get(1).ok_or(FbxError::InvalidFormat)?;
    let z = *values.get(2).ok_or(FbxError::InvalidFormat)?;
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(FbxError::NonFinite);
    }
    Ok([x, y, z])
}

fn direct_child_vec3(model: &FbxNode, name: &str) -> Result<Option<[f32; 3]>, FbxError> {
    let Some(child) = model.child(name) else {
        return Ok(None);
    };
    let properties = &child.properties;
    if let [property] = properties.as_slice() {
        return match property {
            FbxProperty::ArrayF64(values) => Ok(Some(vec3_f64(values)?)),
            FbxProperty::ArrayF32(values) => Ok(Some(vec3_f32(values)?)),
            _ => Err(FbxError::InvalidFormat),
        };
    }
    if properties.len() == 3 {
        let mut values = [0.0_f32; 3];
        for (slot, property) in values.iter_mut().zip(properties) {
            let value = property.as_f64().ok_or(FbxError::InvalidFormat)?;
            *slot = finite_f32(value)?;
        }
        return Ok(Some(values));
    }
    Err(FbxError::InvalidFormat)
}

fn property70_record<'a>(node: &'a FbxNode, name: &str) -> Option<&'a FbxNode> {
    for container_name in ["Properties70", "Properties60"] {
        let Some(container) = node.child(container_name) else {
            continue;
        };
        for record in &container.children {
            if record.name != "P" {
                continue;
            }
            let Some(record_name) = record.first_string_bytes() else {
                continue;
            };
            if record_name == name.as_bytes() {
                return Some(record);
            }
        }
    }
    None
}

fn property70_vec3(node: &FbxNode, name: &str) -> Result<Option<[f32; 3]>, FbxError> {
    let Some(record) = property70_record(node, name) else {
        return Ok(None);
    };
    let mut numbers = Vec::new();
    for property in &record.properties {
        if let Some(value) = property.as_f64() {
            push_checked(&mut numbers, value)?;
        }
    }
    Ok(Some(vec3_f64(&numbers)?))
}

fn node_string_property(node: &FbxNode, names: &[&str]) -> Result<Option<String>, FbxError> {
    for name in names {
        if let Some(child) = node.child(name) {
            if let Some(raw) = child.first_string_bytes() {
                if let Some(value) = sanitize_optional_name(raw)? {
                    return Ok(Some(value));
                }
            }
        }
        if let Some(record) = property70_record(node, name) {
            let mut raw_value: Option<&[u8]> = None;
            for property in record.properties.iter().skip(1) {
                if let Some(bytes) = property.as_string_bytes() {
                    raw_value = Some(bytes);
                }
            }
            if let Some(raw) = raw_value {
                if let Some(value) = sanitize_optional_name(raw)? {
                    return Ok(Some(value));
                }
            }
        }
    }
    Ok(None)
}

fn model_vec3(model: &FbxNode, name: &str) -> Result<Option<[f32; 3]>, FbxError> {
    if let Some(values) = direct_child_vec3(model, name)? {
        return Ok(Some(values));
    }
    property70_vec3(model, name)
}

fn parse_model_transform(model: &FbxNode) -> Result<ModelTransform, FbxError> {
    let mut transform = ModelTransform::default();
    if let Some(values) = model_vec3(model, "Lcl Translation")? {
        transform.translation = values;
    }
    if let Some(values) = model_vec3(model, "Lcl Rotation")? {
        transform.rotation_degrees = values;
    }
    if let Some(values) = model_vec3(model, "Lcl Scaling")? {
        transform.scale = values;
    }
    Ok(transform)
}

fn parse_connections(roots: &[FbxNode]) -> Result<BTreeMap<i64, i64>, FbxError> {
    let mut links = BTreeMap::new();
    let Some(connections) = roots.iter().find(|node| node.name == "Connections") else {
        return Ok(links);
    };
    for connection in &connections.children {
        if connection.name != "C" {
            continue;
        }
        let kind = connection
            .first_string_bytes()
            .ok_or(FbxError::InvalidFormat)?;
        if kind != b"OO" {
            continue;
        }
        let child = connection
            .properties
            .get(1)
            .and_then(FbxProperty::as_i64)
            .ok_or(FbxError::InvalidFormat)?;
        let parent = connection
            .properties
            .get(2)
            .and_then(FbxProperty::as_i64)
            .ok_or(FbxError::InvalidFormat)?;
        links.entry(child).or_insert(parent);
    }
    Ok(links)
}

struct MeshGeometryRef<'a> {
    node: &'a FbxNode,
    id: Option<i64>,
    name: Option<&'a [u8]>,
}

fn find_mesh_geometries(objects: &FbxNode) -> Result<Vec<MeshGeometryRef<'_>>, FbxError> {
    let mut geometries = Vec::new();
    for child in &objects.children {
        if child.name != "Geometry" {
            continue;
        }
        if let Some((id, name)) = mesh_geometry_parts(child) {
            if geometries.len() >= MAX_FBX_MESHES {
                return Err(FbxError::TooManyMeshes);
            }
            push_checked(
                &mut geometries,
                MeshGeometryRef {
                    node: child,
                    id,
                    name,
                },
            )?;
        }
    }
    if geometries.is_empty() {
        return Err(FbxError::MissingGeometry);
    }
    Ok(geometries)
}

struct MaterialTextureObject {
    id: Option<i64>,
    name: String,
    file_name: Option<String>,
}

struct MaterialVideoObject {
    id: Option<i64>,
    name: Option<String>,
    file_name: Option<String>,
    blob: Option<FbxBlobRef>,
}

struct MaterialOpLink {
    texture_id: i64,
    material_id: i64,
    property: Option<String>,
}

struct MaterialConnectionData {
    ops: Vec<MaterialOpLink>,
    oo_links: Vec<(i64, i64)>,
}

struct MaterialObjects {
    materials: Vec<FbxMaterial>,
    material_ids: Vec<Option<i64>>,
    textures: Vec<MaterialTextureObject>,
    videos: Vec<MaterialVideoObject>,
}

fn content_blob(video: &FbxNode) -> Option<FbxBlobRef> {
    for child in &video.children {
        if child.name == "Content" {
            if let Some(blob) = child.first_raw_blob() {
                return Some(blob);
            }
        }
    }
    None
}

fn collect_material_objects(objects: &FbxNode) -> Result<MaterialObjects, FbxError> {
    let mut materials = Vec::new();
    let mut material_ids = Vec::new();
    let mut textures = Vec::new();
    let mut videos = Vec::new();
    for child in &objects.children {
        match child.name.as_str() {
            "Material" => {
                if materials.len() >= MAX_FBX_MATERIALS {
                    return Err(FbxError::TooManyMaterials);
                }
                let index = materials.len();
                let fallback = format!("material_{index}");
                let name = sanitize_object_name(child.first_string_property(), &fallback)?;
                let diffuse_color = property70_vec3(child, "DiffuseColor")?;
                push_checked(
                    &mut materials,
                    FbxMaterial {
                        name,
                        diffuse_color,
                        textures: Vec::new(),
                    },
                )?;
                push_checked(&mut material_ids, first_integer(child))?;
            }
            "Texture" => {
                if textures.len() >= MAX_FBX_TEXTURES {
                    return Err(FbxError::LimitExceeded);
                }
                let index = textures.len();
                let fallback = format!("texture_{index}");
                let name = sanitize_object_name(child.first_string_property(), &fallback)?;
                let file_name =
                    node_string_property(child, &["FileName", "Filename", "RelativeFilename"])?;
                push_checked(
                    &mut textures,
                    MaterialTextureObject {
                        id: first_integer(child),
                        name,
                        file_name,
                    },
                )?;
            }
            "Video" => {
                if videos.len() >= MAX_FBX_VIDEOS {
                    return Err(FbxError::LimitExceeded);
                }
                let name = match child.first_string_property() {
                    Some(raw) => sanitize_optional_name(raw)?,
                    None => None,
                };
                let file_name =
                    node_string_property(child, &["FileName", "Filename", "RelativeFilename"])?;
                let blob = content_blob(child);
                push_checked(
                    &mut videos,
                    MaterialVideoObject {
                        id: first_integer(child),
                        name,
                        file_name,
                        blob,
                    },
                )?;
            }
            _ => {}
        }
    }
    Ok(MaterialObjects {
        materials,
        material_ids,
        textures,
        videos,
    })
}

fn parse_material_connections(roots: &[FbxNode]) -> Result<MaterialConnectionData, FbxError> {
    let mut data = MaterialConnectionData {
        ops: Vec::new(),
        oo_links: Vec::new(),
    };
    let Some(connections) = roots.iter().find(|node| node.name == "Connections") else {
        return Ok(data);
    };
    for connection in &connections.children {
        if connection.name != "C" {
            continue;
        }
        let kind = connection
            .first_string_bytes()
            .ok_or(FbxError::InvalidFormat)?;
        match kind {
            b"OO" => {
                let child = connection
                    .properties
                    .get(1)
                    .and_then(FbxProperty::as_i64)
                    .ok_or(FbxError::InvalidFormat)?;
                let parent = connection
                    .properties
                    .get(2)
                    .and_then(FbxProperty::as_i64)
                    .ok_or(FbxError::InvalidFormat)?;
                push_checked(&mut data.oo_links, (child, parent))?;
            }
            b"OP" => {
                let texture_id = connection
                    .properties
                    .get(1)
                    .and_then(FbxProperty::as_i64)
                    .ok_or(FbxError::InvalidFormat)?;
                let material_id = connection
                    .properties
                    .get(2)
                    .and_then(FbxProperty::as_i64)
                    .ok_or(FbxError::InvalidFormat)?;
                let property = match connection.properties.get(3) {
                    Some(property) => {
                        let bytes = property.as_string_bytes().ok_or(FbxError::InvalidFormat)?;
                        sanitize_optional_name(bytes)?
                    }
                    None => None,
                };
                push_checked(
                    &mut data.ops,
                    MaterialOpLink {
                        texture_id,
                        material_id,
                        property,
                    },
                )?;
            }
            _ => {}
        }
    }
    Ok(data)
}

fn parse_fbx_roots(data: &[u8]) -> Result<Vec<FbxNode>, FbxError> {
    if data.len() > MAX_FBX_FILE_BYTES {
        return Err(FbxError::LimitExceeded);
    }
    if data.is_empty() {
        return Err(FbxError::InvalidMagic);
    }
    if data.len() < FBX_BINARY_MAGIC.len() {
        if FBX_BINARY_MAGIC.starts_with(data) {
            return Err(FbxError::Truncated);
        }
        return Err(FbxError::InvalidMagic);
    }
    if data.get(..FBX_BINARY_MAGIC.len()) != Some(FBX_BINARY_MAGIC.as_slice()) {
        return Err(FbxError::InvalidMagic);
    }
    let version_bytes = data
        .get(FBX_BINARY_MAGIC.len()..FBX_BINARY_MAGIC.len() + 4)
        .ok_or(FbxError::Truncated)?;
    let version_raw: [u8; 4] = version_bytes.try_into().map_err(|_| FbxError::Truncated)?;
    let version = u32::from_le_bytes(version_raw);
    if !(MIN_FBX_VERSION..=MAX_FBX_VERSION).contains(&version) {
        return Err(FbxError::UnsupportedVersion(version));
    }
    let mut reader = FbxReader {
        data,
        version,
        node_count: 0,
        property_count: 0,
    };
    reader.parse_root()
}

/// Parse binary FBX `data` into materials with linked textures and blob ranges.
///
/// See the [module documentation](self) for the supported subset, sanitization
/// rules, limits, and error policy. Materials are returned in `Objects` order;
/// each material's `textures` follow `OP` connection order with duplicate links
/// removed. Links to unknown object ids and orphan textures/videos are skipped.
/// Embedded `Video/Content` payloads are referenced by [`FbxBlobRef`] and never
/// copied, so [`blob_bytes`] must be called with the same `data` buffer. A file
/// without an `Objects` node or without `Material` objects yields an empty
/// vector. Structural corruption, malformed connections/properties, invalid
/// diffuse colors, or exceeded limits return typed [`FbxError`] values.
pub fn parse_fbx_materials(data: &[u8]) -> Result<Vec<FbxMaterial>, FbxError> {
    let roots = parse_fbx_roots(data)?;
    let Some(objects) = roots.iter().find(|node| node.name == "Objects") else {
        return Ok(Vec::new());
    };
    let connections = parse_material_connections(&roots)?;
    let mut catalog = collect_material_objects(objects)?;
    let mut material_by_id = BTreeMap::new();
    for (index, id) in catalog.material_ids.iter().enumerate() {
        if let Some(id) = *id {
            material_by_id.entry(id).or_insert(index);
        }
    }
    let mut texture_by_id = BTreeMap::new();
    for (index, texture) in catalog.textures.iter().enumerate() {
        if let Some(id) = texture.id {
            texture_by_id.entry(id).or_insert(index);
        }
    }
    let mut video_by_id = BTreeMap::new();
    for (index, video) in catalog.videos.iter().enumerate() {
        if let Some(id) = video.id {
            video_by_id.entry(id).or_insert(index);
        }
    }
    let mut texture_video = BTreeMap::new();
    for &(video_id, texture_id) in &connections.oo_links {
        let Some(&video_index) = video_by_id.get(&video_id) else {
            continue;
        };
        if !texture_by_id.contains_key(&texture_id) {
            continue;
        }
        texture_video.entry(texture_id).or_insert(video_index);
    }
    let mut seen_links: BTreeSet<(i64, i64, Option<String>)> = BTreeSet::new();
    for link in connections.ops {
        let Some(&material_index) = material_by_id.get(&link.material_id) else {
            continue;
        };
        let Some(&texture_index) = texture_by_id.get(&link.texture_id) else {
            continue;
        };
        let key = (link.texture_id, link.material_id, link.property.clone());
        if !seen_links.insert(key) {
            continue;
        }
        let texture = catalog
            .textures
            .get(texture_index)
            .ok_or(FbxError::InvalidFormat)?;
        let video = texture_video
            .get(&link.texture_id)
            .copied()
            .and_then(|index| catalog.videos.get(index));
        let file_name = match &texture.file_name {
            Some(name) => Some(name.clone()),
            None => video.and_then(|entry| entry.file_name.clone()),
        };
        let video_name = video.and_then(|entry| entry.name.clone());
        let blob = video.and_then(|entry| entry.blob);
        let entry = FbxMaterialTexture {
            texture_name: texture.name.clone(),
            connection_property: link.property,
            file_name,
            video_name,
            blob,
        };
        let material = catalog
            .materials
            .get_mut(material_index)
            .ok_or(FbxError::InvalidFormat)?;
        push_checked(&mut material.textures, entry)?;
    }
    Ok(catalog.materials)
}

/// Parse binary FBX `data` into converted meshes with model transform metadata.
///
/// See the [module documentation](self) for the supported subset, conversion
/// rules, limits, and error policy. Invalid import options are reported when
/// the first mesh is converted as [`FbxError::Asset`] wrapping
/// [`AssetError::MeshImport`].
pub fn parse_fbx_meshes(data: &[u8], options: MeshImportOptions) -> Result<Vec<FbxMesh>, FbxError> {
    let roots = parse_fbx_roots(data)?;
    let objects = roots
        .iter()
        .find(|node| node.name == "Objects")
        .ok_or(FbxError::MissingGeometry)?;
    let mut models: BTreeMap<i64, ModelTransform> = BTreeMap::new();
    for child in &objects.children {
        if child.name == "Model" {
            let transform = parse_model_transform(child)?;
            if let Some(id) = first_integer(child) {
                models.entry(id).or_insert(transform);
            }
        }
    }
    let links = parse_connections(&roots)?;
    let geometries = find_mesh_geometries(objects)?;
    let mut meshes = Vec::new();
    meshes
        .try_reserve(geometries.len())
        .map_err(|_| FbxError::AllocationFailed)?;
    for (index, geometry) in geometries.into_iter().enumerate() {
        let mesh = build_mesh(geometry.node, options)?;
        let clean_name = sanitize_mesh_name(geometry.name, index)?;
        let transform = geometry
            .id
            .and_then(|geometry_id| links.get(&geometry_id).copied())
            .and_then(|model_id| models.get(&model_id).copied())
            .unwrap_or_default();
        meshes.push(FbxMesh {
            name: clean_name,
            mesh,
            translation: transform.translation,
            rotation_degrees: transform.rotation_degrees,
            scale: transform.scale,
        });
    }
    Ok(meshes)
}

#[cfg(test)]
mod tests {
    use super::{
        blob_bytes, parse_fbx_materials, parse_fbx_meshes, FbxBlobRef, FbxError, FbxMaterial,
        FbxMesh, FBX_BINARY_MAGIC, MAX_FBX_ARRAY_BYTES, MAX_FBX_BLOB_BYTES, MAX_FBX_DEPTH,
        MAX_FBX_MATERIALS, MAX_FBX_MESHES, MAX_FBX_NAME_CHARS, MAX_FBX_NODES,
        MAX_FBX_PROPERTIES_PER_NODE, MAX_FBX_TEXTURES, MAX_FBX_VIDEOS,
    };
    use crate::assets::{AssetError, MeshAsset};
    use crate::mesh_import::{CoordinateSystem, MeshImportError, MeshImportOptions};

    const TOL: f32 = 1e-5;

    #[derive(Clone, Debug)]
    enum TestProperty {
        Bool(bool),
        I16(i16),
        I32(i32),
        F32(f32),
        F64(f64),
        I64(i64),
        String(Vec<u8>),
        Raw(Vec<u8>),
        ArrayF32 {
            values: Vec<f32>,
            compress: bool,
        },
        ArrayF64 {
            values: Vec<f64>,
            compress: bool,
        },
        ArrayI32 {
            values: Vec<i32>,
            compress: bool,
        },
        ArrayI64 {
            values: Vec<i64>,
            compress: bool,
        },
        ArrayBool {
            values: Vec<bool>,
            compress: bool,
        },
        CustomArray {
            kind: u8,
            array_len: u32,
            encoding: u32,
            data: Vec<u8>,
        },
        Malformed {
            type_byte: u8,
            payload: Vec<u8>,
        },
    }

    #[derive(Clone, Debug)]
    struct TestNode {
        name: String,
        properties: Vec<TestProperty>,
        children: Vec<TestNode>,
    }

    fn tnode(name: &str, properties: Vec<TestProperty>, children: Vec<TestNode>) -> TestNode {
        TestNode {
            name: name.to_owned(),
            properties,
            children,
        }
    }

    fn s(text: &str) -> TestProperty {
        TestProperty::String(text.as_bytes().to_vec())
    }

    fn s_bytes(bytes: &[u8]) -> TestProperty {
        TestProperty::String(bytes.to_vec())
    }

    fn i64_prop(value: i64) -> TestProperty {
        TestProperty::I64(value)
    }

    fn f64_arr(values: &[f64], compress: bool) -> TestProperty {
        TestProperty::ArrayF64 {
            values: values.to_vec(),
            compress,
        }
    }

    fn i32_arr(values: &[i32], compress: bool) -> TestProperty {
        TestProperty::ArrayI32 {
            values: values.to_vec(),
            compress,
        }
    }

    fn adler32(data: &[u8]) -> u32 {
        const MOD_ADLER: u32 = 65_521;
        let mut a = 1_u32;
        let mut b = 0_u32;
        for &byte in data {
            a = (a + u32::from(byte)) % MOD_ADLER;
            b = (b + a) % MOD_ADLER;
        }
        (b << 16) | a
    }

    fn zlib_store(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&[0x78, 0x01]);
        if data.is_empty() {
            out.push(1);
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&0xffff_u16.to_le_bytes());
        } else {
            let chunks: Vec<&[u8]> = data.chunks(65_535).collect();
            for (index, chunk) in chunks.iter().enumerate() {
                out.push(u8::from(index + 1 == chunks.len()));
                let length = chunk.len() as u16;
                out.extend_from_slice(&length.to_le_bytes());
                out.extend_from_slice(&(!length).to_le_bytes());
                out.extend_from_slice(chunk);
            }
        }
        out.extend_from_slice(&adler32(data).to_be_bytes());
        out
    }

    fn encode_array(out: &mut Vec<u8>, kind: u8, raw: &[u8], count: u32, compress: bool) {
        out.push(kind);
        out.extend_from_slice(&count.to_le_bytes());
        if compress {
            let compressed = zlib_store(raw);
            out.extend_from_slice(&1_u32.to_le_bytes());
            out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
            out.extend_from_slice(&compressed);
        } else {
            out.extend_from_slice(&0_u32.to_le_bytes());
            out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            out.extend_from_slice(raw);
        }
    }

    fn encode_property(out: &mut Vec<u8>, property: &TestProperty) {
        match property {
            TestProperty::Bool(value) => {
                out.push(b'C');
                out.push(u8::from(*value));
            }
            TestProperty::I16(value) => {
                out.push(b'Y');
                out.extend_from_slice(&value.to_le_bytes());
            }
            TestProperty::I32(value) => {
                out.push(b'I');
                out.extend_from_slice(&value.to_le_bytes());
            }
            TestProperty::F32(value) => {
                out.push(b'F');
                out.extend_from_slice(&value.to_le_bytes());
            }
            TestProperty::F64(value) => {
                out.push(b'D');
                out.extend_from_slice(&value.to_le_bytes());
            }
            TestProperty::I64(value) => {
                out.push(b'L');
                out.extend_from_slice(&value.to_le_bytes());
            }
            TestProperty::String(bytes) => {
                out.push(b'S');
                out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(bytes);
            }
            TestProperty::Raw(bytes) => {
                out.push(b'R');
                out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(bytes);
            }
            TestProperty::ArrayF32 { values, compress } => {
                let mut raw = Vec::new();
                for value in values {
                    raw.extend_from_slice(&value.to_le_bytes());
                }
                encode_array(out, b'f', &raw, values.len() as u32, *compress);
            }
            TestProperty::ArrayF64 { values, compress } => {
                let mut raw = Vec::new();
                for value in values {
                    raw.extend_from_slice(&value.to_le_bytes());
                }
                encode_array(out, b'd', &raw, values.len() as u32, *compress);
            }
            TestProperty::ArrayI32 { values, compress } => {
                let mut raw = Vec::new();
                for value in values {
                    raw.extend_from_slice(&value.to_le_bytes());
                }
                encode_array(out, b'i', &raw, values.len() as u32, *compress);
            }
            TestProperty::ArrayI64 { values, compress } => {
                let mut raw = Vec::new();
                for value in values {
                    raw.extend_from_slice(&value.to_le_bytes());
                }
                encode_array(out, b'l', &raw, values.len() as u32, *compress);
            }
            TestProperty::ArrayBool { values, compress } => {
                let raw: Vec<u8> = values.iter().map(|value| u8::from(*value)).collect();
                encode_array(out, b'b', &raw, values.len() as u32, *compress);
            }
            TestProperty::CustomArray {
                kind,
                array_len,
                encoding,
                data,
            } => {
                out.push(*kind);
                out.extend_from_slice(&array_len.to_le_bytes());
                out.extend_from_slice(&encoding.to_le_bytes());
                out.extend_from_slice(&(data.len() as u32).to_le_bytes());
                out.extend_from_slice(data);
            }
            TestProperty::Malformed { type_byte, payload } => {
                out.push(*type_byte);
                out.extend_from_slice(payload);
            }
        }
    }

    fn encode_node_style(out: &mut Vec<u8>, node: &TestNode, version: u32, compact_leaf: bool) {
        let wide = version >= 7500;
        let header_size = if wide { 25 } else { 13 };
        let start = out.len();
        out.extend(std::iter::repeat(0_u8).take(header_size));
        let name = node.name.as_bytes();
        assert!(name.len() <= 255);
        out[start + header_size - 1] = name.len() as u8;
        out.extend_from_slice(name);
        let props_start = out.len();
        for property in &node.properties {
            encode_property(out, property);
        }
        let props_len = out.len() - props_start;
        for child in &node.children {
            encode_node_style(out, child, version, compact_leaf);
        }
        if !(compact_leaf && node.children.is_empty()) {
            out.extend(std::iter::repeat(0_u8).take(header_size));
        }
        let end = out.len();
        let num_props = node.properties.len() as u64;
        if wide {
            out[start..start + 8].copy_from_slice(&(end as u64).to_le_bytes());
            out[start + 8..start + 16].copy_from_slice(&num_props.to_le_bytes());
            out[start + 16..start + 24].copy_from_slice(&(props_len as u64).to_le_bytes());
        } else {
            out[start..start + 4].copy_from_slice(&(end as u32).to_le_bytes());
            out[start + 4..start + 8].copy_from_slice(&(num_props as u32).to_le_bytes());
            out[start + 8..start + 12].copy_from_slice(&(props_len as u32).to_le_bytes());
        }
    }

    fn build_fbx_style(version: u32, roots: &[TestNode], compact_leaf: bool) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(FBX_BINARY_MAGIC);
        out.extend_from_slice(&version.to_le_bytes());
        for root in roots {
            encode_node_style(&mut out, root, version, compact_leaf);
        }
        let null_size = if version >= 7500 { 25 } else { 13 };
        out.extend(std::iter::repeat(0_u8).take(null_size));
        out
    }

    fn build_fbx(version: u32, roots: &[TestNode]) -> Vec<u8> {
        build_fbx_style(version, roots, false)
    }

    fn geometry_node(
        id: i64,
        name: &[u8],
        vertices: &[f64],
        polygons: &[i32],
        extra: Vec<TestNode>,
    ) -> TestNode {
        let mut children = vec![
            tnode("Vertices", vec![f64_arr(vertices, false)], vec![]),
            tnode("PolygonVertexIndex", vec![i32_arr(polygons, false)], vec![]),
        ];
        children.extend(extra);
        tnode(
            "Geometry",
            vec![i64_prop(id), s_bytes(name), s("Mesh")],
            children,
        )
    }

    fn layer_node(
        node_name: &str,
        mapping: &str,
        reference: &str,
        array_child: &str,
        array: &[f64],
        index: Option<(&str, &[i32])>,
    ) -> TestNode {
        let mut children = vec![
            tnode("MappingInformationType", vec![s(mapping)], vec![]),
            tnode("ReferenceInformationType", vec![s(reference)], vec![]),
            tnode(array_child, vec![f64_arr(array, false)], vec![]),
        ];
        if let Some((index_name, values)) = index {
            children.push(tnode(index_name, vec![i32_arr(values, false)], vec![]));
        }
        tnode(node_name, vec![], children)
    }

    fn model_node(
        id: i64,
        name: &str,
        translation: Option<[f64; 3]>,
        rotation: Option<[f64; 3]>,
        scale: Option<[f64; 3]>,
    ) -> TestNode {
        let mut children = Vec::new();
        if let Some(values) = translation {
            children.push(tnode(
                "Lcl Translation",
                vec![f64_arr(&values, false)],
                vec![],
            ));
        }
        if let Some(values) = rotation {
            children.push(tnode("Lcl Rotation", vec![f64_arr(&values, false)], vec![]));
        }
        if let Some(values) = scale {
            children.push(tnode("Lcl Scaling", vec![f64_arr(&values, false)], vec![]));
        }
        tnode("Model", vec![i64_prop(id), s(name), s("Mesh")], children)
    }

    fn connections_node(links: &[(i64, i64)]) -> TestNode {
        let children: Vec<TestNode> = links
            .iter()
            .map(|(child, parent)| {
                tnode(
                    "C",
                    vec![s("OO"), i64_prop(*child), i64_prop(*parent)],
                    vec![],
                )
            })
            .collect();
        tnode("Connections", vec![], children)
    }

    fn p_record(name: &str, values: [f64; 3]) -> TestNode {
        tnode(
            "P",
            vec![
                s(name),
                s(name),
                s(""),
                s("A"),
                TestProperty::F64(values[0]),
                TestProperty::F64(values[1]),
                TestProperty::F64(values[2]),
            ],
            vec![],
        )
    }

    fn p_string_record(name: &str, value: &str) -> TestNode {
        tnode(
            "P",
            vec![s(name), s("KString"), s(""), s(""), s(value)],
            vec![],
        )
    }

    fn op_connection(texture_id: i64, material_id: i64, property: &str) -> TestNode {
        tnode(
            "C",
            vec![
                s("OP"),
                i64_prop(texture_id),
                i64_prop(material_id),
                s(property),
            ],
            vec![],
        )
    }

    fn oo_connection(child_id: i64, parent_id: i64) -> TestNode {
        tnode(
            "C",
            vec![s("OO"), i64_prop(child_id), i64_prop(parent_id)],
            vec![],
        )
    }

    fn material_node(id: i64, name: &[u8], diffuse: Option<[f64; 3]>) -> TestNode {
        let mut children = Vec::new();
        if let Some(values) = diffuse {
            children.push(tnode(
                "Properties70",
                vec![],
                vec![p_record("DiffuseColor", values)],
            ));
        }
        tnode(
            "Material",
            vec![i64_prop(id), s_bytes(name), s("")],
            children,
        )
    }

    fn texture_node(id: i64, name: &[u8], children: Vec<TestNode>) -> TestNode {
        tnode(
            "Texture",
            vec![i64_prop(id), s_bytes(name), s("")],
            children,
        )
    }

    fn video_node(id: i64, name: &[u8], children: Vec<TestNode>) -> TestNode {
        tnode(
            "Video",
            vec![i64_prop(id), s_bytes(name), s("Clip")],
            children,
        )
    }

    fn content_node(bytes: Vec<u8>) -> TestNode {
        tnode("Content", vec![TestProperty::Raw(bytes)], vec![])
    }

    fn assert_material_error(result: Result<Vec<FbxMaterial>, FbxError>, expected: &FbxError) {
        match result {
            Err(error) => assert_eq!(
                std::mem::discriminant(&error),
                std::mem::discriminant(expected),
                "unexpected error {error}"
            ),
            Ok(_) => panic!("expected error"),
        }
    }

    fn blob_ref(offset: usize, length: usize) -> FbxBlobRef {
        FbxBlobRef { offset, length }
    }

    fn material_file_with_records(records: Vec<TestNode>) -> Vec<u8> {
        let material = tnode(
            "Material",
            vec![i64_prop(1), s("M"), s("")],
            vec![tnode("Properties70", vec![], records)],
        );
        build_fbx(7400, &[tnode("Objects", vec![], vec![material])])
    }

    fn assert_close3(actual: [f32; 3], expected: [f32; 3]) {
        for index in 0..3 {
            assert!(
                (actual[index] - expected[index]).abs() <= TOL,
                "component {index}: actual {actual:?}, expected {expected:?}"
            );
        }
    }

    fn assert_close2(actual: [f32; 2], expected: [f32; 2]) {
        for index in 0..2 {
            assert!(
                (actual[index] - expected[index]).abs() <= TOL,
                "component {index}: actual {actual:?}, expected {expected:?}"
            );
        }
    }

    fn triangle_geometry(extra: Vec<TestNode>) -> TestNode {
        geometry_node(
            100,
            b"Tri\x00\x01Geometry",
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            &[0, 1, -3],
            extra,
        )
    }

    fn tri_geometry_with_polygons(polygons: &[i32]) -> TestNode {
        geometry_node(
            1,
            b"G",
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            polygons,
            vec![],
        )
    }

    fn single_geometry_fbx(geometry: TestNode) -> Vec<u8> {
        build_fbx(
            7400,
            &[
                tnode("Objects", vec![], vec![geometry]),
                tnode("Connections", vec![], vec![]),
            ],
        )
    }

    fn assert_error(result: Result<Vec<FbxMesh>, FbxError>, expected: &FbxError) {
        match result {
            Err(error) => assert_eq!(
                std::mem::discriminant(&error),
                std::mem::discriminant(expected),
                "unexpected error {error}"
            ),
            Ok(_) => panic!("expected error"),
        }
    }

    fn assert_layer_error(layer: TestNode, expected: &FbxError) {
        let bytes = single_geometry_fbx(triangle_geometry(vec![layer]));
        assert_error(
            parse_fbx_meshes(&bytes, MeshImportOptions::identity()),
            expected,
        );
    }

    #[test]
    fn parses_7400_7500_and_7100_triangle_with_layers_and_model() {
        let normal_layer = layer_node(
            "LayerElementNormal",
            "ByPolygonVertex",
            "Direct",
            "Normal",
            &[0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            None,
        );
        let uv_layer = layer_node(
            "LayerElementUV",
            "ByPolygonVertex",
            "Direct",
            "UV",
            &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            None,
        );
        let geometry = triangle_geometry(vec![normal_layer, uv_layer]);
        let model = model_node(
            1,
            "Tri\x00\x01Model",
            Some([10.0, 20.0, 30.0]),
            Some([5.0, 90.0, -10.0]),
            Some([2.0, 3.0, 4.0]),
        );
        let roots = [
            tnode("Objects", vec![], vec![geometry, model]),
            connections_node(&[(100, 1)]),
        ];

        for version in [7100_u32, 7400, 7500] {
            let bytes = build_fbx(version, &roots);
            let meshes =
                parse_fbx_meshes(&bytes, MeshImportOptions::identity()).expect("parse valid fbx");
            assert_eq!(meshes.len(), 1);
            let entry = &meshes[0];
            assert_eq!(entry.name, "Tri");
            assert_eq!(
                entry.translation,
                [10.0_f32, 20.0, 30.0],
                "version {version}"
            );
            assert_eq!(entry.rotation_degrees, [5.0_f32, 90.0, -10.0]);
            assert_eq!(entry.scale, [2.0_f32, 3.0, 4.0]);
            assert_eq!(entry.mesh.vertices.len(), 3);
            assert_eq!(entry.mesh.indices, vec![0, 1, 2]);
            assert_close3(entry.mesh.vertices[0].position, [0.0, 0.0, 0.0]);
            assert_close3(entry.mesh.vertices[1].position, [1.0, 0.0, 0.0]);
            assert_close3(entry.mesh.vertices[2].position, [0.0, 1.0, 0.0]);
            assert_close2(entry.mesh.vertices[0].uv, [0.0, 0.0]);
            assert_close2(entry.mesh.vertices[1].uv, [1.0, 0.0]);
            assert_close2(entry.mesh.vertices[2].uv, [0.0, 1.0]);
            let normals = entry.mesh.normals().expect("normals preserved");
            assert_close3(normals[0], [0.0, 0.0, 1.0]);
            assert_close3(normals[1], [0.0, 1.0, 0.0]);
            assert_close3(normals[2], [1.0, 0.0, 0.0]);
        }
    }

    #[test]
    fn quad_and_polygon_fan_triangulation_and_no_layers() {
        let quad = geometry_node(
            1,
            b"Quad",
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            &[0, 1, 2, -4],
            vec![],
        );
        let meshes =
            parse_fbx_meshes(&single_geometry_fbx(quad), MeshImportOptions::identity()).unwrap();
        assert_eq!(meshes.len(), 1);
        let mesh = &meshes[0].mesh;
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.indices, vec![0, 1, 2, 0, 2, 3]);
        assert!(!mesh.has_normals());
        for vertex in &mesh.vertices {
            assert_eq!(vertex.uv, [0.0, 0.0]);
        }

        let pentagon = geometry_node(
            2,
            b"Pentagon",
            &[
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 0.0,
            ],
            &[0, 1, 2, 3, -5],
            vec![],
        );
        let meshes = parse_fbx_meshes(
            &single_geometry_fbx(pentagon),
            MeshImportOptions::identity(),
        )
        .unwrap();
        let mesh = &meshes[0].mesh;
        assert_eq!(mesh.vertices.len(), 5);
        assert_eq!(mesh.indices, vec![0, 1, 2, 0, 2, 3, 0, 3, 4]);

        let two_polygons = geometry_node(
            3,
            b"Two",
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            &[0, 1, -3, 0, 1, 2, -4],
            vec![],
        );
        let meshes = parse_fbx_meshes(
            &single_geometry_fbx(two_polygons),
            MeshImportOptions::identity(),
        )
        .unwrap();
        let mesh = &meshes[0].mesh;
        assert_eq!(mesh.vertices.len(), 7);
        assert_eq!(mesh.indices, vec![0, 1, 2, 3, 4, 5, 3, 5, 6]);
    }

    #[test]
    fn direct_and_indexed_normal_and_uv_mappings() {
        let control_normals = layer_node(
            "LayerElementNormal",
            "ByControlPoint",
            "Direct",
            "Normals",
            &[0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            None,
        );
        let control_uvs = layer_node(
            "LayerElementUV",
            "ByVertice",
            "Direct",
            "UV",
            &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            None,
        );
        let bytes = single_geometry_fbx(triangle_geometry(vec![control_normals, control_uvs]));
        let meshes = parse_fbx_meshes(&bytes, MeshImportOptions::identity()).unwrap();
        let mesh = &meshes[0].mesh;
        let normals = mesh.normals().unwrap();
        assert_close3(normals[0], [0.0, 0.0, 1.0]);
        assert_close3(normals[1], [0.0, 1.0, 0.0]);
        assert_close3(normals[2], [1.0, 0.0, 0.0]);
        assert_close2(mesh.vertices[0].uv, [0.1, 0.2]);
        assert_close2(mesh.vertices[1].uv, [0.3, 0.4]);
        assert_close2(mesh.vertices[2].uv, [0.5, 0.6]);

        let indexed_normals = layer_node(
            "LayerElementNormal",
            "ByPolygonVertex",
            "IndexToDirect",
            "Normal",
            &[0.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            Some(("NormalsIndex", &[1, 0, 1])),
        );
        let indexed_uvs = layer_node(
            "LayerElementUV",
            "ByPolygonVertex",
            "IndexToDirect",
            "UV",
            &[0.25, 0.5, 0.75, 0.5],
            Some(("UVIndex", &[0, 1, 0])),
        );
        let bytes = single_geometry_fbx(triangle_geometry(vec![indexed_normals, indexed_uvs]));
        let meshes = parse_fbx_meshes(&bytes, MeshImportOptions::identity()).unwrap();
        let mesh = &meshes[0].mesh;
        let normals = mesh.normals().unwrap();
        assert_close3(normals[0], [0.0, 1.0, 0.0]);
        assert_close3(normals[1], [0.0, 0.0, 1.0]);
        assert_close3(normals[2], [0.0, 1.0, 0.0]);
        assert_close2(mesh.vertices[0].uv, [0.25, 0.5]);
        assert_close2(mesh.vertices[1].uv, [0.75, 0.5]);
        assert_close2(mesh.vertices[2].uv, [0.25, 0.5]);
    }

    #[test]
    fn indexed_control_point_mappings_and_alternate_index_child() {
        let normals = layer_node(
            "LayerElementNormal",
            "ByControlPoint",
            "IndexToDirect",
            "Normal",
            &[0.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            Some(("Index", &[1, 0, 1])),
        );
        let uvs = layer_node(
            "LayerElementUV",
            "ByControlPoint",
            "IndexToDirect",
            "UV",
            &[0.2, 0.3, 0.4, 0.5],
            Some(("Index", &[0, 1, 0])),
        );
        let bytes = single_geometry_fbx(triangle_geometry(vec![normals, uvs]));
        let meshes = parse_fbx_meshes(&bytes, MeshImportOptions::identity()).unwrap();
        let mesh = &meshes[0].mesh;
        let normals = mesh.normals().unwrap();
        assert_close3(normals[0], [0.0, 1.0, 0.0]);
        assert_close3(normals[1], [0.0, 0.0, 1.0]);
        assert_close3(normals[2], [0.0, 1.0, 0.0]);
        assert_close2(mesh.vertices[0].uv, [0.2, 0.3]);
        assert_close2(mesh.vertices[1].uv, [0.4, 0.5]);
        assert_close2(mesh.vertices[2].uv, [0.2, 0.3]);
    }

    #[test]
    fn compressed_raw_arrays_of_all_supported_kinds_parse() {
        let node = tnode(
            "AllProps",
            vec![
                TestProperty::Bool(true),
                TestProperty::I16(-7),
                TestProperty::I32(42),
                TestProperty::F32(1.5),
                TestProperty::F64(2.5),
                TestProperty::I64(123_456_789),
                s("text"),
                TestProperty::Raw(vec![1, 2, 3]),
                TestProperty::ArrayF32 {
                    values: vec![1.0, 2.0],
                    compress: true,
                },
                TestProperty::ArrayF64 {
                    values: vec![3.0, 4.0, 5.0],
                    compress: true,
                },
                TestProperty::ArrayI32 {
                    values: vec![-1, 0, 1],
                    compress: false,
                },
                TestProperty::ArrayI64 {
                    values: vec![10, 20],
                    compress: true,
                },
                TestProperty::ArrayBool {
                    values: vec![true, false, true],
                    compress: true,
                },
            ],
            vec![],
        );
        for version in [7400_u32, 7500] {
            let bytes = build_fbx(
                version,
                &[
                    tnode("Properties", vec![], vec![node.clone()]),
                    tnode(
                        "Objects",
                        vec![],
                        vec![geometry_node(
                            1,
                            b"G",
                            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                            &[0, 1, -3],
                            vec![],
                        )],
                    ),
                ],
            );
            let meshes = parse_fbx_meshes(&bytes, MeshImportOptions::identity()).unwrap();
            assert_eq!(meshes.len(), 1);
            assert_eq!(meshes[0].mesh.vertices.len(), 3);
        }
    }

    #[test]
    fn compact_leaf_nodes_and_large_raw_media_blobs_parse() {
        let big_blob = vec![0xab_u8; 2 * 1024 * 1024];
        for version in [7400_u32, 7500] {
            let video = tnode(
                "Video",
                vec![i64_prop(77), s("Video"), s("Clip")],
                vec![tnode(
                    "Content",
                    vec![TestProperty::Raw(big_blob.clone())],
                    vec![],
                )],
            );
            let bytes = build_fbx_style(
                version,
                &[
                    tnode("Objects", vec![], vec![video, triangle_geometry(vec![])]),
                    connections_node(&[]),
                ],
                true,
            );
            let meshes = parse_fbx_meshes(&bytes, MeshImportOptions::identity()).unwrap();
            assert_eq!(meshes.len(), 1);
            assert_eq!(meshes[0].mesh.vertices.len(), 3);
            assert_eq!(meshes[0].mesh.indices, vec![0, 1, 2]);
        }
    }

    #[test]
    fn model_transforms_direct_properties70_defaults_and_multiple_models() {
        let first = geometry_node(101, b"First\x00\x01Geometry", &[0.0; 9], &[], vec![]);
        let second = geometry_node(102, b"Second", &[0.0; 9], &[], vec![]);
        let third = geometry_node(103, b"Third", &[0.0; 9], &[], vec![]);
        let first_model = model_node(
            201,
            "First\x00\x01Model",
            Some([1.0, 2.0, 3.0]),
            Some([10.0, 20.0, 30.0]),
            Some([2.0, 2.0, 2.0]),
        );
        let second_model = tnode(
            "Model",
            vec![i64_prop(202), s("SecondModel"), s("Mesh")],
            vec![tnode(
                "Properties70",
                vec![],
                vec![
                    p_record("Lcl Translation", [1.5, -2.25, 3.0]),
                    p_record("Lcl Rotation", [0.0, 45.0, 90.0]),
                    p_record("Lcl Scaling", [0.5, 0.5, 0.5]),
                ],
            )],
        );
        let scalar_model = tnode(
            "Model",
            vec![i64_prop(203), s("ScalarModel"), s("Mesh")],
            vec![
                tnode(
                    "Lcl Translation",
                    vec![
                        TestProperty::F64(7.0),
                        TestProperty::F64(8.0),
                        TestProperty::F64(9.0),
                    ],
                    vec![],
                ),
                tnode(
                    "Lcl Rotation",
                    vec![
                        TestProperty::F64(1.0),
                        TestProperty::F64(2.0),
                        TestProperty::F64(3.0),
                    ],
                    vec![],
                ),
                tnode(
                    "Lcl Scaling",
                    vec![
                        TestProperty::F64(3.0),
                        TestProperty::F64(3.0),
                        TestProperty::F64(3.0),
                    ],
                    vec![],
                ),
            ],
        );
        let ignored = tnode("C", vec![s("OP"), i64_prop(101), i64_prop(202)], vec![]);
        let mut connections_children = vec![
            ignored,
            tnode("C", vec![s("OO"), i64_prop(101), i64_prop(201)], vec![]),
            tnode("C", vec![s("OO"), i64_prop(102), i64_prop(202)], vec![]),
        ];
        connections_children.push(tnode(
            "C",
            vec![s("OO"), i64_prop(999), i64_prop(203)],
            vec![],
        ));
        let bytes = build_fbx(
            7400,
            &[
                tnode(
                    "Objects",
                    vec![],
                    vec![
                        first,
                        second,
                        third,
                        first_model,
                        second_model,
                        scalar_model,
                    ],
                ),
                tnode("Connections", vec![], connections_children),
            ],
        );
        let meshes = parse_fbx_meshes(&bytes, MeshImportOptions::identity()).unwrap();
        assert_eq!(meshes.len(), 3);
        assert_eq!(meshes[0].name, "First");
        assert_eq!(meshes[0].translation, [1.0, 2.0, 3.0]);
        assert_eq!(meshes[0].rotation_degrees, [10.0, 20.0, 30.0]);
        assert_eq!(meshes[0].scale, [2.0, 2.0, 2.0]);
        assert_eq!(meshes[1].name, "Second");
        assert_eq!(meshes[1].translation, [1.5, -2.25, 3.0]);
        assert_eq!(meshes[1].rotation_degrees, [0.0, 45.0, 90.0]);
        assert_eq!(meshes[1].scale, [0.5, 0.5, 0.5]);
        assert_eq!(meshes[2].name, "Third");
        assert_eq!(meshes[2].translation, [0.0, 0.0, 0.0]);
        assert_eq!(meshes[2].rotation_degrees, [0.0, 0.0, 0.0]);
        assert_eq!(meshes[2].scale, [1.0, 1.0, 1.0]);
    }

    #[test]
    fn scalar_model_transform_is_read_when_connected() {
        let geometry = geometry_node(1, b"G", &[0.0; 9], &[], vec![]);
        let model = tnode(
            "Model",
            vec![i64_prop(2), s("M"), s("Mesh")],
            vec![
                tnode(
                    "Lcl Translation",
                    vec![
                        TestProperty::F64(7.0),
                        TestProperty::F64(8.0),
                        TestProperty::F64(9.0),
                    ],
                    vec![],
                ),
                tnode(
                    "Lcl Rotation",
                    vec![
                        TestProperty::F32(1.0),
                        TestProperty::F32(2.0),
                        TestProperty::F32(3.0),
                    ],
                    vec![],
                ),
                tnode(
                    "Lcl Scaling",
                    vec![
                        TestProperty::F64(0.5),
                        TestProperty::F64(0.5),
                        TestProperty::F64(0.5),
                    ],
                    vec![],
                ),
            ],
        );
        let bytes = build_fbx(
            7400,
            &[
                tnode("Objects", vec![], vec![geometry, model]),
                connections_node(&[(1, 2)]),
            ],
        );
        let meshes = parse_fbx_meshes(&bytes, MeshImportOptions::identity()).unwrap();
        assert_eq!(meshes[0].translation, [7.0, 8.0, 9.0]);
        assert_eq!(meshes[0].rotation_degrees, [1.0, 2.0, 3.0]);
        assert_eq!(meshes[0].scale, [0.5, 0.5, 0.5]);
    }

    #[test]
    fn geometry_names_are_sanitized_and_truncated() {
        let long_name = vec![b'a'; 200];
        let names: Vec<Vec<u8>> = vec![
            b"Cube\x00\x01Geometry".to_vec(),
            b"Plain".to_vec(),
            b"\x00\x01Geometry".to_vec(),
            b"Bad\x07\tName".to_vec(),
            b"  Spaced  ".to_vec(),
            long_name,
            b"Dup".to_vec(),
            b"Dup".to_vec(),
        ];
        let geometries: Vec<TestNode> = names
            .iter()
            .enumerate()
            .map(|(index, name)| {
                geometry_node(
                    index as i64,
                    name,
                    &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    &[0, 1, -3],
                    vec![],
                )
            })
            .collect();
        let bytes = build_fbx(7400, &[tnode("Objects", vec![], geometries)]);
        let meshes = parse_fbx_meshes(&bytes, MeshImportOptions::identity()).unwrap();
        let actual: Vec<String> = meshes.iter().map(|entry| entry.name.clone()).collect();
        let expected = vec![
            "Cube".to_owned(),
            "Plain".to_owned(),
            "mesh_2".to_owned(),
            "BadName".to_owned(),
            "Spaced".to_owned(),
            "a".repeat(128),
            "Dup".to_owned(),
            "Dup".to_owned(),
        ];
        assert_eq!(actual, expected);

        let invalid_name = geometry_node(1, b"\xff\x01Geometry", &[0.0; 9], &[0, 1, -3], vec![]);
        assert!(matches!(
            parse_fbx_meshes(
                &single_geometry_fbx(invalid_name),
                MeshImportOptions::identity()
            ),
            Err(FbxError::InvalidFormat)
        ));
    }

    #[test]
    fn options_convert_axes_units_uv_flip_and_winding() {
        let normal_layer = layer_node(
            "LayerElementNormal",
            "ByPolygonVertex",
            "Direct",
            "Normal",
            &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            None,
        );
        let uv_layer = layer_node(
            "LayerElementUV",
            "ByPolygonVertex",
            "Direct",
            "UV",
            &[0.25, 0.75, 0.0, 0.0, 1.0, 1.0],
            None,
        );
        let geometry = geometry_node(
            1,
            b"Opt",
            &[1.0, 2.0, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            &[0, 1, -3],
            vec![normal_layer, uv_layer],
        );
        let bytes = single_geometry_fbx(geometry);

        let identity = parse_fbx_meshes(&bytes, MeshImportOptions::identity()).unwrap();
        let mesh = &identity[0].mesh;
        assert_close3(mesh.vertices[0].position, [1.0, 2.0, 3.0]);
        assert_close3(mesh.normals().unwrap()[0], [0.0, 0.0, 1.0]);
        assert_close2(mesh.vertices[0].uv, [0.25, 0.75]);
        assert_eq!(mesh.indices, vec![0, 1, 2]);

        let lh_z_up = parse_fbx_meshes(
            &bytes,
            MeshImportOptions {
                source: CoordinateSystem::LeftHandedZUp,
                unit_scale: 0.01,
                flip_v: true,
            },
        )
        .unwrap();
        let mesh = &lh_z_up[0].mesh;
        assert_close3(mesh.vertices[0].position, [0.01, 0.03, 0.02]);
        assert_close3(mesh.vertices[1].position, [0.0, 0.0, 0.01]);
        assert_close3(mesh.vertices[2].position, [0.0, 0.01, 0.0]);
        assert_close3(mesh.normals().unwrap()[0], [0.0, 1.0, 0.0]);
        assert_close2(mesh.vertices[0].uv, [0.25, 0.25]);
        assert_eq!(mesh.indices, vec![0, 2, 1]);

        let rh_z_up = parse_fbx_meshes(
            &bytes,
            MeshImportOptions {
                source: CoordinateSystem::RightHandedZUp,
                unit_scale: 2.0,
                flip_v: false,
            },
        )
        .unwrap();
        let mesh = &rh_z_up[0].mesh;
        assert_close3(mesh.vertices[0].position, [2.0, 6.0, -4.0]);
        assert_close3(mesh.normals().unwrap()[0], [0.0, 1.0, 0.0]);
        assert_eq!(mesh.indices, vec![0, 1, 2]);

        let lh_y_up = parse_fbx_meshes(
            &bytes,
            MeshImportOptions {
                source: CoordinateSystem::LeftHandedYUp,
                unit_scale: 1.0,
                flip_v: false,
            },
        )
        .unwrap();
        let mesh = &lh_y_up[0].mesh;
        assert_close3(mesh.vertices[0].position, [1.0, 2.0, -3.0]);
        assert_close3(mesh.normals().unwrap()[0], [0.0, 0.0, -1.0]);
        assert_eq!(mesh.indices, vec![0, 2, 1]);

        let bad_options = MeshImportOptions {
            unit_scale: f32::NAN,
            ..MeshImportOptions::identity()
        };
        assert!(matches!(
            parse_fbx_meshes(&bytes, bad_options),
            Err(FbxError::Asset(AssetError::MeshImport(
                MeshImportError::InvalidUnitScale(_)
            )))
        ));
    }

    #[test]
    fn invalid_geometry_indices_are_rejected() {
        let invalid = [
            tri_geometry_with_polygons(&[0, 3, -3]),
            tri_geometry_with_polygons(&[0, 1, -4]),
            tri_geometry_with_polygons(&[0, 1, 2]),
            tri_geometry_with_polygons(&[0, -2]),
            tri_geometry_with_polygons(&[0, 0, -3]),
            tri_geometry_with_polygons(&[i32::MIN]),
        ];
        for geometry in invalid {
            assert_error(
                parse_fbx_meshes(
                    &single_geometry_fbx(geometry),
                    MeshImportOptions::identity(),
                ),
                &FbxError::InvalidGeometry,
            );
        }
        let bad_vertices = geometry_node(1, b"G", &[0.0, 0.0], &[0, 1, -3], vec![]);
        assert_error(
            parse_fbx_meshes(
                &single_geometry_fbx(bad_vertices),
                MeshImportOptions::identity(),
            ),
            &FbxError::InvalidGeometry,
        );
        let no_polygons = tnode(
            "Geometry",
            vec![i64_prop(1), s("G"), s("Mesh")],
            vec![tnode("Vertices", vec![f64_arr(&[0.0; 9], false)], vec![])],
        );
        assert_error(
            parse_fbx_meshes(
                &single_geometry_fbx(no_polygons),
                MeshImportOptions::identity(),
            ),
            &FbxError::InvalidGeometry,
        );
    }

    #[test]
    fn non_finite_geometry_numbers_are_rejected() {
        let bad_values = [
            [f64::NAN, 0.0, 0.0],
            [f64::INFINITY, 0.0, 0.0],
            [1e300, 0.0, 0.0],
        ];
        for vertices in bad_values {
            let geometry = geometry_node(1, b"G", &vertices, &[0], vec![]);
            assert_error(
                parse_fbx_meshes(
                    &single_geometry_fbx(geometry),
                    MeshImportOptions::identity(),
                ),
                &FbxError::NonFinite,
            );
        }
    }

    #[test]
    fn missing_geometry_is_rejected() {
        let empty_file = build_fbx(7400, &[]);
        assert_error(
            parse_fbx_meshes(&empty_file, MeshImportOptions::identity()),
            &FbxError::MissingGeometry,
        );
        let empty_objects = build_fbx(7400, &[tnode("Objects", vec![], vec![])]);
        assert_error(
            parse_fbx_meshes(&empty_objects, MeshImportOptions::identity()),
            &FbxError::MissingGeometry,
        );
        let skeleton = tnode(
            "Geometry",
            vec![i64_prop(1), s("Bone"), s("Skeleton")],
            vec![],
        );
        assert_error(
            parse_fbx_meshes(
                &single_geometry_fbx(skeleton),
                MeshImportOptions::identity(),
            ),
            &FbxError::MissingGeometry,
        );
        let missing_vertices = tnode(
            "Geometry",
            vec![i64_prop(1), s("G"), s("Mesh")],
            vec![tnode(
                "PolygonVertexIndex",
                vec![i32_arr(&[0, 1, -3], false)],
                vec![],
            )],
        );
        assert_error(
            parse_fbx_meshes(
                &single_geometry_fbx(missing_vertices),
                MeshImportOptions::identity(),
            ),
            &FbxError::InvalidGeometry,
        );
    }

    #[test]
    fn empty_polygon_list_yields_empty_mesh() {
        let geometry = geometry_node(1, b"Empty", &[0.0; 9], &[], vec![]);
        let meshes = parse_fbx_meshes(
            &single_geometry_fbx(geometry),
            MeshImportOptions::identity(),
        )
        .unwrap();
        assert_eq!(meshes.len(), 1);
        assert!(meshes[0].mesh.vertices.is_empty());
        assert!(meshes[0].mesh.indices.is_empty());
        assert!(!meshes[0].mesh.has_normals());
    }

    #[test]
    fn invalid_normal_layers_are_rejected() {
        let cases = [
            layer_node(
                "LayerElementNormal",
                "ByPolygonVertex",
                "Direct",
                "Normal",
                &[0.0, 0.0],
                None,
            ),
            layer_node(
                "LayerElementNormal",
                "ByPolygonVertex",
                "Direct",
                "Normal",
                &[0.0, 0.0, 1.0],
                None,
            ),
            layer_node(
                "LayerElementNormal",
                "ByPolygon",
                "Direct",
                "Normal",
                &[0.0, 0.0, 1.0],
                None,
            ),
            layer_node(
                "LayerElementNormal",
                "ByPolygonVertex",
                "Bad",
                "Normal",
                &[0.0, 0.0, 1.0],
                None,
            ),
            layer_node(
                "LayerElementNormal",
                "ByPolygonVertex",
                "IndexToDirect",
                "Normal",
                &[0.0, 0.0, 1.0],
                None,
            ),
            layer_node(
                "LayerElementNormal",
                "ByPolygonVertex",
                "IndexToDirect",
                "Normal",
                &[0.0, 0.0, 1.0],
                Some(("NormalsIndex", &[0, 1, 0])),
            ),
            layer_node(
                "LayerElementNormal",
                "ByPolygonVertex",
                "IndexToDirect",
                "Normal",
                &[0.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                Some(("NormalsIndex", &[-1, 0, 0])),
            ),
            layer_node(
                "LayerElementNormal",
                "ByPolygonVertex",
                "IndexToDirect",
                "Normal",
                &[0.0, 0.0, 1.0],
                Some(("NormalsIndex", &[0, 0])),
            ),
        ];
        for layer in cases {
            assert_layer_error(layer, &FbxError::InvalidGeometry);
        }
        assert_layer_error(
            layer_node(
                "LayerElementNormal",
                "ByPolygonVertex",
                "Direct",
                "Normal",
                &[f64::NAN, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                None,
            ),
            &FbxError::NonFinite,
        );
    }

    #[test]
    fn invalid_uv_layers_are_rejected() {
        let cases = [
            layer_node(
                "LayerElementUV",
                "ByPolygonVertex",
                "Direct",
                "UV",
                &[0.0, 0.0, 1.0],
                None,
            ),
            layer_node(
                "LayerElementUV",
                "ByPolygonVertex",
                "Direct",
                "UV",
                &[0.0, 0.0, 1.0, 1.0],
                None,
            ),
            layer_node(
                "LayerElementUV",
                "ByPolygon",
                "Direct",
                "UV",
                &[0.0, 0.0],
                None,
            ),
            layer_node(
                "LayerElementUV",
                "ByPolygonVertex",
                "IndexToDirect",
                "UV",
                &[0.0, 0.0],
                None,
            ),
            layer_node(
                "LayerElementUV",
                "ByPolygonVertex",
                "IndexToDirect",
                "UV",
                &[0.0, 0.0, 1.0, 1.0],
                Some(("UVIndex", &[0, 2, 0])),
            ),
            layer_node(
                "LayerElementUV",
                "ByPolygonVertex",
                "IndexToDirect",
                "UV",
                &[0.0, 0.0, 1.0, 1.0],
                Some(("UVIndex", &[0, 1])),
            ),
        ];
        for layer in cases {
            assert_layer_error(layer, &FbxError::InvalidGeometry);
        }
        assert_layer_error(
            layer_node(
                "LayerElementUV",
                "ByPolygonVertex",
                "Direct",
                "UV",
                &[0.0, f64::INFINITY, 1.0, 1.0, 0.0, 1.0],
                None,
            ),
            &FbxError::NonFinite,
        );
    }

    #[test]
    fn model_transform_errors_are_typed() {
        let translation = tnode("Lcl Translation", vec![f64_arr(&[1.0, 2.0], false)], vec![]);
        let model = tnode(
            "Model",
            vec![i64_prop(2), s("M"), s("Mesh")],
            vec![translation],
        );
        let bytes = build_fbx(
            7400,
            &[
                tnode(
                    "Objects",
                    vec![],
                    vec![geometry_node(1, b"G", &[0.0; 9], &[], vec![]), model],
                ),
                connections_node(&[(1, 2)]),
            ],
        );
        assert_error(
            parse_fbx_meshes(&bytes, MeshImportOptions::identity()),
            &FbxError::InvalidFormat,
        );

        let non_finite = tnode(
            "Model",
            vec![i64_prop(2), s("M"), s("Mesh")],
            vec![tnode(
                "Lcl Translation",
                vec![f64_arr(&[f64::NAN, 0.0, 0.0], false)],
                vec![],
            )],
        );
        let bytes = build_fbx(
            7400,
            &[
                tnode(
                    "Objects",
                    vec![],
                    vec![geometry_node(1, b"G", &[0.0; 9], &[], vec![]), non_finite],
                ),
                connections_node(&[(1, 2)]),
            ],
        );
        assert_error(
            parse_fbx_meshes(&bytes, MeshImportOptions::identity()),
            &FbxError::NonFinite,
        );
    }

    #[test]
    fn properties70_and_connection_errors_are_typed() {
        let bad_p = tnode(
            "P",
            vec![
                s("Lcl Translation"),
                s("Lcl Translation"),
                s(""),
                s("A"),
                TestProperty::F64(1.0),
                TestProperty::F64(2.0),
            ],
            vec![],
        );
        let model_p = tnode(
            "Model",
            vec![i64_prop(2), s("M"), s("Mesh")],
            vec![tnode("Properties70", vec![], vec![bad_p])],
        );
        let bytes = build_fbx(
            7400,
            &[tnode(
                "Objects",
                vec![],
                vec![geometry_node(1, b"G", &[0.0; 9], &[], vec![]), model_p],
            )],
        );
        assert_error(
            parse_fbx_meshes(&bytes, MeshImportOptions::identity()),
            &FbxError::InvalidFormat,
        );

        let geometry = geometry_node(1, b"G", &[0.0; 9], &[], vec![]);
        let bad_connection = tnode("C", vec![s("OO"), i64_prop(1)], vec![]);
        let bytes = build_fbx(
            7400,
            &[
                tnode("Objects", vec![], vec![geometry.clone()]),
                tnode("Connections", vec![], vec![bad_connection]),
            ],
        );
        assert_error(
            parse_fbx_meshes(&bytes, MeshImportOptions::identity()),
            &FbxError::InvalidFormat,
        );

        let bad_kind = tnode("C", vec![i64_prop(1), i64_prop(2), i64_prop(3)], vec![]);
        let bytes = build_fbx(
            7400,
            &[
                tnode("Objects", vec![], vec![geometry]),
                tnode("Connections", vec![], vec![bad_kind]),
            ],
        );
        assert_error(
            parse_fbx_meshes(&bytes, MeshImportOptions::identity()),
            &FbxError::InvalidFormat,
        );
    }

    #[test]
    fn too_many_meshes_is_rejected() {
        let geometries: Vec<TestNode> = (0..=MAX_FBX_MESHES)
            .map(|index| {
                tnode(
                    "Geometry",
                    vec![i64_prop(index as i64), s("G"), s("Mesh")],
                    vec![],
                )
            })
            .collect();
        let bytes = build_fbx(7400, &[tnode("Objects", vec![], geometries)]);
        assert!(matches!(
            parse_fbx_meshes(&bytes, MeshImportOptions::identity()),
            Err(FbxError::TooManyMeshes)
        ));
    }

    #[test]
    fn header_and_truncation_errors() {
        assert!(matches!(
            parse_fbx_meshes(&[], MeshImportOptions::identity()),
            Err(FbxError::InvalidMagic)
        ));
        assert!(matches!(
            parse_fbx_meshes(&[0_u8; 32], MeshImportOptions::identity()),
            Err(FbxError::InvalidMagic)
        ));
        assert!(matches!(
            parse_fbx_meshes(&FBX_BINARY_MAGIC[..10], MeshImportOptions::identity()),
            Err(FbxError::Truncated)
        ));
        assert!(matches!(
            parse_fbx_meshes(FBX_BINARY_MAGIC, MeshImportOptions::identity()),
            Err(FbxError::Truncated)
        ));
        let mut few_version = FBX_BINARY_MAGIC.to_vec();
        few_version.extend_from_slice(&[0xec, 0x1c]);
        assert!(matches!(
            parse_fbx_meshes(&few_version, MeshImportOptions::identity()),
            Err(FbxError::Truncated)
        ));
        for version in [7000_u32, 7099, 8000, u32::MAX] {
            let mut bytes = FBX_BINARY_MAGIC.to_vec();
            bytes.extend_from_slice(&version.to_le_bytes());
            match parse_fbx_meshes(&bytes, MeshImportOptions::identity()) {
                Err(FbxError::UnsupportedVersion(actual)) => assert_eq!(actual, version),
                other => panic!("unexpected result {other:?}"),
            }
        }

        let valid = single_geometry_fbx(triangle_geometry(vec![]));
        let mut truncated = valid.clone();
        truncated.truncate(valid.len() - 3);
        assert!(matches!(
            parse_fbx_meshes(&truncated, MeshImportOptions::identity()),
            Err(FbxError::Truncated)
        ));
        let mut truncated_mid = valid.clone();
        truncated_mid.truncate(valid.len() / 2);
        assert!(matches!(
            parse_fbx_meshes(&truncated_mid, MeshImportOptions::identity()),
            Err(FbxError::Truncated)
        ));

        let node_cut = valid[..FBX_BINARY_MAGIC.len() + 4 + 5].to_vec();
        assert!(matches!(
            parse_fbx_meshes(&node_cut, MeshImportOptions::identity()),
            Err(FbxError::Truncated)
        ));
    }

    #[test]
    fn node_boundary_and_name_errors() {
        let valid = single_geometry_fbx(triangle_geometry(vec![]));
        let root_start = 27_usize;

        let mut end_past_file = valid.clone();
        end_past_file[root_start..root_start + 4]
            .copy_from_slice(&((valid.len() + 50) as u32).to_le_bytes());
        assert!(matches!(
            parse_fbx_meshes(&end_past_file, MeshImportOptions::identity()),
            Err(FbxError::Truncated)
        ));

        let mut end_backwards = valid.clone();
        end_backwards[root_start..root_start + 4]
            .copy_from_slice(&(root_start as u32).to_le_bytes());
        assert!(matches!(
            parse_fbx_meshes(&end_backwards, MeshImportOptions::identity()),
            Err(FbxError::InvalidFormat)
        ));

        let mut zero_name = valid.clone();
        zero_name[root_start + 12] = 0;
        assert!(matches!(
            parse_fbx_meshes(&zero_name, MeshImportOptions::identity()),
            Err(FbxError::InvalidFormat)
        ));

        let mut huge_name = valid.clone();
        huge_name[root_start + 12] = 255;
        assert!(matches!(
            parse_fbx_meshes(&huge_name, MeshImportOptions::identity()),
            Err(FbxError::LimitExceeded)
        ));

        let tiny = build_fbx(7400, &[tnode("A", vec![], vec![])]);
        let mut long_name = tiny.clone();
        long_name[27 + 12] = 20;
        assert!(matches!(
            parse_fbx_meshes(&long_name, MeshImportOptions::identity()),
            Err(FbxError::InvalidFormat)
        ));

        let mut bad_utf8 = tiny.clone();
        bad_utf8[27 + 13] = 0xff;
        assert!(matches!(
            parse_fbx_meshes(&bad_utf8, MeshImportOptions::identity()),
            Err(FbxError::InvalidFormat)
        ));

        let mut control_name = tiny;
        control_name[27 + 13] = 0x01;
        assert!(matches!(
            parse_fbx_meshes(&control_name, MeshImportOptions::identity()),
            Err(FbxError::InvalidFormat)
        ));

        let nested = build_fbx(
            7400,
            &[tnode("A", vec![], vec![tnode("B", vec![], vec![])])],
        );
        let mut padded = nested.clone();
        padded.extend(std::iter::repeat(0_u8).take(100));
        let root_end = u32::from_le_bytes([nested[27], nested[28], nested[29], nested[30]]);
        let child_start = 27 + 13 + 1;
        let mut child_past_parent = padded;
        child_past_parent[child_start..child_start + 4]
            .copy_from_slice(&(root_end + 10).to_le_bytes());
        assert!(matches!(
            parse_fbx_meshes(&child_past_parent, MeshImportOptions::identity()),
            Err(FbxError::InvalidFormat)
        ));
    }

    #[test]
    fn property_protocol_errors_are_typed() {
        let prop_file = build_fbx(7400, &[tnode("P", vec![TestProperty::I32(5)], vec![])]);
        assert_eq!(
            u32::from_le_bytes([
                prop_file[27 + 8],
                prop_file[27 + 9],
                prop_file[27 + 10],
                prop_file[27 + 11]
            ]),
            5
        );

        let mut bad_props_len = prop_file.clone();
        bad_props_len[27 + 8..27 + 12].copy_from_slice(&4_u32.to_le_bytes());
        assert_error(
            parse_fbx_meshes(&bad_props_len, MeshImportOptions::identity()),
            &FbxError::InvalidFormat,
        );

        let mut extra_prop_count = prop_file.clone();
        extra_prop_count[27 + 4..27 + 8].copy_from_slice(&2_u32.to_le_bytes());
        assert_error(
            parse_fbx_meshes(&extra_prop_count, MeshImportOptions::identity()),
            &FbxError::InvalidFormat,
        );

        let mut huge_prop_count = prop_file;
        huge_prop_count[27 + 4..27 + 8]
            .copy_from_slice(&((MAX_FBX_PROPERTIES_PER_NODE as u32) + 1).to_le_bytes());
        assert_error(
            parse_fbx_meshes(&huge_prop_count, MeshImportOptions::identity()),
            &FbxError::LimitExceeded,
        );
    }

    #[test]
    fn array_decoding_errors_are_typed() {
        let cases: Vec<(TestProperty, FbxError)> = vec![
            (
                TestProperty::Malformed {
                    type_byte: b'Z',
                    payload: vec![],
                },
                FbxError::UnsupportedProperty(b'Z'),
            ),
            (
                TestProperty::Malformed {
                    type_byte: b'C',
                    payload: vec![2],
                },
                FbxError::InvalidFormat,
            ),
            (
                TestProperty::CustomArray {
                    kind: b'd',
                    array_len: 1,
                    encoding: 2,
                    data: vec![0; 8],
                },
                FbxError::UnsupportedEncoding(2),
            ),
            (
                TestProperty::CustomArray {
                    kind: b'd',
                    array_len: 1,
                    encoding: 1,
                    data: vec![1, 2, 3, 4, 5, 6],
                },
                FbxError::Decompression,
            ),
            (
                TestProperty::CustomArray {
                    kind: b'd',
                    array_len: 3,
                    encoding: 1,
                    data: zlib_store(&[0_u8; 16]),
                },
                FbxError::Decompression,
            ),
            (
                TestProperty::CustomArray {
                    kind: b'd',
                    array_len: 1,
                    encoding: 0,
                    data: vec![0; 4],
                },
                FbxError::InvalidFormat,
            ),
            (
                TestProperty::CustomArray {
                    kind: b'b',
                    array_len: 2,
                    encoding: 0,
                    data: vec![0, 2],
                },
                FbxError::InvalidFormat,
            ),
        ];
        for (property, expected) in cases {
            let bytes = build_fbx(7400, &[tnode("P", vec![property], vec![])]);
            assert_error(
                parse_fbx_meshes(&bytes, MeshImportOptions::identity()),
                &expected,
            );
        }
    }

    #[test]
    fn array_and_blob_limits_are_enforced() {
        let too_long_array = TestProperty::CustomArray {
            kind: b'd',
            array_len: u32::MAX,
            encoding: 0,
            data: vec![],
        };
        let bytes = build_fbx(7400, &[tnode("P", vec![too_long_array], vec![])]);
        assert_error(
            parse_fbx_meshes(&bytes, MeshImportOptions::identity()),
            &FbxError::LimitExceeded,
        );
        let too_long_string = TestProperty::Malformed {
            type_byte: b'S',
            payload: ((MAX_FBX_ARRAY_BYTES as u32) + 1).to_le_bytes().to_vec(),
        };
        let bytes = build_fbx(7400, &[tnode("P", vec![too_long_string], vec![])]);
        assert_error(
            parse_fbx_meshes(&bytes, MeshImportOptions::identity()),
            &FbxError::LimitExceeded,
        );
    }

    #[test]
    fn depth_and_node_limits_are_enforced() {
        let mut nested = tnode("Leaf", vec![], vec![]);
        for _ in 0..MAX_FBX_DEPTH {
            nested = tnode("X", vec![], vec![nested]);
        }
        let bytes = build_fbx(7400, &[nested]);
        assert!(matches!(
            parse_fbx_meshes(&bytes, MeshImportOptions::identity()),
            Err(FbxError::LimitExceeded)
        ));

        let children: Vec<TestNode> = (0..MAX_FBX_NODES)
            .map(|_| tnode("X", vec![], vec![]))
            .collect();
        let bytes = build_fbx(7400, &[tnode("Objects", vec![], children)]);
        assert!(matches!(
            parse_fbx_meshes(&bytes, MeshImportOptions::identity()),
            Err(FbxError::LimitExceeded)
        ));
    }

    #[test]
    fn zip_bomb_and_oversized_array_are_rejected_without_allocating() {
        let bomb_raw = vec![0_u8; 65_535];
        let compressed = zlib_store(&bomb_raw);
        let bomb = TestProperty::CustomArray {
            kind: b'b',
            array_len: 16,
            encoding: 1,
            data: compressed,
        };
        let bytes = build_fbx(7400, &[tnode("P", vec![bomb], vec![])]);
        assert!(matches!(
            parse_fbx_meshes(&bytes, MeshImportOptions::identity()),
            Err(FbxError::Decompression)
        ));

        let oversized = TestProperty::CustomArray {
            kind: b'd',
            array_len: (MAX_FBX_ARRAY_BYTES / 8 + 1) as u32,
            encoding: 1,
            data: zlib_store(&[0_u8; 8]),
        };
        let bytes = build_fbx(7400, &[tnode("P", vec![oversized], vec![])]);
        assert!(matches!(
            parse_fbx_meshes(&bytes, MeshImportOptions::identity()),
            Err(FbxError::LimitExceeded)
        ));
    }

    #[test]
    fn deterministic_mutations_and_truncations_never_panic() {
        let normal_layer = layer_node(
            "LayerElementNormal",
            "ByPolygonVertex",
            "Direct",
            "Normal",
            &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            None,
        );
        let uv_layer = layer_node(
            "LayerElementUV",
            "ByPolygonVertex",
            "Direct",
            "UV",
            &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            None,
        );
        let geometry = triangle_geometry(vec![normal_layer, uv_layer]);
        let model = model_node(
            1,
            "M",
            Some([1.0, 2.0, 3.0]),
            Some([4.0, 5.0, 6.0]),
            Some([1.0, 1.0, 1.0]),
        );
        let roots = [
            tnode("Objects", vec![], vec![geometry, model]),
            connections_node(&[(100, 1)]),
        ];
        let valid = build_fbx(7400, &roots);
        assert!(parse_fbx_meshes(&valid, MeshImportOptions::identity()).is_ok());
        for length in 0..valid.len() {
            assert!(
                parse_fbx_meshes(&valid[..length], MeshImportOptions::identity()).is_err(),
                "truncation at {length} should fail"
            );
        }
        let mut seed = 0x1234_5678_u32;
        for _ in 0..256 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let index = (seed as usize) % valid.len();
            let mut mutated = valid.clone();
            mutated[index] ^= (seed >> 16) as u8;
            let _ = parse_fbx_meshes(&mutated, MeshImportOptions::identity());
        }
    }

    #[test]
    fn errors_display_source_and_asset_conversion() {
        let variants: Vec<(FbxError, &str)> = vec![
            (FbxError::InvalidMagic, "magic"),
            (FbxError::UnsupportedVersion(8000), "8000"),
            (FbxError::Truncated, "truncated"),
            (FbxError::InvalidFormat, "structure"),
            (FbxError::UnsupportedProperty(b'Z'), "0x5a"),
            (FbxError::UnsupportedEncoding(3), "encoding"),
            (FbxError::Decompression, "decompress"),
            (FbxError::LimitExceeded, "limits"),
            (FbxError::InvalidGeometry, "geometry"),
            (FbxError::MissingGeometry, "no mesh"),
            (FbxError::TooManyMeshes, "mesh geometries"),
            (FbxError::NonFinite, "non-finite"),
            (FbxError::AllocationFailed, "allocation"),
        ];
        for (error, needle) in variants {
            let text = error.to_string();
            assert!(text.contains(needle), "message {text:?} lacks {needle:?}");
            assert!(std::error::Error::source(&error).is_none());
        }
        let asset_error = FbxError::Asset(AssetError::MeshImport(
            MeshImportError::InvalidUnitScale(0.0),
        ));
        assert!(asset_error.to_string().contains("asset"));
        assert!(std::error::Error::source(&asset_error).is_some());
        let converted: FbxError = AssetError::InvalidFormat.into();
        assert!(matches!(
            converted,
            FbxError::Asset(AssetError::InvalidFormat)
        ));
    }

    #[test]
    fn parsing_is_deterministic_and_meshes_are_plain_assets() {
        let bytes = single_geometry_fbx(triangle_geometry(vec![]));
        let first = parse_fbx_meshes(&bytes, MeshImportOptions::identity()).unwrap();
        let second = parse_fbx_meshes(&bytes, MeshImportOptions::identity()).unwrap();
        assert_eq!(first, second);
        let mesh: &MeshAsset = &first[0].mesh;
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.indices, vec![0, 1, 2]);
        assert!(!mesh.has_normals());
    }

    fn material_fixture_blob_a() -> Vec<u8> {
        let mut blob = b"\x89PNG\r\n\x1a\n".to_vec();
        blob.extend((0..300_u16).map(|value| (value % 251) as u8));
        blob
    }

    fn material_fixture_blob_b() -> Vec<u8> {
        let mut blob = b"\x89PNG\r\n\x1a\nSECOND".to_vec();
        blob.extend((0..97_u16).map(|value| (value.wrapping_mul(7)) as u8));
        blob
    }

    fn material_fixture_textures() -> Vec<TestNode> {
        vec![
            texture_node(
                20,
                b"albedo\x00\x01Texture",
                vec![
                    tnode("FileName", vec![s("textures/albedo.png")], vec![]),
                    tnode("RelativeFilename", vec![s("ignored.png")], vec![]),
                ],
            ),
            texture_node(
                21,
                b"normal\x00\x01Texture",
                vec![tnode(
                    "Properties70",
                    vec![],
                    vec![p_string_record("FileName", "textures/normal.png")],
                )],
            ),
            texture_node(
                22,
                b"relative\x00\x01Texture",
                vec![tnode(
                    "Properties70",
                    vec![],
                    vec![p_string_record("RelativeFilename", "textures/relative.png")],
                )],
            ),
            texture_node(23, b"empty_video\x00\x01Texture", vec![]),
        ]
    }

    fn material_fixture_videos() -> Vec<TestNode> {
        vec![
            video_node(
                30,
                b"albedo.png\x00\x01Video",
                vec![content_node(material_fixture_blob_a())],
            ),
            video_node(
                31,
                b"normal.png\x00\x01Video",
                vec![
                    tnode(
                        "Properties70",
                        vec![],
                        vec![p_string_record("Path", "textures/video-normal.png")],
                    ),
                    content_node(material_fixture_blob_b()),
                ],
            ),
            video_node(
                32,
                b"empty.png\x00\x01Video",
                vec![tnode("Filename", vec![s("textures/fallback.png")], vec![])],
            ),
            video_node(
                33,
                b"second.png\x00\x01Video",
                vec![content_node(b"NOT-FIRST".to_vec())],
            ),
        ]
    }

    fn material_fixture_roots() -> Vec<TestNode> {
        let mut objects = vec![material_node(
            10,
            b"Main\x00\x01Material",
            Some([0.25, 0.5, 0.75]),
        )];
        objects.extend(material_fixture_textures());
        objects.extend(material_fixture_videos());
        objects.push(video_node(
            40,
            b"orphan.png\x00\x01Video",
            vec![content_node(vec![1, 2, 3, 4])],
        ));
        objects.push(video_node(41, b"unknown.png\x00\x01Video", vec![]));
        objects.push(triangle_geometry(vec![]));
        let connections = vec![
            op_connection(20, 10, "DiffuseColor"),
            op_connection(21, 10, "NormalMap"),
            op_connection(22, 10, "ShininessExponent"),
            op_connection(23, 10, "ReflectionFactor"),
            op_connection(20, 10, "DiffuseColor"),
            op_connection(999, 10, "Unknown"),
            op_connection(20, 999, "Unknown"),
            oo_connection(30, 20),
            oo_connection(30, 20),
            oo_connection(33, 20),
            oo_connection(31, 21),
            oo_connection(32, 23),
            oo_connection(40, 999),
            oo_connection(999, 22),
        ];
        vec![
            tnode("Objects", vec![], objects),
            tnode("Connections", vec![], connections),
        ]
    }

    #[test]
    fn materials_textures_videos_and_blob_refs_parse_7400_7500() {
        let blob_a = material_fixture_blob_a();
        let blob_b = material_fixture_blob_b();
        let roots = material_fixture_roots();
        for version in [7400_u32, 7500] {
            let bytes = build_fbx(version, &roots);
            let materials = parse_fbx_materials(&bytes).expect("parse materials");
            assert_eq!(materials.len(), 1, "version {version}");
            let material = &materials[0];
            assert_eq!(material.name, "Main");
            assert_close3(
                material.diffuse_color.expect("diffuse color"),
                [0.25, 0.5, 0.75],
            );
            assert_eq!(material.textures.len(), 4);

            let names: Vec<&str> = material
                .textures
                .iter()
                .map(|texture| texture.texture_name.as_str())
                .collect();
            assert_eq!(names, vec!["albedo", "normal", "relative", "empty_video"]);
            let properties: Vec<Option<&str>> = material
                .textures
                .iter()
                .map(|texture| texture.connection_property.as_deref())
                .collect();
            assert_eq!(
                properties,
                vec![
                    Some("DiffuseColor"),
                    Some("NormalMap"),
                    Some("ShininessExponent"),
                    Some("ReflectionFactor"),
                ]
            );

            let albedo = &material.textures[0];
            assert_eq!(albedo.file_name.as_deref(), Some("textures/albedo.png"));
            assert_eq!(albedo.video_name.as_deref(), Some("albedo.png"));
            let albedo_blob = albedo.blob.expect("albedo blob ref");
            assert_eq!(albedo_blob.length, blob_a.len());
            assert!(albedo_blob.offset > 0);
            assert!(albedo_blob.length <= bytes.len() - albedo_blob.offset);
            let albedo_slice = blob_bytes(&bytes, albedo_blob).expect("albedo slice");
            assert_eq!(albedo_slice, blob_a.as_slice());
            assert!(std::ptr::eq(
                albedo_slice.as_ptr(),
                bytes[albedo_blob.offset..].as_ptr()
            ));

            let normal = &material.textures[1];
            assert_eq!(normal.file_name.as_deref(), Some("textures/normal.png"));
            assert_eq!(normal.video_name.as_deref(), Some("normal.png"));
            let normal_blob = normal.blob.expect("normal blob ref");
            assert_eq!(normal_blob.length, blob_b.len());
            let normal_slice = blob_bytes(&bytes, normal_blob).expect("normal slice");
            assert_eq!(normal_slice, blob_b.as_slice());

            let relative = &material.textures[2];
            assert_eq!(relative.file_name.as_deref(), Some("textures/relative.png"));
            assert_eq!(relative.video_name, None);
            assert_eq!(relative.blob, None);

            let empty_video = &material.textures[3];
            assert_eq!(
                empty_video.file_name.as_deref(),
                Some("textures/fallback.png")
            );
            assert_eq!(empty_video.video_name.as_deref(), Some("empty.png"));
            assert_eq!(empty_video.blob, None);

            assert_eq!(
                materials,
                parse_fbx_materials(&bytes).expect("repeat parse")
            );
            let meshes =
                parse_fbx_meshes(&bytes, MeshImportOptions::identity()).expect("mesh parse");
            assert_eq!(meshes.len(), 1);
            assert_eq!(meshes[0].name, "Tri");
        }
    }

    #[test]
    fn multiple_materials_names_and_property70_variants() {
        let f32_diffuse = tnode(
            "P",
            vec![
                s("DiffuseColor"),
                s("Color"),
                s(""),
                s("A"),
                TestProperty::F32(0.25),
                TestProperty::F32(0.5),
                TestProperty::F32(0.75),
            ],
            vec![],
        );
        let material_main = tnode(
            "Material",
            vec![i64_prop(10), s_bytes(b"Main\x00\x01Material"), s("")],
            vec![tnode("Properties70", vec![], vec![f32_diffuse])],
        );
        let material_empty = material_node(11, b"  \x07\x01 \x00\x01Material", None);
        let long_name = vec![b'L'; 200];
        let material_long = material_node(12, &long_name, Some([0.5, 0.5, 0.5]));
        let material_invalid = material_node(13, b"\xff\xfe\x00\x01Material", None);
        let texture_property70 = texture_node(
            100,
            b"Albedo\x00\x01Texture",
            vec![tnode(
                "Properties70",
                vec![],
                vec![p_string_record("FileName", "tex/albedo.png")],
            )],
        );
        let texture_fallback = texture_node(101, b"\x00\x01Texture", vec![]);
        let texture_controls = texture_node(103, b"Bad\x07\tName\x00\x01Texture", vec![]);
        let connections = vec![
            op_connection(100, 10, "DiffuseColor"),
            op_connection(101, 10, "NormalMap"),
            op_connection(103, 10, "ShininessExponent"),
        ];
        let bytes = build_fbx(
            7400,
            &[
                tnode(
                    "Objects",
                    vec![],
                    vec![
                        material_main,
                        material_empty,
                        material_long,
                        material_invalid,
                        texture_property70,
                        texture_fallback,
                        texture_controls,
                    ],
                ),
                tnode("Connections", vec![], connections),
            ],
        );
        let materials = parse_fbx_materials(&bytes).unwrap();
        assert_eq!(materials.len(), 4);
        assert_eq!(materials[0].name, "Main");
        assert_close3(
            materials[0].diffuse_color.expect("f32 diffuse"),
            [0.25, 0.5, 0.75],
        );
        let names: Vec<&str> = materials[0]
            .textures
            .iter()
            .map(|texture| texture.texture_name.as_str())
            .collect();
        assert_eq!(names, vec!["Albedo", "texture_1", "BadName"]);
        assert_eq!(
            materials[0].textures[0].file_name.as_deref(),
            Some("tex/albedo.png")
        );
        assert_eq!(materials[0].textures[1].file_name, None);
        assert_eq!(materials[1].name, "material_1");
        assert_eq!(materials[1].diffuse_color, None);
        assert!(materials[1].textures.is_empty());
        assert_eq!(materials[2].name, "L".repeat(MAX_FBX_NAME_CHARS));
        assert_eq!(materials[3].name, "\u{FFFD}\u{FFFD}");

        let no_connections = build_fbx(
            7400,
            &[tnode(
                "Objects",
                vec![],
                vec![material_node(
                    1,
                    b"Solo\x00\x01Material",
                    Some([0.5, 0.6, 0.7]),
                )],
            )],
        );
        let solo = parse_fbx_materials(&no_connections).unwrap();
        assert_eq!(solo.len(), 1);
        assert_eq!(solo[0].name, "Solo");
        assert!(solo[0].textures.is_empty());
        assert_close3(
            solo[0].diffuse_color.expect("solo diffuse"),
            [0.5, 0.6, 0.7],
        );
    }

    #[test]
    fn material_op_without_property_and_video_property70_fallback() {
        let material = material_node(10, b"Fallback\x00\x01Material", None);
        let texture = texture_node(20, b"texture\x00\x01Texture", vec![]);
        let video = video_node(
            30,
            b"video.png\x00\x01Video",
            vec![
                tnode(
                    "Properties70",
                    vec![],
                    vec![p_string_record("FileName", "textures/from-video-props.png")],
                ),
                content_node(Vec::new()),
            ],
        );
        let op_without_property = tnode("C", vec![s("OP"), i64_prop(20), i64_prop(10)], vec![]);
        let op_empty_property = tnode(
            "C",
            vec![s("OP"), i64_prop(20), i64_prop(10), s("\x00ignored")],
            vec![],
        );
        let bytes = build_fbx(
            7400,
            &[
                tnode("Objects", vec![], vec![material, texture, video]),
                tnode(
                    "Connections",
                    vec![],
                    vec![
                        op_without_property,
                        op_empty_property,
                        oo_connection(30, 20),
                    ],
                ),
            ],
        );
        let materials = parse_fbx_materials(&bytes).unwrap();
        assert_eq!(materials.len(), 1);
        assert_eq!(materials[0].textures.len(), 1);
        let texture = &materials[0].textures[0];
        assert_eq!(texture.connection_property, None);
        assert_eq!(
            texture.file_name.as_deref(),
            Some("textures/from-video-props.png")
        );
        assert_eq!(texture.video_name.as_deref(), Some("video.png"));
        let blob = texture.blob.expect("empty content blob ref");
        assert_eq!(blob.length, 0);
        assert!(blob.offset < bytes.len());
        let slice = blob_bytes(&bytes, blob).unwrap();
        assert!(slice.is_empty());
        assert!(std::ptr::eq(slice.as_ptr(), bytes[blob.offset..].as_ptr()));
    }

    #[test]
    fn material_header_and_empty_inputs_are_typed() {
        assert_material_error(parse_fbx_materials(&[]), &FbxError::InvalidMagic);
        assert_material_error(parse_fbx_materials(&[0_u8; 32]), &FbxError::InvalidMagic);
        assert_material_error(
            parse_fbx_materials(&FBX_BINARY_MAGIC[..10]),
            &FbxError::Truncated,
        );
        assert_material_error(parse_fbx_materials(FBX_BINARY_MAGIC), &FbxError::Truncated);
        let mut bad_version = FBX_BINARY_MAGIC.to_vec();
        bad_version.extend_from_slice(&7000_u32.to_le_bytes());
        match parse_fbx_materials(&bad_version) {
            Err(FbxError::UnsupportedVersion(7000)) => {}
            other => panic!("unexpected result {other:?}"),
        }

        assert!(parse_fbx_materials(&build_fbx(7400, &[]))
            .unwrap()
            .is_empty());
        let empty_objects = build_fbx(7400, &[tnode("Objects", vec![], vec![])]);
        assert!(parse_fbx_materials(&empty_objects).unwrap().is_empty());
        assert!(
            parse_fbx_materials(&single_geometry_fbx(triangle_geometry(vec![])))
                .unwrap()
                .is_empty()
        );
        let orphan_objects = build_fbx(
            7400,
            &[tnode(
                "Objects",
                vec![],
                vec![
                    texture_node(1, b"T", vec![]),
                    video_node(2, b"V", vec![content_node(vec![1, 2, 3])]),
                ],
            )],
        );
        assert!(parse_fbx_materials(&orphan_objects).unwrap().is_empty());

        let oversized_raw = TestProperty::Malformed {
            type_byte: b'R',
            payload: 10_000_u32.to_le_bytes().to_vec(),
        };
        let broken_content = tnode("Content", vec![oversized_raw], vec![]);
        let broken_video = video_node(30, b"v.png", vec![broken_content]);
        let bytes = build_fbx(
            7400,
            &[tnode(
                "Objects",
                vec![],
                vec![material_node(10, b"M", None), broken_video],
            )],
        );
        assert_material_error(parse_fbx_materials(&bytes), &FbxError::Truncated);
    }

    #[test]
    fn material_blob_bytes_connections_and_diffuse_errors_are_typed() {
        let data = [1_u8, 2, 3, 4];
        assert_eq!(blob_bytes(&data, blob_ref(1, 2)).unwrap(), &[2, 3]);
        assert_eq!(blob_bytes(&data, blob_ref(4, 0)).unwrap(), &[] as &[u8]);
        assert!(matches!(
            blob_bytes(&data, blob_ref(3, 2)),
            Err(FbxError::Truncated)
        ));
        assert!(matches!(
            blob_bytes(&data, blob_ref(5, 0)),
            Err(FbxError::Truncated)
        ));
        assert!(matches!(
            blob_bytes(&data, blob_ref(usize::MAX, 1)),
            Err(FbxError::InvalidFormat)
        ));
        assert!(matches!(
            blob_bytes(&data, blob_ref(1, usize::MAX)),
            Err(FbxError::InvalidFormat)
        ));

        let geometry = triangle_geometry(vec![]);
        let bad_connections = [
            tnode("C", vec![s("OO"), i64_prop(1)], vec![]),
            tnode("C", vec![s("OP"), i64_prop(1)], vec![]),
            tnode(
                "C",
                vec![s("OP"), i64_prop(1), i64_prop(2), i64_prop(3)],
                vec![],
            ),
            tnode("C", vec![i64_prop(1), i64_prop(2), i64_prop(3)], vec![]),
        ];
        for bad in bad_connections {
            let bytes = build_fbx(
                7400,
                &[
                    tnode("Objects", vec![], vec![geometry.clone()]),
                    tnode("Connections", vec![], vec![bad]),
                ],
            );
            assert_material_error(parse_fbx_materials(&bytes), &FbxError::InvalidFormat);
        }

        let non_finite_p = tnode(
            "P",
            vec![
                s("DiffuseColor"),
                s("Color"),
                s(""),
                s("A"),
                TestProperty::F64(f64::NAN),
                TestProperty::F64(0.0),
                TestProperty::F64(0.0),
            ],
            vec![],
        );
        assert_material_error(
            parse_fbx_materials(&material_file_with_records(vec![non_finite_p])),
            &FbxError::NonFinite,
        );
        let short_p = tnode(
            "P",
            vec![
                s("DiffuseColor"),
                s("Color"),
                s(""),
                s("A"),
                TestProperty::F64(0.5),
                TestProperty::F64(0.5),
            ],
            vec![],
        );
        assert_material_error(
            parse_fbx_materials(&material_file_with_records(vec![short_p])),
            &FbxError::InvalidFormat,
        );
    }

    #[test]
    fn large_raw_content_and_mesh_parse_share_zero_copy_ranges() {
        let payload_len = MAX_FBX_BLOB_BYTES + 1;
        let mut payload = vec![0xA5_u8; payload_len];
        payload[0] = 0x89;
        payload[1] = 0x50;
        payload[payload_len - 2] = 0x4E;
        payload[payload_len - 1] = 0x47;
        let bytes = build_fbx(
            7400,
            &[
                tnode(
                    "Objects",
                    vec![],
                    vec![
                        material_node(10, b"Large\x00\x01Material", None),
                        texture_node(20, b"large\x00\x01Texture", vec![]),
                        video_node(
                            30,
                            b"large.png\x00\x01Video",
                            vec![content_node(payload.clone())],
                        ),
                        triangle_geometry(vec![]),
                    ],
                ),
                tnode(
                    "Connections",
                    vec![],
                    vec![op_connection(20, 10, "DiffuseColor"), oo_connection(30, 20)],
                ),
            ],
        );
        let materials = parse_fbx_materials(&bytes).unwrap();
        assert_eq!(materials.len(), 1);
        let blob = materials[0].textures[0].blob.expect("large blob ref");
        assert_eq!(blob.length, payload_len);
        let slice = blob_bytes(&bytes, blob).unwrap();
        assert_eq!(slice, payload.as_slice());
        assert!(std::ptr::eq(slice.as_ptr(), bytes[blob.offset..].as_ptr()));

        let meshes =
            parse_fbx_meshes(&bytes, MeshImportOptions::identity()).expect("mesh parse with raw");
        assert_eq!(meshes.len(), 1);
        assert_eq!(meshes[0].name, "Tri");
    }

    #[test]
    fn material_resource_limits_are_enforced() {
        let many_materials: Vec<TestNode> = (0..=MAX_FBX_MATERIALS)
            .map(|index| material_node(index as i64, b"M", None))
            .collect();
        assert_material_error(
            parse_fbx_materials(&build_fbx(
                7400,
                &[tnode("Objects", vec![], many_materials)],
            )),
            &FbxError::TooManyMaterials,
        );
        assert!(FbxError::TooManyMaterials.to_string().contains("materials"));
        assert!(std::error::Error::source(&FbxError::TooManyMaterials).is_none());

        let many_textures: Vec<TestNode> = (0..=MAX_FBX_TEXTURES)
            .map(|index| texture_node(index as i64, b"T", vec![]))
            .collect();
        assert_material_error(
            parse_fbx_materials(&build_fbx(7400, &[tnode("Objects", vec![], many_textures)])),
            &FbxError::LimitExceeded,
        );
        let many_videos: Vec<TestNode> = (0..=MAX_FBX_VIDEOS)
            .map(|index| video_node(index as i64, b"V", vec![]))
            .collect();
        assert_material_error(
            parse_fbx_materials(&build_fbx(7400, &[tnode("Objects", vec![], many_videos)])),
            &FbxError::LimitExceeded,
        );
    }

    #[test]
    fn material_truncations_and_mutations_never_panic() {
        let material = material_node(10, b"Main\x00\x01Material", Some([0.8, 0.8, 0.8]));
        let texture = texture_node(
            20,
            b"albedo\x00\x01Texture",
            vec![tnode("FileName", vec![s("albedo.png")], vec![])],
        );
        let video = video_node(
            30,
            b"albedo.png\x00\x01Video",
            vec![content_node(b"\x89PNG\r\n\x1a\npayload".to_vec())],
        );
        let bytes = build_fbx(
            7400,
            &[
                tnode("Objects", vec![], vec![material, texture, video]),
                tnode(
                    "Connections",
                    vec![],
                    vec![op_connection(20, 10, "DiffuseColor"), oo_connection(30, 20)],
                ),
            ],
        );
        assert!(parse_fbx_materials(&bytes).is_ok());
        for length in 0..bytes.len() {
            assert!(
                parse_fbx_materials(&bytes[..length]).is_err(),
                "truncation at {length} should fail"
            );
        }
        let mut seed = 0x1234_5678_u32;
        for _ in 0..256 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let index = (seed as usize) % bytes.len();
            let mut mutated = bytes.clone();
            mutated[index] ^= (seed >> 16) as u8;
            let _ = parse_fbx_materials(&mutated);
        }
    }

    #[test]
    fn real_cat_fbx_materials_when_available() {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let candidates = [
            manifest.join("examples/3d/cat.fbx"),
            manifest.join("../../examples/3d/cat.fbx"),
        ];
        let Some(path) = candidates.iter().find(|path| path.is_file()) else {
            return;
        };
        let read_start = std::time::Instant::now();
        let data = std::fs::read(path).expect("read cat.fbx");
        let read_elapsed = read_start.elapsed();
        let parse_start = std::time::Instant::now();
        let materials = parse_fbx_materials(&data).expect("parse cat materials");
        let parse_elapsed = parse_start.elapsed();

        assert_eq!(materials.len(), 1);
        let material = &materials[0];
        assert_eq!(material.name, "Material");
        assert_close3(
            material.diffuse_color.expect("cat diffuse"),
            [0.8, 0.8, 0.8],
        );
        assert_eq!(material.textures.len(), 4);
        let properties: Vec<Option<&str>> = material
            .textures
            .iter()
            .map(|texture| texture.connection_property.as_deref())
            .collect();
        assert_eq!(
            properties,
            vec![
                Some("DiffuseColor"),
                Some("NormalMap"),
                Some("ShininessExponent"),
                Some("ReflectionFactor"),
            ]
        );
        let expected_textures = [
            "base_color_texture",
            "normalmap_texture",
            "roughness_texture",
            "metallic_texture",
        ];
        let expected_lengths = [85_804_845_usize, 37_638_759, 19_385_271, 16_368_221];
        let expected_videos = [
            "texture_pbr_20260108.png",
            "texture_pbr_20260108_normal.png",
            "texture_pbr_20260108_roughness.png",
            "texture_pbr_20260108_metallic.png",
        ];
        let png_signature = b"\x89PNG\r\n\x1a\n";
        let mut total_blob_bytes = 0_usize;
        for (index, texture) in material.textures.iter().enumerate() {
            assert_eq!(texture.texture_name, expected_textures[index]);
            assert_eq!(texture.video_name.as_deref(), Some(expected_videos[index]));
            assert!(matches!(
                texture.file_name.as_deref(),
                Some(name) if name.ends_with(expected_videos[index])
            ));
            let blob = texture.blob.expect("cat blob");
            assert_eq!(blob.length, expected_lengths[index]);
            assert!(blob.offset < data.len());
            assert!(blob.length <= data.len() - blob.offset);
            let slice = blob_bytes(&data, blob).expect("cat blob slice");
            assert_eq!(slice.len(), expected_lengths[index]);
            assert!(slice.starts_with(png_signature));
            assert!(std::ptr::eq(slice.as_ptr(), data[blob.offset..].as_ptr()));
            total_blob_bytes += blob.length;
        }
        assert_eq!(
            total_blob_bytes,
            85_804_845 + 37_638_759 + 19_385_271 + 16_368_221
        );
        eprintln!(
            "cat.fbx: {} bytes read in {:?}, parsed in {:?}, {} material(s), {} texture(s), {} blob bytes referenced zero-copy",
            data.len(),
            read_elapsed,
            parse_elapsed,
            materials.len(),
            material.textures.len(),
            total_blob_bytes
        );
    }
}
