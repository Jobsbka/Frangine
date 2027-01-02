//! Versioned single-file asset pack archive (`3PAK`) with CRC-32 validation and
//! optional deterministic `3LZ1` compression.
//!
//! A pack is a deterministic sequence of named entries sorted by name. Each entry stores
//! a kind tag, payload metadata, CRC-32, UTF-8 name, and payload bytes. The format is
//! entirely local to the engine and requires no third-party archive libraries.
//!
//! # Wire format
//!
//! All integers are little-endian. The shared file header is 12 bytes:
//!
//! ```text
//! 0..4   magic    b"3PAK"
//! 4..8   version  u32 (1 or 2)
//! 8..12  count    u32 (number of entries, at most MAX_PACK_ENTRIES)
//! ```
//!
//! Version 1 entries use a 16-byte header followed by the UTF-8 name and payload:
//!
//! ```text
//! 0..2    name_len  u16
//! 2       kind      u8 (0 = blob, 1 = texture, 2 = mesh)
//! 3       flags     u8, must be 0
//! 4..8    crc32     u32 over the payload bytes
//! 8..16   size      u64, raw payload length in bytes
//! ```
//!
//! Version 2 entries use a 24-byte header followed by the UTF-8 name and payload:
//!
//! ```text
//! 0..2    name_len   u16
//! 2       kind       u8 (0 = blob, 1 = texture, 2 = mesh)
//! 3       flags      u8; bit 0 set means the payload is a `3LZ1` stream,
//!                     all other bits must be 0
//! 4..8    crc32      u32 over the uncompressed logical payload
//! 8..16   stored_len u64, payload byte length stored in this entry
//! 16..24  logical_len u64, uncompressed payload byte length
//! ```
//!
//! For flag bit 0 clear, `stored_len` must equal `logical_len`. For flag bit 0 set,
//! the stored bytes must be a complete valid `3LZ1` block whose declared length is
//! `logical_len`. Version 2 is written when at least one entry is stored compressed;
//! otherwise [`PackWriter::build`] emits the byte-compatible version 1 format.
//! [`PackReader`] accepts both versions.
//!
//! # Limits and decompression safety
//!
//! * The whole archive, every stored payload, and the sum of all logical payload
//!   lengths are limited to 512 MiB (`MAX_PACK_BYTES`). Every compressed entry
//!   must also fit within the codec's 64 MiB decompression limit.
//! * All lengths, offsets, and aggregate decoded sizes are checked with checked
//!   arithmetic before slicing or allocating.
//! * Compressed payloads are decoded through [`crate::compress::decompress`] with the
//!   entry's `logical_len` as the output cap, then checked for exact length and
//!   CRC-32. Corrupt streams, unknown flags, truncated entries, mismatched lengths,
//!   and checksum mismatches return typed [`PackError`] values.
//!
//! # Project cook
//!
//! [`cook_project`] validates a canonical editor project (`project.ogon` in OGON
//! v1 with metadata `format "3tone.editor.project"` and `schema
//! "3tone.editor.project.v1"`), deterministically walks `assets/`, `scenes/` and
//! `scripts/`, and writes a deterministic `.3pak` with raw-byte blob entries plus
//! a generated `cook/manifest.ogon`. `saves/` is deliberately excluded because
//! saves are mutable runtime data, not shipped project content. Output is written
//! through a sibling temp file and renamed; a failed cook never truncates or
//! removes an existing output file.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::assets::{AssetError, MeshAsset, TextureAsset};
use crate::compress::{self, CompressError};
use crate::ogon::{
    OgonDocument, OgonEdge, OgonGraph, OgonMetadata, OgonNode, OgonRole, OgonValue, OGON_VERSION,
};

const PACK_MAGIC: &[u8; 4] = b"3PAK";
const PACK_VERSION_V1: u32 = 1;
const PACK_VERSION_V2: u32 = 2;
const PACK_FLAG_COMPRESSED: u8 = 0x01;
const PACK_KNOWN_FLAGS: u8 = PACK_FLAG_COMPRESSED;
const V1_ENTRY_HEADER_BYTES: usize = 16;
const V2_ENTRY_HEADER_BYTES: usize = 24;
const MAX_PACK_BYTES: usize = 512 * 1024 * 1024;
const MAX_PACK_ENTRIES: usize = 65_535;
const MAX_NAME_BYTES: usize = 1024;

/// Compression mode requested for a pack entry.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PackCompression {
    /// Store the payload verbatim.
    #[default]
    None,
    /// Try the deterministic `3LZ1` codec and store the compressed payload only when
    /// it is strictly smaller than the raw payload; otherwise fall back to raw.
    Lz,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Payload kind stored in a pack entry.
pub enum PackKind {
    /// Opaque binary blob.
    Blob,
    /// Encoded texture asset.
    Texture,
    /// Encoded mesh asset.
    Mesh,
}

impl PackKind {
    const fn tag(self) -> u8 {
        match self {
            Self::Blob => 0,
            Self::Texture => 1,
            Self::Mesh => 2,
        }
    }
    fn from_tag(tag: u8) -> Result<Self, PackError> {
        match tag {
            0 => Ok(Self::Blob),
            1 => Ok(Self::Texture),
            2 => Ok(Self::Mesh),
            _ => Err(PackError::InvalidFormat),
        }
    }
}

#[derive(Debug)]
/// Errors produced by pack writing and reading.
pub enum PackError {
    /// Filesystem I/O error.
    Io(std::io::Error),
    /// Pack magic, header, or structure is invalid.
    InvalidFormat,
    /// Pack format version is not supported.
    UnsupportedVersion(u32),
    /// Entry with the same name already exists.
    DuplicateEntry,
    /// Entry name is empty, too long, or contains NUL.
    InvalidName,
    /// Requested entry name does not exist.
    EntryNotFound(String),
    /// Requested entry has the wrong payload kind.
    WrongKind {
        /// Name of the mismatched entry.
        entry: String,
        /// Kind expected by the read call.
        expected: PackKind,
    },
    /// Payload checksum does not match stored checksum.
    ChecksumMismatch(String),
    /// Pack or entry size exceeds the configured limit.
    SizeLimit,
    /// Compressing or decompressing an entry payload failed.
    Compression(CompressError),
    /// Boxed so [`PackError`] and [`AssetError`] can wrap each other without an
    /// infinitely sized enum.
    Asset(Box<AssetError>),
}
impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "ошибка ввода-вывода пакета: {error}"),
            Self::InvalidFormat => f.write_str("недопустимый формат пакета"),
            Self::UnsupportedVersion(version) => {
                write!(f, "неподдерживаемая версия пакета {version}")
            }
            Self::DuplicateEntry => f.write_str("повторяющееся имя записи пакета"),
            Self::InvalidName => f.write_str("недопустимое имя записи пакета"),
            Self::EntryNotFound(name) => {
                write!(f, "запись пакета не найдена: {name}")
            }
            Self::WrongKind { entry, expected } => {
                write!(
                    f,
                    "запись пакета {entry} имеет неверный тип (ожидался {expected:?})"
                )
            }
            Self::ChecksumMismatch(entry) => {
                write!(f, "несовпадение контрольной суммы записи пакета: {entry}")
            }
            Self::SizeLimit => f.write_str("пакет превышает ограничения размера"),
            Self::Compression(error) => write!(f, "ошибка сжатия записи пакета: {error}"),
            Self::Asset(error) => write!(f, "ошибка ассета пакета: {error}"),
        }
    }
}
impl std::error::Error for PackError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Compression(error) => Some(error),
            Self::Asset(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}
impl From<std::io::Error> for PackError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}
impl From<AssetError> for PackError {
    fn from(value: AssetError) -> Self {
        Self::Asset(Box::new(value))
    }
}
impl From<CompressError> for PackError {
    fn from(value: CompressError) -> Self {
        Self::Compression(value)
    }
}

struct PackInput {
    kind: PackKind,
    data: Vec<u8>,
    compression: PackCompression,
}

struct PreparedEntry {
    name: String,
    kind: PackKind,
    compressed: bool,
    crc: u32,
    logical_len: usize,
    payload: Vec<u8>,
}

/// Deterministic pack builder. Entries are stored sorted by name.
#[derive(Default)]
pub struct PackWriter {
    entries: BTreeMap<String, PackInput>,
}
impl PackWriter {
    #[must_use]
    /// Create an empty pack writer.
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    /// Number of queued entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[must_use]
    /// Whether the writer has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn validate_name(name: &str) -> Result<(), PackError> {
        if name.is_empty() || name.len() > MAX_NAME_BYTES || name.contains('\0') {
            return Err(PackError::InvalidName);
        }
        Ok(())
    }

    fn insert(
        &mut self,
        name: &str,
        kind: PackKind,
        data: Vec<u8>,
        compression: PackCompression,
    ) -> Result<(), PackError> {
        Self::validate_name(name)?;
        if self.entries.contains_key(name) {
            return Err(PackError::DuplicateEntry);
        }
        if data.len() > MAX_PACK_BYTES {
            return Err(PackError::SizeLimit);
        }
        self.entries.insert(
            name.to_owned(),
            PackInput {
                kind,
                data,
                compression,
            },
        );
        Ok(())
    }

    /// Add a blob stored verbatim.
    pub fn add_blob(&mut self, name: &str, data: Vec<u8>) -> Result<(), PackError> {
        self.insert(name, PackKind::Blob, data, PackCompression::None)
    }

    /// Add a blob with the requested compression mode.
    ///
    /// [`PackCompression::Lz`] compresses the payload with `3LZ1` and stores it
    /// compressed only when the compressed block is strictly smaller than the raw
    /// payload; otherwise the entry is stored raw. Payloads larger than the codec's
    /// 64 MiB input limit return [`PackError::Compression`] with
    /// [`CompressError::InputLimitExceeded`].
    pub fn add_blob_with_compression(
        &mut self,
        name: &str,
        data: Vec<u8>,
        compression: PackCompression,
    ) -> Result<(), PackError> {
        self.insert(name, PackKind::Blob, data, compression)
    }

    /// Add a texture stored verbatim.
    pub fn add_texture(&mut self, name: &str, texture: &TextureAsset) -> Result<(), PackError> {
        self.insert(
            name,
            PackKind::Texture,
            texture.to_bytes(),
            PackCompression::None,
        )
    }

    /// Add a texture with the requested compression mode.
    pub fn add_texture_with_compression(
        &mut self,
        name: &str,
        texture: &TextureAsset,
        compression: PackCompression,
    ) -> Result<(), PackError> {
        self.insert(name, PackKind::Texture, texture.to_bytes(), compression)
    }

    /// Add a mesh stored verbatim.
    pub fn add_mesh(&mut self, name: &str, mesh: &MeshAsset) -> Result<(), PackError> {
        self.insert(
            name,
            PackKind::Mesh,
            mesh.to_bytes()?,
            PackCompression::None,
        )
    }

    /// Add a mesh with the requested compression mode.
    pub fn add_mesh_with_compression(
        &mut self,
        name: &str,
        mesh: &MeshAsset,
        compression: PackCompression,
    ) -> Result<(), PackError> {
        self.insert(name, PackKind::Mesh, mesh.to_bytes()?, compression)
    }

    /// Build the deterministic archive bytes.
    ///
    /// Emits version 2 only when at least one entry is stored compressed; otherwise
    /// emits the byte-compatible version 1 format. Returns [`PackError::SizeLimit`]
    /// when the archive would exceed 512 MiB (`MAX_PACK_BYTES`), and
    /// [`PackError::Compression`] when a requested `3LZ1` compression fails.
    pub fn build(self) -> Result<Vec<u8>, PackError> {
        if self.entries.len() > MAX_PACK_ENTRIES {
            return Err(PackError::SizeLimit);
        }
        let mut prepared = Vec::with_capacity(self.entries.len());
        for (name, entry) in self.entries {
            if name.len() > MAX_NAME_BYTES {
                return Err(PackError::InvalidName);
            }
            let logical_len = entry.data.len();
            if logical_len > MAX_PACK_BYTES {
                return Err(PackError::SizeLimit);
            }
            let crc = crc32(&entry.data);
            let (payload, compressed) = match entry.compression {
                PackCompression::None => (entry.data, false),
                PackCompression::Lz => {
                    let compressed_payload = compress::compress(&entry.data)?;
                    if compressed_payload.len() < entry.data.len() {
                        (compressed_payload, true)
                    } else {
                        (entry.data, false)
                    }
                }
            };
            if payload.len() > MAX_PACK_BYTES {
                return Err(PackError::SizeLimit);
            }
            prepared.push(PreparedEntry {
                name,
                kind: entry.kind,
                compressed,
                crc,
                logical_len,
                payload,
            });
        }
        let use_v2 = prepared.iter().any(|entry| entry.compressed);
        let version = if use_v2 {
            PACK_VERSION_V2
        } else {
            PACK_VERSION_V1
        };
        let entry_header_bytes = if use_v2 {
            V2_ENTRY_HEADER_BYTES
        } else {
            V1_ENTRY_HEADER_BYTES
        };
        let mut total = 12_usize;
        for entry in &prepared {
            total = total
                .checked_add(entry_header_bytes)
                .and_then(|value| value.checked_add(entry.name.len()))
                .and_then(|value| value.checked_add(entry.payload.len()))
                .ok_or(PackError::SizeLimit)?;
            if total > MAX_PACK_BYTES {
                return Err(PackError::SizeLimit);
            }
        }
        let mut out = Vec::new();
        out.try_reserve_exact(total)
            .map_err(|_| PackError::SizeLimit)?;
        out.extend_from_slice(PACK_MAGIC);
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&(prepared.len() as u32).to_le_bytes());
        for entry in &prepared {
            out.extend_from_slice(&(entry.name.len() as u16).to_le_bytes());
            out.push(entry.kind.tag());
            out.push(if entry.compressed {
                PACK_FLAG_COMPRESSED
            } else {
                0
            });
            out.extend_from_slice(&entry.crc.to_le_bytes());
            if use_v2 {
                out.extend_from_slice(&(entry.payload.len() as u64).to_le_bytes());
                out.extend_from_slice(&(entry.logical_len as u64).to_le_bytes());
            } else {
                out.extend_from_slice(&(entry.payload.len() as u64).to_le_bytes());
            }
            out.extend_from_slice(entry.name.as_bytes());
            out.extend_from_slice(&entry.payload);
        }
        Ok(out)
    }

    /// Build the pack and write it to a file, creating parent directories.
    pub fn write_to_file(self, path: impl AsRef<Path>) -> Result<(), PackError> {
        let bytes = self.build()?;
        let path = path.as_ref();
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, bytes)?;
        Ok(())
    }
}

struct PackEntry {
    kind: PackKind,
    data: Vec<u8>,
    compressed: bool,
    stored_len: usize,
}

/// Validated read-only pack. All payload checksums are verified while parsing.
pub struct PackReader {
    entries: BTreeMap<String, PackEntry>,
}
impl fmt::Debug for PackReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackReader")
            .field("entries", &self.entries.len())
            .finish()
    }
}
impl PackReader {
    /// Parse and validate a pack from bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PackError> {
        if bytes.len() > MAX_PACK_BYTES {
            return Err(PackError::SizeLimit);
        }
        if bytes.len() < 12 || &bytes[..4] != PACK_MAGIC {
            return Err(PackError::InvalidFormat);
        }
        let version = u32::from_le_bytes(
            bytes[4..8]
                .try_into()
                .map_err(|_| PackError::InvalidFormat)?,
        );
        if version != PACK_VERSION_V1 && version != PACK_VERSION_V2 {
            return Err(PackError::UnsupportedVersion(version));
        }
        let count = u32::from_le_bytes(
            bytes[8..12]
                .try_into()
                .map_err(|_| PackError::InvalidFormat)?,
        ) as usize;
        if count > MAX_PACK_ENTRIES {
            return Err(PackError::SizeLimit);
        }
        let mut offset = 12;
        let mut decoded_total = 0usize;
        let mut entries = BTreeMap::new();
        for _ in 0..count {
            let (name, entry, next) = if version == PACK_VERSION_V1 {
                parse_entry_v1(bytes, offset)?
            } else {
                parse_entry_v2(bytes, offset, &mut decoded_total)?
            };
            offset = next;
            if entries.insert(name.clone(), entry).is_some() {
                return Err(PackError::DuplicateEntry);
            }
        }
        if offset != bytes.len() {
            return Err(PackError::InvalidFormat);
        }
        Ok(Self { entries })
    }

    /// Load and validate a pack from a file.
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, PackError> {
        let path = path.as_ref();
        let metadata = fs::metadata(path)?;
        if metadata.len() > MAX_PACK_BYTES as u64 {
            return Err(PackError::SizeLimit);
        }
        Self::from_bytes(&fs::read(path)?)
    }

    #[must_use]
    /// Number of entries in the pack.
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[must_use]
    /// Whether the pack has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    /// Iterate over entry names in sorted order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }
    #[must_use]
    /// Whether an entry with the given name exists.
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }
    #[must_use]
    /// Return the kind of a named entry.
    pub fn kind(&self, name: &str) -> Option<PackKind> {
        self.entries.get(name).map(|entry| entry.kind)
    }
    #[must_use]
    /// Return the payload size in bytes of a named entry.
    pub fn size(&self, name: &str) -> Option<usize> {
        self.entries.get(name).map(|entry| entry.data.len())
    }
    /// Returns whether the archived entry was stored with `3LZ1` compression.
    #[must_use]
    pub fn is_compressed(&self, name: &str) -> Option<bool> {
        self.entries.get(name).map(|entry| entry.compressed)
    }
    /// Return the stored payload byte length of a named entry in the archive.
    ///
    /// For entries stored with `3LZ1` this is the compressed payload size; for
    /// raw entries it equals [`Self::size`]. Returns `None` when the entry does
    /// not exist.
    #[must_use]
    pub fn stored_size(&self, name: &str) -> Option<usize> {
        self.entries.get(name).map(|entry| entry.stored_len)
    }
    /// Read a blob entry payload.
    pub fn read_blob(&self, name: &str) -> Result<&[u8], PackError> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| PackError::EntryNotFound(name.to_owned()))?;
        if entry.kind != PackKind::Blob {
            return Err(PackError::WrongKind {
                entry: name.to_owned(),
                expected: PackKind::Blob,
            });
        }
        Ok(&entry.data)
    }
    /// Decode and return a texture entry.
    pub fn read_texture(&self, name: &str) -> Result<TextureAsset, PackError> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| PackError::EntryNotFound(name.to_owned()))?;
        if entry.kind != PackKind::Texture {
            return Err(PackError::WrongKind {
                entry: name.to_owned(),
                expected: PackKind::Texture,
            });
        }
        Ok(TextureAsset::from_bytes(&entry.data)?)
    }
    /// Decode and return a mesh entry.
    pub fn read_mesh(&self, name: &str) -> Result<MeshAsset, PackError> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| PackError::EntryNotFound(name.to_owned()))?;
        if entry.kind != PackKind::Mesh {
            return Err(PackError::WrongKind {
                entry: name.to_owned(),
                expected: PackKind::Mesh,
            });
        }
        Ok(MeshAsset::from_bytes(&entry.data)?)
    }
}

fn parse_entry_v1(bytes: &[u8], offset: usize) -> Result<(String, PackEntry, usize), PackError> {
    let header_end = offset
        .checked_add(V1_ENTRY_HEADER_BYTES)
        .ok_or(PackError::InvalidFormat)?;
    let header = bytes
        .get(offset..header_end)
        .ok_or(PackError::InvalidFormat)?;
    let name_len = usize::from(u16::from_le_bytes([header[0], header[1]]));
    if name_len == 0 || name_len > MAX_NAME_BYTES {
        return Err(PackError::InvalidName);
    }
    let kind = PackKind::from_tag(header[2])?;
    if header[3] != 0 {
        return Err(PackError::InvalidFormat);
    }
    let expected_crc = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
    let size = u64::from_le_bytes(
        header[8..16]
            .try_into()
            .map_err(|_| PackError::InvalidFormat)?,
    );
    let size = usize::try_from(size).map_err(|_| PackError::SizeLimit)?;
    if size > MAX_PACK_BYTES {
        return Err(PackError::SizeLimit);
    }
    let name_end = header_end
        .checked_add(name_len)
        .ok_or(PackError::InvalidFormat)?;
    let name_bytes = bytes
        .get(header_end..name_end)
        .ok_or(PackError::InvalidFormat)?;
    let name = std::str::from_utf8(name_bytes)
        .map_err(|_| PackError::InvalidName)?
        .to_owned();
    let data_end = name_end.checked_add(size).ok_or(PackError::InvalidFormat)?;
    let data = bytes
        .get(name_end..data_end)
        .ok_or(PackError::InvalidFormat)?;
    if crc32(data) != expected_crc {
        return Err(PackError::ChecksumMismatch(name));
    }
    Ok((
        name,
        PackEntry {
            kind,
            stored_len: data.len(),
            data: data.to_vec(),
            compressed: false,
        },
        data_end,
    ))
}

fn parse_entry_v2(
    bytes: &[u8],
    offset: usize,
    decoded_total: &mut usize,
) -> Result<(String, PackEntry, usize), PackError> {
    let header_end = offset
        .checked_add(V2_ENTRY_HEADER_BYTES)
        .ok_or(PackError::InvalidFormat)?;
    let header = bytes
        .get(offset..header_end)
        .ok_or(PackError::InvalidFormat)?;
    let name_len = usize::from(u16::from_le_bytes([header[0], header[1]]));
    if name_len == 0 || name_len > MAX_NAME_BYTES {
        return Err(PackError::InvalidName);
    }
    let kind = PackKind::from_tag(header[2])?;
    let flags = header[3];
    if flags & !PACK_KNOWN_FLAGS != 0 {
        return Err(PackError::InvalidFormat);
    }
    let compressed = flags & PACK_FLAG_COMPRESSED != 0;
    let expected_crc = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
    let stored_len = u64::from_le_bytes(
        header[8..16]
            .try_into()
            .map_err(|_| PackError::InvalidFormat)?,
    );
    let logical_len = u64::from_le_bytes(
        header[16..24]
            .try_into()
            .map_err(|_| PackError::InvalidFormat)?,
    );
    let stored_len = usize::try_from(stored_len).map_err(|_| PackError::SizeLimit)?;
    let logical_len = usize::try_from(logical_len).map_err(|_| PackError::SizeLimit)?;
    if stored_len > MAX_PACK_BYTES || logical_len > MAX_PACK_BYTES {
        return Err(PackError::SizeLimit);
    }
    if compressed {
        if logical_len > compress::MAX_DECOMPRESSED_BYTES {
            return Err(PackError::SizeLimit);
        }
    } else if stored_len != logical_len {
        return Err(PackError::InvalidFormat);
    }
    accumulate_decoded_bytes(decoded_total, logical_len)?;
    let name_end = header_end
        .checked_add(name_len)
        .ok_or(PackError::InvalidFormat)?;
    let name_bytes = bytes
        .get(header_end..name_end)
        .ok_or(PackError::InvalidFormat)?;
    let name = std::str::from_utf8(name_bytes)
        .map_err(|_| PackError::InvalidName)?
        .to_owned();
    let data_end = name_end
        .checked_add(stored_len)
        .ok_or(PackError::InvalidFormat)?;
    let payload = bytes
        .get(name_end..data_end)
        .ok_or(PackError::InvalidFormat)?;
    let data = if compressed {
        let decoded = compress::decompress(payload, logical_len)?;
        if decoded.len() != logical_len {
            return Err(PackError::InvalidFormat);
        }
        decoded
    } else {
        payload.to_vec()
    };
    if crc32(&data) != expected_crc {
        return Err(PackError::ChecksumMismatch(name));
    }
    Ok((
        name,
        PackEntry {
            kind,
            data,
            compressed,
            stored_len,
        },
        data_end,
    ))
}

fn accumulate_decoded_bytes(total: &mut usize, logical_len: usize) -> Result<(), PackError> {
    let next = total.checked_add(logical_len).ok_or(PackError::SizeLimit)?;
    if next > MAX_PACK_BYTES {
        return Err(PackError::SizeLimit);
    }
    *total = next;
    Ok(())
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = 0_u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

// ---------------------------------------------------------------------------
// Project cook
// ---------------------------------------------------------------------------

/// Name of the project manifest at the root of a project directory.
pub const COOK_PROJECT_MANIFEST: &str = "project.ogon";
/// Generated cook manifest entry name inside the resulting pack.
pub const COOK_MANIFEST_NAME: &str = "cook/manifest.ogon";
/// Cook manifest schema version written by this module.
pub const COOK_VERSION: u32 = 1;
/// Metadata `format` value of generated cook manifests.
pub const COOK_MANIFEST_FORMAT: &str = "3tone.cook.manifest";
/// Metadata `schema` value of generated cook manifests.
pub const COOK_MANIFEST_SCHEMA: &str = "1";
/// Metadata `format` value of canonical editor projects.
pub const COOK_PROJECT_FORMAT: &str = "3tone.editor.project";
/// Metadata `schema` value of canonical editor projects.
pub const COOK_PROJECT_SCHEMA: &str = "3tone.editor.project.v1";
/// Maximum number of cooked files by default (including `project.ogon`,
/// excluding the generated manifest).
pub const COOK_MAX_FILES: usize = 4_096;
/// Maximum byte size of a single cooked file by default.
pub const COOK_MAX_FILE_BYTES: usize = 128 * 1024 * 1024;
/// Maximum total byte size of all cooked files by default.
pub const COOK_MAX_TOTAL_BYTES: usize = 256 * 1024 * 1024;
/// Maximum pack-relative path depth (component count) by default.
pub const COOK_MAX_DEPTH: usize = 16;
/// Maximum UTF-8 byte length of a cooked entry name by default.
pub const COOK_MAX_NAME_BYTES: usize = MAX_NAME_BYTES;
/// Project subdirectories packaged by cook, in deterministic traversal order.
pub const COOK_CONTENT_DIRS: [&str; 3] = ["assets", "scenes", "scripts"];
/// Project subdirectories deliberately excluded from cook.
pub const COOK_EXCLUDED_DIRS: [&str; 1] = ["saves"];

const COOK_PROJECT_NODE_TYPE: &str = "Project";
const COOK_PROJECT_NODE_ID: &str = "project";
const COOK_GRAPH_NODE_TYPE: &str = "Node";
const COOK_LINK_EDGE_TYPE: &str = "connection";
const COOK_MANIFEST_NODE_TYPE: &str = "CookManifest";
const COOK_MANIFEST_NODE_ID: &str = "manifest";
const COOK_MAX_TEMP_ATTEMPTS: usize = 16;

/// Resource limits enforced while cooking a project directory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CookLimits {
    /// Maximum number of cooked files (including `project.ogon`, excluding the
    /// generated manifest).
    pub max_files: usize,
    /// Maximum logical size in bytes of one cooked file.
    pub max_file_bytes: usize,
    /// Maximum total logical size in bytes of all cooked files.
    pub max_total_bytes: usize,
    /// Maximum path depth in components (`assets/a.png` has depth 2).
    pub max_depth: usize,
    /// Maximum UTF-8 byte length of a pack-relative entry name.
    pub max_name_bytes: usize,
}

impl Default for CookLimits {
    fn default() -> Self {
        Self {
            max_files: COOK_MAX_FILES,
            max_file_bytes: COOK_MAX_FILE_BYTES,
            max_total_bytes: COOK_MAX_TOTAL_BYTES,
            max_depth: COOK_MAX_DEPTH,
            max_name_bytes: COOK_MAX_NAME_BYTES,
        }
    }
}

/// Payload compression policy applied to entries produced by project cook.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CookCompression {
    /// Store every cooked entry verbatim.
    #[default]
    None,
    /// Try `3LZ1` only for files that can plausibly shrink: files above the
    /// codec input limit and already-compressed media extensions (`png`, `jpg`,
    /// `jpeg`, `ogg`, `mp3`, `flac`) are stored verbatim, and every attempted
    /// payload is stored compressed only when the codec result is strictly
    /// smaller than the original.
    Auto,
    /// Pass every cooked entry through `PackCompression::Lz`: each file is
    /// compressed with `3LZ1` and falls back to raw storage when compression
    /// does not shrink it. Files above the codec's 64 MiB input limit fail
    /// with a typed compression error.
    Force,
}

/// Options controlling project cook.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CookOptions {
    /// Compression policy for cooked entries and the generated manifest.
    pub compression: CookCompression,
    /// Resource limits enforced while walking and packing the project.
    pub limits: CookLimits,
}

/// Summary of a completed project cook.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CookReport {
    /// Number of entries in the produced pack (cooked files plus manifest).
    pub entries: usize,
    /// Sorted pack-relative names of cooked project files (`project.ogon` and
    /// content files; the generated manifest is not listed).
    pub files: Vec<String>,
    /// Total logical payload bytes of cooked project files (excluding manifest).
    pub bytes: usize,
    /// Serialized `.3pak` archive size in bytes.
    pub pack_bytes: usize,
    /// Pack-relative name of the generated manifest.
    pub manifest_name: String,
    /// Deterministic FNV-1a 64 hash of the generated manifest bytes.
    pub manifest_hash: u64,
    /// Number of cooked project files stored with `3LZ1` compression
    /// (excluding the generated manifest).
    pub compressed_files: usize,
}

impl CookReport {
    /// Lowercase 16-digit hex representation of [`Self::manifest_hash`].
    #[must_use]
    pub fn manifest_hash_hex(&self) -> String {
        format!("{:016x}", self.manifest_hash)
    }
}

/// Typed errors produced by project cook.
#[derive(Debug)]
pub enum CookError {
    /// Filesystem I/O failure for a specific path.
    Io {
        /// Affected path.
        path: String,
        /// Underlying I/O error.
        error: std::io::Error,
    },
    /// The project directory has no `project.ogon`.
    ProjectManifestMissing {
        /// Expected manifest path.
        path: String,
    },
    /// `project.ogon` contains JSON, which is not an internal project format.
    ProjectJsonRejected {
        /// Rejected manifest path.
        path: String,
    },
    /// `project.ogon` is not valid OGON.
    ProjectOgon {
        /// Manifest path.
        path: String,
        /// Parser error.
        error: crate::ogon::OgonError,
    },
    /// `project.ogon` metadata, schema, or structure is invalid.
    ProjectInvalid {
        /// Manifest or project path.
        path: String,
        /// Human-readable Russian reason.
        message: String,
    },
    /// Unsafe path (symlink, non-UTF-8 name, `..`, absolute path, unsupported
    /// file type, or escape outside the project root).
    UnsafePath {
        /// Offending path or entry name.
        path: String,
        /// Human-readable Russian reason.
        reason: String,
    },
    /// A cook resource limit was exceeded.
    LimitExceeded {
        /// Limit kind in Russian (for example `файлов`).
        resource: &'static str,
        /// Offending path.
        path: String,
        /// Configured limit.
        limit: usize,
        /// Actual or requested value.
        actual: usize,
    },
    /// Two cooked files map to the same pack entry name.
    DuplicatePath(String),
    /// The project has no cookable content files (only `project.ogon`).
    EmptyProject {
        /// Project directory path.
        path: String,
    },
    /// The generated manifest failed OGON serialization.
    ManifestOgon(crate::ogon::OgonError),
    /// Pack assembly failed.
    Pack(PackError),
    /// The output path is empty, invalid, or points to a non-file.
    InvalidOutput {
        /// Output path.
        path: String,
        /// Human-readable Russian reason.
        message: String,
    },
}

impl fmt::Display for CookError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, error } => write!(f, "ошибка ввода-вывода cook ({path}): {error}"),
            Self::ProjectManifestMissing { path } => {
                write!(f, "манифест проекта project.ogon не найден: {path}")
            }
            Self::ProjectJsonRejected { path } => write!(
                f,
                "project.ogon должен быть в формате OGON: JSON отвергнут ({path})"
            ),
            Self::ProjectOgon { path, error } => {
                write!(f, "некорректный OGON проекта {path}: {error}")
            }
            Self::ProjectInvalid { path, message } => {
                write!(f, "некорректный проект {path}: {message}")
            }
            Self::UnsafePath { path, reason } => {
                write!(f, "небезопасный путь cook {path}: {reason}")
            }
            Self::LimitExceeded {
                resource,
                path,
                limit,
                actual,
            } => write!(
                f,
                "превышен лимит cook «{resource}» для {path}: {actual} > {limit}"
            ),
            Self::DuplicatePath(path) => write!(f, "повторяющийся путь cook: {path}"),
            Self::EmptyProject { path } => write!(
                f,
                "пустой проект {path}: нет файлов содержимого (assets/, scenes/, scripts/)"
            ),
            Self::ManifestOgon(error) => write!(f, "ошибка OGON манифеста cook: {error}"),
            Self::Pack(error) => write!(f, "ошибка сборки пака cook: {error}"),
            Self::InvalidOutput { path, message } => {
                write!(f, "некорректный путь результата cook {path}: {message}")
            }
        }
    }
}

impl std::error::Error for CookError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { error, .. } => Some(error),
            Self::ProjectOgon { error, .. } | Self::ManifestOgon(error) => Some(error),
            Self::Pack(error) => Some(error),
            _ => None,
        }
    }
}

impl From<PackError> for CookError {
    fn from(value: PackError) -> Self {
        Self::Pack(value)
    }
}

/// Deterministic 64-bit FNV-1a hash used by cook manifests.
#[must_use]
pub fn fnv1a64(data: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &byte in data {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn fnv1a64_hex(data: &[u8]) -> String {
    format!("{:016x}", fnv1a64(data))
}

fn io_error(path: &Path, error: std::io::Error) -> CookError {
    CookError::Io {
        path: path.display().to_string(),
        error,
    }
}

fn invalid_project(path: &str, message: impl Into<String>) -> CookError {
    CookError::ProjectInvalid {
        path: path.to_owned(),
        message: message.into(),
    }
}

fn limit_exceeded(
    resource: &'static str,
    path: impl Into<String>,
    limit: usize,
    actual: usize,
) -> CookError {
    CookError::LimitExceeded {
        resource,
        path: path.into(),
        limit,
        actual,
    }
}

fn validate_pack_name(name: &str, limits: &CookLimits) -> Result<(), CookError> {
    if name.is_empty() || name.starts_with('/') || name.ends_with('/') {
        return Err(CookError::UnsafePath {
            path: name.to_owned(),
            reason: "пустой или абсолютный путь".to_owned(),
        });
    }
    for component in name.split('/') {
        if component.is_empty()
            || component == "."
            || component == ".."
            || component.contains('\\')
            || component.contains('\0')
        {
            return Err(CookError::UnsafePath {
                path: name.to_owned(),
                reason: "недопустимый сегмент пути".to_owned(),
            });
        }
    }
    if name.len() > limits.max_name_bytes {
        return Err(limit_exceeded(
            "длина имени",
            name,
            limits.max_name_bytes,
            name.len(),
        ));
    }
    let depth = name.split('/').count();
    if depth > limits.max_depth {
        return Err(limit_exceeded(
            "глубина пути",
            name,
            limits.max_depth,
            depth,
        ));
    }
    Ok(())
}

fn validate_file_component(path: &Path, component: &str) -> Result<(), CookError> {
    if component.is_empty()
        || component == "."
        || component == ".."
        || component.contains('/')
        || component.contains('\\')
        || component.contains('\0')
    {
        return Err(CookError::UnsafePath {
            path: path.display().to_string(),
            reason: "недопустимое имя файла".to_owned(),
        });
    }
    Ok(())
}

fn insert_cooked_file(
    name: String,
    data: Vec<u8>,
    limits: &CookLimits,
    files: &mut BTreeMap<String, Vec<u8>>,
    total_bytes: &mut usize,
) -> Result<(), CookError> {
    validate_pack_name(&name, limits)?;
    if data.len() > limits.max_file_bytes {
        return Err(limit_exceeded(
            "размер файла",
            &name,
            limits.max_file_bytes,
            data.len(),
        ));
    }
    if files.len() >= limits.max_files {
        return Err(limit_exceeded(
            "файлов",
            &name,
            limits.max_files,
            files.len().saturating_add(1),
        ));
    }
    if files.contains_key(&name) {
        return Err(CookError::DuplicatePath(name));
    }
    let next_total = total_bytes.checked_add(data.len()).ok_or_else(|| {
        limit_exceeded(
            "суммарный размер",
            &name,
            limits.max_total_bytes,
            usize::MAX,
        )
    })?;
    if next_total > limits.max_total_bytes {
        return Err(limit_exceeded(
            "суммарный размер",
            &name,
            limits.max_total_bytes,
            next_total,
        ));
    }
    *total_bytes = next_total;
    files.insert(name, data);
    Ok(())
}

fn cook_file_kind(name: &str) -> &'static str {
    let extension = Path::new(name)
        .extension()
        .and_then(|value| value.to_str())
        .map(str::to_ascii_lowercase);
    match extension.as_deref() {
        Some("ogon") => "ogon",
        Some("json") => "json",
        Some("3tex" | "png" | "bmp" | "tga" | "jpg" | "jpeg") => "texture",
        Some("3msh" | "obj" | "fbx") => "mesh",
        Some("wav" | "ogg" | "flac" | "mp3") => "audio",
        Some("glsl" | "wgsl" | "hlsl") => "shader",
        Some("lua" | "py" | "dsl" | "scn" | "scenario") => "script",
        Some("txt" | "md" | "toml" | "ini" | "yaml" | "yml") => "text",
        _ => "blob",
    }
}

fn validate_project_ogon(path: &str, bytes: &[u8]) -> Result<String, CookError> {
    let text = std::str::from_utf8(bytes).map_err(|error| {
        invalid_project(path, format!("project.ogon должен быть UTF-8: {error}"))
    })?;
    let trimmed = text.strip_prefix('\u{feff}').unwrap_or(text).trim_start();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return Err(CookError::ProjectJsonRejected {
            path: path.to_owned(),
        });
    }
    if !trimmed.starts_with("#!ogon") {
        return Err(invalid_project(
            path,
            "ожидался заголовок #!ogon (JSON и другие форматы отвергаются)",
        ));
    }
    let document = OgonDocument::parse(text).map_err(|error| CookError::ProjectOgon {
        path: path.to_owned(),
        error,
    })?;
    validate_project_document(path, &document)
}

fn validate_project_document(path: &str, document: &OgonDocument) -> Result<String, CookError> {
    let metadata = &document.metadata;
    if metadata.version.as_deref() != Some(OGON_VERSION) {
        return Err(invalid_project(
            path,
            format!("project.ogon: версия OGON должна быть {OGON_VERSION}"),
        ));
    }
    if metadata.author.is_some() || metadata.description.is_some() {
        return Err(invalid_project(
            path,
            "project.ogon: недопустимые метаданные author/description",
        ));
    }
    for key in metadata.custom.keys() {
        if key != "format" && key != "schema" {
            return Err(invalid_project(
                path,
                format!("project.ogon: неизвестный ключ метаданных «{key}»"),
            ));
        }
    }
    if metadata.custom.get("format").map(String::as_str) != Some(COOK_PROJECT_FORMAT) {
        return Err(invalid_project(
            path,
            format!("project.ogon: формат должен быть «{COOK_PROJECT_FORMAT}»"),
        ));
    }
    if metadata.custom.get("schema").map(String::as_str) != Some(COOK_PROJECT_SCHEMA) {
        return Err(invalid_project(
            path,
            format!("project.ogon: схема должна быть «{COOK_PROJECT_SCHEMA}»"),
        ));
    }
    if !document.schemas.is_empty()
        || !document.graph.data_blocks.is_empty()
        || !document.graph.tables.is_empty()
        || !document.graph.templates.is_empty()
    {
        return Err(invalid_project(
            path,
            "project.ogon: недопустимые блоки schemas/@data/@table/@template",
        ));
    }
    let mut project_node: Option<&OgonNode> = None;
    let mut node_ids: BTreeSet<&str> = BTreeSet::new();
    for node in &document.graph.nodes {
        if !node_ids.insert(node.id.as_str()) {
            return Err(invalid_project(
                path,
                format!("project.ogon: повторяющийся узел «{}»", node.id),
            ));
        }
        if node.type_name == COOK_PROJECT_NODE_TYPE && node.id == COOK_PROJECT_NODE_ID {
            if project_node.replace(node).is_some() {
                return Err(invalid_project(
                    path,
                    "project.ogon: повторяющийся узел @Project project",
                ));
            }
            validate_project_node(path, node)?;
        } else if node.type_name == COOK_GRAPH_NODE_TYPE {
            validate_graph_node(path, node)?;
        } else {
            return Err(invalid_project(
                path,
                format!(
                    "project.ogon: неизвестный узел @{} {}",
                    node.type_name, node.id
                ),
            ));
        }
    }
    let Some(project_node) = project_node else {
        return Err(invalid_project(
            path,
            "project.ogon: отсутствует узел @Project project",
        ));
    };
    validate_project_edges(path, &document.graph.edges, &node_ids)?;
    Ok(project_node.id.clone())
}

fn check_exact_keys(
    path: &str,
    context: &str,
    object: &BTreeMap<String, OgonValue>,
    expected: &[&str],
) -> Result<(), CookError> {
    for key in object.keys() {
        if !expected.contains(&key.as_str()) {
            return Err(invalid_project(
                path,
                format!("project.ogon: {context}: неизвестный атрибут «{key}»"),
            ));
        }
    }
    for key in expected {
        if !object.contains_key(*key) {
            return Err(invalid_project(
                path,
                format!("project.ogon: {context}: отсутствует атрибут «{key}»"),
            ));
        }
    }
    Ok(())
}

fn validate_project_node(path: &str, node: &OgonNode) -> Result<(), CookError> {
    if !node.tags.is_empty() {
        return Err(invalid_project(
            path,
            "project.ogon: узел project не должен иметь тегов",
        ));
    }
    check_exact_keys(
        path,
        "project",
        &node.attributes,
        &[
            "schema",
            "language",
            "theme",
            "workspace",
            "bottom_collapsed",
            "dock",
            "workspaces",
            "viewport",
        ],
    )?;
    match node.attributes.get("schema") {
        Some(OgonValue::Int(1)) => {}
        Some(OgonValue::Int(value)) => {
            return Err(invalid_project(
                path,
                format!("project.ogon: неподдерживаемая схема проекта {value}"),
            ));
        }
        _ => {
            return Err(invalid_project(
                path,
                "project.ogon: project.schema должен быть целым числом",
            ));
        }
    }
    for key in ["language", "theme", "workspace"] {
        if !matches!(node.attributes.get(key), Some(OgonValue::String(_))) {
            return Err(invalid_project(
                path,
                format!("project.ogon: project.{key} должен быть строкой"),
            ));
        }
    }
    if !matches!(
        node.attributes.get("bottom_collapsed"),
        Some(OgonValue::Bool(_))
    ) {
        return Err(invalid_project(
            path,
            "project.ogon: project.bottom_collapsed должен быть bool",
        ));
    }
    for key in ["dock", "workspaces", "viewport"] {
        if !matches!(node.attributes.get(key), Some(OgonValue::Object(_))) {
            return Err(invalid_project(
                path,
                format!("project.ogon: project.{key} должен быть объектом"),
            ));
        }
    }
    Ok(())
}

fn validate_graph_node(path: &str, node: &OgonNode) -> Result<(), CookError> {
    if !node.tags.is_empty() {
        return Err(invalid_project(
            path,
            format!("project.ogon: узел «{}» не должен иметь тегов", node.id),
        ));
    }
    check_exact_keys(
        path,
        &format!("Node {}", node.id),
        &node.attributes,
        &["kind", "position", "parameters"],
    )?;
    if !matches!(node.attributes.get("kind"), Some(OgonValue::String(_))) {
        return Err(invalid_project(
            path,
            format!("project.ogon: Node {}: kind должен быть строкой", node.id),
        ));
    }
    let Some(OgonValue::Array(position)) = node.attributes.get("position") else {
        return Err(invalid_project(
            path,
            format!(
                "project.ogon: Node {}: position должен быть массивом",
                node.id
            ),
        ));
    };
    if position.len() != 2
        || !position
            .iter()
            .all(|value| matches!(value, OgonValue::Int(_) | OgonValue::Float(_)))
    {
        return Err(invalid_project(
            path,
            format!(
                "project.ogon: Node {}: position должен содержать 2 числа",
                node.id
            ),
        ));
    }
    if !matches!(
        node.attributes.get("parameters"),
        Some(OgonValue::Object(_))
    ) {
        return Err(invalid_project(
            path,
            format!(
                "project.ogon: Node {}: parameters должен быть объектом",
                node.id
            ),
        ));
    }
    Ok(())
}

fn validate_project_edges(
    path: &str,
    edges: &[OgonEdge],
    node_ids: &BTreeSet<&str>,
) -> Result<(), CookError> {
    for edge in edges {
        if edge.bidirectional
            || !edge.backward_type.is_empty()
            || !edge.backward_endpoints.is_empty()
        {
            return Err(invalid_project(
                path,
                "project.ogon: связи должны быть направленными без обратной стороны",
            ));
        }
        if edge.forward_type != COOK_LINK_EDGE_TYPE {
            return Err(invalid_project(
                path,
                format!(
                    "project.ogon: недопустимый тип связи «{}»",
                    edge.forward_type
                ),
            ));
        }
        if !edge.attributes.is_empty() || !edge.tags.is_empty() {
            return Err(invalid_project(
                path,
                "project.ogon: связь не должна иметь атрибутов и тегов",
            ));
        }
        if edge.forward_endpoints.len() != 2 {
            return Err(invalid_project(
                path,
                "project.ogon: связь должна иметь ровно две конечные точки",
            ));
        }
        let mut endpoints = edge.forward_endpoints.iter();
        let Some(source) = endpoints.next() else {
            return Err(invalid_project(
                path,
                "project.ogon: связь должна иметь источник",
            ));
        };
        let Some(target) = endpoints.next() else {
            return Err(invalid_project(
                path,
                "project.ogon: связь должна иметь приёмник",
            ));
        };
        if source.role != OgonRole::Out || target.role != OgonRole::In {
            return Err(invalid_project(
                path,
                "project.ogon: роли связи должны быть out и in",
            ));
        }
        if !node_ids.contains(source.node_id.as_str())
            || !node_ids.contains(target.node_id.as_str())
        {
            return Err(invalid_project(
                path,
                "project.ogon: связь ссылается на неизвестный узел",
            ));
        }
    }
    Ok(())
}

struct PendingDirectory {
    path: PathBuf,
    relative: String,
    depth: usize,
}

fn check_inside_root(path: &Path, root_canonical: &Path) -> Result<(), CookError> {
    let canonical = fs::canonicalize(path).map_err(|error| io_error(path, error))?;
    if !canonical.starts_with(root_canonical) {
        return Err(CookError::UnsafePath {
            path: path.display().to_string(),
            reason: "путь выходит за пределы проекта".to_owned(),
        });
    }
    Ok(())
}

fn collect_cook_directory(
    root_canonical: &Path,
    directory_path: &Path,
    directory_relative: &str,
    limits: &CookLimits,
    files: &mut BTreeMap<String, Vec<u8>>,
    total_bytes: &mut usize,
) -> Result<(), CookError> {
    let mut stack = vec![PendingDirectory {
        path: directory_path.to_path_buf(),
        relative: directory_relative.to_owned(),
        depth: 1,
    }];
    while let Some(current) = stack.pop() {
        if current.depth > limits.max_depth {
            return Err(limit_exceeded(
                "глубина пути",
                &current.relative,
                limits.max_depth,
                current.depth,
            ));
        }
        let read_dir =
            fs::read_dir(&current.path).map_err(|error| io_error(&current.path, error))?;
        let mut entries = Vec::new();
        for item in read_dir {
            entries.push(item.map_err(|error| io_error(&current.path, error))?);
        }
        entries.sort_by_key(fs::DirEntry::file_name);
        for entry in entries {
            let path = entry.path();
            let path_text = path.display().to_string();
            let raw_name = entry.file_name();
            let Some(name) = raw_name.to_str() else {
                return Err(CookError::UnsafePath {
                    path: path_text,
                    reason: "имя файла не является UTF-8".to_owned(),
                });
            };
            validate_file_component(&path, name)?;
            let metadata = fs::symlink_metadata(&path).map_err(|error| io_error(&path, error))?;
            let file_type = metadata.file_type();
            if file_type.is_symlink() {
                return Err(CookError::UnsafePath {
                    path: path_text,
                    reason: "симлинки запрещены при cook".to_owned(),
                });
            }
            let relative = format!("{}/{}", current.relative, name);
            let depth = current.depth.saturating_add(1);
            if file_type.is_dir() {
                if depth > limits.max_depth {
                    return Err(limit_exceeded(
                        "глубина пути",
                        &relative,
                        limits.max_depth,
                        depth,
                    ));
                }
                check_inside_root(&path, root_canonical)?;
                stack.push(PendingDirectory {
                    path,
                    relative,
                    depth,
                });
            } else if file_type.is_file() {
                if depth > limits.max_depth {
                    return Err(limit_exceeded(
                        "глубина пути",
                        &relative,
                        limits.max_depth,
                        depth,
                    ));
                }
                check_inside_root(&path, root_canonical)?;
                let length = usize::try_from(metadata.len()).map_err(|_| {
                    limit_exceeded("размер файла", &relative, limits.max_file_bytes, usize::MAX)
                })?;
                if length > limits.max_file_bytes {
                    return Err(limit_exceeded(
                        "размер файла",
                        &relative,
                        limits.max_file_bytes,
                        length,
                    ));
                }
                let data = fs::read(&path).map_err(|error| io_error(&path, error))?;
                insert_cooked_file(relative, data, limits, files, total_bytes)?;
            } else {
                return Err(CookError::UnsafePath {
                    path: path_text,
                    reason: "неподдерживаемый тип файла".to_owned(),
                });
            }
        }
    }
    Ok(())
}

fn validate_project_root(project_dir: &Path) -> Result<PathBuf, CookError> {
    let text = project_dir.display().to_string();
    if project_dir.as_os_str().is_empty() {
        return Err(invalid_project(
            &text,
            "путь к каталогу проекта не должен быть пустым",
        ));
    }
    let metadata = fs::metadata(project_dir).map_err(|error| io_error(project_dir, error))?;
    if !metadata.is_dir() {
        return Err(invalid_project(
            &text,
            "каталог проекта не является каталогом",
        ));
    }
    fs::canonicalize(project_dir).map_err(|error| io_error(project_dir, error))
}

fn read_project_manifest(path: &Path, limits: &CookLimits) -> Result<Vec<u8>, CookError> {
    let text = path.display().to_string();
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(CookError::ProjectManifestMissing { path: text });
        }
        Err(error) => return Err(io_error(path, error)),
    };
    if metadata.file_type().is_symlink() {
        return Err(CookError::UnsafePath {
            path: text,
            reason: "симлинки запрещены при cook".to_owned(),
        });
    }
    if !metadata.is_file() {
        return Err(invalid_project(
            &text,
            "project.ogon должен быть обычным файлом",
        ));
    }
    let length = usize::try_from(metadata.len())
        .map_err(|_| limit_exceeded("размер файла", &text, limits.max_file_bytes, usize::MAX))?;
    if length > limits.max_file_bytes {
        return Err(limit_exceeded(
            "размер файла",
            &text,
            limits.max_file_bytes,
            length,
        ));
    }
    let bytes = fs::read(path).map_err(|error| io_error(path, error))?;
    if bytes.len() > limits.max_file_bytes {
        return Err(limit_exceeded(
            "размер файла",
            &text,
            limits.max_file_bytes,
            bytes.len(),
        ));
    }
    Ok(bytes)
}

#[derive(Clone, Copy, Debug)]
struct CookEntryPlan {
    requested: PackCompression,
    compressed: bool,
    stored_size: usize,
}

struct CookedProjectFile {
    name: String,
    data: Vec<u8>,
    plan: CookEntryPlan,
}

fn auto_compress_eligible(name: &str, data: &[u8]) -> bool {
    if data.len() > compress::MAX_INPUT_BYTES {
        return false;
    }
    let extension = Path::new(name)
        .extension()
        .and_then(|value| value.to_str())
        .map(str::to_ascii_lowercase);
    !matches!(
        extension.as_deref(),
        Some("png" | "jpg" | "jpeg" | "ogg" | "mp3" | "flac")
    )
}

fn plan_cook_entry(
    name: &str,
    data: &[u8],
    compression: CookCompression,
) -> Result<CookEntryPlan, CookError> {
    let requested = match compression {
        CookCompression::None => PackCompression::None,
        CookCompression::Force => PackCompression::Lz,
        CookCompression::Auto => {
            if auto_compress_eligible(name, data) {
                PackCompression::Lz
            } else {
                PackCompression::None
            }
        }
    };
    match requested {
        PackCompression::None => Ok(CookEntryPlan {
            requested,
            compressed: false,
            stored_size: data.len(),
        }),
        PackCompression::Lz => {
            let compressed_bytes = compress::compress(data)
                .map_err(|error| CookError::Pack(PackError::from(error)))?;
            if compressed_bytes.len() < data.len() {
                Ok(CookEntryPlan {
                    requested,
                    compressed: true,
                    stored_size: compressed_bytes.len(),
                })
            } else {
                Ok(CookEntryPlan {
                    requested,
                    compressed: false,
                    stored_size: data.len(),
                })
            }
        }
    }
}

fn manifest_entry_value(file: &CookedProjectFile) -> Result<OgonValue, CookError> {
    let mut object = BTreeMap::new();
    object.insert("path".to_owned(), OgonValue::String(file.name.clone()));
    object.insert(
        "kind".to_owned(),
        OgonValue::String(cook_file_kind(&file.name).to_owned()),
    );
    let size = i64::try_from(file.data.len())
        .map_err(|_| limit_exceeded("размер файла", &file.name, usize::MAX, file.data.len()))?;
    let stored_size = i64::try_from(file.plan.stored_size).map_err(|_| {
        limit_exceeded(
            "размер файла",
            &file.name,
            usize::MAX,
            file.plan.stored_size,
        )
    })?;
    object.insert("size".to_owned(), OgonValue::Int(size));
    object.insert("stored_size".to_owned(), OgonValue::Int(stored_size));
    object.insert(
        "compressed".to_owned(),
        OgonValue::Bool(file.plan.compressed),
    );
    object.insert(
        "hash".to_owned(),
        OgonValue::String(fnv1a64_hex(&file.data)),
    );
    Ok(OgonValue::Object(object))
}

fn build_cook_manifest(
    project_id: &str,
    files: &[CookedProjectFile],
) -> Result<Vec<u8>, CookError> {
    let mut custom = BTreeMap::new();
    custom.insert("format".to_owned(), COOK_MANIFEST_FORMAT.to_owned());
    custom.insert("schema".to_owned(), COOK_MANIFEST_SCHEMA.to_owned());
    let metadata = OgonMetadata {
        version: Some(OGON_VERSION.to_owned()),
        author: None,
        description: None,
        custom,
    };
    let mut entries = Vec::with_capacity(files.len());
    let mut total_bytes = 0usize;
    let mut stored_bytes = 0usize;
    let mut compressed_entries = 0usize;
    for file in files {
        total_bytes = total_bytes.checked_add(file.data.len()).ok_or_else(|| {
            limit_exceeded("суммарный размер", &file.name, usize::MAX, usize::MAX)
        })?;
        stored_bytes = stored_bytes
            .checked_add(file.plan.stored_size)
            .ok_or_else(|| {
                limit_exceeded("суммарный размер", &file.name, usize::MAX, usize::MAX)
            })?;
        if file.plan.compressed {
            compressed_entries += 1;
        }
        entries.push(manifest_entry_value(file)?);
    }
    let entry_count = i64::try_from(files.len())
        .map_err(|_| invalid_project(COOK_MANIFEST_NAME, "слишком много записей манифеста"))?;
    let total_bytes_i64 = i64::try_from(total_bytes)
        .map_err(|_| invalid_project(COOK_MANIFEST_NAME, "слишком большой размер манифеста"))?;
    let stored_bytes_i64 = i64::try_from(stored_bytes)
        .map_err(|_| invalid_project(COOK_MANIFEST_NAME, "слишком большой размер манифеста"))?;
    let compressed_entries_i64 = i64::try_from(compressed_entries).map_err(|_| {
        invalid_project(COOK_MANIFEST_NAME, "слишком много сжатых записей манифеста")
    })?;
    let mut node = OgonNode::new(COOK_MANIFEST_NODE_TYPE, COOK_MANIFEST_NODE_ID);
    node.attributes.insert(
        "cook_version".to_owned(),
        OgonValue::Int(i64::from(COOK_VERSION)),
    );
    node.attributes.insert(
        "project_id".to_owned(),
        OgonValue::String(project_id.to_owned()),
    );
    node.attributes.insert(
        "hash_algorithm".to_owned(),
        OgonValue::String("fnv1a64".to_owned()),
    );
    node.attributes
        .insert("entry_count".to_owned(), OgonValue::Int(entry_count));
    node.attributes
        .insert("total_bytes".to_owned(), OgonValue::Int(total_bytes_i64));
    node.attributes
        .insert("stored_bytes".to_owned(), OgonValue::Int(stored_bytes_i64));
    node.attributes.insert(
        "compressed_entries".to_owned(),
        OgonValue::Int(compressed_entries_i64),
    );
    node.attributes.insert(
        "excluded_dirs".to_owned(),
        OgonValue::Array(
            COOK_EXCLUDED_DIRS
                .iter()
                .map(|directory| OgonValue::String((*directory).to_owned()))
                .collect(),
        ),
    );
    node.attributes
        .insert("entries".to_owned(), OgonValue::Array(entries));
    let mut graph = OgonGraph::new();
    graph.add_node(node).map_err(CookError::ManifestOgon)?;
    let document = OgonDocument::from_graph(graph, metadata);
    let text = document.to_ogon().map_err(CookError::ManifestOgon)?;
    Ok(text.into_bytes())
}

/// Cook a validated project into deterministic `.3pak` bytes and a report.
///
/// The project directory must contain a canonical OGON `project.ogon`. Files
/// under `assets/`, `scenes/`, and `scripts/` are stored as [`PackKind::Blob`]
/// entries with normalized `/` names sorted by path; `saves/` is excluded. A
/// generated `cook/manifest.ogon` entry lists every cooked file with its
/// extension-derived `kind`, original `size`, stored `stored_size`, compression
/// `compressed` flag and FNV-1a 64 `hash`.
///
/// This entry point stores payloads verbatim (equivalent to
/// [`CookCompression::None`]); use [`cook_project_to_bytes_with_options`] to
/// enable deterministic `3LZ1` compression. A valid project with no content
/// files returns [`CookError::EmptyProject`].
pub fn cook_project_to_bytes(
    project_dir: impl AsRef<Path>,
) -> Result<(Vec<u8>, CookReport), CookError> {
    cook_project_to_bytes_with_options(project_dir, &CookOptions::default())
}

/// Cook a project into deterministic `.3pak` bytes using explicit [`CookLimits`]
/// and no compression.
pub fn cook_project_to_bytes_with_limits(
    project_dir: impl AsRef<Path>,
    limits: &CookLimits,
) -> Result<(Vec<u8>, CookReport), CookError> {
    let options = CookOptions {
        compression: CookCompression::None,
        limits: limits.clone(),
    };
    cook_project_to_bytes_with_options(project_dir, &options)
}

/// Cook a project into deterministic `.3pak` bytes using explicit [`CookOptions`].
///
/// Compression planning is deterministic and matches [`PackWriter`]'s storage
/// decision: every payload is stored compressed only when its `3LZ1` block is
/// strictly smaller than the original. The manifest records the resulting
/// per-file compression flag, logical size, stored size and original-data hash,
/// and archive bytes are identical across repeated runs with the same options.
pub fn cook_project_to_bytes_with_options(
    project_dir: impl AsRef<Path>,
    options: &CookOptions,
) -> Result<(Vec<u8>, CookReport), CookError> {
    let limits = &options.limits;
    let project_dir = project_dir.as_ref();
    let root_canonical = validate_project_root(project_dir)?;
    let project_manifest_path = project_dir.join(COOK_PROJECT_MANIFEST);
    let project_bytes = read_project_manifest(&project_manifest_path, limits)?;
    let project_id =
        validate_project_ogon(&project_manifest_path.display().to_string(), &project_bytes)?;
    let mut files = BTreeMap::new();
    let mut total_bytes = 0usize;
    insert_cooked_file(
        COOK_PROJECT_MANIFEST.to_owned(),
        project_bytes,
        limits,
        &mut files,
        &mut total_bytes,
    )?;
    for directory in COOK_CONTENT_DIRS {
        let directory_path = project_dir.join(directory);
        match fs::symlink_metadata(&directory_path) {
            Ok(metadata) => {
                let path_text = directory_path.display().to_string();
                if metadata.file_type().is_symlink() {
                    return Err(CookError::UnsafePath {
                        path: path_text,
                        reason: "симлинки запрещены при cook".to_owned(),
                    });
                }
                if !metadata.is_dir() {
                    return Err(invalid_project(
                        &path_text,
                        format!("каталог {directory} должен быть каталогом"),
                    ));
                }
                check_inside_root(&directory_path, &root_canonical)?;
                collect_cook_directory(
                    &root_canonical,
                    &directory_path,
                    directory,
                    limits,
                    &mut files,
                    &mut total_bytes,
                )?;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(io_error(&directory_path, error)),
        }
    }
    if files.len() <= 1 {
        return Err(CookError::EmptyProject {
            path: project_dir.display().to_string(),
        });
    }
    let content_files: Vec<String> = files.keys().cloned().collect();
    let content_bytes = total_bytes;
    let content_entries = files.len();
    let mut cooked = Vec::with_capacity(files.len());
    for (name, data) in files {
        let plan = plan_cook_entry(&name, &data, options.compression)?;
        cooked.push(CookedProjectFile { name, data, plan });
    }
    let manifest_bytes = build_cook_manifest(&project_id, &cooked)?;
    let manifest_plan = plan_cook_entry(COOK_MANIFEST_NAME, &manifest_bytes, options.compression)?;
    let manifest_hash = fnv1a64(&manifest_bytes);
    let mut writer = PackWriter::new();
    let mut compressed_files = 0usize;
    for file in cooked {
        if file.plan.compressed {
            compressed_files += 1;
        }
        writer.add_blob_with_compression(&file.name, file.data, file.plan.requested)?;
    }
    writer.add_blob_with_compression(
        COOK_MANIFEST_NAME,
        manifest_bytes,
        manifest_plan.requested,
    )?;
    let pack_bytes = writer.build()?;
    let report = CookReport {
        entries: content_entries + 1,
        files: content_files,
        bytes: content_bytes,
        pack_bytes: pack_bytes.len(),
        manifest_name: COOK_MANIFEST_NAME.to_owned(),
        manifest_hash,
        compressed_files,
    };
    Ok((pack_bytes, report))
}

fn unique_sibling_name(file_name: &str, tag: &str) -> String {
    let counter = NEXT_COOK_TEMP.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let nanos = u64::try_from(nanos).unwrap_or(u64::MAX);
    format!(
        ".{file_name}.{tag}-{}-{counter}-{nanos}",
        std::process::id()
    )
}

static NEXT_COOK_TEMP: AtomicU64 = AtomicU64::new(0);

fn validate_cook_output_path(path: &Path) -> Result<(), CookError> {
    let text = path.display().to_string();
    if path.as_os_str().is_empty() {
        return Err(CookError::InvalidOutput {
            path: text,
            message: "путь выхода не должен быть пустым".to_owned(),
        });
    }
    let Some(file_name) = path.file_name().and_then(|name| name.to_str()) else {
        return Err(CookError::InvalidOutput {
            path: text,
            message: "некорректное имя выходного файла".to_owned(),
        });
    };
    if file_name.is_empty()
        || file_name == "."
        || file_name == ".."
        || file_name.contains('/')
        || file_name.contains('\\')
    {
        return Err(CookError::InvalidOutput {
            path: text,
            message: "некорректное имя выходного файла".to_owned(),
        });
    }
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() || !metadata.is_file() {
                return Err(CookError::InvalidOutput {
                    path: text,
                    message: "существующий путь выхода не является обычным файлом".to_owned(),
                });
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(io_error(path, error)),
    }
    Ok(())
}

fn create_temp_sibling(dir: &Path, file_name: &str) -> Result<(PathBuf, fs::File), CookError> {
    for _ in 0..COOK_MAX_TEMP_ATTEMPTS {
        let candidate = dir.join(unique_sibling_name(file_name, "tmp"));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(io_error(&candidate, error)),
        }
    }
    let candidate = dir.join(unique_sibling_name(file_name, "tmp"));
    Err(io_error(
        &candidate,
        std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "не удалось создать уникальный временный файл",
        ),
    ))
}

fn find_unused_sibling(dir: &Path, file_name: &str) -> Result<PathBuf, CookError> {
    for _ in 0..COOK_MAX_TEMP_ATTEMPTS {
        let candidate = dir.join(unique_sibling_name(file_name, "bak"));
        if fs::symlink_metadata(&candidate).is_err() {
            return Ok(candidate);
        }
    }
    let candidate = dir.join(unique_sibling_name(file_name, "bak"));
    Err(io_error(
        &candidate,
        std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "не удалось подобрать путь резервной копии",
        ),
    ))
}

fn replace_output_file(
    temp_path: &Path,
    path: &Path,
    dir: &Path,
    file_name: &str,
) -> Result<(), CookError> {
    match fs::rename(temp_path, path) {
        Ok(()) => Ok(()),
        Err(first_error) => {
            if fs::symlink_metadata(path).is_err() {
                return Err(io_error(path, first_error));
            }
            let backup_path = find_unused_sibling(dir, file_name)?;
            fs::rename(path, &backup_path).map_err(|error| io_error(path, error))?;
            match fs::rename(temp_path, path) {
                Ok(()) => {
                    let _ = fs::remove_file(&backup_path);
                    Ok(())
                }
                Err(second_error) => {
                    let _ = fs::rename(&backup_path, path);
                    Err(io_error(path, second_error))
                }
            }
        }
    }
}

fn write_cook_output(path: &Path, bytes: &[u8]) -> Result<(), CookError> {
    validate_cook_output_path(path)?;
    let path_text = path.display().to_string();
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty());
    if let Some(parent) = parent {
        fs::create_dir_all(parent).map_err(|error| io_error(parent, error))?;
    }
    let temp_dir = parent.unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| CookError::InvalidOutput {
            path: path_text,
            message: "некорректное имя выходного файла".to_owned(),
        })?;
    let (temp_path, mut file) = create_temp_sibling(temp_dir, file_name)?;
    let write_result = file
        .write_all(bytes)
        .map_err(|error| io_error(&temp_path, error))
        .and_then(|()| file.sync_all().map_err(|error| io_error(&temp_path, error)));
    drop(file);
    if let Err(error) = write_result {
        let _ = fs::remove_file(&temp_path);
        return Err(error);
    }
    let result = replace_output_file(&temp_path, path, temp_dir, file_name);
    if result.is_err() {
        let _ = fs::remove_file(&temp_path);
    }
    result
}

/// Cook a project directory and atomically write the resulting `.3pak` file.
///
/// Existing output is replaced only after the complete archive is written and
/// synced to a sibling temporary file; on any failure the temporary file is
/// removed and an existing output file is left intact. This entry point stores
/// payloads verbatim (equivalent to [`CookCompression::None`]).
pub fn cook_project(
    project_dir: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
) -> Result<CookReport, CookError> {
    cook_project_with_options(project_dir, out_path, &CookOptions::default())
}

/// Cook a project directory with explicit [`CookLimits`] and no compression,
/// atomically writing the resulting `.3pak` file.
pub fn cook_project_with_limits(
    project_dir: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
    limits: &CookLimits,
) -> Result<CookReport, CookError> {
    let options = CookOptions {
        compression: CookCompression::None,
        limits: limits.clone(),
    };
    cook_project_with_options(project_dir, out_path, &options)
}

/// Cook a project directory with explicit [`CookOptions`] and atomically write
/// the resulting `.3pak` file.
pub fn cook_project_with_options(
    project_dir: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
    options: &CookOptions,
) -> Result<CookReport, CookError> {
    let (bytes, report) = cook_project_to_bytes_with_options(project_dir, options)?;
    write_cook_output(out_path.as_ref(), &bytes)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Pack verification
// ---------------------------------------------------------------------------

/// Maximum allowed UTF-8 size in bytes of a cook manifest parsed during
/// verification.
pub const VERIFY_MAX_MANIFEST_BYTES: usize = 16 * 1024 * 1024;

/// Summary of a successful integrity verification of a cooked `.3pak`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PackVerifyReport {
    /// Number of verified project entries (excluding `cook/manifest.ogon`).
    pub entries_checked: usize,
    /// Total logical bytes of the verified project entries.
    pub bytes: usize,
    /// Total stored payload bytes of the verified project entries in the archive.
    pub stored_bytes: usize,
    /// Number of verified project entries stored with `3LZ1` compression.
    pub compressed_entries: usize,
    /// Whether the cook manifest passed all structural and content checks.
    pub manifest_ok: bool,
    /// Deterministic FNV-1a 64 hash of the archived manifest bytes.
    pub manifest_hash: u64,
    /// Project identifier from `project.ogon`, matching the manifest.
    pub project_id: String,
}

/// Typed errors produced by pack integrity verification.
#[derive(Debug)]
pub enum VerifyError {
    /// The archive could not be parsed or failed structural/CRC validation.
    Pack(PackError),
    /// A verification resource limit was exceeded.
    LimitExceeded {
        /// Limit kind in Russian (for example `файлов`).
        resource: &'static str,
        /// Offending path or field name.
        path: String,
        /// Configured limit.
        limit: usize,
        /// Actual or requested value.
        actual: usize,
    },
    /// `project.ogon` is missing from the archive.
    ProjectMissing,
    /// `cook/manifest.ogon` is missing from the archive.
    ManifestMissing,
    /// `project.ogon` failed cook/OGON validation.
    Project(CookError),
    /// `cook/manifest.ogon` is not valid OGON.
    ManifestOgon {
        /// Parser error.
        error: crate::ogon::OgonError,
    },
    /// `cook/manifest.ogon` structure or field values are invalid.
    ManifestInvalid {
        /// Human-readable Russian reason.
        message: String,
    },
    /// A manifest entry is missing from the archive.
    EntryMissing {
        /// Missing entry name.
        name: String,
    },
    /// An archive entry is not listed in the manifest.
    EntryExtra {
        /// Extra entry name.
        name: String,
    },
    /// An entry has an unexpected payload kind.
    KindMismatch {
        /// Entry name.
        name: String,
        /// Expected kind name (`blob`).
        expected: &'static str,
        /// Actual kind stored in the archive.
        actual: PackKind,
    },
    /// Logical entry size differs from the manifest.
    SizeMismatch {
        /// Entry name.
        name: String,
        /// Size declared by the manifest.
        manifest: usize,
        /// Actual decompressed size in the archive.
        actual: usize,
    },
    /// Stored payload size differs from the manifest.
    StoredSizeMismatch {
        /// Entry name.
        name: String,
        /// Stored size declared by the manifest.
        manifest: usize,
        /// Actual stored payload size in the archive.
        actual: usize,
    },
    /// Entry hash differs from the manifest.
    HashMismatch {
        /// Entry name.
        name: String,
        /// Hash declared by the manifest.
        expected: String,
        /// Hash of the actual archived data.
        actual: String,
    },
    /// Entry compression flag differs from the manifest.
    CompressionMismatch {
        /// Entry name.
        name: String,
        /// Compression flag declared by the manifest.
        manifest: bool,
        /// Compression flag stored in the archive.
        actual: bool,
    },
    /// An aggregate manifest counter differs from the verified entries.
    CountMismatch {
        /// Manifest field name.
        field: &'static str,
        /// Value declared by the manifest.
        manifest: usize,
        /// Actual value computed from the archive.
        actual: usize,
    },
    /// Manifest `project_id` differs from `project.ogon`.
    ProjectIdMismatch {
        /// Identifier declared by the manifest.
        manifest: String,
        /// Identifier from `project.ogon`.
        project: String,
    },
}

fn pack_kind_name(kind: PackKind) -> &'static str {
    match kind {
        PackKind::Blob => "blob",
        PackKind::Texture => "texture",
        PackKind::Mesh => "mesh",
    }
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pack(error) => write!(f, "ошибка чтения пака: {error}"),
            Self::LimitExceeded {
                resource,
                path,
                limit,
                actual,
            } => write!(
                f,
                "превышен лимит проверки пака «{resource}» для {path}: {actual} > {limit}"
            ),
            Self::ProjectMissing => f.write_str("в архиве отсутствует project.ogon"),
            Self::ManifestMissing => f.write_str("в архиве отсутствует cook/manifest.ogon"),
            Self::Project(error) => write!(f, "некорректный project.ogon в архиве: {error}"),
            Self::ManifestOgon { error } => write!(f, "ошибка OGON манифеста cook: {error}"),
            Self::ManifestInvalid { message } => {
                write!(f, "некорректный манифест cook: {message}")
            }
            Self::EntryMissing { name } => {
                write!(f, "запись манифеста отсутствует в архиве: {name}")
            }
            Self::EntryExtra { name } => {
                write!(f, "лишняя запись архива, отсутствующая в манифесте: {name}")
            }
            Self::KindMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "неверный тип записи {name}: ожидался {expected}, фактически {}",
                pack_kind_name(*actual)
            ),
            Self::SizeMismatch {
                name,
                manifest,
                actual,
            } => write!(
                f,
                "несовпадение размера записи {name}: манифест {manifest}, архив {actual}"
            ),
            Self::StoredSizeMismatch {
                name,
                manifest,
                actual,
            } => write!(
                f,
                "несовпадение сохранённого размера записи {name}: манифест {manifest}, архив {actual}"
            ),
            Self::HashMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "несовпадение хеша записи {name}: манифест {expected}, фактически {actual}"
            ),
            Self::CompressionMismatch {
                name,
                manifest,
                actual,
            } => write!(
                f,
                "несовпадение флага сжатия записи {name}: манифест {manifest}, архив {actual}"
            ),
            Self::CountMismatch {
                field,
                manifest,
                actual,
            } => write!(
                f,
                "несовпадение поля манифеста {field}: указано {manifest}, фактически {actual}"
            ),
            Self::ProjectIdMismatch { manifest, project } => write!(
                f,
                "project_id манифеста «{manifest}» не совпадает с проектом «{project}»"
            ),
        }
    }
}

impl std::error::Error for VerifyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Pack(error) => Some(error),
            Self::Project(error) => Some(error),
            Self::ManifestOgon { error } => Some(error),
            _ => None,
        }
    }
}

impl From<PackError> for VerifyError {
    fn from(value: PackError) -> Self {
        Self::Pack(value)
    }
}

fn verify_limit(
    resource: &'static str,
    path: impl Into<String>,
    limit: usize,
    actual: usize,
) -> VerifyError {
    VerifyError::LimitExceeded {
        resource,
        path: path.into(),
        limit,
        actual,
    }
}

fn manifest_invalid(message: impl Into<String>) -> VerifyError {
    VerifyError::ManifestInvalid {
        message: message.into(),
    }
}

fn manifest_uint(object: &BTreeMap<String, OgonValue>, key: &str) -> Result<usize, VerifyError> {
    let Some(OgonValue::Int(value)) = object.get(key) else {
        return Err(manifest_invalid(format!(
            "поле «{key}» должно быть целым числом"
        )));
    };
    if *value < 0 {
        return Err(manifest_invalid(format!(
            "поле «{key}» не должно быть отрицательным"
        )));
    }
    usize::try_from(*value)
        .map_err(|_| manifest_invalid(format!("поле «{key}» выходит за пределы usize")))
}

fn check_manifest_keys(
    object: &BTreeMap<String, OgonValue>,
    expected: &[&str],
    context: &str,
) -> Result<(), VerifyError> {
    for key in object.keys() {
        if !expected.contains(&key.as_str()) {
            return Err(manifest_invalid(format!(
                "{context}: неизвестный атрибут «{key}»"
            )));
        }
    }
    for key in expected {
        if !object.contains_key(*key) {
            return Err(manifest_invalid(format!(
                "{context}: отсутствует атрибут «{key}»"
            )));
        }
    }
    Ok(())
}

fn is_allowed_cook_entry(name: &str) -> bool {
    if name == COOK_PROJECT_MANIFEST {
        return true;
    }
    COOK_CONTENT_DIRS.iter().any(|directory| {
        match name
            .strip_prefix(directory)
            .and_then(|rest| rest.strip_prefix('/'))
        {
            Some(rest) => !rest.is_empty(),
            None => false,
        }
    })
}

fn validate_verify_name(name: &str, limits: &CookLimits) -> Result<(), VerifyError> {
    match validate_pack_name(name, limits) {
        Ok(()) => {}
        Err(CookError::LimitExceeded {
            resource,
            path,
            limit,
            actual,
        }) => return Err(verify_limit(resource, path, limit, actual)),
        Err(CookError::UnsafePath { path, reason }) => {
            return Err(manifest_invalid(format!(
                "недопустимый путь «{path}»: {reason}"
            )));
        }
        Err(error) => {
            return Err(manifest_invalid(format!(
                "некорректный путь «{name}»: {error}"
            )));
        }
    }
    if !is_allowed_cook_entry(name) {
        return Err(manifest_invalid(format!(
            "путь «{name}» вне содержимого cook"
        )));
    }
    Ok(())
}

struct ParsedManifestEntry {
    size: usize,
    stored_size: usize,
    compressed: bool,
    hash: String,
}

struct ParsedCookManifest {
    project_id: String,
    entry_count: usize,
    total_bytes: usize,
    stored_bytes: usize,
    compressed_entries: usize,
    entries: BTreeMap<String, ParsedManifestEntry>,
}

fn validate_manifest_metadata(metadata: &OgonMetadata) -> Result<(), VerifyError> {
    if metadata.version.as_deref() != Some(OGON_VERSION) {
        return Err(manifest_invalid(format!(
            "версия OGON манифеста должна быть {OGON_VERSION}"
        )));
    }
    if metadata.author.is_some() || metadata.description.is_some() {
        return Err(manifest_invalid(
            "недопустимые метаданные author/description манифеста",
        ));
    }
    for key in metadata.custom.keys() {
        if key != "format" && key != "schema" {
            return Err(manifest_invalid(format!(
                "неизвестный ключ метаданных манифеста «{key}»"
            )));
        }
    }
    if metadata.custom.get("format").map(String::as_str) != Some(COOK_MANIFEST_FORMAT) {
        return Err(manifest_invalid(format!(
            "формат манифеста должен быть «{COOK_MANIFEST_FORMAT}»"
        )));
    }
    if metadata.custom.get("schema").map(String::as_str) != Some(COOK_MANIFEST_SCHEMA) {
        return Err(manifest_invalid(format!(
            "схема манифеста должна быть «{COOK_MANIFEST_SCHEMA}»"
        )));
    }
    Ok(())
}

struct ParsedManifestHeader {
    project_id: String,
    entry_count: usize,
    total_bytes: usize,
    stored_bytes: usize,
    compressed_entries: usize,
}

fn parse_manifest_header(node: &OgonNode) -> Result<ParsedManifestHeader, VerifyError> {
    check_manifest_keys(
        &node.attributes,
        &[
            "cook_version",
            "project_id",
            "hash_algorithm",
            "entry_count",
            "total_bytes",
            "stored_bytes",
            "compressed_entries",
            "excluded_dirs",
            "entries",
        ],
        "узел manifest",
    )?;
    match node.attributes.get("cook_version") {
        Some(OgonValue::Int(value)) if *value == i64::from(COOK_VERSION) => {}
        _ => {
            return Err(manifest_invalid(format!(
                "неподдерживаемая версия манифеста cook (ожидается {COOK_VERSION})"
            )));
        }
    }
    let Some(project_id) = node
        .attributes
        .get("project_id")
        .and_then(OgonValue::as_str)
    else {
        return Err(manifest_invalid("поле project_id должно быть строкой"));
    };
    if project_id.is_empty() {
        return Err(manifest_invalid("поле project_id не должно быть пустым"));
    }
    if node
        .attributes
        .get("hash_algorithm")
        .and_then(OgonValue::as_str)
        != Some("fnv1a64")
    {
        return Err(manifest_invalid(
            "поле hash_algorithm должно быть «fnv1a64»",
        ));
    }
    let entry_count = manifest_uint(&node.attributes, "entry_count")?;
    let total_bytes = manifest_uint(&node.attributes, "total_bytes")?;
    let stored_bytes = manifest_uint(&node.attributes, "stored_bytes")?;
    let compressed_entries = manifest_uint(&node.attributes, "compressed_entries")?;
    let Some(OgonValue::Array(excluded_dirs)) = node.attributes.get("excluded_dirs") else {
        return Err(manifest_invalid("поле excluded_dirs должно быть массивом"));
    };
    let excluded_matches = excluded_dirs.len() == COOK_EXCLUDED_DIRS.len()
        && excluded_dirs
            .iter()
            .zip(COOK_EXCLUDED_DIRS)
            .all(|(value, expected)| value.as_str() == Some(expected));
    if !excluded_matches {
        return Err(manifest_invalid("неверный список excluded_dirs манифеста"));
    }
    Ok(ParsedManifestHeader {
        project_id: project_id.to_owned(),
        entry_count,
        total_bytes,
        stored_bytes,
        compressed_entries,
    })
}

fn parse_manifest_entry_fields(
    path: &str,
    object: &BTreeMap<String, OgonValue>,
) -> Result<ParsedManifestEntry, VerifyError> {
    let size = manifest_uint(object, "size")?;
    let stored_size = manifest_uint(object, "stored_size")?;
    let compressed = match object.get("compressed") {
        Some(OgonValue::Bool(value)) => *value,
        _ => {
            return Err(manifest_invalid(format!(
                "запись манифеста {path}: compressed должен быть bool"
            )));
        }
    };
    if compressed {
        if stored_size >= size {
            return Err(manifest_invalid(format!(
                "запись манифеста {path}: сжатый размер должен быть меньше исходного"
            )));
        }
    } else if stored_size != size {
        return Err(manifest_invalid(format!(
            "запись манифеста {path}: для несжатой записи stored_size должен равняться size"
        )));
    }
    let Some(hash) = object.get("hash").and_then(OgonValue::as_str) else {
        return Err(manifest_invalid(format!(
            "запись манифеста {path}: hash должен быть строкой"
        )));
    };
    if hash.len() != 16 || !hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(manifest_invalid(format!(
            "запись манифеста {path}: hash должен быть 16-значным hex"
        )));
    }
    Ok(ParsedManifestEntry {
        size,
        stored_size,
        compressed,
        hash: hash.to_owned(),
    })
}

fn parse_manifest_entry(
    index: usize,
    entry: &OgonValue,
    limits: &CookLimits,
) -> Result<(String, ParsedManifestEntry), VerifyError> {
    let Some(object) = entry.as_object() else {
        return Err(manifest_invalid(format!(
            "запись манифеста #{index} должна быть объектом"
        )));
    };
    check_manifest_keys(
        object,
        &["path", "kind", "size", "stored_size", "compressed", "hash"],
        "запись манифеста",
    )?;
    let Some(path) = object.get("path").and_then(OgonValue::as_str) else {
        return Err(manifest_invalid(format!(
            "запись манифеста #{index}: path должен быть строкой"
        )));
    };
    if path == COOK_MANIFEST_NAME {
        return Err(manifest_invalid("манифест не должен перечислять сам себя"));
    }
    validate_verify_name(path, limits)?;
    let Some(kind) = object.get("kind").and_then(OgonValue::as_str) else {
        return Err(manifest_invalid(format!(
            "запись манифеста {path}: kind должен быть строкой"
        )));
    };
    let expected_kind = cook_file_kind(path);
    if kind != expected_kind {
        return Err(manifest_invalid(format!(
            "запись манифеста {path}: неверный kind «{kind}» (ожидается «{expected_kind}»)"
        )));
    }
    let parsed = parse_manifest_entry_fields(path, object)?;
    Ok((path.to_owned(), parsed))
}

fn parse_manifest_entries(
    node: &OgonNode,
    limits: &CookLimits,
) -> Result<BTreeMap<String, ParsedManifestEntry>, VerifyError> {
    let Some(OgonValue::Array(entries)) = node.attributes.get("entries") else {
        return Err(manifest_invalid("поле entries должно быть массивом"));
    };
    let mut parsed_entries = BTreeMap::new();
    for (index, entry) in entries.iter().enumerate() {
        let (path, parsed) = parse_manifest_entry(index, entry, limits)?;
        if parsed_entries.insert(path.clone(), parsed).is_some() {
            return Err(manifest_invalid(format!(
                "повторяющаяся запись манифеста: {path}"
            )));
        }
    }
    if !parsed_entries.contains_key(COOK_PROJECT_MANIFEST) {
        return Err(manifest_invalid("манифест не содержит project.ogon"));
    }
    if parsed_entries.len() <= 1 {
        return Err(manifest_invalid(
            "манифест не содержит файлов содержимого проекта",
        ));
    }
    Ok(parsed_entries)
}

fn parse_manifest_node(
    node: &OgonNode,
    limits: &CookLimits,
) -> Result<ParsedCookManifest, VerifyError> {
    if node.type_name != COOK_MANIFEST_NODE_TYPE || node.id != COOK_MANIFEST_NODE_ID {
        return Err(manifest_invalid(format!(
            "ожидался узел @{COOK_MANIFEST_NODE_TYPE} {COOK_MANIFEST_NODE_ID}, найден @{} {}",
            node.type_name, node.id
        )));
    }
    if !node.tags.is_empty() {
        return Err(manifest_invalid("узел манифеста не должен иметь тегов"));
    }
    let header = parse_manifest_header(node)?;
    let entries = parse_manifest_entries(node, limits)?;
    Ok(ParsedCookManifest {
        project_id: header.project_id,
        entry_count: header.entry_count,
        total_bytes: header.total_bytes,
        stored_bytes: header.stored_bytes,
        compressed_entries: header.compressed_entries,
        entries,
    })
}

fn parse_cook_manifest(
    bytes: &[u8],
    limits: &CookLimits,
) -> Result<ParsedCookManifest, VerifyError> {
    let max_manifest = VERIFY_MAX_MANIFEST_BYTES.min(limits.max_file_bytes);
    if bytes.len() > max_manifest {
        return Err(verify_limit(
            "размер манифеста",
            COOK_MANIFEST_NAME,
            max_manifest,
            bytes.len(),
        ));
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|error| manifest_invalid(format!("манифест не является UTF-8: {error}")))?;
    let trimmed = text.strip_prefix('\u{feff}').unwrap_or(text).trim_start();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return Err(manifest_invalid(
            "манифест cook должен быть в формате OGON: JSON отвергнут",
        ));
    }
    if !trimmed.starts_with("#!ogon") {
        return Err(manifest_invalid("ожидался заголовок #!ogon манифеста cook"));
    }
    let document =
        OgonDocument::parse(text).map_err(|error| VerifyError::ManifestOgon { error })?;
    validate_manifest_metadata(&document.metadata)?;
    if !document.schemas.is_empty()
        || !document.graph.data_blocks.is_empty()
        || !document.graph.tables.is_empty()
        || !document.graph.templates.is_empty()
        || !document.graph.edges.is_empty()
    {
        return Err(manifest_invalid(
            "недопустимые посторонние блоки/связи в манифесте cook",
        ));
    }
    if document.graph.nodes.len() != 1 {
        return Err(manifest_invalid(
            "манифест cook должен содержать ровно один узел manifest",
        ));
    }
    let Some(node) = document.graph.nodes.first() else {
        return Err(manifest_invalid("манифест cook не содержит узел manifest"));
    };
    parse_manifest_node(node, limits)
}

fn validate_verified_project_names(
    reader: &PackReader,
    manifest: &ParsedCookManifest,
    limits: &CookLimits,
) -> Result<(), VerifyError> {
    let project_names: Vec<&str> = reader
        .names()
        .filter(|name| *name != COOK_MANIFEST_NAME)
        .collect();
    if project_names.len() > limits.max_files {
        let offending = project_names
            .get(limits.max_files)
            .copied()
            .unwrap_or(COOK_PROJECT_MANIFEST);
        return Err(verify_limit(
            "файлов",
            offending,
            limits.max_files,
            project_names.len(),
        ));
    }
    let mut logical_total = 0usize;
    for name in &project_names {
        validate_verify_name(name, limits)?;
        let Some(size) = reader.size(name) else {
            return Err(VerifyError::EntryMissing {
                name: (*name).to_owned(),
            });
        };
        if size > limits.max_file_bytes {
            return Err(verify_limit(
                "размер файла",
                *name,
                limits.max_file_bytes,
                size,
            ));
        }
        let next_total = logical_total.checked_add(size).ok_or_else(|| {
            verify_limit(
                "суммарный размер",
                *name,
                limits.max_total_bytes,
                usize::MAX,
            )
        })?;
        if next_total > limits.max_total_bytes {
            return Err(verify_limit(
                "суммарный размер",
                *name,
                limits.max_total_bytes,
                next_total,
            ));
        }
        logical_total = next_total;
    }
    for name in &project_names {
        if !manifest.entries.contains_key(*name) {
            return Err(VerifyError::EntryExtra {
                name: (*name).to_owned(),
            });
        }
    }
    for name in manifest.entries.keys() {
        if name == COOK_MANIFEST_NAME || !reader.contains(name) {
            return Err(VerifyError::EntryMissing { name: name.clone() });
        }
    }
    Ok(())
}

fn verify_manifest_entry(
    reader: &PackReader,
    name: &str,
    expected: &ParsedManifestEntry,
) -> Result<(usize, usize, bool), VerifyError> {
    let Some(kind) = reader.kind(name) else {
        return Err(VerifyError::EntryMissing {
            name: name.to_owned(),
        });
    };
    if kind != PackKind::Blob {
        return Err(VerifyError::KindMismatch {
            name: name.to_owned(),
            expected: "blob",
            actual: kind,
        });
    }
    let data = reader.read_blob(name)?;
    let actual_size = data.len();
    if expected.size != actual_size {
        return Err(VerifyError::SizeMismatch {
            name: name.to_owned(),
            manifest: expected.size,
            actual: actual_size,
        });
    }
    let Some(actual_compressed) = reader.is_compressed(name) else {
        return Err(VerifyError::EntryMissing {
            name: name.to_owned(),
        });
    };
    if expected.compressed != actual_compressed {
        return Err(VerifyError::CompressionMismatch {
            name: name.to_owned(),
            manifest: expected.compressed,
            actual: actual_compressed,
        });
    }
    let Some(actual_stored) = reader.stored_size(name) else {
        return Err(VerifyError::EntryMissing {
            name: name.to_owned(),
        });
    };
    if expected.stored_size != actual_stored {
        return Err(VerifyError::StoredSizeMismatch {
            name: name.to_owned(),
            manifest: expected.stored_size,
            actual: actual_stored,
        });
    }
    let actual_hash = fnv1a64_hex(data);
    if expected.hash != actual_hash {
        return Err(VerifyError::HashMismatch {
            name: name.to_owned(),
            expected: expected.hash.clone(),
            actual: actual_hash,
        });
    }
    Ok((actual_size, actual_stored, actual_compressed))
}

fn verify_manifest_totals(
    manifest: &ParsedCookManifest,
    entries_checked: usize,
    bytes_total: usize,
    stored_total: usize,
    compressed_total: usize,
) -> Result<(), VerifyError> {
    if manifest.entry_count != entries_checked {
        return Err(VerifyError::CountMismatch {
            field: "entry_count",
            manifest: manifest.entry_count,
            actual: entries_checked,
        });
    }
    if manifest.total_bytes != bytes_total {
        return Err(VerifyError::CountMismatch {
            field: "total_bytes",
            manifest: manifest.total_bytes,
            actual: bytes_total,
        });
    }
    if manifest.stored_bytes != stored_total {
        return Err(VerifyError::CountMismatch {
            field: "stored_bytes",
            manifest: manifest.stored_bytes,
            actual: stored_total,
        });
    }
    if manifest.compressed_entries != compressed_total {
        return Err(VerifyError::CountMismatch {
            field: "compressed_entries",
            manifest: manifest.compressed_entries,
            actual: compressed_total,
        });
    }
    Ok(())
}

fn verify_reader(
    reader: &PackReader,
    limits: &CookLimits,
) -> Result<PackVerifyReport, VerifyError> {
    if !reader.contains(COOK_PROJECT_MANIFEST) {
        return Err(VerifyError::ProjectMissing);
    }
    if !reader.contains(COOK_MANIFEST_NAME) {
        return Err(VerifyError::ManifestMissing);
    }
    let Some(project_kind) = reader.kind(COOK_PROJECT_MANIFEST) else {
        return Err(VerifyError::ProjectMissing);
    };
    if project_kind != PackKind::Blob {
        return Err(VerifyError::KindMismatch {
            name: COOK_PROJECT_MANIFEST.to_owned(),
            expected: "blob",
            actual: project_kind,
        });
    }
    let project_bytes = reader.read_blob(COOK_PROJECT_MANIFEST)?;
    let project_id = validate_project_ogon(COOK_PROJECT_MANIFEST, project_bytes)
        .map_err(VerifyError::Project)?;
    let Some(manifest_kind) = reader.kind(COOK_MANIFEST_NAME) else {
        return Err(VerifyError::ManifestMissing);
    };
    if manifest_kind != PackKind::Blob {
        return Err(VerifyError::KindMismatch {
            name: COOK_MANIFEST_NAME.to_owned(),
            expected: "blob",
            actual: manifest_kind,
        });
    }
    let manifest_bytes = reader.read_blob(COOK_MANIFEST_NAME)?;
    let manifest = parse_cook_manifest(manifest_bytes, limits)?;
    if manifest.project_id != project_id {
        return Err(VerifyError::ProjectIdMismatch {
            manifest: manifest.project_id,
            project: project_id,
        });
    }
    validate_verified_project_names(reader, &manifest, limits)?;
    let mut entries_checked = 0usize;
    let mut bytes_total = 0usize;
    let mut stored_total = 0usize;
    let mut compressed_total = 0usize;
    for (name, expected) in &manifest.entries {
        let (size, stored, compressed) = verify_manifest_entry(reader, name, expected)?;
        entries_checked += 1;
        if compressed {
            compressed_total += 1;
        }
        bytes_total = bytes_total.checked_add(size).ok_or_else(|| {
            verify_limit("суммарный размер", name, limits.max_total_bytes, usize::MAX)
        })?;
        stored_total = stored_total
            .checked_add(stored)
            .ok_or_else(|| verify_limit("суммарный размер", name, usize::MAX, usize::MAX))?;
    }
    verify_manifest_totals(
        &manifest,
        entries_checked,
        bytes_total,
        stored_total,
        compressed_total,
    )?;
    Ok(PackVerifyReport {
        entries_checked,
        bytes: bytes_total,
        stored_bytes: stored_total,
        compressed_entries: compressed_total,
        manifest_ok: true,
        manifest_hash: fnv1a64(manifest_bytes),
        project_id,
    })
}

/// Verify a cooked `.3pak` archive provided as bytes.
///
/// The archive is parsed through [`PackReader`] (magic, version, flags,
/// checked lengths, `3LZ1` decompression limits, CRC-32 and aggregate size
/// limits). Verification then requires `project.ogon` and `cook/manifest.ogon`,
/// validates `project.ogon` with the cook OGON schema, parses the manifest
/// strictly, and compares its entry list, kinds, logical sizes, stored sizes,
/// compression flags, hashes and aggregate counters against the decompressed
/// archive entries using default [`CookLimits`].
pub fn verify_pack(bytes: &[u8]) -> Result<PackVerifyReport, VerifyError> {
    verify_pack_with_limits(bytes, &CookLimits::default())
}

/// Verify a cooked `.3pak` archive from bytes using explicit [`CookLimits`].
pub fn verify_pack_with_limits(
    bytes: &[u8],
    limits: &CookLimits,
) -> Result<PackVerifyReport, VerifyError> {
    let reader = PackReader::from_bytes(bytes)?;
    verify_reader(&reader, limits)
}

/// Load and verify a cooked `.3pak` archive from a file.
///
/// The file size is checked against the pack limit before reading. All other
/// checks match [`verify_pack`]; filesystem failures surface as
/// [`VerifyError::Pack`] wrapping [`PackError::Io`].
pub fn verify_pack_file(path: impl AsRef<Path>) -> Result<PackVerifyReport, VerifyError> {
    verify_pack_file_with_limits(path, &CookLimits::default())
}

/// Load and verify a cooked `.3pak` archive from a file using explicit
/// [`CookLimits`].
pub fn verify_pack_file_with_limits(
    path: impl AsRef<Path>,
    limits: &CookLimits,
) -> Result<PackVerifyReport, VerifyError> {
    let reader = PackReader::load_from_file(path)?;
    verify_reader(&reader, limits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::Vertex3;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    fn sample_texture() -> TextureAsset {
        TextureAsset::new(2, 1, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap()
    }
    fn sample_mesh() -> MeshAsset {
        MeshAsset::new(
            vec![
                Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
            ],
            vec![0, 1, 0],
        )
        .unwrap()
    }

    #[test]
    fn builds_deterministic_pack_and_round_trips_entries() {
        let mut first = PackWriter::new();
        first.add_blob("b/data.bin", vec![9, 8, 7]).unwrap();
        first.add_texture("tex/checker", &sample_texture()).unwrap();
        first.add_mesh("mesh/quad", &sample_mesh()).unwrap();
        let bytes = first.build().unwrap();

        let mut reverse = PackWriter::new();
        reverse.add_mesh("mesh/quad", &sample_mesh()).unwrap();
        reverse
            .add_texture("tex/checker", &sample_texture())
            .unwrap();
        reverse.add_blob("b/data.bin", vec![9, 8, 7]).unwrap();
        assert_eq!(bytes, reverse.build().unwrap());

        let reader = PackReader::from_bytes(&bytes).unwrap();
        assert_eq!(reader.len(), 3);
        assert_eq!(
            reader.names().collect::<Vec<_>>(),
            vec!["b/data.bin", "mesh/quad", "tex/checker"]
        );
        assert_eq!(reader.read_blob("b/data.bin").unwrap(), &[9, 8, 7]);
        assert_eq!(
            reader.read_texture("tex/checker").unwrap(),
            sample_texture()
        );
        assert_eq!(reader.read_mesh("mesh/quad").unwrap(), sample_mesh());
        assert_eq!(reader.kind("mesh/quad"), Some(PackKind::Mesh));
        assert!(reader.contains("tex/checker"));
    }

    #[test]
    fn rejects_invalid_entries_and_names() {
        let mut writer = PackWriter::new();
        assert!(matches!(
            writer.add_blob("", vec![]),
            Err(PackError::InvalidName)
        ));
        assert!(matches!(
            writer.add_blob("bad\0name", vec![]),
            Err(PackError::InvalidName)
        ));
        let long = "x".repeat(MAX_NAME_BYTES + 1);
        assert!(matches!(
            writer.add_blob(&long, vec![]),
            Err(PackError::InvalidName)
        ));
        writer.add_blob("a", vec![1]).unwrap();
        assert!(matches!(
            writer.add_blob("a", vec![2]),
            Err(PackError::DuplicateEntry)
        ));
        let reader = PackReader::from_bytes(&writer.build().unwrap()).unwrap();
        assert!(matches!(
            reader.read_texture("a"),
            Err(PackError::WrongKind {
                expected: PackKind::Texture,
                ..
            })
        ));
        assert!(matches!(
            reader.read_blob("missing"),
            Err(PackError::EntryNotFound(_))
        ));
        assert!(matches!(
            reader.read_mesh("a"),
            Err(PackError::WrongKind { .. })
        ));
    }

    #[test]
    fn detects_corruption_truncation_and_bad_versions() {
        let mut writer = PackWriter::new();
        writer.add_blob("data", vec![1, 2, 3, 4]).unwrap();
        let bytes = writer.build().unwrap();
        let mut corrupt = bytes.clone();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0xff;
        assert!(matches!(
            PackReader::from_bytes(&corrupt),
            Err(PackError::ChecksumMismatch(_))
        ));
        assert!(matches!(
            PackReader::from_bytes(&bytes[..bytes.len() - 1]),
            Err(PackError::InvalidFormat)
        ));
        assert!(matches!(
            PackReader::from_bytes(&bytes[..6]),
            Err(PackError::InvalidFormat)
        ));
        let mut versioned = bytes.clone();
        versioned[4..8].copy_from_slice(&99_u32.to_le_bytes());
        assert!(matches!(
            PackReader::from_bytes(&versioned),
            Err(PackError::UnsupportedVersion(99))
        ));
        let mut trailing = bytes;
        trailing.push(0);
        assert!(matches!(
            PackReader::from_bytes(&trailing),
            Err(PackError::InvalidFormat)
        ));
    }

    #[test]
    fn writes_and_loads_pack_file() {
        let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "threetone-pack-test-{}-{id}.3pak",
            std::process::id()
        ));
        let mut writer = PackWriter::new();
        writer.add_texture("t", &sample_texture()).unwrap();
        writer.write_to_file(&path).unwrap();
        let reader = PackReader::load_from_file(&path).unwrap();
        assert_eq!(reader.read_texture("t").unwrap(), sample_texture());
        let _ = fs::remove_file(&path);
        assert!(matches!(
            PackReader::load_from_file(&path),
            Err(PackError::Io(_))
        ));
    }

    fn lcg_bytes(seed: u32, len: usize) -> Vec<u8> {
        let mut state = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            out.push((state >> 24) as u8);
        }
        out
    }

    fn v1_fixture(name: &str, kind: PackKind, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(PACK_MAGIC);
        out.extend_from_slice(&PACK_VERSION_V1.to_le_bytes());
        out.extend_from_slice(&1_u32.to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.push(kind.tag());
        out.push(0);
        out.extend_from_slice(&crc32(data).to_le_bytes());
        out.extend_from_slice(&(data.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);
        out
    }

    fn v2_fixture(
        name: &str,
        kind: PackKind,
        flags: u8,
        crc: u32,
        stored: &[u8],
        logical_len: u64,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(PACK_MAGIC);
        out.extend_from_slice(&PACK_VERSION_V2.to_le_bytes());
        out.extend_from_slice(&1_u32.to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.push(kind.tag());
        out.push(flags);
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(stored.len() as u64).to_le_bytes());
        out.extend_from_slice(&logical_len.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(stored);
        out
    }

    #[test]
    fn compresses_entries_with_3lz1_and_round_trips() {
        let blob = vec![b'a'; 8_192];
        let texture = TextureAsset::new(32, 32, vec![7_u8; 32 * 32 * 4]).unwrap();
        let vertices = vec![Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]); 512];
        let mesh = MeshAsset::new(vertices, vec![0_u32; 1_536]).unwrap();

        let mut writer = PackWriter::new();
        writer
            .add_blob_with_compression("blob/repeat", blob.clone(), PackCompression::Lz)
            .unwrap();
        writer
            .add_texture_with_compression("tex/repeat", &texture, PackCompression::Lz)
            .unwrap();
        writer
            .add_mesh_with_compression("mesh/repeat", &mesh, PackCompression::Lz)
            .unwrap();
        let bytes = writer.build().unwrap();
        assert_eq!(&bytes[..4], PACK_MAGIC);
        assert_eq!(
            u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            PACK_VERSION_V2
        );
        assert!(bytes.len() < blob.len());

        let reader = PackReader::from_bytes(&bytes).unwrap();
        assert_eq!(reader.len(), 3);
        assert_eq!(reader.read_blob("blob/repeat").unwrap(), blob.as_slice());
        assert_eq!(reader.read_texture("tex/repeat").unwrap(), texture);
        assert_eq!(reader.read_mesh("mesh/repeat").unwrap(), mesh);
        assert_eq!(reader.size("blob/repeat"), Some(blob.len()));
        assert_eq!(reader.is_compressed("blob/repeat"), Some(true));
        assert_eq!(reader.is_compressed("tex/repeat"), Some(true));
        assert_eq!(reader.is_compressed("mesh/repeat"), Some(true));
        assert_eq!(reader.is_compressed("missing"), None);

        let mut reverse = PackWriter::new();
        reverse
            .add_mesh_with_compression("mesh/repeat", &mesh, PackCompression::Lz)
            .unwrap();
        reverse
            .add_texture_with_compression("tex/repeat", &texture, PackCompression::Lz)
            .unwrap();
        reverse
            .add_blob_with_compression("blob/repeat", blob.clone(), PackCompression::Lz)
            .unwrap();
        assert_eq!(bytes, reverse.build().unwrap());
    }

    #[test]
    fn falls_back_to_raw_when_lz_does_not_shrink() {
        let random = lcg_bytes(0x1357_9bdf, 4_096);
        let mut writer = PackWriter::new();
        writer
            .add_blob_with_compression("random", random.clone(), PackCompression::Lz)
            .unwrap();
        let bytes = writer.build().unwrap();
        assert_eq!(
            u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            PACK_VERSION_V1
        );
        let reader = PackReader::from_bytes(&bytes).unwrap();
        assert_eq!(reader.read_blob("random").unwrap(), random.as_slice());
        assert_eq!(reader.is_compressed("random"), Some(false));

        let mut mixed = PackWriter::new();
        mixed
            .add_blob_with_compression("random", random.clone(), PackCompression::Lz)
            .unwrap();
        mixed
            .add_blob_with_compression("repeat", vec![9_u8; 4_096], PackCompression::Lz)
            .unwrap();
        mixed.add_blob("plain", vec![1, 2, 3]).unwrap();
        let mixed_bytes = mixed.build().unwrap();
        assert_eq!(
            u32::from_le_bytes(mixed_bytes[4..8].try_into().unwrap()),
            PACK_VERSION_V2
        );
        let reader = PackReader::from_bytes(&mixed_bytes).unwrap();
        assert_eq!(reader.is_compressed("random"), Some(false));
        assert_eq!(reader.is_compressed("repeat"), Some(true));
        assert_eq!(reader.is_compressed("plain"), Some(false));
        assert_eq!(reader.read_blob("random").unwrap(), random.as_slice());
        assert_eq!(reader.read_blob("repeat").unwrap(), vec![9_u8; 4_096]);
        assert_eq!(reader.read_blob("plain").unwrap(), &[1, 2, 3]);
    }

    #[test]
    fn reads_legacy_v1_archives() {
        let data = b"legacy 3PAK payload legacy 3PAK payload".to_vec();
        let bytes = v1_fixture("legacy/blob", PackKind::Blob, &data);
        assert_eq!(
            u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            PACK_VERSION_V1
        );
        let reader = PackReader::from_bytes(&bytes).unwrap();
        assert_eq!(reader.read_blob("legacy/blob").unwrap(), data.as_slice());
        assert_eq!(reader.is_compressed("legacy/blob"), Some(false));
        assert_eq!(reader.size("legacy/blob"), Some(data.len()));

        let plain_v2 = v2_fixture("raw", PackKind::Blob, 0, crc32(b"abc"), b"abc", 3);
        let reader = PackReader::from_bytes(&plain_v2).unwrap();
        assert_eq!(reader.read_blob("raw").unwrap(), b"abc");
        assert_eq!(reader.is_compressed("raw"), Some(false));
    }

    #[test]
    fn rejects_corrupt_version_2_entries() {
        let payload_data = vec![b'z'; 4_096];
        let mut writer = PackWriter::new();
        writer
            .add_blob_with_compression("data", payload_data.clone(), PackCompression::Lz)
            .unwrap();
        let valid = writer.build().unwrap();
        let entry = 12_usize;
        let payload_start = entry + V2_ENTRY_HEADER_BYTES + "data".len();
        assert_eq!(
            u32::from_le_bytes(valid[4..8].try_into().unwrap()),
            PACK_VERSION_V2
        );

        let mut unknown_flags = valid.clone();
        unknown_flags[entry + 3] = 0x02;
        assert!(matches!(
            PackReader::from_bytes(&unknown_flags),
            Err(PackError::InvalidFormat)
        ));

        let mut raw_length_mismatch = valid.clone();
        raw_length_mismatch[entry + 3] = 0;
        assert!(matches!(
            PackReader::from_bytes(&raw_length_mismatch),
            Err(PackError::InvalidFormat)
        ));

        let mut bad_magic = valid.clone();
        bad_magic[payload_start] = b'X';
        assert!(matches!(
            PackReader::from_bytes(&bad_magic),
            Err(PackError::Compression(CompressError::InvalidMagic))
        ));

        let mut bad_crc = valid.clone();
        bad_crc[entry + 4] ^= 0x01;
        assert!(matches!(
            PackReader::from_bytes(&bad_crc),
            Err(PackError::ChecksumMismatch(name)) if name == "data"
        ));

        let mut shorter_logical = valid.clone();
        shorter_logical[entry + 16..entry + 24]
            .copy_from_slice(&((payload_data.len() - 1) as u64).to_le_bytes());
        assert!(matches!(
            PackReader::from_bytes(&shorter_logical),
            Err(PackError::Compression(CompressError::OutputLimitExceeded))
        ));

        let mut longer_logical = valid.clone();
        longer_logical[entry + 16..entry + 24]
            .copy_from_slice(&((payload_data.len() + 1) as u64).to_le_bytes());
        assert!(matches!(
            PackReader::from_bytes(&longer_logical),
            Err(PackError::InvalidFormat)
        ));

        let mut huge_logical = valid.clone();
        huge_logical[entry + 16..entry + 24]
            .copy_from_slice(&((compress::MAX_DECOMPRESSED_BYTES as u64) + 1).to_le_bytes());
        assert!(matches!(
            PackReader::from_bytes(&huge_logical),
            Err(PackError::SizeLimit)
        ));

        let mut huge_stored = valid.clone();
        huge_stored[entry + 8..entry + 16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            PackReader::from_bytes(&huge_stored),
            Err(PackError::SizeLimit)
        ));

        assert!(matches!(
            PackReader::from_bytes(&valid[..valid.len() - 1]),
            Err(PackError::InvalidFormat)
        ));
        let mut trailing = valid;
        trailing.push(0);
        assert!(matches!(
            PackReader::from_bytes(&trailing),
            Err(PackError::InvalidFormat)
        ));
    }

    #[test]
    fn rejects_decompression_bombs_and_size_limit_violations() {
        let mut bomb_payload = Vec::new();
        bomb_payload.extend_from_slice(b"3LZ1");
        bomb_payload.push(1);
        bomb_payload.extend_from_slice(&2_000_000_000_u64.to_le_bytes());
        let bomb = v2_fixture(
            "bomb",
            PackKind::Blob,
            PACK_FLAG_COMPRESSED,
            0,
            &bomb_payload,
            1_000_000,
        );
        assert!(matches!(
            PackReader::from_bytes(&bomb),
            Err(PackError::Compression(CompressError::OutputLimitExceeded))
        ));

        let huge_logical = v2_fixture(
            "huge",
            PackKind::Blob,
            PACK_FLAG_COMPRESSED,
            0,
            &bomb_payload,
            compress::MAX_DECOMPRESSED_BYTES as u64 + 1,
        );
        assert!(matches!(
            PackReader::from_bytes(&huge_logical),
            Err(PackError::SizeLimit)
        ));

        let huge_logical_over_pack = v2_fixture(
            "huge",
            PackKind::Blob,
            PACK_FLAG_COMPRESSED,
            0,
            &bomb_payload,
            u64::MAX,
        );
        assert!(matches!(
            PackReader::from_bytes(&huge_logical_over_pack),
            Err(PackError::SizeLimit)
        ));

        let raw_mismatch = v2_fixture("raw", PackKind::Blob, 0, crc32(b"abc"), b"abc", 4);
        assert!(matches!(
            PackReader::from_bytes(&raw_mismatch),
            Err(PackError::InvalidFormat)
        ));

        let unknown_flags = v2_fixture("raw", PackKind::Blob, 0x80, crc32(b"abc"), b"abc", 3);
        assert!(matches!(
            PackReader::from_bytes(&unknown_flags),
            Err(PackError::InvalidFormat)
        ));

        let mut total = MAX_PACK_BYTES - 10;
        assert!(accumulate_decoded_bytes(&mut total, 10).is_ok());
        assert_eq!(total, MAX_PACK_BYTES);
        assert!(matches!(
            accumulate_decoded_bytes(&mut total, 1),
            Err(PackError::SizeLimit)
        ));
        assert_eq!(total, MAX_PACK_BYTES);

        let mut overflowing_total = usize::MAX;
        assert!(matches!(
            accumulate_decoded_bytes(&mut overflowing_total, 1),
            Err(PackError::SizeLimit)
        ));
        assert_eq!(overflowing_total, usize::MAX);
    }

    #[test]
    fn compression_error_wraps_codec_errors() {
        let error = PackError::from(CompressError::InvalidMagic);
        assert!(matches!(
            error,
            PackError::Compression(CompressError::InvalidMagic)
        ));
        assert!(error.to_string().contains("сжатия"));
        let source = std::error::Error::source(&error);
        assert!(source.is_some());
    }

    struct TempDir {
        path: std::path::PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "threetone-cook-test-{}-{id}-{label}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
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

    fn project_ogon_text() -> String {
        let mut custom = BTreeMap::new();
        custom.insert("format".to_owned(), COOK_PROJECT_FORMAT.to_owned());
        custom.insert("schema".to_owned(), COOK_PROJECT_SCHEMA.to_owned());
        let metadata = OgonMetadata {
            version: Some(OGON_VERSION.to_owned()),
            author: None,
            description: None,
            custom,
        };
        let mut node = OgonNode::new(COOK_PROJECT_NODE_TYPE, COOK_PROJECT_NODE_ID);
        node.attributes
            .insert("schema".to_owned(), OgonValue::Int(1));
        node.attributes
            .insert("language".to_owned(), OgonValue::String("ru".to_owned()));
        node.attributes
            .insert("theme".to_owned(), OgonValue::String("dark".to_owned()));
        node.attributes.insert(
            "workspace".to_owned(),
            OgonValue::String("scene".to_owned()),
        );
        node.attributes
            .insert("bottom_collapsed".to_owned(), OgonValue::Bool(false));
        node.attributes
            .insert("dock".to_owned(), OgonValue::Object(BTreeMap::new()));
        node.attributes
            .insert("workspaces".to_owned(), OgonValue::Object(BTreeMap::new()));
        node.attributes
            .insert("viewport".to_owned(), OgonValue::Object(BTreeMap::new()));
        let mut graph = OgonGraph::new();
        graph.add_node(node).unwrap();
        OgonDocument::from_graph(graph, metadata).to_ogon().unwrap()
    }

    fn write_project_file(root: &Path, relative: &str, bytes: &[u8]) {
        let path = root.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, bytes).unwrap();
    }

    fn find_temp_files(dir: &Path) -> Vec<String> {
        let mut found = Vec::new();
        let Ok(read_dir) = fs::read_dir(dir) else {
            return found;
        };
        for entry in read_dir.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.contains(".tmp-") || name.contains(".bak-") {
                found.push(name);
            }
        }
        found
    }

    #[cfg(unix)]
    fn create_file_symlink(target: &Path, link: &Path) -> std::io::Result<()> {
        std::os::unix::fs::symlink(target, link)
    }

    #[cfg(windows)]
    fn create_file_symlink(target: &Path, link: &Path) -> std::io::Result<()> {
        std::os::windows::fs::symlink_file(target, link)
    }

    #[cfg(not(any(unix, windows)))]
    fn create_file_symlink(_target: &Path, _link: &Path) -> std::io::Result<()> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "symlinks unsupported",
        ))
    }

    fn cook_project_fixture(root: &Path) -> (String, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let project_text = project_ogon_text();
        write_project_file(root, COOK_PROJECT_MANIFEST, project_text.as_bytes());
        let texture = vec![0_u8, 1, 2, 3, 255];
        let nested = b"nested payload".to_vec();
        let scene = b"#!ogon version 1.0\n".to_vec();
        let script = b"print('hi')\n".to_vec();
        write_project_file(root, "assets/tex.png", &texture);
        write_project_file(root, "assets/sub/data.bin", &nested);
        write_project_file(root, "scenes/level.native.ogon", &scene);
        write_project_file(root, "scripts/story.ogon", &script);
        write_project_file(root, "saves/slot1.sav", b"save data");
        write_project_file(root, "unrelated.txt", b"ignored");
        (project_text, texture, nested, scene, script)
    }

    fn assert_cook_manifest(
        reader: &PackReader,
        report: &CookReport,
        expected_files: &[(&str, &[u8]); 5],
    ) {
        let manifest_bytes = reader.read_blob(COOK_MANIFEST_NAME).unwrap();
        assert_eq!(report.manifest_hash, fnv1a64(manifest_bytes));
        assert_eq!(
            report.manifest_hash_hex(),
            format!("{:016x}", report.manifest_hash)
        );
        let manifest_text = std::str::from_utf8(manifest_bytes).unwrap();
        assert!(manifest_text.starts_with("#!ogon version 1.0\n"));
        let document = OgonDocument::parse(manifest_text).unwrap();
        assert_eq!(document.metadata.version.as_deref(), Some(OGON_VERSION));
        assert_eq!(
            document.metadata.custom.get("format").map(String::as_str),
            Some(COOK_MANIFEST_FORMAT)
        );
        assert_eq!(
            document.metadata.custom.get("schema").map(String::as_str),
            Some(COOK_MANIFEST_SCHEMA)
        );
        let node = document.graph.node_by_id(COOK_MANIFEST_NODE_ID).unwrap();
        assert_eq!(node.type_name, COOK_MANIFEST_NODE_TYPE);
        assert_eq!(
            node.attributes.get("cook_version"),
            Some(&OgonValue::Int(i64::from(COOK_VERSION)))
        );
        assert_eq!(
            node.attributes.get("project_id"),
            Some(&OgonValue::String("project".to_owned()))
        );
        let entries = node.attributes.get("entries").unwrap().as_array().unwrap();
        assert_eq!(entries.len(), 5);
        let expected_kinds: [(&str, &str); 5] = [
            ("assets/sub/data.bin", "blob"),
            ("assets/tex.png", "texture"),
            ("project.ogon", "ogon"),
            ("scenes/level.native.ogon", "ogon"),
            ("scripts/story.ogon", "ogon"),
        ];
        for (index, entry) in entries.iter().enumerate() {
            let object = entry.as_object().unwrap();
            let (entry_path, kind) = expected_kinds[index];
            let data = expected_files[index].1;
            assert_eq!(
                object.get("path").and_then(OgonValue::as_str),
                Some(entry_path)
            );
            assert_eq!(object.get("kind").and_then(OgonValue::as_str), Some(kind));
            assert_eq!(
                object.get("size"),
                Some(&OgonValue::Int(i64::try_from(data.len()).unwrap()))
            );
            let expected_hash = format!("{:016x}", fnv1a64(data));
            assert_eq!(
                object.get("hash").and_then(OgonValue::as_str),
                Some(expected_hash.as_str())
            );
        }
    }

    #[test]
    fn cooks_project_deterministically_and_round_trips_files_and_manifest() {
        let project = TempDir::new("cook-ok");
        let root = project.path();
        let (project_text, texture, nested, scene, script) = cook_project_fixture(root);

        let (first, report) = cook_project_to_bytes(root).unwrap();
        let (second, second_report) = cook_project_to_bytes(root).unwrap();
        assert_eq!(first, second);
        assert_eq!(report, second_report);
        assert_eq!(report.entries, 6);
        assert_eq!(
            report.files,
            vec![
                "assets/sub/data.bin".to_owned(),
                "assets/tex.png".to_owned(),
                "project.ogon".to_owned(),
                "scenes/level.native.ogon".to_owned(),
                "scripts/story.ogon".to_owned(),
            ]
        );
        assert_eq!(
            report.bytes,
            project_text.len() + texture.len() + nested.len() + scene.len() + script.len()
        );
        assert_eq!(report.pack_bytes, first.len());
        assert_eq!(report.manifest_name, COOK_MANIFEST_NAME);

        let reader = PackReader::from_bytes(&first).unwrap();
        let expected_names = vec![
            "assets/sub/data.bin",
            "assets/tex.png",
            "cook/manifest.ogon",
            "project.ogon",
            "scenes/level.native.ogon",
            "scripts/story.ogon",
        ];
        assert_eq!(reader.names().collect::<Vec<_>>(), expected_names);
        assert!(!reader.contains("saves/slot1.sav"));
        assert!(!reader.contains("unrelated.txt"));
        let expected_files: [(&str, &[u8]); 5] = [
            ("assets/sub/data.bin", nested.as_slice()),
            ("assets/tex.png", texture.as_slice()),
            ("project.ogon", project_text.as_bytes()),
            ("scenes/level.native.ogon", scene.as_slice()),
            ("scripts/story.ogon", script.as_slice()),
        ];
        for (name, expected) in expected_files {
            assert_eq!(reader.kind(name), Some(PackKind::Blob));
            assert_eq!(reader.read_blob(name).unwrap(), expected);
        }

        assert_cook_manifest(&reader, &report, &expected_files);

        let out_dir = TempDir::new("cook-out");
        let out_path = out_dir.path().join("game.3pak");
        let file_report = cook_project(root, &out_path).unwrap();
        assert_eq!(file_report, report);
        assert_eq!(fs::read(&out_path).unwrap(), first);
    }

    #[test]
    fn rejects_missing_json_broken_and_invalid_project_manifests() {
        let missing = TempDir::new("cook-missing");
        assert!(matches!(
            cook_project_to_bytes(missing.path()),
            Err(CookError::ProjectManifestMissing { .. })
        ));

        let json = TempDir::new("cook-json");
        write_project_file(
            json.path(),
            COOK_PROJECT_MANIFEST,
            br#"{"format":"3tone.editor.project"}"#,
        );
        let error = cook_project_to_bytes(json.path()).unwrap_err();
        assert!(matches!(error, CookError::ProjectJsonRejected { .. }));
        assert!(error.to_string().contains("JSON"));

        let broken = TempDir::new("cook-broken");
        write_project_file(
            broken.path(),
            COOK_PROJECT_MANIFEST,
            b"#!ogon version 1.0\n@Project project (schema=\n",
        );
        let error = cook_project_to_bytes(broken.path()).unwrap_err();
        assert!(matches!(error, CookError::ProjectOgon { .. }));
        assert!(std::error::Error::source(&error).is_some());

        let not_ogon = TempDir::new("cook-not-ogon");
        write_project_file(not_ogon.path(), COOK_PROJECT_MANIFEST, b"not ogon\n");
        assert!(matches!(
            cook_project_to_bytes(not_ogon.path()),
            Err(CookError::ProjectInvalid { .. })
        ));

        let empty_manifest = TempDir::new("cook-empty-manifest");
        write_project_file(empty_manifest.path(), COOK_PROJECT_MANIFEST, b"");
        assert!(matches!(
            cook_project_to_bytes(empty_manifest.path()),
            Err(CookError::ProjectInvalid { .. })
        ));

        let bad_format = TempDir::new("cook-bad-format");
        let text = project_ogon_text().replace(COOK_PROJECT_FORMAT, "wrong.format");
        write_project_file(bad_format.path(), COOK_PROJECT_MANIFEST, text.as_bytes());
        let error = cook_project_to_bytes(bad_format.path()).unwrap_err();
        assert!(matches!(error, CookError::ProjectInvalid { .. }));
        assert!(error.to_string().contains("формат"));

        let bad_schema_attr = TempDir::new("cook-bad-schema");
        let text = project_ogon_text().replace("schema=1", "schema=2");
        assert_ne!(text, project_ogon_text());
        write_project_file(
            bad_schema_attr.path(),
            COOK_PROJECT_MANIFEST,
            text.as_bytes(),
        );
        assert!(matches!(
            cook_project_to_bytes(bad_schema_attr.path()),
            Err(CookError::ProjectInvalid { .. })
        ));
    }

    #[test]
    fn rejects_project_without_content_files() {
        let project = TempDir::new("cook-empty");
        write_project_file(
            project.path(),
            COOK_PROJECT_MANIFEST,
            project_ogon_text().as_bytes(),
        );
        let error = cook_project_to_bytes(project.path()).unwrap_err();
        assert!(matches!(error, CookError::EmptyProject { .. }));
        assert!(error.to_string().contains("пустой проект"));

        write_project_file(project.path(), "saves/slot.sav", b"save");
        let error = cook_project_to_bytes(project.path()).unwrap_err();
        assert!(matches!(error, CookError::EmptyProject { .. }));
    }

    #[test]
    fn rejects_unsafe_names_symlinks_and_duplicates() {
        let limits = CookLimits::default();
        assert!(matches!(
            validate_pack_name("../evil", &limits),
            Err(CookError::UnsafePath { .. })
        ));
        assert!(matches!(
            validate_pack_name("/etc/passwd", &limits),
            Err(CookError::UnsafePath { .. })
        ));
        assert!(matches!(
            validate_pack_name("assets//x", &limits),
            Err(CookError::UnsafePath { .. })
        ));
        assert!(matches!(
            validate_pack_name("", &limits),
            Err(CookError::UnsafePath { .. })
        ));
        assert!(matches!(
            validate_pack_name("assets\\x.bin", &limits),
            Err(CookError::UnsafePath { .. })
        ));
        assert!(validate_pack_name("assets/ok.png", &limits).is_ok());

        let mut files = BTreeMap::new();
        let mut total = 0usize;
        insert_cooked_file(
            "assets/a.bin".to_owned(),
            b"a".to_vec(),
            &limits,
            &mut files,
            &mut total,
        )
        .unwrap();
        let error = insert_cooked_file(
            "assets/a.bin".to_owned(),
            b"b".to_vec(),
            &limits,
            &mut files,
            &mut total,
        )
        .unwrap_err();
        assert!(matches!(error, CookError::DuplicatePath(name) if name == "assets/a.bin"));
        assert_eq!(total, 1);

        let project = TempDir::new("cook-symlink");
        let outside = TempDir::new("cook-outside");
        let outside_file = outside.path().join("secret.txt");
        fs::write(&outside_file, b"outside secret").unwrap();
        write_project_file(
            project.path(),
            COOK_PROJECT_MANIFEST,
            project_ogon_text().as_bytes(),
        );
        fs::create_dir_all(project.path().join("assets")).unwrap();
        let link = project.path().join("assets").join("escape.txt");
        if create_file_symlink(&outside_file, &link).is_err() {
            // Symlink creation may require privileges on Windows; skip gracefully.
            return;
        }
        let error = cook_project_to_bytes(project.path()).unwrap_err();
        assert!(matches!(error, CookError::UnsafePath { .. }));
        assert!(error.to_string().contains("симлинк"));
    }

    #[test]
    fn enforces_file_count_size_depth_and_name_limits() {
        let project = TempDir::new("cook-limits");
        let project_text = project_ogon_text();
        write_project_file(
            project.path(),
            COOK_PROJECT_MANIFEST,
            project_text.as_bytes(),
        );
        write_project_file(project.path(), "assets/a.bin", b"1234567890");
        let big = vec![7_u8; project_text.len() + 64];
        write_project_file(project.path(), "assets/big.bin", &big);
        write_project_file(project.path(), "assets/sub/b.bin", b"12");
        write_project_file(project.path(), "assets/very_long_file_name.bin", b"1");

        let error = cook_project_to_bytes_with_limits(
            project.path(),
            &CookLimits {
                max_files: 2,
                ..CookLimits::default()
            },
        )
        .unwrap_err();
        assert!(matches!(
            error,
            CookError::LimitExceeded {
                resource: "файлов",
                limit: 2,
                actual: 3,
                ..
            }
        ));

        let base = project_text.len();
        let error = cook_project_to_bytes_with_limits(
            project.path(),
            &CookLimits {
                max_file_bytes: base + 16,
                ..CookLimits::default()
            },
        )
        .unwrap_err();
        assert!(matches!(
            error,
            CookError::LimitExceeded {
                resource: "размер файла",
                ..
            }
        ));

        let error = cook_project_to_bytes_with_limits(
            project.path(),
            &CookLimits {
                max_total_bytes: base + 5,
                ..CookLimits::default()
            },
        )
        .unwrap_err();
        assert!(matches!(
            error,
            CookError::LimitExceeded {
                resource: "суммарный размер",
                ..
            }
        ));

        let error = cook_project_to_bytes_with_limits(
            project.path(),
            &CookLimits {
                max_depth: 2,
                ..CookLimits::default()
            },
        )
        .unwrap_err();
        assert!(matches!(
            error,
            CookError::LimitExceeded {
                resource: "глубина пути",
                ..
            }
        ));

        let error = cook_project_to_bytes_with_limits(
            project.path(),
            &CookLimits {
                max_name_bytes: 16,
                ..CookLimits::default()
            },
        )
        .unwrap_err();
        assert!(matches!(
            error,
            CookError::LimitExceeded {
                resource: "длина имени",
                ..
            }
        ));
    }

    #[test]
    fn atomic_output_preserves_existing_file_and_cleans_temp_files() {
        let project = TempDir::new("cook-atomic-project");
        let out_dir = TempDir::new("cook-atomic-out");
        let out_path = out_dir.path().join("game.3pak");
        write_project_file(
            project.path(),
            COOK_PROJECT_MANIFEST,
            project_ogon_text().as_bytes(),
        );
        write_project_file(project.path(), "assets/a.bin", b"hello");

        fs::write(&out_path, b"old-output").unwrap();
        write_project_file(project.path(), COOK_PROJECT_MANIFEST, b"{\"json\":true}");
        let error = cook_project(project.path(), &out_path).unwrap_err();
        assert!(matches!(error, CookError::ProjectJsonRejected { .. }));
        assert_eq!(fs::read(&out_path).unwrap(), b"old-output");
        assert!(find_temp_files(out_dir.path()).is_empty());

        write_project_file(
            project.path(),
            COOK_PROJECT_MANIFEST,
            project_ogon_text().as_bytes(),
        );
        let report = cook_project(project.path(), &out_path).unwrap();
        let bytes = fs::read(&out_path).unwrap();
        assert_eq!(bytes.len(), report.pack_bytes);
        let reader = PackReader::load_from_file(&out_path).unwrap();
        assert_eq!(reader.read_blob("assets/a.bin").unwrap(), b"hello");
        assert_eq!(
            reader.read_blob(COOK_PROJECT_MANIFEST).unwrap(),
            project_ogon_text().as_bytes()
        );
        assert!(find_temp_files(out_dir.path()).is_empty());

        let directory_output = out_dir.path().join("directory-output");
        fs::create_dir_all(&directory_output).unwrap();
        let error = cook_project(project.path(), &directory_output).unwrap_err();
        assert!(matches!(error, CookError::InvalidOutput { .. }));
        assert!(directory_output.is_dir());
        assert!(find_temp_files(out_dir.path()).is_empty());

        let nested = out_dir.path().join("nested").join("deep").join("game.3pak");
        cook_project(project.path(), &nested).unwrap();
        assert!(nested.is_file());
        assert!(find_temp_files(out_dir.path()).is_empty());
    }

    fn cook_options(compression: CookCompression) -> CookOptions {
        CookOptions {
            compression,
            limits: CookLimits::default(),
        }
    }

    fn compression_project_fixture(root: &Path) -> Vec<(String, Vec<u8>)> {
        let project_text = project_ogon_text();
        write_project_file(root, COOK_PROJECT_MANIFEST, project_text.as_bytes());
        let repeat = vec![b'A'; 16_384];
        let random = lcg_bytes(0x2468_ace0, 4_096);
        let png = vec![b'Z'; 8_192];
        write_project_file(root, "assets/repeat.bin", &repeat);
        write_project_file(root, "assets/random.bin", &random);
        write_project_file(root, "assets/photo.png", &png);
        vec![
            (COOK_PROJECT_MANIFEST.to_owned(), project_text.into_bytes()),
            ("assets/repeat.bin".to_owned(), repeat),
            ("assets/random.bin".to_owned(), random),
            ("assets/photo.png".to_owned(), png),
        ]
    }

    fn manifest_node_for_test(document: &mut OgonDocument) -> &mut OgonNode {
        document
            .graph
            .nodes
            .iter_mut()
            .find(|node| node.id == COOK_MANIFEST_NODE_ID)
            .expect("manifest node")
    }

    fn forge_manifest_document(
        manifest_bytes: &[u8],
        edit: impl FnOnce(&mut OgonDocument),
    ) -> Vec<u8> {
        let text = std::str::from_utf8(manifest_bytes).expect("manifest UTF-8");
        let mut document = OgonDocument::parse(text).expect("manifest OGON");
        edit(&mut document);
        document.to_ogon().expect("manifest serialize").into_bytes()
    }

    fn forge_manifest_entry(
        manifest_bytes: &[u8],
        target: &str,
        edit: impl FnOnce(&mut BTreeMap<String, OgonValue>),
    ) -> Vec<u8> {
        forge_manifest_document(manifest_bytes, |document| {
            let node = manifest_node_for_test(document);
            let Some(OgonValue::Array(entries)) = node.attributes.get_mut("entries") else {
                panic!("manifest entries array");
            };
            let index = entries
                .iter()
                .position(|entry| entry.get("path").and_then(OgonValue::as_str) == Some(target))
                .expect("manifest entry");
            let OgonValue::Object(object) = &mut entries[index] else {
                panic!("manifest entry object");
            };
            edit(object);
        })
    }

    fn raw_pack(entries: Vec<(String, Vec<u8>)>) -> Vec<u8> {
        let mut writer = PackWriter::new();
        for (name, data) in entries {
            writer.add_blob(&name, data).unwrap();
        }
        writer.build().unwrap()
    }

    fn reader_entries(reader: &PackReader) -> Vec<(String, Vec<u8>)> {
        reader
            .names()
            .map(|name| (name.to_owned(), reader.read_blob(name).unwrap().to_vec()))
            .collect()
    }

    fn pack_with_replaced_entry(
        entries: &[(String, Vec<u8>)],
        target: &str,
        replacement: Vec<u8>,
    ) -> Vec<u8> {
        let mut modified = entries.to_vec();
        let slot = modified
            .iter_mut()
            .find(|(name, _)| name == target)
            .expect("pack entry");
        slot.1 = replacement;
        raw_pack(modified)
    }

    fn rebuild_preserving_compression(
        reader: &PackReader,
        replaced_name: &str,
        replacement: Vec<u8>,
    ) -> Vec<u8> {
        let mut writer = PackWriter::new();
        for name in reader.names() {
            let data = if name == replaced_name {
                replacement.clone()
            } else {
                reader.read_blob(name).unwrap().to_vec()
            };
            let compression = if reader.is_compressed(name) == Some(true) {
                PackCompression::Lz
            } else {
                PackCompression::None
            };
            writer
                .add_blob_with_compression(name, data, compression)
                .unwrap();
        }
        writer.build().unwrap()
    }

    fn assert_manifest_matches_reader(reader: &PackReader, report: &CookReport) {
        let manifest_bytes = reader.read_blob(COOK_MANIFEST_NAME).unwrap();
        let document = OgonDocument::parse(std::str::from_utf8(manifest_bytes).unwrap()).unwrap();
        let node = document
            .graph
            .node_by_id(COOK_MANIFEST_NODE_ID)
            .expect("manifest node");
        let compressed_entries = node
            .attributes
            .get("compressed_entries")
            .and_then(OgonValue::as_int)
            .expect("compressed_entries");
        let stored_bytes = node
            .attributes
            .get("stored_bytes")
            .and_then(OgonValue::as_int)
            .expect("stored_bytes");
        let total_bytes = node
            .attributes
            .get("total_bytes")
            .and_then(OgonValue::as_int)
            .expect("total_bytes");
        let entries = node
            .attributes
            .get("entries")
            .and_then(OgonValue::as_array)
            .expect("entries");
        let mut expected_compressed = 0i64;
        let mut expected_stored = 0i64;
        let mut expected_total = 0i64;
        for entry in entries {
            let object = entry.as_object().expect("entry object");
            let path = object.get("path").and_then(OgonValue::as_str).unwrap();
            let data = reader.read_blob(path).unwrap();
            let size = object.get("size").and_then(OgonValue::as_int).unwrap();
            let stored_size = object
                .get("stored_size")
                .and_then(OgonValue::as_int)
                .unwrap();
            let compressed = object
                .get("compressed")
                .and_then(OgonValue::as_bool)
                .unwrap();
            let hash = object.get("hash").and_then(OgonValue::as_str).unwrap();
            assert_eq!(size, i64::try_from(data.len()).unwrap());
            assert_eq!(
                stored_size,
                i64::try_from(reader.stored_size(path).unwrap()).unwrap()
            );
            assert_eq!(compressed, reader.is_compressed(path).unwrap());
            assert_eq!(hash, fnv1a64_hex(data));
            expected_total += size;
            expected_stored += stored_size;
            if compressed {
                expected_compressed += 1;
            }
        }
        assert_eq!(compressed_entries, expected_compressed);
        assert_eq!(
            usize::try_from(compressed_entries).unwrap(),
            report.compressed_files
        );
        assert_eq!(stored_bytes, expected_stored);
        assert_eq!(total_bytes, expected_total);
        assert_eq!(usize::try_from(total_bytes).unwrap(), report.bytes);
    }

    #[test]
    fn cooks_project_with_none_auto_and_force_compression() {
        let project = TempDir::new("cook-compression");
        let expected = compression_project_fixture(project.path());

        let (default_bytes, default_report) = cook_project_to_bytes(project.path()).unwrap();
        let (none_bytes, none_report) = cook_project_to_bytes_with_options(
            project.path(),
            &cook_options(CookCompression::None),
        )
        .unwrap();
        assert_eq!(default_bytes, none_bytes);
        assert_eq!(default_report, none_report);
        assert_eq!(none_report.compressed_files, 0);
        let none_reader = PackReader::from_bytes(&none_bytes).unwrap();
        for (name, _) in &expected {
            assert_eq!(none_reader.is_compressed(name), Some(false));
            assert_eq!(
                none_reader.stored_size(name),
                Some(none_reader.size(name).unwrap())
            );
        }
        assert_eq!(
            u32::from_le_bytes(none_bytes[4..8].try_into().unwrap()),
            PACK_VERSION_V1
        );
        assert_manifest_matches_reader(&none_reader, &none_report);

        let (auto_bytes, auto_report) = cook_project_to_bytes_with_options(
            project.path(),
            &cook_options(CookCompression::Auto),
        )
        .unwrap();
        let (auto_bytes_again, auto_report_again) = cook_project_to_bytes_with_options(
            project.path(),
            &cook_options(CookCompression::Auto),
        )
        .unwrap();
        assert_eq!(auto_bytes, auto_bytes_again);
        assert_eq!(auto_report, auto_report_again);
        assert!(auto_bytes.len() < none_bytes.len());
        let auto_reader = PackReader::from_bytes(&auto_bytes).unwrap();
        assert_eq!(auto_reader.is_compressed("assets/repeat.bin"), Some(true));
        assert_eq!(auto_reader.is_compressed("assets/random.bin"), Some(false));
        assert_eq!(auto_reader.is_compressed("assets/photo.png"), Some(false));
        assert!(
            auto_reader.stored_size("assets/repeat.bin").unwrap()
                < auto_reader.size("assets/repeat.bin").unwrap()
        );
        assert_manifest_matches_reader(&auto_reader, &auto_report);
        for (name, data) in &expected {
            assert_eq!(auto_reader.read_blob(name).unwrap(), data.as_slice());
        }
        let auto_verify = verify_pack(&auto_bytes).unwrap();
        assert!(auto_verify.manifest_ok);
        assert_eq!(auto_verify.entries_checked, expected.len());
        assert_eq!(auto_verify.bytes, auto_report.bytes);
        assert_eq!(auto_verify.compressed_entries, auto_report.compressed_files);
        assert_eq!(auto_verify.manifest_hash, auto_report.manifest_hash);
        assert_eq!(auto_verify.project_id, "project");

        let (force_bytes, force_report) = cook_project_to_bytes_with_options(
            project.path(),
            &cook_options(CookCompression::Force),
        )
        .unwrap();
        let (force_bytes_again, force_report_again) = cook_project_to_bytes_with_options(
            project.path(),
            &cook_options(CookCompression::Force),
        )
        .unwrap();
        assert_eq!(force_bytes, force_bytes_again);
        assert_eq!(force_report, force_report_again);
        let force_reader = PackReader::from_bytes(&force_bytes).unwrap();
        assert_eq!(force_reader.is_compressed("assets/repeat.bin"), Some(true));
        assert_eq!(force_reader.is_compressed("assets/random.bin"), Some(false));
        assert_eq!(force_reader.is_compressed("assets/photo.png"), Some(true));
        assert!(force_report.compressed_files > auto_report.compressed_files);
        assert_manifest_matches_reader(&force_reader, &force_report);
        for (name, data) in &expected {
            assert_eq!(force_reader.read_blob(name).unwrap(), data.as_slice());
        }
        let force_verify = verify_pack(&force_bytes).unwrap();
        assert_eq!(force_verify.bytes, force_report.bytes);
        assert_eq!(
            force_verify.compressed_entries,
            force_report.compressed_files
        );
        assert!(force_verify.stored_bytes < force_verify.bytes);

        let out_dir = TempDir::new("cook-compression-out");
        let out_path = out_dir.path().join("compressed.3pak");
        let file_report = cook_project_with_options(
            project.path(),
            &out_path,
            &cook_options(CookCompression::Auto),
        )
        .unwrap();
        assert_eq!(file_report, auto_report);
        assert_eq!(fs::read(&out_path).unwrap(), auto_bytes);
    }

    #[test]
    fn verifies_cooked_archive_success() {
        let project = TempDir::new("verify-ok");
        cook_project_fixture(project.path());
        let (bytes, report) = cook_project_to_bytes(project.path()).unwrap();
        let verified = verify_pack(&bytes).unwrap();
        assert!(verified.manifest_ok);
        assert_eq!(verified.entries_checked, 5);
        assert_eq!(verified.bytes, report.bytes);
        assert_eq!(verified.stored_bytes, report.bytes);
        assert_eq!(verified.compressed_entries, 0);
        assert_eq!(verified.manifest_hash, report.manifest_hash);
        assert_eq!(verified.project_id, "project");

        let out_dir = TempDir::new("verify-ok-file");
        let path = out_dir.path().join("valid.3pak");
        cook_project(project.path(), &path).unwrap();
        assert_eq!(verify_pack_file(&path).unwrap(), verified);
    }

    #[test]
    fn verify_rejects_corrupt_invalid_and_missing_archives() {
        let project = TempDir::new("verify-corrupt");
        cook_project_fixture(project.path());
        let (bytes, _) = cook_project_to_bytes(project.path()).unwrap();

        let mut corrupt = bytes.clone();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0xff;
        let error = verify_pack(&corrupt).unwrap_err();
        assert!(matches!(
            error,
            VerifyError::Pack(PackError::ChecksumMismatch(_))
        ));
        assert!(error.to_string().contains("пак"));

        assert!(matches!(
            verify_pack(b"not a 3pak archive"),
            Err(VerifyError::Pack(PackError::InvalidFormat))
        ));
        assert!(matches!(
            verify_pack(&bytes[..bytes.len() - 1]),
            Err(VerifyError::Pack(PackError::InvalidFormat))
        ));

        let missing = TempDir::new("verify-missing-file")
            .path()
            .join("missing.3pak");
        let error = verify_pack_file(&missing).unwrap_err();
        assert!(matches!(error, VerifyError::Pack(PackError::Io(_))));
        assert!(std::error::Error::source(&error).is_some());
    }

    #[test]
    fn verify_reports_missing_extra_and_project_errors() {
        let project = TempDir::new("verify-entries");
        cook_project_fixture(project.path());
        let (bytes, _) = cook_project_to_bytes(project.path()).unwrap();
        let reader = PackReader::from_bytes(&bytes).unwrap();
        let entries = reader_entries(&reader);

        let missing_entries: Vec<(String, Vec<u8>)> = entries
            .iter()
            .filter(|(name, _)| name != "assets/tex.png")
            .cloned()
            .collect();
        let error = verify_pack(&raw_pack(missing_entries)).unwrap_err();
        assert!(matches!(
            error,
            VerifyError::EntryMissing { ref name } if name == "assets/tex.png"
        ));

        let mut extra_entries = entries.clone();
        extra_entries.push(("assets/extra.bin".to_owned(), b"extra".to_vec()));
        let error = verify_pack(&raw_pack(extra_entries)).unwrap_err();
        assert!(matches!(
            error,
            VerifyError::EntryExtra { ref name } if name == "assets/extra.bin"
        ));

        let no_manifest: Vec<(String, Vec<u8>)> = entries
            .iter()
            .filter(|(name, _)| name != COOK_MANIFEST_NAME)
            .cloned()
            .collect();
        assert!(matches!(
            verify_pack(&raw_pack(no_manifest)),
            Err(VerifyError::ManifestMissing)
        ));

        let no_project: Vec<(String, Vec<u8>)> = entries
            .iter()
            .filter(|(name, _)| name != COOK_PROJECT_MANIFEST)
            .cloned()
            .collect();
        assert!(matches!(
            verify_pack(&raw_pack(no_project)),
            Err(VerifyError::ProjectMissing)
        ));

        let json_project = pack_with_replaced_entry(
            &entries,
            COOK_PROJECT_MANIFEST,
            br#"{"format":"3tone.editor.project"}"#.to_vec(),
        );
        let error = verify_pack(&json_project).unwrap_err();
        assert!(matches!(
            error,
            VerifyError::Project(CookError::ProjectJsonRejected { .. })
        ));
        assert!(error.to_string().contains("JSON"));

        let json_manifest = pack_with_replaced_entry(
            &entries,
            COOK_MANIFEST_NAME,
            br#"{"format":"3tone.cook.manifest"}"#.to_vec(),
        );
        let error = verify_pack(&json_manifest).unwrap_err();
        assert!(matches!(error, VerifyError::ManifestInvalid { .. }));
        assert!(error.to_string().contains("JSON"));
    }

    fn verify_with_manifest(entries: &[(String, Vec<u8>)], manifest: Vec<u8>) -> VerifyError {
        verify_pack(&pack_with_replaced_entry(
            entries,
            COOK_MANIFEST_NAME,
            manifest,
        ))
        .unwrap_err()
    }

    #[test]
    fn verify_reports_manifest_content_mismatches() {
        let project = TempDir::new("verify-manifest-content");
        cook_project_fixture(project.path());
        let (bytes, _) = cook_project_to_bytes(project.path()).unwrap();
        let reader = PackReader::from_bytes(&bytes).unwrap();
        let entries = reader_entries(&reader);
        let manifest_bytes = reader.read_blob(COOK_MANIFEST_NAME).unwrap().to_vec();

        let forged_hash = forge_manifest_entry(&manifest_bytes, "assets/sub/data.bin", |object| {
            object.insert(
                "hash".to_owned(),
                OgonValue::String("0000000000000000".to_owned()),
            );
        });
        let error = verify_with_manifest(&entries, forged_hash);
        assert!(matches!(
            error,
            VerifyError::HashMismatch { ref name, .. } if name == "assets/sub/data.bin"
        ));

        let forged_size = forge_manifest_entry(&manifest_bytes, "assets/sub/data.bin", |object| {
            object.insert("size".to_owned(), OgonValue::Int(99));
            object.insert("stored_size".to_owned(), OgonValue::Int(99));
        });
        let error = verify_with_manifest(&entries, forged_size);
        assert!(matches!(
            error,
            VerifyError::SizeMismatch { ref name, manifest: 99, .. }
                if name == "assets/sub/data.bin"
        ));

        let forged_compressed =
            forge_manifest_entry(&manifest_bytes, "assets/sub/data.bin", |object| {
                object.insert("compressed".to_owned(), OgonValue::Bool(true));
                object.insert("stored_size".to_owned(), OgonValue::Int(1));
            });
        let error = verify_with_manifest(&entries, forged_compressed);
        assert!(matches!(
            error,
            VerifyError::CompressionMismatch { ref name, manifest: true, actual: false }
                if name == "assets/sub/data.bin"
        ));
    }

    #[test]
    fn verify_reports_manifest_counter_and_project_mismatches() {
        let project = TempDir::new("verify-manifest-counters");
        cook_project_fixture(project.path());
        let (bytes, _) = cook_project_to_bytes(project.path()).unwrap();
        let reader = PackReader::from_bytes(&bytes).unwrap();
        let entries = reader_entries(&reader);
        let manifest_bytes = reader.read_blob(COOK_MANIFEST_NAME).unwrap().to_vec();

        let forged_count = forge_manifest_document(&manifest_bytes, |document| {
            let node = manifest_node_for_test(document);
            node.attributes
                .insert("entry_count".to_owned(), OgonValue::Int(99));
        });
        let error = verify_with_manifest(&entries, forged_count);
        assert!(matches!(
            error,
            VerifyError::CountMismatch {
                field: "entry_count",
                manifest: 99,
                ..
            }
        ));

        let forged_total = forge_manifest_document(&manifest_bytes, |document| {
            let node = manifest_node_for_test(document);
            node.attributes
                .insert("total_bytes".to_owned(), OgonValue::Int(1));
        });
        let error = verify_with_manifest(&entries, forged_total);
        assert!(matches!(
            error,
            VerifyError::CountMismatch {
                field: "total_bytes",
                manifest: 1,
                ..
            }
        ));

        let forged_project_id = forge_manifest_document(&manifest_bytes, |document| {
            let node = manifest_node_for_test(document);
            node.attributes.insert(
                "project_id".to_owned(),
                OgonValue::String("other".to_owned()),
            );
        });
        let error = verify_with_manifest(&entries, forged_project_id);
        assert!(matches!(
            error,
            VerifyError::ProjectIdMismatch { ref manifest, ref project }
                if manifest == "other" && project == "project"
        ));
    }

    #[test]
    fn verify_reports_manifest_schema_and_path_errors() {
        let project = TempDir::new("verify-manifest-schema");
        cook_project_fixture(project.path());
        let (bytes, _) = cook_project_to_bytes(project.path()).unwrap();
        let reader = PackReader::from_bytes(&bytes).unwrap();
        let entries = reader_entries(&reader);
        let manifest_bytes = reader.read_blob(COOK_MANIFEST_NAME).unwrap().to_vec();

        let forged_schema = forge_manifest_document(&manifest_bytes, |document| {
            document
                .metadata
                .custom
                .insert("schema".to_owned(), "2".to_owned());
        });
        let error = verify_with_manifest(&entries, forged_schema);
        assert!(matches!(error, VerifyError::ManifestInvalid { .. }));

        let forbidden_name = forge_manifest_document(&manifest_bytes, |document| {
            let node = manifest_node_for_test(document);
            let Some(OgonValue::Array(entries)) = node.attributes.get_mut("entries") else {
                panic!("entries array");
            };
            let Some(OgonValue::Object(first)) = entries.first_mut() else {
                panic!("first entry");
            };
            first.insert(
                "path".to_owned(),
                OgonValue::String("../escape.bin".to_owned()),
            );
        });
        let error = verify_with_manifest(&entries, forbidden_name);
        assert!(matches!(error, VerifyError::ManifestInvalid { .. }));
    }

    #[test]
    fn verify_reports_compression_and_stored_size_mismatches() {
        let project = TempDir::new("verify-compression-mismatch");
        compression_project_fixture(project.path());
        let (auto_bytes, _) = cook_project_to_bytes_with_options(
            project.path(),
            &cook_options(CookCompression::Auto),
        )
        .unwrap();
        let auto_reader = PackReader::from_bytes(&auto_bytes).unwrap();
        let raw_entries = reader_entries(&auto_reader);
        let error = verify_pack(&raw_pack(raw_entries)).unwrap_err();
        assert!(matches!(
            error,
            VerifyError::CompressionMismatch { ref name, manifest: true, actual: false }
                if name == "assets/repeat.bin"
        ));

        let manifest_bytes = auto_reader.read_blob(COOK_MANIFEST_NAME).unwrap();
        let original_stored = auto_reader
            .stored_size("assets/repeat.bin")
            .expect("repeat stored size");
        assert!(original_stored > 1);
        let forged_stored = forge_manifest_entry(manifest_bytes, "assets/repeat.bin", |object| {
            object.insert(
                "stored_size".to_owned(),
                OgonValue::Int(i64::try_from(original_stored - 1).unwrap()),
            );
        });
        let pack = rebuild_preserving_compression(&auto_reader, COOK_MANIFEST_NAME, forged_stored);
        let error = verify_pack(&pack).unwrap_err();
        assert!(matches!(
            error,
            VerifyError::StoredSizeMismatch { ref name, manifest, .. }
                if name == "assets/repeat.bin"
                    && manifest == original_stored - 1
        ));
    }

    #[test]
    fn verify_enforces_limits() {
        let project = TempDir::new("verify-limits");
        compression_project_fixture(project.path());
        let (bytes, report) = cook_project_to_bytes(project.path()).unwrap();
        let reader = PackReader::from_bytes(&bytes).unwrap();
        let manifest_len = reader.read_blob(COOK_MANIFEST_NAME).unwrap().len();
        let project_len = reader.read_blob(COOK_PROJECT_MANIFEST).unwrap().len();
        let defaults = CookLimits::default();

        let mut limits = defaults.clone();
        limits.max_files = 2;
        assert!(matches!(
            verify_pack_with_limits(&bytes, &limits),
            Err(VerifyError::LimitExceeded {
                resource: "файлов",
                ..
            })
        ));

        let mut limits = defaults.clone();
        limits.max_total_bytes = 8;
        assert!(matches!(
            verify_pack_with_limits(&bytes, &limits),
            Err(VerifyError::LimitExceeded {
                resource: "суммарный размер",
                ..
            })
        ));

        let mut limits = defaults.clone();
        limits.max_depth = 1;
        assert!(matches!(
            verify_pack_with_limits(&bytes, &limits),
            Err(VerifyError::LimitExceeded {
                resource: "глубина пути",
                ..
            })
        ));

        let mut limits = defaults.clone();
        limits.max_name_bytes = 4;
        assert!(matches!(
            verify_pack_with_limits(&bytes, &limits),
            Err(VerifyError::LimitExceeded {
                resource: "длина имени",
                ..
            })
        ));

        let mut limits = defaults.clone();
        limits.max_file_bytes = manifest_len.saturating_sub(1);
        assert!(matches!(
            verify_pack_with_limits(&bytes, &limits),
            Err(VerifyError::LimitExceeded {
                resource: "размер манифеста",
                ..
            })
        ));

        let limit = manifest_len.max(project_len);
        assert!(limit < 8_192);
        let mut limits = defaults;
        limits.max_file_bytes = limit;
        assert!(matches!(
            verify_pack_with_limits(&bytes, &limits),
            Err(VerifyError::LimitExceeded {
                resource: "размер файла",
                ..
            })
        ));

        let verified = verify_pack(&bytes).unwrap();
        assert_eq!(verified.entries_checked, report.files.len());
        assert_eq!(verified.bytes, report.bytes);
    }
}
