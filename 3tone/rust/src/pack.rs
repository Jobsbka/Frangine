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

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;

use crate::assets::{AssetError, MeshAsset, TextureAsset};
use crate::compress::{self, CompressError};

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
            Self::EntryNotFound(name) => write!(f, "запись пакета не найдена: {name}"),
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
}
