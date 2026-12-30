//! Versioned single-file asset pack archive (`3PAK`) with CRC-32 validation.
//!
//! A pack is a deterministic sequence of named entries sorted by name. Each entry stores
//! a kind tag, payload size, CRC-32, UTF-8 name, and payload bytes. The format is
//! entirely local to the engine and requires no third-party archive libraries.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;

use crate::assets::{AssetError, MeshAsset, TextureAsset};

const PACK_MAGIC: &[u8; 4] = b"3PAK";
const PACK_VERSION: u32 = 1;
const MAX_PACK_BYTES: usize = 512 * 1024 * 1024;
const MAX_PACK_ENTRIES: usize = 65_535;
const MAX_NAME_BYTES: usize = 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PackKind {
    Blob,
    Texture,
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
pub enum PackError {
    Io(std::io::Error),
    InvalidFormat,
    UnsupportedVersion(u32),
    DuplicateEntry,
    InvalidName,
    EntryNotFound(String),
    WrongKind {
        entry: String,
        expected: PackKind,
    },
    ChecksumMismatch(String),
    SizeLimit,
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
            Self::Asset(error) => write!(f, "ошибка ассета пакета: {error}"),
        }
    }
}
impl std::error::Error for PackError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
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

struct PackInput {
    kind: PackKind,
    data: Vec<u8>,
}

/// Deterministic pack builder. Entries are stored sorted by name.
#[derive(Default)]
pub struct PackWriter {
    entries: BTreeMap<String, PackInput>,
}
impl PackWriter {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn validate_name(name: &str) -> Result<(), PackError> {
        if name.is_empty() || name.len() > MAX_NAME_BYTES || name.contains('\0') {
            return Err(PackError::InvalidName);
        }
        Ok(())
    }

    fn insert(&mut self, name: &str, kind: PackKind, data: Vec<u8>) -> Result<(), PackError> {
        Self::validate_name(name)?;
        if self.entries.contains_key(name) {
            return Err(PackError::DuplicateEntry);
        }
        if data.len() > MAX_PACK_BYTES {
            return Err(PackError::SizeLimit);
        }
        self.entries
            .insert(name.to_owned(), PackInput { kind, data });
        Ok(())
    }

    pub fn add_blob(&mut self, name: &str, data: Vec<u8>) -> Result<(), PackError> {
        self.insert(name, PackKind::Blob, data)
    }

    pub fn add_texture(&mut self, name: &str, texture: &TextureAsset) -> Result<(), PackError> {
        self.insert(name, PackKind::Texture, texture.to_bytes())
    }

    pub fn add_mesh(&mut self, name: &str, mesh: &MeshAsset) -> Result<(), PackError> {
        self.insert(name, PackKind::Mesh, mesh.to_bytes()?)
    }

    pub fn build(self) -> Result<Vec<u8>, PackError> {
        if self.entries.len() > MAX_PACK_ENTRIES {
            return Err(PackError::SizeLimit);
        }
        let mut total = 12_usize;
        for (name, entry) in &self.entries {
            if name.len() > MAX_NAME_BYTES {
                return Err(PackError::InvalidName);
            }
            total = total
                .checked_add(2 + 1 + 1 + 4 + 8 + name.len())
                .and_then(|value| value.checked_add(entry.data.len()))
                .ok_or(PackError::SizeLimit)?;
            if total > MAX_PACK_BYTES {
                return Err(PackError::SizeLimit);
            }
        }
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(PACK_MAGIC);
        out.extend_from_slice(&PACK_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for (name, entry) in &self.entries {
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.push(entry.kind.tag());
            out.push(0);
            out.extend_from_slice(&crc32(&entry.data).to_le_bytes());
            out.extend_from_slice(&(entry.data.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&entry.data);
        }
        Ok(out)
    }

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
        if version != PACK_VERSION {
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
        let mut entries = BTreeMap::new();
        for _ in 0..count {
            let (name, entry, next) = parse_entry(bytes, offset)?;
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

    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, PackError> {
        let path = path.as_ref();
        let metadata = fs::metadata(path)?;
        if metadata.len() > MAX_PACK_BYTES as u64 {
            return Err(PackError::SizeLimit);
        }
        Self::from_bytes(&fs::read(path)?)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }
    #[must_use]
    pub fn kind(&self, name: &str) -> Option<PackKind> {
        self.entries.get(name).map(|entry| entry.kind)
    }
    #[must_use]
    pub fn size(&self, name: &str) -> Option<usize> {
        self.entries.get(name).map(|entry| entry.data.len())
    }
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

fn parse_entry(bytes: &[u8], offset: usize) -> Result<(String, PackEntry, usize), PackError> {
    let header_end = offset.checked_add(16).ok_or(PackError::InvalidFormat)?;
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
        },
        data_end,
    ))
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
}
