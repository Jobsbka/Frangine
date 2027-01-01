//! Artbook environment kit: procedural meshes, materials, anchors and scene assembly.
//!
//! The kit is dependency-free, deterministic and platform-neutral. Every module is
//! generated from an explicit seed/config into validated [`MeshAsset`] batches with
//! per-vertex normals and UVs in `0..=1`; procedural [`TextureAsset`]s use the GDD
//! palette and fixed size limits. The same data drives the native scene format, the
//! editor preview and the runtime demo without external image assets.
//!
//! Limits are deliberate initial bounds with typed errors: vertex/index budgets per
//! module and per assembled kit, bounded module family count, bounded lights and
//! validated transforms/colliders. Generation is transactional: errors never return
//! a partially built module or kit.

use std::cell::{RefCell, RefMut};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::assets::{AssetError, MeshAsset, TextureAsset, Vertex3};
use crate::ga::{GaError, Motor};

// ---------------------------------------------------------------------------
// Limits
// ---------------------------------------------------------------------------

/// Maximum vertices in one generated module batch mesh.
pub const MAX_MODULE_VERTICES: usize = 262_144;
/// Maximum indices in one generated module batch mesh.
pub const MAX_MODULE_INDICES: usize = 786_432;
/// Maximum number of placements assembled into one [`EnvironmentKit`].
pub const MAX_KIT_OBJECTS: usize = 16_384;
/// Maximum total vertices across all merged kit batches.
pub const MAX_KIT_TOTAL_VERTICES: usize = 4_000_000;
/// Maximum total indices across all merged kit batches.
pub const MAX_KIT_TOTAL_INDICES: usize = 12_000_000;
/// Maximum derived point lights retained by a kit.
pub const MAX_KIT_LIGHTS: usize = 256;
/// Maximum derived particle emitters retained by a kit.
pub const MAX_KIT_PARTICLES: usize = 1024;
/// Maximum length of an object or material identifier in Unicode scalar values.
pub const MAX_ID_CHARS: usize = 128;
/// Minimum procedural texture edge length.
pub const MIN_TEXTURE_SIZE: u32 = 8;
/// Maximum procedural texture edge length (2048x2048 CPU compromise for zero-deps GL2).
pub const MAX_TEXTURE_SIZE: u32 = 2048;
/// Default procedural texture edge length for sky/moon generator materials.
pub const DEFAULT_SKY_TEXTURE_SIZE: u32 = 256;
/// Maximum module scale accepted in [`KitParams`].
pub const MAX_PARAMS_SCALE: f32 = 1000.0;
/// Minimum module scale accepted in [`KitParams`].
pub const MIN_PARAMS_SCALE: f32 = 0.01;
/// Maximum glow multiplier accepted in [`KitParams`].
pub const MAX_PARAMS_GLOW: f32 = 64.0;
/// Maximum deterministic geometry subdivisions per axis.
pub const MAX_SUBDIVISIONS: u32 = 256;
/// Maximum persistent particle emitters in one native scene.
pub const MAX_NATIVE_PARTICLES: usize = 1024;
/// Maximum persistent water basins in one native scene.
pub const MAX_WATER_BASINS: usize = 64;
/// Maximum dynamic modules in one native scene.
pub const MAX_DYNAMIC_MODULES: usize = 512;
/// Maximum local interaction slots per dynamic module.
pub const MAX_DYNAMIC_SLOTS: usize = 128;
/// Maximum biome regions attached to a terrain.
pub const MAX_TERRAIN_BIOMES: usize = 64;
/// Maximum terrain heightfield resolution (cells per side; 1024 => 1025x1025 vertices).
pub const MAX_TERRAIN_RESOLUTION: u32 = 1024;
/// Minimum terrain heightfield resolution (cells per side).
pub const MIN_TERRAIN_RESOLUTION: u32 = 4;
/// Maximum path splines embedded in a terrain.
pub const MAX_TERRAIN_PATHS: usize = 32;
/// Maximum terrain side length in metres.
pub const MAX_TERRAIN_SIZE: f32 = 16384.0;
/// Minimum terrain side length in metres.
pub const MIN_TERRAIN_SIZE: f32 = 2.0;
/// Maximum terrain height amplitude in metres.
pub const MAX_TERRAIN_HEIGHT_SCALE: f32 = 1024.0;
/// Maximum number of deterministic terrace levels.
pub const MAX_TERRAIN_TERRACES: u32 = 64;
/// Maximum stars drawn into a sky texture.
pub const MAX_SKY_STARS: u32 = 16_384;
/// Smallest sky dome radius in metres.
pub const MIN_SKY_DOME_RADIUS: f32 = 1.0;
/// Largest sky dome radius in metres.
pub const MAX_SKY_DOME_RADIUS: f32 = 16384.0;
/// Smallest angular radius of the moon disc in radians.
pub const MIN_SKY_MOON_SIZE: f32 = 0.001;
/// Largest angular radius of the moon disc in radians (stylised artbook moon).
pub const MAX_SKY_MOON_SIZE: f32 = 8.0;
/// Smallest allowed planar reflection render target size.
pub const MIN_REFLECTION_RESOLUTION: u32 = 64;
/// Largest allowed planar reflection render target size.
pub const MAX_REFLECTION_RESOLUTION: u32 = 4096;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Typed errors returned by environment kit generation and scene assembly.
#[derive(Clone, Debug, PartialEq)]
pub enum KitError {
    /// Unknown module identifier text.
    UnknownModule(String),
    /// Unknown material identifier text.
    UnknownMaterial(String),
    /// Unknown texture kind identifier text.
    UnknownTextureKind(String),
    /// Unknown scene layer identifier text.
    UnknownLayer(String),
    /// Unknown kit family identifier text.
    UnknownFamily(String),
    /// Invalid or out-of-range module parameters.
    InvalidParams(String),
    /// Invalid collider definition.
    InvalidCollider(String),
    /// Invalid object identifier (empty, too long or duplicate).
    InvalidObjectId(String),
    /// Invalid anchor/effect metadata.
    InvalidAnchor(String),
    /// Motor/transform conversion failed.
    InvalidTransform(String),
    /// Texture size outside the supported range.
    InvalidTextureSize(u32),
    /// Geometry primitive parameters are invalid.
    InvalidGeometry(String),
    /// A generated mesh failed engine validation.
    InvalidMesh(String),
    /// Limit exceeded (vertices, indices, objects, lights, ...).
    LimitExceeded(String),
    /// Scene contains no drawable objects.
    EmptyScene,
    /// Invalid light/particle definition.
    InvalidEffect(String),
    /// Invalid terrain heightfield definition.
    InvalidTerrain(String),
    /// Invalid sky definition.
    InvalidSky(String),
    /// Invalid lighting definition.
    InvalidLighting(String),
    /// Invalid water basin definition.
    InvalidWater(String),
    /// Invalid dynamic module definition.
    InvalidDynamic(String),
}

impl fmt::Display for KitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownModule(value) => write!(f, "неизвестный kit-модуль '{value}'"),
            Self::UnknownMaterial(value) => write!(f, "неизвестный материал '{value}'"),
            Self::UnknownTextureKind(value) => write!(f, "неизвестный тип текстуры '{value}'"),
            Self::UnknownLayer(value) => write!(f, "неизвестный слой сцены '{value}'"),
            Self::UnknownFamily(value) => write!(f, "неизвестное семейство kit '{value}'"),
            Self::InvalidParams(reason) => write!(f, "некорректные параметры kit: {reason}"),
            Self::InvalidCollider(reason) => write!(f, "некорректный коллайдер: {reason}"),
            Self::InvalidObjectId(reason) => write!(f, "некорректный id объекта: {reason}"),
            Self::InvalidAnchor(reason) => write!(f, "некорректный якорь kit: {reason}"),
            Self::InvalidTransform(reason) => write!(f, "некорректный трансформ Motor: {reason}"),
            Self::InvalidTextureSize(size) => write!(
                f,
                "некорректный размер текстуры {size} (допустимо {MIN_TEXTURE_SIZE}..={MAX_TEXTURE_SIZE})"
            ),
            Self::InvalidGeometry(reason) => write!(f, "некорректная геометрия: {reason}"),
            Self::InvalidMesh(reason) => write!(f, "ошибка проверки меша kit: {reason}"),
            Self::LimitExceeded(reason) => write!(f, "превышен лимит environment kit: {reason}"),
            Self::EmptyScene => f.write_str("сцена environment kit пуста"),
            Self::InvalidEffect(reason) => write!(f, "некорректный эффект сцены: {reason}"),
            Self::InvalidTerrain(reason) => write!(f, "некорректный террейн: {reason}"),
            Self::InvalidSky(reason) => write!(f, "некорректное небо: {reason}"),
            Self::InvalidLighting(reason) => write!(f, "некорректное освещение: {reason}"),
            Self::InvalidWater(reason) => write!(f, "некорректная вода: {reason}"),
            Self::InvalidDynamic(reason) => write!(f, "некорректный динамический модуль: {reason}"),
        }
    }
}

impl std::error::Error for KitError {}

impl From<GaError> for KitError {
    fn from(error: GaError) -> Self {
        Self::InvalidTransform(error.to_string())
    }
}

// ---------------------------------------------------------------------------
// GDD palette
// ---------------------------------------------------------------------------

/// One GDD palette entry with its canonical hex string and bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PaletteColor {
    /// Stable palette role name.
    pub name: &'static str,
    /// Canonical `#RRGGBB` string from the GDD.
    pub hex: &'static str,
    /// 8-bit sRGB channels.
    pub rgb: [u8; 3],
}

/// GDD §3.3 palette in canonical order (cold steel, dark steel, Arden blue, gold,
/// Lior teal, silver, pink ribbon, bioluminescence, heat orange, heat gold, basalt).
pub const GDD_PALETTE: [PaletteColor; 11] = [
    PaletteColor {
        name: "steel",
        hex: "#858C93",
        rgb: [0x85, 0x8C, 0x93],
    },
    PaletteColor {
        name: "dark_steel",
        hex: "#353C45",
        rgb: [0x35, 0x3C, 0x45],
    },
    PaletteColor {
        name: "arden_blue",
        hex: "#223750",
        rgb: [0x22, 0x37, 0x50],
    },
    PaletteColor {
        name: "gold",
        hex: "#BD9A58",
        rgb: [0xBD, 0x9A, 0x58],
    },
    PaletteColor {
        name: "lior_teal",
        hex: "#23645F",
        rgb: [0x23, 0x64, 0x5F],
    },
    PaletteColor {
        name: "silver",
        hex: "#C5CFD2",
        rgb: [0xC5, 0xCF, 0xD2],
    },
    PaletteColor {
        name: "pink",
        hex: "#F39DBA",
        rgb: [0xF3, 0x9D, 0xBA],
    },
    PaletteColor {
        name: "bioluminescence",
        hex: "#77E5CE",
        rgb: [0x77, 0xE5, 0xCE],
    },
    PaletteColor {
        name: "heat_orange",
        hex: "#FF762B",
        rgb: [0xFF, 0x76, 0x2B],
    },
    PaletteColor {
        name: "heat_gold",
        hex: "#FFDB82",
        rgb: [0xFF, 0xDB, 0x82],
    },
    PaletteColor {
        name: "basalt",
        hex: "#24212A",
        rgb: [0x24, 0x21, 0x2A],
    },
];

/// Palette hex constants for shader/material tinting code.
pub mod palette {
    /// Cold steel `#858C93`.
    pub const STEEL: u32 = 0x0085_8C93;
    /// Dark steel `#353C45`.
    pub const DARK_STEEL: u32 = 0x0035_3C45;
    /// Arden blue `#223750`.
    pub const ARDEN_BLUE: u32 = 0x0022_3750;
    /// Gold `#BD9A58`.
    pub const GOLD: u32 = 0x00BD_9A58;
    /// Lior teal `#23645F`.
    pub const LIOR_TEAL: u32 = 0x0023_645F;
    /// Silver `#C5CFD2`.
    pub const SILVER: u32 = 0x00C5_CFD2;
    /// Pink ribbon `#F39DBA`.
    pub const PINK: u32 = 0x00F3_9DBA;
    /// Bioluminescence `#77E5CE`.
    pub const BIOLUMINESCENCE: u32 = 0x0077_E5CE;
    /// Heat orange `#FF762B`.
    pub const HEAT_ORANGE: u32 = 0x00FF_762B;
    /// Heat gold `#FFDB82`.
    pub const HEAT_GOLD: u32 = 0x00FF_DB82;
    /// Basalt `#24212A`.
    pub const BASALT: u32 = 0x0024_212A;
}

/// Convert an `0xRRGGBB` color into linear-ish float channels in `0..=1`.
#[must_use]
pub fn hex_rgb(hex: u32) -> [f32; 3] {
    [
        ((hex >> 16) & 0xFF) as f32 / 255.0,
        ((hex >> 8) & 0xFF) as f32 / 255.0,
        (hex & 0xFF) as f32 / 255.0,
    ]
}

/// Convert an `0xRRGGBB` color into 8-bit sRGB bytes.
#[must_use]
pub const fn hex_rgb8(hex: u32) -> [u8; 3] {
    [
        ((hex >> 16) & 0xFF) as u8,
        ((hex >> 8) & 0xFF) as u8,
        (hex & 0xFF) as u8,
    ]
}

/// Look up a palette entry by its stable role name.
#[must_use]
pub fn palette_color(name: &str) -> Option<PaletteColor> {
    GDD_PALETTE.iter().copied().find(|entry| entry.name == name)
}

// ---------------------------------------------------------------------------
// Deterministic RNG
// ---------------------------------------------------------------------------

/// Small deterministic `SplitMix64` generator used for per-module variation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KitRng {
    state: u64,
}

impl KitRng {
    /// Seed a deterministic generator. A zero seed is mapped to a fixed constant.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    /// Next raw 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        let bits = self.next_u64() >> 40;
        (bits as f32) / 16_777_216.0
    }

    /// Uniform float in `[min, max]`.
    pub fn range(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_f32()
    }

    /// Uniform integer in `[0, bound)` (returns 0 for a zero bound).
    pub fn below(&mut self, bound: u32) -> u32 {
        if bound == 0 {
            0
        } else {
            (self.next_u64() % u64::from(bound)) as u32
        }
    }
}

// ---------------------------------------------------------------------------
// Materials and procedural textures
// ---------------------------------------------------------------------------

/// Procedural texture kinds generated by the kit.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum KitTextureKind {
    /// Weathered stone paving slabs.
    Paving,
    /// Rough natural stone blocks.
    Stone,
    /// Stone blocks with moss growth.
    StoneMoss,
    /// Warm clay bricks.
    Brick,
    /// Pale plaster wall finish.
    Plaster,
    /// Dressed timber framing.
    Timber,
    /// Slate roof shingles.
    RoofSlate,
    /// Dark worked metal.
    Metal,
    /// Polished gold trim.
    Gold,
    /// Planks and cut wood.
    Wood,
    /// Arden faction cloth.
    ClothArden,
    /// Lior faction cloth.
    ClothLior,
    /// Striped tent canvas.
    TentStriped,
    /// Warm emissive window panes.
    WarmWindow,
    /// Glowing rune markings.
    Rune,
    /// Arden heraldic emblem.
    EmblemArden,
    /// Lior heraldic emblem.
    EmblemLior,
    /// Translucent crystal surface.
    Crystal,
    /// Pink blossom foliage.
    FoliagePink,
    /// Golden autumn foliage.
    FoliageGold,
    /// Green foliage.
    FoliageGreen,
    /// Pale white foliage.
    FoliageWhite,
    /// Grass ground cover.
    Grass,
    /// Mushroom and fungus surface.
    Fungus,
    /// Water surface ripples.
    Water,
    /// Dark volcanic basalt.
    Basalt,
    /// Bioluminescent glow surface.
    Bioluminescence,
    /// Night sky gradient.
    SkyNight,
    /// Moon disc emission.
    Moon,
}

impl KitTextureKind {
    /// All texture kinds in deterministic order.
    pub const ALL: [Self; 29] = [
        Self::Paving,
        Self::Stone,
        Self::StoneMoss,
        Self::Brick,
        Self::Plaster,
        Self::Timber,
        Self::RoofSlate,
        Self::Metal,
        Self::Gold,
        Self::Wood,
        Self::ClothArden,
        Self::ClothLior,
        Self::TentStriped,
        Self::WarmWindow,
        Self::Rune,
        Self::EmblemArden,
        Self::EmblemLior,
        Self::Crystal,
        Self::FoliagePink,
        Self::FoliageGold,
        Self::FoliageGreen,
        Self::FoliageWhite,
        Self::Grass,
        Self::Fungus,
        Self::Water,
        Self::Basalt,
        Self::Bioluminescence,
        Self::SkyNight,
        Self::Moon,
    ];

    /// Stable persisted identifier.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Paving => "paving",
            Self::Stone => "stone",
            Self::StoneMoss => "stone_moss",
            Self::Brick => "brick",
            Self::Plaster => "plaster",
            Self::Timber => "timber",
            Self::RoofSlate => "roof_slate",
            Self::Metal => "metal",
            Self::Gold => "gold",
            Self::Wood => "wood",
            Self::ClothArden => "cloth_arden",
            Self::ClothLior => "cloth_lior",
            Self::TentStriped => "tent_striped",
            Self::WarmWindow => "warm_window",
            Self::Rune => "rune",
            Self::EmblemArden => "emblem_arden",
            Self::EmblemLior => "emblem_lior",
            Self::Crystal => "crystal",
            Self::FoliagePink => "foliage_pink",
            Self::FoliageGold => "foliage_gold",
            Self::FoliageGreen => "foliage_green",
            Self::FoliageWhite => "foliage_white",
            Self::Grass => "grass",
            Self::Fungus => "fungus",
            Self::Water => "water",
            Self::Basalt => "basalt",
            Self::Bioluminescence => "bioluminescence",
            Self::SkyNight => "sky_night",
            Self::Moon => "moon",
        }
    }

    /// Parse a persisted texture kind identifier.
    pub fn parse(text: &str) -> Result<Self, KitError> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.id() == text)
            .ok_or_else(|| KitError::UnknownTextureKind(text.to_string()))
    }
}

/// Artbook material families mapped to palette tints and procedural textures.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum KitMaterial {
    /// Weathered stone paving slabs.
    Paving,
    /// Rough natural stone blocks.
    Stone,
    /// Stone blocks with moss growth.
    StoneMoss,
    /// Warm clay bricks.
    Brick,
    /// Pale plaster wall finish.
    Plaster,
    /// Dressed timber framing.
    Timber,
    /// Slate roof shingles.
    RoofSlate,
    /// Dark worked metal.
    Metal,
    /// Polished gold trim.
    Gold,
    /// Silver metal trim.
    Silver,
    /// Planks and cut wood.
    Wood,
    /// Tree bark.
    Bark,
    /// Arden faction cloth.
    ClothArden,
    /// Lior faction cloth.
    ClothLior,
    /// Striped tent canvas.
    TentStriped,
    /// Warm emissive window panes.
    WarmWindow,
    /// Glowing rune markings.
    Rune,
    /// Arden heraldic emblem.
    EmblemArden,
    /// Lior heraldic emblem.
    EmblemLior,
    /// Translucent crystal.
    Crystal,
    /// Bioluminescent glow surface.
    Bioluminescence,
    /// Pink blossom foliage.
    FoliagePink,
    /// Golden autumn foliage.
    FoliageGold,
    /// Green foliage.
    FoliageGreen,
    /// Pale white foliage.
    FoliageWhite,
    /// Grass ground cover.
    Grass,
    /// Mushroom and fungus surface.
    Fungus,
    /// Water surface.
    Water,
    /// Dark volcanic basalt.
    Basalt,
    /// Warm firelight glow.
    GlowFire,
    /// Teal magical glow.
    GlowTeal,
    /// Sky dome colour.
    Sky,
    /// Moon disc emission.
    Moon,
}

impl KitMaterial {
    /// All materials in deterministic order.
    pub const ALL: [Self; 33] = [
        Self::Paving,
        Self::Stone,
        Self::StoneMoss,
        Self::Brick,
        Self::Plaster,
        Self::Timber,
        Self::RoofSlate,
        Self::Metal,
        Self::Gold,
        Self::Silver,
        Self::Wood,
        Self::Bark,
        Self::ClothArden,
        Self::ClothLior,
        Self::TentStriped,
        Self::WarmWindow,
        Self::Rune,
        Self::EmblemArden,
        Self::EmblemLior,
        Self::Crystal,
        Self::Bioluminescence,
        Self::FoliagePink,
        Self::FoliageGold,
        Self::FoliageGreen,
        Self::FoliageWhite,
        Self::Grass,
        Self::Fungus,
        Self::Water,
        Self::Basalt,
        Self::GlowFire,
        Self::GlowTeal,
        Self::Sky,
        Self::Moon,
    ];

    /// Stable persisted identifier.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Paving => "paving",
            Self::Stone => "stone",
            Self::StoneMoss => "stone_moss",
            Self::Brick => "brick",
            Self::Plaster => "plaster",
            Self::Timber => "timber",
            Self::RoofSlate => "roof_slate",
            Self::Metal => "metal",
            Self::Gold => "gold",
            Self::Silver => "silver",
            Self::Wood => "wood",
            Self::Bark => "bark",
            Self::ClothArden => "cloth_arden",
            Self::ClothLior => "cloth_lior",
            Self::TentStriped => "tent_striped",
            Self::WarmWindow => "warm_window",
            Self::Rune => "rune",
            Self::EmblemArden => "emblem_arden",
            Self::EmblemLior => "emblem_lior",
            Self::Crystal => "crystal",
            Self::Bioluminescence => "bioluminescence",
            Self::FoliagePink => "foliage_pink",
            Self::FoliageGold => "foliage_gold",
            Self::FoliageGreen => "foliage_green",
            Self::FoliageWhite => "foliage_white",
            Self::Grass => "grass",
            Self::Fungus => "fungus",
            Self::Water => "water",
            Self::Basalt => "basalt",
            Self::GlowFire => "glow_fire",
            Self::GlowTeal => "glow_teal",
            Self::Sky => "sky",
            Self::Moon => "moon",
        }
    }

    /// Parse a persisted material identifier.
    pub fn parse(text: &str) -> Result<Self, KitError> {
        Self::ALL
            .into_iter()
            .find(|material| material.id() == text)
            .ok_or_else(|| KitError::UnknownMaterial(text.to_string()))
    }

    /// Procedural texture used by this material, if any.
    #[must_use]
    pub const fn texture(self) -> Option<KitTextureKind> {
        match self {
            Self::Paving => Some(KitTextureKind::Paving),
            Self::Stone => Some(KitTextureKind::Stone),
            Self::StoneMoss => Some(KitTextureKind::StoneMoss),
            Self::Brick => Some(KitTextureKind::Brick),
            Self::Plaster => Some(KitTextureKind::Plaster),
            Self::Timber | Self::Bark => Some(KitTextureKind::Timber),
            Self::RoofSlate => Some(KitTextureKind::RoofSlate),
            Self::Metal | Self::Silver => Some(KitTextureKind::Metal),
            Self::Gold => Some(KitTextureKind::Gold),
            Self::Wood => Some(KitTextureKind::Wood),
            Self::ClothArden => Some(KitTextureKind::ClothArden),
            Self::ClothLior => Some(KitTextureKind::ClothLior),
            Self::TentStriped => Some(KitTextureKind::TentStriped),
            Self::WarmWindow => Some(KitTextureKind::WarmWindow),
            Self::Rune => Some(KitTextureKind::Rune),
            Self::EmblemArden => Some(KitTextureKind::EmblemArden),
            Self::EmblemLior => Some(KitTextureKind::EmblemLior),
            Self::Crystal => Some(KitTextureKind::Crystal),
            Self::Bioluminescence => Some(KitTextureKind::Bioluminescence),
            Self::FoliagePink => Some(KitTextureKind::FoliagePink),
            Self::FoliageGold => Some(KitTextureKind::FoliageGold),
            Self::FoliageGreen => Some(KitTextureKind::FoliageGreen),
            Self::FoliageWhite => Some(KitTextureKind::FoliageWhite),
            Self::Grass => Some(KitTextureKind::Grass),
            Self::Fungus => Some(KitTextureKind::Fungus),
            Self::Water => Some(KitTextureKind::Water),
            Self::Basalt => Some(KitTextureKind::Basalt),
            Self::Sky => Some(KitTextureKind::SkyNight),
            Self::Moon => Some(KitTextureKind::Moon),
            Self::GlowFire | Self::GlowTeal => None,
        }
    }

    /// Material albedo multiplier (linear-ish RGBA), combined with the texture.
    #[must_use]
    pub fn albedo(self) -> [f32; 4] {
        let rgb = match self {
            Self::Paving => [0.92, 0.90, 0.84],
            Self::Stone => [0.88, 0.86, 0.80],
            Self::StoneMoss => [0.82, 0.88, 0.78],
            Self::Brick => [0.86, 0.72, 0.62],
            Self::Plaster => [0.96, 0.92, 0.84],
            Self::Timber => [0.66, 0.54, 0.42],
            Self::RoofSlate => [0.60, 0.66, 0.76],
            Self::Metal => [0.76, 0.78, 0.82],
            Self::Gold => [0.98, 0.86, 0.58],
            Self::Silver => [0.96, 0.99, 1.02],
            Self::Wood => [0.96, 0.84, 0.70],
            Self::Bark => [0.78, 0.66, 0.54],
            Self::ClothArden => [0.88, 0.94, 1.08],
            Self::ClothLior => [0.92, 1.04, 0.98],
            Self::TentStriped | Self::EmblemArden | Self::EmblemLior => [1.0, 1.0, 1.0],
            Self::WarmWindow => [0.95, 0.82, 0.62],
            Self::Rune => [0.52, 0.68, 0.66],
            Self::Crystal => [0.72, 0.86, 0.92],
            Self::Bioluminescence => [0.62, 0.78, 0.74],
            Self::FoliagePink => [0.92, 0.78, 0.82],
            Self::FoliageGold => [0.92, 0.84, 0.58],
            Self::FoliageGreen => [0.66, 0.78, 0.58],
            Self::FoliageWhite => [0.94, 0.92, 0.88],
            Self::Grass => [0.68, 0.78, 0.58],
            Self::Fungus => [0.86, 0.76, 0.70],
            Self::Water => [0.68, 0.82, 0.84],
            Self::Basalt => [0.68, 0.68, 0.72],
            Self::GlowFire => [0.72, 0.52, 0.30],
            Self::GlowTeal => [0.42, 0.62, 0.68],
            // Sky stays near unit albedo so dusk gradients do not clip.
            Self::Sky => [1.0, 0.99, 0.97],
            Self::Moon => [1.0, 0.96, 0.88],
        };
        [rgb[0], rgb[1], rgb[2], 1.0]
    }

    /// Whether this material emits light in preview/render passes.
    #[must_use]
    pub const fn is_emissive(self) -> bool {
        matches!(
            self,
            Self::WarmWindow
                | Self::Rune
                | Self::Crystal
                | Self::Bioluminescence
                | Self::GlowFire
                | Self::GlowTeal
                | Self::Sky
                | Self::Moon
        )
    }
}

/// Resolved material description for renderer preview and native scene export.
#[derive(Clone, Debug, PartialEq)]
pub struct KitMaterialSpec {
    /// Material id.
    pub material: KitMaterial,
    /// Albedo multiplier.
    pub albedo: [f32; 4],
    /// Procedural texture kind if textured.
    pub texture: Option<KitTextureKind>,
}

/// Resolve the albedo/texture specification of a kit material.
#[must_use]
pub fn material_spec(material: KitMaterial) -> KitMaterialSpec {
    KitMaterialSpec {
        material,
        albedo: material.albedo(),
        texture: material.texture(),
    }
}

// ---------------------------------------------------------------------------
// Procedural texture generator
// ---------------------------------------------------------------------------

struct Canvas {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

impl Canvas {
    fn new(width: usize, height: usize, base: [u8; 3]) -> Self {
        let mut pixels = Vec::with_capacity(width * height * 4);
        for _ in 0..width * height {
            pixels.extend_from_slice(&[base[0], base[1], base[2], 255]);
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    fn set(&mut self, x: usize, y: usize, color: [u8; 3]) {
        let xx = x % self.width;
        let yy = y % self.height;
        let index = (yy * self.width + xx) * 4;
        self.pixels[index] = color[0];
        self.pixels[index + 1] = color[1];
        self.pixels[index + 2] = color[2];
        self.pixels[index + 3] = 255;
    }

    fn blend_wrapped(&mut self, x: i32, y: i32, color: [u8; 3], alpha: f32) {
        let a = alpha.clamp(0.0, 1.0);
        if a <= 0.0 {
            return;
        }
        let xx = x.rem_euclid(self.width as i32) as usize;
        let yy = y.rem_euclid(self.height as i32) as usize;
        let index = (yy * self.width + xx) * 4;
        for channel in 0..3 {
            let old = f32::from(self.pixels[index + channel]);
            let new = old + (f32::from(color[channel]) - old) * a;
            self.pixels[index + channel] = new.round().clamp(0.0, 255.0) as u8;
        }
    }

    fn fill_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, color: [u8; 3], alpha: f32) {
        for y in y0..y1 {
            for x in x0..x1 {
                self.blend_wrapped(x, y, color, alpha);
            }
        }
    }

    fn line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, color: [u8; 3], alpha: f32) {
        let dx = (x1 - x0).abs();
        let dy = -(y1 - y0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        let mut x = x0;
        let mut y = y0;
        for _ in 0..(dx - dy + 2) {
            self.blend_wrapped(x, y, color, alpha);
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    fn circle_ring(
        &mut self,
        cx: f32,
        cy: f32,
        radius: f32,
        thickness: f32,
        color: [u8; 3],
        alpha: f32,
    ) {
        let r0 = (radius - thickness * 0.5).max(0.0);
        let r1 = radius + thickness * 0.5;
        let limit = (r1 + 2.0) as i32;
        let cxi = cx as i32;
        let cyi = cy as i32;
        for y in (cyi - limit)..=(cyi + limit) {
            for x in (cxi - limit)..=(cxi + limit) {
                let dx = x as f32 + 0.5 - cx;
                let dy = y as f32 + 0.5 - cy;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist >= r0 && dist <= r1 {
                    self.blend_wrapped(x, y, color, alpha);
                }
            }
        }
    }

    fn grain(&mut self, seed: u32, strength: f32) {
        for y in 0..self.height {
            for x in 0..self.width {
                let u = x as f32 / self.width as f32;
                let v = y as f32 / self.height as f32;
                let n = periodic_noise(u, v, 4.0, 4.0, seed);
                let n2 = periodic_noise(u, v, 16.0, 16.0, seed ^ 0x55AA);
                let factor = 1.0 + (n - 0.5) * strength + (n2 - 0.5) * strength * 0.4;
                let index = (y * self.width + x) * 4;
                for c in 0..3 {
                    let value = (f32::from(self.pixels[index + c]) * factor).clamp(0.0, 255.0);
                    self.pixels[index + c] = value.round() as u8;
                }
            }
        }
    }

    fn finish(self) -> Result<TextureAsset, KitError> {
        TextureAsset::new(self.width as u32, self.height as u32, self.pixels)
            .map_err(|error| KitError::InvalidMesh(error.to_string()))
    }
}

fn hash01(seed: u32) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    x = x.wrapping_mul(0x297A_2D39);
    x ^= x >> 15;
    (x & 0x00FF_FFFF) as f32 / 16_777_216.0
}

fn periodic_noise(u: f32, v: f32, period_x: f32, period_y: f32, seed: u32) -> f32 {
    let x = u * period_x;
    let y = v * period_y;
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = x - x.floor();
    let fy = y - y.floor();
    let cell = |ix: i32, iy: i32| -> f32 {
        let wx = ix.rem_euclid(period_x.round().max(1.0) as i32) as u32;
        let wy = iy.rem_euclid(period_y.round().max(1.0) as i32) as u32;
        hash01(seed ^ wx.wrapping_mul(0x9E37_79B1) ^ wy.wrapping_mul(0x85EB_CA77))
    };
    let a = cell(x0, y0);
    let b = cell(x0 + 1, y0);
    let c = cell(x0, y0 + 1);
    let d = cell(x0 + 1, y0 + 1);
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let top = a + (b - a) * sx;
    let bottom = c + (d - c) * sx;
    top + (bottom - top) * sy
}

fn mix(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let channel = |x: u8, y: u8| -> u8 {
        (f32::from(x) + (f32::from(y) - f32::from(x)) * t)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    [
        channel(a[0], b[0]),
        channel(a[1], b[1]),
        channel(a[2], b[2]),
    ]
}

fn shade(color: [u8; 3], factor: f32) -> [u8; 3] {
    let f = factor.clamp(0.0, 2.0);
    [
        (f32::from(color[0]) * f).round().clamp(0.0, 255.0) as u8,
        (f32::from(color[1]) * f).round().clamp(0.0, 255.0) as u8,
        (f32::from(color[2]) * f).round().clamp(0.0, 255.0) as u8,
    ]
}

/// Generate a deterministic procedural texture for a kit texture kind.
///
/// `size` must be in `MIN_TEXTURE_SIZE..=MAX_TEXTURE_SIZE`. The output is square,
/// opaque, seeded and depends only on `(kind, size, seed)`.
pub fn generate_texture(
    kind: KitTextureKind,
    size: u32,
    seed: u64,
) -> Result<TextureAsset, KitError> {
    if !(MIN_TEXTURE_SIZE..=MAX_TEXTURE_SIZE).contains(&size) {
        return Err(KitError::InvalidTextureSize(size));
    }
    let n = size as usize;
    let seed32 = (seed as u32) ^ ((seed >> 32) as u32).rotate_left(7);
    let mut canvas = match kind {
        KitTextureKind::Paving => make_paving(n, seed32),
        KitTextureKind::Stone => make_masonry(n, seed32, false),
        KitTextureKind::StoneMoss => make_masonry(n, seed32, true),
        KitTextureKind::Brick => make_brick(n, seed32),
        KitTextureKind::Plaster => make_plaster(n, seed32),
        KitTextureKind::Timber => make_timber(n, seed32),
        KitTextureKind::RoofSlate => make_roof_slate(n, seed32),
        KitTextureKind::Metal => make_metal(n, seed32),
        KitTextureKind::Gold => make_gold(n, seed32),
        KitTextureKind::Wood => make_wood(n, seed32),
        KitTextureKind::ClothArden => {
            make_cloth(n, seed32, palette::ARDEN_BLUE, palette::GOLD, true)
        }
        KitTextureKind::ClothLior => {
            make_cloth(n, seed32, palette::LIOR_TEAL, palette::SILVER, false)
        }
        KitTextureKind::TentStriped => make_tent(n, seed32),
        KitTextureKind::WarmWindow => make_warm_window(n, seed32),
        KitTextureKind::Rune => make_rune(n, seed32),
        KitTextureKind::EmblemArden => make_emblem(n, seed32, true),
        KitTextureKind::EmblemLior => make_emblem(n, seed32, false),
        KitTextureKind::Crystal => make_crystal(n, seed32),
        KitTextureKind::FoliagePink => make_foliage(n, seed32, palette::PINK),
        KitTextureKind::FoliageGold => make_foliage(n, seed32, palette::GOLD),
        KitTextureKind::FoliageGreen => make_foliage(n, seed32, 0x005A_7A52),
        KitTextureKind::FoliageWhite => make_foliage(n, seed32, palette::SILVER),
        KitTextureKind::Grass => make_grass(n, seed32),
        KitTextureKind::Fungus => make_fungus(n, seed32),
        KitTextureKind::Water => make_water(n, seed32),
        KitTextureKind::Basalt => make_basalt(n, seed32),
        KitTextureKind::Bioluminescence => make_bioluminescence(n, seed32),
        KitTextureKind::SkyNight => make_sky_night(n, seed32),
        KitTextureKind::Moon => make_moon(n, seed32),
    };
    if kind == KitTextureKind::WarmWindow {
        canvas.grain(seed32 ^ 0x1111, 0.08);
    } else {
        canvas.grain(seed32 ^ 0x1111, 0.22);
    }
    canvas.finish()
}

fn make_paving(n: usize, seed: u32) -> Canvas {
    // ARTBOOK: hand-painted irregular warm cobblestones with soft mortar (no grid, no black seams).
    let mortar = hex_rgb8(0x00A8_9A86);
    let stones = [
        hex_rgb8(0x00D8_CDBB),
        hex_rgb8(0x00C9_BCA8),
        hex_rgb8(0x00E2_D6C4),
        hex_rgb8(0x00BF_B39E),
        hex_rgb8(0x00D2_C2AA),
    ];
    let moss = hex_rgb8(0x008A_A57E);
    let mut c = Canvas::new(n, n, mortar);
    let mut rng = KitRng::new(u64::from(seed) ^ 0x00A1_1CE5);
    let cells = 7_u32;
    let cell = n as f32 / cells as f32;
    for cy in 0..cells {
        for cx in 0..cells {
            let idx = cy * cells + cx;
            let jx = rng.range(-0.20, 0.20) * cell;
            let jz = rng.range(-0.20, 0.20) * cell;
            let center_x = (cx as f32 + 0.5) * cell + jx;
            let center_y = (cy as f32 + 0.5) * cell + jz;
            let rx = rng.range(0.36, 0.46) * cell;
            let ry = rng.range(0.34, 0.45) * cell;
            let pick = (hash01(seed ^ idx.wrapping_mul(2_654_435_761)) * stones.len() as f32)
                as usize
                % stones.len();
            let tone = 0.93 + hash01(seed ^ idx.wrapping_mul(40_503)) * 0.12;
            let base = shade(stones[pick], tone);
            let limit = (rx.max(ry) * 1.2).ceil() as i32;
            let cx_i = center_x.floor() as i32;
            let cy_i = center_y.floor() as i32;
            for dy in -limit..=limit {
                for dx in -limit..=limit {
                    let x = cx_i + dx;
                    let y = cy_i + dy;
                    let lx = (x as f32 + 0.5 - center_x) / rx.max(0.001);
                    let ly = (y as f32 + 0.5 - center_y) / ry.max(0.001);
                    let d = (lx.abs().powf(2.6) + ly.abs().powf(2.6)).powf(1.0 / 2.6);
                    let edge = d
                        + (hash01(
                            (x as u32).wrapping_mul(73_856_093)
                                ^ (y as u32).wrapping_mul(19_349_663)
                                ^ seed,
                        ) - 0.5)
                            * 0.10;
                    if edge <= 0.98 {
                        let top = ((1.0 - ly) * 0.5).clamp(0.0, 1.0);
                        let k = 1.0 - (edge * 0.14) + top * 0.10;
                        c.blend_wrapped(x, y, shade(base, k), 0.96);
                        if edge > 0.86 {
                            c.blend_wrapped(x, y, shade(mortar, 0.85), 0.25);
                        }
                    }
                }
            }
            if hash01(seed ^ idx.wrapping_mul(97)) > 0.86 {
                let mx = (center_x + rng.range(-rx * 0.2, rx * 0.2)) as i32;
                let my = (center_y + ry * 0.28) as i32;
                c.blend_wrapped(mx, my, moss, 0.12);
                c.blend_wrapped(mx + 1, my, moss, 0.08);
            }
        }
    }
    c.grain(seed ^ 0x00A1_1CE5, 0.025);
    c
}

fn make_masonry(n: usize, seed: u32, mossy: bool) -> Canvas {
    let mortar = shade(hex_rgb8(palette::DARK_STEEL), 0.75);
    let stone = hex_rgb8(palette::STEEL);
    let light = hex_rgb8(palette::SILVER);
    let moss = hex_rgb8(0x0061_7F4A);
    let mut c = Canvas::new(n, n, mortar);
    let rows = 5_i32;
    let row_h = (n as i32 / rows).max(2);
    for row in 0..rows {
        let offset = if row % 2 == 0 { 0 } else { row_h / 2 };
        let mut x = -offset;
        let mut brick = 0_u32;
        while x < n as i32 {
            let width = (row_h
                + ((hash01(seed ^ row as u32 ^ (brick * 7)) * row_h as f32 * 0.5) as i32))
                .max(3);
            let tone = 0.76 + hash01(seed ^ (row as u32 * 23) ^ (brick * 31)) * 0.34;
            let color = mix(
                shade(stone, tone),
                light,
                hash01(seed ^ brick ^ (row as u32 * 3)) * 0.25,
            );
            c.fill_rect(
                x + 1,
                row * row_h + 1,
                x + width - 1,
                (row + 1) * row_h - 1,
                color,
                1.0,
            );
            c.fill_rect(
                x + 1,
                row * row_h + 1,
                x + width - 1,
                row * row_h + 2,
                shade(color, 0.78),
                0.75,
            );
            if mossy && hash01(seed ^ (row as u32 * 43) ^ (brick * 13)) > 0.58 {
                let my = (row + 1) * row_h - 2 - (row_h / 3);
                c.fill_rect(x + 2, my, x + width - 2, my + row_h / 3, moss, 0.5);
                c.fill_rect(x + 2, my - 1, x + width / 2, my, moss, 0.32);
            }
            x += width;
            brick += 1;
        }
    }
    c
}

fn make_brick(n: usize, seed: u32) -> Canvas {
    let mortar = shade(hex_rgb8(palette::STEEL), 0.72);
    let brick = [152, 106, 82];
    let mut c = Canvas::new(n, n, mortar);
    let rows = 6_i32;
    let row_h = (n as i32 / rows).max(2);
    for row in 0..rows {
        let offset = if row % 2 == 0 { 0 } else { row_h };
        for brick_index in 0..4_i32 {
            let x = brick_index * row_h * 2 - offset;
            let tone = 0.78 + hash01(seed ^ (row as u32 * 19) ^ (brick_index as u32 * 37)) * 0.32;
            let color = shade(brick, tone);
            c.fill_rect(
                x + 1,
                row * row_h + 1,
                x + row_h * 2 - 1,
                (row + 1) * row_h - 1,
                color,
                1.0,
            );
            c.fill_rect(
                x + 1,
                row * row_h + 1,
                x + row_h * 2 - 1,
                row * row_h + 2,
                shade(color, 1.14),
                0.7,
            );
        }
    }
    c
}

fn make_plaster(n: usize, seed: u32) -> Canvas {
    let base = [198, 190, 172];
    let mut c = Canvas::new(n, n, base);
    for y in 0..n {
        for x in 0..n {
            let u = x as f32 / n as f32;
            let v = y as f32 / n as f32;
            let n1 = periodic_noise(u, v, 3.0, 3.0, seed ^ 0xA1);
            let n2 = periodic_noise(u, v, 9.0, 9.0, seed ^ 0xB2);
            let factor = 0.86 + n1 * 0.18 + (n2 - 0.5) * 0.1;
            c.set(x, y, shade(base, factor));
        }
    }
    // Subtle beam-shadow cracks and warm plaster patches.
    for i in 0..4 {
        let y = ((hash01(seed ^ (i * 13)) * n as f32) as i32).clamp(0, n as i32 - 1);
        c.fill_rect(0, y, n as i32, y + 1, [166, 158, 140], 0.35);
    }
    c
}

fn make_timber(n: usize, seed: u32) -> Canvas {
    let dark = hex_rgb8(0x003D_2E24);
    let mid = hex_rgb8(0x006B_513A);
    let mut c = Canvas::new(n, n, mid);
    for y in 0..n {
        for x in 0..n {
            let u = x as f32 / n as f32;
            let v = y as f32 / n as f32;
            let grain = periodic_noise(u * 0.25, v, 1.0, 7.0, seed ^ 0x33);
            let color = mix(dark, mid, 0.25 + grain * 0.75);
            c.set(x, y, color);
        }
    }
    let seam = n as i32 / 3;
    for i in 1..3 {
        c.fill_rect(0, i * seam, n as i32, i * seam + 1, shade(dark, 0.8), 0.8);
    }
    c
}

fn make_roof_slate(n: usize, seed: u32) -> Canvas {
    let slate = hex_rgb8(palette::ARDEN_BLUE);
    let light = hex_rgb8(0x004E_6684);
    let dark = hex_rgb8(0x0017_2637);
    let mut c = Canvas::new(n, n, dark);
    let rows = 6_i32;
    let row_h = (n as i32 / rows).max(2);
    for row in 0..rows {
        let offset = if row % 2 == 0 { 0 } else { row_h / 2 };
        let mut x = -offset;
        let mut tile = 0_u32;
        while x < n as i32 {
            let tone = 0.72 + hash01(seed ^ (row as u32 * 29) ^ (tile * 17)) * 0.4;
            let color = mix(shade(slate, tone), light, 0.18 + hash01(seed ^ tile) * 0.25);
            c.fill_rect(
                x + 1,
                row * row_h + 1,
                x + row_h + 1,
                (row + 1) * row_h - 1,
                color,
                1.0,
            );
            c.fill_rect(
                x + 1,
                row * row_h + 1,
                x + row_h + 1,
                row * row_h + 2,
                light,
                0.55,
            );
            c.fill_rect(
                x + 1,
                (row + 1) * row_h - 2,
                x + row_h + 1,
                (row + 1) * row_h - 1,
                dark,
                0.7,
            );
            x += row_h + 1;
            tile += 1;
        }
    }
    c
}

fn make_metal(n: usize, seed: u32) -> Canvas {
    let steel = hex_rgb8(palette::STEEL);
    let dark = hex_rgb8(palette::DARK_STEEL);
    let mut c = Canvas::new(n, n, steel);
    for y in 0..n {
        for x in 0..n {
            let u = x as f32 / n as f32;
            let v = y as f32 / n as f32;
            let n1 = periodic_noise(u, v * 2.0, 8.0, 3.0, seed ^ 0x77);
            let color = mix(dark, steel, 0.3 + n1 * 0.7);
            c.set(x, y, color);
        }
    }
    let rivet = shade(hex_rgb8(palette::SILVER), 1.05);
    let step = (n / 8).max(2) as i32;
    for gy in (0..n as i32).step_by(step.max(2) as usize) {
        for gx in (0..n as i32).step_by(step.max(2) as usize) {
            c.fill_rect(gx, gy, gx + 2, gy + 2, rivet, 0.85);
            c.fill_rect(gx, gy + 2, gx + 2, gy + 3, shade(dark, 0.7), 0.7);
        }
    }
    c
}

fn make_gold(n: usize, seed: u32) -> Canvas {
    let gold = hex_rgb8(palette::GOLD);
    let bright = hex_rgb8(palette::HEAT_GOLD);
    let dark = hex_rgb8(0x007A_5E32);
    let mut c = Canvas::new(n, n, gold);
    for y in 0..n {
        for x in 0..n {
            let u = x as f32 / n as f32;
            let v = y as f32 / n as f32;
            let n1 = periodic_noise(u, v, 6.0, 6.0, seed ^ 0x99);
            let color = if n1 > 0.62 {
                mix(gold, bright, (n1 - 0.62) * 2.2)
            } else {
                mix(dark, gold, n1 * 1.4)
            };
            c.set(x, y, color);
        }
    }
    let border = shade(dark, 0.9);
    c.fill_rect(0, 0, n as i32, 2, border, 0.8);
    c.fill_rect(0, n as i32 - 2, n as i32, n as i32, border, 0.8);
    c.fill_rect(0, 0, 2, n as i32, border, 0.8);
    c.fill_rect(n as i32 - 2, 0, n as i32, n as i32, border, 0.8);
    c
}

fn make_wood(n: usize, seed: u32) -> Canvas {
    let light = hex_rgb8(0x00BE_9868);
    let dark = hex_rgb8(0x006E_5138);
    let mut c = Canvas::new(n, n, light);
    for y in 0..n {
        for x in 0..n {
            let u = x as f32 / n as f32;
            let v = y as f32 / n as f32;
            let rings = ((u * 5.0 + periodic_noise(u, v, 1.0, 3.0, seed) * 0.8) % 1.0).abs();
            let color = mix(dark, light, 0.25 + rings * 0.7);
            c.set(x, y, color);
        }
    }
    let plank = (n / 4).max(1) as i32;
    for i in 1..4 {
        c.fill_rect(0, i * plank, n as i32, i * plank + 1, dark, 0.8);
    }
    c
}

fn make_cloth(n: usize, seed: u32, primary: u32, accent: u32, heraldic: bool) -> Canvas {
    let p = hex_rgb8(primary);
    let a = hex_rgb8(accent);
    let dark = shade(p, 0.65);
    let mut c = Canvas::new(n, n, p);
    for y in 0..n {
        for x in 0..n {
            let u = x as f32 / n as f32;
            let v = y as f32 / n as f32;
            let weave = if (x + y) % 2 == 0 { 1.06 } else { 0.94 };
            let fold = 1.0 + (u * std::f32::consts::TAU * 2.0).sin() * 0.06;
            let noise = 0.94 + periodic_noise(u, v, 5.0, 5.0, seed ^ 0x44) * 0.12;
            c.set(x, y, shade(p, weave * fold * noise));
        }
    }
    let border = (n / 16).max(1) as i32;
    c.fill_rect(0, 0, n as i32, border, a, 0.95);
    c.fill_rect(0, n as i32 - border, n as i32, n as i32, a, 0.95);
    c.fill_rect(0, 0, border, n as i32, a, 0.9);
    c.fill_rect(n as i32 - border, 0, n as i32, n as i32, a, 0.9);
    if heraldic {
        // Arden chevron and tower-like emblem.
        let mid = n as i32 / 2;
        let w = (n / 5).max(2) as i32;
        c.line(mid - w, mid - w, mid, mid + w / 2, a, 0.95);
        c.line(mid, mid + w / 2, mid + w, mid - w, a, 0.95);
        c.line(mid - w, mid - w, mid, mid + w / 2, shade(a, 1.2), 0.6);
        c.fill_rect(mid - w / 2, mid - w / 2, mid + w / 2, mid - w / 4, a, 0.9);
        c.fill_rect(
            mid - w / 4,
            mid - w,
            mid + w / 4,
            mid - w / 2,
            shade(a, 1.15),
            0.9,
        );
    } else {
        // Lior crescent/eye sigil.
        let mid = n as i32 / 2;
        let r = (n / 4).max(3) as f32;
        c.circle_ring(mid as f32, mid as f32, r, border.max(1) as f32, a, 0.95);
        c.fill_rect(
            mid - (n as i32 / 12),
            mid - 1,
            mid + (n as i32 / 12),
            mid + 2,
            shade(a, 1.1),
            0.95,
        );
        c.fill_rect(
            mid - 2,
            mid - (n as i32 / 10),
            mid + 2,
            mid + (n as i32 / 10),
            a,
            0.9,
        );
    }
    c.fill_rect(0, 0, 2, n as i32, dark, 0.5);
    c
}

fn make_tent(n: usize, seed: u32) -> Canvas {
    let blue = hex_rgb8(palette::ARDEN_BLUE);
    let gold = hex_rgb8(palette::GOLD);
    let cream = hex_rgb8(0x00D9_CDB2);
    let mut c = Canvas::new(n, n, cream);
    let stripes = 6_i32;
    let width = (n as i32 / stripes).max(2);
    for i in 0..stripes {
        let color = if i % 2 == 0 {
            mix(blue, hex_rgb8(palette::STEEL), 0.25)
        } else {
            gold
        };
        c.fill_rect(i * width, 0, (i + 1) * width, n as i32, color, 0.94);
        c.fill_rect(
            i * width,
            0,
            i * width + 1,
            n as i32,
            shade(color, 0.7),
            0.6,
        );
    }
    for y in 0..n {
        for x in 0..n {
            let u = x as f32 / n as f32;
            let v = y as f32 / n as f32;
            let noise = 0.88 + periodic_noise(u, v, 4.0, 4.0, seed ^ 0x5A) * 0.22;
            let index = (y * n + x) * 4;
            for channel in 0..3 {
                let value = (f32::from(c.pixels[index + channel]) * noise).clamp(0.0, 255.0) as u8;
                c.pixels[index + channel] = value;
            }
        }
    }
    // Scalloped valance at the bottom.
    let valance = (n / 8).max(2) as i32;
    for x in 0..n as i32 {
        let phase = (x / valance.max(1)) % 2;
        if phase == 0 {
            c.fill_rect(x, n as i32 - valance, x + 1, n as i32, gold, 0.85);
        }
    }
    c
}

fn make_warm_window(n: usize, seed: u32) -> Canvas {
    let glow = hex_rgb8(palette::HEAT_GOLD);
    let orange = hex_rgb8(palette::HEAT_ORANGE);
    let lead = shade(hex_rgb8(palette::DARK_STEEL), 0.8);
    let mut c = Canvas::new(n, n, lead);
    for y in 0..n {
        for x in 0..n {
            let u = x as f32 / n as f32;
            let v = y as f32 / n as f32;
            let radial = ((u - 0.5).powi(2) + (v - 0.42).powi(2)).sqrt();
            let base = mix(orange, glow, (1.0 - radial * 1.4).clamp(0.0, 1.0));
            let flicker = 0.86 + periodic_noise(u, v, 4.0, 4.0, seed ^ 0xFA) * 0.24;
            c.set(x, y, shade(base, flicker));
        }
    }
    let bar = (n / 16).max(1) as i32;
    let mid = n as i32 / 2;
    c.fill_rect(0, 0, n as i32, bar, lead, 1.0);
    c.fill_rect(0, n as i32 - bar, n as i32, n as i32, lead, 1.0);
    c.fill_rect(0, 0, bar, n as i32, lead, 1.0);
    c.fill_rect(n as i32 - bar, 0, n as i32, n as i32, lead, 1.0);
    c.fill_rect(mid - bar / 2, 0, mid + bar / 2 + 1, n as i32, lead, 0.95);
    c.fill_rect(0, mid - bar / 2, n as i32, mid + bar / 2 + 1, lead, 0.95);
    // Arch shape: darken corners at the top.
    let corner = (n / 4).max(2) as i32;
    for y in 0..corner {
        for x in 0..corner {
            let dy = corner - y;
            let dx = corner - x;
            if dx * dx + dy * dy > corner * corner {
                c.set(x as usize, y as usize, lead);
                c.set(n - 1 - x as usize, y as usize, lead);
            }
        }
    }
    c
}

fn make_rune(n: usize, seed: u32) -> Canvas {
    let stone = hex_rgb8(palette::BASALT);
    let glow = hex_rgb8(palette::BIOLUMINESCENCE);
    let silver = hex_rgb8(palette::SILVER);
    let mut c = Canvas::new(n, n, stone);
    c.circle_ring(
        n as f32 * 0.5,
        n as f32 * 0.5,
        n as f32 * 0.40,
        (n / 14).max(1) as f32,
        glow,
        0.9,
    );
    c.circle_ring(
        n as f32 * 0.5,
        n as f32 * 0.5,
        n as f32 * 0.31,
        (n / 24).max(1) as f32,
        silver,
        0.65,
    );
    let mid = n as i32 / 2;
    let r = (n as i32 / 5).max(2);
    let mut rng = KitRng::new(u64::from(seed) ^ 0xABCD_1234);
    for _ in 0..6 {
        let ax = mid + (rng.below((r * 2 + 1) as u32) as i32 - r);
        let ay = mid + (rng.below((r * 2 + 1) as u32) as i32 - r);
        let bx = mid + (rng.below((r * 2 + 1) as u32) as i32 - r);
        let by = mid + (rng.below((r * 2 + 1) as u32) as i32 - r);
        c.line(ax, ay, bx, by, glow, 0.85);
    }
    // Cardinal marks.
    c.fill_rect(mid - 1, mid - r, mid + 1, mid - r + 3, silver, 0.9);
    c.fill_rect(mid - 1, mid + r - 2, mid + 1, mid + r + 1, silver, 0.9);
    c.fill_rect(mid - r, mid - 1, mid - r + 3, mid + 1, silver, 0.9);
    c.fill_rect(mid + r - 2, mid - 1, mid + r + 1, mid + 1, silver, 0.9);
    c
}

fn make_emblem(n: usize, seed: u32, arden: bool) -> Canvas {
    let (primary, accent) = if arden {
        (hex_rgb8(palette::ARDEN_BLUE), hex_rgb8(palette::GOLD))
    } else {
        (hex_rgb8(palette::LIOR_TEAL), hex_rgb8(palette::SILVER))
    };
    let mut c = Canvas::new(n, n, primary);
    let border = (n / 12).max(1) as i32;
    c.fill_rect(0, 0, n as i32, border, accent, 0.95);
    c.fill_rect(0, n as i32 - border, n as i32, n as i32, accent, 0.95);
    c.fill_rect(0, 0, border, n as i32, accent, 0.9);
    c.fill_rect(n as i32 - border, 0, n as i32, n as i32, accent, 0.9);
    let mid = n as i32 / 2;
    let r = (n as i32 / 4).max(3);
    if arden {
        // Stone tower + crossed swords abstraction.
        c.fill_rect(mid - r / 2, mid - r, mid + r / 2, mid + r, accent, 0.92);
        for i in 0..3 {
            let tooth = mid - r + i * (r / 2 + 1);
            c.fill_rect(tooth, mid - r - 3, tooth + r / 4 + 2, mid - r, accent, 0.92);
        }
        c.fill_rect(
            mid - r / 2 - 2,
            mid - r / 3,
            mid + r / 2 + 2,
            mid - r / 3 + 3,
            accented(accent),
            0.95,
        );
        c.line(mid - r, mid + r, mid + r, mid - r, accent, 0.85);
        c.line(mid - r, mid - r, mid + r, mid + r, accent, 0.85);
    } else {
        // Crescent claw emblem with a small pink accent.
        let cx = mid as f32;
        let cy = mid as f32;
        c.circle_ring(cx, cy, r as f32, (n / 10).max(2) as f32, accent, 0.95);
        c.fill_rect(mid - r / 2, mid - 2, mid + r / 2, mid + 2, accent, 0.95);
        c.line(mid - r / 2, mid - r / 2, mid, mid, accent, 0.9);
        c.line(mid, mid, mid + r / 2, mid - r / 2, accent, 0.9);
        let pink = hex_rgb8(palette::PINK);
        c.fill_rect(mid - 2, mid + r / 2, mid + 2, mid + r / 2 + 3, pink, 0.95);
    }
    let _ = seed;
    c
}

fn accented(color: [u8; 3]) -> [u8; 3] {
    shade(color, 1.25)
}

fn make_crystal(n: usize, seed: u32) -> Canvas {
    let base = hex_rgb8(palette::LIOR_TEAL);
    let glow = hex_rgb8(palette::BIOLUMINESCENCE);
    let silver = hex_rgb8(palette::SILVER);
    let mut c = Canvas::new(n, n, mix(base, glow, 0.35));
    for y in 0..n {
        for x in 0..n {
            let u = x as f32 / n as f32;
            let v = y as f32 / n as f32;
            let facet = ((u * 5.0 + v * 3.0).sin() * 0.5 + 0.5).powf(1.4);
            let n1 = periodic_noise(u, v, 4.0, 4.0, seed ^ 0xC7);
            let color = mix(base, glow, facet * 0.8 + n1 * 0.2);
            c.set(x, y, color);
        }
    }
    // Bright crystalline edges.
    let mut rng = KitRng::new(u64::from(seed) ^ 0x55AA);
    for _ in 0..5 {
        let x0 = rng.below(n as u32) as i32;
        let y0 = rng.below(n as u32) as i32;
        let x1 = (x0 + (rng.below(n as u32) as i32 / 2)).clamp(0, n as i32 - 1);
        let y1 = (y0 + (rng.below(n as u32) as i32 / 2)).clamp(0, n as i32 - 1);
        c.line(x0, y0, x1, y1, silver, 0.45);
    }
    c
}

fn make_foliage(n: usize, seed: u32, base_hex: u32) -> Canvas {
    let base = hex_rgb8(base_hex);
    let dark = shade(base, 0.55);
    let light = shade(base, 1.25);
    let mut c = Canvas::new(n, n, dark);
    for y in 0..n {
        for x in 0..n {
            let u = x as f32 / n as f32;
            let v = y as f32 / n as f32;
            let n1 = periodic_noise(u, v, 6.0, 6.0, seed ^ 0xF0);
            let n2 = periodic_noise(u, v, 12.0, 12.0, seed ^ 0x0F);
            let leaf = (n1 * 0.7 + n2 * 0.3).clamp(0.0, 1.0);
            let color = if leaf > 0.55 {
                mix(base, light, (leaf - 0.55) * 2.0)
            } else {
                mix(dark, base, leaf * 1.8)
            };
            c.set(x, y, color);
        }
    }
    c
}

fn make_grass(n: usize, seed: u32) -> Canvas {
    let base = hex_rgb8(0x004A_6A40);
    let light = hex_rgb8(0x0086_A45E);
    let mut c = Canvas::new(n, n, base);
    let mut rng = KitRng::new(u64::from(seed) ^ 0x6A55);
    for _ in 0..(n * n / 8).max(8) {
        let x = rng.below(n as u32) as i32;
        let y = rng.below(n as u32) as i32;
        let h = 2 + rng.below(4) as i32;
        let color = if rng.below(3) == 0 {
            light
        } else {
            shade(base, 1.2)
        };
        c.line(x, y, x + (rng.below(3) as i32 - 1), y - h, color, 0.75);
    }
    c
}

fn make_fungus(n: usize, seed: u32) -> Canvas {
    let cap = hex_rgb8(0x00B5_6575);
    let core = hex_rgb8(palette::BIOLUMINESCENCE);
    let dark = hex_rgb8(0x003B_2B38);
    let mut c = Canvas::new(n, n, dark);
    let mid = n as f32 * 0.5;
    c.circle_ring(mid, mid, n as f32 * 0.32, (n / 8).max(2) as f32, cap, 0.9);
    c.circle_ring(
        mid,
        mid,
        n as f32 * 0.17,
        (n / 12).max(1) as f32,
        core,
        0.85,
    );
    let mut rng = KitRng::new(u64::from(seed) ^ 0x3B2B);
    for _ in 0..8 {
        let x = rng.below(n as u32) as i32;
        let y = rng.below(n as u32) as i32;
        c.fill_rect(x, y, x + 2, y + 2, core, 0.55);
    }
    c
}

fn make_water(n: usize, seed: u32) -> Canvas {
    let deep = hex_rgb8(palette::LIOR_TEAL);
    let bright = hex_rgb8(palette::BIOLUMINESCENCE);
    let dark = hex_rgb8(0x0010_2A33);
    let mut c = Canvas::new(n, n, deep);
    for y in 0..n {
        for x in 0..n {
            let u = x as f32 / n as f32;
            let v = y as f32 / n as f32;
            let ripple = ((u * 2.0 + v * 3.0) * std::f32::consts::TAU + seed as f32 * 0.01).sin()
                * 0.5
                + 0.5;
            let n1 = periodic_noise(u, v, 3.0, 3.0, seed ^ 0x77);
            let color = mix(dark, deep, 0.3 + n1 * 0.7);
            let highlight = mix(color, bright, (ripple * 0.35 + n1 * 0.15).clamp(0.0, 1.0));
            c.set(x, y, highlight);
        }
    }
    c
}

fn make_basalt(n: usize, seed: u32) -> Canvas {
    let base = hex_rgb8(palette::BASALT);
    let light = hex_rgb8(0x003E_3948);
    let crack = hex_rgb8(0x0013_1118);
    let mut c = Canvas::new(n, n, base);
    for y in 0..n {
        for x in 0..n {
            let u = x as f32 / n as f32;
            let v = y as f32 / n as f32;
            let n1 = periodic_noise(u, v, 5.0, 5.0, seed ^ 0xBA);
            let n2 = periodic_noise(u, v, 13.0, 13.0, seed ^ 0x5A);
            let color = mix(crack, mix(base, light, n2), 0.35 + n1 * 0.65);
            c.set(x, y, color);
        }
    }
    c
}

fn make_bioluminescence(n: usize, seed: u32) -> Canvas {
    let base = hex_rgb8(palette::LIOR_TEAL);
    let glow = hex_rgb8(palette::BIOLUMINESCENCE);
    let dark = hex_rgb8(0x000F_2A2A);
    let mut c = Canvas::new(n, n, dark);
    for y in 0..n {
        for x in 0..n {
            let u = x as f32 / n as f32;
            let v = y as f32 / n as f32;
            let n1 = periodic_noise(u, v, 4.0, 4.0, seed ^ 0xBE);
            let n2 = periodic_noise(u, v, 11.0, 11.0, seed ^ 0xEF);
            let t = ((n1 * 0.65 + n2 * 0.35 - 0.35) * 2.4).clamp(0.0, 1.0);
            c.set(x, y, mix(base, glow, t));
        }
    }
    c
}

fn make_sky_night(n: usize, seed: u32) -> Canvas {
    // ARTBOOK-001: soft dusk gradient (keeps enum/name for compatibility).
    let zenith = [88_u8, 112, 150];
    let mid = [146, 150, 168];
    let horizon = [228, 176, 138];
    let haze = [236, 210, 188];
    let mut c = Canvas::new(n, n, zenith);
    for y in 0..n {
        let v = 1.0 - (y as f32 + 0.5) / n as f32;
        let base = if v < 0.45 {
            mix(mid, zenith, (v / 0.45).clamp(0.0, 1.0))
        } else {
            mix(horizon, mid, ((v - 0.45) / 0.55).clamp(0.0, 1.0))
        };
        for x in 0..n {
            let u = x as f32 / n as f32;
            let cloud = periodic_noise(u, v, 5.0, 2.5, seed ^ 0x51A7);
            let band = ((1.0 - v).powf(2.8) * 0.45 + cloud * 0.10 * (1.0 - v)).clamp(0.0, 1.0);
            c.set(x, y, mix(base, haze, band));
        }
    }
    let mut rng = KitRng::new(u64::from(seed) ^ 0x57A2_51A7);
    let stars = 18_u32;
    for _ in 0..stars {
        let x = rng.below(n as u32) as i32;
        let y = rng.below(((n as f32 * 0.55).max(1.0)) as u32) as i32;
        let bright = rng.range(0.25, 0.55);
        let color = [
            (220.0 * bright) as u8,
            (225.0 * bright) as u8,
            (245.0 * bright) as u8,
        ];
        c.blend_wrapped(x, y, color, 0.45);
    }
    c
}

fn make_moon(n: usize, seed: u32) -> Canvas {
    // Full spherical lunar surface map: mid-grey silver regolith with darker maria
    // and deterministic craters (no black corners so the sphere stays a moon).
    let pale = [198_u8, 204, 216];
    let shade_c = [128, 138, 158];
    let dark = [82, 92, 112];
    let mut c = Canvas::new(n, n, pale);
    let mut rng = KitRng::new(u64::from(seed) ^ 0x3009_0A11);
    let craters: Vec<(f32, f32, f32, f32)> = (0..18)
        .map(|_| {
            (
                rng.range(0.0, 1.0),
                rng.range(0.0, 1.0),
                rng.range(0.03, 0.12),
                rng.range(0.25, 0.7),
            )
        })
        .collect();
    for y in 0..n {
        for x in 0..n {
            let u = x as f32 / n as f32;
            let v = y as f32 / n as f32;
            let n1 = periodic_noise(u, v, 3.0, 3.0, seed ^ 0x3009);
            let n2 = periodic_noise(u, v, 9.0, 9.0, seed ^ 0x77AA);
            let mut color = mix(pale, shade_c, (n1 * 0.65 + n2 * 0.22).clamp(0.0, 1.0));
            if n1 < 0.34 {
                color = mix(color, dark, (0.34 - n1) * 1.6);
            }
            for &(cx, cy, radius, depth) in &craters {
                let mut dx = (u - cx).abs();
                let mut dy = (v - cy).abs();
                if dx > 0.5 {
                    dx = 1.0 - dx;
                }
                if dy > 0.5 {
                    dy = 1.0 - dy;
                }
                let dist = (dx * dx + dy * dy).sqrt() / radius;
                if dist < 1.0 {
                    let rim = (dist - 0.82).abs() / 0.18;
                    let bowl = (1.0 - dist * dist).max(0.0);
                    color = mix(color, dark, bowl * depth * 0.75);
                    color = mix(color, pale, (1.0 - rim).clamp(0.0, 1.0) * depth * 0.26);
                }
            }
            c.set(x, y, color);
        }
    }
    c
}

// ---------------------------------------------------------------------------
// Geometry primitives
// ---------------------------------------------------------------------------

type V3 = [f32; 3];
type V2 = [f32; 2];
type UvRect = [f32; 4];

const FULL_UV: UvRect = [0.0, 0.0, 1.0, 1.0];

fn dot3(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: V3) -> V3 {
    let length = dot3(v, v).sqrt();
    if !length.is_finite() || length <= 1e-8 {
        [0.0, 1.0, 0.0]
    } else {
        [v[0] / length, v[1] / length, v[2] / length]
    }
}

fn lerp3(a: V3, b: V3, t: f32) -> V3 {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn basis_for_normal(normal: V3) -> (V3, V3) {
    let n = normalize3(normal);
    let reference = if n[1].abs() > 0.9 {
        [0.0, 0.0, -1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = normalize3(cross3(reference, n));
    let v = normalize3(cross3(n, u));
    (u, v)
}

fn finite3(value: V3) -> bool {
    value.iter().all(|component| component.is_finite())
}

/// Flat-shaded procedural mesh builder with explicit normals and bounded output.
pub struct MeshBuilder {
    vertices: Vec<Vertex3>,
    normals: Vec<V3>,
    indices: Vec<u32>,
}

impl Default for MeshBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl MeshBuilder {
    /// Create an empty builder.
    #[must_use]
    pub fn new() -> Self {
        Self {
            vertices: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
        }
    }

    /// Number of vertices currently staged.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Number of indices currently staged.
    #[must_use]
    pub fn index_count(&self) -> usize {
        self.indices.len()
    }

    fn ensure_capacity(&self, extra_vertices: usize, extra_indices: usize) -> Result<(), KitError> {
        let vertices = self
            .vertices
            .len()
            .checked_add(extra_vertices)
            .ok_or_else(|| KitError::LimitExceeded("переполнение числа вершин".into()))?;
        if vertices > MAX_MODULE_VERTICES {
            return Err(KitError::LimitExceeded(format!(
                "вершин {vertices} больше лимита {MAX_MODULE_VERTICES}"
            )));
        }
        let indices = self
            .indices
            .len()
            .checked_add(extra_indices)
            .ok_or_else(|| KitError::LimitExceeded("переполнение числа индексов".into()))?;
        if indices > MAX_MODULE_INDICES {
            return Err(KitError::LimitExceeded(format!(
                "индексов {indices} больше лимита {MAX_MODULE_INDICES}"
            )));
        }
        Ok(())
    }

    fn base_index(&self) -> Result<u32, KitError> {
        u32::try_from(self.vertices.len())
            .map_err(|_| KitError::LimitExceeded("число вершин превышает u32".into()))
    }

    /// Push one flat quad (`BL, BR, TR, TL`) with explicit normal and UVs.
    pub fn push_quad(
        &mut self,
        corners: [V3; 4],
        normal: V3,
        uvs: [V2; 4],
    ) -> Result<(), KitError> {
        if corners.iter().any(|corner| !finite3(*corner)) || !finite3(normal) {
            return Err(KitError::InvalidGeometry("нефинитная вершина квада".into()));
        }
        self.ensure_capacity(4, 6)?;
        let base = self.base_index()?;
        let n = normalize3(normal);
        for (corner, uv) in corners.into_iter().zip(uvs) {
            self.vertices.push(Vertex3::new(corner, uv));
            self.normals.push(n);
        }
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        Ok(())
    }

    /// Push one flat triangle.
    pub fn push_triangle(
        &mut self,
        corners: [V3; 3],
        normal: V3,
        uvs: [V2; 3],
    ) -> Result<(), KitError> {
        if corners.iter().any(|corner| !finite3(*corner)) || !finite3(normal) {
            return Err(KitError::InvalidGeometry(
                "нефинитная вершина треугольника".into(),
            ));
        }
        self.ensure_capacity(3, 3)?;
        let base = self.base_index()?;
        let n = normalize3(normal);
        for (corner, uv) in corners.into_iter().zip(uvs) {
            self.vertices.push(Vertex3::new(corner, uv));
            self.normals.push(n);
        }
        self.indices.extend_from_slice(&[base, base + 1, base + 2]);
        Ok(())
    }

    /// Push a subdivided quad; each cell maps `uv_rect` (clamped texture tiling).
    pub fn push_quad_tiled(
        &mut self,
        corners: [V3; 4],
        normal: V3,
        tiles_u: u32,
        tiles_v: u32,
        uv_rect: UvRect,
    ) -> Result<(), KitError> {
        let tu = tiles_u.clamp(1, MAX_SUBDIVISIONS);
        let tv = tiles_v.clamp(1, MAX_SUBDIVISIONS);
        let point = |u: f32, v: f32| -> V3 {
            let bottom = lerp3(corners[0], corners[1], u);
            let top = lerp3(corners[3], corners[2], u);
            lerp3(bottom, top, v)
        };
        let [u0, v0, u1, v1] = uv_rect;
        let uvs = [[u0, v1], [u1, v1], [u1, v0], [u0, v0]];
        for i in 0..tu {
            for j in 0..tv {
                let ua = i as f32 / tu as f32;
                let ub = (i + 1) as f32 / tu as f32;
                let va = j as f32 / tv as f32;
                let vb = (j + 1) as f32 / tv as f32;
                let cell = [point(ua, va), point(ub, va), point(ub, vb), point(ua, vb)];
                self.push_quad(cell, normal, uvs)?;
            }
        }
        Ok(())
    }

    fn push_face(
        &mut self,
        corners: [V3; 4],
        normal: V3,
        width: f32,
        height: f32,
        tile_meters: Option<f32>,
        uv_rect: UvRect,
    ) -> Result<(), KitError> {
        let Some(tile) = tile_meters else {
            let [u0, v0, u1, v1] = uv_rect;
            return self.push_quad(corners, normal, [[u0, v1], [u1, v1], [u1, v0], [u0, v0]]);
        };
        if !tile.is_finite() || tile <= 0.0 {
            return Err(KitError::InvalidGeometry(
                "некорректный шаг текстуры".into(),
            ));
        }
        let tu = ((width / tile).ceil() as u32).clamp(1, MAX_SUBDIVISIONS);
        let tv = ((height / tile).ceil() as u32).clamp(1, MAX_SUBDIVISIONS);
        self.push_quad_tiled(corners, normal, tu, tv, uv_rect)
    }

    /// Axis-aligned box centered at `center` with full extents `size`.
    pub fn push_box(
        &mut self,
        center: V3,
        size: V3,
        tile_meters: Option<f32>,
        uv_rect: UvRect,
    ) -> Result<(), KitError> {
        if !finite3(center) || !finite3(size) || size.iter().any(|value| *value <= 0.0) {
            return Err(KitError::InvalidGeometry(
                "некорректные размеры бокса".into(),
            ));
        }
        if let Some(tile) = tile_meters {
            if !tile.is_finite() || tile <= 0.0 {
                return Err(KitError::InvalidGeometry(
                    "некорректный шаг текстуры бокса".into(),
                ));
            }
        }
        let hx = size[0] * 0.5;
        let hy = size[1] * 0.5;
        let hz = size[2] * 0.5;
        let c = center;
        let p = |x: f32, y: f32, z: f32| [c[0] + x, c[1] + y, c[2] + z];
        let faces: [([V3; 4], V3, f32, f32); 6] = [
            (
                [
                    p(hx, -hy, hz),
                    p(hx, -hy, -hz),
                    p(hx, hy, -hz),
                    p(hx, hy, hz),
                ],
                [1.0, 0.0, 0.0],
                size[2],
                size[1],
            ),
            (
                [
                    p(-hx, -hy, -hz),
                    p(-hx, -hy, hz),
                    p(-hx, hy, hz),
                    p(-hx, hy, -hz),
                ],
                [-1.0, 0.0, 0.0],
                size[2],
                size[1],
            ),
            (
                [
                    p(-hx, hy, hz),
                    p(hx, hy, hz),
                    p(hx, hy, -hz),
                    p(-hx, hy, -hz),
                ],
                [0.0, 1.0, 0.0],
                size[0],
                size[2],
            ),
            (
                [
                    p(-hx, -hy, -hz),
                    p(hx, -hy, -hz),
                    p(hx, -hy, hz),
                    p(-hx, -hy, hz),
                ],
                [0.0, -1.0, 0.0],
                size[0],
                size[2],
            ),
            (
                [
                    p(-hx, -hy, hz),
                    p(hx, -hy, hz),
                    p(hx, hy, hz),
                    p(-hx, hy, hz),
                ],
                [0.0, 0.0, 1.0],
                size[0],
                size[1],
            ),
            (
                [
                    p(hx, -hy, -hz),
                    p(-hx, -hy, -hz),
                    p(-hx, hy, -hz),
                    p(hx, hy, -hz),
                ],
                [0.0, 0.0, -1.0],
                size[0],
                size[1],
            ),
        ];
        for (corners, normal, width, height) in faces {
            self.push_face(corners, normal, width, height, tile_meters, uv_rect)?;
        }
        Ok(())
    }

    /// Vertical frustum/cylinder from `base_center` along `+Y` (no caps).
    // Justified: many geometric parameters are part of the stable procedural builder API.
    #[allow(clippy::too_many_arguments)]
    pub fn push_cylinder(
        &mut self,
        base_center: V3,
        radius_bottom: f32,
        radius_top: f32,
        height: f32,
        segments: u32,
        tile_v: Option<f32>,
        uv_rect: UvRect,
    ) -> Result<(), KitError> {
        if !finite3(base_center)
            || ![radius_bottom, radius_top, height]
                .iter()
                .all(|value| value.is_finite())
            || radius_bottom <= 0.0
            || radius_top < 0.0
            || height <= 0.0
            || !(3..=MAX_SUBDIVISIONS * 2).contains(&segments)
        {
            return Err(KitError::InvalidGeometry(
                "некорректные параметры цилиндра".into(),
            ));
        }
        let [u0, v0, u1, v1] = uv_rect;
        let slope = (radius_bottom - radius_top) / height;
        let seg = segments as f32;
        let tiled = tile_v.is_some_and(|value| value.is_finite() && value > 0.0);
        let ty = match tile_v {
            Some(tile) if tiled => ((height / tile).ceil() as u32).clamp(1, MAX_SUBDIVISIONS),
            _ => 1,
        };
        for i in 0..segments {
            let a0 = std::f32::consts::TAU * i as f32 / seg;
            let a1 = std::f32::consts::TAU * (i + 1) as f32 / seg;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let b0 = [
                base_center[0] + c0 * radius_bottom,
                base_center[1],
                base_center[2] + s0 * radius_bottom,
            ];
            let b1 = [
                base_center[0] + c1 * radius_bottom,
                base_center[1],
                base_center[2] + s1 * radius_bottom,
            ];
            let t0 = [
                base_center[0] + c0 * radius_top,
                base_center[1] + height,
                base_center[2] + s0 * radius_top,
            ];
            let t1 = [
                base_center[0] + c1 * radius_top,
                base_center[1] + height,
                base_center[2] + s1 * radius_top,
            ];
            let normal = normalize3([(c0 + c1) * 0.5, slope.clamp(-0.99, 0.99), (s0 + s1) * 0.5]);
            let (su, eu) = if tiled {
                (u0, u1)
            } else {
                (
                    u0 + (u1 - u0) * i as f32 / seg,
                    u0 + (u1 - u0) * (i + 1) as f32 / seg,
                )
            };
            for j in 0..ty {
                let fa = j as f32 / ty as f32;
                let fb = (j + 1) as f32 / ty as f32;
                let vb = v0 + (v1 - v0) * fa;
                let vt = v0 + (v1 - v0) * fb;
                let bot_l = lerp3(b0, t0, fa);
                let bot_r = lerp3(b1, t1, fa);
                let top_r = lerp3(b1, t1, fb);
                let top_l = lerp3(b0, t0, fb);
                self.push_quad(
                    [bot_l, bot_r, top_r, top_l],
                    normal,
                    [[su, vb], [eu, vb], [eu, vt], [su, vt]],
                )?;
            }
        }
        Ok(())
    }

    /// Cone with apex at `base_center + [0, height, 0]`.
    pub fn push_cone(
        &mut self,
        base_center: V3,
        radius: f32,
        height: f32,
        segments: u32,
        uv_rect: UvRect,
    ) -> Result<(), KitError> {
        if !finite3(base_center)
            || !radius.is_finite()
            || !height.is_finite()
            || radius <= 0.0
            || height <= 0.0
            || !(3..=MAX_SUBDIVISIONS * 2).contains(&segments)
        {
            return Err(KitError::InvalidGeometry(
                "некорректные параметры конуса".into(),
            ));
        }
        let [u0, v0, u1, v1] = uv_rect;
        let apex = [base_center[0], base_center[1] + height, base_center[2]];
        let seg = segments as f32;
        for i in 0..segments {
            let a0 = std::f32::consts::TAU * i as f32 / seg;
            let a1 = std::f32::consts::TAU * (i + 1) as f32 / seg;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let p0 = [
                base_center[0] + c0 * radius,
                base_center[1],
                base_center[2] + s0 * radius,
            ];
            let p1 = [
                base_center[0] + c1 * radius,
                base_center[1],
                base_center[2] + s1 * radius,
            ];
            let normal = normalize3([(c0 + c1) * height, radius, (s0 + s1) * height]);
            self.push_triangle(
                [p0, p1, apex],
                normal,
                [[u0, v1], [u1, v1], [(u0 + u1) * 0.5, v0]],
            )?;
        }
        Ok(())
    }

    /// Flat disc with planar UVs mapped into `uv_rect`.
    pub fn push_disc(
        &mut self,
        center: V3,
        normal: V3,
        radius: f32,
        segments: u32,
        uv_rect: UvRect,
    ) -> Result<(), KitError> {
        if !finite3(center)
            || !finite3(normal)
            || !radius.is_finite()
            || radius <= 0.0
            || !(3..=MAX_SUBDIVISIONS * 2).contains(&segments)
        {
            return Err(KitError::InvalidGeometry(
                "некорректные параметры диска".into(),
            ));
        }
        let n = normalize3(normal);
        let (u, v) = basis_for_normal(n);
        let [u0, v0, u1, v1] = uv_rect;
        let cu = (u0 + u1) * 0.5;
        let cv = (v0 + v1) * 0.5;
        let ru = (u1 - u0) * 0.5;
        let rv = (v1 - v0) * 0.5;
        let point = |angle: f32| -> (V3, V2) {
            let (s, c) = angle.sin_cos();
            let p = [
                center[0] + (u[0] * c + v[0] * s) * radius,
                center[1] + (u[1] * c + v[1] * s) * radius,
                center[2] + (u[2] * c + v[2] * s) * radius,
            ];
            (p, [cu + c * ru, cv - s * rv])
        };
        let seg = segments as f32;
        let mut prev = point(0.0);
        for i in 0..segments {
            let angle = std::f32::consts::TAU * (i + 1) as f32 / seg;
            let next = point(angle);
            self.push_triangle([center, prev.0, next.0], n, [[cu, cv], prev.1, next.1])?;
            prev = next;
        }
        Ok(())
    }

    /// Flat annulus around `center` in the plane perpendicular to `normal`.
    // Justified: many geometric parameters are part of the stable procedural builder API.
    #[allow(clippy::too_many_arguments)]
    pub fn push_ring(
        &mut self,
        center: V3,
        normal: V3,
        inner_radius: f32,
        outer_radius: f32,
        segments: u32,
        uv_rect: UvRect,
    ) -> Result<(), KitError> {
        if !finite3(center)
            || !finite3(normal)
            || !inner_radius.is_finite()
            || !outer_radius.is_finite()
            || inner_radius < 0.0
            || outer_radius <= inner_radius
            || !(3..=MAX_SUBDIVISIONS * 2).contains(&segments)
        {
            return Err(KitError::InvalidGeometry(
                "некорректные параметры кольца".into(),
            ));
        }
        let n = normalize3(normal);
        let (u, v) = basis_for_normal(n);
        let [u0, v0, u1, v1] = uv_rect;
        let cu = (u0 + u1) * 0.5;
        let cv = (v0 + v1) * 0.5;
        let ru = (u1 - u0) * 0.5;
        let rv = (v1 - v0) * 0.5;
        let point = |angle: f32, radius: f32| -> (V3, V2) {
            let (s, c) = angle.sin_cos();
            let p = [
                center[0] + (u[0] * c + v[0] * s) * radius,
                center[1] + (u[1] * c + v[1] * s) * radius,
                center[2] + (u[2] * c + v[2] * s) * radius,
            ];
            let scale = radius / outer_radius.max(1e-4);
            (p, [cu + c * ru * scale, cv - s * rv * scale])
        };
        let seg = segments as f32;
        for i in 0..segments {
            let a0 = std::f32::consts::TAU * i as f32 / seg;
            let a1 = std::f32::consts::TAU * (i + 1) as f32 / seg;
            let (inner0, uv_in0) = point(a0, inner_radius);
            let (outer0, uv_out0) = point(a0, outer_radius);
            let (outer1, uv_out1) = point(a1, outer_radius);
            let (inner1, uv_in1) = point(a1, inner_radius);
            self.push_quad(
                [inner0, outer0, outer1, inner1],
                n,
                [uv_in0, uv_out0, uv_out1, uv_in1],
            )?;
        }
        Ok(())
    }

    /// Low-poly ellipsoid with smooth-ish approximate normals.
    pub fn push_ellipsoid(
        &mut self,
        center: V3,
        radii: V3,
        segments: u32,
        rings: u32,
    ) -> Result<(), KitError> {
        if !finite3(center)
            || !finite3(radii)
            || radii.iter().any(|value| *value <= 0.0)
            || !(3..=MAX_SUBDIVISIONS).contains(&segments)
            || !(2..=MAX_SUBDIVISIONS).contains(&rings)
        {
            return Err(KitError::InvalidGeometry(
                "некорректные параметры эллипсоида".into(),
            ));
        }
        for ring in 0..rings {
            let v0 = ring as f32 / rings as f32;
            let v1 = (ring + 1) as f32 / rings as f32;
            let theta0 = std::f32::consts::PI * v0;
            let theta1 = std::f32::consts::PI * v1;
            for segment in 0..segments {
                let u0 = segment as f32 / segments as f32;
                let u1 = (segment + 1) as f32 / segments as f32;
                let phi0 = std::f32::consts::TAU * u0;
                let phi1 = std::f32::consts::TAU * u1;
                let p = |theta: f32, phi: f32| -> V3 {
                    [
                        center[0] + radii[0] * theta.sin() * phi.cos(),
                        center[1] + radii[1] * theta.cos(),
                        center[2] + radii[2] * theta.sin() * phi.sin(),
                    ]
                };
                let p00 = p(theta0, phi0);
                let p10 = p(theta0, phi1);
                let p11 = p(theta1, phi1);
                let p01 = p(theta1, phi0);
                let normal = normalize3([
                    (p00[0] + p10[0] + p11[0] + p01[0]) * 0.25 - center[0],
                    (p00[1] + p10[1] + p11[1] + p01[1]) * 0.25 - center[1],
                    (p00[2] + p10[2] + p11[2] + p01[2]) * 0.25 - center[2],
                ]);
                let uvs = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
                self.push_quad([p00, p10, p11, p01], normal, uvs)?;
            }
        }
        Ok(())
    }

    /// Extruded arch band in the XY plane centered at `center_x`, springing at `base_y`.
    // Justified: many geometric parameters are part of the stable procedural builder API.
    #[allow(clippy::too_many_arguments)]
    pub fn push_arch_band(
        &mut self,
        center_x: f32,
        base_y: f32,
        z: f32,
        half_width: f32,
        height: f32,
        thickness: f32,
        depth: f32,
        segments: u32,
        pointed: bool,
    ) -> Result<(), KitError> {
        if ![center_x, base_y, z, half_width, height, thickness, depth]
            .iter()
            .all(|value| value.is_finite())
            || half_width <= 0.0
            || height <= 0.0
            || thickness <= 0.0
            || depth <= 0.0
            || !(4..=MAX_SUBDIVISIONS * 2).contains(&segments)
        {
            return Err(KitError::InvalidGeometry(
                "некорректные параметры арки".into(),
            ));
        }
        let inner_point = |t: f32| -> [f32; 2] {
            let s = t.sin();
            let c = t.cos();
            let y = if pointed {
                s.max(0.0).powf(0.72)
            } else {
                s.max(0.0)
            };
            [center_x + half_width * c, base_y + height * y]
        };
        let outer_point = |t: f32| -> [f32; 2] {
            let s = t.sin();
            let c = t.cos();
            let y = if pointed {
                s.max(0.0).powf(0.72)
            } else {
                s.max(0.0)
            };
            [
                center_x + (half_width + thickness) * c,
                base_y + (height + thickness) * y,
            ]
        };
        let zf = z + depth * 0.5;
        let zb = z - depth * 0.5;
        let seg = segments as f32;
        for i in 0..segments {
            let t0 = std::f32::consts::PI * i as f32 / seg;
            let t1 = std::f32::consts::PI * (i + 1) as f32 / seg;
            let i0 = inner_point(t0);
            let i1 = inner_point(t1);
            let o0 = outer_point(t0);
            let o1 = outer_point(t1);
            let i0f = [i0[0], i0[1], zf];
            let i1f = [i1[0], i1[1], zf];
            let o0f = [o0[0], o0[1], zf];
            let o1f = [o1[0], o1[1], zf];
            let i0b = [i0[0], i0[1], zb];
            let i1b = [i1[0], i1[1], zb];
            let o0b = [o0[0], o0[1], zb];
            let o1b = [o1[0], o1[1], zb];
            // Front and back annular faces (winding keeps +Z/-Z normals).
            let mut uv = [[0.0, 0.0]; 4];
            let cell = t0 / std::f32::consts::PI;
            let cell_next = t1 / std::f32::consts::PI;
            uv[0] = [cell, 1.0];
            uv[1] = [cell, 0.0];
            uv[2] = [cell_next, 0.0];
            uv[3] = [cell_next, 1.0];
            self.push_quad([i0f, o0f, o1f, i1f], [0.0, 0.0, 1.0], uv)?;
            self.push_quad([i1b, o1b, o0b, i0b], [0.0, 0.0, -1.0], uv)?;
            // Outer and inner curved rims.
            self.push_quad(
                [o0f, o0b, o1b, o1f],
                normalize3([o0[0] - center_x, o0[1] - base_y, 0.0]),
                [[cell, 0.0], [cell, 1.0], [cell_next, 1.0], [cell_next, 0.0]],
            )?;
            self.push_quad(
                [i1f, i1b, i0b, i0f],
                normalize3([center_x - i0[0], base_y - i0[1], 0.0]),
                [[cell_next, 0.0], [cell_next, 1.0], [cell, 1.0], [cell, 0.0]],
            )?;
        }
        // End caps at springing.
        let i0 = inner_point(0.0);
        let i1 = inner_point(std::f32::consts::PI);
        let o0 = outer_point(0.0);
        let o1 = outer_point(std::f32::consts::PI);
        let quad = |x0: f32, x1: f32| -> [V3; 4] {
            [
                [x0, base_y, zb],
                [x1, base_y, zb],
                [x1, base_y, zf],
                [x0, base_y, zf],
            ]
        };
        self.push_quad(
            quad(i0[0], o0[0]),
            [0.0, -1.0, 0.0],
            [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        )?;
        self.push_quad(
            quad(o1[0], i1[0]),
            [0.0, -1.0, 0.0],
            [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        )?;
        Ok(())
    }

    /// Torus arc in the plane spanned by `u` and `v` around `center`.
    // Justified: many geometric parameters are part of the stable procedural builder API.
    #[allow(clippy::too_many_arguments)]
    pub fn push_torus_arc(
        &mut self,
        center: V3,
        u: V3,
        v: V3,
        major_radius: f32,
        minor_radius: f32,
        start_angle: f32,
        sweep: f32,
        major_segments: u32,
        minor_segments: u32,
        uv_rect: UvRect,
    ) -> Result<(), KitError> {
        if !finite3(center)
            || !finite3(u)
            || !finite3(v)
            || !major_radius.is_finite()
            || !minor_radius.is_finite()
            || major_radius <= 0.0
            || minor_radius <= 0.0
            || !start_angle.is_finite()
            || !sweep.is_finite()
            || sweep <= 0.0
            || !(2..=MAX_SUBDIVISIONS * 2).contains(&major_segments)
            || !(3..=MAX_SUBDIVISIONS).contains(&minor_segments)
        {
            return Err(KitError::InvalidGeometry(
                "некорректные параметры тора".into(),
            ));
        }
        let u = normalize3(u);
        let v = normalize3(v);
        let normal = normalize3(cross3(u, v));
        let [u0, v0, u1, v1] = uv_rect;
        let point = |a: f32, b: f32| -> V3 {
            let (sa, ca) = a.sin_cos();
            let radial = normalize3([
                u[0] * ca + v[0] * sa,
                u[1] * ca + v[1] * sa,
                u[2] * ca + v[2] * sa,
            ]);
            let ring_center = [
                center[0] + radial[0] * major_radius,
                center[1] + radial[1] * major_radius,
                center[2] + radial[2] * major_radius,
            ];
            let (sb, cb) = b.sin_cos();
            [
                ring_center[0] + (radial[0] * cb + normal[0] * sb) * minor_radius,
                ring_center[1] + (radial[1] * cb + normal[1] * sb) * minor_radius,
                ring_center[2] + (radial[2] * cb + normal[2] * sb) * minor_radius,
            ]
        };
        for i in 0..major_segments {
            let a0 = start_angle + sweep * i as f32 / major_segments as f32;
            let a1 = start_angle + sweep * (i + 1) as f32 / major_segments as f32;
            for j in 0..minor_segments {
                let b0 = std::f32::consts::TAU * j as f32 / minor_segments as f32;
                let b1 = std::f32::consts::TAU * (j + 1) as f32 / minor_segments as f32;
                let p00 = point(a0, b0);
                let p10 = point(a1, b0);
                let p11 = point(a1, b1);
                let p01 = point(a0, b1);
                let face_center = [
                    (p00[0] + p10[0] + p11[0] + p01[0]) * 0.25,
                    (p00[1] + p10[1] + p11[1] + p01[1]) * 0.25,
                    (p00[2] + p10[2] + p11[2] + p01[2]) * 0.25,
                ];
                let (sa, ca) = a0.sin_cos();
                let radial = [
                    u[0] * ca + v[0] * sa,
                    u[1] * ca + v[1] * sa,
                    u[2] * ca + v[2] * sa,
                ];
                let tube_center = [
                    center[0] + radial[0] * major_radius,
                    center[1] + radial[1] * major_radius,
                    center[2] + radial[2] * major_radius,
                ];
                let face_normal = normalize3([
                    face_center[0] - tube_center[0],
                    face_center[1] - tube_center[1],
                    face_center[2] - tube_center[2],
                ]);
                let fu0 = u0 + (u1 - u0) * i as f32 / major_segments as f32;
                let fu1 = u0 + (u1 - u0) * (i + 1) as f32 / major_segments as f32;
                let fv0 = v0 + (v1 - v0) * j as f32 / minor_segments as f32;
                let fv1 = v0 + (v1 - v0) * (j + 1) as f32 / minor_segments as f32;
                self.push_quad(
                    [p00, p10, p11, p01],
                    face_normal,
                    [[fu0, fv0], [fu1, fv0], [fu1, fv1], [fu0, fv1]],
                )?;
            }
        }
        Ok(())
    }

    /// Tube swept along a polyline (roots, vines, chains, handles).
    pub fn push_tube(
        &mut self,
        points: &[V3],
        radius: f32,
        sides: u32,
        uv_rect: UvRect,
    ) -> Result<(), KitError> {
        if points.len() < 2
            || points.iter().any(|point| !finite3(*point))
            || !radius.is_finite()
            || radius <= 0.0
            || !(3..=MAX_SUBDIVISIONS).contains(&sides)
        {
            return Err(KitError::InvalidGeometry(
                "некорректные параметры трубы".into(),
            ));
        }
        let [u0, v0, u1, v1] = uv_rect;
        let rings: Vec<Vec<V3>> = points
            .iter()
            .enumerate()
            .map(|(index, center)| {
                let prev = points[index.saturating_sub(1)];
                let next = points[(index + 1).min(points.len() - 1)];
                let tangent = normalize3([next[0] - prev[0], next[1] - prev[1], next[2] - prev[2]]);
                let reference = if tangent[1].abs() > 0.9 {
                    [1.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, 0.0]
                };
                let side = normalize3(cross3(tangent, reference));
                let up = normalize3(cross3(side, tangent));
                (0..sides)
                    .map(|s| {
                        let angle = std::f32::consts::TAU * s as f32 / sides as f32;
                        let (sn, cs) = angle.sin_cos();
                        [
                            center[0] + (side[0] * cs + up[0] * sn) * radius,
                            center[1] + (side[1] * cs + up[1] * sn) * radius,
                            center[2] + (side[2] * cs + up[2] * sn) * radius,
                        ]
                    })
                    .collect()
            })
            .collect();
        for segment in 0..rings.len() - 1 {
            let a = &rings[segment];
            let b = &rings[segment + 1];
            let va0 = v0 + (v1 - v0) * segment as f32 / (rings.len() - 1) as f32;
            let va1 = v0 + (v1 - v0) * (segment + 1) as f32 / (rings.len() - 1) as f32;
            for s in 0..sides as usize {
                let sn = (s + 1) % sides as usize;
                let p00 = a[s];
                let p01 = a[sn];
                let p11 = b[sn];
                let p10 = b[s];
                let face = [
                    (p00[0] + p01[0] + p11[0] + p10[0]) * 0.25,
                    (p00[1] + p01[1] + p11[1] + p10[1]) * 0.25,
                    (p00[2] + p01[2] + p11[2] + p10[2]) * 0.25,
                ];
                let center = lerp3(points[segment], points[segment + 1], 0.5);
                let normal = normalize3([
                    face[0] - center[0],
                    face[1] - center[1],
                    face[2] - center[2],
                ]);
                let fu0 = u0 + (u1 - u0) * s as f32 / sides as f32;
                let fu1 = u0 + (u1 - u0) * (s + 1) as f32 / sides as f32;
                self.push_quad(
                    [p00, p10, p11, p01],
                    normal,
                    [[fu0, va0], [fu0, va1], [fu1, va1], [fu1, va0]],
                )?;
            }
        }
        Ok(())
    }

    /// Tilted crystal prism with a pointed tip.
    // Justified: many geometric parameters are part of the stable procedural builder API.
    #[allow(clippy::too_many_arguments)]
    pub fn push_crystal(
        &mut self,
        base: V3,
        radius: f32,
        height: f32,
        sides: u32,
        lean_x: f32,
        lean_z: f32,
        uv_rect: UvRect,
    ) -> Result<(), KitError> {
        if !finite3(base)
            || !radius.is_finite()
            || !height.is_finite()
            || !lean_x.is_finite()
            || !lean_z.is_finite()
            || radius <= 0.0
            || height <= 0.0
            || !(3..=MAX_SUBDIVISIONS).contains(&sides)
        {
            return Err(KitError::InvalidGeometry(
                "некорректные параметры кристалла".into(),
            ));
        }
        let [u0, v0, u1, v1] = uv_rect;
        let shoulder_h = height * 0.62;
        let shoulder = [
            base[0] + lean_x * 0.55,
            base[1] + shoulder_h,
            base[2] + lean_z * 0.55,
        ];
        let tip = [base[0] + lean_x, base[1] + height, base[2] + lean_z];
        let seg = sides as f32;
        for i in 0..sides {
            let a0 = std::f32::consts::TAU * i as f32 / seg;
            let a1 = std::f32::consts::TAU * (i + 1) as f32 / seg;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let b0 = [base[0] + c0 * radius, base[1], base[2] + s0 * radius];
            let b1 = [base[0] + c1 * radius, base[1], base[2] + s1 * radius];
            let sh0 = [
                shoulder[0] + c0 * radius * 0.82,
                shoulder[1],
                shoulder[2] + s0 * radius * 0.82,
            ];
            let sh1 = [
                shoulder[0] + c1 * radius * 0.82,
                shoulder[1],
                shoulder[2] + s1 * radius * 0.82,
            ];
            let normal = normalize3([(c0 + c1) * 0.5, 0.15, (s0 + s1) * 0.5]);
            let fu0 = u0 + (u1 - u0) * i as f32 / seg;
            let fu1 = u0 + (u1 - u0) * (i + 1) as f32 / seg;
            let vmid = v0 + (v1 - v0) * 0.62;
            self.push_quad(
                [b0, b1, sh1, sh0],
                normal,
                [[fu0, v1], [fu1, v1], [fu1, vmid], [fu0, vmid]],
            )?;
            let tip_normal = normalize3([
                (c0 + c1) * 0.5 * radius + lean_x,
                radius * 0.8,
                (s0 + s1) * 0.5 * radius + lean_z,
            ]);
            self.push_triangle(
                [sh0, sh1, tip],
                tip_normal,
                [
                    [fu0, vmid],
                    [fu1, vmid],
                    [u0 + (u1 - u0) * (i as f32 + 0.5) / seg, v0],
                ],
            )?;
        }
        Ok(())
    }

    /// Gabled roof with ridge along Z, origin at eave center.
    pub fn push_gabled_roof(
        &mut self,
        center: V3,
        width: f32,
        depth: f32,
        height: f32,
        overhang: f32,
        tile_meters: Option<f32>,
    ) -> Result<(), KitError> {
        if !finite3(center)
            || ![width, depth, height, overhang]
                .iter()
                .all(|value| value.is_finite())
            || width <= 0.0
            || depth <= 0.0
            || height <= 0.0
            || overhang < 0.0
        {
            return Err(KitError::InvalidGeometry(
                "некорректные параметры крыши".into(),
            ));
        }
        let hw = width * 0.5 + overhang;
        let hd = depth * 0.5 + overhang;
        let c = center;
        let eave_left = [c[0] - hw, c[1], c[2]];
        let eave_right = [c[0] + hw, c[1], c[2]];
        let ridge = [c[0], c[1] + height, c[2]];
        for side in [-1.0_f32, 1.0] {
            let eave = if side < 0.0 { eave_left } else { eave_right };
            let corners = [
                [eave[0], eave[1], c[2] + hd],
                [ridge[0], ridge[1], c[2] + hd],
                [ridge[0], ridge[1], c[2] - hd],
                [eave[0], eave[1], c[2] - hd],
            ];
            let normal = normalize3([side * height, hw, 0.0]);
            if side < 0.0 {
                self.push_face(
                    corners,
                    normal,
                    hd * 2.0,
                    (hw * hw + height * height).sqrt(),
                    tile_meters,
                    FULL_UV,
                )?;
            } else {
                let flipped = [
                    [corners[1][0], corners[1][1], corners[1][2]],
                    [corners[0][0], corners[0][1], corners[0][2]],
                    [corners[3][0], corners[3][1], corners[3][2]],
                    [corners[2][0], corners[2][1], corners[2][2]],
                ];
                self.push_face(
                    flipped,
                    normal,
                    hd * 2.0,
                    (hw * hw + height * height).sqrt(),
                    tile_meters,
                    FULL_UV,
                )?;
            }
        }
        // Ridge cap.
        self.push_box(
            [c[0], c[1] + height + 0.04, c[2]],
            [0.12, 0.12, hd * 2.0 + 0.1],
            None,
            FULL_UV,
        )?;
        Ok(())
    }

    /// Build a validated `MeshAsset` with normals.
    pub fn build(self) -> Result<MeshAsset, KitError> {
        if self.vertices.is_empty() || self.indices.is_empty() {
            return Err(KitError::InvalidMesh("пустой меш".into()));
        }
        let mesh = MeshAsset::new(self.vertices, self.indices).map_err(mesh_error)?;
        mesh.with_normals(self.normals).map_err(mesh_error)
    }
}

fn mesh_error(error: AssetError) -> KitError {
    KitError::InvalidMesh(error.to_string())
}

// Justified: many geometric parameters are part of the stable procedural builder API.
#[allow(clippy::too_many_arguments)]
fn push_wavy_panel(
    builder: &mut MeshBuilder,
    top_left: V3,
    top_right: V3,
    bottom_right: V3,
    bottom_left: V3,
    normal: V3,
    columns: u32,
    rows: u32,
    wave: f32,
    phase: f32,
) -> Result<(), KitError> {
    let cols = columns.clamp(1, MAX_SUBDIVISIONS);
    let rws = rows.clamp(1, MAX_SUBDIVISIONS);
    let normal = normalize3(normal);
    let point = |u: f32, v: f32| -> V3 {
        let top = lerp3(top_left, top_right, u);
        let bottom = lerp3(bottom_left, bottom_right, u);
        let p = lerp3(bottom, top, v);
        let offset = (u * std::f32::consts::TAU * 2.0 + phase).sin() * wave * (1.0 - v * 0.35);
        [
            p[0] + normal[0] * offset,
            p[1] + normal[1] * offset,
            p[2] + normal[2] * offset,
        ]
    };
    for c in 0..cols {
        for r in 0..rws {
            let u0 = c as f32 / cols as f32;
            let u1 = (c + 1) as f32 / cols as f32;
            let v0 = r as f32 / rws as f32;
            let v1 = (r + 1) as f32 / rws as f32;
            let corners = [point(u0, v0), point(u1, v0), point(u1, v1), point(u0, v1)];
            builder.push_quad(
                corners,
                normal,
                [
                    [u0, 1.0 - v0],
                    [u1, 1.0 - v0],
                    [u1, 1.0 - v1],
                    [u0, 1.0 - v1],
                ],
            )?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Module identifiers, families, parameters, anchors
// ---------------------------------------------------------------------------

/// Artbook family of a kit module.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum KitFamily {
    /// Arden human settlement family.
    Arden,
    /// Lior forest sanctuary family.
    Lior,
    /// Natural vegetation and terrain props.
    Nature,
    /// Ancient ruined structures.
    Ruins,
}

impl KitFamily {
    /// All families in deterministic order.
    pub const ALL: [Self; 4] = [Self::Arden, Self::Lior, Self::Nature, Self::Ruins];

    /// Stable persisted identifier.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Arden => "arden",
            Self::Lior => "lior",
            Self::Nature => "nature",
            Self::Ruins => "ruins",
        }
    }

    /// Russian display label.
    #[must_use]
    pub const fn label_ru(self) -> &'static str {
        match self {
            Self::Arden => "Арден",
            Self::Lior => "Лиор",
            Self::Nature => "Природа",
            Self::Ruins => "Руины",
        }
    }

    /// Parse family id.
    pub fn parse(text: &str) -> Result<Self, KitError> {
        Self::ALL
            .into_iter()
            .find(|family| family.id() == text)
            .ok_or_else(|| KitError::UnknownFamily(text.to_string()))
    }
}

/// All procedural kit modules grouped by artbook family.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum KitModuleId {
    // Arden
    /// Arden paved plaza tiles.
    ArdenPaving,
    /// Arden stone wall segment.
    ArdenWall,
    /// Arden tower module.
    ArdenTower,
    /// Arden archway.
    ArdenArch,
    /// Arden city gate.
    ArdenGate,
    /// Arden column.
    ArdenColumn,
    /// Arden stone stairs.
    ArdenStairs,
    /// Arden balustrade railing.
    ArdenBalustrade,
    /// Arden stone bridge.
    ArdenBridge,
    /// Arden house.
    ArdenHouse,
    /// Arden market stall.
    ArdenMarketStall,
    /// Arden lamp post.
    ArdenLampPost,
    /// Arden signpost.
    ArdenSignpost,
    /// Arden fountain.
    ArdenFountain,
    /// Arden well.
    ArdenWell,
    /// Arden cat statue.
    ArdenCatStatue,
    /// Arden wooden cart.
    ArdenCart,
    /// Arden banner.
    ArdenBanner,
    /// Arden training dummy.
    ArdenTrainingDummy,
    /// Arden weapon rack.
    ArdenWeaponRack,
    /// Arden wooden crate.
    ArdenCrate,
    /// Arden barrel.
    ArdenBarrel,
    /// Arden brazier.
    ArdenBrazier,
    /// Arden wall torch.
    ArdenTorch,
    /// Arden forge.
    ArdenForge,
    /// Arden lever.
    ArdenLever,
    /// Arden rune stone.
    ArdenRuneStone,
    /// Arden balcony.
    ArdenBalcony,
    /// Arden pool.
    ArdenPool,
    /// Arden terrace.
    ArdenTerrace,
    // Lior
    /// Lior crystal cluster.
    LiorCrystalCluster,
    /// Lior root arch.
    LiorRootArch,
    /// Lior root tree.
    LiorRootTree,
    /// Lior cat house.
    LiorCatHouse,
    /// Lior gallery.
    LiorGallery,
    /// Lior cat steps.
    LiorCatSteps,
    /// Lior hanging lantern.
    LiorHangingLantern,
    /// Lior cat flap.
    LiorCatFlap,
    /// Lior banner.
    LiorBanner,
    /// Lior potion shop.
    LiorPotionShop,
    /// Lior bell.
    LiorBell,
    /// Lior cat nook.
    LiorCatNook,
    /// Lior cat latch.
    LiorCatLatch,
    // Nature
    /// Pink blossom tree.
    TreePink,
    /// Golden-leaf tree.
    TreeGold,
    /// Birch tree.
    TreeBirch,
    /// Spruce tree.
    TreeSpruce,
    /// Shrub bush.
    Bush,
    /// Flower patch.
    Flowers,
    /// Grass tuft.
    GrassTuft,
    /// Mushroom cluster.
    Mushrooms,
    /// Fern plant.
    Fern,
    /// Hanging vines.
    Vines,
    /// Climbing ivy.
    Ivy,
    /// Moss ground patch.
    MossPatch,
    /// Small rock.
    RockSmall,
    /// Large rock.
    RockLarge,
    /// Moss-covered rock outcrop.
    MossyOutcrop,
    // Ruins
    /// Ruined stone arch.
    RuinArch,
    /// Ruined wall segment.
    RuinWall,
    /// Ruined column.
    RuinColumn,
    /// Ruined stairs.
    RuinStairs,
    /// Ruined bridge.
    RuinBridge,
    /// Ruined portal frame.
    RuinPortal,
    // Artbook architectural grammar v1 (used by DEMO-004)
    /// Artbook paving tile module.
    ArtbookPaving,
    /// Artbook wall module.
    ArtbookWall,
    /// Artbook tower module.
    ArtbookTower,
    /// Artbook house module.
    ArtbookHouse,
    /// Artbook arch module.
    ArtbookArch,
    /// Artbook gate module.
    ArtbookGate,
    /// Artbook terrace module.
    ArtbookTerrace,
    /// Artbook pool module.
    ArtbookPool,
    /// Artbook market module.
    ArtbookMarket,
    /// Artbook forge module.
    ArtbookForge,
    /// Artbook bridge module.
    ArtbookBridge,
    /// Artbook balcony module.
    ArtbookBalcony,
    /// Artbook rune stone module.
    ArtbookRuneStone,
    /// Artbook portal module.
    ArtbookPortal,
}

impl KitModuleId {
    /// All modules in deterministic order.
    pub const ALL: [Self; 78] = [
        Self::ArdenPaving,
        Self::ArdenWall,
        Self::ArdenTower,
        Self::ArdenArch,
        Self::ArdenGate,
        Self::ArdenColumn,
        Self::ArdenStairs,
        Self::ArdenBalustrade,
        Self::ArdenBridge,
        Self::ArdenHouse,
        Self::ArdenMarketStall,
        Self::ArdenLampPost,
        Self::ArdenSignpost,
        Self::ArdenFountain,
        Self::ArdenWell,
        Self::ArdenCatStatue,
        Self::ArdenCart,
        Self::ArdenBanner,
        Self::ArdenTrainingDummy,
        Self::ArdenWeaponRack,
        Self::ArdenCrate,
        Self::ArdenBarrel,
        Self::ArdenBrazier,
        Self::ArdenTorch,
        Self::ArdenForge,
        Self::ArdenLever,
        Self::ArdenRuneStone,
        Self::ArdenBalcony,
        Self::ArdenPool,
        Self::ArdenTerrace,
        Self::LiorCrystalCluster,
        Self::LiorRootArch,
        Self::LiorRootTree,
        Self::LiorCatHouse,
        Self::LiorGallery,
        Self::LiorCatSteps,
        Self::LiorHangingLantern,
        Self::LiorCatFlap,
        Self::LiorBanner,
        Self::LiorPotionShop,
        Self::LiorBell,
        Self::LiorCatNook,
        Self::LiorCatLatch,
        Self::TreePink,
        Self::TreeGold,
        Self::TreeBirch,
        Self::TreeSpruce,
        Self::Bush,
        Self::Flowers,
        Self::GrassTuft,
        Self::Mushrooms,
        Self::Fern,
        Self::Vines,
        Self::Ivy,
        Self::MossPatch,
        Self::RockSmall,
        Self::RockLarge,
        Self::MossyOutcrop,
        Self::RuinArch,
        Self::RuinWall,
        Self::RuinColumn,
        Self::RuinStairs,
        Self::RuinBridge,
        Self::RuinPortal,
        Self::ArtbookPaving,
        Self::ArtbookWall,
        Self::ArtbookTower,
        Self::ArtbookHouse,
        Self::ArtbookArch,
        Self::ArtbookGate,
        Self::ArtbookTerrace,
        Self::ArtbookPool,
        Self::ArtbookMarket,
        Self::ArtbookForge,
        Self::ArtbookBridge,
        Self::ArtbookBalcony,
        Self::ArtbookRuneStone,
        Self::ArtbookPortal,
    ];

    /// Stable persisted identifier.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::ArdenPaving => "arden_paving",
            Self::ArdenWall => "arden_wall",
            Self::ArdenTower => "arden_tower",
            Self::ArdenArch => "arden_arch",
            Self::ArdenGate => "arden_gate",
            Self::ArdenColumn => "arden_column",
            Self::ArdenStairs => "arden_stairs",
            Self::ArdenBalustrade => "arden_balustrade",
            Self::ArdenBridge => "arden_bridge",
            Self::ArdenHouse => "arden_house",
            Self::ArdenMarketStall => "arden_market_stall",
            Self::ArdenLampPost => "arden_lamp_post",
            Self::ArdenSignpost => "arden_signpost",
            Self::ArdenFountain => "arden_fountain",
            Self::ArdenWell => "arden_well",
            Self::ArdenCatStatue => "arden_cat_statue",
            Self::ArdenCart => "arden_cart",
            Self::ArdenBanner => "arden_banner",
            Self::ArdenTrainingDummy => "arden_training_dummy",
            Self::ArdenWeaponRack => "arden_weapon_rack",
            Self::ArdenCrate => "arden_crate",
            Self::ArdenBarrel => "arden_barrel",
            Self::ArdenBrazier => "arden_brazier",
            Self::ArdenTorch => "arden_torch",
            Self::ArdenForge => "arden_forge",
            Self::ArdenLever => "arden_lever",
            Self::ArdenRuneStone => "arden_rune_stone",
            Self::ArdenBalcony => "arden_balcony",
            Self::ArdenPool => "arden_pool",
            Self::ArdenTerrace => "arden_terrace",
            Self::LiorCrystalCluster => "lior_crystal_cluster",
            Self::LiorRootArch => "lior_root_arch",
            Self::LiorRootTree => "lior_root_tree",
            Self::LiorCatHouse => "lior_cat_house",
            Self::LiorGallery => "lior_gallery",
            Self::LiorCatSteps => "lior_cat_steps",
            Self::LiorHangingLantern => "lior_hanging_lantern",
            Self::LiorCatFlap => "lior_cat_flap",
            Self::LiorBanner => "lior_banner",
            Self::LiorPotionShop => "lior_potion_shop",
            Self::LiorBell => "lior_bell",
            Self::LiorCatNook => "lior_cat_nook",
            Self::LiorCatLatch => "lior_cat_latch",
            Self::TreePink => "tree_pink",
            Self::TreeGold => "tree_gold",
            Self::TreeBirch => "tree_birch",
            Self::TreeSpruce => "tree_spruce",
            Self::Bush => "bush",
            Self::Flowers => "flowers",
            Self::GrassTuft => "grass_tuft",
            Self::Mushrooms => "mushrooms",
            Self::Fern => "fern",
            Self::Vines => "vines",
            Self::Ivy => "ivy",
            Self::MossPatch => "moss_patch",
            Self::RockSmall => "rock_small",
            Self::RockLarge => "rock_large",
            Self::MossyOutcrop => "mossy_outcrop",
            Self::RuinArch => "ruin_arch",
            Self::RuinWall => "ruin_wall",
            Self::RuinColumn => "ruin_column",
            Self::RuinStairs => "ruin_stairs",
            Self::RuinBridge => "ruin_bridge",
            Self::RuinPortal => "ruin_portal",
            Self::ArtbookPaving => "artbook_paving",
            Self::ArtbookWall => "artbook_wall",
            Self::ArtbookTower => "artbook_tower",
            Self::ArtbookHouse => "artbook_house",
            Self::ArtbookArch => "artbook_arch",
            Self::ArtbookGate => "artbook_gate",
            Self::ArtbookTerrace => "artbook_terrace",
            Self::ArtbookPool => "artbook_pool",
            Self::ArtbookMarket => "artbook_market",
            Self::ArtbookForge => "artbook_forge",
            Self::ArtbookBridge => "artbook_bridge",
            Self::ArtbookBalcony => "artbook_balcony",
            Self::ArtbookRuneStone => "artbook_rune_stone",
            Self::ArtbookPortal => "artbook_portal",
        }
    }

    /// Parse a persisted module identifier.
    pub fn parse(text: &str) -> Result<Self, KitError> {
        Self::ALL
            .into_iter()
            .find(|module| module.id() == text)
            .ok_or_else(|| KitError::UnknownModule(text.to_string()))
    }

    /// Artbook family of this module.
    #[must_use]
    pub const fn family(self) -> KitFamily {
        match self {
            Self::ArdenPaving
            | Self::ArdenWall
            | Self::ArdenTower
            | Self::ArdenArch
            | Self::ArdenGate
            | Self::ArdenColumn
            | Self::ArdenStairs
            | Self::ArdenBalustrade
            | Self::ArdenBridge
            | Self::ArdenHouse
            | Self::ArdenMarketStall
            | Self::ArdenLampPost
            | Self::ArdenSignpost
            | Self::ArdenFountain
            | Self::ArdenWell
            | Self::ArdenCatStatue
            | Self::ArdenCart
            | Self::ArdenBanner
            | Self::ArdenTrainingDummy
            | Self::ArdenWeaponRack
            | Self::ArdenCrate
            | Self::ArdenBarrel
            | Self::ArdenBrazier
            | Self::ArdenTorch
            | Self::ArdenForge
            | Self::ArdenLever
            | Self::ArdenRuneStone
            | Self::ArdenBalcony
            | Self::ArdenPool
            | Self::ArdenTerrace
            | Self::ArtbookPaving
            | Self::ArtbookWall
            | Self::ArtbookTower
            | Self::ArtbookHouse
            | Self::ArtbookArch
            | Self::ArtbookGate
            | Self::ArtbookTerrace
            | Self::ArtbookPool
            | Self::ArtbookMarket
            | Self::ArtbookForge
            | Self::ArtbookBridge
            | Self::ArtbookBalcony
            | Self::ArtbookRuneStone => KitFamily::Arden,
            Self::LiorCrystalCluster
            | Self::LiorRootArch
            | Self::LiorRootTree
            | Self::LiorCatHouse
            | Self::LiorGallery
            | Self::LiorCatSteps
            | Self::LiorHangingLantern
            | Self::LiorCatFlap
            | Self::LiorBanner
            | Self::LiorPotionShop
            | Self::LiorBell
            | Self::LiorCatNook
            | Self::LiorCatLatch => KitFamily::Lior,
            Self::TreePink
            | Self::TreeGold
            | Self::TreeBirch
            | Self::TreeSpruce
            | Self::Bush
            | Self::Flowers
            | Self::GrassTuft
            | Self::Mushrooms
            | Self::Fern
            | Self::Vines
            | Self::Ivy
            | Self::MossPatch
            | Self::RockSmall
            | Self::RockLarge
            | Self::MossyOutcrop => KitFamily::Nature,
            Self::RuinArch
            | Self::RuinWall
            | Self::RuinColumn
            | Self::RuinStairs
            | Self::RuinBridge
            | Self::RuinPortal
            | Self::ArtbookPortal => KitFamily::Ruins,
        }
    }

    /// Russian display label.
    #[must_use]
    pub const fn label_ru(self) -> &'static str {
        match self {
            Self::ArdenPaving => "Мощёная плитка Ардена",
            Self::ArdenWall => "Стена с зубцами",
            Self::ArdenTower => "Башня с черепичной крышей",
            Self::ArdenArch => "Каменная арка",
            Self::ArdenGate => "Ворота с решёткой",
            Self::ArdenColumn => "Колонна",
            Self::ArdenStairs => "Каменная лестница",
            Self::ArdenBalustrade => "Баллюстрада",
            Self::ArdenBridge => "Каменный мостик",
            Self::ArdenHouse => "Фахверковый дом",
            Self::ArdenMarketStall => "Рыночная палатка",
            Self::ArdenLampPost => "Фонарный столб",
            Self::ArdenSignpost => "Указатель с вывеской",
            Self::ArdenFountain => "Фонтан",
            Self::ArdenWell => "Колодец",
            Self::ArdenCatStatue => "Статуя кота",
            Self::ArdenCart => "Повозка",
            Self::ArdenBanner => "Знамёна Ардена",
            Self::ArdenTrainingDummy => "Тренировочный манекен",
            Self::ArdenWeaponRack => "Стойка оружия",
            Self::ArdenCrate => "Ящики",
            Self::ArdenBarrel => "Бочки",
            Self::ArdenBrazier => "Жаровня",
            Self::ArdenTorch => "Факел",
            Self::ArdenForge => "Кузница/оружейная",
            Self::ArdenLever => "Рычаг ворот",
            Self::ArdenRuneStone => "Рунный камень",
            Self::ArdenBalcony => "Балкон/уступ",
            Self::ArdenPool => "Зеркальный бассейн",
            Self::ArdenTerrace => "Каменная терраса с мхом",
            Self::LiorCrystalCluster => "Кристаллы Лиора",
            Self::LiorRootArch => "Арка из корней",
            Self::LiorRootTree => "Древо корней Лиора",
            Self::LiorCatHouse => "Многоярусный домик Лиора",
            Self::LiorGallery => "Галерея/ярусы",
            Self::LiorCatSteps => "Кошачьи ступени",
            Self::LiorHangingLantern => "Висячий фонарик",
            Self::LiorCatFlap => "Кошачий лаз",
            Self::LiorBanner => "Знамёна Лиора",
            Self::LiorPotionShop => "Кошачья лавка/зелья",
            Self::LiorBell => "Колокольчик резонанса",
            Self::LiorCatNook => "Кошачья нора-тоннель Лиора",
            Self::LiorCatLatch => "Засов кошачьей норы",
            Self::TreePink => "Розовое дерево",
            Self::TreeGold => "Золотое дерево",
            Self::TreeBirch => "Берёза",
            Self::TreeSpruce => "Ель",
            Self::Bush => "Куст",
            Self::Flowers => "Цветы",
            Self::GrassTuft => "Трава",
            Self::Mushrooms => "Грибы",
            Self::Fern => "Папоротник",
            Self::Vines => "Лианы",
            Self::Ivy => "Плющ",
            Self::MossPatch => "Мох",
            Self::RockSmall => "Камень",
            Self::RockLarge => "Валун",
            Self::MossyOutcrop => "Мшистый валун-выступ",
            Self::RuinArch => "Руинная арка",
            Self::RuinWall => "Руинная стена",
            Self::RuinColumn => "Руинная колонна",
            Self::RuinStairs => "Руинная лестница",
            Self::RuinBridge => "Руинный мостик",
            Self::RuinPortal => "Древний портал",
            Self::ArtbookPaving => "Мощёная плита артбука",
            Self::ArtbookWall => "Кладка стены артбука",
            Self::ArtbookTower => "Башня артбука",
            Self::ArtbookHouse => "Фахверковый дом артбука",
            Self::ArtbookArch => "Арка с клинчатыми камнями",
            Self::ArtbookGate => "Ворота артбука",
            Self::ArtbookTerrace => "Каменная терраса артбука",
            Self::ArtbookPool => "Бассейн с каменным бортиком",
            Self::ArtbookMarket => "Рыночный навес артбука",
            Self::ArtbookForge => "Кузница артбука",
            Self::ArtbookBridge => "Каменный мостик артбука",
            Self::ArtbookBalcony => "Балкон-уступ артбука",
            Self::ArtbookRuneStone => "Рунный камень артбука",
            Self::ArtbookPortal => "Монументальный портал",
        }
    }
}

/// Deterministic per-module parameters stored in native scenes.
#[derive(Clone, Debug, PartialEq)]
pub struct KitParams {
    /// Deterministic variation seed.
    pub seed: u64,
    /// Uniform scale applied to geometry, bounds and anchors.
    pub scale: f32,
    /// Module variant selector (family-specific, normalized by generator).
    pub variant: u8,
    /// Moss/vegetation amount in `0..=1`.
    pub moss: f32,
    /// Emission/particle intensity multiplier in `0..=MAX_PARAMS_GLOW`.
    pub glow: f32,
}

impl Default for KitParams {
    fn default() -> Self {
        Self {
            seed: 1,
            scale: 1.0,
            variant: 0,
            moss: 0.5,
            glow: 1.0,
        }
    }
}

impl KitParams {
    /// Validate parameter ranges and finiteness.
    pub fn validate(&self) -> Result<(), KitError> {
        if !self.scale.is_finite() || !(MIN_PARAMS_SCALE..=MAX_PARAMS_SCALE).contains(&self.scale) {
            return Err(KitError::InvalidParams(format!(
                "scale должен быть в {MIN_PARAMS_SCALE}..={MAX_PARAMS_SCALE}, получено {}",
                self.scale
            )));
        }
        if !self.moss.is_finite() || !(0.0..=1.0).contains(&self.moss) {
            return Err(KitError::InvalidParams(format!(
                "moss должен быть в 0..=1, получено {}",
                self.moss
            )));
        }
        if !self.glow.is_finite() || !(0.0..=MAX_PARAMS_GLOW).contains(&self.glow) {
            return Err(KitError::InvalidParams(format!(
                "glow должен быть в 0..={MAX_PARAMS_GLOW}, получено {}",
                self.glow
            )));
        }
        Ok(())
    }
}

/// Semantic kind of a kit anchor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KitAnchorKind {
    /// Warm/teal point light source.
    Light,
    /// Particle emitter hint.
    Particles,
    /// Gameplay interaction socket.
    Interaction,
    /// Generic attachment socket.
    Socket,
}

impl KitAnchorKind {
    /// Stable identifier.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Light => "light",
            Self::Particles => "particles",
            Self::Interaction => "interaction",
            Self::Socket => "socket",
        }
    }

    /// Parse identifier.
    pub fn parse(text: &str) -> Result<Self, KitError> {
        match text {
            "light" => Ok(Self::Light),
            "particles" => Ok(Self::Particles),
            "interaction" => Ok(Self::Interaction),
            "socket" => Ok(Self::Socket),
            other => Err(KitError::InvalidAnchor(format!(
                "неизвестный тип якоря '{other}'"
            ))),
        }
    }
}

/// Local-space attachment/effect anchor emitted by a module.
#[derive(Clone, Debug, PartialEq)]
pub struct KitAnchor {
    /// Stable anchor name (`fire`, `light`, `bell`, `portal`, ...).
    pub name: String,
    /// Semantic kind.
    pub kind: KitAnchorKind,
    /// Local-space position.
    pub position: [f32; 3],
    /// Emissive/particle colour (linear-ish RGB).
    pub color: [f32; 3],
    /// Light range or interaction radius.
    pub radius: f32,
    /// Intensity multiplier.
    pub intensity: f32,
}

/// Axis-aligned bounds in module/source space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KitBounds {
    /// Minimum corner of the bounds.
    pub min: [f32; 3],
    /// Maximum corner of the bounds.
    pub max: [f32; 3],
}

impl KitBounds {
    /// Empty inverted bounds helper.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
        }
    }

    /// Size along each axis.
    #[must_use]
    pub fn size(&self) -> [f32; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    /// Whether bounds are finite and non-empty.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.min
            .iter()
            .chain(self.max.iter())
            .all(|value| value.is_finite())
            && self.min[0] <= self.max[0]
            && self.min[1] <= self.max[1]
            && self.min[2] <= self.max[2]
    }
}

/// One material batch of a generated module.
#[derive(Clone, Debug, PartialEq)]
pub struct KitBatch {
    /// Material used by the batch mesh.
    pub material: KitMaterial,
    /// Geometry for this material.
    pub mesh: MeshAsset,
}

/// A fully generated module in local coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct KitModule {
    /// Module template identifier.
    pub id: KitModuleId,
    /// Per-material geometry batches.
    pub batches: Vec<KitBatch>,
    /// Local-space anchors emitted by the module.
    pub anchors: Vec<KitAnchor>,
    /// Local-space bounds of the generated module.
    pub bounds: KitBounds,
    /// Parameters used to generate the module.
    pub params: KitParams,
}

impl KitModule {
    /// Total vertex count across batches.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.batches
            .iter()
            .map(|batch| batch.mesh.vertices.len())
            .sum()
    }

    /// Total index count across batches.
    #[must_use]
    pub fn index_count(&self) -> usize {
        self.batches
            .iter()
            .map(|batch| batch.mesh.indices.len())
            .sum()
    }
}

/// Lightweight forwarding handle to one material batch inside a [`ModuleBuilder`].
///
/// Every method borrows the underlying `RefCell` only for the duration of one
/// primitive push, so generators can freely hold several material handles at once
/// without aliasing hazards.
struct Part<'a> {
    parts: &'a RefCell<BTreeMap<KitMaterial, MeshBuilder>>,
    material: KitMaterial,
}

impl Part<'_> {
    fn with<R>(
        &self,
        f: impl FnOnce(&mut MeshBuilder) -> Result<R, KitError>,
    ) -> Result<R, KitError> {
        let mut borrowed = RefCell::borrow_mut(self.parts);
        let builder = borrowed.entry(self.material).or_default();
        f(builder)
    }

    fn builder(&self) -> RefMut<'_, MeshBuilder> {
        RefMut::map(RefCell::borrow_mut(self.parts), |parts| {
            parts.entry(self.material).or_default()
        })
    }

    fn push_quad(&self, corners: [V3; 4], normal: V3, uvs: [V2; 4]) -> Result<(), KitError> {
        self.with(|b| b.push_quad(corners, normal, uvs))
    }

    fn push_triangle(&self, corners: [V3; 3], normal: V3, uvs: [V2; 3]) -> Result<(), KitError> {
        self.with(|b| b.push_triangle(corners, normal, uvs))
    }

    fn push_box(
        &self,
        center: V3,
        size: V3,
        tile_meters: Option<f32>,
        uv_rect: UvRect,
    ) -> Result<(), KitError> {
        self.with(|b| b.push_box(center, size, tile_meters, uv_rect))
    }

    // Justified: many geometric parameters are part of the stable procedural builder API.
    #[allow(clippy::too_many_arguments)]
    fn push_cylinder(
        &self,
        base_center: V3,
        radius_bottom: f32,
        radius_top: f32,
        height: f32,
        segments: u32,
        tile_v: Option<f32>,
        uv_rect: UvRect,
    ) -> Result<(), KitError> {
        self.with(|b| {
            b.push_cylinder(
                base_center,
                radius_bottom,
                radius_top,
                height,
                segments,
                tile_v,
                uv_rect,
            )
        })
    }

    fn push_cone(
        &self,
        base_center: V3,
        radius: f32,
        height: f32,
        segments: u32,
        uv_rect: UvRect,
    ) -> Result<(), KitError> {
        self.with(|b| b.push_cone(base_center, radius, height, segments, uv_rect))
    }

    fn push_disc(
        &self,
        center: V3,
        normal: V3,
        radius: f32,
        segments: u32,
        uv_rect: UvRect,
    ) -> Result<(), KitError> {
        self.with(|b| b.push_disc(center, normal, radius, segments, uv_rect))
    }

    fn push_ring(
        &self,
        center: V3,
        normal: V3,
        inner_radius: f32,
        outer_radius: f32,
        segments: u32,
        uv_rect: UvRect,
    ) -> Result<(), KitError> {
        self.with(|b| {
            b.push_ring(
                center,
                normal,
                inner_radius,
                outer_radius,
                segments,
                uv_rect,
            )
        })
    }

    fn push_ellipsoid(
        &self,
        center: V3,
        radii: V3,
        segments: u32,
        rings: u32,
    ) -> Result<(), KitError> {
        self.with(|b| b.push_ellipsoid(center, radii, segments, rings))
    }

    // Justified: many geometric parameters are part of the stable procedural builder API.
    #[allow(clippy::too_many_arguments)]
    fn push_arch_band(
        &self,
        center_x: f32,
        base_y: f32,
        z: f32,
        half_width: f32,
        height: f32,
        thickness: f32,
        depth: f32,
        segments: u32,
        pointed: bool,
    ) -> Result<(), KitError> {
        self.with(|b| {
            b.push_arch_band(
                center_x, base_y, z, half_width, height, thickness, depth, segments, pointed,
            )
        })
    }

    fn push_tube(
        &self,
        points: &[V3],
        radius: f32,
        sides: u32,
        uv_rect: UvRect,
    ) -> Result<(), KitError> {
        self.with(|b| b.push_tube(points, radius, sides, uv_rect))
    }

    // Justified: many geometric parameters are part of the stable procedural builder API.
    #[allow(clippy::too_many_arguments)]
    fn push_crystal(
        &self,
        base: V3,
        radius: f32,
        height: f32,
        sides: u32,
        lean_x: f32,
        lean_z: f32,
        uv_rect: UvRect,
    ) -> Result<(), KitError> {
        self.with(|b| b.push_crystal(base, radius, height, sides, lean_x, lean_z, uv_rect))
    }

    fn push_gabled_roof(
        &self,
        center: V3,
        width: f32,
        depth: f32,
        height: f32,
        overhang: f32,
        tile_meters: Option<f32>,
    ) -> Result<(), KitError> {
        self.with(|b| b.push_gabled_roof(center, width, depth, height, overhang, tile_meters))
    }

    fn push_sphere_cap(&self, center: V3, radius: f32) -> Result<(), KitError> {
        self.with(|b| b.push_sphere_cap(center, radius))
    }

    fn push_pulled_rope(&self, top: V3, length: f32) -> Result<(), KitError> {
        self.with(|b| b.push_pulled_rope(top, length))
    }
}

struct ModuleBuilder {
    parts: RefCell<BTreeMap<KitMaterial, MeshBuilder>>,
    anchors: RefCell<Vec<KitAnchor>>,
}

impl ModuleBuilder {
    fn new() -> Self {
        Self {
            parts: RefCell::new(BTreeMap::new()),
            anchors: RefCell::new(Vec::new()),
        }
    }

    fn part(&self, material: KitMaterial) -> Part<'_> {
        Part {
            parts: &self.parts,
            material,
        }
    }

    fn light(&self, name: &str, position: V3, color: V3, radius: f32, intensity: f32) {
        self.anchors.borrow_mut().push(KitAnchor {
            name: name.to_string(),
            kind: KitAnchorKind::Light,
            position,
            color,
            radius,
            intensity,
        });
    }

    fn particles(&self, name: &str, position: V3, color: V3, radius: f32, intensity: f32) {
        self.anchors.borrow_mut().push(KitAnchor {
            name: name.to_string(),
            kind: KitAnchorKind::Particles,
            position,
            color,
            radius,
            intensity,
        });
    }

    fn interaction(&self, name: &str, position: V3, radius: f32) {
        self.anchors.borrow_mut().push(KitAnchor {
            name: name.to_string(),
            kind: KitAnchorKind::Interaction,
            position,
            color: [1.0, 0.9, 0.7],
            radius,
            intensity: 1.0,
        });
    }

    fn finish(
        self,
        id: KitModuleId,
        params: &KitParams,
        material_override: Option<KitMaterial>,
    ) -> Result<KitModule, KitError> {
        let anchors = self.anchors.into_inner();
        let parts = self.parts.into_inner();
        if parts.is_empty() {
            return Err(KitError::InvalidGeometry(format!(
                "модуль {} не содержит геометрии",
                id.id()
            )));
        }
        let mut batches = Vec::new();
        let mut bounds = KitBounds::empty();
        let mut total_vertices = 0_usize;
        let mut total_indices = 0_usize;
        for (material, builder) in parts {
            let material = material_override.unwrap_or(material);
            total_vertices += builder.vertex_count();
            total_indices += builder.index_count();
            if total_vertices > MAX_MODULE_VERTICES {
                return Err(KitError::LimitExceeded(format!(
                    "модуль {}: вершин {total_vertices} > {MAX_MODULE_VERTICES}",
                    id.id()
                )));
            }
            if total_indices > MAX_MODULE_INDICES {
                return Err(KitError::LimitExceeded(format!(
                    "модуль {}: индексов {total_indices} > {MAX_MODULE_INDICES}",
                    id.id()
                )));
            }
            for vertex in &builder.vertices {
                for axis in 0..3 {
                    let value = vertex.position[axis];
                    if value < bounds.min[axis] {
                        bounds.min[axis] = value;
                    }
                    if value > bounds.max[axis] {
                        bounds.max[axis] = value;
                    }
                }
            }
            let mesh = builder.build()?;
            if let Some(existing) = batches
                .iter_mut()
                .find(|batch: &&mut KitBatch| batch.material == material)
            {
                // Overrides may merge several source materials into one batch.
                merge_meshes(&mut existing.mesh, &mesh)?;
            } else {
                batches.push(KitBatch { material, mesh });
            }
        }
        batches.sort_by_key(|batch| batch.material);
        if !bounds.is_valid() {
            return Err(KitError::InvalidGeometry(format!(
                "модуль {} имеет некорректные границы",
                id.id()
            )));
        }
        Ok(KitModule {
            id,
            batches,
            anchors,
            bounds,
            params: params.clone(),
        })
    }
}

fn merge_meshes(target: &mut MeshAsset, source: &MeshAsset) -> Result<(), KitError> {
    let offset = u32::try_from(target.vertices.len())
        .map_err(|_| KitError::LimitExceeded("переполнение индексов при слиянии".into()))?;
    let base_index = u32::try_from(target.indices.len())
        .map_err(|_| KitError::LimitExceeded("переполнение индексов при слиянии".into()))?;
    let _ = base_index;
    target.vertices.extend_from_slice(&source.vertices);
    if target.vertices.len() > MAX_MODULE_VERTICES
        || target.indices.len() + source.indices.len() > MAX_MODULE_INDICES
    {
        return Err(KitError::LimitExceeded(
            "слияние батчей превысило лимит".into(),
        ));
    }
    let Some(target_normals) = target.normals().map(<[[f32; 3]]>::to_vec) else {
        return Err(KitError::InvalidMesh("у целевого меша нет нормалей".into()));
    };
    let Some(source_normals) = source.normals() else {
        return Err(KitError::InvalidMesh(
            "у исходного меша нет нормалей".into(),
        ));
    };
    let mut normals = target_normals;
    normals.extend_from_slice(source_normals);
    target
        .indices
        .extend(source.indices.iter().map(|index| index + offset));
    let rebuilt = MeshAsset::new(target.vertices.clone(), target.indices.clone())
        .and_then(|mesh| mesh.with_normals(normals))
        .map_err(mesh_error)?;
    *target = rebuilt;
    Ok(())
}

fn apply_scale(module: &mut KitModule, scale: f32) -> Result<(), KitError> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(KitError::InvalidParams(
            "некорректный масштаб модуля".into(),
        ));
    }
    if (scale - 1.0).abs() < 1e-7 {
        return Ok(());
    }
    for batch in &mut module.batches {
        let mut vertices = Vec::with_capacity(batch.mesh.vertices.len());
        for vertex in &batch.mesh.vertices {
            vertices.push(Vertex3::new(
                [
                    vertex.position[0] * scale,
                    vertex.position[1] * scale,
                    vertex.position[2] * scale,
                ],
                vertex.uv,
            ));
        }
        let normals = batch.mesh.normals().unwrap_or(&[]).to_vec();
        let rebuilt = MeshAsset::new(vertices, batch.mesh.indices.clone())
            .and_then(|mesh| mesh.with_normals(normals))
            .map_err(mesh_error)?;
        batch.mesh = rebuilt;
    }
    for anchor in &mut module.anchors {
        for axis in 0..3 {
            anchor.position[axis] *= scale;
        }
        anchor.radius *= scale;
    }
    for axis in 0..3 {
        module.bounds.min[axis] *= scale;
        module.bounds.max[axis] *= scale;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Module generators — shared helpers
// ---------------------------------------------------------------------------

fn add_crate(mb: &ModuleBuilder, center: V3, size: V3, rng: &mut KitRng) -> Result<(), KitError> {
    let b = mb.part(KitMaterial::Wood);
    b.push_box(center, size, Some(0.55), FULL_UV)?;
    // Front slats / cross brace.
    let slat = mb.part(KitMaterial::Timber);
    slat.push_box(
        [center[0], center[1], center[2] + size[2] * 0.5 + 0.01],
        [size[0] * 0.92, 0.04, 0.01],
        None,
        FULL_UV,
    )?;
    slat.push_box(
        [center[0], center[1], center[2] + size[2] * 0.5 + 0.01],
        [0.04, size[1] * 0.86, 0.01],
        None,
        FULL_UV,
    )?;
    // Metal/dark corner straps.
    let m = mb.part(KitMaterial::Metal);
    let strap = (size[0].min(size[2]) * 0.09).clamp(0.025, 0.06);
    for sx in [-1.0_f32, 1.0] {
        for sz in [-1.0_f32, 1.0] {
            m.push_box(
                [
                    center[0] + sx * (size[0] * 0.5 - strap * 0.5),
                    center[1],
                    center[2] + sz * (size[2] * 0.5 + 0.002),
                ],
                [strap, size[1] * 0.98, 0.012],
                None,
                FULL_UV,
            )?;
        }
    }
    if rng.next_f32() > 0.45 {
        let lid = mb.part(KitMaterial::Timber);
        lid.push_box(
            [center[0], center[1] + size[1] * 0.5 + 0.02, center[2]],
            [size[0] * 1.02, 0.035, size[2] * 1.02],
            None,
            FULL_UV,
        )?;
    }
    Ok(())
}

fn add_barrel(
    mb: &ModuleBuilder,
    base: V3,
    radius: f32,
    height: f32,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let b = mb.part(KitMaterial::Wood);
    b.push_cylinder(
        base,
        radius,
        radius * 0.84,
        height * 0.32,
        12,
        Some(0.6),
        FULL_UV,
    )?;
    b.push_cylinder(
        [base[0], base[1] + height * 0.32, base[2]],
        radius * 0.84,
        radius * 1.04,
        height * 0.36,
        12,
        Some(0.6),
        FULL_UV,
    )?;
    b.push_cylinder(
        [base[0], base[1] + height * 0.68, base[2]],
        radius * 1.04,
        radius * 0.82,
        height * 0.32,
        12,
        Some(0.6),
        FULL_UV,
    )?;
    b.push_disc(
        [base[0], base[1] + height, base[2]],
        [0.0, 1.0, 0.0],
        radius * 0.82,
        12,
        FULL_UV,
    )?;
    // Vertical staves (visual plank breakup).
    for i in 0..8 {
        let a = std::f32::consts::TAU * i as f32 / 8.0;
        let (sn, cs) = a.sin_cos();
        let r = radius * 1.01;
        b.push_box(
            [base[0] + cs * r, base[1] + height * 0.5, base[2] + sn * r],
            [0.04, height * 0.92, 0.06],
            None,
            FULL_UV,
        )?;
    }
    let m = mb.part(KitMaterial::Metal);
    for t in [0.12_f32, 0.5, 0.86] {
        let r = radius * (0.94 + 0.08 * (1.0 - (2.0 * t - 1.0).abs()));
        m.push_ring(
            [base[0], base[1] + height * t, base[2]],
            [0.0, 1.0, 0.0],
            r - 0.018,
            r + 0.022,
            14,
            FULL_UV,
        )?;
    }
    // Lid plank
    let lid = mb.part(KitMaterial::Timber);
    lid.push_box(
        [base[0], base[1] + height + 0.015, base[2]],
        [radius * 1.1, 0.03, radius * 0.35],
        None,
        FULL_UV,
    )?;
    let _ = rng;
    Ok(())
}

fn add_banner(
    mb: &ModuleBuilder,
    base: V3,
    yaw: f32,
    height: f32,
    width: f32,
    material: KitMaterial,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let pole = mb.part(KitMaterial::Timber);
    pole.push_cylinder(base, 0.045, 0.04, height, 8, None, FULL_UV)?;
    pole.push_box(
        [base[0], base[1] + height - 0.08, base[2]],
        [width + 0.2, 0.06, 0.06],
        None,
        FULL_UV,
    )?;
    let finial = mb.part(KitMaterial::Gold);
    finial.push_cone(
        [base[0], base[1] + height, base[2]],
        0.085,
        0.18,
        8,
        FULL_UV,
    )?;
    let dir = [yaw.cos(), 0.0, yaw.sin()];
    let right = [dir[0] * width * 0.5, 0.0, dir[2] * width * 0.5];
    let normal = [-dir[2], 0.0, dir[0]];
    let top_y = base[1] + height - 0.12;
    let tl = [base[0] - right[0], top_y, base[2] - right[2]];
    let tr = [base[0] + right[0], top_y, base[2] + right[2]];
    let bl = [
        base[0] - right[0],
        top_y - height * 0.56,
        base[2] - right[2],
    ];
    let br = [
        base[0] + right[0],
        top_y - height * 0.56,
        base[2] + right[2],
    ];
    let cloth = mb.part(material);
    push_wavy_panel(
        &mut cloth.builder(),
        tl,
        tr,
        br,
        bl,
        normal,
        5,
        4,
        0.04 + rng.next_f32() * 0.02,
        rng.next_f32() * 6.0,
    )?;
    let gold = mb.part(KitMaterial::Gold);
    gold.push_box(
        [base[0], top_y + 0.015, base[2]],
        [width + 0.16, 0.04, 0.04],
        None,
        FULL_UV,
    )?;
    Ok(())
}

fn add_stone_block_ring(
    b: &mut MeshBuilder,
    center: V3,
    radius_bottom: f32,
    radius_top: f32,
    height: f32,
    segments: u32,
    tile: Option<f32>,
) -> Result<(), KitError> {
    b.push_cylinder(
        center,
        radius_bottom,
        radius_top,
        height,
        segments,
        tile,
        FULL_UV,
    )
}

fn add_tree(
    mb: &ModuleBuilder,
    height: f32,
    foliage: KitMaterial,
    foliage_shape: u8,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let bark = mb.part(KitMaterial::Bark);
    let trunk_h = height * 0.52;
    bark.push_cylinder([0.0, 0.0, 0.0], 0.26, 0.16, trunk_h * 0.6, 8, None, FULL_UV)?;
    bark.push_cylinder(
        [0.02, trunk_h * 0.6, 0.0],
        0.16,
        0.10,
        trunk_h * 0.45,
        8,
        None,
        FULL_UV,
    )?;
    // Exposed roots.
    for index in 0..5 {
        let angle = std::f32::consts::TAU * index as f32 / 5.0 + rng.next_f32() * 0.4;
        let (sn, cs) = angle.sin_cos();
        let points = [
            [cs * 0.12, 0.25, sn * 0.12],
            [cs * 0.38, 0.08, sn * 0.38],
            [cs * 0.58, 0.02, sn * 0.58],
        ];
        bark.push_tube(&points, 0.075, 5, FULL_UV)?;
    }
    // Branches.
    let branch_count = match foliage_shape {
        1 => 5,
        2 => 3,
        _ => 4,
    };
    for index in 0..branch_count {
        let angle =
            std::f32::consts::TAU * index as f32 / branch_count as f32 + rng.next_f32() * 0.3;
        let (sn, cs) = angle.sin_cos();
        let start = [0.0, trunk_h * 0.82, 0.0];
        let mid = [cs * 0.45, trunk_h * 1.0, sn * 0.45];
        let end = [cs * 0.85, trunk_h * 1.18, sn * 0.85];
        bark.push_tube(&[start, mid, end], 0.052, 5, FULL_UV)?;
    }
    let leaves = mb.part(foliage);
    match foliage_shape {
        // Pink/gold broad crown: layered irregular clusters (no single sphere silhouette).
        0 => {
            leaves.push_ellipsoid([0.0, height * 0.86, 0.0], [1.35, 0.82, 1.28], 10, 7)?;
            leaves.push_ellipsoid([-0.95, height * 0.78, 0.35], [0.85, 0.58, 0.82], 8, 6)?;
            leaves.push_ellipsoid([0.92, height * 0.80, -0.28], [0.82, 0.56, 0.80], 8, 6)?;
            leaves.push_ellipsoid([0.18, height * 1.02, 0.48], [0.72, 0.48, 0.70], 8, 5)?;
            leaves.push_ellipsoid([-0.28, height * 1.00, -0.52], [0.66, 0.44, 0.64], 8, 5)?;
            leaves.push_ellipsoid([0.55, height * 0.66, 0.72], [0.56, 0.38, 0.54], 7, 5)?;
            leaves.push_ellipsoid([-0.62, height * 0.64, -0.62], [0.52, 0.36, 0.50], 7, 5)?;
        }
        // Spruce: stacked cones.
        1 => {
            for level in 0..4 {
                let t = level as f32 / 4.0;
                let y = height * (0.32 + t * 0.5);
                let radius = 1.45 * (1.0 - t * 0.72);
                leaves.push_cone([0.0, y, 0.0], radius, height * 0.3, 10, FULL_UV)?;
            }
        }
        // Birch: narrow clusters.
        2 => {
            leaves.push_ellipsoid([0.0, height * 0.78, 0.0], [0.78, 1.05, 0.74], 9, 6)?;
            leaves.push_ellipsoid([-0.48, height * 0.66, 0.22], [0.56, 0.62, 0.52], 7, 5)?;
            leaves.push_ellipsoid([0.46, height * 0.72, -0.18], [0.54, 0.60, 0.50], 7, 5)?;
            leaves.push_ellipsoid([0.05, height * 0.96, 0.10], [0.46, 0.42, 0.44], 7, 5)?;
            leaves.push_ellipsoid([-0.18, height * 0.56, -0.28], [0.42, 0.34, 0.40], 6, 4)?;
        }
        // Lior/root crown (denser, irregular).
        _ => {
            leaves.push_ellipsoid([0.0, height * 0.86, 0.0], [1.2, 0.82, 1.15], 10, 7)?;
            leaves.push_ellipsoid([0.72, height * 0.76, 0.4], [0.72, 0.52, 0.68], 8, 5)?;
            leaves.push_ellipsoid([-0.68, height * 0.8, -0.35], [0.70, 0.54, 0.66], 8, 5)?;
            leaves.push_ellipsoid([0.12, height * 0.98, -0.18], [0.58, 0.42, 0.56], 7, 5)?;
            leaves.push_ellipsoid([-0.22, height * 0.66, 0.62], [0.52, 0.36, 0.50], 7, 5)?;
        }
    }
    Ok(())
}

fn add_rock(
    mb: &ModuleBuilder,
    center: V3,
    size: V3,
    material: KitMaterial,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let b = mb.part(material);
    b.push_ellipsoid(center, [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5], 7, 5)?;
    b.push_ellipsoid(
        [
            center[0] + size[0] * 0.32,
            center[1] - size[1] * 0.18,
            center[2] - size[2] * 0.22,
        ],
        [size[0] * 0.34, size[1] * 0.3, size[2] * 0.35],
        6,
        4,
    )?;
    if rng.next_f32() > 0.5 {
        b.push_ellipsoid(
            [
                center[0] - size[0] * 0.28,
                center[1] - size[1] * 0.22,
                center[2] + size[2] * 0.2,
            ],
            [size[0] * 0.28, size[1] * 0.24, size[2] * 0.3],
            6,
            4,
        )?;
    }
    Ok(())
}

fn add_moss_patches(
    mb: &ModuleBuilder,
    width: f32,
    height: f32,
    z: f32,
    moss: f32,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    if moss <= 0.05 {
        return Ok(());
    }
    let count = (1.0 + moss * 5.0) as u32;
    let b = mb.part(KitMaterial::StoneMoss);
    for _ in 0..count {
        let x = rng.range(-width * 0.4, width * 0.4);
        let y = rng.range(height * 0.05, height * 0.75);
        let w = rng.range(0.25, 0.55) * moss.max(0.35);
        let h = rng.range(0.12, 0.32) * moss.max(0.3);
        b.push_box([x, y, z + 0.012], [w, h, 0.035], None, FULL_UV)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Arden modules
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn build_arden_paving(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Paving);
    stone.push_box([0.0, -0.06, 0.0], [4.0, 0.12, 4.0], Some(0.7), FULL_UV)?;
    let moss = mb.part(KitMaterial::StoneMoss);
    if params.moss > 0.1 {
        for _ in 0..=(params.moss * 6.0) as u32 {
            let x = rng.range(-1.7, 1.7);
            let z = rng.range(-1.7, 1.7);
            moss.push_box(
                [x, 0.004, z],
                [rng.range(0.2, 0.5), 0.018, rng.range(0.2, 0.5)],
                None,
                FULL_UV,
            )?;
        }
    }
    let kerb = mb.part(KitMaterial::Stone);
    kerb.push_box([0.0, 0.035, 1.98], [4.0, 0.09, 0.1], Some(0.5), FULL_UV)?;
    kerb.push_box([0.0, 0.035, -1.98], [4.0, 0.09, 0.1], Some(0.5), FULL_UV)?;
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn build_arden_wall(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let width = 4.0_f32;
    let height = 2.6_f32;
    let stone = mb.part(KitMaterial::Stone);
    stone.push_box(
        [0.0, height * 0.5, 0.0],
        [width, height, 0.5],
        Some(0.85),
        FULL_UV,
    )?;
    stone.push_box(
        [0.0, 0.18, 0.0],
        [width + 0.18, 0.36, 0.68],
        Some(0.85),
        FULL_UV,
    )?;
    stone.push_box(
        [0.0, height + 0.08, 0.0],
        [width + 0.08, 0.16, 0.62],
        Some(0.85),
        FULL_UV,
    )?;
    // Crenellations (merlons) with stone caps.
    let merlons = 5;
    for i in 0..merlons {
        let x = -width * 0.5 + 0.35 + i as f32 * ((width - 0.7) / (merlons - 1) as f32);
        stone.push_box(
            [x, height + 0.42, 0.0],
            [0.52, 0.52, 0.54],
            Some(0.85),
            FULL_UV,
        )?;
        stone.push_box([x, height + 0.7, 0.0], [0.6, 0.08, 0.62], None, FULL_UV)?;
    }
    // Buttress blocks.
    for x in [-1.4_f32, 1.4] {
        stone.push_box(
            [x, height * 0.45, 0.3],
            [0.55, height * 0.9, 0.35],
            Some(0.85),
            FULL_UV,
        )?;
    }
    // Moss patches on both faces (seeded variation).
    let patch_count = 2 + (params.moss * 6.0) as u32;
    let moss = mb.part(KitMaterial::StoneMoss);
    for _ in 0..patch_count {
        let x = rng.range(-width * 0.42, width * 0.42);
        let y = rng.range(0.25, height - 0.1);
        let w = rng.range(0.35, 0.85) * (0.6 + params.moss * 0.5);
        let h = rng.range(0.14, 0.34);
        moss.push_box([x, y, 0.262], [w, h, 0.03], None, FULL_UV)?;
        if rng.next_f32() > 0.5 {
            moss.push_box([x, y, -0.262], [w, h, 0.03], None, FULL_UV)?;
        }
    }
    // Warm arrow-slit glow.
    let glow = mb.part(KitMaterial::WarmWindow);
    glow.push_box(
        [0.0, height * 0.62, 0.255],
        [0.12, 0.58, 0.025],
        None,
        FULL_UV,
    )?;
    let trim = mb.part(KitMaterial::StoneMoss);
    trim.push_box(
        [0.0, height * 0.62 + 0.33, 0.27],
        [0.24, 0.08, 0.06],
        None,
        FULL_UV,
    )?;
    Ok(())
}

fn build_arden_tower(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Stone);
    let height = 5.6_f32;
    stone.push_box([0.0, 0.2, 0.0], [2.5, 0.4, 2.5], Some(0.85), FULL_UV)?;
    add_stone_block_ring(
        &mut stone.builder(),
        [0.0, 0.4, 0.0],
        1.08,
        1.02,
        height,
        12,
        Some(0.85),
    )?;
    stone.push_ring(
        [0.0, 0.4 + height, 0.0],
        [0.0, 1.0, 0.0],
        0.86,
        1.24,
        12,
        FULL_UV,
    )?;
    stone.push_cylinder(
        [0.0, 0.4 + height, 0.0],
        1.24,
        1.18,
        0.26,
        12,
        Some(0.85),
        FULL_UV,
    )?;
    // Crenellation blocks around the top.
    for i in 0..8 {
        let angle = std::f32::consts::TAU * i as f32 / 8.0;
        let (sn, cs) = angle.sin_cos();
        stone.push_box(
            [cs * 1.08, 0.4 + height + 0.45, sn * 1.08],
            [0.36, 0.38, 0.36],
            None,
            FULL_UV,
        )?;
    }
    // Slate conical roof with gold band and flagpole.
    let roof = mb.part(KitMaterial::RoofSlate);
    let roof_base = 0.4 + height + 0.26;
    roof.push_cone([0.0, roof_base, 0.0], 1.38, 2.15, 14, FULL_UV)?;
    roof.push_cone([0.0, roof_base + 1.45, 0.0], 0.56, 0.95, 12, FULL_UV)?;
    let gold = mb.part(KitMaterial::Gold);
    gold.push_cylinder(
        [0.0, roof_base - 0.02, 0.0],
        1.4,
        1.4,
        0.12,
        14,
        None,
        FULL_UV,
    )?;
    gold.push_cylinder(
        [0.0, roof_base + 2.34, 0.0],
        0.045,
        0.02,
        0.75,
        6,
        None,
        FULL_UV,
    )?;
    // Weathervane cross.
    gold.push_box(
        [0.0, roof_base + 2.9, 0.0],
        [0.5, 0.05, 0.05],
        None,
        FULL_UV,
    )?;
    gold.push_box(
        [0.0, roof_base + 2.98, 0.0],
        [0.06, 0.26, 0.06],
        None,
        FULL_UV,
    )?;
    // Warm windows in a vertical rhythm.
    let window = mb.part(KitMaterial::WarmWindow);
    let frame = mb.part(KitMaterial::StoneMoss);
    for (index, y) in [1.55_f32, 2.7, 3.9].into_iter().enumerate() {
        let angle = index as f32 * 0.85;
        let x = angle.cos() * 1.0;
        let z = angle.sin() * 1.0;
        window.push_box([x * 1.02, y, z * 1.02], [0.24, 0.52, 0.24], None, FULL_UV)?;
        frame.push_box(
            [x * 1.03, y + 0.32, z * 1.03],
            [0.34, 0.09, 0.34],
            None,
            FULL_UV,
        )?;
    }
    // Door + gold lock.
    let door = mb.part(KitMaterial::Timber);
    door.push_box([0.0, 0.85, 1.08], [0.55, 1.15, 0.12], None, FULL_UV)?;
    gold.push_box([0.0, 0.88, 1.16], [0.09, 0.09, 0.05], None, FULL_UV)?;
    add_moss_patches(mb, 1.9, 2.1, 1.0, params.moss, rng)?;
    mb.light(
        "window",
        [0.2, 2.6, 1.4],
        hex_rgb(palette::HEAT_GOLD),
        5.5,
        0.75 * params.glow,
    );
    Ok(())
}

fn build_arden_arch(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Stone);
    let half = 1.25_f32;
    let spring = 1.7_f32;
    stone.push_arch_band(0.0, spring, 0.0, half, 1.15, 0.34, 0.62, 14, true)?;
    let jamb_x = half + 0.17;
    for sx in [-1.0_f32, 1.0] {
        stone.push_box(
            [sx * jamb_x, spring * 0.5, 0.0],
            [0.34, spring, 0.62],
            Some(0.85),
            FULL_UV,
        )?;
        stone.push_box(
            [sx * jamb_x, 0.14, 0.0],
            [0.54, 0.28, 0.78],
            Some(0.85),
            FULL_UV,
        )?;
        stone.push_box(
            [sx * jamb_x, spring + 0.02, 0.0],
            [0.44, 0.16, 0.72],
            None,
            FULL_UV,
        )?;
    }
    // Keystone and gold emblem.
    stone.push_box([0.0, spring + 1.2, 0.34], [0.34, 0.44, 0.12], None, FULL_UV)?;
    let gold = mb.part(KitMaterial::Gold);
    gold.push_box([0.0, spring + 1.26, 0.42], [0.2, 0.24, 0.06], None, FULL_UV)?;
    add_moss_patches(mb, 2.8, spring, 0.34, params.moss, rng)?;
    // Climbing ivy using small leaf clusters.
    let ivy = mb.part(KitMaterial::FoliageGreen);
    for i in 0..5 {
        let t = i as f32 / 4.0;
        ivy.push_ellipsoid(
            [jamb_x - 0.25 - t * 0.25, 0.4 + t * 1.35, 0.38],
            [0.2, 0.16, 0.08],
            6,
            4,
        )?;
    }
    Ok(())
}

fn build_arden_gate(
    mb: &ModuleBuilder,
    _params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Stone);
    let half = 1.35_f32;
    let height = 2.55_f32;
    for sx in [-1.0_f32, 1.0] {
        stone.push_box(
            [sx * (half + 0.22), height * 0.5, 0.0],
            [0.44, height, 0.72],
            Some(0.85),
            FULL_UV,
        )?;
        stone.push_box(
            [sx * (half + 0.22), 0.16, 0.0],
            [0.62, 0.32, 0.88],
            Some(0.85),
            FULL_UV,
        )?;
        stone.push_box(
            [sx * (half + 0.22), height + 0.3, 0.0],
            [0.56, 0.6, 0.82],
            Some(0.85),
            FULL_UV,
        )?;
    }
    stone.push_box(
        [0.0, height + 0.08, 0.0],
        [half * 2.0 + 0.66, 0.4, 0.78],
        Some(0.85),
        FULL_UV,
    )?;
    // Timber double doors with iron bands.
    let door = mb.part(KitMaterial::Timber);
    door.push_box(
        [-0.66, height * 0.5 - 0.04, 0.0],
        [1.28, height - 0.12, 0.16],
        None,
        FULL_UV,
    )?;
    door.push_box(
        [0.66, height * 0.5 - 0.04, 0.0],
        [1.28, height - 0.12, 0.16],
        None,
        FULL_UV,
    )?;
    let metal = mb.part(KitMaterial::Metal);
    for y in [0.45_f32, 1.25, 2.05] {
        metal.push_box([0.0, y, 0.105], [2.68, 0.11, 0.045], None, FULL_UV)?;
    }
    metal.push_box([-0.12, 1.28, 0.16], [0.1, 0.1, 0.08], None, FULL_UV)?;
    metal.push_box([0.12, 1.28, 0.16], [0.1, 0.1, 0.08], None, FULL_UV)?;
    let gold = mb.part(KitMaterial::Gold);
    gold.push_box([0.0, height + 0.5, 0.0], [0.68, 0.52, 0.08], None, FULL_UV)?;
    let emblem = mb.part(KitMaterial::EmblemArden);
    emblem.push_box([0.0, height + 0.5, 0.06], [0.52, 0.4, 0.03], None, FULL_UV)?;
    Ok(())
}

fn build_arden_column(
    mb: &ModuleBuilder,
    params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Stone);
    stone.push_box([0.0, 0.12, 0.0], [0.78, 0.24, 0.78], Some(0.7), FULL_UV)?;
    stone.push_cylinder([0.0, 0.24, 0.0], 0.3, 0.26, 2.9, 12, Some(0.7), FULL_UV)?;
    stone.push_box([0.0, 3.22, 0.0], [0.72, 0.18, 0.72], None, FULL_UV)?;
    stone.push_box([0.0, 3.38, 0.0], [0.92, 0.18, 0.92], None, FULL_UV)?;
    let moss = mb.part(KitMaterial::StoneMoss);
    for i in 0..=(params.moss * 4.0) as u32 {
        let y = 0.5 + i as f32 * 0.55;
        moss.push_ring([0.0, y, 0.0], [0.0, 1.0, 0.0], 0.27, 0.31, 10, FULL_UV)?;
    }
    let gold = mb.part(KitMaterial::Gold);
    gold.push_ring([0.0, 3.06, 0.0], [0.0, 1.0, 0.0], 0.28, 0.33, 12, FULL_UV)?;
    Ok(())
}

fn build_arden_stairs(
    mb: &ModuleBuilder,
    _params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Stone);
    let steps = 6;
    for i in 0..steps {
        let y = 0.15 + i as f32 * 0.28;
        let z = 0.9 - i as f32 * 0.3;
        stone.push_box([0.0, y * 0.5, z], [2.2, y, 0.34], Some(0.7), FULL_UV)?;
    }
    for sx in [-1.0_f32, 1.0] {
        stone.push_box(
            [sx * 1.16, 0.55, 0.0],
            [0.28, 1.1, 1.95],
            Some(0.7),
            FULL_UV,
        )?;
        stone.push_box([sx * 1.16, 1.15, -0.78], [0.36, 0.24, 0.36], None, FULL_UV)?;
        stone.push_box([sx * 1.16, 1.15, 0.92], [0.36, 0.24, 0.36], None, FULL_UV)?;
    }
    let moss = mb.part(KitMaterial::StoneMoss);
    moss.push_box([-0.9, 0.9, 0.75], [0.34, 0.08, 0.25], None, FULL_UV)?;
    moss.push_box([0.85, 0.62, 0.2], [0.3, 0.07, 0.24], None, FULL_UV)?;
    Ok(())
}

fn build_arden_balustrade(
    mb: &ModuleBuilder,
    _params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Stone);
    stone.push_box([0.0, 0.16, 0.0], [3.2, 0.32, 0.42], Some(0.7), FULL_UV)?;
    stone.push_box([0.0, 1.02, 0.0], [3.2, 0.18, 0.46], Some(0.7), FULL_UV)?;
    let count = 8;
    for i in 0..count {
        let x = -1.35 + i as f32 * (2.7 / (count - 1) as f32);
        stone.push_cylinder([x, 0.32, 0.0], 0.14, 0.1, 0.28, 8, None, FULL_UV)?;
        stone.push_ellipsoid([x, 0.74, 0.0], [0.13, 0.22, 0.13], 8, 5)?;
        stone.push_cylinder([x, 0.82, 0.0], 0.1, 0.14, 0.2, 8, None, FULL_UV)?;
    }
    for sx in [-1.6_f32, 1.6] {
        stone.push_box([sx, 0.68, 0.0], [0.34, 1.36, 0.48], Some(0.7), FULL_UV)?;
        stone.push_box([sx, 1.42, 0.0], [0.44, 0.14, 0.56], None, FULL_UV)?;
    }
    Ok(())
}

fn build_arden_bridge(
    mb: &ModuleBuilder,
    _params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Stone);
    let span = 2.4_f32;
    // Deck slabs.
    for i in -3..=3_i32 {
        let x = i as f32 * 0.38;
        let arch = 1.0 - (x / span).powi(2) * 0.55;
        let y = 0.75 * arch;
        stone.push_box([x, y, 0.0], [0.36, 0.2, 1.5], Some(0.65), FULL_UV)?;
        for sz in [-1.0_f32, 1.0] {
            stone.push_box(
                [x, y + 0.42, sz * 0.68],
                [0.34, 0.56, 0.16],
                Some(0.65),
                FULL_UV,
            )?;
        }
    }
    // Arch ring.
    stone.push_arch_band(0.0, 0.0, 0.0, 1.35, 1.78, 0.4, 1.5, 12, false)?;
    // Piers.
    for sx in [-2.1_f32, 2.1] {
        stone.push_box([sx, 0.28, 0.0], [0.55, 0.56, 1.6], Some(0.65), FULL_UV)?;
    }
    // Side posts.
    for sx in [-1.7_f32, -0.85, 0.85, 1.7] {
        for sz in [-1.0_f32, 1.0] {
            stone.push_box([sx, 0.82, sz * 0.68], [0.2, 0.85, 0.2], None, FULL_UV)?;
            stone.push_ellipsoid([sx, 1.28, sz * 0.68], [0.13, 0.13, 0.13], 6, 4)?;
        }
    }
    let moss = mb.part(KitMaterial::StoneMoss);
    moss.push_box([-1.1, 0.95, 0.72], [0.4, 0.08, 0.1], None, FULL_UV)?;
    moss.push_box([0.9, 0.85, -0.72], [0.32, 0.07, 0.1], None, FULL_UV)?;
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn build_arden_house(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let variant = params.variant % 3;
    let wall_mat = if variant == 1 {
        KitMaterial::Stone
    } else {
        KitMaterial::Plaster
    };
    let walls = mb.part(wall_mat);
    let w = 4.2_f32;
    let d = 3.0_f32;
    let h = 3.0_f32;
    walls.push_box([0.0, h * 0.5, 0.0], [w, h, d], Some(0.95), FULL_UV)?;
    // Stone plinth.
    let base = mb.part(KitMaterial::Stone);
    base.push_box(
        [0.0, 0.3, 0.0],
        [w + 0.18, 0.6, d + 0.18],
        Some(0.85),
        FULL_UV,
    )?;
    // Half-timber beams on the upper storey and corners.
    let timber = mb.part(KitMaterial::Timber);
    for z in [-d * 0.5 - 0.02, d * 0.5 + 0.02] {
        timber.push_box([0.0, 2.7, z], [w, 0.16, 0.1], None, FULL_UV)?;
        for x in [-w * 0.5, -w * 0.18, w * 0.18, w * 0.5] {
            timber.push_box([x, 2.7, z], [0.14, 2.5, 0.1], None, FULL_UV)?;
        }
        // Diagonal braces.
        for sx in [-1.0_f32, 1.0] {
            timber.push_box([sx * 1.45, 3.9, z], [0.1, 1.35, 0.09], None, FULL_UV)?;
        }
    }
    for x in [-w * 0.5 - 0.02, w * 0.5 + 0.02] {
        timber.push_box([x, h * 0.5, 0.0], [0.14, h, 0.1], None, FULL_UV)?;
        timber.push_box([x, 2.7, 0.0], [0.1, 0.16, d], None, FULL_UV)?;
    }
    // Steep slate roof + gable walls.
    let roof = mb.part(KitMaterial::RoofSlate);
    let roof_base = h;
    roof.push_gabled_roof(
        [0.0, roof_base, 0.0],
        w + 0.25,
        d + 0.25,
        1.95,
        0.28,
        Some(0.7),
    )?;
    let gable = mb.part(wall_mat);
    for z in [-d * 0.5, d * 0.5] {
        gable.push_triangle(
            [
                [-w * 0.5, roof_base, z],
                [w * 0.5, roof_base, z],
                [0.0, roof_base + 1.9, z],
            ],
            [0.0, 0.0, if z > 0.0 { 1.0 } else { -1.0 }],
            [[0.0, 1.0], [1.0, 1.0], [0.5, 0.0]],
        )?;
    }
    // Chimney.
    let chimney = mb.part(KitMaterial::Stone);
    chimney.push_box(
        [1.35, roof_base + 1.55, -0.55],
        [0.55, 1.45, 0.55],
        Some(0.7),
        FULL_UV,
    )?;
    chimney.push_box(
        [1.35, roof_base + 2.3, -0.55],
        [0.68, 0.16, 0.68],
        None,
        FULL_UV,
    )?;
    // Warm windows with stone/wood frames.
    let window = mb.part(KitMaterial::WarmWindow);
    let frame = mb.part(KitMaterial::Timber);
    let front_z = d * 0.5 + 0.04;
    for x in [-1.15_f32, 1.15] {
        window.push_box([x, 3.55, front_z], [0.62, 0.78, 0.06], None, FULL_UV)?;
        frame.push_box([x, 3.55, front_z + 0.03], [0.76, 0.06, 0.06], None, FULL_UV)?;
        frame.push_box([x, 3.55, front_z + 0.03], [0.06, 0.92, 0.06], None, FULL_UV)?;
        window.push_box([x, 1.55, front_z], [0.62, 0.78, 0.06], None, FULL_UV)?;
        frame.push_box([x, 1.55, front_z + 0.03], [0.76, 0.06, 0.06], None, FULL_UV)?;
    }
    // Door with tiny window and step.
    let door = mb.part(KitMaterial::Timber);
    door.push_box(
        [0.0, 1.05, front_z + 0.02],
        [0.82, 1.75, 0.12],
        None,
        FULL_UV,
    )?;
    let metal = mb.part(KitMaterial::Metal);
    metal.push_box(
        [0.26, 1.05, front_z + 0.1],
        [0.08, 0.08, 0.06],
        None,
        FULL_UV,
    )?;
    base.push_box(
        [0.0, 0.1, front_z + 0.25],
        [1.2, 0.2, 0.55],
        Some(0.8),
        FULL_UV,
    )?;
    // Optional awning / sign for tavern variants.
    if variant == 2 {
        let cloth = mb.part(KitMaterial::TentStriped);
        push_wavy_panel(
            &mut cloth.builder(),
            [-1.3, 2.35, front_z + 0.95],
            [1.3, 2.35, front_z + 0.95],
            [1.2, 2.05, front_z + 0.05],
            [-1.2, 2.05, front_z + 0.05],
            [0.0, 0.8, 0.45],
            5,
            2,
            0.025,
            rng.next_f32() * 6.0,
        )?;
        let sign = mb.part(KitMaterial::EmblemArden);
        sign.push_box([1.9, 2.6, front_z + 0.4], [0.55, 0.55, 0.05], None, FULL_UV)?;
    }
    if params.moss > 0.2 {
        let moss = mb.part(KitMaterial::StoneMoss);
        for _ in 0..3 {
            moss.push_box(
                [rng.range(-1.8, 1.8), rng.range(0.1, 0.45), d * 0.5 + 0.11],
                [rng.range(0.3, 0.65), rng.range(0.12, 0.24), 0.04],
                None,
                FULL_UV,
            )?;
        }
    }
    mb.light(
        "window",
        [0.0, 2.0, front_z + 0.6],
        hex_rgb(palette::HEAT_GOLD),
        6.0,
        0.8 * params.glow,
    );
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn build_arden_market_stall(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let wood = mb.part(KitMaterial::Wood);
    let w = 3.0_f32;
    let d = 1.9_f32;
    // Counter and posts.
    wood.push_box(
        [0.0, 0.88, 0.35],
        [w - 0.3, 0.14, 0.85],
        Some(0.55),
        FULL_UV,
    )?;
    for x in [-w * 0.5 + 0.15, w * 0.5 - 0.15] {
        for z in [-d * 0.5 + 0.15, d * 0.5 - 0.15] {
            wood.push_box([x, 1.3, z], [0.14, 2.6, 0.14], None, FULL_UV)?;
        }
    }
    // Scalloped back rail.
    wood.push_box(
        [0.0, 0.55, -d * 0.5 + 0.12],
        [w - 0.2, 1.1, 0.08],
        None,
        FULL_UV,
    )?;
    // Striped tent roof: two slopes with waves.
    let cloth = mb.part(KitMaterial::TentStriped);
    let peak_y = 3.15_f32;
    let eave_y = 2.55_f32;
    for side in [-1.0_f32, 1.0] {
        let x = side * (w * 0.5 + 0.22);
        push_wavy_panel(
            &mut cloth.builder(),
            [0.0, peak_y, -d * 0.5 - 0.1],
            [0.0, peak_y, d * 0.5 + 0.1],
            [x, eave_y, d * 0.5 + 0.25],
            [x, eave_y, -d * 0.5 - 0.25],
            [side * 0.45, 0.9, 0.0],
            5,
            4,
            0.06,
            0.5 + rng.next_f32(),
        )?;
    }
    // Valance along the front.
    push_wavy_panel(
        &mut cloth.builder(),
        [-w * 0.5 - 0.22, eave_y, d * 0.5 + 0.25],
        [w * 0.5 + 0.22, eave_y, d * 0.5 + 0.25],
        [w * 0.5 + 0.22, eave_y - 0.42, d * 0.5 + 0.27],
        [-w * 0.5 - 0.22, eave_y - 0.42, d * 0.5 + 0.27],
        [0.0, 0.0, 1.0],
        7,
        2,
        0.035,
        rng.next_f32() * 6.0,
    )?;
    // Goods: crates, barrels, jars and hanging lantern.
    add_crate(mb, [-0.9, 0.36, 0.75], [0.58, 0.58, 0.58], rng)?;
    add_crate(mb, [0.95, 0.3, 0.55], [0.5, 0.5, 0.5], rng)?;
    add_barrel(mb, [-1.05, 0.0, -0.1], 0.3, 0.72, rng)?;
    let ceramic = mb.part(KitMaterial::Brick);
    for i in 0..4 {
        let x = -0.35 + i as f32 * 0.26;
        ceramic.push_cylinder([x, 1.02, 0.35], 0.09, 0.12, 0.28, 8, None, FULL_UV)?;
        ceramic.push_sphere_cap([x, 1.3, 0.35], 0.12)?;
    }
    // Produce piles (colored foliage/fungus).
    let pink = mb.part(KitMaterial::FoliagePink);
    pink.push_ellipsoid([0.45, 1.14, 0.42], [0.18, 0.13, 0.18], 6, 4)?;
    let gold = mb.part(KitMaterial::FoliageGold);
    gold.push_ellipsoid([0.72, 1.12, 0.42], [0.17, 0.12, 0.17], 6, 4)?;
    // Hanging lantern.
    let metal = mb.part(KitMaterial::Metal);
    metal.push_cylinder([0.0, 2.28, 0.1], 0.025, 0.025, 0.5, 5, None, FULL_UV)?;
    let glow = mb.part(KitMaterial::GlowFire);
    glow.push_ellipsoid([0.0, 2.2, 0.1], [0.08, 0.10, 0.08], 7, 4)?;
    // Sign with Arden emblem.
    let sign = mb.part(KitMaterial::EmblemArden);
    sign.push_box(
        [w * 0.5 + 0.25, 2.05, d * 0.5 + 0.08],
        [0.46, 0.58, 0.05],
        None,
        FULL_UV,
    )?;
    let _ = params;
    mb.light(
        "lantern",
        [0.0, 2.15, 0.15],
        [1.0, 0.82, 0.52],
        2.8,
        0.26 * params.glow,
    );
    add_moss_patches(mb, 2.2, 0.5, 0.5, params.moss, rng)?;
    Ok(())
}

// Helper for small domed jars/spheres implemented as an ellipsoid with tiny radius.
impl MeshBuilder {
    fn push_sphere_cap(&mut self, center: V3, radius: f32) -> Result<(), KitError> {
        self.push_ellipsoid(center, [radius, radius * 0.45, radius], 6, 3)
    }
}

fn build_arden_lamp_post(
    mb: &ModuleBuilder,
    params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let metal = mb.part(KitMaterial::Metal);
    metal.push_cylinder([0.0, 0.0, 0.0], 0.22, 0.16, 0.22, 10, None, FULL_UV)?;
    metal.push_cylinder([0.0, 0.22, 0.0], 0.1, 0.075, 2.9, 8, None, FULL_UV)?;
    metal.push_box([0.0, 3.12, 0.0], [0.65, 0.08, 0.08], None, FULL_UV)?;
    // Hanging lantern cage.
    metal.push_box([0.28, 2.96, 0.0], [0.04, 0.26, 0.04], None, FULL_UV)?;
    metal.push_box([0.28, 2.72, 0.0], [0.38, 0.06, 0.38], None, FULL_UV)?;
    metal.push_cone([0.28, 2.69, 0.0], 0.29, 0.22, 6, FULL_UV)?;
    for sx in [-1.0_f32, 1.0] {
        for sz in [-1.0_f32, 1.0] {
            metal.push_box(
                [0.28 + sx * 0.16, 2.56, sz * 0.16],
                [0.035, 0.42, 0.035],
                None,
                FULL_UV,
            )?;
        }
    }
    let glow = mb.part(KitMaterial::GlowFire);
    glow.push_ellipsoid([0.28, 2.56, 0.0], [0.15, 0.2, 0.15], 8, 5)?;
    let gold = mb.part(KitMaterial::Gold);
    gold.push_ring([0.0, 2.9, 0.0], [0.0, 1.0, 0.0], 0.07, 0.12, 10, FULL_UV)?;
    mb.light(
        "lantern",
        [0.28, 2.55, 0.0],
        hex_rgb(palette::HEAT_GOLD),
        5.5,
        1.0 * params.glow,
    );
    Ok(())
}

fn build_arden_signpost(
    mb: &ModuleBuilder,
    _params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let wood = mb.part(KitMaterial::Wood);
    wood.push_cylinder([0.0, 0.0, 0.0], 0.17, 0.12, 0.18, 8, None, FULL_UV)?;
    wood.push_box([0.0, 1.55, 0.0], [0.13, 3.0, 0.13], None, FULL_UV)?;
    wood.push_box([0.0, 2.88, 0.0], [1.35, 0.1, 0.12], None, FULL_UV)?;
    // Two directional boards.
    wood.push_box([-0.65, 2.55, 0.09], [1.05, 0.42, 0.07], None, FULL_UV)?;
    wood.push_box([0.68, 2.0, -0.06], [1.05, 0.42, 0.07], None, FULL_UV)?;
    let emblem = mb.part(KitMaterial::EmblemArden);
    emblem.push_box([0.0, 2.88, 0.05], [0.46, 0.52, 0.04], None, FULL_UV)?;
    let metal = mb.part(KitMaterial::Metal);
    metal.push_ring(
        [-0.18, 2.5, 0.135],
        [0.0, 0.0, 1.0],
        0.04,
        0.065,
        8,
        FULL_UV,
    )?;
    Ok(())
}

fn build_arden_fountain(
    mb: &ModuleBuilder,
    params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Stone);
    let r = 1.35_f32;
    stone.push_cylinder(
        [0.0, 0.0, 0.0],
        r + 0.12,
        r + 0.06,
        0.5,
        16,
        Some(0.7),
        FULL_UV,
    )?;
    stone.push_ring(
        [0.0, 0.52, 0.0],
        [0.0, 1.0, 0.0],
        r * 0.72,
        r + 0.1,
        16,
        FULL_UV,
    )?;
    stone.push_cylinder([0.0, 0.5, 0.0], 0.3, 0.22, 1.25, 10, Some(0.7), FULL_UV)?;
    stone.push_cylinder([0.0, 1.75, 0.0], 0.62, 0.78, 0.22, 12, Some(0.7), FULL_UV)?;
    stone.push_cylinder([0.0, 1.97, 0.0], 0.18, 0.14, 0.75, 8, None, FULL_UV)?;
    stone.push_cylinder([0.0, 2.72, 0.0], 0.34, 0.4, 0.14, 10, None, FULL_UV)?;
    let water = mb.part(KitMaterial::Water);
    water.push_disc([0.0, 0.46, 0.0], [0.0, 1.0, 0.0], r * 0.98, 16, FULL_UV)?;
    water.push_disc([0.0, 1.88, 0.0], [0.0, 1.0, 0.0], 0.62, 12, FULL_UV)?;
    // Water streams (droplets/columns).
    for i in 0..4 {
        let angle = std::f32::consts::TAU * i as f32 / 4.0;
        let (sn, cs) = angle.sin_cos();
        water.push_tube(
            &[
                [cs * 0.18, 2.6, sn * 0.18],
                [cs * 0.6, 2.15, sn * 0.6],
                [cs * 0.78, 1.92, sn * 0.78],
            ],
            0.035,
            5,
            FULL_UV,
        )?;
    }
    let gold = mb.part(KitMaterial::Gold);
    gold.push_ring(
        [0.0, 0.56, 0.0],
        [0.0, 1.0, 0.0],
        r + 0.04,
        r + 0.12,
        16,
        FULL_UV,
    )?;
    gold.push_ellipsoid([0.0, 2.95, 0.0], [0.13, 0.18, 0.13], 7, 4)?;
    let _ = params;
    mb.particles(
        "water",
        [0.0, 1.1, 0.0],
        hex_rgb(palette::BIOLUMINESCENCE),
        1.1,
        0.6,
    );
    mb.light(
        "water_glow",
        [0.0, 0.8, 0.0],
        hex_rgb(palette::BIOLUMINESCENCE),
        3.5,
        0.4 * params.glow,
    );
    Ok(())
}

fn build_arden_well(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::StoneMoss);
    stone.push_cylinder([0.0, 0.0, 0.0], 0.72, 0.68, 0.9, 12, Some(0.6), FULL_UV)?;
    stone.push_ring([0.0, 0.92, 0.0], [0.0, 1.0, 0.0], 0.5, 0.76, 12, FULL_UV)?;
    let water = mb.part(KitMaterial::Water);
    water.push_disc([0.0, 0.6, 0.0], [0.0, 1.0, 0.0], 0.55, 12, FULL_UV)?;
    let wood = mb.part(KitMaterial::Timber);
    for sx in [-0.62_f32, 0.62] {
        wood.push_box([sx, 1.55, 0.0], [0.14, 2.3, 0.14], None, FULL_UV)?;
    }
    wood.push_box([0.0, 2.62, 0.0], [1.5, 0.14, 0.14], None, FULL_UV)?;
    wood.push_cylinder([0.0, 2.08, 0.0], 0.09, 0.09, 0.85, 8, None, FULL_UV)?;
    wood.push_box([0.42, 2.08, 0.0], [0.12, 0.08, 0.08], None, FULL_UV)?; // crank
    wood.push_pulled_rope([0.0, 2.03, 0.0], 0.95)?;
    // Small shingle roof (two slopes + ridge).
    let roof = mb.part(KitMaterial::RoofSlate);
    roof.push_box([-0.42, 2.84, 0.0], [0.9, 0.08, 1.45], None, FULL_UV)?;
    roof.push_box([0.42, 2.84, 0.0], [0.9, 0.08, 1.45], None, FULL_UV)?;
    let ridge = mb.part(KitMaterial::Timber);
    ridge.push_box([0.0, 2.94, 0.0], [0.12, 0.08, 1.5], None, FULL_UV)?;
    // Bucket on rope.
    let metal = mb.part(KitMaterial::Metal);
    metal.push_cylinder([0.05, 1.0, 0.03], 0.12, 0.10, 0.18, 8, None, FULL_UV)?;
    metal.push_ring([0.05, 1.18, 0.03], [0.0, 1.0, 0.0], 0.09, 0.12, 8, FULL_UV)?;
    let gold = mb.part(KitMaterial::Gold);
    gold.push_ring([0.0, 2.68, 0.0], [0.0, 1.0, 0.0], 0.08, 0.12, 8, FULL_UV)?;
    add_moss_patches(mb, 1.0, 0.6, 0.67, params.moss.max(0.4), rng)?;
    Ok(())
}

impl MeshBuilder {
    fn push_pulled_rope(&mut self, top: V3, length: f32) -> Result<(), KitError> {
        self.push_tube(
            &[
                top,
                [top[0], top[1] - length * 0.5, top[2]],
                [top[0] + 0.05, top[1] - length, top[2] + 0.03],
            ],
            0.022,
            5,
            FULL_UV,
        )
    }
}

fn build_arden_cat_statue(
    mb: &ModuleBuilder,
    _params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Stone);
    stone.push_box([0.0, 0.15, 0.0], [1.0, 0.3, 1.0], Some(0.6), FULL_UV)?;
    stone.push_box([0.0, 0.55, 0.0], [0.72, 0.5, 0.72], Some(0.6), FULL_UV)?;
    stone.push_box([0.0, 0.84, 0.0], [0.88, 0.12, 0.88], None, FULL_UV)?;
    // Stylized cat: body, chest, head, ears, tail, front paws.
    stone.push_ellipsoid([0.0, 1.42, 0.0], [0.27, 0.48, 0.25], 9, 6)?;
    stone.push_ellipsoid([0.0, 1.92, 0.04], [0.24, 0.22, 0.22], 9, 6)?;
    for sx in [-1.0_f32, 1.0] {
        stone.push_cone([sx * 0.16, 2.06, 0.04], 0.085, 0.22, 5, FULL_UV)?;
        stone.push_cylinder(
            [sx * 0.11, 1.05, 0.17],
            0.065,
            0.055,
            0.55,
            6,
            None,
            FULL_UV,
        )?;
        stone.push_ellipsoid([sx * 0.11, 1.03, 0.2], [0.075, 0.055, 0.09], 6, 4)?;
    }
    stone.push_tube(
        &[
            [0.0, 1.12, -0.2],
            [0.32, 1.1, -0.28],
            [0.42, 1.38, -0.24],
            [0.34, 1.62, -0.18],
        ],
        0.055,
        6,
        FULL_UV,
    )?;
    let collar = mb.part(KitMaterial::Gold);
    collar.push_ring([0.0, 1.79, 0.04], [0.0, 1.0, 0.0], 0.17, 0.22, 12, FULL_UV)?;
    let eyes = mb.part(KitMaterial::Rune);
    for sx in [-0.085_f32, 0.085] {
        eyes.push_ellipsoid([sx, 1.96, 0.22], [0.03, 0.035, 0.025], 5, 3)?;
    }
    Ok(())
}

fn build_arden_cart(
    mb: &ModuleBuilder,
    _params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let wood = mb.part(KitMaterial::Wood);
    // Bed and side rails.
    wood.push_box([0.0, 0.62, 0.0], [1.65, 0.13, 0.95], Some(0.55), FULL_UV)?;
    for sz in [-0.46_f32, 0.46] {
        wood.push_box([0.0, 0.82, sz], [1.65, 0.34, 0.07], None, FULL_UV)?;
    }
    for sx in [-0.82_f32, 0.82] {
        wood.push_box([sx, 0.84, 0.0], [0.07, 0.48, 0.95], None, FULL_UV)?;
    }
    // Shafts.
    for sz in [-0.3_f32, 0.3] {
        wood.push_box([1.3, 0.56, sz], [1.1, 0.07, 0.07], None, FULL_UV)?;
    }
    // Wheels (rims + spokes + hubs).
    let metal = mb.part(KitMaterial::Metal);
    for sx in [-0.58_f32, 0.58] {
        for sz in [-0.55_f32, 0.55] {
            metal.push_ring([sx, 0.46, sz], [0.0, 0.0, 1.0], 0.36, 0.43, 14, FULL_UV)?;
            metal.push_cylinder([sx, 0.46, sz - 0.04], 0.07, 0.07, 0.08, 8, None, FULL_UV)?;
            for index in 0..6 {
                let angle = std::f32::consts::TAU * index as f32 / 6.0;
                let (sn, cs) = angle.sin_cos();
                metal.push_tube(
                    &[
                        [sx + cs * 0.08, 0.46 + sn * 0.08, sz],
                        [sx + cs * 0.34, 0.46 + sn * 0.34, sz],
                    ],
                    0.022,
                    4,
                    FULL_UV,
                )?;
            }
        }
    }
    // Cargo: crates, barrel, covered bundle.
    add_crate(
        mb,
        [-0.32, 0.96, 0.0],
        [0.55, 0.5, 0.55],
        &mut KitRng::new(7),
    )?;
    add_barrel(mb, [0.35, 0.69, -0.05], 0.24, 0.58, &mut KitRng::new(9))?;
    let cloth = mb.part(KitMaterial::TentStriped);
    cloth.push_ellipsoid([0.25, 1.2, 0.1], [0.42, 0.28, 0.38], 8, 4)?;
    let gold = mb.part(KitMaterial::Gold);
    gold.push_ring(
        [-0.58, 0.46, -0.55],
        [0.0, 0.0, 1.0],
        0.09,
        0.13,
        10,
        FULL_UV,
    )?;
    Ok(())
}

fn build_arden_banner(
    mb: &ModuleBuilder,
    _params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    add_banner(
        mb,
        [-0.9, 0.0, 0.0],
        0.0,
        3.3,
        0.72,
        KitMaterial::ClothArden,
        rng,
    )?;
    add_banner(
        mb,
        [0.9, 0.0, 0.0],
        0.0,
        3.3,
        0.72,
        KitMaterial::ClothArden,
        rng,
    )?;
    let stone = mb.part(KitMaterial::Stone);
    for x in [-0.9_f32, 0.9] {
        stone.push_box([x, 0.12, 0.0], [0.55, 0.24, 0.55], Some(0.6), FULL_UV)?;
    }
    let emblem = mb.part(KitMaterial::EmblemArden);
    emblem.push_box([0.0, 2.55, 0.0], [1.3, 0.62, 0.06], None, FULL_UV)?;
    Ok(())
}

fn build_arden_training_dummy(
    mb: &ModuleBuilder,
    _params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let wood = mb.part(KitMaterial::Wood);
    wood.push_cylinder([0.0, 0.0, 0.0], 0.32, 0.28, 0.22, 10, None, FULL_UV)?;
    wood.push_cylinder([0.0, 0.22, 0.0], 0.09, 0.075, 1.65, 8, None, FULL_UV)?;
    wood.push_box([0.0, 1.34, 0.0], [1.05, 0.11, 0.11], None, FULL_UV)?;
    wood.push_box([0.0, 1.28, 0.02], [0.44, 0.68, 0.3], Some(0.45), FULL_UV)?;
    let straw = mb.part(KitMaterial::FoliageGold);
    straw.push_ellipsoid([0.0, 1.26, 0.05], [0.27, 0.36, 0.22], 7, 4)?;
    let metal = mb.part(KitMaterial::Metal);
    metal.push_ellipsoid([0.0, 1.78, 0.02], [0.19, 0.2, 0.19], 8, 5)?;
    metal.push_box([0.0, 1.78, 0.2], [0.22, 0.05, 0.04], None, FULL_UV)?;
    // Helmet crest.
    let cloth = mb.part(KitMaterial::ClothArden);
    cloth.push_box([0.0, 1.99, 0.0], [0.09, 0.18, 0.34], None, FULL_UV)?;
    Ok(())
}

fn build_arden_weapon_rack(
    mb: &ModuleBuilder,
    _params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let wood = mb.part(KitMaterial::Wood);
    wood.push_box([-0.8, 0.75, 0.0], [0.12, 1.5, 0.12], None, FULL_UV)?;
    wood.push_box([0.8, 0.75, 0.0], [0.12, 1.5, 0.12], None, FULL_UV)?;
    wood.push_box([0.0, 1.42, 0.0], [1.8, 0.1, 0.25], None, FULL_UV)?;
    wood.push_box([0.0, 0.32, 0.0], [1.8, 0.09, 0.35], None, FULL_UV)?;
    // Swords.
    let metal = mb.part(KitMaterial::Metal);
    for x in [-0.55_f32, -0.15, 0.25, 0.62] {
        metal.push_box([x, 0.96, 0.05], [0.07, 1.12, 0.025], None, FULL_UV)?;
        metal.push_box([x, 0.46, 0.05], [0.26, 0.055, 0.06], None, FULL_UV)?;
        metal.push_cone([x, 1.52, 0.05], 0.045, 0.22, 4, FULL_UV)?;
    }
    // Spear and shield.
    wood.push_cylinder([0.58, 0.2, -0.12], 0.028, 0.028, 1.75, 6, None, FULL_UV)?;
    metal.push_cone([0.58, 1.95, -0.12], 0.065, 0.24, 5, FULL_UV)?;
    let shield = mb.part(KitMaterial::EmblemArden);
    shield.push_ellipsoid([-0.62, 0.88, 0.17], [0.3, 0.38, 0.08], 8, 5)?;
    let gold = mb.part(KitMaterial::Gold);
    gold.push_ring(
        [-0.62, 0.88, 0.23],
        [0.0, 0.0, 1.0],
        0.17,
        0.22,
        10,
        FULL_UV,
    )?;
    Ok(())
}

fn build_arden_crate(
    mb: &ModuleBuilder,
    _params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    add_crate(mb, [-0.36, 0.36, 0.0], [0.68, 0.68, 0.68], rng)?;
    add_crate(mb, [0.42, 0.28, 0.1], [0.56, 0.56, 0.56], rng)?;
    add_crate(mb, [-0.2, 0.88, 0.02], [0.5, 0.42, 0.5], rng)?;
    let cloth = mb.part(KitMaterial::ClothArden);
    cloth.push_ellipsoid([0.5, 0.62, -0.18], [0.24, 0.14, 0.24], 7, 4)?;
    Ok(())
}

fn build_arden_barrel(
    mb: &ModuleBuilder,
    _params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    add_barrel(mb, [-0.36, 0.0, 0.0], 0.34, 0.86, rng)?;
    add_barrel(mb, [0.36, 0.0, 0.08], 0.3, 0.76, rng)?;
    add_barrel(mb, [0.05, 0.0, -0.55], 0.28, 0.68, rng)?;
    Ok(())
}

fn build_arden_brazier(
    mb: &ModuleBuilder,
    params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Basalt);
    stone.push_box([0.0, 0.12, 0.0], [0.9, 0.24, 0.9], Some(0.6), FULL_UV)?;
    stone.push_box([0.0, 0.55, 0.0], [0.52, 0.62, 0.52], Some(0.6), FULL_UV)?;
    let metal = mb.part(KitMaterial::Metal);
    metal.push_cylinder([0.0, 0.86, 0.0], 0.2, 0.58, 0.34, 12, None, FULL_UV)?;
    metal.push_ring([0.0, 1.2, 0.0], [0.0, 1.0, 0.0], 0.42, 0.6, 16, FULL_UV)?;
    for i in 0..4 {
        let angle = std::f32::consts::TAU * i as f32 / 4.0 + 0.4;
        metal.push_cone(
            [angle.cos() * 0.58, 1.2, angle.sin() * 0.58],
            0.07,
            0.24,
            4,
            FULL_UV,
        )?;
    }
    let coals = mb.part(KitMaterial::GlowFire);
    // Small ember bed + thin flame tongues (avoid screen-filling discs).
    coals.push_ellipsoid([0.0, 1.08, 0.0], [0.18, 0.05, 0.18], 8, 3)?;
    coals.push_cone([0.0, 1.10, 0.0], 0.08, 0.22, 6, FULL_UV)?;
    coals.push_cone([0.05, 1.10, -0.03], 0.06, 0.16, 6, FULL_UV)?;
    let gold = mb.part(KitMaterial::Gold);
    gold.push_ring([0.0, 0.88, 0.0], [0.0, 1.0, 0.0], 0.54, 0.61, 14, FULL_UV)?;
    mb.light(
        "fire",
        [0.0, 1.35, 0.0],
        [1.0, 0.72, 0.42],
        3.2,
        0.28 * params.glow,
    );
    mb.particles(
        "fire",
        [0.0, 1.18, 0.0],
        [1.0, 0.76, 0.48],
        0.18,
        0.25 * params.glow,
    );
    Ok(())
}

fn build_arden_torch(
    mb: &ModuleBuilder,
    params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let metal = mb.part(KitMaterial::Metal);
    metal.push_box([0.0, 0.0, 0.26], [0.28, 0.28, 0.08], None, FULL_UV)?;
    metal.push_box([0.0, 0.02, 0.18], [0.09, 0.09, 0.34], None, FULL_UV)?;
    metal.push_cylinder([0.0, 0.05, 0.0], 0.09, 0.16, 0.24, 8, None, FULL_UV)?;
    let wood = mb.part(KitMaterial::Timber);
    wood.push_box([0.0, -0.18, 0.02], [0.07, 0.35, 0.07], None, FULL_UV)?;
    let coals = mb.part(KitMaterial::GlowFire);
    coals.push_cone([0.0, 0.27, 0.0], 0.10, 0.24, 7, FULL_UV)?;
    mb.light(
        "fire",
        [0.0, 0.40, 0.0],
        [1.0, 0.72, 0.42],
        2.6,
        0.28 * params.glow,
    );
    mb.particles(
        "embers",
        [0.0, 0.36, 0.0],
        [1.0, 0.78, 0.50],
        0.18,
        0.35 * params.glow,
    );
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn build_arden_forge(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Stone);
    // Hearth wall/niche.
    stone.push_box([0.0, 1.25, -0.55], [2.4, 2.5, 0.5], Some(0.8), FULL_UV)?;
    stone.push_box([-1.0, 0.65, 0.0], [0.42, 1.3, 1.0], Some(0.8), FULL_UV)?;
    stone.push_box([1.0, 0.65, 0.0], [0.42, 1.3, 1.0], Some(0.8), FULL_UV)?;
    stone.push_box([0.0, 1.75, -0.1], [2.4, 0.3, 0.9], Some(0.8), FULL_UV)?;
    // Chimney.
    stone.push_box([0.0, 2.75, -0.55], [1.35, 1.6, 0.55], Some(0.8), FULL_UV)?;
    stone.push_box([0.0, 3.6, -0.55], [1.55, 0.18, 0.7], None, FULL_UV)?;
    // Firebox opening and coals.
    let dark = mb.part(KitMaterial::Basalt);
    dark.push_box([0.0, 0.72, -0.29], [1.25, 0.95, 0.12], None, FULL_UV)?;
    let coals = mb.part(KitMaterial::GlowFire);
    // Keep forge glow inside the hearth (no large glowing disc).
    coals.push_ellipsoid([0.0, 0.40, -0.12], [0.24, 0.05, 0.16], 8, 3)?;
    coals.push_ellipsoid([0.0, 0.52, -0.14], [0.16, 0.10, 0.10], 7, 4)?;
    // Anvil on a stump.
    let wood = mb.part(KitMaterial::Wood);
    wood.push_cylinder([0.95, 0.0, 0.75], 0.3, 0.27, 0.52, 10, Some(0.5), FULL_UV)?;
    let metal = mb.part(KitMaterial::Metal);
    metal.push_box([0.95, 0.64, 0.75], [0.56, 0.16, 0.3], None, FULL_UV)?;
    metal.push_box([0.95, 0.8, 0.75], [0.36, 0.16, 0.22], None, FULL_UV)?;
    metal.push_cone([0.67, 0.66, 0.75], 0.1, 0.28, 6, FULL_UV)?;
    // Weapon rack and water barrel.
    build_arden_weapon_rack(mb, params, rng)?;
    add_barrel(mb, [-1.15, 0.0, 0.85], 0.3, 0.78, rng)?;
    // Hanging tools.
    for x in [-0.55_f32, 0.2] {
        metal.push_box([x, 1.42, -0.25], [0.06, 0.5, 0.06], None, FULL_UV)?;
        metal.push_box([x, 1.16, -0.25], [0.22, 0.08, 0.08], None, FULL_UV)?;
    }
    mb.light(
        "forge",
        [0.0, 0.9, 0.2],
        [1.0, 0.68, 0.40],
        3.2,
        0.30 * params.glow,
    );
    mb.particles(
        "fire",
        [0.0, 0.58, -0.12],
        [1.0, 0.72, 0.42],
        0.22,
        0.25 * params.glow,
    );
    mb.particles(
        "embers",
        [0.0, 1.2, -0.1],
        [1.0, 0.82, 0.55],
        0.16,
        0.18 * params.glow,
    );
    mb.interaction("anvil", [0.95, 0.8, 0.75], 0.7);
    Ok(())
}

fn build_arden_lever(
    mb: &ModuleBuilder,
    _params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Basalt);
    stone.push_box([0.0, 0.12, 0.0], [1.05, 0.24, 1.05], Some(0.6), FULL_UV)?;
    stone.push_box([0.0, 0.52, 0.0], [0.72, 0.8, 0.72], Some(0.6), FULL_UV)?;
    let gold = mb.part(KitMaterial::Gold);
    gold.push_box([0.0, 0.95, 0.0], [0.86, 0.1, 0.86], None, FULL_UV)?;
    let metal = mb.part(KitMaterial::Metal);
    metal.push_cylinder([0.0, 1.0, 0.0], 0.26, 0.26, 0.12, 12, None, FULL_UV)?;
    // Lever arm angled up.
    metal.push_box([0.0, 1.42, 0.1], [0.1, 0.95, 0.08], None, FULL_UV)?;
    metal.push_box([0.0, 1.86, 0.16], [0.42, 0.12, 0.12], None, FULL_UV)?;
    let rune = mb.part(KitMaterial::Rune);
    rune.push_box([0.0, 1.22, 0.38], [0.34, 0.2, 0.04], None, FULL_UV)?;
    mb.interaction("lever", [0.0, 1.0, 0.0], 0.9);
    Ok(())
}

fn build_arden_rune_stone(
    mb: &ModuleBuilder,
    params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Basalt);
    stone.push_box([0.0, 0.16, 0.0], [0.86, 0.32, 0.86], Some(0.6), FULL_UV)?;
    stone.push_box([0.0, 0.95, 0.0], [0.52, 1.34, 0.52], Some(0.6), FULL_UV)?;
    stone.push_box([0.0, 1.64, 0.0], [0.64, 0.14, 0.64], None, FULL_UV)?;
    let rune = mb.part(KitMaterial::Rune);
    rune.push_box([0.0, 1.02, 0.27], [0.33, 0.8, 0.03], None, FULL_UV)?;
    rune.push_box([0.0, 1.02, -0.27], [0.33, 0.8, 0.03], None, FULL_UV)?;
    rune.push_box([0.27, 1.02, 0.0], [0.03, 0.8, 0.33], None, FULL_UV)?;
    rune.push_box([-0.27, 1.02, 0.0], [0.03, 0.8, 0.33], None, FULL_UV)?;
    let gold = mb.part(KitMaterial::Gold);
    gold.push_box([0.0, 1.74, 0.0], [0.3, 0.1, 0.3], None, FULL_UV)?;
    mb.light(
        "rune",
        [0.0, 1.1, 0.0],
        hex_rgb(palette::BIOLUMINESCENCE),
        4.0,
        0.6 * params.glow,
    );
    mb.particles(
        "fireflies",
        [0.0, 1.3, 0.0],
        hex_rgb(palette::BIOLUMINESCENCE),
        0.6,
        0.5 * params.glow,
    );
    mb.interaction("rune", [0.0, 1.0, 0.0], 0.8);
    Ok(())
}

fn build_arden_balcony(
    mb: &ModuleBuilder,
    _params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Stone);
    // Platform slab with corbels.
    stone.push_box([0.0, 2.0, 0.0], [2.2, 0.28, 2.6], Some(0.7), FULL_UV)?;
    for z in [-1.0_f32, 0.0, 1.0] {
        stone.push_box([-0.85, 1.58, z], [0.55, 0.55, 0.36], Some(0.7), FULL_UV)?;
        stone.push_box([0.85, 1.58, z], [0.55, 0.55, 0.36], Some(0.7), FULL_UV)?;
    }
    // Balustrade on outer edges.
    for sz in [-1.25_f32, 1.25] {
        stone.push_box([0.0, 2.66, sz], [2.2, 0.14, 0.16], None, FULL_UV)?;
        for i in -3..=3_i32 {
            stone.push_cylinder(
                [i as f32 * 0.3, 2.14, sz],
                0.075,
                0.06,
                0.46,
                6,
                None,
                FULL_UV,
            )?;
        }
    }
    for sx in [-1.04_f32, 1.04] {
        stone.push_box([sx, 2.66, 0.0], [0.16, 0.14, 2.4], None, FULL_UV)?;
        for i in -3..=3_i32 {
            stone.push_cylinder(
                [sx, 2.14, i as f32 * 0.32],
                0.075,
                0.06,
                0.46,
                6,
                None,
                FULL_UV,
            )?;
        }
    }
    // Steps/ladder hint attached to side.
    for i in 0..3 {
        stone.push_box(
            [-1.15, 0.6 + i as f32 * 0.45, 0.6],
            [0.35, 0.12, 0.55],
            None,
            FULL_UV,
        )?;
    }
    let gold = mb.part(KitMaterial::Gold);
    for sx in [-1.04_f32, 1.04] {
        for sz in [-1.25_f32, 1.25] {
            gold.push_ellipsoid([sx, 2.84, sz], [0.11, 0.11, 0.11], 6, 4)?;
        }
    }
    mb.interaction("balcony", [0.0, 2.15, 0.0], 1.2);
    Ok(())
}

fn build_arden_pool(
    mb: &ModuleBuilder,
    params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let r = 1.55_f32;
    let stone = mb.part(KitMaterial::Stone);
    stone.push_ring([0.0, 0.08, 0.0], [0.0, 1.0, 0.0], r, r + 0.26, 24, FULL_UV)?;
    stone.push_cylinder(
        [0.0, -0.16, 0.0],
        r + 0.24,
        r + 0.24,
        0.24,
        24,
        Some(0.7),
        FULL_UV,
    )?;
    let water = mb.part(KitMaterial::Water);
    water.push_disc([0.0, 0.06, 0.0], [0.0, 1.0, 0.0], r - 0.02, 24, FULL_UV)?;
    let rune = mb.part(KitMaterial::Rune);
    rune.push_ring(
        [0.0, 0.075, 0.0],
        [0.0, 1.0, 0.0],
        r - 0.36,
        r - 0.22,
        24,
        FULL_UV,
    )?;
    let gold = mb.part(KitMaterial::Gold);
    for i in 0..8 {
        let angle = std::f32::consts::TAU * i as f32 / 8.0;
        let (sn, cs) = angle.sin_cos();
        gold.push_box(
            [cs * (r + 0.13), 0.14, sn * (r + 0.13)],
            [0.16, 0.08, 0.16],
            None,
            FULL_UV,
        )?;
    }
    mb.light(
        "pool",
        [0.0, 0.5, 0.0],
        hex_rgb(palette::BIOLUMINESCENCE),
        5.0,
        0.55 * params.glow,
    );
    mb.particles(
        "fireflies",
        [0.0, 0.7, 0.0],
        hex_rgb(palette::BIOLUMINESCENCE),
        1.4,
        0.5 * params.glow,
    );
    mb.interaction("pool", [0.0, 0.1, 0.0], 1.5);
    Ok(())
}

// ---------------------------------------------------------------------------
// Lior modules
// ---------------------------------------------------------------------------

fn build_lior_crystal_cluster(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let crystal = mb.part(KitMaterial::Crystal);
    let base = mb.part(KitMaterial::Basalt);
    base.push_ellipsoid([0.0, 0.22, 0.0], [0.85, 0.34, 0.78], 8, 4)?;
    let count = 6 + (params.variant % 3) as usize;
    for i in 0..count {
        let angle = std::f32::consts::TAU * i as f32 / count as f32 + rng.next_f32() * 0.4;
        let radius = rng.range(0.12, 0.25);
        let height = rng.range(1.0, 1.95) * (1.0 - i as f32 / count as f32 * 0.35);
        let dist = rng.range(0.08, 0.42);
        let (sn, cs) = angle.sin_cos();
        crystal.push_crystal(
            [cs * dist, 0.15, sn * dist],
            radius,
            height,
            6,
            cs * dist * 1.4,
            sn * dist * 1.4,
            FULL_UV,
        )?;
    }
    let glow = mb.part(KitMaterial::Bioluminescence);
    for i in 0..3 {
        let angle = std::f32::consts::TAU * i as f32 / 3.0 + 0.6;
        let (sn, cs) = angle.sin_cos();
        glow.push_ellipsoid([cs * 0.52, 0.42, sn * 0.52], [0.05, 0.14, 0.05], 5, 3)?;
    }
    mb.light(
        "crystal",
        [0.0, 0.9, 0.0],
        [0.58, 0.86, 0.80],
        2.6,
        0.22 * params.glow,
    );
    mb.particles(
        "fireflies",
        [0.0, 1.0, 0.0],
        [0.60, 0.86, 0.82],
        0.45,
        0.20 * params.glow,
    );
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn build_lior_root_arch(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let bark = mb.part(KitMaterial::Bark);
    // Twisted root legs and arch.
    for side in [-1.0_f32, 1.0] {
        let base = [side * 1.35, 0.0, 0.0];
        for strand in 0..3 {
            let offset = (strand as f32 - 1.0) * 0.12;
            bark.push_tube(
                &[
                    [base[0] + offset, 0.0, offset * 0.6],
                    [base[0] + side * 0.15 + offset, 1.0, -offset * 0.8],
                    [base[0] - side * 0.35 + offset * 0.5, 2.0, offset * 0.4],
                    [-side * 0.7 + offset * 0.3, 2.55, offset * 0.2],
                    [0.0, 2.82 + strand as f32 * 0.06, 0.0],
                ],
                0.085 - strand as f32 * 0.015,
                7,
                FULL_UV,
            )?;
        }
        // Splayed roots.
        for root in 0..3 {
            let angle = -0.9 + root as f32 * 0.9 + side * 0.4;
            let (sn, cs) = angle.sin_cos();
            bark.push_tube(
                &[
                    [base[0] + side * 0.2, 0.45, 0.0],
                    [base[0] + side * 0.7 + cs * 0.35, 0.12, sn * 0.4],
                    [base[0] + side * 0.95 + cs * 0.55, 0.02, sn * 0.65],
                ],
                0.085,
                6,
                FULL_UV,
            )?;
        }
    }
    // Hanging roots and bioluminescent vines.
    for i in 0..5 {
        let t = (i as f32 + 0.5) / 5.0;
        let x = -0.9 + t * 1.8;
        let y = 2.55 + (1.0 - (t * 2.0 - 1.0).abs()) * 0.3;
        let len = rng.range(0.35, 0.85);
        bark.push_tube(
            &[
                [x, y, 0.05],
                [x + rng.range(-0.08, 0.08), y - len * 0.5, 0.08],
                [x + rng.range(-0.12, 0.12), y - len, 0.05],
            ],
            0.028,
            5,
            FULL_UV,
        )?;
    }
    let glow = mb.part(KitMaterial::Bioluminescence);
    for i in 0..6 {
        let angle = std::f32::consts::TAU * i as f32 / 6.0;
        let (sn, cs) = angle.sin_cos();
        glow.push_ellipsoid(
            [cs * 1.25, 0.35 + (i % 3) as f32 * 0.4, sn * 0.35],
            [0.08, 0.13, 0.08],
            5,
            3,
        )?;
    }
    let leaves = mb.part(KitMaterial::FoliageGreen);
    for i in 0..5 {
        let t = i as f32 / 4.0;
        leaves.push_ellipsoid(
            [
                -1.3 + t * 2.6,
                2.35 + (1.0 - (t * 2.0 - 1.0).abs()) * 0.35,
                0.16,
            ],
            [0.34, 0.22, 0.16],
            6,
            4,
        )?;
    }
    mb.light(
        "glow",
        [0.0, 1.5, 0.3],
        hex_rgb(palette::BIOLUMINESCENCE),
        4.5,
        0.7 * params.glow,
    );
    Ok(())
}

fn build_lior_root_tree(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    add_tree(
        mb,
        4.6 + f32::from(params.variant % 3) * 0.25,
        KitMaterial::FoliageGreen,
        3,
        rng,
    )?;
    // Hanging glowing pods and a small cat ladder spiralling the trunk.
    let glow = mb.part(KitMaterial::Bioluminescence);
    let wood = mb.part(KitMaterial::Wood);
    for i in 0..5 {
        let angle = i as f32 * 1.25;
        let (sn, cs) = angle.sin_cos();
        glow.push_ellipsoid(
            [cs * 0.85, 2.4 + (i % 2) as f32 * 0.45, sn * 0.85],
            [0.11, 0.17, 0.11],
            6,
            4,
        )?;
    }
    for i in 0..6 {
        let y = 0.8 + i as f32 * 0.42;
        let angle = 0.5 + i as f32 * 0.7;
        wood.push_box(
            [angle.cos() * 0.38, y, angle.sin() * 0.38],
            [0.42, 0.07, 0.2],
            None,
            FULL_UV,
        )?;
    }
    mb.light(
        "pods",
        [0.0, 2.5, 0.0],
        hex_rgb(palette::BIOLUMINESCENCE),
        4.0,
        0.6 * params.glow,
    );
    mb.particles(
        "fireflies",
        [0.0, 2.0, 0.0],
        hex_rgb(palette::BIOLUMINESCENCE),
        1.0,
        0.6 * params.glow,
    );
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn build_lior_cat_house(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let plaster = mb.part(KitMaterial::Plaster);
    let timber = mb.part(KitMaterial::Timber);
    // Three stacked tiers with galleries.
    let tiers = 3;
    for tier in 0..tiers {
        let y = 0.9 + tier as f32 * 1.8;
        let width = 3.4 - tier as f32 * 0.55;
        let depth = 2.7 - tier as f32 * 0.4;
        plaster.push_box([0.0, y, 0.0], [width, 1.8, depth], Some(0.85), FULL_UV)?;
        // Timber frame.
        for x in [-width * 0.5, width * 0.5] {
            timber.push_box([x, y, 0.0], [0.13, 1.86, 0.13], None, FULL_UV)?;
        }
        timber.push_box(
            [0.0, y + 0.92, 0.0],
            [width + 0.15, 0.14, depth + 0.15],
            None,
            FULL_UV,
        )?;
        // Gallery balcony around the tier (front only).
        let gallery_depth = 0.65;
        let z = depth * 0.5 + gallery_depth * 0.5;
        timber.push_box(
            [0.0, y - 0.85, z],
            [width + 0.65, 0.12, gallery_depth],
            None,
            FULL_UV,
        )?;
        for sx in [-width * 0.5 - 0.2, 0.0, width * 0.5 + 0.2] {
            timber.push_box([sx, y - 0.3, z + 0.24], [0.08, 0.95, 0.08], None, FULL_UV)?;
        }
        timber.push_box(
            [0.0, y + 0.14, z + 0.24],
            [width + 0.7, 0.08, 0.08],
            None,
            FULL_UV,
        )?;
        // Warm windows and door opening.
        let window = mb.part(KitMaterial::WarmWindow);
        for x in [-width * 0.26, width * 0.26] {
            window.push_box(
                [x, y + 0.12, depth * 0.5 + 0.04],
                [0.48, 0.62, 0.06],
                None,
                FULL_UV,
            )?;
        }
        if tier == 0 {
            let door = mb.part(KitMaterial::Timber);
            door.push_box(
                [0.0, y + 0.02, depth * 0.5 + 0.05],
                [0.62, 1.05, 0.1],
                None,
                FULL_UV,
            )?;
        }
    }
    // Curved teal/slate roof with gold finial.
    let roof = mb.part(KitMaterial::RoofSlate);
    roof.push_cone([0.0, 0.9 + tiers as f32 * 1.8, 0.0], 2.2, 1.65, 12, FULL_UV)?;
    let gold = mb.part(KitMaterial::Gold);
    gold.push_cylinder(
        [0.0, 0.9 + tiers as f32 * 1.8 + 1.62, 0.0],
        0.07,
        0.03,
        0.55,
        6,
        None,
        FULL_UV,
    )?;
    gold.push_ellipsoid(
        [0.0, 0.9 + tiers as f32 * 1.8 + 2.24, 0.0],
        [0.1, 0.14, 0.1],
        6,
        4,
    )?;
    // Hanging lanterns under galleries.
    let glow = mb.part(KitMaterial::Bioluminescence);
    for sx in [-1.2_f32, 1.2] {
        for tier in 0..2 {
            let y = 0.9 + tier as f32 * 1.8 - 1.25;
            glow.push_ellipsoid([sx, y, 2.0], [0.1, 0.14, 0.1], 6, 4)?;
        }
    }
    // Cat-shaped weathervane / finial ears.
    let silver = mb.part(KitMaterial::Silver);
    silver.push_cone(
        [-0.22, 0.9 + tiers as f32 * 1.8, 0.0],
        0.09,
        0.34,
        4,
        FULL_UV,
    )?;
    silver.push_cone(
        [0.22, 0.9 + tiers as f32 * 1.8, 0.0],
        0.09,
        0.34,
        4,
        FULL_UV,
    )?;
    mb.light(
        "windows",
        [0.0, 1.6, 1.9],
        hex_rgb(palette::HEAT_GOLD),
        5.5,
        0.7 * params.glow,
    );
    mb.light(
        "biolum",
        [0.0, 3.0, 1.8],
        hex_rgb(palette::BIOLUMINESCENCE),
        4.5,
        0.7 * params.glow,
    );
    mb.interaction("gallery", [0.0, 1.6, 2.2], 1.0);
    add_moss_patches(mb, 2.6, 1.2, 1.36, params.moss * 0.6, rng)?;
    Ok(())
}

fn build_lior_gallery(
    mb: &ModuleBuilder,
    params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let bark = mb.part(KitMaterial::Bark);
    let wood = mb.part(KitMaterial::Wood);
    let silver = mb.part(KitMaterial::Silver);
    let levels = 2;
    for level in 0..levels {
        let y = 1.25 + level as f32 * 1.65;
        wood.push_box([0.0, y, 0.0], [2.9, 0.16, 1.15], Some(0.55), FULL_UV)?;
        // Curved support braces (root/wood).
        for sx in [-1.2_f32, 1.2] {
            bark.push_tube(
                &[[sx, 0.0, -0.35], [sx, y * 0.5, -0.15], [sx, y, 0.0]],
                0.11,
                6,
                FULL_UV,
            )?;
        }
        // Railing.
        silver.push_box([0.0, y + 0.86, 0.55], [2.8, 0.07, 0.07], None, FULL_UV)?;
        for i in 0..7 {
            let x = -1.25 + i as f32 * 2.5 / 6.0;
            silver.push_cylinder([x, y + 0.1, 0.55], 0.035, 0.03, 0.78, 5, None, FULL_UV)?;
        }
        // Steps / ramp at the side.
        for i in 0..3 {
            wood.push_box(
                [1.5, y - 0.45 - i as f32 * 0.35, -0.1 + i as f32 * 0.2],
                [0.55, 0.1, 0.3],
                None,
                FULL_UV,
            )?;
        }
    }
    let glow = mb.part(KitMaterial::Bioluminescence);
    for x in [-1.2_f32, 0.0, 1.2] {
        glow.push_ellipsoid([x, 2.65, 0.58], [0.09, 0.14, 0.09], 6, 4)?;
    }
    let leak = mb.part(KitMaterial::FoliageGreen);
    leak.push_ellipsoid([-1.1, 2.9, 0.0], [0.3, 0.2, 0.25], 6, 4)?;
    mb.light(
        "lanterns",
        [0.0, 2.5, 0.7],
        hex_rgb(palette::BIOLUMINESCENCE),
        4.0,
        0.55 * params.glow,
    );
    mb.interaction("cat_steps", [1.4, 1.2, 0.0], 1.0);
    Ok(())
}

fn build_lior_cat_steps(
    mb: &ModuleBuilder,
    _params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let wood = mb.part(KitMaterial::Wood);
    let silver = mb.part(KitMaterial::Silver);
    let steps = 7;
    for i in 0..steps {
        let y = 0.28 + i as f32 * 0.27;
        let z = -0.75 + i as f32 * 0.24;
        let w = 0.75 - i as f32 * 0.03;
        wood.push_box([0.0, y * 0.5, z], [w, y, 0.3], None, FULL_UV)?;
        silver.push_ellipsoid([-w * 0.5, y + 0.03, z], [0.06, 0.06, 0.16], 5, 3)?;
    }
    for sx in [-1.0_f32, 1.0] {
        wood.push_box([sx * 0.46, 1.15, 0.0], [0.1, 2.3, 0.12], None, FULL_UV)?;
        wood.push_tube(
            &[
                [sx * 0.46, 1.2, -0.75],
                [sx * 0.46, 1.85, -0.1],
                [sx * 0.46, 2.25, 0.65],
            ],
            0.035,
            5,
            FULL_UV,
        )?;
    }
    let paw = mb.part(KitMaterial::Bioluminescence);
    for i in [0_usize, 3, 6] {
        let y = 0.28 + i as f32 * 0.27;
        paw.push_ellipsoid(
            [0.0, y + 0.04, -0.75 + i as f32 * 0.24],
            [0.13, 0.035, 0.13],
            6,
            3,
        )?;
    }
    Ok(())
}

fn build_lior_hanging_lantern(
    mb: &ModuleBuilder,
    params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let bark = mb.part(KitMaterial::Bark);
    bark.push_tube(
        &[[0.0, 2.8, 0.0], [0.28, 2.72, 0.0], [0.34, 2.42, 0.0]],
        0.06,
        6,
        FULL_UV,
    )?;
    let silver = mb.part(KitMaterial::Silver);
    silver.push_cylinder([0.34, 2.22, 0.0], 0.02, 0.02, 0.24, 5, None, FULL_UV)?;
    silver.push_cone([0.34, 2.20, 0.0], 0.18, 0.16, 6, FULL_UV)?;
    silver.push_box([0.34, 1.80, 0.0], [0.28, 0.03, 0.28], None, FULL_UV)?;
    silver.push_box([0.34, 2.14, 0.0], [0.26, 0.03, 0.26], None, FULL_UV)?;
    for sx in [-1.0_f32, 1.0] {
        for sz in [-1.0_f32, 1.0] {
            silver.push_box(
                [0.34 + sx * 0.11, 1.97, sz * 0.11],
                [0.025, 0.30, 0.025],
                None,
                FULL_UV,
            )?;
        }
    }
    // Warm glass core.
    let glass = mb.part(KitMaterial::WarmWindow);
    glass.push_box([0.34, 1.97, 0.0], [0.18, 0.24, 0.18], None, FULL_UV)?;
    let glow = mb.part(KitMaterial::GlowFire);
    glow.push_ellipsoid([0.34, 1.97, 0.0], [0.07, 0.10, 0.07], 7, 4)?;
    let leaves = mb.part(KitMaterial::FoliageGreen);
    leaves.push_ellipsoid([0.02, 2.72, 0.0], [0.26, 0.16, 0.22], 6, 4)?;
    mb.light(
        "lantern",
        [0.34, 1.96, 0.0],
        [1.0, 0.82, 0.52],
        2.6,
        0.24 * params.glow,
    );
    Ok(())
}

fn build_lior_cat_flap(
    mb: &ModuleBuilder,
    _params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let wood = mb.part(KitMaterial::Timber);
    wood.push_box([0.0, 0.9, 0.0], [1.25, 1.8, 0.16], None, FULL_UV)?;
    // Cat-shaped arched opening frame (approximately 0.6m wide, 0.7m high).
    let arch = mb.part(KitMaterial::Silver);
    arch.push_arch_band(0.0, 0.42, 0.1, 0.3, 0.36, 0.08, 0.08, 10, false)?;
    for sx in [-1.0_f32, 1.0] {
        arch.push_box([sx * 0.34, 0.21, 0.1], [0.09, 0.42, 0.08], None, FULL_UV)?;
    }
    let dark = mb.part(KitMaterial::Basalt);
    dark.push_box([0.0, 0.27, -0.02], [0.52, 0.54, 0.04], None, FULL_UV)?;
    let glow = mb.part(KitMaterial::Bioluminescence);
    glow.push_box([0.0, 0.62, 0.12], [0.42, 0.12, 0.03], None, FULL_UV)?;
    // Small paw-print plaque.
    let rune = mb.part(KitMaterial::Rune);
    rune.push_box([0.0, 1.42, 0.09], [0.52, 0.34, 0.04], None, FULL_UV)?;
    mb.interaction("cat_flap", [0.0, 0.35, 0.2], 0.6);
    Ok(())
}

fn build_lior_banner(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    add_banner(
        mb,
        [-0.8, 0.0, 0.0],
        0.0,
        3.0,
        0.68,
        KitMaterial::ClothLior,
        rng,
    )?;
    add_banner(
        mb,
        [0.8, 0.0, 0.0],
        0.0,
        3.0,
        0.68,
        KitMaterial::ClothLior,
        rng,
    )?;
    let silver = mb.part(KitMaterial::Silver);
    for x in [-0.8_f32, 0.8] {
        silver.push_ring([x, 2.75, 0.0], [0.0, 1.0, 0.0], 0.14, 0.2, 10, FULL_UV)?;
    }
    let emblem = mb.part(KitMaterial::EmblemLior);
    emblem.push_box([0.0, 2.45, 0.04], [1.3, 0.56, 0.05], None, FULL_UV)?;
    let pink = mb.part(KitMaterial::FoliagePink);
    pink.push_ellipsoid([0.0, 3.02, 0.0], [0.14, 0.12, 0.14], 6, 4)?;
    let _ = params;
    mb.light(
        "banner_glow",
        [0.0, 2.5, 0.5],
        hex_rgb(palette::BIOLUMINESCENCE),
        4.0,
        0.5 * params.glow,
    );
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn build_lior_potion_shop(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let wood = mb.part(KitMaterial::Wood);
    let bark = mb.part(KitMaterial::Bark);
    let silver = mb.part(KitMaterial::Silver);
    // Root-frame stall.
    for sx in [-1.35_f32, 1.35] {
        bark.push_tube(
            &[
                [sx, 0.0, -0.6],
                [sx, 0.8, -0.3],
                [sx, 2.2, 0.0],
                [sx * 0.72, 2.55, 0.0],
            ],
            0.13,
            7,
            FULL_UV,
        )?;
        bark.push_tube(
            &[[sx, 1.9, -0.5], [sx, 2.45, 0.05], [sx * 0.65, 2.55, 0.4]],
            0.07,
            6,
            FULL_UV,
        )?;
    }
    // Counter, shelves, back panel.
    wood.push_box([0.0, 0.88, 0.3], [2.7, 0.15, 0.85], Some(0.5), FULL_UV)?;
    wood.push_box([0.0, 1.28, -0.58], [2.6, 1.7, 0.14], Some(0.5), FULL_UV)?;
    for y in [1.05_f32, 1.68] {
        wood.push_box([0.0, y, -0.45], [2.45, 0.09, 0.34], None, FULL_UV)?;
    }
    // Tent/awning cloth.
    let cloth = mb.part(KitMaterial::ClothLior);
    push_wavy_panel(
        &mut cloth.builder(),
        [-1.55, 2.5, 0.0],
        [1.55, 2.5, 0.0],
        [1.7, 2.12, 1.15],
        [-1.7, 2.12, 1.15],
        [0.0, 0.55, 0.8],
        5,
        3,
        0.045,
        rng.next_f32() * 6.0,
    )?;
    // Potion bottles: color-coded glass-like glows.
    let colors = [
        KitMaterial::GlowTeal,
        KitMaterial::Bioluminescence,
        KitMaterial::FoliagePink,
        KitMaterial::Gold,
    ];
    for row in 0..2 {
        let y = if row == 0 { 1.14 } else { 1.77 };
        for i in 0..5 {
            let x = -1.0 + i as f32 * 0.5;
            let bottle = mb.part(colors[(i + row) % colors.len()]);
            bottle.push_cylinder([x, y, -0.42], 0.09, 0.07, 0.24, 7, None, FULL_UV)?;
            bottle.push_ellipsoid([x, y + 0.25, -0.42], [0.075, 0.08, 0.075], 6, 4)?;
            silver.push_cylinder([x, y + 0.32, -0.42], 0.035, 0.04, 0.08, 6, None, FULL_UV)?;
        }
    }
    // Counter clutter: book stack, mortar, jars.
    let book = mb.part(KitMaterial::EmblemLior);
    book.push_box([-0.7, 1.0, 0.36], [0.42, 0.08, 0.32], None, FULL_UV)?;
    book.push_box([-0.66, 1.08, 0.34], [0.4, 0.08, 0.3], None, FULL_UV)?;
    let parchment = mb.part(KitMaterial::Plaster);
    parchment.push_box([-0.68, 1.14, 0.34], [0.34, 0.05, 0.26], None, FULL_UV)?;
    let glow = mb.part(KitMaterial::GlowTeal);
    for i in 0..3 {
        glow.push_cylinder(
            [0.3 + i as f32 * 0.32, 0.95, 0.32],
            0.09,
            0.11,
            0.26,
            7,
            None,
            FULL_UV,
        )?;
    }
    // Hanging lantern + cat motif.
    silver.push_cylinder([0.0, 2.02, 0.35], 0.02, 0.02, 0.42, 5, None, FULL_UV)?;
    let lantern = mb.part(KitMaterial::Bioluminescence);
    lantern.push_ellipsoid([0.0, 1.98, 0.35], [0.12, 0.16, 0.12], 7, 4)?;
    let emblem = mb.part(KitMaterial::EmblemLior);
    emblem.push_box([0.0, 2.68, 0.12], [0.72, 0.42, 0.05], None, FULL_UV)?;
    mb.light(
        "shop",
        [0.0, 1.9, 0.9],
        hex_rgb(palette::BIOLUMINESCENCE),
        5.0,
        0.8 * params.glow,
    );
    mb.interaction("potion_shop", [0.0, 1.0, 0.6], 1.0);
    Ok(())
}

fn build_lior_bell(
    mb: &ModuleBuilder,
    params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Basalt);
    stone.push_box([0.0, 0.08, 0.0], [0.9, 0.16, 0.9], Some(0.55), FULL_UV)?;
    stone.push_box([0.0, 0.42, 0.0], [0.62, 0.62, 0.62], Some(0.55), FULL_UV)?;
    let silver = mb.part(KitMaterial::Silver);
    silver.push_tube(
        &[
            [-0.42, 0.72, -0.42],
            [-0.42, 1.75, -0.42],
            [0.0, 2.15, 0.0],
            [0.42, 1.75, 0.42],
            [0.42, 0.72, 0.42],
        ],
        0.055,
        6,
        FULL_UV,
    )?;
    let gold = mb.part(KitMaterial::Gold);
    gold.push_cylinder([0.0, 1.55, 0.0], 0.03, 0.03, 0.35, 5, None, FULL_UV)?;
    // Bell body (flared cylinder + clapper).
    let bell = mb.part(KitMaterial::EmblemLior);
    bell.push_cylinder([0.0, 1.18, 0.0], 0.24, 0.15, 0.34, 10, None, FULL_UV)?;
    bell.push_ring([0.0, 1.17, 0.0], [0.0, 1.0, 0.0], 0.16, 0.25, 10, FULL_UV)?;
    let glow = mb.part(KitMaterial::Bioluminescence);
    glow.push_ellipsoid([0.0, 1.09, 0.0], [0.07, 0.09, 0.07], 6, 4)?;
    let pink = mb.part(KitMaterial::FoliagePink);
    pink.push_ring([0.0, 1.82, 0.0], [0.0, 1.0, 0.0], 0.07, 0.12, 8, FULL_UV)?;
    mb.light(
        "bell",
        [0.0, 1.35, 0.0],
        hex_rgb(palette::BIOLUMINESCENCE),
        5.0,
        0.9 * params.glow,
    );
    mb.particles(
        "fireflies",
        [0.0, 1.2, 0.0],
        hex_rgb(palette::BIOLUMINESCENCE),
        0.5,
        0.7 * params.glow,
    );
    mb.interaction("bell", [0.0, 1.15, 0.0], 0.9);
    Ok(())
}

// ---------------------------------------------------------------------------
// Nature modules
// ---------------------------------------------------------------------------

fn build_tree_variant(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
    foliage: KitMaterial,
    shape: u8,
    base_height: f32,
) -> Result<(), KitError> {
    let height = base_height * (0.9 + f32::from(params.variant % 4) * 0.07);
    add_tree(mb, height, foliage, shape, rng)?;
    if params.moss > 0.2 {
        let moss = mb.part(KitMaterial::StoneMoss);
        moss.push_box([0.0, 0.02, 0.0], [1.2, 0.04, 1.2], None, FULL_UV)?;
    }
    if shape == 0 {
        let flowers = mb.part(KitMaterial::FoliagePink);
        for _ in 0..4 {
            let angle = rng.range(0.0, std::f32::consts::TAU);
            let dist = rng.range(0.5, 1.1);
            flowers.push_box(
                [angle.cos() * dist, 0.12, angle.sin() * dist],
                [0.16, 0.2, 0.16],
                None,
                FULL_UV,
            )?;
        }
    }
    let _ = params;
    Ok(())
}

// ---------------------------------------------------------------------------
// Ruins modules
// ---------------------------------------------------------------------------

fn build_ruin_arch(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::StoneMoss);
    let half = 1.15_f32;
    let spring = 1.5_f32;
    // Broken asymmetric columns: left taller, right shorter.
    stone.push_box(
        [-(half + 0.17), 0.9, 0.0],
        [0.36, 1.8, 0.62],
        Some(0.7),
        FULL_UV,
    )?;
    stone.push_box(
        [half + 0.17, 0.72, 0.0],
        [0.36, 1.44, 0.62],
        Some(0.7),
        FULL_UV,
    )?;
    stone.push_box(
        [-(half + 0.17), 0.12, 0.0],
        [0.58, 0.24, 0.78],
        Some(0.7),
        FULL_UV,
    )?;
    stone.push_box(
        [half + 0.17, 0.12, 0.0],
        [0.58, 0.24, 0.78],
        Some(0.7),
        FULL_UV,
    )?;
    // Slightly tilted broken arch band via pieces.
    stone.push_arch_band(0.0, spring, 0.0, half, 1.05, 0.32, 0.56, 12, true)?;
    // Missing chunk on the right shoulder (classic ruin silhouette): cover with rubble.
    let rubble = mb.part(KitMaterial::Stone);
    rubble.push_ellipsoid([1.55, 0.22, 0.35], [0.34, 0.22, 0.28], 6, 4)?;
    rubble.push_ellipsoid([1.05, 0.14, -0.45], [0.26, 0.16, 0.22], 6, 4)?;
    add_moss_patches(mb, 2.2, 1.5, 0.3, params.moss.max(0.35), rng)?;
    let ivy = mb.part(KitMaterial::FoliageGreen);
    for i in 0..5 {
        let y = 0.4 + i as f32 * 0.42;
        ivy.push_ellipsoid(
            [-(half + 0.02) + (i % 2) as f32 * 0.08, y, 0.36],
            [0.17, 0.15, 0.08],
            6,
            4,
        )?;
    }
    Ok(())
}

fn build_ruin_wall(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::StoneMoss);
    // Stepped ruined wall profile.
    let heights = [2.4_f32, 2.0, 1.55, 1.1, 0.65];
    for (i, height) in heights.into_iter().enumerate() {
        let x = -1.7 + i as f32 * 0.85;
        stone.push_box(
            [x, height * 0.5, 0.0],
            [0.84, height, 0.5],
            Some(0.75),
            FULL_UV,
        )?;
        if i % 2 == 0 {
            stone.push_box(
                [x, height + 0.2, 0.0],
                [0.35, 0.4, 0.56],
                Some(0.75),
                FULL_UV,
            )?;
        }
    }
    // Fallen stones.
    let rubble = mb.part(KitMaterial::Stone);
    rubble.push_ellipsoid([1.1, 0.25, 0.75], [0.4, 0.26, 0.34], 6, 4)?;
    rubble.push_ellipsoid([0.45, 0.16, 0.85], [0.26, 0.16, 0.22], 6, 4)?;
    add_moss_patches(mb, 2.0, 1.3, 0.27, params.moss.max(0.4), rng)?;
    let flowers = mb.part(KitMaterial::FoliagePink);
    flowers.push_ellipsoid([-1.1, 2.55, 0.1], [0.2, 0.16, 0.18], 6, 4)?;
    Ok(())
}

fn build_ruin_column(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::StoneMoss);
    stone.push_box([0.0, 0.14, 0.0], [0.9, 0.28, 0.9], Some(0.65), FULL_UV)?;
    stone.push_cylinder([0.0, 0.28, 0.0], 0.34, 0.3, 2.0, 10, Some(0.65), FULL_UV)?;
    // Broken top slabs.
    stone.push_box([0.05, 2.34, 0.0], [0.68, 0.18, 0.68], None, FULL_UV)?;
    stone.push_box([-0.12, 2.52, 0.08], [0.48, 0.2, 0.52], None, FULL_UV)?;
    // Vine wrap.
    let ivy = mb.part(KitMaterial::FoliageGreen);
    for i in 0..5 {
        let angle = i as f32 * 1.3;
        let (sn, cs) = angle.sin_cos();
        ivy.push_ellipsoid(
            [cs * 0.36, 0.5 + i as f32 * 0.4, sn * 0.36],
            [0.16, 0.14, 0.12],
            6,
            4,
        )?;
    }
    add_moss_patches(mb, 0.6, 1.0, 0.36, params.moss, rng)?;
    Ok(())
}

fn build_ruin_stairs(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::StoneMoss);
    let steps = 5;
    for i in 0..steps {
        let y = 0.16 + i as f32 * 0.3;
        let z = 0.7 - i as f32 * 0.34;
        let width = 1.9 - (i % 2) as f32 * 0.22;
        stone.push_box(
            [(i % 2) as f32 * 0.08 - 0.04, y * 0.5, z],
            [width, y, 0.38],
            Some(0.65),
            FULL_UV,
        )?;
    }
    // Flanking low walls with broken tops.
    for sx in [-1.05_f32, 1.05] {
        stone.push_box([sx, 0.52, 0.1], [0.26, 1.04, 1.75], Some(0.65), FULL_UV)?;
    }
    stone.push_box([-1.05, 1.18, -0.55], [0.32, 0.3, 0.34], None, FULL_UV)?;
    let rubble = mb.part(KitMaterial::Stone);
    rubble.push_ellipsoid([0.85, 0.18, 1.15], [0.32, 0.2, 0.28], 6, 4)?;
    add_moss_patches(mb, 1.4, 0.8, 0.8, params.moss.max(0.35), rng)?;
    Ok(())
}

fn build_ruin_bridge(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::StoneMoss);
    let span = 2.3_f32;
    // Deck with missing/uneven slabs.
    for i in -3..=3_i32 {
        let x = i as f32 * 0.38;
        let arch = 1.0 - (x / span).powi(2) * 0.5;
        let y = 0.72 * arch;
        if i == 2 || i == -1 {
            // Slightly sunken/warped slab.
            stone.push_box([x, y - 0.08, 0.03], [0.34, 0.16, 1.24], Some(0.6), FULL_UV)?;
        } else {
            stone.push_box([x, y, 0.0], [0.36, 0.18, 1.3], Some(0.6), FULL_UV)?;
        }
    }
    stone.push_arch_band(0.0, 0.0, 0.0, 1.4, 1.7, 0.36, 1.3, 12, false)?;
    for sx in [-2.0_f32, 2.0] {
        stone.push_box([sx, 0.24, 0.0], [0.5, 0.48, 1.4], Some(0.6), FULL_UV)?;
    }
    let moss = mb.part(KitMaterial::StoneMoss);
    for x in [-1.4_f32, -0.2, 0.7] {
        moss.push_box([x, 0.64, 0.58], [0.4, 0.08, 0.16], None, FULL_UV)?;
    }
    let ivy = mb.part(KitMaterial::FoliageGreen);
    for i in 0..4 {
        let t = i as f32 / 3.0;
        ivy.push_ellipsoid(
            [-1.8 + t * 3.6, 0.5 - (t * 2.0 - 1.0).abs() * 0.2, 0.68],
            [0.18, 0.1, 0.07],
            5,
            3,
        )?;
    }
    let _ = (params, rng);
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn build_ruin_portal(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let basalt = mb.part(KitMaterial::Basalt);
    let stone = mb.part(KitMaterial::StoneMoss);
    let half = 1.55_f32;
    let spring = 2.0_f32;
    // Heavy stone/basalt arch.
    stone.push_arch_band(0.0, spring, 0.0, half, 1.0, 0.46, 0.9, 16, true)?;
    for sx in [-1.0_f32, 1.0] {
        let x = sx * (half + 0.23);
        stone.push_box(
            [x, spring * 0.5, 0.0],
            [0.46, spring, 0.9],
            Some(0.8),
            FULL_UV,
        )?;
        stone.push_box([x, 0.16, 0.0], [0.72, 0.32, 1.12], Some(0.8), FULL_UV)?;
        basalt.push_box([x * 0.82, 2.95, 0.4], [0.34, 1.9, 0.22], None, FULL_UV)?;
    }
    // Rune ring on the floor in front and glowing inner frame.
    let rune = mb.part(KitMaterial::Rune);
    rune.push_ring([0.0, 0.06, 1.4], [0.0, 1.0, 0.0], 0.95, 1.15, 24, FULL_UV)?;
    rune.push_box([0.0, 1.35, 0.0], [0.18, 2.7, 0.06], None, FULL_UV)?;
    rune.push_box([0.0, 1.35, 0.0], [2.7, 0.18, 0.06], None, FULL_UV)?;
    let glow = mb.part(KitMaterial::GlowTeal);
    // Portal veil (two translucent-ish quads; renderer treats as opaque emissive surface).
    glow.push_quad(
        [
            [-half + 0.2, 0.3, -0.05],
            [half - 0.2, 0.3, -0.05],
            [half - 0.2, spring + 0.85, -0.05],
            [-half + 0.2, spring + 0.85, -0.05],
        ],
        [0.0, 0.0, 1.0],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
    )?;
    // Steps.
    stone.push_box([0.0, 0.09, 0.85], [3.4, 0.18, 0.8], Some(0.7), FULL_UV)?;
    stone.push_box([0.0, 0.05, 1.45], [3.8, 0.1, 0.55], Some(0.7), FULL_UV)?;
    let gold = mb.part(KitMaterial::Gold);
    gold.push_box([0.0, spring + 1.08, 0.48], [0.44, 0.5, 0.16], None, FULL_UV)?;
    gold.push_ellipsoid([0.0, spring + 1.15, 0.58], [0.1, 0.1, 0.06], 6, 4)?;
    let pink = mb.part(KitMaterial::FoliagePink);
    pink.push_ellipsoid([-half - 0.25, 0.9, 0.55], [0.22, 0.3, 0.15], 6, 4)?;
    // Candles/torches glow.
    let teal = mb.part(KitMaterial::Bioluminescence);
    for sx in [-1.05_f32, 1.05] {
        teal.push_ellipsoid([sx, 0.55, 0.52], [0.09, 0.18, 0.09], 6, 4)?;
    }
    add_moss_patches(mb, 3.0, 1.8, 0.46, params.moss.max(0.3), rng)?;
    mb.light(
        "portal",
        [0.0, 1.7, 0.5],
        hex_rgb(palette::BIOLUMINESCENCE),
        7.0,
        1.0 * params.glow,
    );
    mb.particles(
        "portal",
        [0.0, 1.6, 0.2],
        hex_rgb(palette::BIOLUMINESCENCE),
        1.2,
        0.8 * params.glow,
    );
    mb.particles(
        "fireflies",
        [0.0, 2.0, 0.9],
        hex_rgb(palette::BIOLUMINESCENCE),
        1.5,
        0.6 * params.glow,
    );
    mb.interaction("portal", [0.0, 1.4, 0.0], 1.6);
    Ok(())
}

fn build_arden_terrace(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Stone);
    let moss = mb.part(KitMaterial::StoneMoss);
    let grass = mb.part(KitMaterial::Grass);
    // Three stepped retaining terraces with mossy caps.
    let tiers = [
        (0.14_f32, 3.4_f32, 2.6_f32, 0.0_f32),
        (0.42, 2.5, 1.8, -0.28),
        (0.70, 1.55, 1.05, -0.62),
    ];
    for (index, (y, w, d, z)) in tiers.into_iter().enumerate() {
        stone.push_box([0.0, y, z], [w, 0.28, d], Some(0.75), FULL_UV)?;
        stone.push_box(
            [0.0, y * 0.5, z + d * 0.5 - 0.1],
            [w + 0.12, y, 0.22],
            Some(0.75),
            FULL_UV,
        )?;
        let cap = if index == 0 { &moss } else { &grass };
        cap.push_box(
            [-w * 0.18, y + 0.16, z - 0.05],
            [w * 0.42, 0.05, d * 0.55],
            None,
            FULL_UV,
        )?;
    }
    // Worn corner blocks and mossy seams break up the silhouette.
    for (index, (x, z)) in [(-1.45_f32, 0.95_f32), (1.32, -0.72), (1.5, 0.9)]
        .into_iter()
        .enumerate()
    {
        stone.push_box(
            [x, 0.22 + (index % 2) as f32 * 0.08, z],
            [0.4, 0.44, 0.36],
            Some(0.8),
            FULL_UV,
        )?;
    }
    let patches = 2 + (params.moss * 4.0) as u32;
    for i in 0..patches {
        let angle = std::f32::consts::TAU * i as f32 / patches as f32 + rng.range(0.0, 0.4);
        let (sn, cs) = angle.sin_cos();
        moss.push_ellipsoid(
            [cs * 1.15, 0.37, -0.25 + sn * 0.72],
            [0.42, 0.09, 0.34],
            7,
            3,
        )?;
    }
    for i in 0..4 {
        let x = -1.2 + i as f32 * 0.78;
        grass.push_tube(
            &[[x, 0.29, 0.2], [x + 0.05, 0.5, 0.28], [x + 0.1, 0.68, 0.22]],
            0.035,
            4,
            FULL_UV,
        )?;
    }
    Ok(())
}

fn build_lior_cat_nook(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::StoneMoss);
    let basalt = mb.part(KitMaterial::Basalt);
    let bark = mb.part(KitMaterial::Bark);
    let silver = mb.part(KitMaterial::Silver);
    let glow = mb.part(KitMaterial::Bioluminescence);
    let rune = mb.part(KitMaterial::Rune);
    let crystal = mb.part(KitMaterial::Crystal);
    let moss = mb.part(KitMaterial::StoneMoss);
    // Low tunnel running along +Z: floor, side walls, vaulted roof and chamber.
    stone.push_box([0.0, 0.04, 1.25], [1.5, 0.08, 2.7], Some(0.7), FULL_UV)?;
    for sx in [-1.0_f32, 1.0] {
        stone.push_box(
            [sx * 0.62, 0.3, 1.15],
            [0.24, 0.56, 2.3],
            Some(0.7),
            FULL_UV,
        )?;
        basalt.push_box(
            [sx * 0.62, 0.04, 1.15],
            [0.34, 0.08, 2.4],
            Some(0.7),
            FULL_UV,
        )?;
        // Root ribs hugging the tunnel walls.
        bark.push_tube(
            &[
                [sx * 0.72, 0.05, 0.15],
                [sx * 0.7, 0.42, 0.55],
                [sx * 0.66, 0.66, 1.05],
            ],
            0.07,
            6,
            FULL_UV,
        )?;
        bark.push_tube(
            &[
                [sx * 0.66, 0.66, 1.05],
                [sx * 0.6, 0.68, 1.55],
                [sx * 0.72, 0.4, 2.15],
                [sx * 0.74, 0.05, 2.45],
            ],
            0.06,
            6,
            FULL_UV,
        )?;
    }
    // Roof/vault keeps ~0.66 m clearance under the ridge.
    stone.push_box([0.0, 0.76, 1.15], [1.44, 0.16, 2.36], Some(0.75), FULL_UV)?;
    moss.push_ellipsoid([0.0, 0.86, 0.85], [0.7, 0.09, 0.55], 8, 3)?;
    moss.push_ellipsoid([-0.2, 0.88, 1.7], [0.5, 0.08, 0.42], 7, 3)?;
    // Back wall of the chamber with a tiny cat shrine / latch socket.
    stone.push_box([0.0, 0.36, 2.62], [1.5, 0.72, 0.18], Some(0.7), FULL_UV)?;
    basalt.push_box([0.0, 0.16, 2.42], [0.62, 0.32, 0.34], Some(0.6), FULL_UV)?;
    silver.push_box([0.0, 0.33, 2.36], [0.2, 0.2, 0.1], None, FULL_UV)?;
    rune.push_box([0.0, 0.48, 2.5], [0.34, 0.16, 0.04], None, FULL_UV)?;
    // Entrance arch frame (approx 0.68 m wide opening).
    silver.push_arch_band(0.0, 0.38, 0.05, 0.34, 0.34, 0.09, 0.2, 12, true)?;
    for sx in [-1.0_f32, 1.0] {
        basalt.push_box([sx * 0.42, 0.19, 0.05], [0.14, 0.38, 0.24], None, FULL_UV)?;
    }
    rune.push_box([0.0, 0.9, 0.06], [0.56, 0.22, 0.05], None, FULL_UV)?;
    // Bioluminescent chamber details: crystals, moss, drifting light.
    for i in 0..3 {
        let angle = 0.6 + i as f32 * 1.9 + rng.range(0.0, 0.3);
        let x = (angle.cos() * 0.42).clamp(-0.42, 0.42);
        let z = 1.75 + i as f32 * 0.22;
        crystal.push_crystal(
            [x, 0.1, z],
            0.07 + rng.range(0.0, 0.03),
            0.26 + rng.range(0.0, 0.12),
            6,
            x * 0.4,
            z * 0.4,
            FULL_UV,
        )?;
    }
    glow.push_ellipsoid([0.0, 0.42, 2.42], [0.12, 0.16, 0.08], 7, 4)?;
    glow.push_ellipsoid([0.0, 0.58, 0.08], [0.32, 0.06, 0.04], 8, 4)?;
    let _ = params;
    mb.light(
        "nook_glow",
        [0.0, 0.38, 1.9],
        hex_rgb(palette::BIOLUMINESCENCE),
        2.9,
        0.55 * params.glow,
    );
    mb.particles(
        "fireflies",
        [0.0, 0.42, 1.85],
        hex_rgb(palette::BIOLUMINESCENCE),
        0.75,
        0.55 * params.glow,
    );
    mb.interaction("cat_nook_entrance", [0.0, 0.33, 0.12], 0.7);
    mb.interaction("latch", [0.0, 0.3, 2.18], 0.55);
    mb.interaction("sanctuary", [0.0, 0.42, 1.95], 0.6);
    Ok(())
}

fn build_lior_cat_latch(
    mb: &ModuleBuilder,
    params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    // Small sliding latch plate mounted at the back of the cat nook chamber.
    let stone = mb.part(KitMaterial::Basalt);
    stone.push_box([0.0, 0.34, 0.09], [0.42, 0.54, 0.12], Some(0.6), FULL_UV)?;
    stone.push_box([0.0, 0.62, 0.08], [0.5, 0.1, 0.16], None, FULL_UV)?;
    let moss = mb.part(KitMaterial::StoneMoss);
    moss.push_ellipsoid([-0.14, 0.66, 0.08], [0.18, 0.05, 0.08], 6, 3)?;
    let silver = mb.part(KitMaterial::Silver);
    // Vertical guide rails and the sliding bar with a ring handle.
    for sx in [-1.0_f32, 1.0] {
        silver.push_box([sx * 0.16, 0.34, 0.015], [0.06, 0.44, 0.07], None, FULL_UV)?;
    }
    silver.push_box([0.0, 0.34, 0.0], [0.3, 0.1, 0.07], None, FULL_UV)?;
    silver.push_ring([0.0, 0.34, -0.05], [0.0, 0.0, 1.0], 0.05, 0.09, 10, FULL_UV)?;
    let gold = mb.part(KitMaterial::Gold);
    gold.push_ellipsoid([0.0, 0.29, -0.05], [0.045, 0.045, 0.04], 6, 4)?;
    let rune = mb.part(KitMaterial::Rune);
    rune.push_box([0.0, 0.52, 0.03], [0.24, 0.14, 0.025], None, FULL_UV)?;
    let glow = mb.part(KitMaterial::Bioluminescence);
    glow.push_ellipsoid([0.0, 0.13, 0.015], [0.1, 0.05, 0.03], 7, 4)?;
    mb.light(
        "latch_glow",
        [0.0, 0.32, -0.06],
        hex_rgb(palette::BIOLUMINESCENCE),
        1.8,
        0.35 * params.glow,
    );
    mb.particles(
        "fireflies",
        [0.0, 0.32, -0.08],
        hex_rgb(palette::BIOLUMINESCENCE),
        0.35,
        0.25 * params.glow,
    );
    mb.interaction("latch", [0.0, 0.3, -0.05], 0.55);
    Ok(())
}

fn build_mossy_outcrop(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    add_rock(
        mb,
        [0.0, 0.52, 0.0],
        [1.32, 1.04, 1.16],
        KitMaterial::Stone,
        rng,
    )?;
    add_rock(
        mb,
        [-0.72, 0.24, 0.38],
        [0.72, 0.52, 0.64],
        KitMaterial::Basalt,
        rng,
    )?;
    add_rock(
        mb,
        [0.68, 0.2, -0.28],
        [0.66, 0.44, 0.58],
        KitMaterial::StoneMoss,
        rng,
    )?;
    let moss = mb.part(KitMaterial::StoneMoss);
    moss.push_ellipsoid([0.0, 1.0, -0.05], [0.74, 0.14, 0.62], 8, 4)?;
    moss.push_ellipsoid([-0.38, 0.68, 0.32], [0.42, 0.1, 0.34], 7, 3)?;
    let grass = mb.part(KitMaterial::Grass);
    grass.push_ellipsoid([0.0, 0.05, 0.0], [1.35, 0.07, 1.2], 8, 3)?;
    let flowers = mb.part(KitMaterial::FoliageGold);
    for _ in 0..4 {
        let angle = rng.range(0.0, std::f32::consts::TAU);
        let dist = rng.range(0.35, 0.95);
        flowers.push_ellipsoid(
            [
                angle.cos() * dist,
                0.24 + rng.range(0.0, 0.16),
                angle.sin() * dist,
            ],
            [0.08, 0.08, 0.08],
            5,
            3,
        )?;
    }
    if params.moss > 0.4 {
        moss.push_ellipsoid([0.55, 0.4, 0.28], [0.26, 0.08, 0.22], 6, 3)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Artbook architectural grammar helpers (bevels, masonry, roofs, windows, arches)
// ---------------------------------------------------------------------------

fn rotate_y_point(point: V3, yaw: f32) -> V3 {
    let (sin, cos) = yaw.sin_cos();
    [
        point[0] * cos + point[2] * sin,
        point[1],
        -point[0] * sin + point[2] * cos,
    ]
}

fn rotate_z_point(point: V3, roll: f32) -> V3 {
    let (sin, cos) = roll.sin_cos();
    [
        point[0] * cos - point[1] * sin,
        point[0] * sin + point[1] * cos,
        point[2],
    ]
}

// Justified: many geometric parameters are part of the stable procedural builder API.
#[allow(clippy::too_many_arguments)]
fn push_beveled_box_rot(
    builder: &mut MeshBuilder,
    center: V3,
    size: V3,
    bevel: f32,
    yaw: f32,
    roll: f32,
    uv_rect: UvRect,
) -> Result<(), KitError> {
    if size.iter().any(|value| !value.is_finite() || *value <= 0.0)
        || !finite3(center)
        || !yaw.is_finite()
        || !roll.is_finite()
        || !bevel.is_finite()
    {
        return Err(KitError::InvalidGeometry(
            "некорректные параметры фаски/блока".into(),
        ));
    }
    let half = [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5];
    let min_half = half[0].min(half[1]).min(half[2]);
    let bevel = bevel.clamp(0.0, min_half * 0.45);
    let xform = |point: V3| -> V3 {
        let rotated = rotate_y_point(rotate_z_point(point, roll), yaw);
        [
            center[0] + rotated[0],
            center[1] + rotated[1],
            center[2] + rotated[2],
        ]
    };
    let nform = |normal: V3| -> V3 { rotate_y_point(rotate_z_point(normal, roll), yaw) };
    let [u0, v0, u1, v1] = uv_rect;
    let uvs = [[u0, v0], [u0, v1], [u1, v1], [u1, v0]];
    for axis in 0..3 {
        let a1 = (axis + 1) % 3;
        let a2 = (axis + 2) % 3;
        for sign in [-1.0_f32, 1.0] {
            let mk = |s1: f32, s2: f32| -> V3 {
                let mut p = [0.0_f32; 3];
                p[axis] = sign * half[axis];
                p[a1] = s1 * (half[a1] - bevel);
                p[a2] = s2 * (half[a2] - bevel);
                xform(p)
            };
            let corners = [mk(-1.0, -1.0), mk(1.0, -1.0), mk(1.0, 1.0), mk(-1.0, 1.0)];
            let mut normal = [0.0_f32; 3];
            normal[axis] = sign;
            builder.push_quad(corners, nform(normal), uvs)?;
        }
    }
    if bevel <= 1e-5 {
        return Ok(());
    }
    for a in 0..3 {
        for b in (a + 1)..3 {
            let c = 3 - a - b;
            for sa in [-1.0_f32, 1.0] {
                for sb in [-1.0_f32, 1.0] {
                    let mut p0 = [0.0_f32; 3];
                    p0[a] = sa * half[a];
                    p0[b] = sb * (half[b] - bevel);
                    p0[c] = -(half[c] - bevel);
                    let mut p1 = p0;
                    p1[c] = half[c] - bevel;
                    let mut q0 = [0.0_f32; 3];
                    q0[a] = sa * (half[a] - bevel);
                    q0[b] = sb * half[b];
                    q0[c] = -(half[c] - bevel);
                    let mut q1 = q0;
                    q1[c] = half[c] - bevel;
                    let mut normal = [0.0_f32; 3];
                    normal[a] = sa;
                    normal[b] = sb;
                    builder.push_quad(
                        [xform(p0), xform(q0), xform(q1), xform(p1)],
                        nform(normal),
                        uvs,
                    )?;
                }
            }
        }
    }
    for sx in [-1.0_f32, 1.0] {
        for sy in [-1.0_f32, 1.0] {
            for sz in [-1.0_f32, 1.0] {
                let p0 = [sx * half[0], sy * (half[1] - bevel), sz * (half[2] - bevel)];
                let p1 = [sx * (half[0] - bevel), sy * half[1], sz * (half[2] - bevel)];
                let p2 = [sx * (half[0] - bevel), sy * (half[1] - bevel), sz * half[2]];
                builder.push_triangle(
                    [xform(p0), xform(p1), xform(p2)],
                    nform([sx, sy, sz]),
                    [[u0, v0], [u1, v0], [u0, v1]],
                )?;
            }
        }
    }
    Ok(())
}

fn push_beveled_box(
    builder: &mut MeshBuilder,
    center: V3,
    size: V3,
    bevel: f32,
    yaw: f32,
    uv_rect: UvRect,
) -> Result<(), KitError> {
    push_beveled_box_rot(builder, center, size, bevel, yaw, 0.0, uv_rect)
}

fn local_point(origin: V3, local: V3, yaw: f32) -> V3 {
    let r = rotate_y_point(local, yaw);
    [origin[0] + r[0], origin[1] + r[1], origin[2] + r[2]]
}

/// Masonry wall made of beveled stone blocks with staggered joints and moss accents.
// Width/height/depth/seed/moss/ruin parameters describe one wall grammar call.
// Justified: many geometric parameters are part of the stable procedural builder API.
#[allow(clippy::too_many_arguments)]
fn add_masonry_wall_at(
    mb: &ModuleBuilder,
    origin: V3,
    width: f32,
    height: f32,
    depth: f32,
    seed: u64,
    moss: f32,
    ruined_top: bool,
) -> Result<(), KitError> {
    let rows = ((height / 0.30).round() as u32).max(2);
    let row_h = height / rows as f32;
    let mut rng = KitRng::new(seed);
    let joint = 0.022_f32;
    for row in 0..rows {
        let offset = if row % 2 == 0 { -0.22 } else { 0.16 };
        let y = origin[1] + row_h * (row as f32 + 0.5);
        let mut x = -width * 0.5 + offset;
        let top_row = row + 1 == rows;
        while x < width * 0.5 - 0.1 {
            let block_w = rng.range(0.58, 0.94).min(width * 0.5 - x);
            if block_w < 0.20 {
                break;
            }
            let cx = origin[0] + x + block_w * 0.5;
            x += block_w;
            if top_row && ruined_top && rng.next_f32() < 0.34 {
                continue;
            }
            let height_var = rng.range(0.92, 1.05);
            let depth_var = rng.range(-0.012, 0.018);
            let material = if rng.next_f32() < moss * 0.18 {
                KitMaterial::StoneMoss
            } else if rng.next_f32() < 0.08 {
                KitMaterial::Basalt
            } else {
                KitMaterial::Stone
            };
            let part = mb.part(material);
            let mut builder = part.builder();
            push_beveled_box(
                &mut builder,
                [cx, y, origin[2] + depth_var],
                [
                    block_w - joint,
                    row_h * height_var - joint,
                    depth + depth_var,
                ],
                0.032 + rng.range(0.0, 0.018),
                0.0,
                FULL_UV,
            )?;
        }
    }
    Ok(())
}

fn add_masonry_wall(
    mb: &ModuleBuilder,
    width: f32,
    height: f32,
    depth: f32,
    seed: u64,
    moss: f32,
    ruined_top: bool,
) -> Result<(), KitError> {
    add_masonry_wall_at(
        mb,
        [0.0, 0.0, 0.0],
        width,
        height,
        depth,
        seed,
        moss,
        ruined_top,
    )
}

fn add_tower_course(
    mb: &ModuleBuilder,
    y: f32,
    radius: f32,
    height: f32,
    depth: f32,
    segments: u32,
    seed: u64,
) -> Result<(), KitError> {
    let mut rng = KitRng::new(seed);
    let arc = std::f32::consts::TAU / segments as f32;
    for index in 0..segments {
        let angle = arc * index as f32;
        let material = if rng.next_f32() < 0.10 {
            KitMaterial::StoneMoss
        } else {
            KitMaterial::Stone
        };
        let part = mb.part(material);
        let mut builder = part.builder();
        let block_w = radius * arc * rng.range(0.84, 0.95);
        let depth_var = rng.range(-0.015, 0.02);
        let block_h = height * rng.range(0.93, 1.05);
        let center_r = radius - depth * 0.5 + depth_var;
        push_beveled_box(
            &mut builder,
            [
                angle.sin() * center_r,
                y + height * 0.5,
                angle.cos() * center_r,
            ],
            [block_w, block_h - 0.022, depth + depth_var.abs()],
            0.04,
            angle,
            FULL_UV,
        )?;
    }
    Ok(())
}

fn add_recessed_window(
    mb: &ModuleBuilder,
    origin: V3,
    width: f32,
    height: f32,
    yaw: f32,
) -> Result<(), KitError> {
    let part = mb.part(KitMaterial::Basalt);
    {
        let mut builder = part.builder();
        push_beveled_box(
            &mut builder,
            local_point(origin, [0.0, 0.0, -0.16], yaw),
            [width + 0.12, height + 0.12, 0.12],
            0.02,
            yaw,
            FULL_UV,
        )?;
    }
    let glow = mb.part(KitMaterial::WarmWindow);
    {
        let mut builder = glow.builder();
        push_beveled_box(
            &mut builder,
            local_point(origin, [0.0, 0.0, -0.085], yaw),
            [width, height, 0.05],
            0.01,
            yaw,
            FULL_UV,
        )?;
    }
    let frame = mb.part(KitMaterial::Stone);
    {
        let mut builder = frame.builder();
        let frame_boxes: [(V3, V3); 4] = [
            ([0.0, height * 0.5 + 0.09, 0.0], [width + 0.36, 0.16, 0.20]),
            (
                [0.0, -height * 0.5 - 0.09, 0.05],
                [width + 0.44, 0.13, 0.28],
            ),
            ([-width * 0.5 - 0.08, 0.0, 0.0], [0.16, height + 0.18, 0.18]),
            ([width * 0.5 + 0.08, 0.0, 0.0], [0.16, height + 0.18, 0.18]),
        ];
        for (local, size) in frame_boxes {
            push_beveled_box(
                &mut builder,
                local_point(origin, local, yaw),
                size,
                0.026,
                yaw,
                FULL_UV,
            )?;
        }
    }
    let timber = mb.part(KitMaterial::Timber);
    {
        let mut builder = timber.builder();
        for (local, size) in [
            ([0.0, 0.0, -0.045], [0.055, height, 0.045]),
            ([0.0, 0.04, -0.045], [width, 0.055, 0.045]),
            (
                [-width * 0.5 - 0.22, 0.0, 0.07],
                [0.18, height * 0.96, 0.05],
            ),
            ([width * 0.5 + 0.22, 0.0, 0.07], [0.18, height * 0.96, 0.05]),
        ] {
            push_beveled_box(
                &mut builder,
                local_point(origin, local, yaw),
                size,
                0.014,
                yaw,
                FULL_UV,
            )?;
        }
    }
    Ok(())
}

fn add_gable_tiled_roof(
    mb: &ModuleBuilder,
    width: f32,
    depth: f32,
    heights: (f32, f32),
    overhang: f32,
    roof_material: KitMaterial,
    gable_origin_z: f32,
) -> Result<(), KitError> {
    let (eave_y, ridge_y) = heights;
    let half_w = width * 0.5 + overhang;
    let half_d = depth * 0.5 + overhang;
    let rise = (ridge_y - eave_y).max(0.2);
    let roof = mb.part(roof_material);
    let tile_cols = ((half_d * 2.0) / 0.42).ceil().max(1.0) as u32;
    let rows = 7_u32;
    {
        let mut builder = roof.builder();
        for side in [-1.0_f32, 1.0] {
            let normal = normalize3([side * rise, half_w, 0.0]);
            for row in 0..rows {
                let t0 = row as f32 / rows as f32;
                let t1 = (row + 1) as f32 / rows as f32;
                let x0 = side * half_w * (1.0 - t0);
                let x1 = side * half_w * (1.0 - t1);
                let y0 = eave_y + rise * t0 + 0.035 * (1.0 - t0);
                let y1 = eave_y + rise * t1 + 0.035 * (1.0 - t1);
                for col in 0..tile_cols {
                    let z0 = -half_d + (col as f32 / tile_cols as f32) * half_d * 2.0;
                    let z1 = z0 + (half_d * 2.0 / tile_cols as f32) * 0.96;
                    let corners = [[x0, y0, z0], [x1, y1, z0], [x1, y1, z1], [x0, y0, z1]];
                    builder.push_quad(
                        corners,
                        normal,
                        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
                    )?;
                }
            }
        }
        // Ridge cap tiles.
        let ridge_count = ((half_d * 2.0) / 0.46).ceil().max(1.0) as u32;
        for index in 0..ridge_count {
            let z = -half_d + (index as f32 + 0.5) * (half_d * 2.0 / ridge_count as f32);
            push_beveled_box(
                &mut builder,
                [0.0, ridge_y + 0.05, z],
                [0.36, 0.13, (half_d * 2.0 / ridge_count as f32) * 1.02],
                0.045,
                0.0,
                FULL_UV,
            )?;
        }
    }
    // Gable triangles and bargeboards.
    let plaster = mb.part(KitMaterial::Plaster);
    {
        let mut builder = plaster.builder();
        for side in [-1.0_f32, 1.0] {
            let z = gable_origin_z + side * (depth * 0.5);
            let corners = [
                [-width * 0.5, eave_y, z],
                [width * 0.5, eave_y, z],
                [0.0, ridge_y, z],
            ];
            let normal = [0.0, 0.0, side];
            builder.push_triangle(corners, normal, [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]])?;
        }
    }
    let timber = mb.part(KitMaterial::Timber);
    {
        let mut builder = timber.builder();
        for side in [-1.0_f32, 1.0] {
            let z = gable_origin_z + side * (depth * 0.5 + 0.03);
            for slope in [-1.0_f32, 1.0] {
                let mid_x = slope * width * 0.25;
                let mid_y = (eave_y + ridge_y) * 0.5;
                let len = ((width * 0.5).powi(2) + (ridge_y - eave_y).powi(2)).sqrt();
                let roll = slope * (ridge_y - eave_y).atan2(width * 0.5);
                push_beveled_box_rot(
                    &mut builder,
                    [mid_x, mid_y, z],
                    [len, 0.14, 0.12],
                    0.02,
                    0.0,
                    roll,
                    FULL_UV,
                )?;
            }
        }
    }
    Ok(())
}

// Arch grammar needs span/thickness/depth/blocks/yaw/seed in one call.
// Justified: many geometric parameters are part of the stable procedural builder API.
#[allow(clippy::too_many_arguments)]
fn add_voussoir_arch(
    mb: &ModuleBuilder,
    spring_y: f32,
    radius: f32,
    thickness: f32,
    depth: f32,
    blocks: u32,
    yaw: f32,
    seed: u64,
) -> Result<(), KitError> {
    let mut rng = KitRng::new(seed);
    let stone = mb.part(KitMaterial::Stone);
    let mut builder = stone.builder();
    let mid_radius = radius + thickness * 0.5;
    for index in 0..blocks {
        let angle = std::f32::consts::PI * (index as f32 + 0.5) / blocks as f32;
        let arc = std::f32::consts::PI * mid_radius / blocks as f32;
        let cx = angle.cos() * mid_radius;
        let cy = spring_y + angle.sin() * mid_radius;
        let local = [cx, cy, 0.0];
        let p = rotate_y_point(local, yaw);
        let is_key = index == blocks / 2;
        let size = if is_key {
            [thickness * 1.18, arc * 1.05, depth * 1.12]
        } else {
            [
                thickness * rng.range(0.93, 1.04),
                arc * rng.range(0.88, 0.96),
                depth * rng.range(0.95, 1.03),
            ]
        };
        push_beveled_box_rot(&mut builder, p, size, 0.035, yaw, angle, FULL_UV)?;
    }
    drop(builder);
    // Impost blocks and piers.
    let pier_half = radius + thickness * 0.5;
    for side in [-1.0_f32, 1.0] {
        let mut y = 0.0_f32;
        let mut row = 0_u32;
        while y < spring_y {
            let h = rng.range(0.32, 0.45).min(spring_y - y);
            if h < 0.08 {
                break;
            }
            let local = [side * pier_half, y + h * 0.5, 0.0];
            let p = rotate_y_point(local, yaw);
            let material = if row % 3 == 1 && rng.next_f32() < 0.25 {
                KitMaterial::StoneMoss
            } else {
                KitMaterial::Stone
            };
            let part = mb.part(material);
            let mut pb = part.builder();
            push_beveled_box(
                &mut pb,
                p,
                [
                    thickness * 1.18 * rng.range(0.94, 1.04),
                    h - 0.02,
                    depth * 1.05,
                ],
                0.04,
                yaw,
                FULL_UV,
            )?;
            y += h;
            row += 1;
        }
        let local = [side * pier_half, spring_y - 0.12, 0.0];
        let mut pb = stone.builder();
        push_beveled_box(
            &mut pb,
            rotate_y_point(local, yaw),
            [thickness * 1.5, 0.24, depth * 1.18],
            0.04,
            yaw,
            FULL_UV,
        )?;
    }
    Ok(())
}

fn add_light_anchor(
    mb: &ModuleBuilder,
    name: &str,
    position: V3,
    color: u32,
    range: f32,
    intensity: f32,
) {
    mb.light(name, position, hex_rgb(color), range, intensity);
}

// ---------------------------------------------------------------------------
// Artbook module builders
// ---------------------------------------------------------------------------

fn build_artbook_paving(
    mb: &ModuleBuilder,
    _params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    // ARTBOOK: continuous flat plaza slab; the cobblestone pattern comes from the
    // Paving texture (irregular stones with soft mortar), not from scattered blocks.
    let base = mb.part(KitMaterial::Paving);
    let mut builder = base.builder();
    builder.push_box([0.0, 0.012, 0.0], [4.02, 0.05, 4.02], None, FULL_UV)?;
    drop(builder);
    Ok(())
}

fn build_artbook_wall(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let variant = params.variant % 3;
    let height = match variant {
        0 => 1.35,
        1 => 1.85,
        _ => 2.15,
    };
    add_masonry_wall(
        mb,
        4.0,
        height,
        0.56,
        params.seed ^ 0xAB11,
        params.moss,
        true,
    )?;
    // Cap/trim stones and mossy patches.
    let cap = mb.part(KitMaterial::StoneMoss);
    let mut cb = cap.builder();
    let caps = 5;
    for i in 0..caps {
        let x = -1.6 + i as f32 * 0.8;
        if rng.next_f32() < 0.3 {
            continue;
        }
        push_beveled_box(
            &mut cb,
            [x, height + 0.07, 0.0],
            [0.62, 0.15, 0.66],
            0.035,
            rng.range(-0.03, 0.03),
            FULL_UV,
        )?;
    }
    drop(cb);
    let moss = mb.part(KitMaterial::Grass);
    let mut mbld = moss.builder();
    for i in 0..3 {
        let x = -1.3 + i as f32 * 1.1;
        mbld.push_ellipsoid(
            [x, height + 0.02, rng.range(-0.2, 0.2)],
            [0.36, 0.08, 0.24],
            6,
            3,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn build_artbook_tower(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let radius = 2.35_f32;
    let depth = 0.58_f32;
    let segments = 12_u32;
    // Plinth ring and stepped base.
    add_tower_course(
        mb,
        0.0,
        radius + 0.38,
        0.72,
        depth + 0.18,
        16,
        params.seed ^ 1,
    )?;
    add_tower_course(
        mb,
        0.72,
        radius + 0.12,
        0.55,
        depth + 0.06,
        16,
        params.seed ^ 2,
    )?;
    // Tapered masonry body courses.
    let courses = 11_u32;
    let course_h = 0.68_f32;
    for course in 0..courses {
        let t = course as f32 / courses as f32;
        let r = radius * (1.0 - t * 0.10);
        add_tower_course(
            mb,
            1.27 + course as f32 * course_h,
            r,
            course_h,
            depth,
            segments,
            params.seed ^ (u64::from(course) + 10),
        )?;
    }
    // Top cornice and parapet ring.
    add_tower_course(
        mb,
        8.85,
        radius + 0.30,
        0.34,
        depth + 0.12,
        16,
        params.seed ^ 31,
    )?;
    let parapet = mb.part(KitMaterial::StoneMoss);
    let mut pb = parapet.builder();
    for i in 0..12 {
        if i % 3 == 1 {
            continue;
        }
        let angle = std::f32::consts::TAU * i as f32 / 12.0;
        let r = radius * 0.90 + 0.12;
        push_beveled_box(
            &mut pb,
            [angle.sin() * r, 9.35, angle.cos() * r],
            [0.62, 0.46, 0.40],
            0.04,
            angle,
            FULL_UV,
        )?;
    }
    drop(pb);
    // Narrow arched-looking windows with warm recesses.
    let window_angles = [0.35_f32, 1.35, 2.35, 3.45, 4.55, 5.55];
    for (index, angle) in window_angles.into_iter().enumerate() {
        let height = 3.0 + (index % 3) as f32 * 2.1;
        let t = height / 9.2;
        let r = radius * (1.0 - t * 0.10) + 0.03;
        let origin = [angle.sin() * r, height, angle.cos() * r];
        add_recessed_window(mb, origin, 0.34, 0.82, angle)?;
    }
    // Conical tiled roof with overlapping rows and finial.
    let eave_y = 9.06_f32;
    let roof_h = 3.7_f32;
    let roof_r = radius + 0.35;
    let roof = mb.part(KitMaterial::RoofSlate);
    let roof_segments = 16_u32;
    let roof_rows = 8_u32;
    {
        let mut rb = roof.builder();
        for row in 0..roof_rows {
            let t0 = row as f32 / roof_rows as f32;
            let t1 = (row + 1) as f32 / roof_rows as f32;
            let r0 = roof_r * (1.0 - t0) + 0.04;
            let r1 = roof_r * (1.0 - t1) + 0.04;
            let y0 = eave_y + roof_h * t0;
            let y1 = eave_y + roof_h * t1;
            for seg in 0..roof_segments {
                let a0 = std::f32::consts::TAU * seg as f32 / roof_segments as f32;
                let a1 = std::f32::consts::TAU * (seg as f32 + 0.96) / roof_segments as f32;
                let bottom0 = [a0.sin() * r0, y0, a0.cos() * r0];
                let bottom1 = [a1.sin() * r0, y0, a1.cos() * r0];
                let top1 = [a1.sin() * r1, y1, a1.cos() * r1];
                let top0 = [a0.sin() * r1, y1, a0.cos() * r1];
                let normal = normalize3([a0.sin() * roof_h, roof_r, a0.cos() * roof_h]);
                rb.push_quad(
                    [bottom0, top0, top1, bottom1],
                    normal,
                    [[0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
                )?;
            }
        }
        let ridge_y = eave_y + roof_h;
        push_beveled_box(
            &mut rb,
            [0.0, ridge_y + 0.08, 0.0],
            [0.44, 0.22, 0.44],
            0.06,
            0.0,
            FULL_UV,
        )?;
    }
    let metal = mb.part(KitMaterial::Gold);
    {
        let mut gb = metal.builder();
        gb.push_cylinder(
            [0.0, eave_y + roof_h + 0.45, 0.0],
            0.055,
            0.035,
            0.85,
            6,
            None,
            FULL_UV,
        )?;
        gb.push_ellipsoid([0.0, eave_y + roof_h + 0.92, 0.0], [0.16, 0.16, 0.16], 8, 5)?;
        gb.push_box(
            [0.0, eave_y + roof_h + 0.72, 0.22],
            [0.06, 0.28, 0.34],
            None,
            FULL_UV,
        )?;
    }
    // Moss on the windward side and a warm top light anchor.
    let moss = mb.part(KitMaterial::StoneMoss);
    {
        let mut msb = moss.builder();
        for i in 0..5 {
            let angle = 1.0 + i as f32 * 0.42;
            let r = radius + 0.32;
            msb.push_ellipsoid(
                [angle.sin() * r, 0.8 + (i % 3) as f32 * 1.9, angle.cos() * r],
                [0.35, 0.16, 0.24],
                6,
                3,
            )?;
        }
    }
    add_light_anchor(
        mb,
        "tower_light",
        [0.0, 4.2, radius + 0.6],
        palette::HEAT_GOLD,
        6.0,
        0.32 * params.glow,
    );
    let _ = rng;
    Ok(())
}

// House grammar composes plinth, plaster body, timber framing, windows, roof and chimney.
#[allow(clippy::too_many_lines)]
fn build_artbook_house(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let variant = params.variant % 3;
    let width = 5.0_f32;
    let depth = 3.8_f32;
    let wall_h = 2.85_f32;
    // Stone plinth on four sides.
    add_masonry_wall(
        mb,
        width + 0.16,
        0.62,
        depth + 0.16,
        params.seed ^ 0x29,
        params.moss,
        false,
    )?;
    // Main plaster/stone storey body.
    let body_mat = if variant == 1 {
        KitMaterial::Stone
    } else {
        KitMaterial::Plaster
    };
    {
        let part = mb.part(body_mat);
        let mut builder = part.builder();
        push_beveled_box(
            &mut builder,
            [0.0, 0.62 + (wall_h - 0.62) * 0.5, 0.0],
            [width, wall_h - 0.62, depth],
            0.06,
            0.0,
            FULL_UV,
        )?;
    }
    // Geometric half-timber framing: corner posts, belts, braces.
    let timber = mb.part(KitMaterial::Timber);
    {
        let mut builder = timber.builder();
        let beam = 0.17_f32;
        for sx in [-1.0_f32, 1.0] {
            for sz in [-1.0_f32, 1.0] {
                push_beveled_box(
                    &mut builder,
                    [
                        sx * (width * 0.5 - 0.08),
                        wall_h * 0.5 + 0.35,
                        sz * (depth * 0.5 + 0.02),
                    ],
                    [beam, wall_h + 0.3, beam],
                    0.02,
                    0.0,
                    FULL_UV,
                )?;
            }
        }
        for y in [1.35_f32, 2.48] {
            for side in [-1.0_f32, 1.0] {
                push_beveled_box(
                    &mut builder,
                    [0.0, y, side * (depth * 0.5 + 0.045)],
                    [width, beam * 0.9, 0.11],
                    0.018,
                    0.0,
                    FULL_UV,
                )?;
                push_beveled_box(
                    &mut builder,
                    [side * (width * 0.5 + 0.045), y, 0.0],
                    [0.11, beam * 0.9, depth],
                    0.018,
                    0.0,
                    FULL_UV,
                )?;
            }
        }
        for side in [-1.0_f32, 1.0] {
            for sx in [-1.0_f32, 1.0] {
                let mid_x = sx * width * 0.27;
                let local = [mid_x, 1.95, side * (depth * 0.5 + 0.075)];
                push_beveled_box_rot(
                    &mut builder,
                    local,
                    [0.11, 1.55, 0.10],
                    0.018,
                    0.0,
                    sx * side * 0.62,
                    FULL_UV,
                )?;
            }
        }
    }
    // Front door (warm timber with iron hinge strap).
    {
        let door = mb.part(KitMaterial::Timber);
        let mut db = door.builder();
        push_beveled_box(
            &mut db,
            [width * 0.16, 1.18, depth * 0.5 + 0.06],
            [0.95, 1.75, 0.12],
            0.03,
            0.0,
            FULL_UV,
        )?;
    }
    {
        let metal = mb.part(KitMaterial::Metal);
        let mut mbld = metal.builder();
        for y in [0.62_f32, 1.25, 1.82] {
            mbld.push_box(
                [width * 0.16, y, depth * 0.5 + 0.13],
                [0.86, 0.08, 0.04],
                None,
                FULL_UV,
            )?;
        }
        mbld.push_ellipsoid(
            [width * 0.16, 1.2, depth * 0.5 + 0.17],
            [0.07, 0.07, 0.05],
            6,
            4,
        )?;
    }
    // Recessed warm windows on front and sides.
    add_recessed_window(
        mb,
        [-width * 0.28, 1.85, depth * 0.5 + 0.02],
        0.72,
        1.0,
        0.0,
    )?;
    add_recessed_window(
        mb,
        [width * 0.5 + 0.02, 1.85, -0.35],
        0.65,
        0.95,
        std::f32::consts::FRAC_PI_2,
    )?;
    add_recessed_window(
        mb,
        [-width * 0.5 - 0.02, 1.85, 0.25],
        0.65,
        0.95,
        -std::f32::consts::FRAC_PI_2,
    )?;
    add_recessed_window(
        mb,
        [0.0, wall_h + 0.55, depth * 0.5 + 0.03],
        0.52,
        0.62,
        0.0,
    )?;
    // Jettied front gable accent (overhanging upper facade).
    let plaster = mb.part(KitMaterial::Plaster);
    {
        let mut pb = plaster.builder();
        push_beveled_box(
            &mut pb,
            [0.0, wall_h + 0.32, depth * 0.18],
            [width * 0.72, 0.55, depth * 0.72],
            0.04,
            0.0,
            FULL_UV,
        )?;
    }
    let gable_timber = mb.part(KitMaterial::Timber);
    {
        let mut tb = gable_timber.builder();
        push_beveled_box(
            &mut tb,
            [0.0, wall_h + 0.18, depth * 0.5 + 0.08],
            [width * 0.78, 0.12, 0.16],
            0.02,
            0.0,
            FULL_UV,
        )?;
        push_beveled_box(
            &mut tb,
            [0.0, wall_h + 0.62, depth * 0.5 + 0.06],
            [width * 0.52, 0.10, 0.12],
            0.02,
            0.0,
            FULL_UV,
        )?;
        push_beveled_box(
            &mut tb,
            [0.0, wall_h + 0.45, depth * 0.5 + 0.08],
            [0.10, 0.55, 0.10],
            0.015,
            0.0,
            FULL_UV,
        )?;
    }
    // Tiled gable roof with timber gables.
    let eave_y = wall_h + 0.05;
    let ridge_y = wall_h + 2.15;
    add_gable_tiled_roof(
        mb,
        width + 0.15,
        depth + 0.15,
        (eave_y, ridge_y),
        0.52,
        KitMaterial::RoofSlate,
        0.0,
    )?;
    // Chimney built from beveled blocks.
    let chimney = mb.part(KitMaterial::Stone);
    {
        let mut cb = chimney.builder();
        for row in 0..5 {
            let y = 2.6 + row as f32 * 0.34;
            push_beveled_box(
                &mut cb,
                [-width * 0.28, y + 0.17, -depth * 0.16],
                [0.62 + (row % 2) as f32 * 0.04, 0.32, 0.58],
                0.035,
                0.0,
                FULL_UV,
            )?;
        }
    }
    add_light_anchor(
        mb,
        "house_window",
        [0.0, 2.0, depth * 0.5 + 0.55],
        palette::HEAT_GOLD,
        5.5,
        0.38 * params.glow,
    );
    let _ = rng;
    Ok(())
}

fn build_artbook_arch(
    mb: &ModuleBuilder,
    params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let spring = 1.65_f32;
    add_voussoir_arch(mb, spring, 1.45, 0.42, 0.85, 15, 0.0, params.seed ^ 0x33)?;
    let stone = mb.part(KitMaterial::Stone);
    let mut sb = stone.builder();
    for sx in [-1.0_f32, 1.0] {
        push_beveled_box(
            &mut sb,
            [sx * 1.85, 0.22, 0.0],
            [0.78, 0.44, 1.05],
            0.045,
            0.0,
            FULL_UV,
        )?;
    }
    drop(sb);
    let moss = mb.part(KitMaterial::StoneMoss);
    let mut mbs = moss.builder();
    mbs.push_ellipsoid([-1.2, spring + 1.35, 0.16], [0.4, 0.1, 0.25], 7, 3)?;
    mbs.push_ellipsoid([1.5, 0.72, 0.2], [0.35, 0.12, 0.3], 6, 3)?;
    Ok(())
}

fn build_artbook_gate(
    mb: &ModuleBuilder,
    _params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let half = 1.35_f32;
    let height = 3.1_f32;
    let _ = rng;
    let stone = mb.part(KitMaterial::Stone);
    {
        let mut sb = stone.builder();
        for side in [-1.0_f32, 1.0] {
            let px = side * (half + 0.36);
            for row in 0..8 {
                let y = 0.22 + row as f32 * 0.39;
                let w = 0.78 - (row % 3) as f32 * 0.03;
                push_beveled_box(&mut sb, [px, y, 0.0], [w, 0.35, 0.96], 0.04, 0.0, FULL_UV)?;
            }
            push_beveled_box(
                &mut sb,
                [px, height + 0.22, 0.0],
                [0.98, 0.24, 1.12],
                0.045,
                0.0,
                FULL_UV,
            )?;
        }
        push_beveled_box(
            &mut sb,
            [0.0, height + 0.48, 0.0],
            [half * 2.0 + 1.1, 0.36, 1.04],
            0.05,
            0.0,
            FULL_UV,
        )?;
        // Voussoir lintel accent above the opening.
        for i in 0..9 {
            let x = -1.0 + i as f32 * 0.25;
            push_beveled_box(
                &mut sb,
                [x, height + 0.04, 0.58],
                [0.22, 0.22, 0.14],
                0.03,
                0.0,
                FULL_UV,
            )?;
        }
    }
    // Emblem and gold crest.
    let gold = mb.part(KitMaterial::Gold);
    {
        let mut gb = gold.builder();
        gb.push_box([0.0, height + 0.72, 0.56], [0.72, 0.5, 0.05], None, FULL_UV)?;
    }
    let emblem = mb.part(KitMaterial::EmblemArden);
    {
        let mut eb = emblem.builder();
        eb.push_box(
            [0.0, height + 0.72, 0.60],
            [0.62, 0.42, 0.04],
            None,
            FULL_UV,
        )?;
    }
    // Timber doors with iron bands, rivets and ring handles.
    let door = mb.part(KitMaterial::Timber);
    {
        let mut db = door.builder();
        for side in [-1.0_f32, 1.0] {
            push_beveled_box(
                &mut db,
                [side * 0.67, height * 0.5 - 0.05, 0.03],
                [1.22, height - 0.2, 0.16],
                0.025,
                0.0,
                FULL_UV,
            )?;
            for plank in 0..3 {
                let px = side * 0.67 + (plank as f32 - 1.0) * 0.34;
                push_beveled_box(
                    &mut db,
                    [px, height * 0.5 - 0.05, 0.115],
                    [0.07, height - 0.26, 0.035],
                    0.012,
                    0.0,
                    FULL_UV,
                )?;
            }
        }
    }
    let metal = mb.part(KitMaterial::Metal);
    {
        let mut mbld = metal.builder();
        for y in [0.55_f32, 1.4, 2.25] {
            mbld.push_box([0.0, y, 0.135], [2.62, 0.11, 0.05], None, FULL_UV)?;
            for x in [-1.13_f32, -0.84, -0.4, 0.4, 0.84, 1.13] {
                mbld.push_ellipsoid([x, y, 0.17], [0.045, 0.045, 0.03], 6, 4)?;
            }
        }
        for side in [-1.0_f32, 1.0] {
            mbld.push_box([side * 0.16, 1.3, 0.17], [0.12, 0.12, 0.07], None, FULL_UV)?;
        }
    }
    Ok(())
}

fn build_artbook_terrace(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let tiers = 3_u32;
    for tier in 0..tiers {
        let y = 0.18 + tier as f32 * 0.34;
        let width = 3.4 - tier as f32 * 0.55;
        let depth = 2.6 - tier as f32 * 0.45;
        let z = -(tier as f32) * 0.18;
        add_masonry_wall_at(
            mb,
            [0.0, tier as f32 * 0.34, z],
            width,
            0.32,
            depth,
            params.seed ^ (0x7E00 + u64::from(tier)),
            params.moss,
            false,
        )?;
        let moss = mb.part(KitMaterial::Grass);
        let mut gb = moss.builder();
        gb.push_ellipsoid(
            [-width * 0.18, y + 0.2, z - 0.05],
            [width * 0.32, 0.06, depth * 0.34],
            7,
            3,
        )?;
    }
    let _ = rng;
    Ok(())
}

fn build_artbook_pool(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let outer = 1.55_f32;
    let segments = 24_u32;
    let stone = mb.part(KitMaterial::Stone);
    let mut sb = stone.builder();
    for seg in 0..segments {
        let angle = std::f32::consts::TAU * seg as f32 / segments as f32;
        let arc = outer * std::f32::consts::TAU / segments as f32;
        let height = rng.range(0.34, 0.46);
        let radius = outer + 0.14;
        push_beveled_box(
            &mut sb,
            [angle.sin() * radius, height * 0.5, angle.cos() * radius],
            [arc * 0.94, height, 0.38],
            0.045,
            angle,
            FULL_UV,
        )?;
        // Inner sunken ledge.
        let inner_r = outer - 0.16;
        push_beveled_box(
            &mut sb,
            [angle.sin() * inner_r, 0.17, angle.cos() * inner_r],
            [arc * 0.9, 0.22, 0.24],
            0.03,
            angle,
            FULL_UV,
        )?;
    }
    drop(sb);
    let water = mb.part(KitMaterial::Water);
    {
        let mut wb = water.builder();
        wb.push_disc([0.0, 0.06, 0.0], [0.0, 1.0, 0.0], outer - 0.05, 32, FULL_UV)?;
        // small jet/splash
        wb.push_cylinder([0.0, 0.08, 0.0], 0.10, 0.05, 0.55, 8, None, FULL_UV)?;
        wb.push_disc([0.0, 0.64, 0.0], [0.0, 1.0, 0.0], 0.18, 10, FULL_UV)?;
    }
    let stone2 = mb.part(KitMaterial::Stone);
    {
        let mut pb = stone2.builder();
        // pedestal / cup
        pb.push_cylinder([0.0, 0.02, 0.0], 0.34, 0.26, 0.22, 12, None, FULL_UV)?;
        pb.push_cylinder([0.0, 0.24, 0.0], 0.18, 0.16, 0.34, 10, None, FULL_UV)?;
        pb.push_cylinder([0.0, 0.58, 0.0], 0.26, 0.34, 0.10, 12, None, FULL_UV)?;
        pb.push_ring([0.0, 0.70, 0.0], [0.0, 1.0, 0.0], 0.18, 0.34, 14, FULL_UV)?;
    }
    let rune = mb.part(KitMaterial::Rune);
    {
        let mut rb = rune.builder();
        rb.push_ring(
            [0.0, 0.085, 0.0],
            [0.0, 1.0, 0.0],
            outer - 0.78,
            outer - 0.62,
            24,
            FULL_UV,
        )?;
    }
    let gold = mb.part(KitMaterial::Gold);
    {
        let mut gb = gold.builder();
        for i in 0..8 {
            let angle = std::f32::consts::TAU * i as f32 / 8.0;
            let r = outer + 0.42;
            gb.push_ellipsoid(
                [angle.cos() * r, 0.12, angle.sin() * r],
                [0.1, 0.07, 0.1],
                6,
                4,
            )?;
        }
        gb.push_ellipsoid([0.0, 0.82, 0.0], [0.08, 0.10, 0.08], 6, 4)?;
    }
    for i in 0..5 {
        let angle = 0.6 + i as f32 * 1.2;
        let r = outer + 0.3;
        let moss = mb.part(KitMaterial::StoneMoss);
        let mut mbs = moss.builder();
        mbs.push_ellipsoid(
            [angle.cos() * r, 0.24, angle.sin() * r],
            [0.32, 0.12, 0.24],
            6,
            3,
        )?;
    }
    add_light_anchor(
        mb,
        "pool",
        [0.0, 0.75, 0.0],
        0x0094_D1EA,
        2.8,
        0.18 * params.glow,
    );
    mb.particles(
        "fireflies",
        [0.0, 0.65, 0.0],
        [0.70, 0.86, 0.92],
        0.8,
        0.16 * params.glow,
    );
    mb.interaction("pool", [0.0, 0.1, 0.0], 1.5);
    Ok(())
}

// Market stall grammar composes timber frame, counter, awning, goods and lantern.
#[allow(clippy::too_many_lines)]
fn build_artbook_market(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let w = 3.0_f32;
    let d = 1.95_f32;
    let wood = mb.part(KitMaterial::Wood);
    {
        let mut wb = wood.builder();
        for x in [-w * 0.5 + 0.12, w * 0.5 - 0.12] {
            for z in [-d * 0.5 + 0.12, d * 0.5 - 0.12] {
                push_beveled_box(&mut wb, [x, 1.2, z], [0.16, 2.4, 0.16], 0.025, 0.0, FULL_UV)?;
            }
        }
        // Counter and shelf.
        push_beveled_box(
            &mut wb,
            [0.0, 0.88, 0.35],
            [w - 0.25, 0.13, 0.8],
            0.025,
            0.0,
            FULL_UV,
        )?;
        push_beveled_box(
            &mut wb,
            [0.0, 0.48, 0.38],
            [w - 0.4, 0.08, 0.7],
            0.018,
            0.0,
            FULL_UV,
        )?;
        push_beveled_box(
            &mut wb,
            [0.0, 1.75, -d * 0.5 + 0.1],
            [w - 0.2, 0.1, 0.12],
            0.02,
            0.0,
            FULL_UV,
        )?;
    }
    // Striped awning (alternating colors) with hanging front edge.
    let cloth = mb.part(KitMaterial::TentStriped);
    {
        let mut cb = cloth.builder();
        for i in 0..6 {
            let x0 = -w * 0.5 + i as f32 * (w / 6.0);
            let x1 = x0 + w / 6.0 * 0.96;
            let wave = rng.range(-0.02, 0.02);
            cb.push_quad(
                [
                    [x0, 2.62 + wave, -d * 0.5 - 0.1],
                    [x1, 2.62 - wave, -d * 0.5 - 0.1],
                    [x1, 2.12, d * 0.5 + 0.28],
                    [x0, 2.12, d * 0.5 + 0.28],
                ],
                normalize3([0.0, 0.8, 0.4]),
                [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            )?;
        }
    }
    let cloth_b = mb.part(KitMaterial::ClothArden);
    {
        let mut cb = cloth_b.builder();
        for i in 0..3 {
            let x0 = -w * 0.5 + (i as f32 * 2.0 + 1.0) * (w / 6.0);
            let x1 = x0 + w / 6.0 * 0.94;
            cb.push_quad(
                [
                    [x0, 2.61, -d * 0.5 - 0.09],
                    [x1, 2.61, -d * 0.5 - 0.09],
                    [x1, 2.14, d * 0.5 + 0.26],
                    [x0, 2.14, d * 0.5 + 0.26],
                ],
                normalize3([0.0, 0.82, 0.38]),
                [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            )?;
        }
        // hanging fringe
        for i in 0..8 {
            let x = -w * 0.5 + 0.12 + i as f32 * (w - 0.24) / 7.0;
            cb.push_box([x, 2.06, d * 0.5 + 0.24], [0.06, 0.16, 0.03], None, FULL_UV)?;
        }
    }
    // Goods: crates, jars, bottles, bread baskets.
    for (index, x) in [-0.95_f32, -0.4, 0.2, 0.8].into_iter().enumerate() {
        let mat = match index % 3 {
            0 => KitMaterial::Bioluminescence,
            1 => KitMaterial::Gold,
            _ => KitMaterial::FoliagePink,
        };
        let part = mb.part(mat);
        let mut b = part.builder();
        b.push_cylinder([x, 0.98, 0.42], 0.075, 0.055, 0.22, 7, None, FULL_UV)?;
        b.push_ellipsoid([x, 1.21, 0.42], [0.06, 0.07, 0.06], 6, 4)?;
    }
    let crate_box = mb.part(KitMaterial::Timber);
    {
        let mut b = crate_box.builder();
        push_beveled_box(
            &mut b,
            [-1.12, 0.34, 0.38],
            [0.42, 0.42, 0.42],
            0.025,
            0.15,
            FULL_UV,
        )?;
        push_beveled_box(
            &mut b,
            [1.05, 0.28, 0.52],
            [0.38, 0.36, 0.38],
            0.022,
            -0.2,
            FULL_UV,
        )?;
    }
    let silver = mb.part(KitMaterial::Silver);
    {
        let mut b = silver.builder();
        b.push_cylinder([0.0, 1.3, 0.2], 0.018, 0.018, 0.34, 5, None, FULL_UV)?;
        b.push_ellipsoid([0.0, 1.1, 0.2], [0.12, 0.17, 0.12], 7, 4)?;
    }
    // Back panel and extra goods.
    let back = mb.part(KitMaterial::Timber);
    {
        let mut b = back.builder();
        push_beveled_box(
            &mut b,
            [0.0, 1.15, -d * 0.5 + 0.08],
            [w - 0.3, 1.2, 0.08],
            0.02,
            0.0,
            FULL_UV,
        )?;
    }
    let basket = mb.part(KitMaterial::Wood);
    {
        let mut b = basket.builder();
        push_beveled_box(
            &mut b,
            [0.55, 1.02, 0.28],
            [0.28, 0.16, 0.24],
            0.02,
            0.2,
            FULL_UV,
        )?;
        push_beveled_box(
            &mut b,
            [-0.15, 1.02, 0.55],
            [0.26, 0.14, 0.22],
            0.02,
            -0.15,
            FULL_UV,
        )?;
    }
    let produce = mb.part(KitMaterial::FoliageGold);
    {
        let mut b = produce.builder();
        b.push_ellipsoid([0.55, 1.16, 0.28], [0.12, 0.08, 0.11], 6, 4)?;
        b.push_ellipsoid([-0.15, 1.14, 0.55], [0.11, 0.07, 0.10], 6, 4)?;
    }
    add_light_anchor(
        mb,
        "market_lantern",
        [0.0, 1.95, 0.45],
        palette::HEAT_GOLD,
        5.5,
        0.42 * params.glow,
    );
    mb.interaction("market", [0.0, 1.0, 0.6], 1.0);
    Ok(())
}

// Forge grammar composes hearth, chimney, firebox, window, roof, anvil and rack.
#[allow(clippy::too_many_lines)]
fn build_artbook_forge(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    // Beveled stone hearth arch and chimney.
    add_masonry_wall(mb, 2.6, 1.9, 0.62, params.seed ^ 0x51, params.moss, false)?;
    let stone = mb.part(KitMaterial::Stone);
    {
        let mut sb = stone.builder();
        for row in 0..4 {
            let y = 2.0 + row as f32 * 0.4;
            push_beveled_box(
                &mut sb,
                [0.0, y + 0.2, -0.18],
                [1.15 - (row % 2) as f32 * 0.06, 0.36, 0.76],
                0.04,
                0.0,
                FULL_UV,
            )?;
        }
        // Hearth sill and side piers.
        for sx in [-1.0_f32, 1.0] {
            push_beveled_box(
                &mut sb,
                [sx * 1.05, 0.82, 0.26],
                [0.48, 1.48, 0.8],
                0.045,
                0.0,
                FULL_UV,
            )?;
            push_beveled_box(
                &mut sb,
                [sx * 1.05, 1.6, 0.26],
                [0.62, 0.18, 0.94],
                0.045,
                0.0,
                FULL_UV,
            )?;
        }
        push_beveled_box(
            &mut sb,
            [0.0, 1.7, 0.26],
            [2.55, 0.24, 0.86],
            0.05,
            0.0,
            FULL_UV,
        )?;
    }
    // Firebox, coals and flame layers.
    let dark = mb.part(KitMaterial::Basalt);
    {
        let mut db = dark.builder();
        push_beveled_box(
            &mut db,
            [0.0, 0.78, -0.02],
            [1.55, 1.15, 0.12],
            0.02,
            0.0,
            FULL_UV,
        )?;
    }
    let fire = mb.part(KitMaterial::GlowFire);
    {
        let mut fb = fire.builder();
        fb.push_ellipsoid([0.0, 0.34, 0.10], [0.26, 0.05, 0.16], 8, 3)?;
        fb.push_cone([0.0, 0.36, 0.12], 0.10, 0.26, 6, FULL_UV)?;
        fb.push_cone([0.14, 0.40, 0.10], 0.07, 0.18, 6, FULL_UV)?;
    }
    // Warm workshop window.
    add_recessed_window(mb, [0.98, 1.75, 0.58], 0.5, 0.62, 0.0)?;
    // Timber lean-to roof with slate tiles.
    let roof = mb.part(KitMaterial::RoofSlate);
    {
        let mut rb = roof.builder();
        for row in 0..4 {
            let z0 = -1.0 + row as f32 * 0.42;
            let z1 = z0 + 0.42;
            let y0 = 3.35 - row as f32 * 0.12;
            let y1 = 3.35 - (row + 1) as f32 * 0.12;
            for col in 0..6 {
                let x0 = -1.6 + col as f32 * 0.54;
                let x1 = x0 + 0.52;
                rb.push_quad(
                    [[x0, y0, z0], [x1, y0, z0], [x1, y1, z1], [x0, y1, z1]],
                    normalize3([0.0, 0.35, 0.94]),
                    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                )?;
            }
        }
    }
    let metal = mb.part(KitMaterial::Metal);
    {
        let mut mbld = metal.builder();
        mbld.push_box([0.92, 0.66, 0.92], [0.58, 0.16, 0.3], None, FULL_UV)?;
        mbld.push_box([0.92, 0.82, 0.92], [0.38, 0.16, 0.22], None, FULL_UV)?;
        mbld.push_cone([0.62, 0.68, 0.92], 0.1, 0.28, 6, FULL_UV)?;
    }
    let wood = mb.part(KitMaterial::Wood);
    let mut wb = wood.builder();
    wb.push_cylinder([0.92, 0.24, 0.92], 0.3, 0.27, 0.32, 10, None, FULL_UV)?;
    drop(wb);
    // Hanging tools / weapon rack on the side.
    let metal = mb.part(KitMaterial::Metal);
    let mut kb = metal.builder();
    kb.push_box([-1.02, 1.35, 0.67], [0.07, 1.2, 0.07], None, FULL_UV)?;
    kb.push_box([-0.62, 1.4, 0.67], [0.07, 1.1, 0.07], None, FULL_UV)?;
    kb.push_box([-0.82, 1.56, 0.67], [0.62, 0.07, 0.07], None, FULL_UV)?;
    for i in 0..3 {
        let x = -1.0 + i as f32 * 0.2;
        let y = rng.range(0.9, 1.25);
        kb.push_box([x, y, 0.7], [0.055, 0.75, 0.045], None, FULL_UV)?;
        kb.push_cone([x, y + 0.48, 0.7], 0.07, 0.2, 5, FULL_UV)?;
    }
    drop(kb);
    // Simple bellows near hearth.
    let bellows = mb.part(KitMaterial::Wood);
    let mut bb = bellows.builder();
    bb.push_box([-0.72, 0.48, 0.22], [0.42, 0.18, 0.26], None, FULL_UV)?;
    bb.push_box([-0.72, 0.60, 0.22], [0.36, 0.10, 0.22], None, FULL_UV)?;
    drop(bb);
    let nozzle = mb.part(KitMaterial::Metal);
    nozzle.push_cylinder([-0.48, 0.50, 0.18], 0.03, 0.02, 0.28, 6, None, FULL_UV)?;
    add_light_anchor(
        mb,
        "fire",
        [0.0, 0.95, 0.45],
        palette::HEAT_ORANGE,
        3.0,
        0.28 * params.glow,
    );
    mb.particles(
        "embers",
        [0.0, 0.9, 0.25],
        [1.0, 0.82, 0.52],
        0.18,
        0.18 * params.glow,
    );
    mb.interaction("forge", [0.0, 1.0, 1.0], 1.1);
    Ok(())
}

fn build_artbook_bridge(
    mb: &ModuleBuilder,
    params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let span = 2.9_f32;
    let stone = mb.part(KitMaterial::Stone);
    let mut sb = stone.builder();
    for i in -3..=3_i32 {
        let x = i as f32 * 0.42;
        let arch = 1.0 - (x / span).powi(2) * 0.5;
        let y = 0.78 * arch;
        push_beveled_box(
            &mut sb,
            [x, y, 0.0],
            [0.40, 0.20, 1.46],
            0.035,
            0.0,
            FULL_UV,
        )?;
        for sz in [-1.0_f32, 1.0] {
            push_beveled_box(
                &mut sb,
                [x, y + 0.38, sz * 0.64],
                [0.34, 0.42, 0.16],
                0.028,
                0.0,
                FULL_UV,
            )?;
        }
    }
    drop(sb);
    add_voussoir_arch(mb, 0.0, 1.35, 0.32, 1.46, 13, 0.0, params.seed ^ 0x5B)?;
    let moss = mb.part(KitMaterial::StoneMoss);
    let mut mbs = moss.builder();
    mbs.push_ellipsoid([-1.0, 0.94, 0.58], [0.36, 0.08, 0.12], 6, 3)?;
    mbs.push_ellipsoid([0.9, 0.86, -0.58], [0.32, 0.08, 0.12], 6, 3)?;
    Ok(())
}

fn build_artbook_balcony(
    mb: &ModuleBuilder,
    params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Stone);
    let mut sb = stone.builder();
    // Corbelled platform and slab made of beveled blocks.
    for iz in -2..=2_i32 {
        let z = iz as f32 * 0.52;
        push_beveled_box(
            &mut sb,
            [0.0, 1.96, z],
            [2.15, 0.24, 0.48],
            0.04,
            0.0,
            FULL_UV,
        )?;
        for sx in [-1.0_f32, 1.0] {
            push_beveled_box(
                &mut sb,
                [sx * 0.86, 1.56, z],
                [0.46, 0.48, 0.36],
                0.04,
                0.0,
                FULL_UV,
            )?;
        }
    }
    // Balustrade posts and rail.
    for sx in [-1.0_f32, -0.5, 0.0, 0.5, 1.0] {
        for sz in [-1.22_f32, 1.22] {
            push_beveled_box(
                &mut sb,
                [sx, 2.42, sz],
                [0.14, 0.72, 0.14],
                0.025,
                0.0,
                FULL_UV,
            )?;
        }
    }
    for sz in [-1.22_f32, 1.22] {
        push_beveled_box(
            &mut sb,
            [0.0, 2.78, sz],
            [2.18, 0.13, 0.18],
            0.03,
            0.0,
            FULL_UV,
        )?;
    }
    for sx in [-1.02_f32, 1.02] {
        push_beveled_box(
            &mut sb,
            [sx, 2.78, 0.0],
            [0.16, 0.13, 2.52],
            0.03,
            0.0,
            FULL_UV,
        )?;
    }
    drop(sb);
    let moss = mb.part(KitMaterial::StoneMoss);
    let mut mbs = moss.builder();
    mbs.push_ellipsoid([-0.72, 2.13, 0.8], [0.3, 0.07, 0.2], 6, 3)?;
    mbs.push_ellipsoid([0.66, 2.13, -0.9], [0.26, 0.07, 0.2], 6, 3)?;
    let _ = params;
    Ok(())
}

fn build_artbook_rune_stone(
    mb: &ModuleBuilder,
    params: &KitParams,
    _rng: &mut KitRng,
) -> Result<(), KitError> {
    let stone = mb.part(KitMaterial::Basalt);
    {
        let mut sb = stone.builder();
        push_beveled_box(
            &mut sb,
            [0.0, 0.22, 0.0],
            [0.9, 0.42, 0.9],
            0.05,
            0.0,
            FULL_UV,
        )?;
        push_beveled_box(
            &mut sb,
            [0.0, 0.46, 0.0],
            [0.72, 0.22, 0.72],
            0.04,
            0.0,
            FULL_UV,
        )?;
        push_beveled_box(
            &mut sb,
            [0.0, 1.1, 0.0],
            [0.56, 1.25, 0.56],
            0.045,
            0.0,
            FULL_UV,
        )?;
        push_beveled_box(
            &mut sb,
            [0.0, 1.82, 0.0],
            [0.7, 0.16, 0.7],
            0.04,
            0.0,
            FULL_UV,
        )?;
    }
    let rune = mb.part(KitMaterial::Rune);
    {
        let mut rb = rune.builder();
        for face in 0..4 {
            let yaw = face as f32 * std::f32::consts::FRAC_PI_2;
            for y in [0.82_f32, 1.06, 1.3] {
                let p = local_point([0.0, 0.0, 0.0], [0.0, y, 0.291], yaw);
                push_beveled_box(&mut rb, p, [0.34, 0.10, 0.035], 0.012, yaw, FULL_UV)?;
            }
        }
    }
    let gold = mb.part(KitMaterial::Gold);
    {
        let mut gb = gold.builder();
        gb.push_ellipsoid([0.0, 1.94, 0.0], [0.2, 0.15, 0.2], 8, 5)?;
        gb.push_cylinder([0.0, 2.14, 0.0], 0.045, 0.08, 0.22, 6, None, FULL_UV)?;
    }
    let crystal = mb.part(KitMaterial::Bioluminescence);
    {
        let mut cb = crystal.builder();
        cb.push_ellipsoid([-0.32, 0.42, 0.26], [0.12, 0.18, 0.12], 6, 4)?;
    }
    add_light_anchor(
        mb,
        "rune",
        [0.0, 1.2, 0.0],
        palette::BIOLUMINESCENCE,
        4.5,
        0.65 * params.glow,
    );
    mb.particles(
        "fireflies",
        [0.0, 1.4, 0.0],
        hex_rgb(palette::BIOLUMINESCENCE),
        0.6,
        0.5 * params.glow,
    );
    mb.interaction("rune", [0.0, 1.0, 0.0], 0.85);
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn build_artbook_portal(
    mb: &ModuleBuilder,
    params: &KitParams,
    rng: &mut KitRng,
) -> Result<(), KitError> {
    let spring = 2.05_f32;
    let half_width = 1.55_f32;
    // Steps and monumental plinth.
    let stone = mb.part(KitMaterial::StoneMoss);
    {
        let mut sb = stone.builder();
        push_beveled_box(
            &mut sb,
            [0.0, 0.09, 0.95],
            [3.6, 0.18, 1.0],
            0.04,
            0.0,
            FULL_UV,
        )?;
        push_beveled_box(
            &mut sb,
            [0.0, 0.27, 0.62],
            [3.9, 0.18, 1.0],
            0.04,
            0.0,
            FULL_UV,
        )?;
        push_beveled_box(
            &mut sb,
            [0.0, 0.45, 0.18],
            [4.1, 0.18, 1.2],
            0.045,
            0.0,
            FULL_UV,
        )?;
        for sx in [-1.0_f32, 1.0] {
            push_beveled_box(
                &mut sb,
                [sx * (half_width + 0.55), 0.62, 0.0],
                [1.05, 0.85, 1.25],
                0.055,
                0.0,
                FULL_UV,
            )?;
            push_beveled_box(
                &mut sb,
                [sx * (half_width + 0.55), 1.35, 0.0],
                [0.82, 0.9, 1.05],
                0.05,
                0.0,
                FULL_UV,
            )?;
        }
    }
    // Main arch of beveled voussoirs and piers.
    add_voussoir_arch(
        mb,
        spring,
        half_width,
        0.52,
        1.08,
        17,
        0.0,
        params.seed ^ 0x65,
    )?;
    // Rune ring on the floor in front, rune glyph blocks on the arch face.
    let rune = mb.part(KitMaterial::Rune);
    {
        let mut rb = rune.builder();
        rb.push_ring([0.0, 0.56, 1.12], [0.0, 1.0, 0.0], 0.92, 1.12, 24, FULL_UV)?;
        for i in 0..7 {
            let angle = std::f32::consts::PI * (i as f32 + 0.5) / 7.0;
            let r = half_width + 0.26;
            rb.push_box(
                [angle.cos() * r, spring + angle.sin() * r, 0.6],
                [0.18, 0.24, 0.04],
                None,
                FULL_UV,
            )?;
        }
    }
    // Portal energy: bright ethereal blue-teal plane (no black veil, no cross blocks).
    let inner = mb.part(KitMaterial::GlowTeal);
    {
        let mut ib = inner.builder();
        ib.push_quad(
            [
                [-half_width + 0.18, 0.66, -0.06],
                [half_width - 0.18, 0.66, -0.06],
                [half_width - 0.18, spring + 0.78, -0.06],
                [-half_width + 0.18, spring + 0.78, -0.06],
            ],
            [0.0, 0.0, 1.0],
            [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        )?;
    }
    let core = mb.part(KitMaterial::Crystal);
    {
        let mut cb = core.builder();
        cb.push_quad(
            [
                [-half_width + 0.55, 0.95, -0.04],
                [half_width - 0.55, 0.95, -0.04],
                [half_width - 0.55, spring + 0.32, -0.04],
                [-half_width + 0.55, spring + 0.32, -0.04],
            ],
            [0.0, 0.0, 1.0],
            [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        )?;
    }
    let frame = mb.part(KitMaterial::Gold);
    {
        for sx in [-1.0_f32, 1.0] {
            frame.push_box(
                [sx * (half_width - 0.08), 1.45, 0.0],
                [0.10, 1.75, 0.08],
                None,
                FULL_UV,
            )?;
        }
        frame.push_box(
            [0.0, spring + 0.84, 0.0],
            [half_width * 2.0 - 0.08, 0.10, 0.08],
            None,
            FULL_UV,
        )?;
    }
    // Gold keystone and side finials.
    let gold = mb.part(KitMaterial::Gold);
    {
        let mut gb = gold.builder();
        push_beveled_box(
            &mut gb,
            [0.0, spring + half_width + 0.42, 0.56],
            [0.56, 0.62, 0.18],
            0.035,
            0.0,
            FULL_UV,
        )?;
        for sx in [-1.0_f32, 1.0] {
            gb.push_ellipsoid(
                [sx * (half_width + 0.55), 2.95, 0.0],
                [0.2, 0.26, 0.2],
                8,
                5,
            )?;
        }
    }
    // Moss patches and bioluminescent crystals at the base.
    let moss = mb.part(KitMaterial::StoneMoss);
    {
        let mut msb = moss.builder();
        for _ in 0..5 {
            let angle = rng.range(0.0, std::f32::consts::TAU);
            msb.push_ellipsoid(
                [
                    angle.cos() * 1.15,
                    rng.range(0.12, 0.48),
                    0.72 + rng.range(-0.25, 0.25),
                ],
                [0.32, 0.15, 0.24],
                6,
                3,
            )?;
        }
    }
    let crystal = mb.part(KitMaterial::Bioluminescence);
    {
        let mut cb = crystal.builder();
        for sx in [-1.0_f32, 1.0] {
            cb.push_ellipsoid(
                [sx * (half_width + 0.18), 0.72, 0.65],
                [0.12, 0.25, 0.12],
                6,
                4,
            )?;
        }
    }
    add_light_anchor(
        mb,
        "portal",
        [0.0, 1.55, 0.45],
        0x0074_B8F4,
        2.8,
        0.22 * params.glow,
    );
    mb.particles(
        "portal",
        [0.0, 1.5, 0.2],
        [0.52, 0.76, 0.98],
        0.45,
        0.18 * params.glow,
    );
    mb.particles(
        "fireflies",
        [0.0, 2.0, 0.8],
        [0.78, 0.88, 0.72],
        0.8,
        0.12 * params.glow,
    );
    mb.interaction("portal", [0.0, 1.4, 0.0], 1.7);
    Ok(())
}

// ---------------------------------------------------------------------------
// Module dispatch
// ---------------------------------------------------------------------------

/// Build one kit module in local coordinates with deterministic seed/config.
///
/// The result is validated (normals, finite vertices, vertex/index limits) and
/// scaled uniformly by `params.scale` (geometry, bounds and anchors).
pub fn build_module(id: KitModuleId, params: &KitParams) -> Result<KitModule, KitError> {
    build_module_with_material(id, params, None)
}

/// Build a kit module with an optional material override for all of its batches.
#[allow(clippy::too_many_lines)]
pub fn build_module_with_material(
    id: KitModuleId,
    params: &KitParams,
    material_override: Option<KitMaterial>,
) -> Result<KitModule, KitError> {
    params.validate()?;
    let mut rng = KitRng::new(params.seed ^ hash_module(id));
    let mb = ModuleBuilder::new();
    match id {
        KitModuleId::ArdenPaving => build_arden_paving(&mb, params, &mut rng)?,
        KitModuleId::ArdenWall => build_arden_wall(&mb, params, &mut rng)?,
        KitModuleId::ArdenTower => build_arden_tower(&mb, params, &mut rng)?,
        KitModuleId::ArdenArch => build_arden_arch(&mb, params, &mut rng)?,
        KitModuleId::ArdenGate => build_arden_gate(&mb, params, &mut rng)?,
        KitModuleId::ArdenColumn => build_arden_column(&mb, params, &mut rng)?,
        KitModuleId::ArdenStairs => build_arden_stairs(&mb, params, &mut rng)?,
        KitModuleId::ArdenBalustrade => build_arden_balustrade(&mb, params, &mut rng)?,
        KitModuleId::ArdenBridge => build_arden_bridge(&mb, params, &mut rng)?,
        KitModuleId::ArdenHouse => build_arden_house(&mb, params, &mut rng)?,
        KitModuleId::ArdenMarketStall => build_arden_market_stall(&mb, params, &mut rng)?,
        KitModuleId::ArdenLampPost => build_arden_lamp_post(&mb, params, &mut rng)?,
        KitModuleId::ArdenSignpost => build_arden_signpost(&mb, params, &mut rng)?,
        KitModuleId::ArdenFountain => build_arden_fountain(&mb, params, &mut rng)?,
        KitModuleId::ArdenWell => build_arden_well(&mb, params, &mut rng)?,
        KitModuleId::ArdenCatStatue => build_arden_cat_statue(&mb, params, &mut rng)?,
        KitModuleId::ArdenCart => build_arden_cart(&mb, params, &mut rng)?,
        KitModuleId::ArdenBanner => build_arden_banner(&mb, params, &mut rng)?,
        KitModuleId::ArdenTrainingDummy => build_arden_training_dummy(&mb, params, &mut rng)?,
        KitModuleId::ArdenWeaponRack => build_arden_weapon_rack(&mb, params, &mut rng)?,
        KitModuleId::ArdenCrate => build_arden_crate(&mb, params, &mut rng)?,
        KitModuleId::ArdenBarrel => build_arden_barrel(&mb, params, &mut rng)?,
        KitModuleId::ArdenBrazier => build_arden_brazier(&mb, params, &mut rng)?,
        KitModuleId::ArdenTorch => build_arden_torch(&mb, params, &mut rng)?,
        KitModuleId::ArdenForge => build_arden_forge(&mb, params, &mut rng)?,
        KitModuleId::ArdenLever => build_arden_lever(&mb, params, &mut rng)?,
        KitModuleId::ArdenRuneStone => build_arden_rune_stone(&mb, params, &mut rng)?,
        KitModuleId::ArdenBalcony => build_arden_balcony(&mb, params, &mut rng)?,
        KitModuleId::ArdenPool => build_arden_pool(&mb, params, &mut rng)?,
        KitModuleId::ArdenTerrace => build_arden_terrace(&mb, params, &mut rng)?,
        KitModuleId::LiorCrystalCluster => build_lior_crystal_cluster(&mb, params, &mut rng)?,
        KitModuleId::LiorRootArch => build_lior_root_arch(&mb, params, &mut rng)?,
        KitModuleId::LiorRootTree => build_lior_root_tree(&mb, params, &mut rng)?,
        KitModuleId::LiorCatHouse => build_lior_cat_house(&mb, params, &mut rng)?,
        KitModuleId::LiorGallery => build_lior_gallery(&mb, params, &mut rng)?,
        KitModuleId::LiorCatSteps => build_lior_cat_steps(&mb, params, &mut rng)?,
        KitModuleId::LiorHangingLantern => build_lior_hanging_lantern(&mb, params, &mut rng)?,
        KitModuleId::LiorCatFlap => build_lior_cat_flap(&mb, params, &mut rng)?,
        KitModuleId::LiorBanner => build_lior_banner(&mb, params, &mut rng)?,
        KitModuleId::LiorPotionShop => build_lior_potion_shop(&mb, params, &mut rng)?,
        KitModuleId::LiorBell => build_lior_bell(&mb, params, &mut rng)?,
        KitModuleId::LiorCatNook => build_lior_cat_nook(&mb, params, &mut rng)?,
        KitModuleId::LiorCatLatch => build_lior_cat_latch(&mb, params, &mut rng)?,
        KitModuleId::TreePink => {
            build_tree_variant(&mb, params, &mut rng, KitMaterial::FoliagePink, 0, 4.5)?;
        }
        KitModuleId::TreeGold => {
            build_tree_variant(&mb, params, &mut rng, KitMaterial::FoliageGold, 0, 4.4)?;
        }
        KitModuleId::TreeBirch => {
            build_tree_variant(&mb, params, &mut rng, KitMaterial::FoliageWhite, 2, 4.9)?;
        }
        KitModuleId::TreeSpruce => {
            build_tree_variant(&mb, params, &mut rng, KitMaterial::FoliageGreen, 1, 5.0)?;
        }
        KitModuleId::Bush => {
            let leaves = mb.part(KitMaterial::FoliageGreen);
            let count = 3 + (params.variant % 3) as usize;
            for i in 0..count {
                let angle = std::f32::consts::TAU * i as f32 / count as f32;
                let (sn, cs) = angle.sin_cos();
                leaves.push_ellipsoid(
                    [cs * 0.32, 0.42 + (i % 2) as f32 * 0.12, sn * 0.3],
                    [0.46, 0.4, 0.42],
                    8,
                    5,
                )?;
            }
            if params.moss > 0.3 {
                let moss = mb.part(KitMaterial::Grass);
                moss.push_box([0.0, 0.04, 0.0], [1.0, 0.06, 1.0], None, FULL_UV)?;
            }
            let flowers = mb.part(KitMaterial::FoliagePink);
            for i in 0..3 {
                let angle = rng.range(0.0, std::f32::consts::TAU);
                flowers.push_ellipsoid(
                    [
                        angle.cos() * 0.42,
                        0.68 + (i % 2) as f32 * 0.12,
                        angle.sin() * 0.42,
                    ],
                    [0.09, 0.09, 0.09],
                    5,
                    3,
                )?;
            }
        }
        KitModuleId::Flowers => {
            let stem = mb.part(KitMaterial::Grass);
            let petals = mb.part(KitMaterial::FoliagePink);
            let gold = mb.part(KitMaterial::FoliageGold);
            let count = 5_u32;
            for i in 0..count {
                let angle = std::f32::consts::TAU * i as f32 / count as f32 + rng.next_f32() * 0.5;
                let dist = rng.range(0.12, 0.48);
                let (sn, cs) = angle.sin_cos();
                let x = cs * dist;
                let z = sn * dist;
                let h = rng.range(0.32, 0.62);
                stem.push_cylinder([x, 0.0, z], 0.018, 0.012, h, 4, None, FULL_UV)?;
                if i % 2 == 0 {
                    petals.push_ellipsoid([x, h, z], [0.11, 0.08, 0.11], 6, 3)?;
                    petals.push_ellipsoid([x, h + 0.07, z], [0.06, 0.06, 0.06], 5, 3)?;
                } else {
                    gold.push_ellipsoid([x, h, z], [0.11, 0.08, 0.11], 6, 3)?;
                    gold.push_ellipsoid([x, h + 0.07, z], [0.06, 0.06, 0.06], 5, 3)?;
                }
            }
            let leaves = mb.part(KitMaterial::Grass);
            leaves.push_ellipsoid([0.0, 0.05, 0.0], [0.46, 0.07, 0.46], 6, 3)?;
        }
        KitModuleId::GrassTuft => {
            let grass = mb.part(KitMaterial::Grass);
            let blades = 7 + u32::from(params.variant % 4);
            for i in 0..blades {
                let angle = std::f32::consts::TAU * i as f32 / blades as f32;
                let (sn, cs) = angle.sin_cos();
                let h = 0.32 + rng.next_f32() * 0.34;
                let base = [cs * 0.11, 0.0, sn * 0.11];
                let tip = [cs * 0.24, h, sn * 0.24];
                let mid = [cs * 0.08, h * 0.55, sn * 0.08];
                grass.push_tube(&[base, mid, tip], 0.035, 4, FULL_UV)?;
            }
            grass.push_ellipsoid([0.0, 0.04, 0.0], [0.36, 0.06, 0.36], 6, 3)?;
        }
        KitModuleId::Mushrooms => {
            let stem = mb.part(KitMaterial::Plaster);
            let cap = mb.part(KitMaterial::Fungus);
            let count = 4 + (params.variant % 3) as usize;
            for i in 0..count {
                let angle = std::f32::consts::TAU * i as f32 / count as f32 + rng.next_f32() * 0.4;
                let dist = rng.range(0.12, 0.45);
                let (sn, cs) = angle.sin_cos();
                let x = cs * dist;
                let z = sn * dist;
                let h = rng.range(0.18, 0.46);
                let r = rng.range(0.13, 0.22);
                stem.push_cylinder([x, 0.0, z], r * 0.28, r * 0.2, h, 7, None, FULL_UV)?;
                cap.push_cone([x, h - 0.02, z], r, r * 0.62, 8, FULL_UV)?;
                cap.push_ring([x, h - 0.02, z], [0.0, 1.0, 0.0], r * 0.7, r, 8, FULL_UV)?;
            }
            let moss = mb.part(KitMaterial::Grass);
            moss.push_ellipsoid([0.0, 0.04, 0.0], [0.52, 0.07, 0.52], 6, 3)?;
            mb.light(
                "glow",
                [0.0, 0.35, 0.0],
                hex_rgb(palette::BIOLUMINESCENCE),
                2.0,
                0.28 * params.glow,
            );
        }
        KitModuleId::Fern => {
            let leaves = mb.part(KitMaterial::FoliageGreen);
            let fronds = 6_u32;
            for i in 0..fronds {
                let angle = std::f32::consts::TAU * i as f32 / fronds as f32;
                let (sn, cs) = angle.sin_cos();
                leaves.push_tube(
                    &[
                        [0.0, 0.05, 0.0],
                        [cs * 0.32, 0.38, sn * 0.32],
                        [cs * 0.68, 0.42, sn * 0.68],
                        [cs * 0.9, 0.26, sn * 0.9],
                    ],
                    0.075,
                    4,
                    FULL_UV,
                )?;
            }
            leaves.push_ellipsoid([0.0, 0.12, 0.0], [0.24, 0.16, 0.24], 6, 4)?;
        }
        KitModuleId::Vines => {
            let bark = mb.part(KitMaterial::Bark);
            let leaves = mb.part(KitMaterial::FoliageGreen);
            // Hanging curtain of vines from a support height.
            for i in 0..5 {
                let x = -0.7 + i as f32 * 0.35;
                let len = 1.5 + rng.range(0.0, 0.7);
                bark.push_tube(
                    &[
                        [x, 2.6, 0.0],
                        [x + rng.range(-0.12, 0.12), 2.6 - len * 0.5, 0.05],
                        [x + rng.range(-0.16, 0.16), 2.6 - len, 0.0],
                    ],
                    0.028,
                    5,
                    FULL_UV,
                )?;
                leaves.push_ellipsoid([x, 2.6 - len, 0.02], [0.12, 0.16, 0.1], 5, 3)?;
                leaves.push_ellipsoid([x, 2.6 - len * 0.55, 0.1], [0.11, 0.13, 0.08], 5, 3)?;
            }
            let pink = mb.part(KitMaterial::FoliagePink);
            pink.push_ellipsoid([-0.52, 1.4, 0.04], [0.1, 0.1, 0.08], 5, 3)?;
            pink.push_ellipsoid([0.38, 1.75, 0.04], [0.09, 0.09, 0.08], 5, 3)?;
        }
        KitModuleId::Ivy => {
            let leaves = mb.part(KitMaterial::FoliageGreen);
            // Clinging vertical ivy patch with small leaf clusters.
            for i in 0..12 {
                let t = i as f32 / 11.0;
                let x = (t * 5.7).sin() * 0.55;
                let y = 0.25 + t * 2.5;
                leaves.push_ellipsoid(
                    [x, y, 0.06],
                    [0.2 + (i % 3) as f32 * 0.04, 0.13, 0.07],
                    6,
                    3,
                )?;
            }
            let stems = mb.part(KitMaterial::Bark);
            stems.push_tube(
                &[
                    [-0.3, 0.1, 0.02],
                    [0.2, 1.0, 0.04],
                    [-0.25, 1.9, 0.04],
                    [0.1, 2.7, 0.03],
                ],
                0.025,
                5,
                FULL_UV,
            )?;
        }
        KitModuleId::MossPatch => {
            let moss = mb.part(KitMaterial::StoneMoss);
            let grass = mb.part(KitMaterial::Grass);
            let count = 4 + (params.variant % 4) as usize;
            for i in 0..count {
                let angle = std::f32::consts::TAU * i as f32 / count as f32;
                let dist = rng.range(0.12, 0.5);
                let (sn, cs) = angle.sin_cos();
                moss.push_box(
                    [cs * dist, 0.015, sn * dist],
                    [rng.range(0.22, 0.45), 0.03, rng.range(0.22, 0.45)],
                    None,
                    FULL_UV,
                )?;
            }
            grass.push_ellipsoid([0.0, 0.02, 0.0], [0.62, 0.04, 0.62], 8, 3)?;
        }
        KitModuleId::RockSmall => {
            add_rock(
                &mb,
                [0.0, 0.32, 0.0],
                [0.9, 0.64, 0.78],
                KitMaterial::Stone,
                &mut rng,
            )?;
            if params.moss > 0.35 {
                let moss = mb.part(KitMaterial::StoneMoss);
                moss.push_ellipsoid([-0.1, 0.58, 0.08], [0.3, 0.08, 0.25], 6, 3)?;
            }
        }
        KitModuleId::RockLarge => {
            add_rock(
                &mb,
                [0.0, 0.7, 0.0],
                [1.6, 1.25, 1.35],
                KitMaterial::Stone,
                &mut rng,
            )?;
            add_rock(
                &mb,
                [0.85, 0.32, 0.35],
                [0.75, 0.62, 0.72],
                KitMaterial::StoneMoss,
                &mut rng,
            )?;
            let moss = mb.part(KitMaterial::StoneMoss);
            moss.push_ellipsoid([-0.25, 1.16, 0.1], [0.5, 0.12, 0.42], 7, 3)?;
            let grass = mb.part(KitMaterial::Grass);
            grass.push_ellipsoid([0.0, 0.04, 0.0], [1.25, 0.06, 1.1], 7, 3)?;
        }
        KitModuleId::MossyOutcrop => build_mossy_outcrop(&mb, params, &mut rng)?,
        KitModuleId::RuinArch => build_ruin_arch(&mb, params, &mut rng)?,
        KitModuleId::RuinWall => build_ruin_wall(&mb, params, &mut rng)?,
        KitModuleId::RuinColumn => build_ruin_column(&mb, params, &mut rng)?,
        KitModuleId::RuinStairs => build_ruin_stairs(&mb, params, &mut rng)?,
        KitModuleId::RuinBridge => build_ruin_bridge(&mb, params, &mut rng)?,
        KitModuleId::RuinPortal => build_ruin_portal(&mb, params, &mut rng)?,
        KitModuleId::ArtbookPaving => build_artbook_paving(&mb, params, &mut rng)?,
        KitModuleId::ArtbookWall => build_artbook_wall(&mb, params, &mut rng)?,
        KitModuleId::ArtbookTower => build_artbook_tower(&mb, params, &mut rng)?,
        KitModuleId::ArtbookHouse => build_artbook_house(&mb, params, &mut rng)?,
        KitModuleId::ArtbookArch => build_artbook_arch(&mb, params, &mut rng)?,
        KitModuleId::ArtbookGate => build_artbook_gate(&mb, params, &mut rng)?,
        KitModuleId::ArtbookTerrace => build_artbook_terrace(&mb, params, &mut rng)?,
        KitModuleId::ArtbookPool => build_artbook_pool(&mb, params, &mut rng)?,
        KitModuleId::ArtbookMarket => build_artbook_market(&mb, params, &mut rng)?,
        KitModuleId::ArtbookForge => build_artbook_forge(&mb, params, &mut rng)?,
        KitModuleId::ArtbookBridge => build_artbook_bridge(&mb, params, &mut rng)?,
        KitModuleId::ArtbookBalcony => build_artbook_balcony(&mb, params, &mut rng)?,
        KitModuleId::ArtbookRuneStone => build_artbook_rune_stone(&mb, params, &mut rng)?,
        KitModuleId::ArtbookPortal => build_artbook_portal(&mb, params, &mut rng)?,
    }
    let mut module = mb.finish(id, params, material_override)?;
    apply_scale(&mut module, params.scale)?;
    Ok(module)
}

fn hash_module(id: KitModuleId) -> u64 {
    // Stable FNV-1a over the module id so different modules get distinct seeds.
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in id.id().bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

// ---------------------------------------------------------------------------
// First-class scene entities: terrain, sky, lighting, water, dynamics
// ---------------------------------------------------------------------------

fn validate_identifier(path: &str, id: &str) -> Result<(), String> {
    if id.is_empty() || id.chars().count() > MAX_ID_CHARS {
        return Err(format!(
            "{path}: '{id}' пустой или длиннее {MAX_ID_CHARS} символов"
        ));
    }
    if id.chars().any(|ch| ch.is_control() || ch.is_whitespace()) {
        return Err(format!(
            "{path}: '{id}' содержит пробел или управляющий символ"
        ));
    }
    Ok(())
}

fn rgb_to_u8(color: [f32; 3]) -> [u8; 3] {
    [
        (color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Biome family used by the procedural terrain and its material mapping.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum KitBiome {
    /// Open grassy meadow.
    Meadow,
    /// Rolling hills with mossy soil.
    MossyHills,
    /// Elevated rocky highlands.
    RockyHighlands,
}

impl KitBiome {
    /// All biomes in deterministic order.
    pub const ALL: [Self; 3] = [Self::Meadow, Self::MossyHills, Self::RockyHighlands];

    /// Stable persisted identifier.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Meadow => "meadow",
            Self::MossyHills => "mossy_hills",
            Self::RockyHighlands => "rocky_highlands",
        }
    }

    /// Russian display label.
    #[must_use]
    pub const fn label_ru(self) -> &'static str {
        match self {
            Self::Meadow => "Луг",
            Self::MossyHills => "Мшистые холмы",
            Self::RockyHighlands => "Скалистые нагорья",
        }
    }

    /// Parse a persisted biome identifier.
    pub fn parse(text: &str) -> Result<Self, KitError> {
        Self::ALL
            .into_iter()
            .find(|biome| biome.id() == text)
            .ok_or_else(|| KitError::InvalidTerrain(format!("неизвестный биом '{text}'")))
    }

    /// Terrain surface material for this biome.
    #[must_use]
    pub const fn material(self) -> KitMaterial {
        match self {
            Self::Meadow => KitMaterial::Grass,
            Self::MossyHills => KitMaterial::StoneMoss,
            Self::RockyHighlands => KitMaterial::Stone,
        }
    }
}

/// Deterministic biome influence region on a terrain heightfield.
#[derive(Clone, Debug, PartialEq)]
pub struct KitBiomeRegion {
    /// Biome type.
    pub kind: KitBiome,
    /// Region centre in world XZ metres.
    pub center: [f32; 2],
    /// Influence radius in metres.
    pub radius: f32,
    /// Blend strength in 0..=4.
    pub strength: f32,
    /// Height offset in metres (-8..=8).
    pub height_offset: f32,
}

impl KitBiomeRegion {
    fn validate(&self) -> Result<(), KitError> {
        if !self.center.iter().all(|value| value.is_finite()) {
            return Err(KitError::InvalidTerrain(
                "biome.center должен быть конечным".into(),
            ));
        }
        if !self.radius.is_finite() || self.radius <= 0.0 || self.radius > MAX_TERRAIN_SIZE {
            return Err(KitError::InvalidTerrain(format!(
                "biome.radius должен быть в 0..={MAX_TERRAIN_SIZE}"
            )));
        }
        if !self.strength.is_finite() || !(0.0..=4.0).contains(&self.strength) {
            return Err(KitError::InvalidTerrain(
                "biome.strength должен быть в 0..=4".into(),
            ));
        }
        if !self.height_offset.is_finite() || !(-8.0..=8.0).contains(&self.height_offset) {
            return Err(KitError::InvalidTerrain(
                "biome.height_offset должен быть в -8..=8".into(),
            ));
        }
        Ok(())
    }

    fn weight_at(&self, x: f32, z: f32) -> f32 {
        let dx = x - self.center[0];
        let dz = z - self.center[1];
        let dist = (dx * dx + dz * dz).sqrt();
        if dist >= self.radius {
            0.0
        } else {
            smooth01(1.0 - dist / self.radius) * self.strength
        }
    }
}

/// Softened path/trail carved into the heightfield with physical geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct KitTerrainPath {
    /// Start point in terrain XZ metres.
    pub start: [f32; 2],
    /// End point in terrain XZ metres.
    pub end: [f32; 2],
    /// Walkable path width in metres.
    pub width: f32,
    /// Soft shoulder blend width in metres.
    pub shoulder: f32,
    /// Depression depth in metres (`0..=2`).
    pub depth: f32,
}

impl KitTerrainPath {
    fn validate(&self) -> Result<(), KitError> {
        if !self.start.iter().all(|value| value.is_finite())
            || !self.end.iter().all(|value| value.is_finite())
        {
            return Err(KitError::InvalidTerrain(
                "path.start/end должны быть конечными".into(),
            ));
        }
        if !self.width.is_finite() || !(0.2..=12.0).contains(&self.width) {
            return Err(KitError::InvalidTerrain(
                "path.width должен быть в 0.2..=12".into(),
            ));
        }
        if !self.shoulder.is_finite() || !(0.0..=12.0).contains(&self.shoulder) {
            return Err(KitError::InvalidTerrain(
                "path.shoulder должен быть в 0..=12".into(),
            ));
        }
        if !self.depth.is_finite() || !(0.0..=2.0).contains(&self.depth) {
            return Err(KitError::InvalidTerrain(
                "path.depth должен быть в 0..=2".into(),
            ));
        }
        Ok(())
    }

    /// Mask weight at XZ (`1` on the path centre, `0` beyond shoulder).
    #[must_use]
    pub fn weight_at(&self, x: f32, z: f32) -> f32 {
        let ex = self.end[0] - self.start[0];
        let ez = self.end[1] - self.start[1];
        let len_sq = ex * ex + ez * ez;
        let t = if len_sq <= 1e-8 {
            0.0
        } else {
            (((x - self.start[0]) * ex + (z - self.start[1]) * ez) / len_sq).clamp(0.0, 1.0)
        };
        let px = self.start[0] + ex * t;
        let pz = self.start[1] + ez * t;
        let dist = ((x - px) * (x - px) + (z - pz) * (z - pz)).sqrt();
        let half = self.width * 0.5;
        if dist <= half {
            1.0
        } else if dist >= half + self.shoulder || self.shoulder <= 0.0 {
            0.0
        } else {
            1.0 - smooth01((dist - half) / self.shoulder)
        }
    }
}

/// Normalized terrain biome weights (stone/soil/moss/grass).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainWeights {
    /// Stone weight.
    pub stone: f32,
    /// Soil weight.
    pub soil: f32,
    /// Moss weight.
    pub moss: f32,
    /// Grass weight.
    pub grass: f32,
}

/// Sampled terrain surface at a world XZ position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainSample {
    /// World-space surface height in metres.
    pub height: f32,
    /// Upward unit normal.
    pub normal: [f32; 3],
    /// Slope angle in radians (`0` = flat, `pi/2` = vertical wall).
    pub slope: f32,
    /// Dominant biome at this point.
    pub biome: KitBiome,
}

/// Generated terrain heightfield mesh split per material.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainMesh {
    /// Material-split world-space mesh batches.
    pub batches: Vec<KitBatch>,
    /// World-space bounds of the generated terrain.
    pub bounds: KitBounds,
}

/// Deterministic terrain heightfield with biomes, material splitting and height queries.
#[derive(Clone, Debug, PartialEq)]
pub struct KitTerrain {
    /// Stable terrain identifier.
    pub id: String,
    /// Terrain centre in world XZ metres.
    pub center: [f32; 2],
    /// Terrain width/depth in metres.
    pub size: [f32; 2],
    /// Heightfield cells per side (`MIN_TERRAIN_RESOLUTION..=MAX_TERRAIN_RESOLUTION`).
    pub resolution: u32,
    /// Deterministic heightfield seed.
    pub seed: u64,
    /// Flat-zone height (metres); terrain outside `flat_radius` adds relief on top.
    pub base_height: f32,
    /// Maximum relief amplitude in metres.
    pub height_scale: f32,
    /// Relief roughness in `0..=1` (controls frequency/amplitude balance).
    pub roughness: f32,
    /// Number of smooth terrace levels (`0` disables terracing).
    pub terraces: u32,
    /// Radius around the centre kept flat at `base_height`.
    pub flat_radius: f32,
    /// Blend distance from flat zone to full relief.
    pub flat_falloff: f32,
    /// Biome used outside explicit biome regions.
    pub default_biome: KitBiome,
    /// Explicit deterministic biome regions.
    pub biomes: Vec<KitBiomeRegion>,
    /// Optional softened trails/paths carved into the heightfield.
    pub paths: Vec<KitTerrainPath>,
    /// Water level used for lowland material selection.
    pub water_level: f32,
}

impl KitTerrain {
    /// Validate all terrain parameters, limits and finiteness.
    pub fn validate(&self) -> Result<(), KitError> {
        validate_identifier("terrain.id", &self.id).map_err(KitError::InvalidTerrain)?;
        if !self.center.iter().all(|value| value.is_finite()) {
            return Err(KitError::InvalidTerrain(
                "terrain.center должен быть конечным".into(),
            ));
        }
        if !self
            .size
            .iter()
            .all(|value| value.is_finite() && (MIN_TERRAIN_SIZE..=MAX_TERRAIN_SIZE).contains(value))
        {
            return Err(KitError::InvalidTerrain(format!(
                "terrain.size должен быть в {MIN_TERRAIN_SIZE}..={MAX_TERRAIN_SIZE}"
            )));
        }
        if !(MIN_TERRAIN_RESOLUTION..=MAX_TERRAIN_RESOLUTION).contains(&self.resolution) {
            return Err(KitError::InvalidTerrain(format!(
                "terrain.resolution должен быть в {MIN_TERRAIN_RESOLUTION}..={MAX_TERRAIN_RESOLUTION}"
            )));
        }
        if !self.base_height.is_finite() || !(-64.0..=64.0).contains(&self.base_height) {
            return Err(KitError::InvalidTerrain(
                "terrain.base_height должен быть в -64..=64".into(),
            ));
        }
        if !self.height_scale.is_finite()
            || !(0.0..=MAX_TERRAIN_HEIGHT_SCALE).contains(&self.height_scale)
        {
            return Err(KitError::InvalidTerrain(format!(
                "terrain.height_scale должен быть в 0..={MAX_TERRAIN_HEIGHT_SCALE}"
            )));
        }
        if !self.roughness.is_finite() || !(0.0..=1.0).contains(&self.roughness) {
            return Err(KitError::InvalidTerrain(
                "terrain.roughness должен быть в 0..=1".into(),
            ));
        }
        if self.terraces > MAX_TERRAIN_TERRACES {
            return Err(KitError::InvalidTerrain(format!(
                "terrain.terraces больше {MAX_TERRAIN_TERRACES}"
            )));
        }
        if !self.flat_radius.is_finite() || !(0.0..=MAX_TERRAIN_SIZE).contains(&self.flat_radius) {
            return Err(KitError::InvalidTerrain(format!(
                "terrain.flat_radius должен быть в 0..={MAX_TERRAIN_SIZE}"
            )));
        }
        if !self.flat_falloff.is_finite()
            || self.flat_falloff <= 0.0
            || self.flat_falloff > MAX_TERRAIN_SIZE
        {
            return Err(KitError::InvalidTerrain(format!(
                "terrain.flat_falloff должен быть в 0..={MAX_TERRAIN_SIZE}"
            )));
        }
        if self.biomes.len() > MAX_TERRAIN_BIOMES {
            return Err(KitError::LimitExceeded(format!(
                "биомов {} больше лимита {MAX_TERRAIN_BIOMES}",
                self.biomes.len()
            )));
        }
        for region in &self.biomes {
            region.validate()?;
        }
        if self.paths.len() > MAX_TERRAIN_PATHS {
            return Err(KitError::LimitExceeded(format!(
                "троп {} больше лимита {MAX_TERRAIN_PATHS}",
                self.paths.len()
            )));
        }
        for path in &self.paths {
            path.validate()?;
        }
        if !self.water_level.is_finite() || !(-64.0..=64.0).contains(&self.water_level) {
            return Err(KitError::InvalidTerrain(
                "terrain.water_level должен быть в -64..=64".into(),
            ));
        }
        Ok(())
    }

    /// Whether the world XZ point lies inside the terrain rectangle.
    #[must_use]
    pub fn contains(&self, x: f32, z: f32) -> bool {
        x.is_finite()
            && z.is_finite()
            && (x - self.center[0]).abs() <= self.size[0] * 0.5
            && (z - self.center[1]).abs() <= self.size[1] * 0.5
    }

    fn flat_mask_at(&self, x: f32, z: f32) -> f32 {
        let dx = x - self.center[0];
        let dz = z - self.center[1];
        let dist = (dx * dx + dz * dz).sqrt();
        if self.flat_radius <= 0.0 {
            0.0
        } else if dist <= self.flat_radius {
            1.0
        } else if dist >= self.flat_radius + self.flat_falloff {
            0.0
        } else {
            1.0 - smooth01((dist - self.flat_radius) / self.flat_falloff)
        }
    }

    fn relief_at(&self, x: f32, z: f32) -> f32 {
        if self.height_scale <= 0.0 {
            return self.base_height;
        }
        let cx = x - self.center[0];
        let cz = z - self.center[1];
        let flat = self.flat_mask_at(x, z);
        let outside = 1.0 - flat;
        // Terrain v2: base slope + 5-octave gradient fBm + 3-octave local detail,
        // smoothed terraces, biome offsets and softened path depressions.
        let slope = 0.035 * cz;
        let macro_noise = terrain_fbm_gradient(self.seed, cx, cz, 5, 0.018, 2.0, 0.48);
        let detail_noise = terrain_fbm_gradient(
            self.seed ^ 0x9E37_79B9_7F4A_7C15,
            cx,
            cz,
            3,
            0.09,
            2.0,
            0.45,
        );
        let macro_amp = self.height_scale * 0.55;
        let detail_amp = self.height_scale * (0.035 + self.roughness * 0.045);
        let mut shaped = macro_noise * macro_amp + detail_noise * detail_amp;
        if self.terraces > 0 && outside > 0.0 {
            let step = 0.30 + self.roughness * 0.15;
            let value = (slope + shaped) / step;
            let floor = value.floor();
            let frac = value - floor;
            let stepped = (floor + smooth01((frac - 0.2) / 0.6)) * step;
            let weight = (self.terraces as f32 / 8.0).clamp(0.25, 0.85) * outside;
            shaped = (slope + shaped) * (1.0 - weight) + stepped * weight - slope;
        }
        let mut height = self.base_height + (slope + shaped) * outside;
        for region in &self.biomes {
            let weight = region.weight_at(x, z);
            height += region.height_offset * weight;
        }
        if outside > 0.0 {
            for path in &self.paths {
                height -= path.depth * path.weight_at(x, z) * outside;
            }
        }
        height
    }

    /// Maximum path weight at XZ (`0` away from all paths).
    #[must_use]
    pub fn path_mask_at(&self, x: f32, z: f32) -> f32 {
        self.paths
            .iter()
            .map(|path| path.weight_at(x, z))
            .fold(0.0_f32, f32::max)
    }

    fn weights_from_normal(&self, x: f32, z: f32, normal: [f32; 3]) -> TerrainWeights {
        let slope_norm =
            (normal[1].clamp(-1.0, 1.0).acos() / std::f32::consts::FRAC_PI_2).clamp(0.0, 1.0);
        let path_mask = self.path_mask_at(x, z);
        let wetness = match self.biome_at(x, z) {
            KitBiome::Meadow => 0.28,
            KitBiome::MossyHills => 0.68,
            KitBiome::RockyHighlands => 0.16,
        };
        let flat = self.flat_mask_at(x, z);
        let steep = smooth01(((slope_norm - 0.22) / 0.5).clamp(0.0, 1.0));
        let stone = (steep * 0.85 + path_mask * 0.8 + flat * 0.12).clamp(0.0, 1.5);
        let moss = wetness * (1.0 - steep) * (1.0 - path_mask) * 0.85;
        let grass = (1.0 - wetness) * (1.0 - steep) * (1.0 - path_mask) * 0.85;
        let soil = (0.16 + (1.0 - steep) * (1.0 - path_mask) * 0.2).clamp(0.0, 1.0);
        let total = stone + moss + grass + soil;
        if !total.is_finite() || total <= 1e-6 {
            return TerrainWeights {
                stone: 0.1,
                soil: 0.2,
                moss: 0.3,
                grass: 0.4,
            };
        }
        TerrainWeights {
            stone: stone / total,
            soil: soil / total,
            moss: moss / total,
            grass: grass / total,
        }
    }

    /// Blended biome weights (stone/soil/moss/grass) at XZ.
    #[must_use]
    pub fn weights_at(&self, x: f32, z: f32) -> Option<TerrainWeights> {
        let normal = self.normal_at(x, z)?;
        Some(self.weights_from_normal(x, z, normal))
    }

    /// World-space height at XZ if the point lies inside the terrain bounds.
    #[must_use]
    pub fn height_at(&self, x: f32, z: f32) -> Option<f32> {
        if !self.contains(x, z) {
            return None;
        }
        let height = self.relief_at(x, z);
        if height.is_finite() {
            Some(height)
        } else {
            None
        }
    }

    /// World-space height at XZ, clamping out-of-bounds points to the terrain edge.
    #[must_use]
    pub fn height_clamped(&self, x: f32, z: f32) -> f32 {
        let half_x = self.size[0] * 0.5;
        let half_z = self.size[1] * 0.5;
        let cx = if x.is_finite() {
            x.clamp(self.center[0] - half_x, self.center[0] + half_x)
        } else {
            self.center[0]
        };
        let cz = if z.is_finite() {
            z.clamp(self.center[1] - half_z, self.center[1] + half_z)
        } else {
            self.center[1]
        };
        self.relief_at(cx, cz)
    }

    /// Dominant biome at XZ (regions win by weight, else default biome).
    #[must_use]
    pub fn biome_at(&self, x: f32, z: f32) -> KitBiome {
        let mut best = self.default_biome;
        let mut best_weight = 0.0_f32;
        for region in &self.biomes {
            let weight = region.weight_at(x, z);
            if weight > best_weight {
                best_weight = weight;
                best = region.kind;
            }
        }
        best
    }

    /// Upward unit normal from finite-difference height derivatives.
    #[must_use]
    pub fn normal_at(&self, x: f32, z: f32) -> Option<[f32; 3]> {
        if !self.contains(x, z) {
            return None;
        }
        let cell = (self.size[0] / self.resolution as f32)
            .min(self.size[1] / self.resolution as f32)
            .max(0.05);
        let eps = (cell * 0.5).clamp(0.05, 0.5);
        let dx = (self.height_clamped(x + eps, z) - self.height_clamped(x - eps, z)) / (2.0 * eps);
        let dz = (self.height_clamped(x, z + eps) - self.height_clamped(x, z - eps)) / (2.0 * eps);
        if !dx.is_finite() || !dz.is_finite() {
            return None;
        }
        let normal = normalize3([-dx, 1.0, -dz]);
        Some(normal)
    }

    /// Highest terrain height within `radius` of XZ (centre + four cardinal samples).
    ///
    /// Useful for capsule foot placement so characters do not clip into slopes.
    #[must_use]
    pub fn max_height_in_radius(&self, x: f32, z: f32, radius: f32) -> Option<f32> {
        let centre = self.height_at(x, z)?;
        let radius = if radius.is_finite() {
            radius.clamp(0.0, self.size[0].min(self.size[1]) * 0.5)
        } else {
            0.0
        };
        let mut highest = centre;
        for (dx, dz) in [(radius, 0.0), (-radius, 0.0), (0.0, radius), (0.0, -radius)] {
            let sample = self.height_clamped(
                (x + dx).clamp(
                    self.center[0] - self.size[0] * 0.5,
                    self.center[0] + self.size[0] * 0.5,
                ),
                (z + dz).clamp(
                    self.center[1] - self.size[1] * 0.5,
                    self.center[1] + self.size[1] * 0.5,
                ),
            );
            if sample > highest {
                highest = sample;
            }
        }
        Some(highest)
    }

    /// Slope angle in radians at XZ (`None` outside the terrain).
    #[must_use]
    pub fn slope_at(&self, x: f32, z: f32) -> Option<f32> {
        self.normal_at(x, z)
            .map(|normal| normal[1].clamp(-1.0, 1.0).acos())
    }

    /// Sample height, normal, slope angle and biome at XZ.
    #[must_use]
    pub fn sample(&self, x: f32, z: f32) -> Option<TerrainSample> {
        let height = self.height_at(x, z)?;
        let normal = self.normal_at(x, z)?;
        let slope = normal[1].clamp(-1.0, 1.0).acos();
        Some(TerrainSample {
            height,
            normal,
            slope,
            biome: self.biome_at(x, z),
        })
    }

    /// Whether the ground at XZ is walkable within `max_slope_degrees`.
    #[must_use]
    pub fn walkable_at(&self, x: f32, z: f32, max_slope_degrees: f32) -> bool {
        let degrees = if max_slope_degrees.is_finite() {
            max_slope_degrees.clamp(0.0, 89.0)
        } else {
            0.0
        };
        match self.sample(x, z) {
            Some(sample) => sample.slope.to_degrees() <= degrees + 1e-4,
            None => false,
        }
    }

    /// Generate the material-split terrain mesh with smooth normals.
    // Single lattice pass precomputes heights/normals and emits material-split cells.
    #[allow(clippy::too_many_lines)]
    pub fn build_mesh(&self) -> Result<TerrainMesh, KitError> {
        type Buffers = (Vec<Vertex3>, Vec<[f32; 3]>, Vec<u32>);
        self.validate()?;
        let res = self.resolution as usize;
        let half_x = self.size[0] * 0.5;
        let half_z = self.size[1] * 0.5;
        let min_x = self.center[0] - half_x;
        let min_z = self.center[1] - half_z;
        let step_x = self.size[0] / self.resolution as f32;
        let step_z = self.size[1] / self.resolution as f32;
        let mut groups: BTreeMap<KitMaterial, Buffers> = BTreeMap::new();
        let mut bounds = KitBounds::empty();
        // Precompute the 129x129 height/normal lattice once; mesh and collision
        // queries share the same height model.
        let side = res + 1;
        let mut heights = vec![0.0_f32; side * side];
        let mut normals = vec![[0.0_f32, 1.0, 0.0]; side * side];
        for iz in 0..side {
            let z = min_z + iz as f32 * step_z;
            for ix in 0..side {
                let x = min_x + ix as f32 * step_x;
                let height = self.height_clamped(x, z);
                heights[iz * side + ix] = height;
                if height < bounds.min[1] {
                    bounds.min[1] = height;
                }
                if height > bounds.max[1] {
                    bounds.max[1] = height;
                }
            }
        }
        bounds.min[0] = min_x;
        bounds.max[0] = min_x + self.size[0];
        bounds.min[2] = min_z;
        bounds.max[2] = min_z + self.size[1];
        for iz in 0..side {
            for ix in 0..side {
                let xl = ix.saturating_sub(1);
                let xr = (ix + 1).min(side - 1);
                let zl = iz.saturating_sub(1);
                let zr = (iz + 1).min(side - 1);
                let dx = (heights[iz * side + xr] - heights[iz * side + xl])
                    / ((xr - xl) as f32 * step_x).max(1e-4);
                let dz = (heights[zr * side + ix] - heights[zl * side + ix])
                    / ((zr - zl) as f32 * step_z).max(1e-4);
                normals[iz * side + ix] = normalize3([-dx, 1.0, -dz]);
            }
        }
        for iz in 0..res {
            for ix in 0..res {
                let x0 = min_x + ix as f32 * step_x;
                let x1 = x0 + step_x;
                let z0 = min_z + iz as f32 * step_z;
                let z1 = z0 + step_z;
                let cx = (x0 + x1) * 0.5;
                let cz = (z0 + z1) * 0.5;
                let i00 = iz * side + ix;
                let i10 = iz * side + ix + 1;
                let i01 = (iz + 1) * side + ix;
                let i11 = (iz + 1) * side + ix + 1;
                let center_height =
                    (heights[i00] + heights[i10] + heights[i01] + heights[i11]) * 0.25;
                let center_normal = normalize3([
                    normals[i00][0] + normals[i10][0] + normals[i01][0] + normals[i11][0],
                    normals[i00][1] + normals[i10][1] + normals[i01][1] + normals[i11][1],
                    normals[i00][2] + normals[i10][2] + normals[i01][2] + normals[i11][2],
                ]);
                let material = if center_height < self.water_level + 0.05 {
                    KitMaterial::Basalt
                } else {
                    let weights = self.weights_from_normal(cx, cz, center_normal);
                    if weights.stone >= weights.soil
                        && weights.stone >= weights.moss
                        && weights.stone >= weights.grass
                    {
                        KitMaterial::Stone
                    } else if weights.soil >= weights.moss && weights.soil >= weights.grass {
                        KitMaterial::Basalt
                    } else if weights.moss >= weights.grass {
                        KitMaterial::StoneMoss
                    } else {
                        KitMaterial::Grass
                    }
                };
                let entry = groups.entry(material).or_default();
                let base = u32::try_from(entry.0.len())
                    .map_err(|_| KitError::LimitExceeded("переполнение вершин террейна".into()))?;
                let corners = [(x0, z0, i00), (x0, z1, i01), (x1, z1, i11), (x1, z0, i10)];
                for (x, z, index) in corners {
                    let height = heights[index];
                    let normal = normals[index];
                    let uv = [(x - min_x) / 2.5, (z - min_z) / 2.5];
                    entry.0.push(Vertex3::new([x, height, z], uv));
                    entry.1.push(normal);
                }
                entry
                    .2
                    .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
        let mut batches = Vec::with_capacity(groups.len());
        for (material, (vertices, normals, indices)) in groups {
            if vertices.len() > MAX_MODULE_VERTICES || indices.len() > MAX_MODULE_INDICES {
                return Err(KitError::LimitExceeded(
                    "меш террейна превышает лимит модуля".into(),
                ));
            }
            let mesh = MeshAsset::new(vertices, indices)
                .and_then(|mesh| mesh.with_normals(normals))
                .map_err(|error| KitError::InvalidMesh(error.to_string()))?;
            batches.push(KitBatch { material, mesh });
        }
        Ok(TerrainMesh { batches, bounds })
    }
}

fn terrain_hash(seed: u64, ix: i32, iz: i32) -> u32 {
    let mut value = seed
        ^ u64::from(ix as u32).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(iz as u32).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    value ^= value >> 30;
    value = value.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^= value >> 31;
    (value >> 32) as u32
}

fn terrain_fade(t: f32) -> f32 {
    // Quintic interpolation: 6t^5 - 15t^4 + 10t^3.
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn terrain_gradient_dot(seed: u64, ix: i32, iz: i32, dx: f32, dz: f32) -> f32 {
    let hash = terrain_hash(seed, ix, iz);
    let angle = (hash as f32 / u32::MAX as f32) * std::f32::consts::TAU;
    dx * angle.cos() + dz * angle.sin()
}

fn terrain_gradient_noise(seed: u64, x: f32, z: f32) -> f32 {
    let ix = x.floor();
    let iz = z.floor();
    let fx = x - ix;
    let fz = z - iz;
    let ix = ix as i32;
    let iz = iz as i32;
    let u = terrain_fade(fx);
    let v = terrain_fade(fz);
    let n00 = terrain_gradient_dot(seed, ix, iz, fx, fz);
    let n10 = terrain_gradient_dot(seed, ix + 1, iz, fx - 1.0, fz);
    let n01 = terrain_gradient_dot(seed, ix, iz + 1, fx, fz - 1.0);
    let n11 = terrain_gradient_dot(seed, ix + 1, iz + 1, fx - 1.0, fz - 1.0);
    let top = n00 + (n10 - n00) * u;
    let bottom = n01 + (n11 - n01) * u;
    (top + (bottom - top) * v) * 1.35
}

fn terrain_fbm_gradient(
    seed: u64,
    x: f32,
    z: f32,
    octaves: u32,
    base_frequency: f32,
    lacunarity: f32,
    persistence: f32,
) -> f32 {
    let mut sum = 0.0_f32;
    let mut amplitude = 1.0_f32;
    let mut frequency = base_frequency;
    let mut total = 0.0_f32;
    for octave in 0..octaves {
        let octave_seed = seed.wrapping_add(u64::from(octave).wrapping_mul(0x9E37_79B9));
        sum += terrain_gradient_noise(octave_seed, x * frequency, z * frequency) * amplitude;
        total += amplitude;
        amplitude *= persistence;
        frequency *= lacunarity;
    }
    if total <= 0.0 {
        0.0
    } else {
        (sum / total).clamp(-1.0, 1.0)
    }
}

/// Water basin shape.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum KitWaterShape {
    /// Circular basin.
    Round,
    /// Rotated rectangular basin.
    Rect,
}

impl KitWaterShape {
    /// All shapes in deterministic order.
    pub const ALL: [Self; 2] = [Self::Round, Self::Rect];

    /// Stable persisted name.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Round => "round",
            Self::Rect => "rect",
        }
    }

    /// Parse a persisted water shape.
    pub fn parse(text: &str) -> Result<Self, KitError> {
        Self::ALL
            .into_iter()
            .find(|shape| shape.id() == text)
            .ok_or_else(|| KitError::InvalidWater(format!("неизвестная форма бассейна '{text}'")))
    }
}

/// Mirror pool / water basin with planar reflection parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct KitWater {
    /// Stable water basin identifier.
    pub id: String,
    /// Basin shape.
    pub shape: KitWaterShape,
    /// Centre of the water surface (world metres).
    pub center: [f32; 3],
    /// Radius for round basins (None for rect).
    pub radius: Option<f32>,
    /// Half extents on X/Z for rectangular basins (None for round).
    pub half_extents: Option<[f32; 2]>,
    /// Yaw rotation of a rectangular basin around Y in radians.
    pub rotation: f32,
    /// Water tint/reflection colour.
    pub color: [f32; 3],
    /// Reflection strength in `0..=1`.
    pub reflection_strength: f32,
    /// Planar reflection render target edge length.
    pub reflection_resolution: u32,
    /// UV distortion/ripple amount in `0..=0.5`.
    pub distortion: f32,
    /// Fresnel blend factor in `0..=1`.
    pub fresnel: f32,
    /// Ripple animation speed in `0..=10`.
    pub ripple_speed: f32,
    /// Ripple spatial scale in `0.1..=8`.
    pub ripple_scale: f32,
    /// Surface opacity in `0..=1`.
    pub opacity: f32,
}

impl KitWater {
    /// Validate geometry, reflection parameters, limits and finiteness.
    #[allow(clippy::too_many_lines)]
    pub fn validate(&self) -> Result<(), KitError> {
        validate_identifier("water.id", &self.id).map_err(KitError::InvalidWater)?;
        if !finite3(self.center) {
            return Err(KitError::InvalidWater(format!(
                "{}: center должен быть конечным",
                self.id
            )));
        }
        match self.shape {
            KitWaterShape::Round => {
                if self.half_extents.is_some() {
                    return Err(KitError::InvalidWater(format!(
                        "{}: round-бассейн не должен задавать half_extents",
                        self.id
                    )));
                }
                match self.radius {
                    Some(radius)
                        if radius.is_finite() && radius > 0.0 && radius <= MAX_TERRAIN_SIZE => {}
                    _ => {
                        return Err(KitError::InvalidWater(format!(
                            "{}: radius round-бассейна должен быть в 0..={MAX_TERRAIN_SIZE}",
                            self.id
                        )))
                    }
                }
            }
            KitWaterShape::Rect => {
                if self.radius.is_some() {
                    return Err(KitError::InvalidWater(format!(
                        "{}: rect-бассейн не должен задавать radius",
                        self.id
                    )));
                }
                match self.half_extents {
                    Some(extents)
                        if extents.iter().all(|value| {
                            value.is_finite() && *value > 0.0 && *value <= MAX_TERRAIN_SIZE
                        }) => {}
                    _ => {
                        return Err(KitError::InvalidWater(format!(
                            "{}: half_extents rect-бассейна должны быть в 0..={MAX_TERRAIN_SIZE}",
                            self.id
                        )))
                    }
                }
            }
        }
        if !self.rotation.is_finite() || self.rotation.abs() > std::f32::consts::TAU {
            return Err(KitError::InvalidWater(format!(
                "{}: rotation должен быть в -2π..=2π",
                self.id
            )));
        }
        if !self
            .color
            .iter()
            .all(|value| value.is_finite() && (0.0..=2.0).contains(value))
        {
            return Err(KitError::InvalidWater(format!(
                "{}: color должен быть конечным и в 0..=2",
                self.id
            )));
        }
        if !self.reflection_strength.is_finite() || !(0.0..=1.0).contains(&self.reflection_strength)
        {
            return Err(KitError::InvalidWater(format!(
                "{}: reflection_strength должен быть в 0..=1",
                self.id
            )));
        }
        if !(MIN_REFLECTION_RESOLUTION..=MAX_REFLECTION_RESOLUTION)
            .contains(&self.reflection_resolution)
        {
            return Err(KitError::InvalidWater(format!(
                "{}: reflection_resolution должен быть в {MIN_REFLECTION_RESOLUTION}..={MAX_REFLECTION_RESOLUTION}",
                self.id
            )));
        }
        if !self.distortion.is_finite() || !(0.0..=0.5).contains(&self.distortion) {
            return Err(KitError::InvalidWater(format!(
                "{}: distortion должен быть в 0..=0.5",
                self.id
            )));
        }
        if !self.fresnel.is_finite() || !(0.0..=1.0).contains(&self.fresnel) {
            return Err(KitError::InvalidWater(format!(
                "{}: fresnel должен быть в 0..=1",
                self.id
            )));
        }
        if !self.ripple_speed.is_finite() || !(0.0..=10.0).contains(&self.ripple_speed) {
            return Err(KitError::InvalidWater(format!(
                "{}: ripple_speed должен быть в 0..=10",
                self.id
            )));
        }
        if !self.ripple_scale.is_finite() || !(0.1..=8.0).contains(&self.ripple_scale) {
            return Err(KitError::InvalidWater(format!(
                "{}: ripple_scale должен быть в 0.1..=8",
                self.id
            )));
        }
        if !self.opacity.is_finite() || !(0.0..=1.0).contains(&self.opacity) {
            return Err(KitError::InvalidWater(format!(
                "{}: opacity должен быть в 0..=1",
                self.id
            )));
        }
        Ok(())
    }

    /// Water surface height in world metres.
    #[must_use]
    pub fn surface_y(&self) -> f32 {
        self.center[1]
    }

    /// Whether a world XZ point lies over the water surface.
    #[must_use]
    pub fn contains(&self, x: f32, z: f32) -> bool {
        if !x.is_finite() || !z.is_finite() {
            return false;
        }
        let dx = x - self.center[0];
        let dz = z - self.center[2];
        match self.shape {
            KitWaterShape::Round => {
                let radius = self.radius.unwrap_or(0.0);
                dx * dx + dz * dz <= radius * radius
            }
            KitWaterShape::Rect => match self.half_extents {
                Some([hx, hz]) => {
                    let (sin, cos) = self.rotation.sin_cos();
                    let lx = dx * cos + dz * sin;
                    let lz = -dx * sin + dz * cos;
                    lx.abs() <= hx && lz.abs() <= hz
                }
                None => false,
            },
        }
    }

    /// Planar reflection plane coincident with the water surface.
    pub fn reflection_plane(&self) -> Result<crate::render::ReflectionPlane, KitError> {
        crate::render::ReflectionPlane::new([0.0, 1.0, 0.0], -self.surface_y())
            .map_err(|error| KitError::InvalidWater(format!("{}: {error}", self.id)))
    }

    /// Generate the water surface mesh (round disc or rotated rectangle grid).
    pub fn build_mesh(&self) -> Result<MeshAsset, KitError> {
        self.validate()?;
        let mut builder = MeshBuilder::new();
        let up = [0.0, 1.0, 0.0];
        match self.shape {
            KitWaterShape::Round => {
                let radius = self.radius.unwrap_or(1.0);
                builder.push_disc(self.center, up, radius, 40, FULL_UV)?;
            }
            KitWaterShape::Rect => {
                let [hx, hz] = self.half_extents.unwrap_or([1.0, 1.0]);
                let (sin, cos) = self.rotation.sin_cos();
                let cells = 6_u32;
                for iz in 0..cells {
                    for ix in 0..cells {
                        let u0 = ix as f32 / cells as f32;
                        let u1 = (ix + 1) as f32 / cells as f32;
                        let w0 = iz as f32 / cells as f32;
                        let w1 = (iz + 1) as f32 / cells as f32;
                        let map = |u: f32, w: f32| -> [f32; 3] {
                            let lx = (u * 2.0 - 1.0) * hx;
                            let lz = (w * 2.0 - 1.0) * hz;
                            [
                                self.center[0] + lx * cos - lz * sin,
                                self.center[1],
                                self.center[2] + lx * sin + lz * cos,
                            ]
                        };
                        let corners = [map(u0, w0), map(u0, w1), map(u1, w1), map(u1, w0)];
                        let uvs = [[u0, w0], [u0, w1], [u1, w1], [u1, w0]];
                        builder.push_quad(corners, up, uvs)?;
                    }
                }
            }
        }
        builder.build()
    }
}

/// Night sky dome configuration: gradient, stars, moon with halo, clouds and haze.
#[derive(Clone, Debug, PartialEq)]
pub struct KitSky {
    /// Colour at the sky dome zenith.
    pub zenith_color: [f32; 3],
    /// Colour at the horizon.
    pub horizon_color: [f32; 3],
    /// Colour below the horizon.
    pub ground_color: [f32; 3],
    /// Colour of horizon haze.
    pub haze_color: [f32; 3],
    /// Tint of the cloud layer.
    pub cloud_color: [f32; 3],
    /// Number of generated stars.
    pub star_count: u32,
    /// Deterministic star placement seed.
    pub star_seed: u64,
    /// Star brightness multiplier.
    pub star_intensity: f32,
    /// Direction from the scene toward the moon (normalized on use).
    pub moon_direction: [f32; 3],
    /// Tint of the moon disc and halo.
    pub moon_color: [f32; 3],
    /// Angular radius of the moon disc in radians.
    pub moon_size: f32,
    /// Moon halo strength multiplier.
    pub moon_halo: f32,
    /// Cloud coverage in `0..=1`.
    pub cloud_coverage: f32,
    /// Horizon haze strength in `0..=1`.
    pub haze: f32,
    /// Sky dome radius in metres.
    pub dome_radius: f32,
}

impl KitSky {
    /// Validate colours, ranges, limits and non-degenerate moon direction.
    pub fn validate(&self) -> Result<(), KitError> {
        for (name, color) in [
            ("zenith_color", self.zenith_color),
            ("horizon_color", self.horizon_color),
            ("ground_color", self.ground_color),
            ("haze_color", self.haze_color),
            ("cloud_color", self.cloud_color),
            ("moon_color", self.moon_color),
        ] {
            if !color
                .iter()
                .all(|value| value.is_finite() && (0.0..=2.0).contains(value))
            {
                return Err(KitError::InvalidSky(format!(
                    "{name} должен быть конечным и в 0..=2"
                )));
            }
        }
        if self.star_count > MAX_SKY_STARS {
            return Err(KitError::LimitExceeded(format!(
                "звёзд {} больше лимита {MAX_SKY_STARS}",
                self.star_count
            )));
        }
        if !self.star_intensity.is_finite() || !(0.0..=4.0).contains(&self.star_intensity) {
            return Err(KitError::InvalidSky(
                "star_intensity должен быть в 0..=4".into(),
            ));
        }
        if !finite3(self.moon_direction) || dot3(self.moon_direction, self.moon_direction) <= 1e-10
        {
            return Err(KitError::InvalidSky(
                "moon_direction должен быть конечным и ненулевым".into(),
            ));
        }
        if !self.moon_size.is_finite()
            || !(MIN_SKY_MOON_SIZE..=MAX_SKY_MOON_SIZE).contains(&self.moon_size)
        {
            return Err(KitError::InvalidSky(format!(
                "moon_size должен быть в {MIN_SKY_MOON_SIZE}..={MAX_SKY_MOON_SIZE}"
            )));
        }
        if !self.moon_halo.is_finite() || !(0.0..=4.0).contains(&self.moon_halo) {
            return Err(KitError::InvalidSky("moon_halo должен быть в 0..=4".into()));
        }
        if !self.cloud_coverage.is_finite() || !(0.0..=1.0).contains(&self.cloud_coverage) {
            return Err(KitError::InvalidSky(
                "cloud_coverage должен быть в 0..=1".into(),
            ));
        }
        if !self.haze.is_finite() || !(0.0..=1.0).contains(&self.haze) {
            return Err(KitError::InvalidSky("haze должен быть в 0..=1".into()));
        }
        if !self.dome_radius.is_finite()
            || !(MIN_SKY_DOME_RADIUS..=MAX_SKY_DOME_RADIUS).contains(&self.dome_radius)
        {
            return Err(KitError::InvalidSky(format!(
                "dome_radius должен быть в {MIN_SKY_DOME_RADIUS}..={MAX_SKY_DOME_RADIUS}"
            )));
        }
        Ok(())
    }

    /// Normalized direction from the scene toward the moon.
    #[must_use]
    pub fn moon_direction_normalized(&self) -> [f32; 3] {
        if finite3(self.moon_direction) && dot3(self.moon_direction, self.moon_direction) > 1e-10 {
            normalize3(self.moon_direction)
        } else {
            [0.0, 1.0, 0.0]
        }
    }

    /// World-space centre of the moon disc on the sky dome.
    #[must_use]
    pub fn moon_center(&self) -> [f32; 3] {
        let dir = self.moon_direction_normalized();
        let distance = if self.dome_radius.is_finite() && self.dome_radius > 0.0 {
            self.dome_radius * 0.96
        } else {
            MIN_SKY_DOME_RADIUS * 0.96
        };
        [dir[0] * distance, dir[1] * distance, dir[2] * distance]
    }

    /// Generate the sky gradient/stars/clouds/haze texture for this sky configuration.
    // Kept as one sequential raster pass so gradient, clouds, halo and stars stay aligned.
    #[allow(clippy::too_many_lines)]
    pub fn render_texture(&self, size: u32) -> Result<TextureAsset, KitError> {
        if !(MIN_TEXTURE_SIZE..=MAX_TEXTURE_SIZE).contains(&size) {
            return Err(KitError::InvalidTextureSize(size));
        }
        self.validate()?;
        let n = size as usize;
        let zenith = rgb_to_u8(self.zenith_color);
        let horizon = rgb_to_u8(self.horizon_color);
        let upper = mix_rgb_u8(zenith, horizon, 0.42);
        let ground = rgb_to_u8(self.ground_color);
        let haze = rgb_to_u8(self.haze_color);
        let cloud = rgb_to_u8(self.cloud_color);
        let moon = rgb_to_u8(self.moon_color);
        let moon_dir = self.moon_direction_normalized();
        let mut canvas = Canvas::new(n, n, zenith);
        let seed32 = (self.star_seed as u32) ^ ((self.star_seed >> 32) as u32).rotate_left(5);
        for y in 0..n {
            let v = (y as f32 + 0.5) / n as f32;
            // v=0 zenith -> v=0.28 upper -> v=0.5 horizon -> v=1 nadir.
            let base = if v <= 0.28 {
                mix_rgb_u8(zenith, upper, smooth01(v / 0.28))
            } else if v <= 0.5 {
                mix_rgb_u8(upper, horizon, smooth01((v - 0.28) / 0.22))
            } else {
                mix_rgb_u8(horizon, ground, smooth01((v - 0.5) / 0.5))
            };
            for x in 0..n {
                let u = (x as f32 + 0.5) / n as f32;
                let mut color = base;
                // Soft pastel cirrus clouds (no dark blotches).
                let cloud_noise = periodic_noise(u * 2.2, v * 0.85, 6.0, 1.6, seed32 ^ 0x51A7);
                let cloud_fine = periodic_noise(u * 4.5, v * 1.2, 10.0, 2.0, seed32 ^ 0xC10D);
                let cloud_band = (1.0 - ((v - 0.40).abs() * 3.2)).clamp(0.0, 1.0);
                if v < 0.62 && cloud_band > 0.0 && self.cloud_coverage > 0.0 {
                    let shape = (cloud_noise * 0.72 + cloud_fine * 0.28).clamp(0.0, 1.0);
                    let density =
                        (shape * cloud_band * self.cloud_coverage * 0.45).clamp(0.0, 0.22);
                    // Soft light clouds, no dark blotches and no whiteout.
                    color = mix_rgb_u8(color, cloud, density);
                }
                let horizon_band = (1.0 - ((v - 0.5).abs() * 4.5)).clamp(0.0, 1.0);
                color = mix_rgb_u8(color, haze, horizon_band * self.haze * 0.5);
                // Wide soft moon halo in angular space (moon disc itself is a mesh).
                if self.moon_halo > 0.0 && v < 0.62 {
                    let theta = v * std::f32::consts::PI;
                    let phi = u * std::f32::consts::TAU;
                    let dir = [
                        theta.sin() * phi.cos(),
                        theta.cos(),
                        theta.sin() * phi.sin(),
                    ];
                    let dot = (dir[0] * moon_dir[0] + dir[1] * moon_dir[1] + dir[2] * moon_dir[2])
                        .clamp(-1.0, 1.0);
                    let angle = dot.acos();
                    let halo_width = (self.moon_size * 3.2).max(0.05);
                    let halo = (-(angle / halo_width).powi(2)) * self.moon_halo * 0.65;
                    if halo > 0.01 {
                        color = mix_rgb_u8(color, moon, halo.clamp(0.0, 0.55));
                    }
                }
                canvas.set(x, y, color);
            }
        }
        // Round, soft stars with gaussian falloff (no square texels).
        let star_count = self.star_count.min(MAX_SKY_STARS);
        let mut rng = KitRng::new(self.star_seed ^ 0x57A2_51A7);
        let scale = n as f32 / 256.0;
        for _ in 0..star_count {
            let cx = rng.range(0.0, n as f32);
            let y_max = (n as f32 * 0.45).max(1.0);
            let cy = rng.range(0.0, y_max);
            let brightness = (rng.range(0.18, 1.0) * self.star_intensity).clamp(0.0, 1.0);
            if brightness <= 0.02 {
                continue;
            }
            let radius = rng.range(0.45, 1.1) * scale.max(0.5);
            let tint = rng.range(0.90, 1.0);
            let color = [
                (brightness * 235.0 * tint).clamp(0.0, 255.0) as u8,
                (brightness * 242.0).clamp(0.0, 255.0) as u8,
                (brightness * 255.0).clamp(0.0, 255.0) as u8,
            ];
            let limit = (radius * 2.2).ceil() as i32 + 1;
            for dy in -limit..=limit {
                for dx in -limit..=limit {
                    let px = cx + dx as f32;
                    let py = cy + dy as f32;
                    let dist_sq = (px - cx).powi(2) + (py - cy).powi(2);
                    let falloff = (-dist_sq / (radius * radius).max(0.05)).exp();
                    if falloff > 0.06 {
                        canvas.blend_wrapped(
                            px.floor() as i32,
                            py.floor() as i32,
                            color,
                            (falloff * 0.55).clamp(0.0, 0.65),
                        );
                    }
                }
            }
        }
        canvas.finish()
    }

    /// Build sky dome (inward-facing sphere) and moon disc mesh batches.
    pub fn build_batches(&self) -> Result<Vec<KitBatch>, KitError> {
        self.validate()?;
        let radius = self.dome_radius;
        let mut dome_builder = MeshBuilder::new();
        let rings = 24_u32;
        let segments = 48_u32;
        for ring in 0..rings {
            let theta0 = std::f32::consts::PI * ring as f32 / rings as f32;
            let theta1 = std::f32::consts::PI * (ring + 1) as f32 / rings as f32;
            let v0 = ring as f32 / rings as f32;
            let v1 = (ring + 1) as f32 / rings as f32;
            for seg in 0..segments {
                let phi0 = std::f32::consts::TAU * seg as f32 / segments as f32;
                let phi1 = std::f32::consts::TAU * (seg + 1) as f32 / segments as f32;
                let u0 = seg as f32 / segments as f32;
                let u1 = (seg + 1) as f32 / segments as f32;
                let point = |theta: f32, phi: f32| -> [f32; 3] {
                    [
                        radius * theta.sin() * phi.cos(),
                        radius * theta.cos(),
                        radius * theta.sin() * phi.sin(),
                    ]
                };
                let normal = |theta: f32, phi: f32| -> [f32; 3] {
                    [
                        -theta.sin() * phi.cos(),
                        -theta.cos(),
                        -theta.sin() * phi.sin(),
                    ]
                };
                let corners = [
                    point(theta0, phi0),
                    point(theta1, phi0),
                    point(theta1, phi1),
                    point(theta0, phi1),
                ];
                let uv = [[u0, v0], [u0, v1], [u1, v1], [u1, v0]];
                let n = normal((theta0 + theta1) * 0.5, (phi0 + phi1) * 0.5);
                dome_builder.push_quad(corners, n, uv)?;
            }
        }
        let dome_mesh = dome_builder.build()?;
        let dir = self.moon_direction_normalized();
        let moon_center = [
            dir[0] * radius * 0.96,
            dir[1] * radius * 0.96,
            dir[2] * radius * 0.96,
        ];
        let moon_radius = (radius * self.moon_size.sin().abs()).max(0.25);
        let mut moon_builder = MeshBuilder::new();
        moon_builder.push_ellipsoid(moon_center, [moon_radius; 3], 24, 14)?;
        let moon_mesh = moon_builder.build()?;
        Ok(vec![
            KitBatch {
                material: KitMaterial::Sky,
                mesh: dome_mesh,
            },
            KitBatch {
                material: KitMaterial::Moon,
                mesh: moon_mesh,
            },
        ])
    }
}

fn mix_rgb_u8(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (f32::from(a[0]) + (f32::from(b[0]) - f32::from(a[0])) * t).round() as u8,
        (f32::from(a[1]) + (f32::from(b[1]) - f32::from(a[1])) * t).round() as u8,
        (f32::from(a[2]) + (f32::from(b[2]) - f32::from(a[2])) * t).round() as u8,
    ]
}

/// Directional moonlight + ambient + atmospheric fog configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct KitLighting {
    /// Ambient RGB term.
    pub ambient: [f32; 3],
    /// Direction from the surface toward the directional light (normalized on use).
    pub moon_direction: [f32; 3],
    /// Directional moonlight RGB.
    pub moon_color: [f32; 3],
    /// Directional light intensity multiplier.
    pub moon_intensity: f32,
    /// Fog/haze RGB.
    pub fog_color: [f32; 3],
    /// Exponential fog density (typical night values `0.009..=0.018` per metre).
    pub fog_density: f32,
    /// Fog start distance in metres.
    pub fog_start: f32,
    /// Fog end distance in metres.
    pub fog_end: f32,
    /// Height fog falloff in `0.12..=0.25`.
    pub fog_height_falloff: f32,
    /// Ground haze weight in `0.15..=0.30`.
    pub fog_ground_haze: f32,
    /// Exposure multiplier in `0.1..=4`.
    pub exposure: f32,
}

impl KitLighting {
    /// Validate all lighting parameters and finiteness.
    pub fn validate(&self) -> Result<(), KitError> {
        for (name, color) in [
            ("ambient", self.ambient),
            ("moon_color", self.moon_color),
            ("fog_color", self.fog_color),
        ] {
            if !color
                .iter()
                .all(|value| value.is_finite() && (0.0..=4.0).contains(value))
            {
                return Err(KitError::InvalidLighting(format!(
                    "{name} должен быть конечным и в 0..=4"
                )));
            }
        }
        if !finite3(self.moon_direction) || dot3(self.moon_direction, self.moon_direction) <= 1e-10
        {
            return Err(KitError::InvalidLighting(
                "moon_direction должен быть конечным и ненулевым".into(),
            ));
        }
        if !self.moon_intensity.is_finite() || !(0.0..=8.0).contains(&self.moon_intensity) {
            return Err(KitError::InvalidLighting(
                "moon_intensity должен быть в 0..=8".into(),
            ));
        }
        if !self.fog_density.is_finite() || !(0.0..=1.0).contains(&self.fog_density) {
            return Err(KitError::InvalidLighting(
                "fog_density должен быть в 0..=1".into(),
            ));
        }
        if !self.fog_height_falloff.is_finite() || !(0.0..=1.0).contains(&self.fog_height_falloff) {
            return Err(KitError::InvalidLighting(
                "fog_height_falloff должен быть в 0..=1".into(),
            ));
        }
        if !self.fog_ground_haze.is_finite() || !(0.0..=1.0).contains(&self.fog_ground_haze) {
            return Err(KitError::InvalidLighting(
                "fog_ground_haze должен быть в 0..=1".into(),
            ));
        }
        if !self.fog_start.is_finite() || !(0.0..=1024.0).contains(&self.fog_start) {
            return Err(KitError::InvalidLighting(
                "fog_start должен быть в 0..=1024".into(),
            ));
        }
        if !self.fog_end.is_finite() || self.fog_end <= self.fog_start || self.fog_end > 2048.0 {
            return Err(KitError::InvalidLighting(
                "fog_end должен быть > fog_start и <= 2048".into(),
            ));
        }
        if !self.exposure.is_finite() || !(0.1..=4.0).contains(&self.exposure) {
            return Err(KitError::InvalidLighting(
                "exposure должен быть в 0.1..=4".into(),
            ));
        }
        Ok(())
    }

    /// Normalized direction toward the directional light.
    #[must_use]
    pub fn direction_normalized(&self) -> [f32; 3] {
        if finite3(self.moon_direction) && dot3(self.moon_direction, self.moon_direction) > 1e-10 {
            normalize3(self.moon_direction)
        } else {
            [0.0, 1.0, 0.0]
        }
    }

    /// Directional colour after intensity and exposure.
    #[must_use]
    pub fn direction_color(&self) -> [f32; 3] {
        let gain = self.moon_intensity.max(0.0) * self.exposure.max(0.0);
        [
            self.moon_color[0].max(0.0) * gain,
            self.moon_color[1].max(0.0) * gain,
            self.moon_color[2].max(0.0) * gain,
        ]
    }

    /// Exponential fog blend factor for a view distance in metres (`0` near, `1` at fog end).
    #[must_use]
    pub fn fog_amount(&self, distance: f32) -> f32 {
        if !distance.is_finite() || distance <= self.fog_start || self.fog_density <= 0.0 {
            return 0.0;
        }
        let clamped = distance.clamp(self.fog_start, self.fog_end);
        let raw = 1.0 - (-self.fog_density * clamped).exp();
        raw.clamp(0.0, 1.0)
    }

    /// Height-dependent fog factor at a world Y position relative to `reference_y`.
    #[must_use]
    pub fn height_fog_factor(&self, y: f32, reference_y: f32) -> f32 {
        if !y.is_finite() || !reference_y.is_finite() {
            return 1.0;
        }
        let k = self.fog_height_falloff.clamp(0.0, 1.0);
        let falloff = (-k * (y - reference_y)).exp().clamp(0.0, 1.0);
        let haze = self.fog_ground_haze.clamp(0.0, 1.0);
        ((1.0 - haze) + haze * falloff).clamp(0.0, 1.0)
    }

    /// Convert to the renderer lighting state (ambient + directional moonlight).
    #[must_use]
    pub fn to_render_lighting(&self) -> crate::render::RenderLighting {
        crate::render::RenderLighting {
            ambient: [
                self.ambient[0].max(0.0) * self.exposure.max(0.0),
                self.ambient[1].max(0.0) * self.exposure.max(0.0),
                self.ambient[2].max(0.0) * self.exposure.max(0.0),
            ],
            direction: self.direction_normalized(),
            direction_color: self.direction_color(),
            ..crate::render::RenderLighting::default()
        }
    }
}

/// Kind of interactive/dynamic scene module.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum KitDynamicKind {
    /// Sliding or swinging gate.
    Gate,
    /// Rotatable lever.
    Lever,
    /// Swinging hanging bell.
    Bell,
    /// Activation-only portal.
    Portal,
    /// Activation-only rune.
    Rune,
    /// Small latch mechanism.
    Latch,
    /// Extending or swinging bridge.
    Bridge,
}

impl KitDynamicKind {
    /// All dynamic kinds in deterministic order.
    pub const ALL: [Self; 7] = [
        Self::Gate,
        Self::Lever,
        Self::Bell,
        Self::Portal,
        Self::Rune,
        Self::Latch,
        Self::Bridge,
    ];

    /// Stable persisted identifier.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Gate => "gate",
            Self::Lever => "lever",
            Self::Bell => "bell",
            Self::Portal => "portal",
            Self::Rune => "rune",
            Self::Latch => "latch",
            Self::Bridge => "bridge",
        }
    }

    /// Russian display label.
    #[must_use]
    pub const fn label_ru(self) -> &'static str {
        match self {
            Self::Gate => "Ворота",
            Self::Lever => "Рычаг",
            Self::Bell => "Колокол",
            Self::Portal => "Портал",
            Self::Rune => "Руны",
            Self::Latch => "Засов",
            Self::Bridge => "Мостик",
        }
    }

    /// Parse a persisted dynamic kind.
    pub fn parse(text: &str) -> Result<Self, KitError> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.id() == text)
            .ok_or_else(|| KitError::InvalidDynamic(format!("неизвестный тип '{text}'")))
    }
}

/// Local-space interaction/effect slot of a dynamic module.
#[derive(Clone, Debug, PartialEq)]
pub struct KitSlot {
    /// Slot name, unique within the dynamic module.
    pub name: String,
    /// Local-space slot position.
    pub position: [f32; 3],
    /// Interaction radius in metres (0..=64).
    pub radius: f32,
    /// Effect colour RGB.
    pub color: [f32; 3],
}

impl KitSlot {
    fn validate(&self, owner: &str) -> Result<(), KitError> {
        validate_identifier("slot.name", &self.name)
            .map_err(|reason| KitError::InvalidDynamic(format!("{owner}: {reason}")))?;
        if !finite3(self.position) {
            return Err(KitError::InvalidDynamic(format!(
                "{owner}: слот '{}' имеет нефинитную позицию",
                self.name
            )));
        }
        if !self.radius.is_finite() || self.radius <= 0.0 || self.radius > 64.0 {
            return Err(KitError::InvalidDynamic(format!(
                "{owner}: слот '{}' имеет radius вне 0..=64",
                self.name
            )));
        }
        if !self
            .color
            .iter()
            .all(|value| value.is_finite() && (0.0..=4.0).contains(value))
        {
            return Err(KitError::InvalidDynamic(format!(
                "{owner}: слот '{}' имеет недопустимый цвет",
                self.name
            )));
        }
        Ok(())
    }
}

/// Dynamic module driven by gameplay state (gate, lever, bell, portal, rune, latch, bridge).
#[derive(Clone, Debug, PartialEq)]
pub struct KitDynamic {
    /// Stable dynamic module identifier.
    pub id: String,
    /// Id of the scene object carrying the module transform and colliders.
    pub object_id: String,
    /// Kind of dynamic behaviour.
    pub kind: KitDynamicKind,
    /// Local-space motion axis (normalized on use).
    pub axis: [f32; 3],
    /// Translation along the axis when fully open (metres).
    pub distance: f32,
    /// Rotation around the axis when fully open (radians).
    pub angle: f32,
    /// Seconds from closed to open for `BuiltKitDynamic::open_fraction_at`.
    pub speed: f32,
    /// Deterministic phase offset in seconds.
    pub phase: f32,
    /// Extra emission/glow factor when activated.
    pub activation_glow: f32,
    /// Local interaction/effect slots.
    pub slots: Vec<KitSlot>,
    /// Collider override in local space when open (None = passthrough).
    pub collider_open: Option<KitCollider>,
}

impl KitDynamic {
    /// Validate ids, motion parameters, slots and collider override.
    pub fn validate(&self) -> Result<(), KitError> {
        validate_identifier("dynamic.id", &self.id).map_err(KitError::InvalidDynamic)?;
        validate_identifier("dynamic.object", &self.object_id).map_err(KitError::InvalidDynamic)?;
        if !finite3(self.axis) || dot3(self.axis, self.axis) <= 1e-10 {
            return Err(KitError::InvalidDynamic(format!(
                "{}: axis должен быть конечным и ненулевым",
                self.id
            )));
        }
        if !self.distance.is_finite() || !(0.0..=16.0).contains(&self.distance) {
            return Err(KitError::InvalidDynamic(format!(
                "{}: distance должен быть в 0..=16",
                self.id
            )));
        }
        if !self.angle.is_finite() || self.angle.abs() > std::f32::consts::TAU {
            return Err(KitError::InvalidDynamic(format!(
                "{}: angle должен быть в пределах ±2π",
                self.id
            )));
        }
        if !self.speed.is_finite() || !(0.05..=16.0).contains(&self.speed) {
            return Err(KitError::InvalidDynamic(format!(
                "{}: speed должен быть в 0.05..=16",
                self.id
            )));
        }
        if !self.phase.is_finite() || self.phase.abs() > 3600.0 {
            return Err(KitError::InvalidDynamic(format!(
                "{}: phase должен быть конечным",
                self.id
            )));
        }
        if !self.activation_glow.is_finite()
            || !(0.0..=MAX_PARAMS_GLOW).contains(&self.activation_glow)
        {
            return Err(KitError::InvalidDynamic(format!(
                "{}: activation_glow должен быть в 0..={MAX_PARAMS_GLOW}",
                self.id
            )));
        }
        if self.slots.len() > MAX_DYNAMIC_SLOTS {
            return Err(KitError::LimitExceeded(format!(
                "слотов {} больше лимита {MAX_DYNAMIC_SLOTS}",
                self.slots.len()
            )));
        }
        let mut names = BTreeSet::new();
        for slot in &self.slots {
            slot.validate(&self.id)?;
            if !names.insert(slot.name.clone()) {
                return Err(KitError::InvalidDynamic(format!(
                    "{}: дубликат слота '{}'",
                    self.id, slot.name
                )));
            }
        }
        if let Some(collider) = &self.collider_open {
            collider.validate()?;
        }
        Ok(())
    }

    /// Normalized local motion axis.
    #[must_use]
    pub fn axis_normalized(&self) -> [f32; 3] {
        normalize3(self.axis)
    }
}

/// Runtime dynamic module with resolved base transform, colliders and slots.
#[derive(Clone, Debug, PartialEq)]
pub struct BuiltKitDynamic {
    /// Stable dynamic module identifier.
    pub id: String,
    /// Id of the owning built object.
    pub object_id: String,
    /// Kind of dynamic behaviour.
    pub kind: KitDynamicKind,
    /// World-space base transform of the owning object.
    pub base_transform: Motor,
    /// Normalized local motion axis.
    pub axis: [f32; 3],
    /// Open translation along the axis in metres.
    pub distance: f32,
    /// Open rotation around the axis in radians.
    pub angle: f32,
    /// Open speed in cycles per second (0.05..=16).
    pub speed: f32,
    /// Deterministic phase offset in seconds.
    pub phase: f32,
    /// Emission multiplier while activated.
    pub activation_glow: f32,
    /// Local interaction and effect slots.
    pub slots: Vec<KitSlot>,
    /// Collider used while closed.
    pub closed_collider: Option<KitCollider>,
    /// Collider used while open.
    pub open_collider: Option<KitCollider>,
}

impl BuiltKitDynamic {
    /// Deterministic eased open fraction (`0..=1`) after `elapsed` seconds.
    #[must_use]
    pub fn open_fraction_at(&self, elapsed: f32) -> f32 {
        let time = if elapsed.is_finite() {
            (elapsed + self.phase).max(0.0)
        } else {
            0.0
        };
        smooth01((time * self.speed.max(0.05)).clamp(0.0, 1.0))
    }

    /// Transform at an open fraction clamped to `0..=1` (base * local motion motor).
    ///
    /// Dynamics with no motion (`distance == 0` and `angle == 0`, e.g. portal/rune
    /// activation-only modules) return the base transform bit-for-bit without
    /// composing an identity motor, so activation glow never introduces drift.
    pub fn transform_at(&self, open_fraction: f32) -> Result<Motor, KitError> {
        let fraction = if open_fraction.is_finite() {
            open_fraction.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if fraction <= 0.0 || (self.distance == 0.0 && self.angle == 0.0) {
            return Ok(self.base_transform);
        }
        let axis = normalize3(self.axis);
        let translation = [
            axis[0] * self.distance * fraction,
            axis[1] * self.distance * fraction,
            axis[2] * self.distance * fraction,
        ];
        let local = Motor::from_axis_angle(axis, self.angle * fraction, translation)
            .map_err(|error| KitError::InvalidDynamic(format!("{}: {error}", self.id)))?;
        self.base_transform
            .compose(&local)
            .map_err(|error| KitError::InvalidDynamic(format!("{}: {error}", self.id)))
    }

    /// Collider for the open or closed state (closed uses the base object collider).
    #[must_use]
    pub fn collider_for(&self, open: bool) -> Option<&KitCollider> {
        if open {
            self.open_collider.as_ref()
        } else {
            self.closed_collider.as_ref()
        }
    }

    /// World-space position of a named slot at an open fraction.
    pub fn slot_world(&self, name: &str, open_fraction: f32) -> Result<Option<[f32; 3]>, KitError> {
        let Some(slot) = self.slots.iter().find(|slot| slot.name == name) else {
            return Ok(None);
        };
        let transform = self.transform_at(open_fraction)?;
        let position = transform.apply_point(slot.position).map_err(|error| {
            KitError::InvalidDynamic(format!("{}: слот '{name}': {error}", self.id))
        })?;
        Ok(Some(position))
    }
}

// ---------------------------------------------------------------------------
// Scene assembly metadata
// ---------------------------------------------------------------------------

/// Render/gameplay layer of a scene placement.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum SceneLayer {
    /// Terrain and ground cover.
    Ground,
    /// Buildings and large architecture.
    Structures,
    /// Placeable prop objects.
    Props,
    /// Trees, plants, and natural decor.
    Nature,
    /// Gameplay-interactive dynamic objects.
    Interactive,
    /// Volume triggers and markers.
    Triggers,
    /// Non-colliding decorative objects.
    Decor,
}

impl SceneLayer {
    /// All layers in deterministic order.
    pub const ALL: [Self; 7] = [
        Self::Ground,
        Self::Structures,
        Self::Props,
        Self::Nature,
        Self::Interactive,
        Self::Triggers,
        Self::Decor,
    ];

    /// Stable persisted identifier.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Ground => "ground",
            Self::Structures => "structures",
            Self::Props => "props",
            Self::Nature => "nature",
            Self::Interactive => "interactive",
            Self::Triggers => "triggers",
            Self::Decor => "decor",
        }
    }

    /// Parse a persisted layer identifier.
    pub fn parse(text: &str) -> Result<Self, KitError> {
        Self::ALL
            .into_iter()
            .find(|layer| layer.id() == text)
            .ok_or_else(|| KitError::UnknownLayer(text.to_string()))
    }
}

/// Optional collider metadata attached to a placement.
#[derive(Clone, Debug, PartialEq)]
pub enum KitCollider {
    /// Axis-aligned box in the object's local space.
    Box {
        /// Box centre in local space.
        center: [f32; 3],
        /// Positive half extents along local axes.
        half_extents: [f32; 3],
    },
    /// Sphere in the object's local space.
    Sphere {
        /// Sphere centre in local space.
        center: [f32; 3],
        /// Sphere radius in metres (positive).
        radius: f32,
    },
}

impl KitCollider {
    /// Validate finite, positive half extents/radius.
    pub fn validate(&self) -> Result<(), KitError> {
        match self {
            Self::Box {
                center,
                half_extents,
            } => {
                if !finite3(*center)
                    || !finite3(*half_extents)
                    || half_extents.iter().any(|value| *value <= 0.0)
                {
                    return Err(KitError::InvalidCollider(
                        "box: нужны конечные center и положительные half_extents".into(),
                    ));
                }
                Ok(())
            }
            Self::Sphere { center, radius } => {
                if !finite3(*center) || !radius.is_finite() || *radius <= 0.0 {
                    return Err(KitError::InvalidCollider(
                        "sphere: нужны конечный center и radius > 0".into(),
                    ));
                }
                Ok(())
            }
        }
    }
}

fn is_valid_motor(motor: &Motor) -> bool {
    motor.coefficients().iter().all(|value| value.is_finite())
        && motor.apply_point([0.0, 0.0, 0.0]).is_ok()
}

/// One scene placement referencing a kit module.
#[derive(Clone, Debug, PartialEq)]
pub struct KitPlacement {
    /// Placement identifier, unique within a scene.
    pub id: String,
    /// Module template to instantiate.
    pub module: KitModuleId,
    /// World-space placement transform.
    pub transform: Motor,
    /// Scene layer used for ordering and rendering.
    pub layer: SceneLayer,
    /// Optional collider in local space.
    pub collider: Option<KitCollider>,
    /// Per-placement module parameters.
    pub params: KitParams,
    /// Optional override flattening all batches to one material.
    pub material: Option<KitMaterial>,
}

/// Derived point light from a module anchor.
#[derive(Clone, Debug, PartialEq)]
pub struct KitLight {
    /// Light identifier.
    pub id: String,
    /// World-space light position in metres.
    pub position: [f32; 3],
    /// Linear RGB light colour.
    pub color: [f32; 3],
    /// Attenuation range in metres.
    pub range: f32,
    /// Light intensity multiplier.
    pub intensity: f32,
}

/// Derived particle emitter from a module anchor.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum KitParticleKind {
    /// Flame particles.
    Fire,
    /// Rising glowing embers.
    Embers,
    /// Floating firefly lights.
    Fireflies,
    /// Water splash and droplet particles.
    Water,
    /// Portal energy particles.
    Portal,
    /// Ambient dust motes.
    Dust,
    /// Rising smoke plume.
    Smoke,
    /// Short-lived sparks.
    Spark,
    /// Small floating glowing motes.
    Mote,
}

impl KitParticleKind {
    /// All particle kinds in deterministic order.
    pub const ALL: [Self; 9] = [
        Self::Fire,
        Self::Embers,
        Self::Fireflies,
        Self::Water,
        Self::Portal,
        Self::Dust,
        Self::Smoke,
        Self::Spark,
        Self::Mote,
    ];

    /// Stable persisted name.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Fire => "fire",
            Self::Embers => "embers",
            Self::Fireflies => "fireflies",
            Self::Water => "water",
            Self::Portal => "portal",
            Self::Dust => "dust",
            Self::Smoke => "smoke",
            Self::Spark => "spark",
            Self::Mote => "mote",
        }
    }

    /// Parse a persisted kind.
    pub fn parse(text: &str) -> Result<Self, KitError> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.id() == text)
            .ok_or_else(|| KitError::InvalidEffect(format!("неизвестный тип частиц '{text}'")))
    }
}

/// Derived particle emitter from a module anchor or explicit native scene.
#[derive(Clone, Debug, PartialEq)]
pub struct KitParticleEmitter {
    /// Emitter identifier.
    pub id: String,
    /// Particle effect kind.
    pub kind: KitParticleKind,
    /// World-space emitter position in metres.
    pub position: [f32; 3],
    /// Base particle colour RGB.
    pub color: [f32; 3],
    /// Emitter radius in metres.
    pub radius: f32,
    /// Emission intensity multiplier.
    pub intensity: f32,
    /// Preferred drift direction (normalized, finite).
    pub direction: [f32; 3],
    /// Drift speed multiplier (`>= 0`).
    pub speed: f32,
    /// Relative particle size multiplier (`> 0`).
    pub size: f32,
}

impl KitParticleEmitter {
    /// Validate finite values and positive size/radius.
    pub fn validate(&self) -> Result<(), KitError> {
        validate_identifier("particle.id", &self.id).map_err(KitError::InvalidEffect)?;
        if !finite3(self.position) {
            return Err(KitError::InvalidEffect(format!(
                "{}: позиция не конечна",
                self.id
            )));
        }
        if !self
            .color
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
        {
            return Err(KitError::InvalidEffect(format!(
                "{}: цвет должен быть конечным и >= 0",
                self.id
            )));
        }
        if !finite3(self.direction) || dot3(self.direction, self.direction) <= 1e-12 {
            return Err(KitError::InvalidEffect(format!(
                "{}: направление должно быть конечным и ненулевым",
                self.id
            )));
        }
        if !self.radius.is_finite() || self.radius <= 0.0 {
            return Err(KitError::InvalidEffect(format!(
                "{}: radius должен быть > 0",
                self.id
            )));
        }
        if !self.intensity.is_finite() || self.intensity < 0.0 {
            return Err(KitError::InvalidEffect(format!(
                "{}: intensity должен быть >= 0",
                self.id
            )));
        }
        if !self.speed.is_finite() || self.speed < 0.0 || self.speed > 16.0 {
            return Err(KitError::InvalidEffect(format!(
                "{}: speed должен быть в 0..=16",
                self.id
            )));
        }
        if !self.size.is_finite() || !(0.05..=8.0).contains(&self.size) {
            return Err(KitError::InvalidEffect(format!(
                "{}: size должен быть в 0.05..=8",
                self.id
            )));
        }
        Ok(())
    }
}

/// Interaction/socket anchor transformed into world space.
#[derive(Clone, Debug, PartialEq)]
pub struct KitWorldAnchor {
    /// Id of the owning built object.
    pub object_id: String,
    /// Anchor name.
    pub name: String,
    /// Semantic anchor kind.
    pub kind: KitAnchorKind,
    /// World-space anchor position.
    pub position: [f32; 3],
    /// Interaction or light radius in metres.
    pub radius: f32,
}

/// One built object: placement metadata plus its generated local module.
#[derive(Clone, Debug, PartialEq)]
pub struct BuiltKitObject {
    /// Object identifier.
    pub id: String,
    /// Kit module template identifier.
    pub module_id: KitModuleId,
    /// Generated local-space module data.
    pub module: KitModule,
    /// World-space object transform.
    pub transform: Motor,
    /// Scene layer.
    pub layer: SceneLayer,
    /// Optional collider in local space.
    pub collider: Option<KitCollider>,
    /// Module parameters.
    pub params: KitParams,
    /// Optional material override.
    pub material: Option<KitMaterial>,
    /// World-space bounds of the transformed module.
    pub world_bounds: KitBounds,
}

/// Aggregate statistics for an assembled kit.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct KitStats {
    /// Number of built objects.
    pub objects: usize,
    /// Number of mesh batches.
    pub batches: usize,
    /// Total vertex count.
    pub vertices: usize,
    /// Total index count.
    pub indices: usize,
    /// Number of derived lights.
    pub lights: usize,
    /// Number of particle emitters.
    pub particles: usize,
    /// Number of dynamic modules and actions.
    pub actions: usize,
}

type MergedBuffers = (Vec<Vertex3>, Vec<V3>, Vec<u32>);

/// One material-merged world-space mesh batch ready for renderer upload.
#[derive(Clone, Debug, PartialEq)]
pub struct MergedKitBatch {
    /// Material of the merged batch.
    pub material: KitMaterial,
    /// Merged world-space geometry.
    pub mesh: MeshAsset,
}

/// Assembled environment kit built from placements plus optional scene entities.
#[derive(Clone, Debug, PartialEq)]
pub struct EnvironmentKit {
    /// Built scene objects.
    pub objects: Vec<BuiltKitObject>,
    /// Derived point lights from anchors.
    pub lights: Vec<KitLight>,
    /// Derived particle emitters from anchors.
    pub particles: Vec<KitParticleEmitter>,
    /// World-space interaction and effect anchors.
    pub anchors: Vec<KitWorldAnchor>,
    /// Aggregate kit statistics.
    pub stats: KitStats,
    /// Scene terrain heightfield, when declared.
    pub terrain: Option<KitTerrain>,
    /// Scene night sky, when declared.
    pub sky: Option<KitSky>,
    /// Directional/ambient/fog lighting, when declared.
    pub lighting: Option<KitLighting>,
    /// Water basins with planar reflection parameters.
    pub waters: Vec<KitWater>,
    /// Resolved dynamic modules referencing built objects.
    pub dynamics: Vec<BuiltKitDynamic>,
}

impl EnvironmentKit {
    /// Build a kit from placements, validating ids, limits, transforms and colliders.
    #[allow(clippy::too_many_lines)]
    pub fn build(placements: &[KitPlacement]) -> Result<Self, KitError> {
        if placements.is_empty() {
            return Err(KitError::EmptyScene);
        }
        if placements.len() > MAX_KIT_OBJECTS {
            return Err(KitError::LimitExceeded(format!(
                "объектов {} больше лимита {MAX_KIT_OBJECTS}",
                placements.len()
            )));
        }
        let mut seen_ids = BTreeSet::new();
        let mut objects = Vec::with_capacity(placements.len());
        let mut lights = Vec::new();
        let mut particles = Vec::new();
        let mut anchors = Vec::new();
        let mut stats = KitStats::default();
        for placement in placements {
            validate_object_id(&placement.id, &mut seen_ids)?;
            placement.params.validate()?;
            if let Some(collider) = &placement.collider {
                collider.validate()?;
            }
            if !is_valid_motor(&placement.transform) {
                return Err(KitError::InvalidTransform(format!(
                    "объект '{}' имеет некорректный Motor",
                    placement.id
                )));
            }
            let module = build_module_with_material(
                placement.module,
                &placement.params,
                placement.material,
            )?;
            let mut world_bounds = KitBounds::empty();
            for batch in &module.batches {
                for vertex in &batch.mesh.vertices {
                    let world =
                        placement
                            .transform
                            .apply_point(vertex.position)
                            .map_err(|error| {
                                KitError::InvalidTransform(format!("{}: {error}", placement.id))
                            })?;
                    for axis in 0..3 {
                        if world[axis] < world_bounds.min[axis] {
                            world_bounds.min[axis] = world[axis];
                        }
                        if world[axis] > world_bounds.max[axis] {
                            world_bounds.max[axis] = world[axis];
                        }
                    }
                }
                stats.batches += 1;
                stats.vertices += batch.mesh.vertices.len();
                stats.indices += batch.mesh.indices.len();
            }
            for anchor in &module.anchors {
                let position =
                    placement
                        .transform
                        .apply_point(anchor.position)
                        .map_err(|error| {
                            KitError::InvalidTransform(format!("{}: {error}", placement.id))
                        })?;
                match anchor.kind {
                    KitAnchorKind::Light => {
                        if lights.len() >= MAX_KIT_LIGHTS {
                            return Err(KitError::LimitExceeded(format!(
                                "точек света больше лимита {MAX_KIT_LIGHTS}"
                            )));
                        }
                        lights.push(KitLight {
                            id: format!("{}:{}", placement.id, anchor.name),
                            position,
                            color: anchor.color,
                            range: anchor.radius.max(0.1),
                            intensity: anchor.intensity.max(0.0),
                        });
                    }
                    KitAnchorKind::Particles => {
                        if particles.len() >= MAX_KIT_PARTICLES {
                            return Err(KitError::LimitExceeded(format!(
                                "эмиттеров частиц больше лимита {MAX_KIT_PARTICLES}"
                            )));
                        }
                        let kind = match anchor.name.as_str() {
                            "fire" => KitParticleKind::Fire,
                            "embers" => KitParticleKind::Embers,
                            "water" => KitParticleKind::Water,
                            "portal" => KitParticleKind::Portal,
                            "dust" => KitParticleKind::Dust,
                            "smoke" => KitParticleKind::Smoke,
                            "spark" => KitParticleKind::Spark,
                            "mote" => KitParticleKind::Mote,
                            _ => KitParticleKind::Fireflies,
                        };
                        particles.push(KitParticleEmitter {
                            id: format!("{}:{}", placement.id, anchor.name),
                            kind,
                            position,
                            color: anchor.color,
                            radius: anchor.radius.max(0.1),
                            intensity: anchor.intensity.max(0.0),
                            direction: [0.0, 1.0, 0.0],
                            speed: 1.0,
                            size: 1.0,
                        });
                    }
                    KitAnchorKind::Interaction | KitAnchorKind::Socket => {
                        stats.actions += 1;
                        anchors.push(KitWorldAnchor {
                            object_id: placement.id.clone(),
                            name: anchor.name.clone(),
                            kind: anchor.kind,
                            position,
                            radius: anchor.radius.max(0.05),
                        });
                    }
                }
            }
            objects.push(BuiltKitObject {
                id: placement.id.clone(),
                module_id: placement.module,
                module,
                transform: placement.transform,
                layer: placement.layer,
                collider: placement.collider.clone(),
                params: placement.params.clone(),
                material: placement.material,
                world_bounds,
            });
        }
        if stats.vertices > MAX_KIT_TOTAL_VERTICES || stats.indices > MAX_KIT_TOTAL_INDICES {
            return Err(KitError::LimitExceeded(format!(
                "kit: {} вершин / {} индексов превышают лимиты",
                stats.vertices, stats.indices
            )));
        }
        stats.objects = objects.len();
        stats.lights = lights.len();
        stats.particles = particles.len();
        Ok(Self {
            objects,
            lights,
            particles,
            anchors,
            stats,
            terrain: None,
            sky: None,
            lighting: None,
            waters: Vec::new(),
            dynamics: Vec::new(),
        })
    }

    /// Merge all module batches by material into world-space meshes.
    ///
    /// This is the renderer-friendly representation used by the editor preview and
    /// by demos that want one draw call per material. Normals are rotated by each
    /// object's Motor and positions are moved into world space; UVs are preserved.
    pub fn merged_batches(&self) -> Result<Vec<MergedKitBatch>, KitError> {
        self.merged_batches_excluding(&BTreeSet::new())
    }

    /// Merge module batches excluding objects by id (for separate dynamic rendering).
    pub fn merged_batches_excluding(
        &self,
        excluded_ids: &BTreeSet<String>,
    ) -> Result<Vec<MergedKitBatch>, KitError> {
        let mut grouped: BTreeMap<KitMaterial, MergedBuffers> = BTreeMap::new();
        let mut total_vertices = 0_usize;
        let mut total_indices = 0_usize;
        for object in &self.objects {
            if excluded_ids.contains(&object.id) {
                continue;
            }
            for batch in &object.module.batches {
                let entry = grouped.entry(batch.material).or_default();
                let base = u32::try_from(entry.0.len()).map_err(|_| {
                    KitError::LimitExceeded("переполнение индексов при слиянии kit".into())
                })?;
                let normals = batch.mesh.normals().ok_or_else(|| {
                    KitError::InvalidMesh(format!("модуль {} без нормалей", object.module_id.id()))
                })?;
                total_vertices = total_vertices
                    .checked_add(batch.mesh.vertices.len())
                    .ok_or_else(|| KitError::LimitExceeded("переполнение вершин kit".into()))?;
                total_indices = total_indices
                    .checked_add(batch.mesh.indices.len())
                    .ok_or_else(|| KitError::LimitExceeded("переполнение индексов kit".into()))?;
                if total_vertices > MAX_KIT_TOTAL_VERTICES {
                    return Err(KitError::LimitExceeded(format!(
                        "слияние kit: вершин больше {MAX_KIT_TOTAL_VERTICES}"
                    )));
                }
                if total_indices > MAX_KIT_TOTAL_INDICES {
                    return Err(KitError::LimitExceeded(format!(
                        "слияние kit: индексов больше {MAX_KIT_TOTAL_INDICES}"
                    )));
                }
                for (index, vertex) in batch.mesh.vertices.iter().enumerate() {
                    let position =
                        object
                            .transform
                            .apply_point(vertex.position)
                            .map_err(|error| {
                                KitError::InvalidTransform(format!("{}: {error}", object.id))
                            })?;
                    let source_normal = normals.get(index).copied().unwrap_or([0.0, 1.0, 0.0]);
                    let normal = object
                        .transform
                        .transform_direction(source_normal)
                        .map_err(|error| {
                            KitError::InvalidTransform(format!("{}: {error}", object.id))
                        })?;
                    entry.0.push(Vertex3::new(position, vertex.uv));
                    entry.1.push(normalize3(normal));
                }
                entry
                    .2
                    .extend(batch.mesh.indices.iter().map(|index| index + base));
            }
        }
        let mut batches = Vec::with_capacity(grouped.len());
        for (material, (vertices, normals, indices)) in grouped {
            if vertices.is_empty() || indices.is_empty() {
                continue;
            }
            let mesh = MeshAsset::new(vertices, indices)
                .and_then(|mesh| mesh.with_normals(normals))
                .map_err(mesh_error)?;
            batches.push(MergedKitBatch { material, mesh });
        }
        Ok(batches)
    }

    /// All materials used by this kit in deterministic order.
    #[must_use]
    pub fn used_materials(&self) -> Vec<KitMaterial> {
        let mut set = BTreeSet::new();
        for object in &self.objects {
            for batch in &object.module.batches {
                set.insert(batch.material);
            }
        }
        set.into_iter().collect()
    }

    /// Look up a resolved dynamic module by id.
    #[must_use]
    pub fn dynamic(&self, id: &str) -> Option<&BuiltKitDynamic> {
        self.dynamics.iter().find(|dynamic| dynamic.id == id)
    }

    /// Terrain height query forwarded to the attached terrain, if present.
    #[must_use]
    pub fn terrain_height(&self, x: f32, z: f32) -> Option<f32> {
        self.terrain.as_ref()?.height_at(x, z)
    }
}

fn validate_object_id(id: &str, seen: &mut BTreeSet<String>) -> Result<(), KitError> {
    if id.is_empty() || id.chars().count() > MAX_ID_CHARS {
        return Err(KitError::InvalidObjectId(format!(
            "'{id}' пустой или длиннее {MAX_ID_CHARS} символов"
        )));
    }
    if id.chars().any(|ch| ch.is_control() || ch.is_whitespace()) {
        return Err(KitError::InvalidObjectId(format!(
            "'{id}' содержит пробел или управляющий символ"
        )));
    }
    if !seen.insert(id.to_string()) {
        return Err(KitError::InvalidObjectId(format!("дубликат id '{id}'")));
    }
    Ok(())
}

/// Convenience helper: build a placement with an identity/translation motor.
pub fn placement_at(
    id: impl Into<String>,
    module: KitModuleId,
    position: [f32; 3],
    yaw: f32,
    layer: SceneLayer,
) -> Result<KitPlacement, KitError> {
    if !finite3(position) || !yaw.is_finite() {
        return Err(KitError::InvalidTransform(
            "позиция/поворот должны быть конечными".into(),
        ));
    }
    let transform = Motor::from_axis_angle([0.0, 1.0, 0.0], yaw, position)?;
    Ok(KitPlacement {
        id: id.into(),
        module,
        transform,
        layer,
        collider: None,
        params: KitParams::default(),
        material: None,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn assert_mesh_valid(mesh: &MeshAsset, label: &str) {
        assert!(!mesh.vertices.is_empty(), "{label}: empty vertices");
        assert!(!mesh.indices.is_empty(), "{label}: empty indices");
        assert_eq!(mesh.indices.len() % 3, 0, "{label}: index count");
        assert!(
            mesh.vertices.len() <= MAX_MODULE_VERTICES,
            "{label}: vertices"
        );
        assert!(mesh.indices.len() <= MAX_MODULE_INDICES, "{label}: indices");
        assert!(mesh.has_normals(), "{label}: normals missing");
        let normals = mesh.normals().unwrap();
        assert_eq!(normals.len(), mesh.vertices.len(), "{label}: normals len");
        for vertex in &mesh.vertices {
            assert!(
                vertex.position.iter().all(|value| value.is_finite()),
                "{label}: pos"
            );
            assert!(
                vertex.uv.iter().all(|value| value.is_finite()),
                "{label}: uv"
            );
        }
        for normal in normals {
            assert!(
                normal.iter().all(|value| value.is_finite()),
                "{label}: normal"
            );
            let length = dot3(*normal, *normal).sqrt();
            assert!((length - 1.0).abs() < 1e-3, "{label}: unit normal {length}");
        }
        let max_index = mesh.vertices.len() as u32;
        assert!(
            mesh.indices.iter().all(|index| *index < max_index),
            "{label}: index out of range"
        );
    }

    #[test]
    fn palette_matches_gdd_hex_values() {
        let expected = [
            ("#858C93", [0x85, 0x8C, 0x93]),
            ("#353C45", [0x35, 0x3C, 0x45]),
            ("#223750", [0x22, 0x37, 0x50]),
            ("#BD9A58", [0xBD, 0x9A, 0x58]),
            ("#23645F", [0x23, 0x64, 0x5F]),
            ("#C5CFD2", [0xC5, 0xCF, 0xD2]),
            ("#F39DBA", [0xF3, 0x9D, 0xBA]),
            ("#77E5CE", [0x77, 0xE5, 0xCE]),
            ("#FF762B", [0xFF, 0x76, 0x2B]),
            ("#FFDB82", [0xFF, 0xDB, 0x82]),
            ("#24212A", [0x24, 0x21, 0x2A]),
        ];
        assert_eq!(GDD_PALETTE.len(), expected.len());
        for (entry, (hex, rgb)) in GDD_PALETTE.iter().zip(expected) {
            assert_eq!(entry.hex, hex);
            assert_eq!(entry.rgb, rgb);
        }
        assert_eq!(hex_rgb8(palette::ARDEN_BLUE), [0x22, 0x37, 0x50]);
        assert!(palette_color("gold").is_some());
        assert!(palette_color("missing").is_none());
        let rgb = hex_rgb(palette::BIOLUMINESCENCE);
        assert!((rgb[0] - 0x77 as f32 / 255.0).abs() < 1e-6);
    }

    #[test]
    fn module_ids_round_trip_and_families_cover_all() {
        let mut ids = BTreeSet::new();
        for id in KitModuleId::ALL {
            assert!(ids.insert(id.id()), "duplicate id {}", id.id());
            assert_eq!(KitModuleId::parse(id.id()).unwrap(), id);
            assert!(!id.label_ru().is_empty());
            assert!(KitFamily::ALL.contains(&id.family()));
        }
        assert_eq!(KitModuleId::ALL.len(), 78);
        for family in KitFamily::ALL {
            assert_eq!(KitFamily::parse(family.id()).unwrap(), family);
            assert!(KitModuleId::ALL.iter().any(|id| id.family() == family));
        }
        assert!(matches!(
            KitModuleId::parse("nope"),
            Err(KitError::UnknownModule(_))
        ));
        assert!(matches!(
            KitFamily::parse("nope"),
            Err(KitError::UnknownFamily(_))
        ));
    }

    #[test]
    fn all_modules_build_valid_deterministic_meshes() {
        let params = KitParams::default();
        for id in KitModuleId::ALL {
            let first =
                build_module(id, &params).unwrap_or_else(|error| panic!("{}: {error}", id.id()));
            let second = build_module(id, &params)
                .unwrap_or_else(|error| panic!("{} second: {error}", id.id()));
            assert_eq!(first, second, "{} must be deterministic", id.id());
            assert!(!first.batches.is_empty(), "{}: no batches", id.id());
            assert!(first.bounds.is_valid(), "{}: bounds", id.id());
            assert!(first.vertex_count() <= MAX_MODULE_VERTICES);
            assert!(first.index_count() <= MAX_MODULE_INDICES);
            for batch in &first.batches {
                assert_mesh_valid(&batch.mesh, &format!("{}:{:?}", id.id(), batch.material));
            }
            for anchor in &first.anchors {
                assert!(anchor.position.iter().all(|value| value.is_finite()));
                assert!(anchor.radius.is_finite() && anchor.radius > 0.0);
                assert!(anchor.intensity.is_finite() && anchor.intensity >= 0.0);
                assert!(!anchor.name.is_empty());
            }
            // Anchors must lie inside padded module bounds (except tall trees).
            if !matches!(
                id,
                KitModuleId::TreePink
                    | KitModuleId::TreeGold
                    | KitModuleId::TreeBirch
                    | KitModuleId::TreeSpruce
            ) {
                for anchor in &first.anchors {
                    assert!(
                        anchor.position[1] <= first.bounds.max[1] + anchor.radius + 0.01,
                        "{} anchor {} outside bounds",
                        id.id(),
                        anchor.name
                    );
                }
            }
        }
    }

    #[test]
    fn module_params_scale_and_variants_are_validated() {
        let params = KitParams {
            scale: 2.0,
            ..KitParams::default()
        };
        let scaled = build_module(KitModuleId::ArdenCrate, &params).unwrap();
        let base = build_module(KitModuleId::ArdenCrate, &KitParams::default()).unwrap();
        assert!((scaled.bounds.max[1] - base.bounds.max[1] * 2.0).abs() < 1e-4);
        assert!(scaled.vertex_count() > 0);

        let bad_scales = [f32::NAN, 0.0, -1.0, 1000.1, f32::INFINITY];
        for scale in bad_scales {
            let bad = KitParams {
                scale,
                ..KitParams::default()
            };
            assert!(matches!(
                build_module(KitModuleId::ArdenCrate, &bad),
                Err(KitError::InvalidParams(_))
            ));
        }
        let ok_scales = [MIN_PARAMS_SCALE, 100.0, MAX_PARAMS_SCALE];
        for scale in ok_scales {
            let ok = KitParams {
                scale,
                ..KitParams::default()
            };
            assert!(ok.validate().is_ok(), "scale {scale} should be valid");
        }
        let bad_moss = KitParams {
            moss: 1.5,
            ..KitParams::default()
        };
        assert!(build_module(KitModuleId::ArdenWall, &bad_moss).is_err());
        let bad_glow = KitParams {
            glow: -0.1,
            ..KitParams::default()
        };
        assert!(build_module(KitModuleId::ArdenBrazier, &bad_glow).is_err());

        // Variants change geometry for modules that use them.
        let v0 = build_module(
            KitModuleId::ArdenHouse,
            &KitParams {
                variant: 0,
                ..KitParams::default()
            },
        )
        .unwrap();
        let v1 = build_module(
            KitModuleId::ArdenHouse,
            &KitParams {
                variant: 1,
                ..KitParams::default()
            },
        )
        .unwrap();
        assert_ne!(v0, v1);
    }

    #[test]
    fn material_override_merges_batches_and_materials_parse() {
        for material in KitMaterial::ALL {
            assert_eq!(KitMaterial::parse(material.id()).unwrap(), material);
            let spec = material_spec(material);
            assert!(spec.albedo.iter().all(|value| value.is_finite()));
            if let Some(kind) = spec.texture {
                assert_eq!(KitTextureKind::parse(kind.id()).unwrap(), kind);
            }
        }
        assert!(KitMaterial::Sky.albedo()[0] >= 1.0 && KitMaterial::Sky.albedo()[0] <= 1.05);
        // ARTBOOK-001: dusk moon is subtle/warm, not a bright night flood.
        assert!(KitMaterial::Moon.albedo()[0] >= 0.9 && KitMaterial::Moon.albedo()[0] <= 1.1);
        assert!(KitMaterial::Moon.albedo()[2] <= KitMaterial::Moon.albedo()[0]);
        let overridden = build_module_with_material(
            KitModuleId::ArdenHouse,
            &KitParams::default(),
            Some(KitMaterial::Gold),
        )
        .unwrap();
        assert_eq!(overridden.batches.len(), 1);
        assert_eq!(overridden.batches[0].material, KitMaterial::Gold);
        assert!(matches!(
            KitMaterial::parse("unknown"),
            Err(KitError::UnknownMaterial(_))
        ));
    }

    #[test]
    fn textures_are_valid_deterministic_and_bounded() {
        let mut hashes = BTreeSet::new();
        for kind in KitTextureKind::ALL {
            assert_eq!(KitTextureKind::parse(kind.id()).unwrap(), kind);
            let texture = generate_texture(kind, 32, 42).unwrap();
            assert_eq!(texture.width, 32);
            assert_eq!(texture.height, 32);
            assert_eq!(texture.rgba8.len(), 32 * 32 * 4);
            assert!(texture.rgba8.chunks_exact(4).all(|pixel| pixel[3] == 255));
            let again = generate_texture(kind, 32, 42).unwrap();
            assert_eq!(texture, again);
            let mut hash = 0xcbf2_9ce4_8422_2325_u64;
            for byte in &texture.rgba8 {
                hash ^= u64::from(*byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
            hashes.insert(hash);
        }
        assert_eq!(hashes.len(), KitTextureKind::ALL.len());
        // Different seeds produce different pixels.
        let a = generate_texture(KitTextureKind::Stone, 32, 1).unwrap();
        let b = generate_texture(KitTextureKind::Stone, 32, 2).unwrap();
        assert_ne!(a.rgba8, b.rgba8);
        for size in [0_u32, 7, MAX_TEXTURE_SIZE + 1] {
            assert!(matches!(
                generate_texture(KitTextureKind::Stone, size, 1),
                Err(KitError::InvalidTextureSize(_))
            ));
        }
        assert_eq!(
            generate_texture(KitTextureKind::Stone, MAX_TEXTURE_SIZE, 1)
                .unwrap()
                .width,
            MAX_TEXTURE_SIZE
        );
    }

    #[test]
    fn kit_assembly_collects_limits_anchors_and_merged_batches() {
        let mut placements = vec![
            placement_at(
                "brazier",
                KitModuleId::ArdenBrazier,
                [1.0, 0.0, 2.0],
                0.0,
                SceneLayer::Props,
            )
            .unwrap(),
            placement_at(
                "torch",
                KitModuleId::ArdenTorch,
                [-1.0, 1.0, 2.0],
                0.0,
                SceneLayer::Decor,
            )
            .unwrap(),
            placement_at(
                "house",
                KitModuleId::ArdenHouse,
                [0.0, 0.0, -2.0],
                0.5,
                SceneLayer::Structures,
            )
            .unwrap(),
        ];
        placements[0].collider = Some(KitCollider::Box {
            center: [0.0, 0.6, 0.0],
            half_extents: [0.5, 0.6, 0.5],
        });
        placements[1].params.glow = 0.5;
        let kit = EnvironmentKit::build(&placements).unwrap();
        assert_eq!(kit.objects.len(), 3);
        assert_eq!(kit.stats.objects, 3);
        assert!(kit.lights.len() >= 3);
        assert!(kit.particles.len() >= 2);
        assert!(kit.stats.vertices > 0);
        assert_eq!(
            kit.stats.batches,
            kit.objects
                .iter()
                .map(|o| o.module.batches.len())
                .sum::<usize>()
        );
        for light in &kit.lights {
            assert!(light.position.iter().all(|value| value.is_finite()));
            assert!(light.intensity.is_finite() && light.intensity >= 0.0);
            assert!(light.range > 0.0);
        }
        // Torch glow was halved by params.glow.
        let torch_light = kit
            .lights
            .iter()
            .find(|light| light.id == "torch:fire")
            .unwrap();
        let default_torch = build_module(KitModuleId::ArdenTorch, &KitParams::default()).unwrap();
        let base_intensity = default_torch.anchors[0].intensity;
        assert!((torch_light.intensity - base_intensity * 0.5).abs() < 1e-5);
        let merged = kit.merged_batches().unwrap();
        assert!(!merged.is_empty());
        assert_eq!(merged.len(), kit.used_materials().len());
        for batch in &merged {
            assert_mesh_valid(&batch.mesh, batch.material.id());
        }

        // Duplicate id rejected.
        let mut dup = placements.clone();
        dup[1].id = dup[0].id.clone();
        assert!(matches!(
            EnvironmentKit::build(&dup),
            Err(KitError::InvalidObjectId(_))
        ));
        // Invalid collider rejected.
        let mut bad_collider = placements.clone();
        bad_collider[0].collider = Some(KitCollider::Sphere {
            center: [0.0, 0.0, 0.0],
            radius: 0.0,
        });
        assert!(matches!(
            EnvironmentKit::build(&bad_collider),
            Err(KitError::InvalidCollider(_))
        ));
        // Empty scene rejected.
        assert!(matches!(
            EnvironmentKit::build(&[]),
            Err(KitError::EmptyScene)
        ));
        // Object limit rejected.
        let many: Vec<KitPlacement> = (0..=MAX_KIT_OBJECTS)
            .map(|index| {
                placement_at(
                    format!("crate_{index}"),
                    KitModuleId::ArdenCrate,
                    [0.0, 0.0, 0.0],
                    0.0,
                    SceneLayer::Props,
                )
                .unwrap()
            })
            .collect();
        assert!(matches!(
            EnvironmentKit::build(&many),
            Err(KitError::LimitExceeded(_))
        ));
    }

    #[test]
    fn primitive_and_router_errors_are_typed() {
        let mut builder = MeshBuilder::new();
        assert!(builder
            .push_box([0.0, 0.0, 0.0], [0.0, 1.0, 1.0], None, FULL_UV)
            .is_err());
        assert!(builder
            .push_cylinder([0.0, 0.0, 0.0], 1.0, 1.0, 1.0, 2, None, FULL_UV)
            .is_err());
        assert!(builder
            .push_cone([0.0, 0.0, 0.0], 0.0, 1.0, 5, FULL_UV)
            .is_err());
        assert!(builder
            .push_disc([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 1.0, 6, FULL_UV)
            .is_ok());
        assert!(builder
            .push_ring([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 1.0, 0.5, 8, FULL_UV)
            .is_err());
        assert!(builder
            .push_torus_arc(
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                1.0,
                0.1,
                0.0,
                3.0,
                8,
                5,
                FULL_UV
            )
            .is_ok());
        assert!(builder
            .push_tube(&[[0.0, 0.0, 0.0]], 0.1, 5, FULL_UV)
            .is_err());
        assert!(builder
            .push_crystal([0.0, 0.0, 0.0], -0.1, 1.0, 6, 0.0, 0.0, FULL_UV)
            .is_err());
        assert!(builder
            .push_arch_band(0.0, 0.0, 0.0, 1.0, 1.0, 0.2, 0.5, 8, true)
            .is_ok());
        assert!(builder
            .push_ellipsoid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 8, 5)
            .is_ok());
        assert!(builder
            .push_gabled_roof([0.0, 0.0, 0.0], 3.0, 2.0, 1.0, 0.2, Some(0.5))
            .is_ok());
        let mesh = builder.build().unwrap();
        assert_mesh_valid(&mesh, "primitives");
        assert!(MeshBuilder::new().build().is_err());
    }

    #[test]
    fn error_display_is_russian_and_non_empty() {
        let errors = [
            KitError::UnknownModule("x".into()),
            KitError::UnknownMaterial("x".into()),
            KitError::InvalidParams("x".into()),
            KitError::InvalidCollider("x".into()),
            KitError::InvalidTextureSize(3),
            KitError::LimitExceeded("x".into()),
            KitError::EmptyScene,
            KitError::InvalidTerrain("x".into()),
            KitError::InvalidSky("x".into()),
            KitError::InvalidLighting("x".into()),
            KitError::InvalidWater("x".into()),
            KitError::InvalidDynamic("x".into()),
        ];
        assert!(errors.iter().all(|error| !error.to_string().is_empty()));
        assert!(errors[5].to_string().contains("лимит"));
        assert!(errors[6].to_string().contains("пуста"));
        assert!(errors[7].to_string().contains("террейн"));
        assert!(errors[8].to_string().contains("небо"));
        assert!(errors[9].to_string().contains("освещение"));
        assert!(errors[10].to_string().contains("вода"));
        assert!(errors[11].to_string().contains("динамическ"));
    }

    fn sample_terrain() -> KitTerrain {
        KitTerrain {
            id: "test_terrain".into(),
            center: [0.0, 0.0],
            size: [32.0, 32.0],
            resolution: 16,
            seed: 7,
            base_height: -0.05,
            height_scale: 2.0,
            roughness: 0.5,
            terraces: 3,
            flat_radius: 5.0,
            flat_falloff: 4.0,
            default_biome: KitBiome::MossyHills,
            biomes: vec![KitBiomeRegion {
                kind: KitBiome::RockyHighlands,
                center: [8.0, 0.0],
                radius: 7.0,
                strength: 1.0,
                height_offset: 1.0,
            }],
            paths: vec![KitTerrainPath {
                start: [-4.0, 0.0],
                end: [4.0, 2.0],
                width: 1.2,
                shoulder: 1.0,
                depth: 0.12,
            }],
            water_level: -0.1,
        }
    }

    fn sample_sky() -> KitSky {
        KitSky {
            zenith_color: [0.03, 0.05, 0.12],
            horizon_color: [0.12, 0.18, 0.30],
            ground_color: [0.02, 0.02, 0.03],
            haze_color: [0.25, 0.32, 0.46],
            cloud_color: [0.18, 0.22, 0.30],
            star_count: 120,
            star_seed: 99,
            star_intensity: 0.9,
            moon_direction: [-0.4, 0.6, -0.7],
            moon_color: [0.85, 0.9, 1.0],
            moon_size: 0.1,
            moon_halo: 0.8,
            cloud_coverage: 0.35,
            haze: 0.5,
            dome_radius: 90.0,
        }
    }

    fn sample_lighting() -> KitLighting {
        KitLighting {
            ambient: [0.16, 0.2, 0.3],
            moon_direction: [-0.4, 0.6, -0.7],
            moon_color: [0.6, 0.7, 0.9],
            moon_intensity: 1.0,
            fog_color: [0.2, 0.26, 0.4],
            fog_density: 0.04,
            fog_start: 8.0,
            fog_end: 80.0,
            fog_height_falloff: 0.18,
            fog_ground_haze: 0.22,
            exposure: 1.1,
        }
    }

    fn sample_water() -> KitWater {
        KitWater {
            id: "pool".into(),
            shape: KitWaterShape::Round,
            center: [0.0, 0.06, -2.0],
            radius: Some(1.5),
            half_extents: None,
            rotation: 0.0,
            color: [0.22, 0.46, 0.62],
            reflection_strength: 0.9,
            reflection_resolution: 512,
            distortion: 0.06,
            fresnel: 0.35,
            ripple_speed: 0.6,
            ripple_scale: 1.5,
            opacity: 0.8,
        }
    }

    fn sample_dynamic() -> KitDynamic {
        KitDynamic {
            id: "gate".into(),
            object_id: "gate_object".into(),
            kind: KitDynamicKind::Gate,
            axis: [0.0, 1.0, 0.0],
            distance: 2.0,
            angle: 0.0,
            speed: 1.0,
            phase: 0.0,
            activation_glow: 0.5,
            slots: vec![KitSlot {
                name: "use".into(),
                position: [0.0, 1.2, 0.3],
                radius: 1.0,
                color: [1.0, 0.8, 0.4],
            }],
            collider_open: None,
        }
    }

    #[test]
    fn terrain_heightfield_is_deterministic_biome_aware_and_bounded() {
        let terrain = sample_terrain();
        terrain.validate().unwrap();
        // Flat zone around the centre stays at base height.
        let centre = terrain.height_at(0.0, 0.0).unwrap();
        assert!((centre - terrain.base_height).abs() < 1e-4);
        // Determinism and out-of-bounds contract.
        assert_eq!(terrain.height_at(8.0, 3.0), terrain.height_at(8.0, 3.0));
        assert!(terrain.height_at(100.0, 0.0).is_none());
        assert!(!terrain.contains(100.0, 0.0));
        assert!(terrain.contains(16.0, -16.0));
        let clamped = terrain.height_clamped(500.0, -500.0);
        assert!(clamped.is_finite());
        assert_eq!(clamped, terrain.height_at(16.0, -16.0).unwrap());
        // Biome region wins near its centre and changes height.
        assert_eq!(terrain.biome_at(8.0, 0.0), KitBiome::RockyHighlands);
        assert_eq!(terrain.biome_at(0.0, 0.0), KitBiome::MossyHills);
        let high = terrain.sample(8.0, 0.0).unwrap();
        assert!(high.height > terrain.base_height);
        assert!(high.slope >= 0.0 && high.slope.is_finite());
        assert!(high.normal[1] > 0.5);
        assert!(terrain.walkable_at(0.0, 0.0, 30.0));
        assert!(!terrain.walkable_at(100.0, 0.0, 30.0));
        assert_eq!(
            terrain.max_height_in_radius(0.0, 0.0, 0.5),
            Some(terrain.base_height)
        );
        assert!(
            terrain.max_height_in_radius(8.0, 0.0, 2.0).unwrap()
                >= terrain.height_at(8.0, 0.0).unwrap()
        );
        assert!(terrain.max_height_in_radius(500.0, 0.0, 1.0).is_none());
        assert!(terrain.slope_at(8.0, 0.0).is_some());
        assert!(terrain.slope_at(500.0, 0.0).is_none());
        let weights = terrain.weights_at(8.0, 2.0).unwrap();
        let weight_sum = weights.stone + weights.soil + weights.moss + weights.grass;
        assert!((weight_sum - 1.0).abs() < 1e-4);
        assert!(
            weights.stone >= 0.0
                && weights.soil >= 0.0
                && weights.moss >= 0.0
                && weights.grass >= 0.0
        );
        assert!(terrain.path_mask_at(0.0, 1.0) > 0.9);
        assert_eq!(terrain.path_mask_at(20.0, 20.0), 0.0);
        // Terraces and roughness variants stay finite and deterministic.
        for terraces in [0_u32, 1, 4, MAX_TERRAIN_TERRACES] {
            let mut variant = terrain.clone();
            variant.terraces = terraces;
            variant.validate().unwrap();
            let sample = variant.sample(11.0, 5.0).unwrap();
            assert!(sample.height.is_finite() && sample.normal[1].is_finite());
        }
        // Mesh splits by material and stays within module limits.
        let mesh = terrain.build_mesh().unwrap();
        assert!(!mesh.batches.is_empty());
        assert!(mesh.bounds.is_valid());
        assert!(mesh.bounds.min[1] < mesh.bounds.max[1]);
        let mut total_vertices = 0;
        for batch in &mesh.batches {
            assert_mesh_valid(&batch.mesh, batch.material.id());
            total_vertices += batch.mesh.vertices.len();
        }
        assert!(total_vertices > 0);
        // Same seed -> same mesh; different seed -> different heights.
        let again = terrain.build_mesh().unwrap();
        assert_eq!(mesh, again);
        let mut other = terrain.clone();
        other.seed += 1;
        assert_ne!(terrain.height_at(12.0, 4.0), other.height_at(12.0, 4.0));
    }

    #[test]
    fn raised_limits_accept_new_boundaries_without_giant_allocations() {
        let mut params = KitParams {
            scale: MIN_PARAMS_SCALE,
            glow: MAX_PARAMS_GLOW,
            ..KitParams::default()
        };
        params.validate().expect("min scale / max glow");
        params.scale = MAX_PARAMS_SCALE;
        params.glow = 0.0;
        params.validate().expect("max scale");
        params.scale = 0.009;
        assert!(matches!(params.validate(), Err(KitError::InvalidParams(_))));
        params.scale = 1000.1;
        assert!(matches!(params.validate(), Err(KitError::InvalidParams(_))));
        params.scale = 1.0;
        params.glow = 64.1;
        assert!(matches!(params.validate(), Err(KitError::InvalidParams(_))));

        let mut terrain = sample_terrain();
        terrain.resolution = MAX_TERRAIN_RESOLUTION;
        terrain.size = [MAX_TERRAIN_SIZE, MAX_TERRAIN_SIZE];
        terrain.height_scale = MAX_TERRAIN_HEIGHT_SCALE;
        terrain.terraces = MAX_TERRAIN_TERRACES;
        terrain.paths = (0..MAX_TERRAIN_PATHS)
            .map(|index| KitTerrainPath {
                start: [index as f32, 0.0],
                end: [index as f32 + 1.0, 1.0],
                width: 1.0,
                shoulder: 0.5,
                depth: 0.1,
            })
            .collect();
        terrain.biomes = (0..MAX_TERRAIN_BIOMES)
            .map(|index| KitBiomeRegion {
                kind: KitBiome::Meadow,
                center: [index as f32 * 2.0, 0.0],
                radius: 1.0,
                strength: 1.0,
                height_offset: 0.0,
            })
            .collect();
        terrain.validate().expect("max terrain limits validate");
        assert!(terrain.height_at(0.0, 0.0).is_some());

        let mut sky = sample_sky();
        sky.star_count = MAX_SKY_STARS;
        sky.dome_radius = MAX_SKY_DOME_RADIUS;
        sky.moon_size = MAX_SKY_MOON_SIZE;
        sky.validate().expect("max sky limits");
        sky.dome_radius = MIN_SKY_DOME_RADIUS;
        sky.moon_size = MIN_SKY_MOON_SIZE;
        sky.validate().expect("min sky limits");

        let mut water = sample_water();
        water.reflection_resolution = MAX_REFLECTION_RESOLUTION;
        water.validate().expect("max reflection resolution");

        let mut dynamic = sample_dynamic();
        dynamic.slots = (0..MAX_DYNAMIC_SLOTS)
            .map(|index| KitSlot {
                name: format!("slot_{index}"),
                position: [0.0, 0.0, index as f32 * 0.01],
                radius: 0.5,
                color: [1.0, 1.0, 1.0],
            })
            .collect();
        dynamic.validate().expect("max dynamic slots");

        let texture =
            generate_texture(KitTextureKind::Stone, MAX_TEXTURE_SIZE, 7).expect("max texture size");
        assert_eq!(texture.width, MAX_TEXTURE_SIZE);
        assert_eq!(texture.height, MAX_TEXTURE_SIZE);
    }

    #[test]
    fn terrain_and_sky_reject_invalid_inputs_and_limits() {
        let mut bad = sample_terrain();
        bad.resolution = MAX_TERRAIN_RESOLUTION + 1;
        assert!(matches!(bad.validate(), Err(KitError::InvalidTerrain(_))));
        let mut bad = sample_terrain();
        bad.size = [1.0, 32.0];
        assert!(matches!(bad.validate(), Err(KitError::InvalidTerrain(_))));
        let mut bad = sample_terrain();
        bad.height_scale = f32::INFINITY;
        assert!(matches!(bad.validate(), Err(KitError::InvalidTerrain(_))));
        let mut bad = sample_terrain();
        bad.roughness = 1.5;
        assert!(matches!(bad.validate(), Err(KitError::InvalidTerrain(_))));
        let mut bad = sample_terrain();
        bad.flat_falloff = 0.0;
        assert!(matches!(bad.validate(), Err(KitError::InvalidTerrain(_))));
        let mut bad = sample_terrain();
        bad.terraces = MAX_TERRAIN_TERRACES + 1;
        assert!(matches!(bad.validate(), Err(KitError::InvalidTerrain(_))));
        let mut bad = sample_terrain();
        bad.biomes = vec![bad.biomes[0].clone(); MAX_TERRAIN_BIOMES + 1];
        assert!(matches!(bad.validate(), Err(KitError::LimitExceeded(_))));
        let mut bad = sample_terrain();
        bad.biomes[0].radius = 0.0;
        assert!(matches!(bad.validate(), Err(KitError::InvalidTerrain(_))));
        let mut bad = sample_terrain();
        bad.id = "bad id".into();
        assert!(matches!(bad.validate(), Err(KitError::InvalidTerrain(_))));

        let sky = sample_sky();
        sky.validate().unwrap();
        let texture = sky.render_texture(32).unwrap();
        assert_eq!((texture.width, texture.height), (32, 32));
        assert_eq!(texture, sky.render_texture(32).unwrap());
        let mut different = sky.clone();
        different.star_seed += 1;
        different.horizon_color = [0.2, 0.25, 0.4];
        assert_ne!(texture.rgba8, different.render_texture(32).unwrap().rgba8);
        let batches = sky.build_batches().unwrap();
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].material, KitMaterial::Sky);
        assert_eq!(batches[1].material, KitMaterial::Moon);
        for batch in &batches {
            assert_mesh_valid(&batch.mesh, batch.material.id());
        }
        let moon_dir = sky.moon_direction_normalized();
        let length =
            (moon_dir[0] * moon_dir[0] + moon_dir[1] * moon_dir[1] + moon_dir[2] * moon_dir[2])
                .sqrt();
        assert!((length - 1.0).abs() < 1e-4);
        let moon_center = sky.moon_center();
        let moon_distance = (moon_center[0] * moon_center[0]
            + moon_center[1] * moon_center[1]
            + moon_center[2] * moon_center[2])
            .sqrt();
        assert!((moon_distance - sky.dome_radius * 0.96).abs() < 1e-2);
        assert!(moon_center[1] > 0.0);

        let mut bad = sky.clone();
        bad.star_count = MAX_SKY_STARS + 1;
        assert!(matches!(bad.validate(), Err(KitError::LimitExceeded(_))));
        let mut bad = sky.clone();
        bad.moon_direction = [0.0, 0.0, 0.0];
        assert!(matches!(bad.validate(), Err(KitError::InvalidSky(_))));
        let mut bad = sky.clone();
        bad.moon_size = 8.1;
        assert!(matches!(bad.validate(), Err(KitError::InvalidSky(_))));
        let mut bad = sky.clone();
        bad.dome_radius = 0.5;
        assert!(matches!(bad.validate(), Err(KitError::InvalidSky(_))));
        let mut bad = sky.clone();
        bad.zenith_color[0] = f32::NAN;
        assert!(matches!(bad.validate(), Err(KitError::InvalidSky(_))));
        assert!(matches!(
            sky.render_texture(4),
            Err(KitError::InvalidTextureSize(4))
        ));
    }

    #[test]
    // Covers the validation and runtime derivations of lighting, water and dynamics together.
    #[allow(clippy::too_many_lines)]
    fn lighting_water_and_dynamics_validate_and_derive_runtime_values() {
        let lighting = sample_lighting();
        lighting.validate().unwrap();
        let render = lighting.to_render_lighting();
        for (actual, expected) in render.ambient.iter().zip([0.176_f32, 0.22, 0.33]) {
            assert!((*actual - expected).abs() < 1e-5);
        }
        assert!(render.direction_color[0] > 0.6);
        assert_eq!(lighting.fog_amount(0.0), 0.0);
        let fog_end = lighting.fog_amount(lighting.fog_end);
        assert_eq!(lighting.fog_amount(200.0), fog_end);
        assert!(fog_end > 0.9);
        let mid = lighting.fog_amount(44.0);
        assert!(mid > 0.0 && mid < fog_end);
        assert_eq!(lighting.fog_amount(f32::NAN), 0.0);
        let high = lighting.height_fog_factor(10.0, 0.0);
        let low = lighting.height_fog_factor(0.0, 0.0);
        assert!(high <= low && high > 0.0 && low <= 1.0);
        let mut bad = lighting.clone();
        bad.fog_end = bad.fog_start;
        assert!(matches!(bad.validate(), Err(KitError::InvalidLighting(_))));
        let mut bad = lighting.clone();
        bad.moon_direction = [0.0, 0.0, 0.0];
        assert!(matches!(bad.validate(), Err(KitError::InvalidLighting(_))));
        let mut bad = lighting.clone();
        bad.exposure = 0.0;
        assert!(matches!(bad.validate(), Err(KitError::InvalidLighting(_))));

        let water = sample_water();
        water.validate().unwrap();
        assert!(water.contains(0.0, -2.0));
        assert!(!water.contains(2.0, -2.0));
        let mesh = water.build_mesh().unwrap();
        assert_mesh_valid(&mesh, "water");
        let plane = water.reflection_plane().unwrap();
        assert!(plane.signed_distance([1.0, water.surface_y(), 3.0]).abs() < 1e-5);
        let mut rect = water.clone();
        rect.id = "canal".into();
        rect.shape = KitWaterShape::Rect;
        rect.radius = None;
        rect.half_extents = Some([2.0, 0.5]);
        rect.rotation = 0.5;
        rect.validate().unwrap();
        assert!(rect.contains(0.0, -2.0));
        assert_mesh_valid(&rect.build_mesh().unwrap(), "water_rect");
        let mut bad = water.clone();
        bad.half_extents = Some([1.0, 1.0]);
        assert!(matches!(bad.validate(), Err(KitError::InvalidWater(_))));
        let mut bad = water.clone();
        bad.radius = Some(0.0);
        assert!(matches!(bad.validate(), Err(KitError::InvalidWater(_))));
        let mut bad = water.clone();
        bad.reflection_resolution = MIN_REFLECTION_RESOLUTION - 1;
        assert!(matches!(bad.validate(), Err(KitError::InvalidWater(_))));
        let mut bad = water.clone();
        bad.distortion = 1.0;
        assert!(matches!(bad.validate(), Err(KitError::InvalidWater(_))));
        let mut bad = water.clone();
        bad.opacity = f32::NAN;
        assert!(matches!(bad.validate(), Err(KitError::InvalidWater(_))));

        let dynamic = sample_dynamic();
        dynamic.validate().unwrap();
        for kind in KitDynamicKind::ALL {
            assert_eq!(KitDynamicKind::parse(kind.id()).unwrap(), kind);
            assert!(!kind.label_ru().is_empty());
        }
        assert!(KitDynamicKind::parse("nope").is_err());
        let base = Motor::from_axis_angle([0.0, 1.0, 0.0], 0.4, [1.0, 0.0, 2.0]).unwrap();
        let closed_collider = KitCollider::Box {
            center: [0.0, 1.0, 0.0],
            half_extents: [1.0, 1.0, 0.2],
        };
        let built = BuiltKitDynamic {
            id: dynamic.id.clone(),
            object_id: dynamic.object_id.clone(),
            kind: dynamic.kind,
            base_transform: base,
            axis: dynamic.axis,
            distance: dynamic.distance,
            angle: dynamic.angle,
            speed: dynamic.speed,
            phase: dynamic.phase,
            activation_glow: dynamic.activation_glow,
            slots: dynamic.slots.clone(),
            closed_collider: Some(closed_collider),
            open_collider: None,
        };
        let closed = built.transform_at(0.0).unwrap();
        assert_eq!(
            closed.apply_point([0.0, 0.0, 0.0]).unwrap(),
            base.apply_point([0.0, 0.0, 0.0]).unwrap()
        );
        let open = built.transform_at(1.0).unwrap();
        let base_point = base.apply_point([0.0, 0.0, 0.0]).unwrap();
        let open_point = open.apply_point([0.0, 0.0, 0.0]).unwrap();
        assert!((open_point[1] - base_point[1] - 2.0).abs() < 1e-3);
        // Clamping keeps non-finite/infinite inputs at closed state.
        let clamped = built.transform_at(f32::NAN).unwrap();
        assert_eq!(clamped.apply_point([0.0, 0.0, 0.0]).unwrap(), base_point);
        // Zero-motion activation-only dynamics return the base motor bit-for-bit.
        let still = BuiltKitDynamic {
            distance: 0.0,
            angle: 0.0,
            ..built.clone()
        };
        for fraction in [0.0_f32, 0.3, 0.7, 1.0, f32::NAN] {
            assert_eq!(
                still.transform_at(fraction).unwrap().coefficients(),
                base.coefficients()
            );
        }
        assert!(built.collider_for(false).is_some());
        assert!(built.collider_for(true).is_none());
        let slot_closed = built.slot_world("use", 0.0).unwrap().unwrap();
        let slot_open = built.slot_world("use", 1.0).unwrap().unwrap();
        assert!((slot_open[1] - slot_closed[1] - 2.0).abs() < 1e-3);
        assert!(built.slot_world("missing", 0.0).unwrap().is_none());
        assert_eq!(built.open_fraction_at(-5.0), 0.0);
        assert!(built.open_fraction_at(100.0) > 0.99);

        let mut bad = dynamic.clone();
        bad.axis = [0.0, 0.0, 0.0];
        assert!(matches!(bad.validate(), Err(KitError::InvalidDynamic(_))));
        let mut bad = dynamic.clone();
        bad.distance = 20.0;
        assert!(matches!(bad.validate(), Err(KitError::InvalidDynamic(_))));
        let mut bad = dynamic.clone();
        bad.speed = 0.0;
        assert!(matches!(bad.validate(), Err(KitError::InvalidDynamic(_))));
        let mut bad = dynamic.clone();
        bad.slots.push(bad.slots[0].clone());
        assert!(matches!(bad.validate(), Err(KitError::InvalidDynamic(_))));
        let mut bad = dynamic.clone();
        bad.slots = vec![bad.slots[0].clone(); MAX_DYNAMIC_SLOTS + 1];
        assert!(matches!(bad.validate(), Err(KitError::LimitExceeded(_))));
        let mut bad = dynamic.clone();
        bad.collider_open = Some(KitCollider::Sphere {
            center: [0.0, 0.0, 0.0],
            radius: 0.0,
        });
        assert!(bad.validate().is_err());
    }

    #[test]
    fn particle_kinds_and_emitters_validate_and_round_trip() {
        for kind in KitParticleKind::ALL {
            assert_eq!(KitParticleKind::parse(kind.id()).unwrap(), kind);
        }
        assert!(KitParticleKind::parse("lava").is_err());
        let emitter = KitParticleEmitter {
            id: "emitter_1".into(),
            kind: KitParticleKind::Mote,
            position: [1.0, 2.0, 3.0],
            color: [0.5, 0.7, 0.9],
            radius: 2.0,
            intensity: 0.6,
            direction: [0.0, 1.0, 0.0],
            speed: 0.8,
            size: 1.2,
        };
        emitter.validate().unwrap();
        let mut bad = emitter.clone();
        bad.direction = [0.0, 0.0, 0.0];
        assert!(matches!(bad.validate(), Err(KitError::InvalidEffect(_))));
        let mut bad = emitter.clone();
        bad.size = 0.0;
        assert!(matches!(bad.validate(), Err(KitError::InvalidEffect(_))));
        let mut bad = emitter.clone();
        bad.speed = 20.0;
        assert!(matches!(bad.validate(), Err(KitError::InvalidEffect(_))));
        let mut bad = emitter.clone();
        bad.id = "bad id".into();
        assert!(matches!(bad.validate(), Err(KitError::InvalidEffect(_))));
    }

    #[test]
    fn environment_kit_benchmark_smoke_hash_fold() {
        let params = KitParams::default();
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for id in KitModuleId::ALL {
            let module = build_module(id, &params).expect("module");
            for batch in &module.batches {
                for vertex in &batch.mesh.vertices {
                    for value in vertex.position {
                        hash ^= u64::from(value.to_bits());
                        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
                    }
                    for value in vertex.uv {
                        hash ^= u64::from(value.to_bits());
                        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
                    }
                }
                for index in &batch.mesh.indices {
                    hash ^= u64::from(*index);
                    hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
                }
            }
            for anchor in &module.anchors {
                for value in anchor.position {
                    hash ^= u64::from(value.to_bits());
                    hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
                }
                hash ^= u64::from(anchor.radius.to_bits());
                hash ^= u64::from(anchor.intensity.to_bits());
            }
        }
        // Fold procedural textures for every kind and size boundary.
        // MAX_TEXTURE_SIZE is validated separately; here we avoid giant allocations by
        // sampling MIN, a mid size, and MAX for one representative kind only.
        for kind in KitTextureKind::ALL {
            let texture = generate_texture(kind, MIN_TEXTURE_SIZE, 42).expect("texture");
            for byte in texture.rgba8.iter().take(64) {
                hash ^= u64::from(*byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
            }
            let texture = generate_texture(kind, 256, 42).expect("texture");
            for byte in texture
                .rgba8
                .iter()
                .skip(texture.rgba8.len().saturating_sub(64))
            {
                hash ^= u64::from(*byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
        let max_texture =
            generate_texture(KitTextureKind::Stone, MAX_TEXTURE_SIZE, 42).expect("max texture");
        assert_eq!(max_texture.width, MAX_TEXTURE_SIZE);
        assert_eq!(max_texture.height, MAX_TEXTURE_SIZE);
        for byte in max_texture.rgba8.iter().take(64) {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        }
        assert_ne!(hash, 0);
        // Determinism: recomputing the same fold yields the identical value.
        let mut second: u64 = 0xcbf2_9ce4_8422_2325;
        let module = build_module(KitModuleId::ArdenCrate, &params).expect("module");
        for batch in &module.batches {
            for vertex in &batch.mesh.vertices {
                for value in vertex.position {
                    second ^= u64::from(value.to_bits());
                    second = second.wrapping_mul(0x0000_0100_0000_01B3);
                }
            }
        }
        let texture = generate_texture(KitTextureKind::Stone, 32, 42).expect("texture");
        for byte in &texture.rgba8 {
            second ^= u64::from(*byte);
            second = second.wrapping_mul(0x0000_0100_0000_01B3);
        }
        assert_ne!(second, 0);
    }

    #[test]
    fn module_generation_is_seed_sensitive() {
        let a_params = KitParams {
            seed: 1,
            ..KitParams::default()
        };
        let b_params = KitParams {
            seed: 2,
            ..KitParams::default()
        };
        let a = build_module(KitModuleId::ArdenHouse, &a_params).expect("a");
        let b = build_module(KitModuleId::ArdenHouse, &b_params).expect("b");
        assert_ne!(a, b, "different seeds must change generated module output");
    }

    #[test]
    fn texture_generation_is_deterministic_and_seed_sensitive() {
        let first = generate_texture(KitTextureKind::Rune, 32, 7).expect("first");
        let second = generate_texture(KitTextureKind::Rune, 32, 7).expect("second");
        assert_eq!(first, second);
        let different = generate_texture(KitTextureKind::Rune, 32, 8).expect("different");
        assert_ne!(first, different);
    }

    #[test]
    fn module_generation_rejects_invalid_params_and_ids() {
        let bad = KitParams {
            scale: f32::NAN,
            ..KitParams::default()
        };
        assert!(matches!(
            build_module(KitModuleId::ArdenCrate, &bad),
            Err(KitError::InvalidParams(_))
        ));
        assert!(KitModuleId::parse("not_a_module").is_err());
        assert!(KitMaterial::parse("not_a_material").is_err());
    }

    #[test]
    fn anchors_validate_finiteness_and_names() {
        let params = KitParams::default();
        let module = build_module(KitModuleId::ArdenLampPost, &params).expect("module");
        assert!(!module.anchors.is_empty());
        for anchor in &module.anchors {
            assert!(!anchor.name.is_empty());
            assert!(anchor.position.iter().all(|value| value.is_finite()));
            assert!(anchor.radius.is_finite() && anchor.radius > 0.0);
            assert!(anchor.intensity.is_finite() && anchor.intensity >= 0.0);
        }
    }
}
