//! Deterministic, headless CPU core for an isometric RPG world (T-066a / DEMO-003).
//!
//! This module owns the tile map, grid/world and isometric screen conversions,
//! four-way `A*` pathfinding, entities, a continuous collision-aware character
//! controller, and proximity interactions. It is zero-dependency, safe, and
//! independent of rendering, windows, audio, and UI; all public operations
//! validate their inputs and return typed [`IsoError`] values instead of
//! panicking.
//!
//! # Coordinate and projection conventions
//!
//! World space is right-handed Y-up with the ground on the `XZ` plane. Grid
//! cell `(x, y)` occupies `[x * ts, (x + 1) * ts] × [y * ts, (y + 1) * ts]`
//! in `(X, Z)` and has its center at
//!
//! ```text
//! grid_to_world(x, y) = [(x + 0.5) * ts, 0.0, (y + 0.5) * ts]
//! world_to_grid([wx, wy, wz]) = (floor(wx / ts), floor(wz / ts))
//! ```
//!
//! `wy` is ignored by `world_to_grid`; out-of-map coordinates return an error.
//! The 2:1 isometric projection and its inverse on a known ground plane are
//!
//! ```text
//! screen_x = origin_x + (wx - wz) * scale
//! screen_y = origin_y + (wx + wz) * scale * 0.5 - wy * scale
//!
//! a = (screen_x - origin_x) / scale
//! b = 2.0 * (screen_y - origin_y + ground_y * scale) / scale
//! wx = 0.5 * (a + b),  wz = 0.5 * (b - a),  wy = ground_y
//! ```
//!
//! `iso_unproject` assumes the point lies on the horizontal plane
//! `y = ground_y`: height cannot be recovered from a 2D screen point without
//! that external knowledge. Angles are in radians; a character facing `yaw`
//! has forward direction `(sin(yaw), 0, cos(yaw))`, so `yaw = atan2(dx, dz)`
//! and the orientation motor is `Motor::rotation([0.0, 1.0, 0.0], yaw)`.
//!
//! # Pathfinding
//!
//! [`find_path`] uses four-way `A*` with unit step costs and the Manhattan
//! heuristic, so paths are shortest, axis-aligned, and include both endpoints.
//! Neighbors are visited in fixed order `(-1, 0), (0, -1), (0, 1), (1, 0)`,
//! the open set is a deterministic binary heap ordered by `(f, h, x, y)`, and
//! scores/closed sets use `BTreeMap`/`BTreeSet` (never `HashMap`). Both
//! endpoints must be walkable; doors follow [`Tile::is_walkable`] (open doors
//! are passable). Work is bounded by [`MAX_PATH_NODES`] and
//! [`MAX_PATH_ITERATIONS`], returning [`IsoError::PathLimitExceeded`].
//!
//! # Movement, collisions and sliding
//!
//! [`IsoWorld::move_entity`] integrates the `XZ` velocity over `dt` in fixed
//! substeps of at most `min(radius / 2, tile_size / 4)` (with a small positive
//! floor), which bounds the displacement per step below both the character
//! radius and a quarter tile and therefore prevents tunneling through walls
//! for large `dt`. Each substep tries `X` first and then `Z`, keeping the axis
//! that is free: a diagonal approach into a wall slides along it. Validity is
//! checked as a circle against the map boundary, impassable tile rectangles,
//! and other active solid entities (`Player`, `Npc`, `Door` with positive
//! radius, visited in ascending [`EntityId`] order; `Item` entities are
//! non-solid pickups). The vertical coordinate is preserved. Facing is updated
//! from the actual net displacement using `Motor::rotation` around `+Y`.
//!
//! # Interactions
//!
//! [`IsoWorld::find_interaction`] scans active entities in ascending [`EntityId`]
//! order, excluding the actor, `Player` entities, and `Npc` entities without a
//! dialogue id. A target is in range when the `XZ` distance is at most
//! `actor.interaction_range + target.radius`. The nearest target wins; exact
//! distance ties pick the lowest [`EntityId`]. [`IsoWorld::interact`] applies
//! the outcome: `Dialogue` only reports the id/name (dialogue integration is
//! DEMO-003), `Door` toggles the corresponding map door tile, and `Item`
//! deactivates the pickup.
//!
//! # Limits
//!
//! Public limits ([`MAX_TILE_MAP_DIM`], [`MAX_ENTITIES`],
//! [`MAX_PATH_NODES`], [`MAX_PATH_ITERATIONS`], [`MAX_TILE_SIZE`],
//! [`MIN_TILE_SIZE`], [`MAX_MOVE_DISTANCE`], [`MAX_MOVE_SUBSTEPS`],
//! [`MAX_NAME_LEN`]) are initial guard rails for non-MVP production use and can
//! be raised in later versions.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::fmt;

use crate::ga::Motor;

/// Maximum width or height of a tile map in cells.
pub const MAX_TILE_MAP_DIM: usize = 256;

/// Maximum number of entities in one world.
pub const MAX_ENTITIES: usize = 1024;

/// Maximum number of distinct nodes visited by one `A*` search.
pub const MAX_PATH_NODES: usize = 4096;

/// Maximum number of priority-queue pops performed by one `A*` search.
pub const MAX_PATH_ITERATIONS: usize = 16_384;

/// Largest allowed tile edge length in meters.
pub const MAX_TILE_SIZE: f32 = 64.0;

/// Smallest allowed tile edge length in meters.
pub const MIN_TILE_SIZE: f32 = 0.05;

/// Maximum bytes of displacement in a single `move_entity` call, in meters.
pub const MAX_MOVE_DISTANCE: f32 = 256.0;

/// Maximum number of collision substeps in a single `move_entity` call.
pub const MAX_MOVE_SUBSTEPS: usize = 8192;

/// Maximum number of characters in an entity name, item id, or dialogue id.
pub const MAX_NAME_LEN: usize = 128;

/// Maximum entity body radius in meters.
pub const MAX_ENTITY_RADIUS: f32 = 32.0;

/// Maximum entity interaction reach in meters.
pub const MAX_INTERACTION_RANGE: f32 = 64.0;

/// Largest accepted isometric projection scale in screen units per meter.
pub const MAX_ISO_SCALE: f32 = 1.0e6;

/// Minimum length of a collision substep in meters.
const MIN_SUBSTEP: f64 = 0.01;

/// Tolerance for map-boundary checks in meters.
const BOUNDARY_EPS: f64 = 1.0e-6;

/// Relative clearance tolerance used by circle collision tests.
const COLLISION_REL_EPS: f64 = 1.0e-6;

/// Minimum net displacement that updates character facing, in meters.
const FACING_EPS: f64 = 1.0e-6;

/// Typed errors for isometric world construction, navigation, and simulation.
#[derive(Clone, Debug, PartialEq)]
pub enum IsoError {
    /// Map dimension is zero or exceeds [`MAX_TILE_MAP_DIM`], or rows differ.
    InvalidDimensions {
        /// Offending width or row length.
        width: usize,
        /// Offending height or row count.
        height: usize,
    },
    /// Grid coordinate lies outside the tile map.
    TileOutOfBounds {
        /// Grid X coordinate.
        x: i32,
        /// Grid Y coordinate.
        y: i32,
        /// Map width.
        width: usize,
        /// Map height.
        height: usize,
    },
    /// Tile size is non-finite or outside `[MIN_TILE_SIZE, MAX_TILE_SIZE]`.
    InvalidTileSize(f32),
    /// Isometric projection scale is non-finite, non-positive, or too large.
    InvalidScale(f32),
    /// A floating-point input or computed result is `NaN`, infinite, or overflows `f32`.
    NonFiniteValue,
    /// Position is outside the map, inside an obstacle, or overlaps another solid entity.
    InvalidPosition,
    /// Radius is negative, non-finite, or exceeds [`MAX_ENTITY_RADIUS`].
    InvalidRadius(f32),
    /// Interaction range is negative, non-finite, or exceeds [`MAX_INTERACTION_RANGE`].
    InvalidRange(f32),
    /// A name, item id, or dialogue id is empty, too long, or contains control characters.
    InvalidName,
    /// A dialogue id is empty, too long, or contains control characters.
    InvalidDialogueId,
    /// A row of [`TileMap::from_rows`] contains an unknown symbol.
    InvalidMapRow {
        /// Zero-based row index.
        row: usize,
        /// Zero-based column index.
        column: usize,
        /// Offending character.
        symbol: char,
    },
    /// Requested door operation was applied to a tile that is not a door.
    NotADoor {
        /// Grid X coordinate.
        x: i32,
        /// Grid Y coordinate.
        y: i32,
    },
    /// Closing a door was blocked by an entity standing on that tile.
    DoorBlocked(EntityId),
    /// Adding an entity would exceed [`MAX_ENTITIES`] or exhaust entity ids.
    TooManyEntities,
    /// An entity with this id already exists.
    DuplicateEntity(EntityId),
    /// No entity with this id exists.
    UnknownEntity(EntityId),
    /// The referenced entity is inactive and cannot move or initiate interaction.
    InactiveEntity(EntityId),
    /// Entity position lies outside the map bounds.
    EntityOutOfBounds(EntityId),
    /// No walkable four-way route exists between start and goal.
    NoPath,
    /// `A*` exceeded its node or iteration budget.
    PathLimitExceeded {
        /// Number of distinct settled nodes.
        nodes: usize,
        /// Number of priority-queue pops.
        iterations: usize,
    },
    /// `move_entity` exceeded [`MAX_MOVE_DISTANCE`] or [`MAX_MOVE_SUBSTEPS`].
    MoveLimitExceeded,
    /// `dt` is negative or non-finite.
    InvalidDt(f32),
    /// A velocity component is non-finite.
    InvalidVelocity,
}

impl fmt::Display for IsoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => {
                write!(f, "недопустимые размеры карты: {width}x{height}")
            }
            Self::TileOutOfBounds {
                x,
                y,
                width,
                height,
            } => write!(
                f,
                "клетка ({x}, {y}) выходит за пределы карты {width}x{height}"
            ),
            Self::InvalidTileSize(size) => {
                write!(f, "недопустимый размер клетки (tile_size): {size}")
            }
            Self::InvalidScale(scale) => {
                write!(f, "недопустимый масштаб изометрии (scale): {scale}")
            }
            Self::NonFiniteValue => {
                f.write_str("значение не является конечным числом или выходит за диапазон")
            }
            Self::InvalidPosition => f.write_str("недопустимая или занятая позиция сущности"),
            Self::InvalidRadius(radius) => write!(f, "недопустимый радиус: {radius}"),
            Self::InvalidRange(range) => {
                write!(f, "недопустимая дальность взаимодействия: {range}")
            }
            Self::InvalidName => f.write_str("недопустимое имя или идентификатор"),
            Self::InvalidDialogueId => {
                f.write_str("недопустимый идентификатор диалога (dialogue id)")
            }
            Self::InvalidMapRow {
                row,
                column,
                symbol,
            } => {
                write!(
                    f,
                    "неизвестный символ карты {symbol:?} в строке {row}, столбце {column}"
                )
            }
            Self::NotADoor { x, y } => write!(f, "клетка ({x}, {y}) не является дверью"),
            Self::DoorBlocked(id) => write!(f, "дверь заблокирована сущностью {}", id.0),
            Self::TooManyEntities => f.write_str("превышен лимит сущностей"),
            Self::DuplicateEntity(id) => write!(f, "дублирующаяся сущность: {}", id.0),
            Self::UnknownEntity(id) => write!(f, "неизвестная сущность: {}", id.0),
            Self::InactiveEntity(id) => write!(f, "сущность {} неактивна", id.0),
            Self::EntityOutOfBounds(id) => write!(f, "сущность {} находится вне карты", id.0),
            Self::NoPath => f.write_str("проходимый путь не найден"),
            Self::PathLimitExceeded { nodes, iterations } => write!(
                f,
                "превышен лимит поиска пути (узлов: {nodes}, итераций: {iterations})"
            ),
            Self::MoveLimitExceeded => {
                f.write_str("превышен лимит подшагов или расстояния перемещения")
            }
            Self::InvalidDt(dt) => write!(f, "недопустимый шаг времени (dt): {dt}"),
            Self::InvalidVelocity => f.write_str("скорость содержит не конечные компоненты"),
        }
    }
}

impl std::error::Error for IsoError {}

fn validate_tile_size(tile_size: f32) -> Result<(), IsoError> {
    if !tile_size.is_finite() || !(MIN_TILE_SIZE..=MAX_TILE_SIZE).contains(&tile_size) {
        return Err(IsoError::InvalidTileSize(tile_size));
    }
    Ok(())
}

fn validate_identifier(text: &str) -> bool {
    !text.is_empty() && text.chars().count() <= MAX_NAME_LEN && !text.chars().any(char::is_control)
}

fn checked_f32(value: f64) -> Result<f32, IsoError> {
    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
        return Err(IsoError::NonFiniteValue);
    }
    Ok(value as f32)
}

/// A single tile of the isometric map.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Tile {
    /// Open ground.
    Floor,
    /// Impassable solid wall.
    Wall,
    /// Impassable water.
    Water,
    /// Door tile, either closed or open.
    Door {
        /// Whether the door leaf is currently open.
        open: bool,
    },
    /// Walkable level exit marker.
    Exit,
}

impl Tile {
    /// Floor tile.
    #[must_use]
    pub const fn floor() -> Self {
        Self::Floor
    }

    /// Wall tile.
    #[must_use]
    pub const fn wall() -> Self {
        Self::Wall
    }

    /// Water tile.
    #[must_use]
    pub const fn water() -> Self {
        Self::Water
    }

    /// Door tile with the given initial state.
    #[must_use]
    pub const fn door(open: bool) -> Self {
        Self::Door { open }
    }

    /// Exit tile.
    #[must_use]
    pub const fn exit() -> Self {
        Self::Exit
    }

    /// Whether a character may traverse this tile under the `open_doors` policy.
    ///
    /// `Floor` and `Exit` are always walkable; `Wall` and `Water` never are.
    /// An open `Door` is walkable only when `open_doors` is `true` (the normal
    /// gameplay policy), while a closed `Door` is never walkable.
    #[must_use]
    pub const fn is_walkable(self, open_doors: bool) -> bool {
        match self {
            Self::Floor | Self::Exit => true,
            Self::Wall | Self::Water => false,
            Self::Door { open } => open_doors && open,
        }
    }
}

/// World center of grid cell `(x, y)` for a tile edge length `tile_size`.
///
/// Does not check map bounds; [`TileMap::grid_to_world`] does.
pub fn grid_to_world(x: i32, y: i32, tile_size: f32) -> Result<[f32; 3], IsoError> {
    validate_tile_size(tile_size)?;
    let ts = f64::from(tile_size);
    Ok([
        checked_f32((f64::from(x) + 0.5) * ts)?,
        0.0,
        checked_f32((f64::from(y) + 0.5) * ts)?,
    ])
}

/// Grid cell containing world point `world`, using only its `X` and `Z` coordinates.
///
/// Does not check map bounds; [`TileMap::world_to_grid`] does. `world[1]` is ignored.
pub fn world_to_grid(world: [f32; 3], tile_size: f32) -> Result<(i32, i32), IsoError> {
    if world.iter().any(|value| !value.is_finite()) {
        return Err(IsoError::NonFiniteValue);
    }
    validate_tile_size(tile_size)?;
    let ts = f64::from(tile_size);
    let gx = (f64::from(world[0]) / ts).floor();
    let gz = (f64::from(world[2]) / ts).floor();
    if !gx.is_finite()
        || !gz.is_finite()
        || gx < f64::from(i32::MIN)
        || gx > f64::from(i32::MAX)
        || gz < f64::from(i32::MIN)
        || gz > f64::from(i32::MAX)
    {
        return Err(IsoError::NonFiniteValue);
    }
    Ok((gx as i32, gz as i32))
}

/// Project a world point onto 2D isometric screen coordinates.
///
/// Uses `screen_x = origin_x + (wx - wz) * scale` and
/// `screen_y = origin_y + (wx + wz) * scale * 0.5 - wy * scale`.
pub fn iso_project(world: [f32; 3], origin: [f32; 2], scale: f32) -> Result<[f32; 2], IsoError> {
    if world.iter().any(|v| !v.is_finite()) || origin.iter().any(|v| !v.is_finite()) {
        return Err(IsoError::NonFiniteValue);
    }
    if !scale.is_finite() || scale <= 0.0 || scale > MAX_ISO_SCALE {
        return Err(IsoError::InvalidScale(scale));
    }
    let wx = f64::from(world[0]);
    let wy = f64::from(world[1]);
    let wz = f64::from(world[2]);
    let scale = f64::from(scale);
    Ok([
        checked_f32(f64::from(origin[0]) + (wx - wz) * scale)?,
        checked_f32(f64::from(origin[1]) + (wx + wz) * scale * 0.5 - wy * scale)?,
    ])
}

/// Inverse of [`iso_project`] for a point known to lie on `y = ground_y`.
///
/// Solves the 2×2 linear system for `(wx, wz)` with `wy = ground_y` in `f64`.
pub fn iso_unproject(
    screen: [f32; 2],
    origin: [f32; 2],
    scale: f32,
    ground_y: f32,
) -> Result<[f32; 3], IsoError> {
    if screen.iter().any(|v| !v.is_finite())
        || origin.iter().any(|v| !v.is_finite())
        || !ground_y.is_finite()
    {
        return Err(IsoError::NonFiniteValue);
    }
    if !scale.is_finite() || scale <= 0.0 || scale > MAX_ISO_SCALE {
        return Err(IsoError::InvalidScale(scale));
    }
    let scale = f64::from(scale);
    let a = (f64::from(screen[0]) - f64::from(origin[0])) / scale;
    let b =
        2.0 * (f64::from(screen[1]) - f64::from(origin[1]) + f64::from(ground_y) * scale) / scale;
    Ok([
        checked_f32(0.5 * (a + b))?,
        ground_y,
        checked_f32(0.5 * (b - a))?,
    ])
}

/// Rectangular tile grid with a uniform tile edge length in meters.
#[derive(Clone, Debug, PartialEq)]
pub struct TileMap {
    width: usize,
    height: usize,
    tiles: Vec<Tile>,
    tile_size: f32,
}

impl TileMap {
    /// Create a `width × height` map filled with `fill` and tiles of `tile_size` meters.
    pub fn new(width: usize, height: usize, fill: Tile, tile_size: f32) -> Result<Self, IsoError> {
        if width == 0 || height == 0 || width > MAX_TILE_MAP_DIM || height > MAX_TILE_MAP_DIM {
            return Err(IsoError::InvalidDimensions { width, height });
        }
        validate_tile_size(tile_size)?;
        let count = width
            .checked_mul(height)
            .ok_or(IsoError::InvalidDimensions { width, height })?;
        Ok(Self {
            width,
            height,
            tiles: vec![fill; count],
            tile_size,
        })
    }

    /// Parse ASCII row strings into a map (row 0 is grid `y = 0`).
    ///
    /// Symbols: `.` floor, `#` wall, `~` water, `D` closed door, `d` open door,
    /// `E` exit. All rows must be equal, non-empty, of length at most
    /// [`MAX_TILE_MAP_DIM`], and there must be at most [`MAX_TILE_MAP_DIM`] rows.
    pub fn from_rows(rows: &[&str], tile_size: f32) -> Result<Self, IsoError> {
        let width = rows.first().map_or(0, |row| row.chars().count());
        if rows.is_empty()
            || rows.len() > MAX_TILE_MAP_DIM
            || width == 0
            || width > MAX_TILE_MAP_DIM
        {
            return Err(IsoError::InvalidDimensions {
                width,
                height: rows.len(),
            });
        }
        validate_tile_size(tile_size)?;
        let mut tiles = Vec::with_capacity(width * rows.len());
        for (row_index, row) in rows.iter().enumerate() {
            let row_width = row.chars().count();
            if row_width != width {
                return Err(IsoError::InvalidDimensions {
                    width: row_width,
                    height: row_index,
                });
            }
            for (column, symbol) in row.chars().enumerate() {
                let tile = match symbol {
                    '.' => Tile::Floor,
                    '#' => Tile::Wall,
                    '~' => Tile::Water,
                    'D' => Tile::door(false),
                    'd' => Tile::door(true),
                    'E' => Tile::exit(),
                    _ => {
                        return Err(IsoError::InvalidMapRow {
                            row: row_index,
                            column,
                            symbol,
                        })
                    }
                };
                tiles.push(tile);
            }
        }
        Ok(Self {
            width,
            height: rows.len(),
            tiles,
            tile_size,
        })
    }

    /// Map width in cells.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Map height in cells.
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Tile edge length in meters.
    #[must_use]
    pub const fn tile_size(&self) -> f32 {
        self.tile_size
    }

    /// Whether `(x, y)` lies inside the map.
    #[must_use]
    pub fn in_bounds(&self, x: i32, y: i32) -> bool {
        x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height
    }

    fn index(&self, x: i32, y: i32) -> Result<usize, IsoError> {
        if !self.in_bounds(x, y) {
            return Err(IsoError::TileOutOfBounds {
                x,
                y,
                width: self.width,
                height: self.height,
            });
        }
        let y_usize = usize::try_from(y).map_err(|_| IsoError::TileOutOfBounds {
            x,
            y,
            width: self.width,
            height: self.height,
        })?;
        let x_usize = usize::try_from(x).map_err(|_| IsoError::TileOutOfBounds {
            x,
            y,
            width: self.width,
            height: self.height,
        })?;
        let row = y_usize
            .checked_mul(self.width)
            .ok_or(IsoError::InvalidDimensions {
                width: self.width,
                height: self.height,
            })?;
        row.checked_add(x_usize).ok_or(IsoError::InvalidDimensions {
            width: self.width,
            height: self.height,
        })
    }

    /// Get the tile at `(x, y)`, or `None` if out of bounds.
    #[must_use]
    pub fn get(&self, x: i32, y: i32) -> Option<Tile> {
        self.in_bounds(x, y)
            .then(|| self.tiles[(y as usize) * self.width + (x as usize)])
    }

    /// Alias for [`Self::get`].
    #[must_use]
    pub fn tile_at(&self, x: i32, y: i32) -> Option<Tile> {
        self.get(x, y)
    }

    /// Replace the tile at `(x, y)`.
    pub fn set_tile(&mut self, x: i32, y: i32, tile: Tile) -> Result<(), IsoError> {
        let index = self.index(x, y)?;
        self.tiles[index] = tile;
        Ok(())
    }

    /// Whether `(x, y)` is inside the map and walkable under the open-door policy.
    #[must_use]
    pub fn is_walkable(&self, x: i32, y: i32) -> bool {
        self.get(x, y).is_some_and(|tile| tile.is_walkable(true))
    }

    /// Borrow one row of tiles.
    #[must_use]
    pub fn row(&self, y: i32) -> Option<&[Tile]> {
        if y < 0 || (y as usize) >= self.height {
            return None;
        }
        let start = (y as usize) * self.width;
        Some(&self.tiles[start..start + self.width])
    }

    /// Iterate over all cells in deterministic row-major order as `(x, y, tile)`.
    pub fn cells(&self) -> impl Iterator<Item = (i32, i32, Tile)> + '_ {
        self.tiles.iter().enumerate().map(|(index, &tile)| {
            (
                (index % self.width) as i32,
                (index / self.width) as i32,
                tile,
            )
        })
    }

    /// World-space center of cell `(x, y)`, or [`IsoError::TileOutOfBounds`].
    pub fn grid_to_world(&self, x: i32, y: i32) -> Result<[f32; 3], IsoError> {
        self.index(x, y)?;
        grid_to_world(x, y, self.tile_size)
    }

    /// Grid cell containing `world`, or [`IsoError::TileOutOfBounds`] if outside the map.
    pub fn world_to_grid(&self, world: [f32; 3]) -> Result<(i32, i32), IsoError> {
        let (x, y) = world_to_grid(world, self.tile_size)?;
        self.index(x, y)?;
        Ok((x, y))
    }

    /// Set the door at `(x, y)` to `open`; fails with [`IsoError::NotADoor`] otherwise.
    pub fn open_door(&mut self, x: i32, y: i32) -> Result<bool, IsoError> {
        self.set_door(x, y, true)
    }

    /// Set the door at `(x, y)` to closed; fails with [`IsoError::NotADoor`] otherwise.
    pub fn close_door(&mut self, x: i32, y: i32) -> Result<bool, IsoError> {
        self.set_door(x, y, false)
    }

    /// Flip the door at `(x, y)` and return its new open state.
    pub fn toggle_door(&mut self, x: i32, y: i32) -> Result<bool, IsoError> {
        let index = self.index(x, y)?;
        match self.tiles[index] {
            Tile::Door { open } => {
                self.tiles[index] = Tile::door(!open);
                Ok(!open)
            }
            _ => Err(IsoError::NotADoor { x, y }),
        }
    }

    fn set_door(&mut self, x: i32, y: i32, open: bool) -> Result<bool, IsoError> {
        let index = self.index(x, y)?;
        match self.tiles[index] {
            Tile::Door { .. } => {
                self.tiles[index] = Tile::door(open);
                Ok(open)
            }
            _ => Err(IsoError::NotADoor { x, y }),
        }
    }
}

/// One entry in the deterministic `A*` priority queue, ordered by `(f, h, x, y)`.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct PathNode {
    f: i32,
    h: i32,
    x: i32,
    y: i32,
}

/// Four-way neighbors in fixed expansion order: west, north, south, east.
const NEIGHBORS: [(i32, i32); 4] = [(-1, 0), (0, -1), (0, 1), (1, 0)];

fn heuristic(a: (i32, i32), b: (i32, i32)) -> i32 {
    (a.0 - b.0).abs() + (a.1 - b.1).abs()
}

/// Find a shortest four-way path from `start` to `goal` using [`MAX_PATH_NODES`].
pub fn find_path(
    map: &TileMap,
    start: (i32, i32),
    goal: (i32, i32),
) -> Result<Vec<(i32, i32)>, IsoError> {
    find_path_with_limit(map, start, goal, MAX_PATH_NODES)
}

/// [`find_path`] with an explicit bound on the number of distinct settled nodes.
///
/// `max_nodes` bounds the number of distinct settled nodes (including the
/// start) and is capped by [`MAX_PATH_NODES`]; zero returns
/// [`IsoError::PathLimitExceeded`].
pub fn find_path_with_limit(
    map: &TileMap,
    start: (i32, i32),
    goal: (i32, i32),
    max_nodes: usize,
) -> Result<Vec<(i32, i32)>, IsoError> {
    map.index(start.0, start.1)?;
    map.index(goal.0, goal.1)?;
    if max_nodes == 0 {
        return Err(IsoError::PathLimitExceeded {
            nodes: 0,
            iterations: 0,
        });
    }
    if !map.is_walkable(start.0, start.1) || !map.is_walkable(goal.0, goal.1) {
        return Err(IsoError::NoPath);
    }
    if start == goal {
        return Ok(vec![start]);
    }

    let budget = max_nodes.min(MAX_PATH_NODES);
    let mut g_score: BTreeMap<(i32, i32), i32> = BTreeMap::new();
    let mut came_from: BTreeMap<(i32, i32), (i32, i32)> = BTreeMap::new();
    let mut closed: BTreeSet<(i32, i32)> = BTreeSet::new();
    let mut open: BinaryHeap<Reverse<PathNode>> = BinaryHeap::new();

    let start_h = heuristic(start, goal);
    g_score.insert(start, 0);
    open.push(Reverse(PathNode {
        f: start_h,
        h: start_h,
        x: start.0,
        y: start.1,
    }));

    let mut iterations = 0usize;
    let mut settled = 0usize;
    while let Some(Reverse(node)) = open.pop() {
        iterations += 1;
        if iterations > MAX_PATH_ITERATIONS {
            return Err(IsoError::PathLimitExceeded {
                nodes: settled,
                iterations,
            });
        }
        let current = (node.x, node.y);
        if closed.contains(&current) {
            continue;
        }
        if settled >= budget {
            return Err(IsoError::PathLimitExceeded {
                nodes: settled,
                iterations,
            });
        }
        closed.insert(current);
        settled += 1;
        if current == goal {
            let mut path = vec![goal];
            let mut cursor = goal;
            while cursor != start {
                let previous = *came_from.get(&cursor).ok_or(IsoError::NoPath)?;
                path.push(previous);
                cursor = previous;
            }
            path.reverse();
            return Ok(path);
        }
        let current_g = *g_score.get(&current).ok_or(IsoError::NoPath)?;
        for (dx, dy) in NEIGHBORS {
            let next = (current.0 + dx, current.1 + dy);
            if !map.is_walkable(next.0, next.1) || closed.contains(&next) {
                continue;
            }
            let tentative_g = current_g + 1;
            let known_g = g_score.get(&next).copied();
            if known_g.map_or(true, |value| tentative_g < value) {
                g_score.insert(next, tentative_g);
                came_from.insert(next, current);
                let h = heuristic(next, goal);
                open.push(Reverse(PathNode {
                    f: tentative_g + h,
                    h,
                    x: next.0,
                    y: next.1,
                }));
            }
        }
    }
    Err(IsoError::NoPath)
}

/// Stable identifier of an entity; ordering is by numeric value for determinism.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct EntityId(pub u32);

/// Role and associated payload of an entity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EntityKind {
    /// The controllable hero.
    Player,
    /// Non-player character with an optional dialogue graph id.
    Npc {
        /// Identifier passed to the dialogue system by DEMO-003.
        dialogue: Option<String>,
    },
    /// Interactive door bound to a [`Tile::Door`] cell.
    Door,
    /// Collectible item identified by a short id.
    Item {
        /// Item identifier.
        item: String,
    },
}

impl EntityKind {
    fn validate(&self) -> Result<(), IsoError> {
        match self {
            Self::Npc { dialogue: Some(id) } => {
                if validate_identifier(id) {
                    Ok(())
                } else {
                    Err(IsoError::InvalidDialogueId)
                }
            }
            Self::Npc { dialogue: None } | Self::Player | Self::Door => Ok(()),
            Self::Item { item } => {
                if validate_identifier(item) {
                    Ok(())
                } else {
                    Err(IsoError::InvalidName)
                }
            }
        }
    }
}

/// A simulated character, door, or pickup in the isometric world.
#[derive(Clone, Debug, PartialEq)]
pub struct Entity {
    /// Stable identifier.
    pub id: EntityId,
    /// Role and role-specific data.
    pub kind: EntityKind,
    /// Display name (non-empty, at most [`MAX_NAME_LEN`] characters).
    pub name: String,
    /// World position `[x, y, z]` in meters (Y up).
    pub position: [f32; 3],
    /// Collision radius in meters; zero disables circular body overlap.
    pub radius: f32,
    /// Interaction reach added to the actor's reach when targeting this entity.
    pub interaction_range: f32,
    /// Facing orientation motor; rotation around `+Y` by `atan2(dx, dz)`.
    pub facing: Motor,
    /// Whether the entity participates in movement collisions and interactions.
    pub active: bool,
}

impl Entity {
    /// Validate fields and construct an active entity facing `+Z`.
    pub fn new(
        id: EntityId,
        kind: EntityKind,
        name: impl Into<String>,
        position: [f32; 3],
        radius: f32,
        interaction_range: f32,
    ) -> Result<Self, IsoError> {
        let name = name.into();
        validate_entity_fields(&kind, &name, position, radius, interaction_range)?;
        Ok(Self {
            id,
            kind,
            name,
            position,
            radius,
            interaction_range,
            facing: Motor::identity(),
            active: true,
        })
    }

    /// Extract the facing yaw in radians (`atan2(forward_x, forward_z)`).
    pub fn facing_yaw(&self) -> f32 {
        let forward = self
            .facing
            .transform_direction([0.0, 0.0, 1.0])
            .unwrap_or([0.0, 0.0, 1.0]);
        forward[0].atan2(forward[2])
    }
}

fn validate_entity_fields(
    kind: &EntityKind,
    name: &str,
    position: [f32; 3],
    radius: f32,
    interaction_range: f32,
) -> Result<(), IsoError> {
    if !validate_identifier(name) {
        return Err(IsoError::InvalidName);
    }
    kind.validate()?;
    if position.iter().any(|value| !value.is_finite()) {
        return Err(IsoError::NonFiniteValue);
    }
    if !radius.is_finite() || !(0.0..=MAX_ENTITY_RADIUS).contains(&radius) {
        return Err(IsoError::InvalidRadius(radius));
    }
    if !interaction_range.is_finite() || !(0.0..=MAX_INTERACTION_RANGE).contains(&interaction_range)
    {
        return Err(IsoError::InvalidRange(interaction_range));
    }
    Ok(())
}

/// Result of one controller step, including per-axis collision flags.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoveResult {
    /// Whether the position changed at all.
    pub moved: bool,
    /// New world position.
    pub position: [f32; 3],
    /// Updated facing motor.
    pub facing: Motor,
    /// Whether at least one substep was blocked along `X`.
    pub blocked_x: bool,
    /// Whether at least one substep was blocked along `Z`.
    pub blocked_z: bool,
}

/// Resolved interaction target and its kind.
#[derive(Clone, Debug, PartialEq)]
pub struct Interaction {
    /// Target entity id.
    pub entity: EntityId,
    /// Target display name for the UI.
    pub name: String,
    /// What interacting with the target will do.
    pub kind: InteractKind,
}

/// Payload of a detected interaction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InteractKind {
    /// Speak to an NPC with an optional dialogue graph id.
    Dialogue {
        /// Dialogue graph identifier, to be supplied to `dialogue.rs` by DEMO-003.
        dialogue: Option<String>,
    },
    /// Toggle the map door at the given grid cell.
    Door {
        /// Grid coordinates of the door tile.
        tile: (i32, i32),
    },
    /// Pick up an item id.
    Item {
        /// Item identifier.
        item: String,
    },
}

/// State transition produced by [`IsoWorld::interact`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InteractionOutcome {
    /// Dialogue was requested; the world state is unchanged.
    Dialogue {
        /// Target NPC id.
        entity: EntityId,
        /// Dialogue graph identifier.
        dialogue: Option<String>,
    },
    /// Door was toggled; `open` is the new state.
    Door {
        /// Target door entity id.
        entity: EntityId,
        /// Grid coordinates of the door tile.
        tile: (i32, i32),
        /// New open state.
        open: bool,
    },
    /// Item was collected and its entity deactivated.
    Item {
        /// Target item entity id.
        entity: EntityId,
        /// Item identifier.
        item: String,
    },
}

/// Complete deterministic isometric world state.
#[derive(Clone, Debug, PartialEq)]
pub struct IsoWorld {
    map: TileMap,
    entities: Vec<Entity>,
    next_id: u32,
}

/// Returns `true` when `(x, z)` with `radius` does not overlap impassable tiles or map edges.
fn circle_clear_of_tiles(map: &TileMap, x: f64, z: f64, radius: f64) -> bool {
    let ts = f64::from(map.tile_size());
    let width = map.width() as f64 * ts;
    let height = map.height() as f64 * ts;
    if x - radius < -BOUNDARY_EPS
        || x + radius > width + BOUNDARY_EPS
        || z - radius < -BOUNDARY_EPS
        || z + radius > height + BOUNDARY_EPS
    {
        return false;
    }
    let center_x = (x / ts).floor();
    let center_z = (z / ts).floor();
    if !map.is_walkable(center_x as i32, center_z as i32) {
        return false;
    }
    if radius <= 0.0 {
        return true;
    }
    let min_gx = ((x - radius) / ts).floor() as i32;
    let max_gx = ((x + radius) / ts).floor() as i32;
    let min_gz = ((z - radius) / ts).floor() as i32;
    let max_gz = ((z + radius) / ts).floor() as i32;
    let max_cell_x = map.width() as i32 - 1;
    let max_cell_z = map.height() as i32 - 1;
    let radius_sq = radius * radius * (1.0 - COLLISION_REL_EPS);
    for gy in min_gz.max(0)..=max_gz.min(max_cell_z) {
        for gx in min_gx.max(0)..=max_gx.min(max_cell_x) {
            if map.is_walkable(gx, gy) {
                continue;
            }
            let x0 = f64::from(gx) * ts;
            let z0 = f64::from(gy) * ts;
            let closest_x = x.clamp(x0, x0 + ts);
            let closest_z = z.clamp(z0, z0 + ts);
            let dx = x - closest_x;
            let dz = z - closest_z;
            if dx * dx + dz * dz < radius_sq {
                return false;
            }
        }
    }
    true
}

/// Returns `true` when `(x, z)` with `radius` is clear of all active solid entities.
fn circle_clear_of_entities(
    entities: &[Entity],
    mover_id: EntityId,
    x: f64,
    z: f64,
    radius: f64,
) -> bool {
    for other in entities {
        if other.id == mover_id || !other.active || other.radius <= 0.0 {
            continue;
        }
        if !matches!(
            other.kind,
            EntityKind::Player | EntityKind::Npc { .. } | EntityKind::Door
        ) {
            continue;
        }
        let dx = x - f64::from(other.position[0]);
        let dz = z - f64::from(other.position[2]);
        let min_dist = radius + f64::from(other.radius);
        let min_dist_sq = min_dist * min_dist * (1.0 - COLLISION_REL_EPS);
        if dx * dx + dz * dz < min_dist_sq {
            return false;
        }
    }
    true
}

impl IsoWorld {
    /// Create an empty world over `map`.
    #[must_use]
    pub fn new(map: TileMap) -> Self {
        Self {
            map,
            entities: Vec::new(),
            next_id: 1,
        }
    }

    /// Borrow the tile map.
    #[must_use]
    pub const fn map(&self) -> &TileMap {
        &self.map
    }

    /// Mutably borrow the tile map.
    ///
    /// Callers changing tiles should keep entity positions consistent (for
    /// example, avoid closing a door onto a character).
    pub fn map_mut(&mut self) -> &mut TileMap {
        &mut self.map
    }

    /// Entities in ascending [`EntityId`] order.
    #[must_use]
    pub fn entities(&self) -> &[Entity] {
        &self.entities
    }

    /// Borrow one entity by id.
    #[must_use]
    pub fn entity(&self, id: EntityId) -> Option<&Entity> {
        self.entities
            .binary_search_by_key(&id, |entity| entity.id)
            .ok()
            .map(|index| &self.entities[index])
    }

    /// Mutably borrow one entity by id.
    ///
    /// Keep the entity's finite position and collision invariants intact.
    pub fn entity_mut(&mut self, id: EntityId) -> Option<&mut Entity> {
        self.entities
            .binary_search_by_key(&id, |entity| entity.id)
            .ok()
            .map(|index| &mut self.entities[index])
    }

    /// Id of the lowest-id `Player` entity, if any.
    #[must_use]
    pub fn player_id(&self) -> Option<EntityId> {
        self.entities
            .iter()
            .find(|entity| entity.kind == EntityKind::Player)
            .map(|entity| entity.id)
    }

    /// Make `id` the sole player, converting any previous player into a silent NPC.
    pub fn set_player(&mut self, id: EntityId) -> Result<(), IsoError> {
        let index = self
            .entities
            .binary_search_by_key(&id, |entity| entity.id)
            .map_err(|_| IsoError::UnknownEntity(id))?;
        for entity in &mut self.entities {
            if entity.kind == EntityKind::Player && entity.id != id {
                entity.kind = EntityKind::Npc { dialogue: None };
            }
        }
        self.entities[index].kind = EntityKind::Player;
        Ok(())
    }

    /// Add a new entity with an auto-incremented id.
    pub fn add_entity(
        &mut self,
        kind: EntityKind,
        name: impl Into<String>,
        position: [f32; 3],
        radius: f32,
        interaction_range: f32,
    ) -> Result<EntityId, IsoError> {
        let id = EntityId(self.next_id);
        let next_id = self
            .next_id
            .checked_add(1)
            .ok_or(IsoError::TooManyEntities)?;
        self.insert_entity(id, kind, name, position, radius, interaction_range)?;
        self.next_id = next_id;
        Ok(id)
    }

    /// Add a new entity with an explicit id, updating the auto-increment counter past it.
    pub fn add_entity_with_id(
        &mut self,
        id: EntityId,
        kind: EntityKind,
        name: impl Into<String>,
        position: [f32; 3],
        radius: f32,
        interaction_range: f32,
    ) -> Result<EntityId, IsoError> {
        self.insert_entity(id, kind, name, position, radius, interaction_range)?;
        if id.0 >= self.next_id {
            self.next_id = id.0.checked_add(1).ok_or(IsoError::TooManyEntities)?;
        }
        Ok(id)
    }

    fn insert_entity(
        &mut self,
        id: EntityId,
        kind: EntityKind,
        name: impl Into<String>,
        position: [f32; 3],
        radius: f32,
        interaction_range: f32,
    ) -> Result<(), IsoError> {
        if self.entities.len() >= MAX_ENTITIES {
            return Err(IsoError::TooManyEntities);
        }
        if self
            .entities
            .binary_search_by_key(&id, |entity| entity.id)
            .is_ok()
        {
            return Err(IsoError::DuplicateEntity(id));
        }
        let entity = Entity::new(id, kind, name, position, radius, interaction_range)?;
        self.validate_position_for_kind(id, &entity.kind, entity.position, entity.radius)?;
        let index = self
            .entities
            .binary_search_by_key(&id, |item| item.id)
            .unwrap_or_else(|position| position);
        self.entities.insert(index, entity);
        Ok(())
    }

    /// Remove an entity by id and return it.
    pub fn remove_entity(&mut self, id: EntityId) -> Result<Entity, IsoError> {
        let index = self
            .entities
            .binary_search_by_key(&id, |entity| entity.id)
            .map_err(|_| IsoError::UnknownEntity(id))?;
        Ok(self.entities.remove(index))
    }

    /// Validate and set an entity's world position (including tile and body collisions).
    pub fn set_entity_position(
        &mut self,
        id: EntityId,
        position: [f32; 3],
    ) -> Result<(), IsoError> {
        let index = self
            .entities
            .binary_search_by_key(&id, |entity| entity.id)
            .map_err(|_| IsoError::UnknownEntity(id))?;
        let kind = self.entities[index].kind.clone();
        let radius = self.entities[index].radius;
        self.validate_position_for_kind(id, &kind, position, radius)?;
        self.entities[index].position = position;
        Ok(())
    }

    fn validate_position_for_kind(
        &self,
        id: EntityId,
        kind: &EntityKind,
        position: [f32; 3],
        radius: f32,
    ) -> Result<(), IsoError> {
        if position.iter().any(|value| !value.is_finite()) {
            return Err(IsoError::NonFiniteValue);
        }
        if !self.map.in_bounds(
            (f64::from(position[0]) / f64::from(self.map.tile_size())).floor() as i32,
            (f64::from(position[2]) / f64::from(self.map.tile_size())).floor() as i32,
        ) {
            return Err(IsoError::EntityOutOfBounds(id));
        }
        if *kind == EntityKind::Door {
            let (gx, gy) = self.map.world_to_grid(position)?;
            if !matches!(self.map.get(gx, gy), Some(Tile::Door { .. })) {
                return Err(IsoError::NotADoor { x: gx, y: gy });
            }
        } else if !self.can_occupy(id, position, radius) {
            return Err(IsoError::InvalidPosition);
        }
        Ok(())
    }

    /// Whether a circle of `radius` at `position` can be occupied by `mover_id`.
    #[must_use]
    pub fn can_occupy(&self, mover_id: EntityId, position: [f32; 3], radius: f32) -> bool {
        if position.iter().any(|value| !value.is_finite()) || !radius.is_finite() || radius < 0.0 {
            return false;
        }
        let x = f64::from(position[0]);
        let z = f64::from(position[2]);
        let r = f64::from(radius);
        circle_clear_of_tiles(&self.map, x, z, r)
            && circle_clear_of_entities(&self.entities, mover_id, x, z, r)
    }

    /// Open the map door at `(x, y)`, rejecting occupied doorways.
    pub fn open_door(&mut self, x: i32, y: i32) -> Result<bool, IsoError> {
        self.set_door_state(x, y, Some(true))
    }

    /// Close the map door at `(x, y)`, rejecting occupied doorways.
    pub fn close_door(&mut self, x: i32, y: i32) -> Result<bool, IsoError> {
        self.set_door_state(x, y, Some(false))
    }

    /// Toggle the map door at `(x, y)` and return its new state.
    pub fn toggle_door(&mut self, x: i32, y: i32) -> Result<bool, IsoError> {
        self.set_door_state(x, y, None)
    }

    fn set_door_state(&mut self, x: i32, y: i32, open: Option<bool>) -> Result<bool, IsoError> {
        let would_close = matches!(open, Some(false))
            || (open.is_none() && matches!(self.map.get(x, y), Some(Tile::Door { open: true })));
        if would_close {
            for entity in &self.entities {
                if !entity.active || matches!(entity.kind, EntityKind::Door) {
                    continue;
                }
                if self.map.world_to_grid(entity.position) == Ok((x, y)) {
                    return Err(IsoError::DoorBlocked(entity.id));
                }
            }
        }
        match open {
            Some(true) => self.map.open_door(x, y),
            Some(false) => self.map.close_door(x, y),
            None => self.map.toggle_door(x, y),
        }
    }

    /// Integrate `desired_velocity` over `dt` seconds with axis-separated substeps.
    ///
    /// Only the `X` and `Z` velocity components are used; `Y` is preserved.
    /// `dt` must be finite and non-negative, and the total displacement must be
    /// within [`MAX_MOVE_DISTANCE`] and [`MAX_MOVE_SUBSTEPS`].
    pub fn move_entity(
        &mut self,
        id: EntityId,
        desired_velocity: [f32; 3],
        dt: f32,
    ) -> Result<MoveResult, IsoError> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(IsoError::InvalidDt(dt));
        }
        if desired_velocity.iter().any(|value| !value.is_finite()) {
            return Err(IsoError::InvalidVelocity);
        }
        let index = self
            .entities
            .binary_search_by_key(&id, |entity| entity.id)
            .map_err(|_| IsoError::UnknownEntity(id))?;
        if !self.entities[index].active {
            return Err(IsoError::InactiveEntity(id));
        }
        let start = self.entities[index].position;
        let radius = self.entities[index].radius;
        let original_facing = self.entities[index].facing;
        let dx = f64::from(desired_velocity[0]) * f64::from(dt);
        let dz = f64::from(desired_velocity[2]) * f64::from(dt);
        let distance = (dx * dx + dz * dz).sqrt();
        if !distance.is_finite() || distance > f64::from(MAX_MOVE_DISTANCE) {
            return Err(IsoError::MoveLimitExceeded);
        }
        let max_step = (f64::from(radius) * 0.5)
            .min(f64::from(self.map.tile_size()) * 0.25)
            .max(MIN_SUBSTEP);
        let steps = (distance / max_step).ceil() as usize;
        if steps > MAX_MOVE_SUBSTEPS {
            return Err(IsoError::MoveLimitExceeded);
        }
        if steps == 0 {
            return Ok(MoveResult {
                moved: false,
                position: start,
                facing: original_facing,
                blocked_x: false,
                blocked_z: false,
            });
        }

        let step_x = dx / steps as f64;
        let step_z = dz / steps as f64;
        let mut cur_x = f64::from(start[0]);
        let mut cur_z = f64::from(start[2]);
        let mut blocked_x = false;
        let mut blocked_z = false;
        for _ in 0..steps {
            if step_x != 0.0 {
                let next_x = cur_x + step_x;
                let candidate_x = checked_f32(next_x)?;
                let check_z = checked_f32(cur_z)?;
                if self.can_occupy(id, [candidate_x, start[1], check_z], radius) {
                    cur_x = next_x;
                } else {
                    blocked_x = true;
                }
            }
            if step_z != 0.0 {
                let next_z = cur_z + step_z;
                let candidate_z = checked_f32(next_z)?;
                let check_x = checked_f32(cur_x)?;
                if self.can_occupy(id, [check_x, start[1], candidate_z], radius) {
                    cur_z = next_z;
                } else {
                    blocked_z = true;
                }
            }
        }
        let position = [checked_f32(cur_x)?, start[1], checked_f32(cur_z)?];
        let moved = position != start;
        let facing = if moved {
            let moved_x = f64::from(position[0]) - f64::from(start[0]);
            let moved_z = f64::from(position[2]) - f64::from(start[2]);
            if (moved_x * moved_x + moved_z * moved_z).sqrt() > FACING_EPS {
                Motor::rotation([0.0, 1.0, 0.0], moved_x.atan2(moved_z) as f32)
                    .map_err(|_| IsoError::NonFiniteValue)?
            } else {
                original_facing
            }
        } else {
            original_facing
        };
        self.entities[index].position = position;
        self.entities[index].facing = facing;
        Ok(MoveResult {
            moved,
            position,
            facing,
            blocked_x,
            blocked_z,
        })
    }

    /// Find the nearest active interactable entity for `actor_id`.
    ///
    /// Targets are ordered by `XZ` distance and then by ascending [`EntityId`].
    pub fn find_interaction(&self, actor_id: EntityId) -> Result<Option<Interaction>, IsoError> {
        let index = self
            .entities
            .binary_search_by_key(&actor_id, |entity| entity.id)
            .map_err(|_| IsoError::UnknownEntity(actor_id))?;
        let actor = &self.entities[index];
        if !actor.active {
            return Err(IsoError::InactiveEntity(actor_id));
        }
        let actor_pos = actor.position;
        let actor_reach = f64::from(actor.interaction_range);
        if actor_pos.iter().any(|v| !v.is_finite()) {
            return Err(IsoError::NonFiniteValue);
        }
        let ax = f64::from(actor_pos[0]);
        let az = f64::from(actor_pos[2]);

        let mut best: Option<(f64, EntityId, InteractKind, String)> = None;
        for entity in &self.entities {
            if entity.id == actor_id || !entity.active {
                continue;
            }
            let dx = ax - f64::from(entity.position[0]);
            let dz = az - f64::from(entity.position[2]);
            let distance_sq = dx * dx + dz * dz;
            let reach = actor_reach + f64::from(entity.radius);
            if distance_sq > reach * reach {
                continue;
            }
            let kind = match &entity.kind {
                EntityKind::Npc { dialogue: Some(id) } => InteractKind::Dialogue {
                    dialogue: Some(id.clone()),
                },
                EntityKind::Door => {
                    let tile = self.map.world_to_grid(entity.position)?;
                    if !matches!(self.map.get(tile.0, tile.1), Some(Tile::Door { .. })) {
                        return Err(IsoError::NotADoor {
                            x: tile.0,
                            y: tile.1,
                        });
                    }
                    InteractKind::Door { tile }
                }
                EntityKind::Item { item } => InteractKind::Item { item: item.clone() },
                EntityKind::Player | EntityKind::Npc { dialogue: None } => continue,
            };
            let better = match &best {
                Some((best_sq, best_id, _, _)) => {
                    distance_sq < *best_sq || (distance_sq == *best_sq && entity.id < *best_id)
                }
                None => true,
            };
            if better {
                best = Some((distance_sq, entity.id, kind, entity.name.clone()));
            }
        }
        Ok(best.map(|(_, entity, kind, name)| Interaction { entity, name, kind }))
    }

    /// Resolve the nearest interaction and apply its state transition.
    pub fn interact(&mut self, actor_id: EntityId) -> Result<Option<InteractionOutcome>, IsoError> {
        let Some(interaction) = self.find_interaction(actor_id)? else {
            return Ok(None);
        };
        match interaction.kind {
            InteractKind::Dialogue { dialogue } => Ok(Some(InteractionOutcome::Dialogue {
                entity: interaction.entity,
                dialogue,
            })),
            InteractKind::Door { tile } => {
                let open = self.toggle_door(tile.0, tile.1)?;
                Ok(Some(InteractionOutcome::Door {
                    entity: interaction.entity,
                    tile,
                    open,
                }))
            }
            InteractKind::Item { item } => {
                let index = self
                    .entities
                    .binary_search_by_key(&interaction.entity, |entity| entity.id)
                    .map_err(|_| IsoError::UnknownEntity(interaction.entity))?;
                self.entities[index].active = false;
                Ok(Some(InteractionOutcome::Item {
                    entity: interaction.entity,
                    item,
                }))
            }
        }
    }
}

/// Free-function form of [`IsoWorld::move_entity`].
///
/// Only the `X`/`Z` velocity components are used, `dt` must be finite and
/// non-negative, and the total displacement is bounded by
/// [`MAX_MOVE_DISTANCE`] and [`MAX_MOVE_SUBSTEPS`].
pub fn move_entity(
    world: &mut IsoWorld,
    id: EntityId,
    velocity: [f32; 3],
    dt: f32,
) -> Result<MoveResult, IsoError> {
    world.move_entity(id, velocity, dt)
}

/// Alias of [`move_entity`] using the `move_character` name from the task spec.
pub fn move_character(
    world: &mut IsoWorld,
    id: EntityId,
    velocity: [f32; 3],
    dt: f32,
) -> Result<MoveResult, IsoError> {
    world.move_entity(id, velocity, dt)
}

/// Free-function form of [`IsoWorld::find_interaction`].
pub fn find_interaction(
    world: &IsoWorld,
    actor_id: EntityId,
) -> Result<Option<Interaction>, IsoError> {
    world.find_interaction(actor_id)
}

/// Free-function form of [`IsoWorld::interact`].
pub fn interact(
    world: &mut IsoWorld,
    actor_id: EntityId,
) -> Result<Option<InteractionOutcome>, IsoError> {
    world.interact(actor_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::error::Error as StdError;

    fn assert_close(actual: f32, expected: f32) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= 1e-4,
            "expected {expected}, got {actual} (diff {diff})"
        );
    }

    fn assert_point_close(actual: [f32; 3], expected: [f32; 3]) {
        for (a, e) in actual.iter().zip(expected.iter()) {
            assert_close(*a, *e);
        }
    }

    fn open_map(rows: &[&str]) -> TileMap {
        TileMap::from_rows(rows, 1.0).expect("valid map")
    }

    fn floor_map(width: usize, height: usize) -> TileMap {
        TileMap::new(width, height, Tile::Floor, 1.0).expect("valid map")
    }

    fn make_world(rows: &[&str]) -> IsoWorld {
        IsoWorld::new(open_map(rows))
    }

    fn add_player(world: &mut IsoWorld, x: i32, y: i32) -> EntityId {
        let position = grid_to_world(x, y, 1.0).expect("tile center");
        world
            .add_entity(EntityKind::Player, "hero", position, 0.2, 1.0)
            .expect("player")
    }

    fn assert_path_valid(map: &TileMap, start: (i32, i32), goal: (i32, i32), path: &[(i32, i32)]) {
        assert!(!path.is_empty());
        assert_eq!(path[0], start);
        assert_eq!(path[path.len() - 1], goal);
        let mut seen = std::collections::BTreeSet::new();
        for &(x, y) in path {
            assert!(map.in_bounds(x, y));
            assert!(map.is_walkable(x, y));
            assert!(seen.insert((x, y)), "duplicate cell ({x}, {y})");
        }
        for pair in path.windows(2) {
            let (x0, y0) = pair[0];
            let (x1, y1) = pair[1];
            let dx = (x0 - x1).abs();
            let dy = (y0 - y1).abs();
            assert_eq!(dx + dy, 1, "non-adjacent step");
        }
    }

    #[test]
    fn limit_constants_match_spec() {
        assert_eq!(MAX_TILE_MAP_DIM, 256);
        assert_eq!(MAX_ENTITIES, 1024);
        assert_eq!(MAX_PATH_NODES, 4_096);
        assert_eq!(MAX_PATH_ITERATIONS, 16_384);
        assert_eq!(MAX_TILE_SIZE, 64.0);
        assert_eq!(MIN_TILE_SIZE, 0.05);
        assert_eq!(MAX_MOVE_DISTANCE, 256.0);
        assert_eq!(MAX_MOVE_SUBSTEPS, 8_192);
        assert_eq!(MAX_NAME_LEN, 128);
        assert_eq!(MAX_ENTITY_RADIUS, 32.0);
        assert_eq!(MAX_INTERACTION_RANGE, 64.0);
        assert_eq!(MAX_ISO_SCALE, 1.0e6);
    }

    #[test]
    fn tile_walkability_matrix() {
        assert!(Tile::Floor.is_walkable(true));
        assert!(Tile::Floor.is_walkable(false));
        assert!(Tile::Exit.is_walkable(true));
        assert!(Tile::Exit.is_walkable(false));
        assert!(!Tile::Wall.is_walkable(true));
        assert!(!Tile::Wall.is_walkable(false));
        assert!(!Tile::Water.is_walkable(true));
        assert!(!Tile::Water.is_walkable(false));
        assert!(!Tile::door(false).is_walkable(true));
        assert!(!Tile::door(false).is_walkable(false));
        assert!(Tile::door(true).is_walkable(true));
        assert!(!Tile::door(true).is_walkable(false));
    }

    #[test]
    fn tile_constructors() {
        assert_eq!(Tile::floor(), Tile::Floor);
        assert_eq!(Tile::wall(), Tile::Wall);
        assert_eq!(Tile::water(), Tile::Water);
        assert_eq!(Tile::door(true), Tile::Door { open: true });
        assert_eq!(Tile::door(false), Tile::Door { open: false });
        assert_eq!(Tile::exit(), Tile::Exit);
    }

    #[test]
    fn iso_error_display_and_error_impl() {
        fn assert_error<E: StdError>() {}
        assert_error::<IsoError>();
        let cases = [
            (
                IsoError::InvalidDimensions {
                    width: 3,
                    height: 4,
                },
                "недопустимые размеры карты",
            ),
            (
                IsoError::TileOutOfBounds {
                    x: 1,
                    y: 2,
                    width: 3,
                    height: 4,
                },
                "выходит за пределы карты",
            ),
            (IsoError::InvalidTileSize(1.0), "недопустимый размер клетки"),
            (
                IsoError::InvalidScale(1.0),
                "недопустимый масштаб изометрии",
            ),
            (IsoError::NonFiniteValue, "не является конечным числом"),
            (
                IsoError::InvalidPosition,
                "недопустимая или занятая позиция",
            ),
            (IsoError::InvalidRadius(1.0), "недопустимый радиус"),
            (
                IsoError::InvalidRange(1.0),
                "недопустимая дальность взаимодействия",
            ),
            (IsoError::InvalidName, "недопустимое имя или идентификатор"),
            (
                IsoError::InvalidDialogueId,
                "недопустимый идентификатор диалога",
            ),
            (
                IsoError::InvalidMapRow {
                    row: 0,
                    column: 1,
                    symbol: 'x',
                },
                "неизвестный символ карты",
            ),
            (IsoError::NotADoor { x: 1, y: 2 }, "не является дверью"),
            (
                IsoError::DoorBlocked(EntityId(7)),
                "дверь заблокирована сущностью",
            ),
            (IsoError::TooManyEntities, "превышен лимит сущностей"),
            (
                IsoError::DuplicateEntity(EntityId(3)),
                "дублирующаяся сущность",
            ),
            (IsoError::UnknownEntity(EntityId(9)), "неизвестная сущность"),
            (IsoError::InactiveEntity(EntityId(4)), "неактивна"),
            (
                IsoError::EntityOutOfBounds(EntityId(2)),
                "находится вне карты",
            ),
            (IsoError::NoPath, "проходимый путь не найден"),
            (
                IsoError::PathLimitExceeded {
                    nodes: 1,
                    iterations: 2,
                },
                "превышен лимит поиска пути",
            ),
            (IsoError::MoveLimitExceeded, "превышен лимит подшагов"),
            (IsoError::InvalidDt(-0.5), "недопустимый шаг времени"),
            (
                IsoError::InvalidVelocity,
                "скорость содержит не конечные компоненты",
            ),
        ];
        for (err, expected) in cases {
            let text = err.to_string();
            assert!(
                text.contains(expected),
                "display {text:?} missing {expected:?}"
            );
            assert!(
                text.chars().any(|ch| {
                    ('\u{0410}'..='\u{044f}').contains(&ch) || ch == '\u{0401}' || ch == '\u{0451}'
                }),
                "display {text:?} должен содержать кириллицу"
            );
        }
        assert_eq!(IsoError::NoPath.clone(), IsoError::NoPath);
    }

    #[test]
    fn tile_map_new_validation() {
        assert_eq!(
            TileMap::new(0, 5, Tile::Floor, 1.0).unwrap_err(),
            IsoError::InvalidDimensions {
                width: 0,
                height: 5
            }
        );
        assert_eq!(
            TileMap::new(5, 0, Tile::Floor, 1.0).unwrap_err(),
            IsoError::InvalidDimensions {
                width: 5,
                height: 0
            }
        );
        assert_eq!(
            TileMap::new(MAX_TILE_MAP_DIM + 1, 1, Tile::Floor, 1.0).unwrap_err(),
            IsoError::InvalidDimensions {
                width: MAX_TILE_MAP_DIM + 1,
                height: 1
            }
        );
        assert_eq!(
            TileMap::new(1, MAX_TILE_MAP_DIM + 1, Tile::Floor, 1.0).unwrap_err(),
            IsoError::InvalidDimensions {
                width: 1,
                height: MAX_TILE_MAP_DIM + 1
            }
        );
        assert_eq!(
            TileMap::new(2, 2, Tile::Floor, 0.0).unwrap_err(),
            IsoError::InvalidTileSize(0.0)
        );
        assert_eq!(
            TileMap::new(2, 2, Tile::Floor, -1.0).unwrap_err(),
            IsoError::InvalidTileSize(-1.0)
        );
        assert_eq!(
            TileMap::new(2, 2, Tile::Floor, MAX_TILE_SIZE + 1.0).unwrap_err(),
            IsoError::InvalidTileSize(MAX_TILE_SIZE + 1.0)
        );
        assert!(matches!(
            TileMap::new(2, 2, Tile::Floor, f32::NAN),
            Err(IsoError::InvalidTileSize(_))
        ));
    }

    #[test]
    fn tile_map_new_fills_and_accessors() {
        let map = TileMap::new(3, 2, Tile::Wall, 2.0).expect("map");
        assert_eq!(map.width(), 3);
        assert_eq!(map.height(), 2);
        assert_eq!(map.tile_size(), 2.0);
        assert_eq!(map.get(0, 0), Some(Tile::Wall));
        assert_eq!(map.get(2, 1), Some(Tile::Wall));
        assert!(map.in_bounds(0, 0));
        assert!(map.in_bounds(2, 1));
        assert!(!map.in_bounds(3, 0));
        assert!(!map.in_bounds(0, 2));
        assert!(!map.in_bounds(-1, 0));
    }

    #[test]
    fn from_rows_parses_all_symbols() {
        let map = TileMap::from_rows(&["..#", "~Dd", "..E"], 1.0).expect("map");
        assert_eq!(map.get(0, 0), Some(Tile::Floor));
        assert_eq!(map.get(2, 0), Some(Tile::Wall));
        assert_eq!(map.get(0, 1), Some(Tile::Water));
        assert_eq!(map.get(1, 1), Some(Tile::Door { open: false }));
        assert_eq!(map.get(2, 1), Some(Tile::Door { open: true }));
        assert_eq!(map.get(2, 2), Some(Tile::Exit));
        assert_eq!(map.width(), 3);
        assert_eq!(map.height(), 3);
    }

    #[test]
    fn from_rows_rejects_bad_input() {
        assert_eq!(
            TileMap::from_rows(&[], 1.0).unwrap_err(),
            IsoError::InvalidDimensions {
                width: 0,
                height: 0
            }
        );
        assert_eq!(
            TileMap::from_rows(&[""], 1.0).unwrap_err(),
            IsoError::InvalidDimensions {
                width: 0,
                height: 1
            }
        );
        assert_eq!(
            TileMap::from_rows(&["...", ".."], 1.0).unwrap_err(),
            IsoError::InvalidDimensions {
                width: 2,
                height: 1
            }
        );
        assert_eq!(
            TileMap::from_rows(&[".x."], 1.0).unwrap_err(),
            IsoError::InvalidMapRow {
                row: 0,
                column: 1,
                symbol: 'x'
            }
        );
        assert_eq!(
            TileMap::from_rows(&["\u{00e9}"], 1.0).unwrap_err(),
            IsoError::InvalidMapRow {
                row: 0,
                column: 0,
                symbol: '\u{00e9}'
            }
        );
        assert_eq!(
            TileMap::from_rows(&["."], 0.0).unwrap_err(),
            IsoError::InvalidTileSize(0.0)
        );
        let long_row = ".".repeat(MAX_TILE_MAP_DIM + 1);
        assert_eq!(
            TileMap::from_rows(&[long_row.as_str()], 1.0).unwrap_err(),
            IsoError::InvalidDimensions {
                width: MAX_TILE_MAP_DIM + 1,
                height: 1
            }
        );
        let many_rows: Vec<&str> = (0..=MAX_TILE_MAP_DIM).map(|_| ".").collect();
        assert_eq!(
            TileMap::from_rows(&many_rows, 1.0).unwrap_err(),
            IsoError::InvalidDimensions {
                width: 1,
                height: MAX_TILE_MAP_DIM + 1
            }
        );
    }

    #[test]
    fn tile_map_get_set_and_cells() {
        let mut map = open_map(&["..#", "..."]);
        assert_eq!(map.get(0, 0), Some(Tile::Floor));
        assert_eq!(map.tile_at(2, 0), Some(Tile::Wall));
        assert_eq!(map.get(3, 0), None);
        assert_eq!(map.get(0, -1), None);
        map.set_tile(0, 0, Tile::Wall).expect("set");
        assert_eq!(map.get(0, 0), Some(Tile::Wall));
        assert_eq!(
            map.set_tile(3, 0, Tile::Floor).unwrap_err(),
            IsoError::TileOutOfBounds {
                x: 3,
                y: 0,
                width: 3,
                height: 2
            }
        );
        assert_eq!(map.cells().count(), 6);
        let mut cells = map.cells();
        assert_eq!(cells.next(), Some((0, 0, Tile::Wall)));
        assert_eq!(cells.next(), Some((1, 0, Tile::Floor)));
        assert_eq!(cells.next(), Some((2, 0, Tile::Wall)));
        assert_eq!(cells.next(), Some((0, 1, Tile::Floor)));
        let row = map.row(1).expect("row");
        assert_eq!(row.len(), 3);
        assert!(map.row(2).is_none());
        assert!(map.row(-1).is_none());
    }

    #[test]
    fn tile_map_door_helpers() {
        let mut map = open_map(&[".D."]);
        assert_eq!(map.get(1, 0), Some(Tile::Door { open: false }));
        assert!(!map.is_walkable(1, 0));
        assert!(map.open_door(1, 0).expect("open"));
        assert_eq!(map.get(1, 0), Some(Tile::Door { open: true }));
        assert!(map.is_walkable(1, 0));
        assert!(!map.close_door(1, 0).expect("close"));
        assert!(map.toggle_door(1, 0).expect("toggle"));
        assert!(!map.toggle_door(1, 0).expect("toggle"));
        assert_eq!(map.get(1, 0), Some(Tile::Door { open: false }));
        assert_eq!(
            map.open_door(0, 0).unwrap_err(),
            IsoError::NotADoor { x: 0, y: 0 }
        );
        assert_eq!(
            map.close_door(2, 0).unwrap_err(),
            IsoError::NotADoor { x: 2, y: 0 }
        );
        assert_eq!(
            map.toggle_door(0, 0).unwrap_err(),
            IsoError::NotADoor { x: 0, y: 0 }
        );
    }

    #[test]
    fn tile_map_grid_conversions() {
        let map = open_map(&["...", "...", "..."]);
        assert_eq!(map.grid_to_world(2, 1).expect("center"), [2.5, 0.0, 1.5]);
        assert_eq!(map.world_to_grid([2.5, 9.0, 1.5]).expect("grid"), (2, 1));
        assert_eq!(
            map.grid_to_world(3, 0).unwrap_err(),
            IsoError::TileOutOfBounds {
                x: 3,
                y: 0,
                width: 3,
                height: 3
            }
        );
        assert_eq!(
            map.world_to_grid([9.0, 0.0, 0.0]).unwrap_err(),
            IsoError::TileOutOfBounds {
                x: 9,
                y: 0,
                width: 3,
                height: 3
            }
        );
    }

    #[test]
    fn grid_to_world_center_formula() {
        assert_eq!(grid_to_world(0, 0, 1.0).expect("center"), [0.5, 0.0, 0.5]);
        assert_eq!(grid_to_world(2, 3, 2.0).expect("center"), [5.0, 0.0, 7.0]);
        assert_eq!(
            grid_to_world(-1, -2, 1.0).expect("center"),
            [-0.5, 0.0, -1.5]
        );
    }

    #[test]
    fn world_to_grid_floor_and_ignores_y() {
        assert_eq!(world_to_grid([5.0, 99.0, 7.0], 2.0).expect("grid"), (2, 3));
        assert_eq!(world_to_grid([0.5, 0.0, 0.5], 1.0).expect("grid"), (0, 0));
        assert_eq!(
            world_to_grid([1.99, 0.0, 0.001], 1.0).expect("grid"),
            (1, 0)
        );
        assert_eq!(
            world_to_grid([-0.5, 0.0, -1.5], 1.0).expect("grid"),
            (-1, -2)
        );
    }

    #[test]
    fn grid_world_round_trip() {
        for x in -3..=3 {
            for y in -3..=3 {
                let world = grid_to_world(x, y, 1.0).expect("center");
                assert_eq!(world_to_grid(world, 1.0).expect("grid"), (x, y));
            }
        }
    }

    #[test]
    fn conversion_errors() {
        assert_eq!(
            grid_to_world(0, 0, 0.0).unwrap_err(),
            IsoError::InvalidTileSize(0.0)
        );
        assert_eq!(
            grid_to_world(0, 0, -1.0).unwrap_err(),
            IsoError::InvalidTileSize(-1.0)
        );
        assert!(matches!(
            grid_to_world(0, 0, f32::NAN),
            Err(IsoError::InvalidTileSize(_))
        ));
        assert_eq!(
            grid_to_world(0, 0, 65.0).unwrap_err(),
            IsoError::InvalidTileSize(65.0)
        );
        assert_eq!(
            world_to_grid([f32::NAN, 0.0, 0.0], 1.0).unwrap_err(),
            IsoError::NonFiniteValue
        );
        assert_eq!(
            world_to_grid([0.0, 0.0, 0.0], 0.0).unwrap_err(),
            IsoError::InvalidTileSize(0.0)
        );
        assert_eq!(
            world_to_grid([1.0e30, 0.0, 0.0], 1.0).unwrap_err(),
            IsoError::NonFiniteValue
        );
    }

    #[test]
    fn iso_project_golden_values() {
        let screen = iso_project([2.0, 3.0, 5.0], [10.0, 20.0], 2.0).expect("project");
        assert_close(screen[0], 4.0);
        assert_close(screen[1], 21.0);
    }

    #[test]
    fn iso_unproject_golden_values() {
        let world = iso_unproject([4.0, 21.0], [10.0, 20.0], 2.0, 3.0).expect("unproject");
        assert_close(world[0], 2.0);
        assert_close(world[1], 3.0);
        assert_close(world[2], 5.0);
    }

    #[test]
    fn iso_project_unproject_round_trip() {
        let origin = [10.0, 20.0];
        let scale = 2.0;
        let worlds = [
            [0.0, 0.0, 0.0],
            [3.0, 1.5, -2.0],
            [-7.0, 4.0, 5.0],
            [12.5, 0.0, -3.25],
        ];
        for world in worlds {
            let screen = iso_project(world, origin, scale).expect("project");
            let back = iso_unproject(screen, origin, scale, world[1]).expect("unproject");
            assert_point_close(back, world);
        }
    }

    #[test]
    fn iso_projection_errors() {
        assert_eq!(
            iso_project([0.0, 0.0, 0.0], [0.0, 0.0], 0.0).unwrap_err(),
            IsoError::InvalidScale(0.0)
        );
        assert_eq!(
            iso_project([0.0, 0.0, 0.0], [0.0, 0.0], -1.0).unwrap_err(),
            IsoError::InvalidScale(-1.0)
        );
        assert!(matches!(
            iso_project([0.0, 0.0, 0.0], [0.0, 0.0], f32::NAN),
            Err(IsoError::InvalidScale(_))
        ));
        assert_eq!(
            iso_project([0.0, 0.0, 0.0], [0.0, 0.0], 1.0e7).unwrap_err(),
            IsoError::InvalidScale(1.0e7)
        );
        assert_eq!(
            iso_project([f32::NAN, 0.0, 0.0], [0.0, 0.0], 1.0).unwrap_err(),
            IsoError::NonFiniteValue
        );
        assert_eq!(
            iso_project([0.0, 0.0, 0.0], [f32::NAN, 0.0], 1.0).unwrap_err(),
            IsoError::NonFiniteValue
        );
        assert!(iso_project([0.0, 0.0, 0.0], [0.0, 0.0], MAX_ISO_SCALE).is_ok());
        assert_eq!(
            iso_unproject([0.0, 0.0], [0.0, 0.0], 0.0, 0.0).unwrap_err(),
            IsoError::InvalidScale(0.0)
        );
        assert_eq!(
            iso_unproject([0.0, 0.0], [0.0, 0.0], 1.0, f32::NAN).unwrap_err(),
            IsoError::NonFiniteValue
        );
    }

    #[test]
    fn find_path_straight_line() {
        let map = TileMap::from_rows(&["....."], 1.0).expect("map");
        let path = find_path(&map, (0, 0), (4, 0)).expect("path");
        assert_eq!(path, vec![(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]);
        assert_path_valid(&map, (0, 0), (4, 0), &path);
    }

    #[test]
    fn find_path_l_shape_golden() {
        let map = open_map(&[".#.", ".#.", "..."]);
        let path = find_path(&map, (0, 0), (2, 2)).expect("path");
        assert_eq!(path, vec![(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)]);
        assert_path_valid(&map, (0, 0), (2, 2), &path);
    }

    #[test]
    fn find_path_start_equals_goal() {
        let map = open_map(&["..."]);
        let path = find_path(&map, (1, 0), (1, 0)).expect("path");
        assert_eq!(path, vec![(1, 0)]);
    }

    #[test]
    fn find_path_no_path_cases() {
        let wall_map = open_map(&[".....", ".....", "#####", ".....", "....."]);
        assert_eq!(
            find_path(&wall_map, (0, 0), (4, 4)).unwrap_err(),
            IsoError::NoPath
        );
        let water_map = open_map(&[".~."]);
        assert_eq!(
            find_path(&water_map, (0, 0), (2, 0)).unwrap_err(),
            IsoError::NoPath
        );
        let door_map = open_map(&[".D."]);
        assert_eq!(
            find_path(&door_map, (0, 0), (2, 0)).unwrap_err(),
            IsoError::NoPath
        );
        let wall_start = open_map(&["#.."]);
        assert_eq!(
            find_path(&wall_start, (0, 0), (2, 0)).unwrap_err(),
            IsoError::NoPath
        );
    }

    #[test]
    fn find_path_open_door_and_bounds() {
        let mut map = open_map(&[".d."]);
        let path = find_path(&map, (0, 0), (2, 0)).expect("path");
        assert_eq!(path, vec![(0, 0), (1, 0), (2, 0)]);
        map.close_door(1, 0).expect("close");
        assert_eq!(
            find_path(&map, (0, 0), (2, 0)).unwrap_err(),
            IsoError::NoPath
        );
        let bounds_map = open_map(&["...", "...", "..."]);
        assert_eq!(
            find_path(&bounds_map, (-1, 0), (1, 1)).unwrap_err(),
            IsoError::TileOutOfBounds {
                x: -1,
                y: 0,
                width: 3,
                height: 3
            }
        );
        assert_eq!(
            find_path(&bounds_map, (0, 0), (3, 3)).unwrap_err(),
            IsoError::TileOutOfBounds {
                x: 3,
                y: 3,
                width: 3,
                height: 3
            }
        );
    }

    #[test]
    fn find_path_uses_open_door() {
        let map = open_map(&[".#.", ".d.", ".#."]);
        let path = find_path(&map, (0, 0), (2, 0)).expect("path");
        assert!(path.contains(&(1, 1)));
        assert_path_valid(&map, (0, 0), (2, 0), &path);
    }

    #[test]
    fn find_path_exit_is_walkable() {
        let map = open_map(&[".E."]);
        let path = find_path(&map, (0, 0), (2, 0)).expect("path");
        assert_eq!(path, vec![(0, 0), (1, 0), (2, 0)]);
    }

    #[test]
    fn find_path_with_limit_validation() {
        let map = open_map(&["...", "...", "..."]);
        assert_eq!(
            find_path_with_limit(&map, (0, 0), (2, 2), 0).unwrap_err(),
            IsoError::PathLimitExceeded {
                nodes: 0,
                iterations: 0
            }
        );
        assert!(matches!(
            find_path_with_limit(&map, (0, 0), (2, 2), 2),
            Err(IsoError::PathLimitExceeded { .. })
        ));
        let capped =
            find_path_with_limit(&map, (0, 0), (2, 2), MAX_PATH_NODES + 100).expect("path");
        assert_eq!(capped, find_path(&map, (0, 0), (2, 2)).expect("path"));
        let line = TileMap::from_rows(&[".."], 1.0).expect("map");
        assert_eq!(
            find_path_with_limit(&line, (0, 0), (1, 0), 2).expect("exact budget"),
            vec![(0, 0), (1, 0)]
        );
        assert!(matches!(
            find_path_with_limit(&line, (0, 0), (1, 0), 1),
            Err(IsoError::PathLimitExceeded { .. })
        ));
    }

    #[test]
    fn large_map_and_long_path() {
        let map = TileMap::new(MAX_TILE_MAP_DIM, MAX_TILE_MAP_DIM, Tile::Floor, 1.0).expect("map");
        assert_eq!(map.cells().count(), MAX_TILE_MAP_DIM * MAX_TILE_MAP_DIM);
        let corridor = TileMap::new(MAX_TILE_MAP_DIM, 1, Tile::Floor, 1.0).expect("map");
        let goal = (MAX_TILE_MAP_DIM as i32 - 1, 0);
        let path = find_path(&corridor, (0, 0), goal).expect("path");
        assert_eq!(path.len(), MAX_TILE_MAP_DIM);
        assert_path_valid(&corridor, (0, 0), goal, &path);
    }

    #[test]
    fn dense_open_field_hits_path_limit() {
        let map = TileMap::new(100, 100, Tile::Floor, 1.0).expect("map");
        let path = find_path(&map, (0, 0), (99, 99)).expect("path");
        assert_eq!(path.len(), 199);
        assert!(matches!(
            find_path_with_limit(&map, (0, 0), (99, 99), 64),
            Err(IsoError::PathLimitExceeded { .. })
        ));
        let mut sealed = map.clone();
        sealed.set_tile(98, 99, Tile::Wall).expect("wall");
        sealed.set_tile(99, 98, Tile::Wall).expect("wall");
        assert!(matches!(
            find_path(&sealed, (0, 0), (99, 99)),
            Err(IsoError::PathLimitExceeded { .. })
        ));
    }

    #[test]
    fn find_path_is_deterministic_over_many_runs() {
        let map = floor_map(6, 6);
        let first = find_path(&map, (0, 0), (5, 5)).expect("path");
        assert_eq!(first.len(), 11);
        assert_path_valid(&map, (0, 0), (5, 5), &first);
        for _ in 0..150 {
            let again = find_path(&map, (0, 0), (5, 5)).expect("path");
            assert_eq!(again, first);
        }
    }

    #[test]
    fn entity_id_ordering_hash_and_copy() {
        let a = EntityId(1);
        let b = EntityId(2);
        assert!(a < b);
        assert_eq!(a, EntityId(1));
        let copied = a;
        assert_eq!(copied, a);
        let mut set = HashSet::new();
        set.insert(a);
        assert!(set.contains(&a));
        assert!(!set.contains(&b));
    }

    #[test]
    fn entity_new_valid_and_fields() {
        let entity = Entity::new(
            EntityId(1),
            EntityKind::Player,
            "hero",
            [0.5, 0.0, 0.5],
            0.2,
            1.0,
        )
        .expect("entity");
        assert_eq!(entity.id, EntityId(1));
        assert_eq!(entity.kind, EntityKind::Player);
        assert_eq!(entity.name, "hero");
        assert_eq!(entity.position, [0.5, 0.0, 0.5]);
        assert_eq!(entity.radius, 0.2);
        assert_eq!(entity.interaction_range, 1.0);
        assert!(entity.active);
        assert_close(entity.facing_yaw(), 0.0);
    }

    #[test]
    fn entity_new_validation_errors_text() {
        let base = [0.5, 0.0, 0.5];
        assert_eq!(
            Entity::new(EntityId(1), EntityKind::Player, "", base, 0.2, 1.0).unwrap_err(),
            IsoError::InvalidName
        );
        let long_name = "x".repeat(MAX_NAME_LEN + 1);
        assert_eq!(
            Entity::new(EntityId(1), EntityKind::Player, long_name, base, 0.2, 1.0).unwrap_err(),
            IsoError::InvalidName
        );
        assert_eq!(
            Entity::new(EntityId(1), EntityKind::Player, "a\nb", base, 0.2, 1.0).unwrap_err(),
            IsoError::InvalidName
        );
        assert_eq!(
            Entity::new(
                EntityId(1),
                EntityKind::Npc {
                    dialogue: Some(String::new())
                },
                "n",
                base,
                0.2,
                1.0
            )
            .unwrap_err(),
            IsoError::InvalidDialogueId
        );
        let long_dialogue = "d".repeat(MAX_NAME_LEN + 1);
        assert_eq!(
            Entity::new(
                EntityId(1),
                EntityKind::Npc {
                    dialogue: Some(long_dialogue)
                },
                "n",
                base,
                0.2,
                1.0
            )
            .unwrap_err(),
            IsoError::InvalidDialogueId
        );
        assert_eq!(
            Entity::new(
                EntityId(1),
                EntityKind::Item {
                    item: String::new()
                },
                "n",
                base,
                0.2,
                1.0
            )
            .unwrap_err(),
            IsoError::InvalidName
        );
    }

    #[test]
    fn entity_new_validation_errors_numeric() {
        let base = [0.5, 0.0, 0.5];
        assert_eq!(
            Entity::new(
                EntityId(1),
                EntityKind::Player,
                "n",
                [f32::NAN, 0.0, 0.0],
                0.2,
                1.0
            )
            .unwrap_err(),
            IsoError::NonFiniteValue
        );
        assert_eq!(
            Entity::new(EntityId(1), EntityKind::Player, "n", base, -0.1, 1.0).unwrap_err(),
            IsoError::InvalidRadius(-0.1)
        );
        assert_eq!(
            Entity::new(
                EntityId(1),
                EntityKind::Player,
                "n",
                base,
                MAX_ENTITY_RADIUS + 1.0,
                1.0
            )
            .unwrap_err(),
            IsoError::InvalidRadius(MAX_ENTITY_RADIUS + 1.0)
        );
        assert!(matches!(
            Entity::new(EntityId(1), EntityKind::Player, "n", base, f32::NAN, 1.0),
            Err(IsoError::InvalidRadius(_))
        ));
        assert_eq!(
            Entity::new(EntityId(1), EntityKind::Player, "n", base, 0.2, -0.1).unwrap_err(),
            IsoError::InvalidRange(-0.1)
        );
        assert_eq!(
            Entity::new(
                EntityId(1),
                EntityKind::Player,
                "n",
                base,
                0.2,
                MAX_INTERACTION_RANGE + 1.0
            )
            .unwrap_err(),
            IsoError::InvalidRange(MAX_INTERACTION_RANGE + 1.0)
        );
        assert!(matches!(
            Entity::new(EntityId(1), EntityKind::Player, "n", base, 0.2, f32::NAN),
            Err(IsoError::InvalidRange(_))
        ));
    }

    #[test]
    fn world_add_remove_and_lookup() {
        let mut world = make_world(&["...", "...", "..."]);
        assert!(world.entities().is_empty());
        assert!(world.player_id().is_none());
        let first = world
            .add_entity(EntityKind::Player, "hero", [0.5, 0.0, 0.5], 0.2, 1.0)
            .expect("entity");
        assert_eq!(first, EntityId(1));
        let second = world
            .add_entity(
                EntityKind::Npc { dialogue: None },
                "npc",
                [1.5, 0.0, 0.5],
                0.2,
                1.0,
            )
            .expect("entity");
        assert_eq!(second, EntityId(2));
        assert_eq!(world.entities().len(), 2);
        assert_eq!(world.entity(first).expect("entity").name, "hero");
        world.entity_mut(first).expect("entity").name = "hero2".to_string();
        assert_eq!(world.entity(first).expect("entity").name, "hero2");
        assert!(world.entity(EntityId(99)).is_none());
        let removed = world.remove_entity(second).expect("removed");
        assert_eq!(removed.id, second);
        assert!(world.entity(second).is_none());
        assert_eq!(
            world.remove_entity(second).unwrap_err(),
            IsoError::UnknownEntity(second)
        );
    }

    #[test]
    fn world_duplicate_and_explicit_ids() {
        let mut world = make_world(&["...", "...", "..."]);
        world
            .add_entity_with_id(
                EntityId(10),
                EntityKind::Player,
                "a",
                [0.5, 0.0, 0.5],
                0.2,
                1.0,
            )
            .expect("entity");
        assert_eq!(
            world
                .add_entity_with_id(
                    EntityId(10),
                    EntityKind::Player,
                    "b",
                    [1.5, 0.0, 0.5],
                    0.2,
                    1.0
                )
                .unwrap_err(),
            IsoError::DuplicateEntity(EntityId(10))
        );
        let auto = world
            .add_entity(EntityKind::Player, "c", [2.5, 0.0, 0.5], 0.2, 1.0)
            .expect("entity");
        assert_eq!(auto, EntityId(11));
    }

    #[test]
    fn world_player_management() {
        let mut world = make_world(&["...", "...", "..."]);
        let a = world
            .add_entity(EntityKind::Player, "a", [0.5, 0.0, 0.5], 0.2, 1.0)
            .expect("entity");
        let b = world
            .add_entity(
                EntityKind::Npc { dialogue: None },
                "b",
                [1.5, 0.0, 0.5],
                0.2,
                1.0,
            )
            .expect("entity");
        assert_eq!(world.player_id(), Some(a));
        world.set_player(b).expect("set");
        assert_eq!(world.player_id(), Some(b));
        assert_eq!(
            world.entity(a).expect("entity").kind,
            EntityKind::Npc { dialogue: None }
        );
        assert_eq!(
            world.set_player(EntityId(99)).unwrap_err(),
            IsoError::UnknownEntity(EntityId(99))
        );
    }

    #[test]
    fn world_add_entity_position_validation() {
        let mut world = make_world(&["...", "...", "..."]);
        assert_eq!(
            world
                .add_entity(EntityKind::Player, "p", [100.0, 0.0, 100.0], 0.2, 1.0)
                .unwrap_err(),
            IsoError::EntityOutOfBounds(EntityId(1))
        );
        let mut wall_world = make_world(&[".#.", "...", "..."]);
        assert_eq!(
            wall_world
                .add_entity(EntityKind::Player, "p", [1.5, 0.0, 0.5], 0.2, 1.0)
                .unwrap_err(),
            IsoError::InvalidPosition
        );
        let mut door_world = make_world(&[".D.", "...", "..."]);
        assert_eq!(
            door_world
                .add_entity(EntityKind::Door, "d", [0.5, 0.0, 0.5], 0.1, 0.0)
                .unwrap_err(),
            IsoError::NotADoor { x: 0, y: 0 }
        );
        let door = door_world
            .add_entity(EntityKind::Door, "d", [1.5, 0.0, 0.5], 0.1, 0.0)
            .expect("door");
        assert_eq!(door, EntityId(1));
    }

    #[test]
    fn world_entity_limit() {
        let mut world = IsoWorld::new(floor_map(32, 32));
        for index in 0..MAX_ENTITIES {
            let x = (index % 32) as i32;
            let y = (index / 32) as i32;
            let position = grid_to_world(x, y, 1.0).expect("center");
            world
                .add_entity(EntityKind::Player, format!("e{index}"), position, 0.0, 0.0)
                .expect("entity");
        }
        assert_eq!(world.entities().len(), MAX_ENTITIES);
        assert_eq!(
            world
                .add_entity(EntityKind::Player, "overflow", [0.5, 0.0, 0.5], 0.0, 0.0)
                .unwrap_err(),
            IsoError::TooManyEntities
        );
    }

    #[test]
    fn world_set_entity_position() {
        let mut world = make_world(&["...", "...", "..."]);
        let id = world
            .add_entity(EntityKind::Player, "p", [0.5, 0.0, 0.5], 0.2, 1.0)
            .expect("entity");
        world
            .set_entity_position(id, [2.5, 0.0, 2.5])
            .expect("move");
        assert_eq!(world.entity(id).expect("entity").position, [2.5, 0.0, 2.5]);
        assert_eq!(
            world
                .set_entity_position(id, [100.0, 0.0, 100.0])
                .unwrap_err(),
            IsoError::EntityOutOfBounds(id)
        );
        let mut wall_world = make_world(&[".#.", "...", "..."]);
        let wall_id = wall_world
            .add_entity(EntityKind::Player, "p", [0.5, 0.0, 0.5], 0.2, 1.0)
            .expect("entity");
        assert_eq!(
            wall_world
                .set_entity_position(wall_id, [1.5, 0.0, 0.5])
                .unwrap_err(),
            IsoError::InvalidPosition
        );
        assert_eq!(
            wall_world
                .set_entity_position(wall_id, [f32::NAN, 0.0, 0.0])
                .unwrap_err(),
            IsoError::NonFiniteValue
        );
        assert_eq!(
            wall_world
                .set_entity_position(EntityId(99), [0.5, 0.0, 0.5])
                .unwrap_err(),
            IsoError::UnknownEntity(EntityId(99))
        );
    }

    #[test]
    fn world_door_entity_position() {
        let mut world = make_world(&[".D.", ".D.", "..."]);
        let door = world
            .add_entity(EntityKind::Door, "d", [1.5, 0.0, 0.5], 0.1, 0.0)
            .expect("door");
        world
            .set_entity_position(door, [1.5, 0.0, 1.5])
            .expect("move");
        assert_eq!(
            world
                .set_entity_position(door, [0.5, 0.0, 0.0])
                .unwrap_err(),
            IsoError::NotADoor { x: 0, y: 0 }
        );
    }

    #[test]
    fn world_can_occupy() {
        let mut world = make_world(&["...", "...", "..."]);
        let id = world
            .add_entity(EntityKind::Player, "p", [0.5, 0.0, 0.5], 0.2, 1.0)
            .expect("entity");
        world
            .add_entity(
                EntityKind::Npc { dialogue: None },
                "n",
                [2.5, 0.0, 0.5],
                0.3,
                0.0,
            )
            .expect("entity");
        assert!(world.can_occupy(id, [1.5, 0.0, 0.5], 0.2));
        assert!(!world.can_occupy(id, [2.4, 0.0, 0.5], 0.2));
        assert!(!world.can_occupy(id, [f32::NAN, 0.0, 0.5], 0.2));
        assert!(!world.can_occupy(id, [1.5, 0.0, 0.5], -0.1));
        let wall_world = make_world(&[".#.", "...", "..."]);
        assert!(!wall_world.can_occupy(EntityId(1), [1.5, 0.0, 0.5], 0.2));
    }

    #[test]
    fn world_door_helpers_and_blocking() {
        let mut world = make_world(&[".D.", "...", "..."]);
        assert!(world.open_door(1, 0).expect("open"));
        assert_eq!(world.map().get(1, 0), Some(Tile::Door { open: true }));
        assert!(!world.close_door(1, 0).expect("close"));
        assert!(world.toggle_door(1, 0).expect("toggle"));
        assert_eq!(
            world.open_door(0, 0).unwrap_err(),
            IsoError::NotADoor { x: 0, y: 0 }
        );
        world.open_door(1, 0).expect("open");
        let player = world
            .add_entity(EntityKind::Player, "p", [1.5, 0.0, 0.5], 0.2, 1.0)
            .expect("player");
        assert_eq!(
            world.close_door(1, 0).unwrap_err(),
            IsoError::DoorBlocked(player)
        );
    }

    #[test]
    fn move_entity_basic_x_and_z() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        let id = add_player(&mut world, 0, 0);
        let result = world.move_entity(id, [2.0, 0.0, 0.0], 0.5).expect("move");
        assert!(result.moved);
        assert!(!result.blocked_x);
        assert!(!result.blocked_z);
        assert_close(result.position[0], 1.5);
        assert_close(result.position[1], 0.0);
        assert_close(result.position[2], 0.5);
        assert_close(
            world.entity(id).expect("entity").facing_yaw(),
            std::f32::consts::FRAC_PI_2,
        );
        let result = world.move_entity(id, [0.0, 0.0, 2.0], 0.5).expect("move");
        assert_close(result.position[0], 1.5);
        assert_close(result.position[2], 1.5);
        assert_close(world.entity(id).expect("entity").facing_yaw(), 0.0);
    }

    #[test]
    fn move_entity_zero_motion_preserves_state() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        let id = add_player(&mut world, 0, 0);
        let before = world.entity(id).expect("entity").facing;
        let result = world.move_entity(id, [0.0, 0.0, 0.0], 1.0).expect("move");
        assert!(!result.moved);
        assert_eq!(result.position, [0.5, 0.0, 0.5]);
        assert_eq!(result.facing, before);
        let result = world.move_entity(id, [2.0, 0.0, 0.0], 0.0).expect("move");
        assert!(!result.moved);
        assert_eq!(result.position, [0.5, 0.0, 0.5]);
    }

    #[test]
    fn move_entity_validation_errors() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        let id = add_player(&mut world, 0, 0);
        assert_eq!(
            world.move_entity(id, [1.0, 0.0, 0.0], -0.5).unwrap_err(),
            IsoError::InvalidDt(-0.5)
        );
        assert!(matches!(
            world.move_entity(id, [1.0, 0.0, 0.0], f32::NAN),
            Err(IsoError::InvalidDt(_))
        ));
        assert_eq!(
            world
                .move_entity(id, [f32::NAN, 0.0, 0.0], 0.1)
                .unwrap_err(),
            IsoError::InvalidVelocity
        );
        assert_eq!(
            world
                .move_entity(EntityId(99), [1.0, 0.0, 0.0], 0.1)
                .unwrap_err(),
            IsoError::UnknownEntity(EntityId(99))
        );
        world.entity_mut(id).expect("entity").active = false;
        assert_eq!(
            world.move_entity(id, [1.0, 0.0, 0.0], 0.1).unwrap_err(),
            IsoError::InactiveEntity(id)
        );
    }

    #[test]
    fn move_entity_blocked_by_wall() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        world.map_mut().set_tile(2, 0, Tile::Wall).expect("wall");
        let id = add_player(&mut world, 0, 0);
        let result = world.move_entity(id, [10.0, 0.0, 0.0], 1.0).expect("move");
        assert!(result.moved);
        assert!(result.blocked_x);
        assert!(!result.blocked_z);
        assert_close(result.position[0], 1.8);
        assert_close(result.position[2], 0.5);
    }

    #[test]
    fn move_entity_slides_along_wall() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        for y in 0..5 {
            world.map_mut().set_tile(2, y, Tile::Wall).expect("wall");
        }
        let id = add_player(&mut world, 0, 0);
        let result = world.move_entity(id, [4.0, 0.0, 2.0], 0.5).expect("move");
        assert!(result.moved);
        assert!(result.blocked_x);
        assert!(!result.blocked_z);
        assert!(result.position[0] > 1.7 && result.position[0] < 1.8);
        assert_close(result.position[2], 1.5);
    }

    #[test]
    fn move_entity_blocked_by_entity() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        let id = add_player(&mut world, 0, 0);
        world
            .add_entity(
                EntityKind::Npc { dialogue: None },
                "n",
                [2.5, 0.0, 0.5],
                0.3,
                0.0,
            )
            .expect("entity");
        let result = world.move_entity(id, [10.0, 0.0, 0.0], 1.0).expect("move");
        assert!(result.moved);
        assert!(result.blocked_x);
        assert_close(result.position[0], 2.0);
    }

    #[test]
    fn move_entity_large_dt_does_not_tunnel() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        world.map_mut().set_tile(1, 0, Tile::Wall).expect("wall");
        let id = add_player(&mut world, 0, 0);
        let result = world.move_entity(id, [100.0, 0.0, 0.0], 1.0).expect("move");
        assert!(result.moved);
        assert!(result.blocked_x);
        assert_close(result.position[0], 0.8);
        assert!(result.position[0] < 1.0);
    }

    #[test]
    fn move_entity_limits() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        let id = add_player(&mut world, 0, 0);
        assert_eq!(
            world.move_entity(id, [1_000.0, 0.0, 0.0], 1.0).unwrap_err(),
            IsoError::MoveLimitExceeded
        );
        world
            .add_entity(EntityKind::Player, "s", [0.5, 0.0, 1.5], 0.05, 1.0)
            .expect("entity");
        let small = EntityId(2);
        assert_eq!(
            world
                .move_entity(small, [256.0, 0.0, 0.0], 1.0)
                .unwrap_err(),
            IsoError::MoveLimitExceeded
        );
    }

    #[test]
    fn move_entity_facing_and_y_preserved() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        let id = world
            .add_entity(EntityKind::Player, "p", [0.5, 5.0, 0.5], 0.2, 1.0)
            .expect("entity");
        let result = world.move_entity(id, [2.0, 9.0, 0.0], 0.5).expect("move");
        assert_close(result.position[1], 5.0);
        assert_close(
            world.entity(id).expect("entity").facing_yaw(),
            std::f32::consts::FRAC_PI_2,
        );
        let result = world.move_entity(id, [-2.0, 0.0, 0.0], 0.5).expect("move");
        assert_close(result.position[0], 0.5);
        assert_close(
            world.entity(id).expect("entity").facing_yaw(),
            -std::f32::consts::FRAC_PI_2,
        );
        let result = world.move_entity(id, [1.0, 0.0, 1.0], 1.0).expect("move");
        assert!(result.moved);
        assert_close(
            world.entity(id).expect("entity").facing_yaw(),
            std::f32::consts::FRAC_PI_4,
        );
    }

    #[test]
    fn move_entity_is_deterministic_over_many_runs() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        let id = add_player(&mut world, 0, 0);
        let velocity = [3.0, 0.0, 2.0];
        let mut results = Vec::new();
        for _ in 0..100 {
            let mut clone = world.clone();
            let result = clone.move_entity(id, velocity, 0.7).expect("move");
            let position = clone.entity(id).expect("entity").position;
            results.push((result, position));
        }
        for entry in &results {
            assert_eq!(entry.0, results[0].0);
            assert_eq!(entry.1, results[0].1);
        }
    }

    #[test]
    fn free_function_wrappers() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        let id = add_player(&mut world, 0, 0);
        let result = move_entity(&mut world, id, [2.0, 0.0, 0.0], 0.5).expect("move");
        assert!(result.moved);
        let result = move_character(&mut world, id, [0.0, 0.0, 2.0], 0.5).expect("move");
        assert!(result.moved);
        assert!(find_interaction(&world, id).expect("interaction").is_none());
        assert!(interact(&mut world, id).expect("interact").is_none());
    }

    #[test]
    fn find_interaction_npc_dialogue() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        let actor = add_player(&mut world, 0, 0);
        let npc = world
            .add_entity(
                EntityKind::Npc {
                    dialogue: Some("npc_1".to_string()),
                },
                "keeper",
                [1.5, 0.0, 0.5],
                0.2,
                0.0,
            )
            .expect("entity");
        let interaction = world
            .find_interaction(actor)
            .expect("interaction")
            .expect("target");
        assert_eq!(interaction.entity, npc);
        assert_eq!(interaction.name, "keeper");
        assert_eq!(
            interaction.kind,
            InteractKind::Dialogue {
                dialogue: Some("npc_1".to_string())
            }
        );
    }

    #[test]
    fn interact_npc_returns_dialogue() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        let actor = add_player(&mut world, 0, 0);
        let npc = world
            .add_entity(
                EntityKind::Npc {
                    dialogue: Some("npc_1".to_string()),
                },
                "keeper",
                [1.5, 0.0, 0.5],
                0.2,
                0.0,
            )
            .expect("entity");
        let outcome = world.interact(actor).expect("interact").expect("outcome");
        assert_eq!(
            outcome,
            InteractionOutcome::Dialogue {
                entity: npc,
                dialogue: Some("npc_1".to_string())
            }
        );
        assert!(world.entity(npc).expect("entity").active);
    }

    #[test]
    fn find_interaction_door_and_toggle() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        world
            .map_mut()
            .set_tile(1, 0, Tile::door(false))
            .expect("door");
        let actor = add_player(&mut world, 0, 0);
        let door = world
            .add_entity(EntityKind::Door, "door", [1.5, 0.0, 0.5], 0.1, 0.0)
            .expect("entity");
        let interaction = world
            .find_interaction(actor)
            .expect("interaction")
            .expect("target");
        assert_eq!(interaction.kind, InteractKind::Door { tile: (1, 0) });
        let outcome = world.interact(actor).expect("interact").expect("outcome");
        assert_eq!(
            outcome,
            InteractionOutcome::Door {
                entity: door,
                tile: (1, 0),
                open: true
            }
        );
        assert_eq!(world.map().get(1, 0), Some(Tile::Door { open: true }));
        let outcome = world.interact(actor).expect("interact").expect("outcome");
        assert_eq!(
            outcome,
            InteractionOutcome::Door {
                entity: door,
                tile: (1, 0),
                open: false
            }
        );
    }

    #[test]
    fn find_interaction_item_and_pickup() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        let actor = add_player(&mut world, 0, 0);
        let item = world
            .add_entity(
                EntityKind::Item {
                    item: "potion".to_string(),
                },
                "potion",
                [0.5, 0.0, 1.5],
                0.0,
                0.0,
            )
            .expect("entity");
        let interaction = world
            .find_interaction(actor)
            .expect("interaction")
            .expect("target");
        assert_eq!(
            interaction.kind,
            InteractKind::Item {
                item: "potion".to_string()
            }
        );
        let outcome = world.interact(actor).expect("interact").expect("outcome");
        assert_eq!(
            outcome,
            InteractionOutcome::Item {
                entity: item,
                item: "potion".to_string()
            }
        );
        assert!(!world.entity(item).expect("entity").active);
        assert!(world
            .find_interaction(actor)
            .expect("interaction")
            .is_none());
    }

    #[test]
    fn find_interaction_nearest_and_tie_break() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        let actor = world
            .add_entity(EntityKind::Player, "actor", [0.5, 0.0, 0.5], 0.2, 2.0)
            .expect("entity");
        let near = world
            .add_entity(
                EntityKind::Npc {
                    dialogue: Some("near".to_string()),
                },
                "near",
                [1.5, 0.0, 0.5],
                0.2,
                0.0,
            )
            .expect("entity");
        world
            .add_entity(
                EntityKind::Npc {
                    dialogue: Some("far".to_string()),
                },
                "far",
                [0.5, 0.0, 2.5],
                0.2,
                0.0,
            )
            .expect("entity");
        let interaction = world
            .find_interaction(actor)
            .expect("interaction")
            .expect("target");
        assert_eq!(interaction.entity, near);

        let mut tie_world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        let tie_actor = tie_world
            .add_entity(EntityKind::Player, "actor", [0.5, 0.0, 0.5], 0.2, 2.0)
            .expect("entity");
        let tie_a = tie_world
            .add_entity(
                EntityKind::Npc {
                    dialogue: Some("a".to_string()),
                },
                "a",
                [1.5, 0.0, 0.5],
                0.2,
                0.0,
            )
            .expect("entity");
        tie_world
            .add_entity(
                EntityKind::Npc {
                    dialogue: Some("b".to_string()),
                },
                "b",
                [0.5, 0.0, 1.5],
                0.2,
                0.0,
            )
            .expect("entity");
        let tie = tie_world
            .find_interaction(tie_actor)
            .expect("interaction")
            .expect("target");
        assert_eq!(tie.entity, tie_a);
    }

    #[test]
    fn find_interaction_exclusions_and_errors() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        let actor = add_player(&mut world, 0, 0);
        assert!(world
            .find_interaction(actor)
            .expect("interaction")
            .is_none());
        let other_player = world
            .add_entity(EntityKind::Player, "rival", [1.5, 0.0, 0.5], 0.2, 0.0)
            .expect("entity");
        assert!(world
            .find_interaction(actor)
            .expect("interaction")
            .is_none());
        world.remove_entity(other_player).expect("remove");
        world
            .add_entity(
                EntityKind::Npc { dialogue: None },
                "silent",
                [1.5, 0.0, 0.5],
                0.2,
                0.0,
            )
            .expect("entity");
        assert!(world
            .find_interaction(actor)
            .expect("interaction")
            .is_none());
        assert_eq!(
            world.find_interaction(EntityId(99)).unwrap_err(),
            IsoError::UnknownEntity(EntityId(99))
        );
        world.entity_mut(actor).expect("entity").active = false;
        assert_eq!(
            world.find_interaction(actor).unwrap_err(),
            IsoError::InactiveEntity(actor)
        );
    }

    #[test]
    fn find_interaction_door_entity_on_non_door_tile() {
        let mut world = make_world(&[".D.", "...", "..."]);
        let actor = add_player(&mut world, 0, 0);
        world
            .add_entity(EntityKind::Door, "door", [1.5, 0.0, 0.5], 0.1, 0.0)
            .expect("entity");
        world.map_mut().set_tile(1, 0, Tile::Floor).expect("floor");
        assert_eq!(
            world.find_interaction(actor).unwrap_err(),
            IsoError::NotADoor { x: 1, y: 0 }
        );
    }

    #[test]
    fn interact_returns_none_without_target() {
        let mut world = make_world(&[".....", ".....", ".....", ".....", "....."]);
        let actor = add_player(&mut world, 0, 0);
        assert!(world.interact(actor).expect("interact").is_none());
    }

    #[test]
    fn iso_world_validation_limits_and_bench_smoke() {
        assert!(matches!(
            TileMap::new(0, 1, Tile::Floor, 1.0),
            Err(IsoError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            TileMap::from_rows(&[], 1.0),
            Err(IsoError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            TileMap::new(1, 1, Tile::Floor, f32::NAN),
            Err(IsoError::InvalidTileSize(_))
        ));

        let map = open_map(&[".#", ".."]);
        assert_eq!(map.get(-1, 0), None);
        assert_eq!(map.get(2, 0), None);
        assert!(matches!(
            map.grid_to_world(2, 0),
            Err(IsoError::TileOutOfBounds { .. })
        ));

        let p1 = find_path(&map, (0, 0), (1, 1)).expect("path");
        let p2 = find_path(&map, (0, 0), (1, 1)).expect("path");
        assert_eq!(p1, p2);
        assert!(matches!(
            find_path_with_limit(&map, (0, 0), (1, 1), 0),
            Err(IsoError::PathLimitExceeded { .. })
        ));

        let mut last = 0usize;
        for _ in 0..128 {
            let p = find_path(&map, (0, 0), (1, 1)).expect("path");
            last = p.len();
        }
        assert_eq!(last, 3);
    }
}
