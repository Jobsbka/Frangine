use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::error::Error;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use crate::ogon::{
    OgonDocument, OgonError, OgonLimits, OgonMetadata, OgonNode, OgonParseOptions, OgonValue,
    OGON_VERSION,
};

/// Maximum grid dimension (width or height) to keep indexing and allocations bounded.
pub const MAX_GRID_DIM: u32 = 4096;
/// Maximum total number of cells (`width * height`).
pub const MAX_GRID_CELLS: usize = 4_194_304; // 2048*2048; also below u32::MAX
/// Maximum allowed path length in waypoints/cells returned by pathfinding.
pub const MAX_PATH_LEN: usize = 262_144;
/// Maximum allowed node expansions for a single search.
pub const MAX_SEARCH_EXPANSIONS: usize = 4_194_304;
/// Minimum allowed finite cell size (metres/world units).
pub const MIN_CELL_SIZE: f32 = 1.0e-4;
/// Maximum allowed finite cell size.
pub const MAX_CELL_SIZE: f32 = 1_000_000.0;
/// Maximum radius (in cells, Manhattan/chebyshev-independent clamp) for nearest-walkable search.
pub const MAX_NEAREST_RADIUS_CELLS: u32 = 4096;
/// Maximum size of a `NavGrid` OGON text/file in bytes.
pub const MAX_NAVGRID_OGON_BYTES: usize = 8 * 1024 * 1024;

const NAVGRID_OGON_FORMAT: &str = "3tone.ai.navgrid";
const NAVGRID_OGON_SCHEMA: &str = "1";
const NAVGRID_NODE_TYPE: &str = "NavGrid";
const NAVGRID_NODE_ID: &str = "navgrid";

static NAVGRID_TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Coordinate convention for world/grid mapping:
/// - grid X corresponds to world X;
/// - grid Y corresponds to world Z (2D top-down projection of a Y-up 3D world).
///
/// `NavPoint.y` is therefore world Z, not world Y. Height is not stored in the grid;
/// callers may carry Y separately alongside returned waypoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GridCoord {
    /// Grid column (world X axis).
    pub x: u32,
    /// Grid row (world Z axis in the XZ projection convention).
    pub y: u32,
}

impl GridCoord {
    /// Creates a grid coordinate.
    #[must_use]
    pub const fn new(x: u32, y: u32) -> Self {
        Self { x, y }
    }
}

/// A 2D world point on the navigation plane (X, Z in Y-up convention).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavPoint {
    /// World X.
    pub x: f32,
    /// World Z (grid-plane second axis).
    pub y: f32,
}

impl NavPoint {
    /// Creates a navigation point.
    #[must_use]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

/// Walkability state of a grid cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cell {
    /// Cell can be traversed.
    Walkable,
    /// Cell is blocked.
    Blocked,
}

impl Cell {
    /// Returns `true` for a walkable cell.
    #[must_use]
    pub const fn is_walkable(self) -> bool {
        matches!(self, Self::Walkable)
    }
}

/// Configuration for [`NavGrid`] construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavGridConfig {
    /// World-space origin of cell (0,0) center offset reference (minimum corner).
    pub origin: NavPoint,
    /// Size of one square cell in world units. Must be finite and within limits.
    pub cell_size: f32,
    /// Number of columns.
    pub width: u32,
    /// Number of rows.
    pub height: u32,
}

impl NavGridConfig {
    /// Validates the configuration.
    pub fn validate(&self) -> Result<(), NavError> {
        validate_finite_f32(self.origin.x, "origin.x")?;
        validate_finite_f32(self.origin.y, "origin.y")?;
        validate_finite_f32(self.cell_size, "cell_size")?;
        if self.cell_size < MIN_CELL_SIZE || self.cell_size > MAX_CELL_SIZE {
            return Err(NavError::InvalidConfig(format!(
                "cell_size {} is outside [{}, {}]",
                self.cell_size, MIN_CELL_SIZE, MAX_CELL_SIZE
            )));
        }
        if self.width == 0 || self.height == 0 {
            return Err(NavError::InvalidConfig(
                "grid width and height must be greater than zero".to_owned(),
            ));
        }
        if self.width > MAX_GRID_DIM || self.height > MAX_GRID_DIM {
            return Err(NavError::InvalidConfig(format!(
                "grid dimensions {}x{} exceed MAX_GRID_DIM {}",
                self.width, self.height, MAX_GRID_DIM
            )));
        }
        let cells = checked_cell_count(self.width, self.height)?;
        if cells > MAX_GRID_CELLS {
            return Err(NavError::Limit(format!(
                "cell count {cells} exceeds MAX_GRID_CELLS {MAX_GRID_CELLS}"
            )));
        }
        // Ensure world extent does not overflow finite f32 in a pathological way.
        let max_extent = (self.width.max(self.height) as f32) * self.cell_size;
        if !max_extent.is_finite() {
            return Err(NavError::InvalidConfig(
                "grid world extent is not finite".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Limits for pathfinding/search operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PathLimits {
    /// Maximum number of node expansions/pop operations.
    pub max_expansions: usize,
    /// Maximum number of iterations of the main loop (same semantics as expansions here).
    pub max_iterations: usize,
    /// Maximum number of waypoints in the returned path.
    pub max_path_len: usize,
}

impl PathLimits {
    /// Conservative defaults.
    #[must_use]
    pub const fn new(max_expansions: usize, max_iterations: usize, max_path_len: usize) -> Self {
        Self {
            max_expansions,
            max_iterations,
            max_path_len,
        }
    }

    /// Validates limits.
    pub fn validate(&self) -> Result<(), NavError> {
        if self.max_expansions == 0 {
            return Err(NavError::InvalidConfig(
                "max_expansions must be greater than zero".to_owned(),
            ));
        }
        if self.max_iterations == 0 {
            return Err(NavError::InvalidConfig(
                "max_iterations must be greater than zero".to_owned(),
            ));
        }
        if self.max_path_len == 0 {
            return Err(NavError::InvalidConfig(
                "max_path_len must be greater than zero".to_owned(),
            ));
        }
        if self.max_expansions > MAX_SEARCH_EXPANSIONS {
            return Err(NavError::Limit(format!(
                "max_expansions {} exceeds MAX_SEARCH_EXPANSIONS {}",
                self.max_expansions, MAX_SEARCH_EXPANSIONS
            )));
        }
        if self.max_iterations > MAX_SEARCH_EXPANSIONS {
            return Err(NavError::Limit(format!(
                "max_iterations {} exceeds MAX_SEARCH_EXPANSIONS {}",
                self.max_iterations, MAX_SEARCH_EXPANSIONS
            )));
        }
        if self.max_path_len > MAX_PATH_LEN {
            return Err(NavError::Limit(format!(
                "max_path_len {} exceeds MAX_PATH_LEN {}",
                self.max_path_len, MAX_PATH_LEN
            )));
        }
        Ok(())
    }
}

impl Default for PathLimits {
    fn default() -> Self {
        Self {
            max_expansions: 65_536,
            max_iterations: 65_536,
            max_path_len: 16_384,
        }
    }
}

/// Result of a path search.
#[derive(Clone, Debug, PartialEq)]
pub struct PathResult {
    /// Waypoints in world coordinates (cell centers) from start to goal.
    pub waypoints: Vec<NavPoint>,
    /// Grid coordinates of the path from start to goal.
    pub cells: Vec<GridCoord>,
    /// Total path cost in world units.
    pub cost: f32,
    /// Number of expanded/popped nodes.
    pub expanded_nodes: usize,
}

/// Typed navigation errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NavError {
    /// Configuration is invalid.
    InvalidConfig(String),
    /// A numeric input is NaN or infinite.
    NonFinite(&'static str),
    /// A configured or runtime limit was exceeded.
    Limit(String),
    /// A point/coordinate is outside the grid.
    OutOfBounds(String),
    /// Start or goal is blocked.
    BlockedStartGoal(String),
    /// No path exists within limits.
    Unreachable,
    /// Grid contains no walkable cell for the requested query.
    NoWalkableCell,
}

impl fmt::Display for NavError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid nav config: {msg}"),
            Self::NonFinite(name) => write!(f, "non-finite value: {name}"),
            Self::Limit(msg) => write!(f, "nav limit exceeded: {msg}"),
            Self::OutOfBounds(msg) => write!(f, "out of bounds: {msg}"),
            Self::BlockedStartGoal(msg) => write!(f, "blocked start/goal: {msg}"),
            Self::Unreachable => f.write_str("no path found within limits"),
            Self::NoWalkableCell => f.write_str("no walkable cell found"),
        }
    }
}

impl Error for NavError {}

/// Typed errors for `NavGrid` OGON serialization/deserialization and file I/O.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NavGridOgonError {
    /// OGON syntax/model/limit error reported by the OGON parser/serializer.
    Ogon(String),
    /// Document metadata is missing/invalid for a `NavGrid` payload.
    InvalidMetadata(String),
    /// Document shape is invalid (wrong nodes/edges/blocks/tags/fields).
    InvalidShape(String),
    /// A field value is missing, has wrong type, or is out of range.
    InvalidField(String),
    /// Grid content is invalid (cell data length/symbols/invariants).
    InvalidGrid(String),
    /// A configured limit was exceeded.
    Limit(String),
    /// File system / UTF-8 I/O error.
    Io(String),
}

impl fmt::Display for NavGridOgonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ogon(msg) => write!(f, "navgrid OGON error: {msg}"),
            Self::InvalidMetadata(msg) => write!(f, "navgrid OGON metadata error: {msg}"),
            Self::InvalidShape(msg) => write!(f, "navgrid OGON shape error: {msg}"),
            Self::InvalidField(msg) => write!(f, "navgrid OGON field error: {msg}"),
            Self::InvalidGrid(msg) => write!(f, "navgrid OGON grid error: {msg}"),
            Self::Limit(msg) => write!(f, "navgrid OGON limit exceeded: {msg}"),
            Self::Io(msg) => write!(f, "navgrid OGON I/O error: {msg}"),
        }
    }
}

impl Error for NavGridOgonError {}

impl From<OgonError> for NavGridOgonError {
    fn from(error: OgonError) -> Self {
        match error {
            OgonError::Limit { .. } => Self::Limit(error.to_string()),
            _ => Self::Ogon(error.to_string()),
        }
    }
}

impl From<NavError> for NavGridOgonError {
    fn from(error: NavError) -> Self {
        match error {
            NavError::Limit(msg) => Self::Limit(msg),
            NavError::InvalidConfig(msg) => Self::InvalidField(msg),
            NavError::NonFinite(name) => Self::InvalidField(format!("non-finite value: {name}")),
            NavError::OutOfBounds(msg) | NavError::BlockedStartGoal(msg) => Self::InvalidGrid(msg),
            NavError::Unreachable => Self::InvalidGrid("no path found within limits".to_owned()),
            NavError::NoWalkableCell => Self::InvalidGrid("no walkable cell found".to_owned()),
        }
    }
}

/// Deterministic 2D navigation grid with A* pathfinding.
#[derive(Clone, Debug, PartialEq)]
pub struct NavGrid {
    config: NavGridConfig,
    cells: Vec<Cell>,
}

const ASTAR_NEIGHBOR_DIRS: [(i32, i32, bool); 8] = [
    (0, -1, false),
    (1, 0, false),
    (0, 1, false),
    (-1, 0, false),
    (1, -1, true),
    (1, 1, true),
    (-1, 1, true),
    (-1, -1, true),
];

const CARDINAL_DIRS: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];

impl NavGrid {
    /// Creates a grid filled with [`Cell::Walkable`].
    pub fn new(config: NavGridConfig) -> Result<Self, NavError> {
        config.validate()?;
        let count = checked_cell_count(config.width, config.height)?;
        Ok(Self {
            config,
            cells: vec![Cell::Walkable; count],
        })
    }

    /// Creates a grid filled with [`Cell::Blocked`].
    pub fn new_blocked(config: NavGridConfig) -> Result<Self, NavError> {
        config.validate()?;
        let count = checked_cell_count(config.width, config.height)?;
        Ok(Self {
            config,
            cells: vec![Cell::Blocked; count],
        })
    }

    /// Builds a grid from a deterministic callback.
    pub fn from_fn<F>(config: NavGridConfig, mut f: F) -> Result<Self, NavError>
    where
        F: FnMut(GridCoord) -> Cell,
    {
        config.validate()?;
        let count = checked_cell_count(config.width, config.height)?;
        let mut cells = Vec::with_capacity(count);
        for y in 0..config.height {
            for x in 0..config.width {
                cells.push(f(GridCoord::new(x, y)));
            }
        }
        Ok(Self { config, cells })
    }

    /// Builds a grid from row-major bytes.
    ///
    /// Accepted walkable bytes: `b'.'`, `b'0'`, `b' '`.
    /// Accepted blocked bytes: `b'#'`, `b'1'`, `b'X'`, `b'x'`.
    /// Any other byte is rejected.
    pub fn from_mask(config: NavGridConfig, mask: &[u8]) -> Result<Self, NavError> {
        config.validate()?;
        let count = checked_cell_count(config.width, config.height)?;
        if mask.len() != count {
            return Err(NavError::InvalidConfig(format!(
                "mask length {} does not match grid cell count {}",
                mask.len(),
                count
            )));
        }
        let mut cells = Vec::with_capacity(count);
        for (idx, byte) in mask.iter().copied().enumerate() {
            let cell = match byte {
                b'.' | b'0' | b' ' => Cell::Walkable,
                b'#' | b'1' | b'X' | b'x' => Cell::Blocked,
                _ => {
                    return Err(NavError::InvalidConfig(format!(
                        "invalid mask byte 0x{byte:02X} at index {idx}"
                    )))
                }
            };
            cells.push(cell);
        }
        Ok(Self { config, cells })
    }

    /// Builds a grid from ASCII lines. Newlines (`\n`/`\r`) are ignored as separators.
    /// Each row must have `width` cells and there must be exactly `height` rows.
    pub fn from_ascii_rows(config: NavGridConfig, rows: &str) -> Result<Self, NavError> {
        config.validate()?;
        let mut bytes: Vec<u8> = Vec::new();
        let mut row_count: u32 = 0;
        let mut col_count: u32 = 0;
        let mut has_any = false;
        for b in rows.bytes() {
            match b {
                b'\n' => {
                    if has_any || col_count > 0 {
                        if col_count != config.width {
                            return Err(NavError::InvalidConfig(format!(
                                "row {row_count} has width {col_count}, expected {}",
                                config.width
                            )));
                        }
                        row_count = row_count.checked_add(1).ok_or_else(|| {
                            NavError::InvalidConfig("row count overflow".to_owned())
                        })?;
                        col_count = 0;
                        has_any = false;
                    }
                }
                b'\r' => {}
                _ => {
                    has_any = true;
                    bytes.push(b);
                    col_count = col_count.checked_add(1).ok_or_else(|| {
                        NavError::InvalidConfig("column count overflow".to_owned())
                    })?;
                }
            }
        }
        if has_any || col_count > 0 {
            if col_count != config.width {
                return Err(NavError::InvalidConfig(format!(
                    "row {row_count} has width {col_count}, expected {}",
                    config.width
                )));
            }
            row_count = row_count
                .checked_add(1)
                .ok_or_else(|| NavError::InvalidConfig("row count overflow".to_owned()))?;
        }
        if row_count != config.height {
            return Err(NavError::InvalidConfig(format!(
                "row count {row_count} does not match height {}",
                config.height
            )));
        }
        Self::from_mask(config, &bytes)
    }

    /// Returns the grid configuration.
    #[must_use]
    pub const fn config(&self) -> NavGridConfig {
        self.config
    }

    /// Returns grid width.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.config.width
    }

    /// Returns grid height.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.config.height
    }

    /// Returns the total cell count.
    #[must_use]
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Checks whether a coordinate is inside the grid.
    #[must_use]
    pub const fn contains(&self, coord: GridCoord) -> bool {
        coord.x < self.config.width && coord.y < self.config.height
    }

    fn index(&self, coord: GridCoord) -> Result<usize, NavError> {
        if !self.contains(coord) {
            return Err(NavError::OutOfBounds(format!(
                "cell ({}, {}) is outside {}x{}",
                coord.x, coord.y, self.config.width, self.config.height
            )));
        }
        let idx = (coord.y as usize)
            .checked_mul(self.config.width as usize)
            .and_then(|v| v.checked_add(coord.x as usize))
            .ok_or_else(|| NavError::Limit("cell index overflow".to_owned()))?;
        Ok(idx)
    }

    /// Returns the cell state.
    pub fn cell(&self, coord: GridCoord) -> Result<Cell, NavError> {
        let idx = self.index(coord)?;
        self.cells
            .get(idx)
            .copied()
            .ok_or_else(|| NavError::OutOfBounds("cell index out of bounds".to_owned()))
    }

    /// Returns whether the cell is walkable.
    pub fn is_walkable(&self, coord: GridCoord) -> Result<bool, NavError> {
        Ok(self.cell(coord)?.is_walkable())
    }

    /// Sets a cell state.
    pub fn set_cell(&mut self, coord: GridCoord, cell: Cell) -> Result<(), NavError> {
        let idx = self.index(coord)?;
        let slot = self
            .cells
            .get_mut(idx)
            .ok_or_else(|| NavError::OutOfBounds("cell index out of bounds".to_owned()))?;
        *slot = cell;
        Ok(())
    }

    /// Marks a cell as walkable.
    pub fn set_walkable(&mut self, coord: GridCoord) -> Result<(), NavError> {
        self.set_cell(coord, Cell::Walkable)
    }

    /// Marks a cell as blocked.
    pub fn set_blocked(&mut self, coord: GridCoord) -> Result<(), NavError> {
        self.set_cell(coord, Cell::Blocked)
    }

    /// Converts a world point to a grid coordinate.
    ///
    /// The mapping uses floor division from `origin` with `cell_size`.
    /// Points exactly on the upper exclusive boundary are out of bounds.
    pub fn world_to_grid(&self, point: NavPoint) -> Result<GridCoord, NavError> {
        validate_finite_f32(point.x, "world.x")?;
        validate_finite_f32(point.y, "world.y")?;
        let local_x = f64::from(point.x) - f64::from(self.config.origin.x);
        let local_y = f64::from(point.y) - f64::from(self.config.origin.y);
        let cell = f64::from(self.config.cell_size);
        if !local_x.is_finite() || !local_y.is_finite() || !cell.is_finite() || cell <= 0.0 {
            return Err(NavError::InvalidConfig(
                "invalid world/grid conversion parameters".to_owned(),
            ));
        }
        let gx = (local_x / cell).floor();
        let gy = (local_y / cell).floor();
        if gx < 0.0 || gy < 0.0 || gx > f64::from(u32::MAX) || gy > f64::from(u32::MAX) {
            return Err(NavError::OutOfBounds(format!(
                "world point ({}, {}) maps outside grid",
                point.x, point.y
            )));
        }
        let gx_u = gx as u32;
        let gy_u = gy as u32;
        let coord = GridCoord::new(gx_u, gy_u);
        if !self.contains(coord) {
            return Err(NavError::OutOfBounds(format!(
                "world point ({}, {}) maps to cell ({}, {}) outside {}x{}",
                point.x, point.y, gx_u, gy_u, self.config.width, self.config.height
            )));
        }
        Ok(coord)
    }

    /// Converts a grid coordinate to the world-space center of that cell.
    pub fn grid_to_world_center(&self, coord: GridCoord) -> Result<NavPoint, NavError> {
        if !self.contains(coord) {
            return Err(NavError::OutOfBounds(format!(
                "cell ({}, {}) is outside {}x{}",
                coord.x, coord.y, self.config.width, self.config.height
            )));
        }
        let x = f64::from(self.config.origin.x)
            + (f64::from(coord.x) + 0.5) * f64::from(self.config.cell_size);
        let y = f64::from(self.config.origin.y)
            + (f64::from(coord.y) + 0.5) * f64::from(self.config.cell_size);
        let xf = x as f32;
        let yf = y as f32;
        if !xf.is_finite() || !yf.is_finite() {
            return Err(NavError::Limit(
                "world center conversion overflowed f32".to_owned(),
            ));
        }
        Ok(NavPoint::new(xf, yf))
    }

    /// Returns `true` when a world point is inside grid bounds.
    pub fn contains_world(&self, point: NavPoint) -> bool {
        self.world_to_grid(point).is_ok()
    }

    /// Finds the nearest walkable cell to a world point.
    ///
    /// The search is deterministic: candidates are checked by expanding square rings
    /// (Chebyshev distance in cells) around the mapped start cell, and within each ring
    /// by row then column (`y`, then `x`) order. The start cell itself is checked first.
    /// `max_radius_cells` limits the ring radius.
    pub fn nearest_walkable(
        &self,
        point: NavPoint,
        max_radius_cells: u32,
    ) -> Result<GridCoord, NavError> {
        if max_radius_cells > MAX_NEAREST_RADIUS_CELLS {
            return Err(NavError::Limit(format!(
                "max_radius_cells {max_radius_cells} exceeds MAX_NEAREST_RADIUS_CELLS {MAX_NEAREST_RADIUS_CELLS}"
            )));
        }
        let start = self.world_to_grid(point)?;
        if self.is_walkable(start)? {
            return Ok(start);
        }
        for radius in 1..=max_radius_cells {
            let mut found: Option<GridCoord> = None;
            let r = i64::from(radius);
            let sx = i64::from(start.x);
            let sy = i64::from(start.y);
            let min_y = sy - r;
            let max_y = sy + r;
            let min_x = sx - r;
            let max_x = sx + r;
            let mut y = min_y;
            while y <= max_y {
                let mut x = min_x;
                while x <= max_x {
                    let dy = (y - sy).abs();
                    let dx = (x - sx).abs();
                    let on_ring = dx == r || dy == r;
                    if on_ring
                        && x >= 0
                        && y >= 0
                        && x <= i64::from(u32::MAX)
                        && y <= i64::from(u32::MAX)
                    {
                        let coord = GridCoord::new(x as u32, y as u32);
                        if self.contains(coord) && self.is_walkable(coord)? {
                            let better = match found {
                                None => true,
                                Some(cur) => (coord.y, coord.x) < (cur.y, cur.x),
                            };
                            if better {
                                found = Some(coord);
                            }
                        }
                    }
                    x += 1;
                }
                y += 1;
            }
            if let Some(coord) = found {
                return Ok(coord);
            }
        }
        Err(NavError::NoWalkableCell)
    }

    /// Finds a path in world coordinates between two world points.
    pub fn find_path(
        &self,
        start: NavPoint,
        goal: NavPoint,
        limits: PathLimits,
    ) -> Result<PathResult, NavError> {
        let start_cell = self.world_to_grid(start)?;
        let goal_cell = self.world_to_grid(goal)?;
        self.find_path_cells(start_cell, goal_cell, limits)
    }

    /// Finds a path between two grid cells.
    pub fn find_path_cells(
        &self,
        start: GridCoord,
        goal: GridCoord,
        limits: PathLimits,
    ) -> Result<PathResult, NavError> {
        limits.validate()?;
        self.validate_path_endpoints(start, goal)?;
        let start_idx = self.index(start)?;
        let goal_idx = self.index(goal)?;
        if start_idx == goal_idx {
            let point = self.grid_to_world_center(start)?;
            return Ok(PathResult {
                waypoints: vec![point],
                cells: vec![start],
                cost: 0.0,
                expanded_nodes: 0,
            });
        }
        self.astar_search(start, goal, start_idx, goal_idx, limits)
    }

    fn validate_path_endpoints(&self, start: GridCoord, goal: GridCoord) -> Result<(), NavError> {
        if !self.contains(start) {
            return Err(NavError::OutOfBounds(format!(
                "start cell ({}, {}) is outside grid",
                start.x, start.y
            )));
        }
        if !self.contains(goal) {
            return Err(NavError::OutOfBounds(format!(
                "goal cell ({}, {}) is outside grid",
                goal.x, goal.y
            )));
        }
        if !self.is_walkable(start)? {
            return Err(NavError::BlockedStartGoal(format!(
                "start cell ({}, {}) is blocked",
                start.x, start.y
            )));
        }
        if !self.is_walkable(goal)? {
            return Err(NavError::BlockedStartGoal(format!(
                "goal cell ({}, {}) is blocked",
                goal.x, goal.y
            )));
        }
        Ok(())
    }

    fn astar_search(
        &self,
        start: GridCoord,
        goal: GridCoord,
        start_idx: usize,
        goal_idx: usize,
        limits: PathLimits,
    ) -> Result<PathResult, NavError> {
        let total = self.cells.len();
        let mut ctx = AstarContext {
            g_score: vec![f32::INFINITY; total],
            came_from: vec![u32::MAX; total],
            closed: vec![false; total],
            open: BinaryHeap::new(),
        };
        let h0 = heuristic_octile(start, goal, self.config.cell_size);
        ctx.g_score[start_idx] = 0.0;
        ctx.open.push(HeapEntry {
            f: h0,
            h: h0,
            x: start.x,
            y: start.y,
            idx: start_idx as u32,
        });

        let mut expanded: usize = 0;
        let mut iterations: usize = 0;
        while let Some(entry) = ctx.open.pop() {
            iterations = iterations.saturating_add(1);
            if iterations > limits.max_iterations {
                return Err(NavError::Limit(format!(
                    "search iterations exceeded limit {}",
                    limits.max_iterations
                )));
            }
            let idx = entry.idx as usize;
            if idx >= total {
                return Err(NavError::Limit("heap index out of bounds".to_owned()));
            }
            if ctx.closed[idx] {
                continue;
            }
            let current_g = ctx.g_score[idx];
            ctx.closed[idx] = true;
            expanded = expanded.saturating_add(1);
            if expanded > limits.max_expansions {
                return Err(NavError::Limit(format!(
                    "search expansions exceeded limit {}",
                    limits.max_expansions
                )));
            }
            if idx == goal_idx {
                return self.reconstruct_path(
                    &ctx.came_from,
                    start,
                    goal,
                    expanded,
                    limits.max_path_len,
                );
            }
            self.relax_astar_neighbors(
                GridCoord::new(entry.x, entry.y),
                idx,
                current_g,
                goal,
                &mut ctx,
            )?;
        }

        Err(NavError::Unreachable)
    }

    fn relax_astar_neighbors(
        &self,
        current: GridCoord,
        current_idx: usize,
        current_g: f32,
        goal: GridCoord,
        ctx: &mut AstarContext,
    ) -> Result<(), NavError> {
        // Neighbor order is fixed for determinism: N, E, S, W, NE, SE, SW, NW.
        for (dx, dy, diagonal) in ASTAR_NEIGHBOR_DIRS {
            let nx_i = i64::from(current.x) + i64::from(dx);
            let ny_i = i64::from(current.y) + i64::from(dy);
            if nx_i < 0 || ny_i < 0 || nx_i > i64::from(u32::MAX) || ny_i > i64::from(u32::MAX) {
                continue;
            }
            let ncoord = GridCoord::new(nx_i as u32, ny_i as u32);
            if !self.contains(ncoord) {
                continue;
            }
            let Ok(nidx) = self.index(ncoord) else {
                continue;
            };
            if ctx.closed[nidx] || !self.cells[nidx].is_walkable() {
                continue;
            }
            if diagonal && !self.can_move_diagonal(current, dx, dy)? {
                continue;
            }
            let step_cost = if diagonal {
                self.config.cell_size * std::f32::consts::SQRT_2
            } else {
                self.config.cell_size
            };
            if !step_cost.is_finite() || step_cost <= 0.0 {
                return Err(NavError::InvalidConfig("non-finite step cost".to_owned()));
            }
            let tentative = current_g + step_cost;
            if !tentative.is_finite() {
                return Err(NavError::Limit("path cost overflowed f32".to_owned()));
            }
            if tentative < ctx.g_score[nidx] {
                ctx.came_from[nidx] = current_idx as u32;
                ctx.g_score[nidx] = tentative;
                let h = heuristic_octile(ncoord, goal, self.config.cell_size);
                let f = tentative + h;
                if !f.is_finite() || !h.is_finite() {
                    return Err(NavError::Limit("path score overflowed f32".to_owned()));
                }
                ctx.open.push(HeapEntry {
                    f,
                    h,
                    x: ncoord.x,
                    y: ncoord.y,
                    idx: nidx as u32,
                });
            }
        }
        Ok(())
    }
    fn can_move_diagonal(&self, from: GridCoord, dx: i32, dy: i32) -> Result<bool, NavError> {
        // Corner-cutting is forbidden: both adjacent cardinal cells must be walkable.
        let ax = i64::from(from.x) + i64::from(dx);
        let ay = i64::from(from.y);
        let bx = i64::from(from.x);
        let by = i64::from(from.y) + i64::from(dy);
        if ax < 0 || ay < 0 || bx < 0 || by < 0 {
            return Ok(false);
        }
        if ax > i64::from(u32::MAX)
            || ay > i64::from(u32::MAX)
            || bx > i64::from(u32::MAX)
            || by > i64::from(u32::MAX)
        {
            return Ok(false);
        }
        let a = GridCoord::new(ax as u32, ay as u32);
        let b = GridCoord::new(bx as u32, by as u32);
        if !self.contains(a) || !self.contains(b) {
            return Ok(false);
        }
        Ok(self.is_walkable(a)? && self.is_walkable(b)?)
    }

    fn reconstruct_path(
        &self,
        came_from: &[u32],
        start: GridCoord,
        goal: GridCoord,
        expanded_nodes: usize,
        max_path_len: usize,
    ) -> Result<PathResult, NavError> {
        let mut rev: Vec<GridCoord> = Vec::new();
        let mut cur = goal;
        let start_idx = self.index(start)? as u32;
        let mut steps: usize = 0;
        loop {
            rev.push(cur);
            steps = steps.saturating_add(1);
            if steps > max_path_len || steps > self.cells.len().saturating_add(1) {
                return Err(NavError::Limit(format!(
                    "reconstructed path exceeds max_path_len {max_path_len}"
                )));
            }
            if cur == start {
                break;
            }
            let idx = self.index(cur)?;
            let prev = came_from[idx];
            if prev == u32::MAX {
                if idx as u32 == start_idx {
                    break;
                }
                return Err(NavError::Unreachable);
            }
            let prev_idx = prev as usize;
            let prev_coord = self.coord_from_index(prev_idx)?;
            cur = prev_coord;
        }
        rev.reverse();
        if rev.first().copied() != Some(start) {
            return Err(NavError::Unreachable);
        }
        if rev.len() > max_path_len {
            return Err(NavError::Limit(format!(
                "path length {} exceeds max_path_len {}",
                rev.len(),
                max_path_len
            )));
        }
        let mut waypoints = Vec::with_capacity(rev.len());
        for coord in &rev {
            waypoints.push(self.grid_to_world_center(*coord)?);
        }
        let cost = path_cost_cells(self, &rev)?;
        Ok(PathResult {
            waypoints,
            cells: rev,
            cost,
            expanded_nodes,
        })
    }

    fn coord_from_index(&self, idx: usize) -> Result<GridCoord, NavError> {
        let w = self.config.width as usize;
        if w == 0 {
            return Err(NavError::InvalidConfig("grid width is zero".to_owned()));
        }
        if idx >= self.cells.len() {
            return Err(NavError::OutOfBounds("cell index out of bounds".to_owned()));
        }
        let y = (idx / w) as u32;
        let x = (idx % w) as u32;
        Ok(GridCoord::new(x, y))
    }
    /// Checks line-of-sight between two grid cells using a deterministic supercover
    /// traversal. Diagonal corner-cutting is forbidden.
    pub fn line_of_sight(&self, a: GridCoord, b: GridCoord) -> Result<bool, NavError> {
        if !self.contains(a) {
            return Err(NavError::OutOfBounds(format!(
                "line_of_sight start ({}, {}) is outside grid",
                a.x, a.y
            )));
        }
        if !self.contains(b) {
            return Err(NavError::OutOfBounds(format!(
                "line_of_sight goal ({}, {}) is outside grid",
                b.x, b.y
            )));
        }
        if !self.is_walkable(a)? || !self.is_walkable(b)? {
            return Ok(false);
        }
        let mut x = i64::from(a.x);
        let mut y = i64::from(a.y);
        let x1 = i64::from(b.x);
        let y1 = i64::from(b.y);
        let dx = (x1 - x).abs();
        let dy = -(y1 - y).abs();
        let step_x: i64 = if x < x1 { 1 } else { -1 };
        let step_y: i64 = if y < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        let max_steps = (self.config.width as usize)
            .saturating_mul(self.config.height as usize)
            .saturating_add(
                (self.config.width as usize).saturating_add(self.config.height as usize),
            )
            .saturating_add(8);
        let mut steps: usize = 0;
        loop {
            if x < 0 || y < 0 || x > i64::from(u32::MAX) || y > i64::from(u32::MAX) {
                return Ok(false);
            }
            let coord = GridCoord::new(x as u32, y as u32);
            if !self.contains(coord) || !self.is_walkable(coord)? {
                return Ok(false);
            }
            if x == x1 && y == y1 {
                return Ok(true);
            }
            if steps > max_steps {
                return Err(NavError::Limit(
                    "line_of_sight exceeded iteration bound".to_owned(),
                ));
            }
            steps = steps.saturating_add(1);
            let e2 = 2 * err;
            let mut moved_x = false;
            let mut moved_y = false;
            let mut next_x = x;
            let mut next_y = y;
            if e2 >= dy {
                err += dy;
                next_x += step_x;
                moved_x = true;
            }
            if e2 <= dx {
                err += dx;
                next_y += step_y;
                moved_y = true;
            }
            if moved_x && moved_y {
                // Diagonal step: reject corner cutting by requiring both adjacent cardinals.
                if next_x < 0 || next_y < 0 || x < 0 || y < 0 {
                    return Ok(false);
                }
                if next_x > i64::from(u32::MAX)
                    || next_y > i64::from(u32::MAX)
                    || x > i64::from(u32::MAX)
                    || y > i64::from(u32::MAX)
                {
                    return Ok(false);
                }
                let adj_x = GridCoord::new(next_x as u32, y as u32);
                let adj_y = GridCoord::new(x as u32, next_y as u32);
                if !self.contains(adj_x)
                    || !self.contains(adj_y)
                    || !self.is_walkable(adj_x)?
                    || !self.is_walkable(adj_y)?
                {
                    return Ok(false);
                }
            }
            if next_x < 0 || next_y < 0 {
                return Ok(false);
            }
            x = next_x;
            y = next_y;
        }
    }

    /// Smooths a cell path by line-of-sight string pulling.
    ///
    /// The result keeps the start and goal and removes intermediate waypoints when
    /// a direct walkable line-of-sight exists without corner cutting.
    pub fn smooth_path(&self, cells: &[GridCoord]) -> Result<Vec<GridCoord>, NavError> {
        if cells.is_empty() {
            return Err(NavError::InvalidConfig(
                "smooth_path requires a non-empty path".to_owned(),
            ));
        }
        for coord in cells {
            if !self.contains(*coord) {
                return Err(NavError::OutOfBounds(format!(
                    "path cell ({}, {}) is outside grid",
                    coord.x, coord.y
                )));
            }
            if !self.is_walkable(*coord)? {
                return Err(NavError::BlockedStartGoal(format!(
                    "path cell ({}, {}) is blocked",
                    coord.x, coord.y
                )));
            }
        }
        if cells.len() <= 2 {
            return Ok(cells.to_vec());
        }
        let mut out: Vec<GridCoord> = Vec::new();
        let mut i: usize = 0;
        out.push(cells[0]);
        while i < cells.len().saturating_sub(1) {
            let mut best = i + 1;
            let mut j = cells.len().saturating_sub(1);
            while j > i + 1 {
                if self.line_of_sight(cells[i], cells[j])? {
                    best = j;
                    break;
                }
                j -= 1;
            }
            out.push(cells[best]);
            i = best;
            if out.len() > cells.len() {
                return Err(NavError::Limit(
                    "smoothed path grew unexpectedly".to_owned(),
                ));
            }
        }
        if out.last().copied() != cells.last().copied() {
            if let Some(last) = cells.last().copied() {
                out.push(last);
            }
        }
        Ok(out)
    }

    /// Converts a cell path to world-space waypoints (cell centers).
    pub fn cells_to_waypoints(&self, cells: &[GridCoord]) -> Result<Vec<NavPoint>, NavError> {
        let mut out = Vec::with_capacity(cells.len());
        for coord in cells {
            out.push(self.grid_to_world_center(*coord)?);
        }
        Ok(out)
    }

    /// Computes path cost for grid coordinates (adjacent 4/8-neighborhood moves).
    pub fn path_cost(&self, cells: &[GridCoord]) -> Result<f32, NavError> {
        path_cost_cells(self, cells)
    }

    /// Validates that a path is continuous (line-of-sight between consecutive waypoints),
    /// in bounds, and walkable. This accepts both adjacent-cell paths and smoothed
    /// line-of-sight string-pulled paths.
    pub fn validate_path(&self, cells: &[GridCoord]) -> Result<(), NavError> {
        if cells.is_empty() {
            return Err(NavError::InvalidConfig("path must not be empty".to_owned()));
        }
        for coord in cells {
            if !self.contains(*coord) {
                return Err(NavError::OutOfBounds(
                    "path contains out-of-bounds cell".to_owned(),
                ));
            }
            if !self.is_walkable(*coord)? {
                return Err(NavError::BlockedStartGoal(
                    "path contains blocked cell".to_owned(),
                ));
            }
        }
        for window in cells.windows(2) {
            let a = window[0];
            let b = window[1];
            if a == b {
                return Err(NavError::InvalidConfig(
                    "path contains duplicate consecutive cell".to_owned(),
                ));
            }
            if !self.line_of_sight(a, b)? {
                return Err(NavError::InvalidConfig(
                    "path is not continuous (no line of sight between consecutive waypoints)"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Computes a deterministic BFS distance field from `goal` over walkable 4-neighborhood.
    /// Returns `f32::INFINITY` for unreachable/blocked cells.
    pub fn distance_field(
        &self,
        goal: GridCoord,
        limits: PathLimits,
    ) -> Result<Vec<f32>, NavError> {
        limits.validate()?;
        if !self.contains(goal) {
            return Err(NavError::OutOfBounds(format!(
                "goal ({}, {}) is outside grid",
                goal.x, goal.y
            )));
        }
        if !self.is_walkable(goal)? {
            return Err(NavError::BlockedStartGoal(format!(
                "goal ({}, {}) is blocked",
                goal.x, goal.y
            )));
        }
        let total = self.cells.len();
        let mut dist = vec![f32::INFINITY; total];
        let mut q: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
        let goal_idx = self.index(goal)?;
        dist[goal_idx] = 0.0;
        q.push_back(goal_idx);
        let mut expansions: usize = 0;
        while let Some(idx) = q.pop_front() {
            expansions = expansions.saturating_add(1);
            if expansions > limits.max_expansions || expansions > limits.max_iterations {
                return Err(NavError::Limit(
                    "distance field expansion limit exceeded".to_owned(),
                ));
            }
            let coord = self.coord_from_index(idx)?;
            let base = dist[idx];
            let next_dist = base + self.config.cell_size;
            if !next_dist.is_finite() {
                return Err(NavError::Limit("distance field overflowed f32".to_owned()));
            }
            for (dx, dy) in CARDINAL_DIRS {
                let nx = i64::from(coord.x) + i64::from(dx);
                let ny = i64::from(coord.y) + i64::from(dy);
                if nx < 0 || ny < 0 || nx > i64::from(u32::MAX) || ny > i64::from(u32::MAX) {
                    continue;
                }
                let ncoord = GridCoord::new(nx as u32, ny as u32);
                if !self.contains(ncoord) {
                    continue;
                }
                let nidx = self.index(ncoord)?;
                if !self.cells[nidx].is_walkable() {
                    continue;
                }
                if dist[nidx].is_infinite() {
                    dist[nidx] = next_dist;
                    q.push_back(nidx);
                }
            }
        }
        Ok(dist)
    }
}

/// Options for deterministic flow-field construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowFieldOptions {
    /// Allow 8-neighborhood moves (diagonals). Corner-cutting is still forbidden.
    pub diagonal: bool,
    /// Maximum node expansions/pop operations. `None` uses a safe default derived from grid size.
    pub max_expansions: Option<usize>,
    /// Reserved default step cost override (must be finite and > 0 when provided).
    /// The field uses actual grid step costs (cardinal = `cell_size`, diagonal = `cell_size`*sqrt(2)).
    pub default_cost: Option<f32>,
}

impl FlowFieldOptions {
    /// Creates options with defaults (diagonal enabled).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            diagonal: true,
            max_expansions: None,
            default_cost: None,
        }
    }

    /// Validates options.
    pub fn validate(&self, cell_count: usize) -> Result<usize, NavError> {
        if let Some(cost) = self.default_cost {
            validate_finite_f32(cost, "flow.default_cost")?;
            if cost <= 0.0 {
                return Err(NavError::InvalidConfig(
                    "flow.default_cost must be greater than zero".to_owned(),
                ));
            }
        }
        let max_expansions = match self.max_expansions {
            Some(v) => v,
            None => cell_count.clamp(1, MAX_SEARCH_EXPANSIONS),
        };
        if max_expansions == 0 {
            return Err(NavError::InvalidConfig(
                "flow.max_expansions must be greater than zero".to_owned(),
            ));
        }
        if max_expansions > MAX_SEARCH_EXPANSIONS {
            return Err(NavError::Limit(format!(
                "flow.max_expansions {max_expansions} exceeds MAX_SEARCH_EXPANSIONS {MAX_SEARCH_EXPANSIONS}"
            )));
        }
        Ok(max_expansions)
    }
}

impl Default for FlowFieldOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Summary statistics for a built flow field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlowFieldStats {
    /// Number of reachable walkable cells (including goals).
    pub reachable_cells: usize,
    /// Number of goal cells.
    pub goal_cells: usize,
    /// Number of expanded/popped nodes during construction.
    pub expanded_nodes: usize,
}

/// Deterministic flow field over a [`NavGrid`].
///
/// Distances are world-unit path costs from each cell to the nearest goal.
/// Directions point to the next neighboring cell that strictly decreases distance,
/// following 4/8-connectivity rules without corner-cutting.
#[derive(Clone, Debug, PartialEq)]
pub struct FlowField {
    width: u32,
    height: u32,
    origin: NavPoint,
    cell_size: f32,
    diagonal: bool,
    goal_mask: Vec<bool>,
    blocked_mask: Vec<bool>,
    distances: Vec<f32>,
    /// Next step toward goal. `u32::MAX` means no next step (goal/unreachable/blocked).
    next: Vec<u32>,
    /// Normalized direction to next step. Zero for goal/unreachable/blocked.
    directions: Vec<[f32; 2]>,
    stats: FlowFieldStats,
}

impl FlowField {
    /// Returns grid width.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Returns grid height.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Returns build statistics.
    #[must_use]
    pub const fn stats(&self) -> FlowFieldStats {
        self.stats
    }

    /// Returns `true` when the field has no reachable cells.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.stats.reachable_cells == 0
    }

    /// Returns `true` when the coordinate is inside the field.
    #[must_use]
    pub const fn contains(&self, coord: GridCoord) -> bool {
        coord.x < self.width && coord.y < self.height
    }

    fn index(&self, coord: GridCoord) -> Option<usize> {
        if !self.contains(coord) {
            return None;
        }
        let idx = (coord.y as usize)
            .checked_mul(self.width as usize)
            .and_then(|v| v.checked_add(coord.x as usize))?;
        if idx < self.distances.len() {
            Some(idx)
        } else {
            None
        }
    }

    fn coord_from_index(&self, idx: usize) -> Option<GridCoord> {
        let w = self.width as usize;
        if w == 0 || idx >= self.distances.len() {
            return None;
        }
        Some(GridCoord::new((idx % w) as u32, (idx / w) as u32))
    }

    /// Returns the distance to the nearest goal in world units.
    /// Returns `None` for out-of-bounds or unreachable/blocked cells.
    #[must_use]
    pub fn distance_at(&self, coord: GridCoord) -> Option<f32> {
        let idx = self.index(coord)?;
        let d = self.distances[idx];
        if d.is_finite() {
            Some(d)
        } else {
            None
        }
    }

    /// Returns the next cell on a deterministic path toward the nearest goal.
    /// Returns `None` for goal, blocked, unreachable, or out-of-bounds cells.
    #[must_use]
    pub fn next_cell(&self, coord: GridCoord) -> Option<GridCoord> {
        let idx = self.index(coord)?;
        let next = self.next[idx];
        if next == u32::MAX {
            return None;
        }
        self.coord_from_index(next as usize)
    }

    /// Returns a normalized direction toward the next best cell.
    ///
    /// Contract:
    /// - `None` for out-of-bounds, blocked, or unreachable cells;
    /// - `Some([0.0, 0.0])` for a reachable goal cell;
    /// - `Some(dir)` with finite normalized components for other reachable cells.
    #[must_use]
    pub fn direction_at(&self, coord: GridCoord) -> Option<[f32; 2]> {
        let idx = self.index(coord)?;
        let d = self.distances[idx];
        if !d.is_finite() {
            return None;
        }
        Some(self.directions[idx])
    }

    /// Samples the field direction at a world point.
    ///
    /// The point is mapped to a grid cell using the same floor mapping as [`NavGrid`].
    /// Returns an error for non-finite points or out-of-bounds mapping.
    pub fn sample_direction(&self, point: NavPoint) -> Result<Option<[f32; 2]>, NavError> {
        let coord = self.world_to_grid(point)?;
        Ok(self.direction_at(coord))
    }

    /// Maps a world point to a grid coordinate using this field's geometry.
    pub fn world_to_grid(&self, point: NavPoint) -> Result<GridCoord, NavError> {
        validate_finite_f32(point.x, "world.x")?;
        validate_finite_f32(point.y, "world.y")?;
        let local_x = f64::from(point.x) - f64::from(self.origin.x);
        let local_y = f64::from(point.y) - f64::from(self.origin.y);
        let cell = f64::from(self.cell_size);
        if !local_x.is_finite() || !local_y.is_finite() || !cell.is_finite() || cell <= 0.0 {
            return Err(NavError::InvalidConfig(
                "invalid world/grid conversion parameters".to_owned(),
            ));
        }
        let gx = (local_x / cell).floor();
        let gy = (local_y / cell).floor();
        if gx < 0.0 || gy < 0.0 || gx > f64::from(u32::MAX) || gy > f64::from(u32::MAX) {
            return Err(NavError::OutOfBounds(format!(
                "world point ({}, {}) maps outside flow field",
                point.x, point.y
            )));
        }
        let coord = GridCoord::new(gx as u32, gy as u32);
        if !self.contains(coord) {
            return Err(NavError::OutOfBounds(format!(
                "world point ({}, {}) maps to cell ({}, {}) outside {}x{}",
                point.x, point.y, coord.x, coord.y, self.width, self.height
            )));
        }
        Ok(coord)
    }

    /// Returns a deterministic path by following `next_cell` links from `start`.
    ///
    /// This is an alternative to A* for one agent when a shared field exists.
    /// It fails for blocked/unreachable/out-of-bounds starts, detects cycles, and
    /// enforces a step limit.
    pub fn flow_path(
        &self,
        start: GridCoord,
        max_steps: Option<usize>,
    ) -> Result<Vec<GridCoord>, NavError> {
        if !self.contains(start) {
            return Err(NavError::OutOfBounds(format!(
                "flow_path start ({}, {}) is outside field",
                start.x, start.y
            )));
        }
        let start_idx = self.index(start).ok_or_else(|| {
            NavError::OutOfBounds("flow_path start index out of bounds".to_owned())
        })?;
        if self.blocked_mask[start_idx] {
            return Err(NavError::BlockedStartGoal(format!(
                "flow_path start ({}, {}) is blocked",
                start.x, start.y
            )));
        }
        if !self.distances[start_idx].is_finite() {
            return Err(NavError::Unreachable);
        }
        let limit = max_steps.unwrap_or(self.distances.len().saturating_add(1));
        if limit == 0 {
            return Err(NavError::InvalidConfig(
                "flow_path max_steps must be greater than zero".to_owned(),
            ));
        }
        if limit > MAX_PATH_LEN {
            return Err(NavError::Limit(format!(
                "flow_path max_steps {limit} exceeds MAX_PATH_LEN {MAX_PATH_LEN}"
            )));
        }

        let mut out: Vec<GridCoord> = Vec::new();
        let mut seen = vec![false; self.distances.len()];
        let mut cur = start;
        let mut steps: usize = 0;
        loop {
            let idx = self.index(cur).ok_or_else(|| {
                NavError::OutOfBounds("flow_path stepped out of bounds".to_owned())
            })?;
            if seen[idx] {
                return Err(NavError::InvalidConfig(
                    "flow_path detected a cycle".to_owned(),
                ));
            }
            seen[idx] = true;
            out.push(cur);
            if out.len() > MAX_PATH_LEN {
                return Err(NavError::Limit(format!(
                    "flow_path length {} exceeds MAX_PATH_LEN {}",
                    out.len(),
                    MAX_PATH_LEN
                )));
            }
            if self.goal_mask[idx] {
                return Ok(out);
            }
            let next = self.next[idx];
            if next == u32::MAX {
                return Err(NavError::Unreachable);
            }
            let next_coord = self.coord_from_index(next as usize).ok_or_else(|| {
                NavError::InvalidConfig("flow_path next index is invalid".to_owned())
            })?;
            let next_idx = self.index(next_coord).ok_or_else(|| {
                NavError::OutOfBounds("flow_path next cell is out of bounds".to_owned())
            })?;
            let cur_d = self.distances[idx];
            let next_d = self.distances[next_idx];
            if !cur_d.is_finite() || !next_d.is_finite() || next_d >= cur_d {
                return Err(NavError::InvalidConfig(
                    "flow_path does not monotonically decrease distance".to_owned(),
                ));
            }
            steps = steps.saturating_add(1);
            if steps > limit {
                return Err(NavError::Limit(format!(
                    "flow_path exceeded max_steps {limit}"
                )));
            }
            cur = next_coord;
        }
    }
}

impl NavGrid {
    /// Builds a deterministic flow field to a single goal cell.
    pub fn flow_field(
        &self,
        goal: GridCoord,
        options: &FlowFieldOptions,
    ) -> Result<FlowField, NavError> {
        self.flow_field_to_any(&[goal], options)
    }

    /// Builds a deterministic flow field to any of the given goal cells.
    pub fn flow_field_to_any(
        &self,
        goals: &[GridCoord],
        options: &FlowFieldOptions,
    ) -> Result<FlowField, NavError> {
        if goals.is_empty() {
            return Err(NavError::InvalidConfig(
                "flow_field requires at least one goal".to_owned(),
            ));
        }
        let max_expansions = options.validate(self.cells.len())?;
        let (goal_mask, goal_count) = self.flow_goal_mask(goals)?;

        let mut blocked_mask = vec![false; self.cells.len()];
        for (idx, cell) in self.cells.iter().enumerate() {
            blocked_mask[idx] = !cell.is_walkable();
        }

        let (mut distances, expanded) =
            self.compute_flow_distances(&goal_mask, options.diagonal, max_expansions)?;
        let (next, directions) =
            self.finalize_flow_directions(&goal_mask, options, &mut distances)?;

        // Recount reachable after safety adjustment.
        let mut reachable_final: usize = 0;
        for d in &distances {
            if d.is_finite() {
                reachable_final = reachable_final.saturating_add(1);
            }
        }

        Ok(FlowField {
            width: self.config.width,
            height: self.config.height,
            origin: self.config.origin,
            cell_size: self.config.cell_size,
            diagonal: options.diagonal,
            goal_mask,
            blocked_mask,
            distances,
            next,
            directions,
            stats: FlowFieldStats {
                reachable_cells: reachable_final,
                goal_cells: goal_count,
                expanded_nodes: expanded,
            },
        })
    }

    fn flow_goal_mask(&self, goals: &[GridCoord]) -> Result<(Vec<bool>, usize), NavError> {
        let mut goal_mask = vec![false; self.cells.len()];
        let mut goal_count: usize = 0;
        for coord in goals {
            if !self.contains(*coord) {
                return Err(NavError::OutOfBounds(format!(
                    "goal ({}, {}) is outside grid",
                    coord.x, coord.y
                )));
            }
            let idx = self.index(*coord)?;
            if !self.cells[idx].is_walkable() {
                return Err(NavError::BlockedStartGoal(format!(
                    "goal ({}, {}) is blocked",
                    coord.x, coord.y
                )));
            }
            if !goal_mask[idx] {
                goal_mask[idx] = true;
                goal_count = goal_count.saturating_add(1);
            }
        }
        if goal_count == 0 {
            return Err(NavError::InvalidConfig(
                "flow_field requires at least one valid goal".to_owned(),
            ));
        }
        Ok((goal_mask, goal_count))
    }

    fn compute_flow_distances(
        &self,
        goal_mask: &[bool],
        diagonal: bool,
        max_expansions: usize,
    ) -> Result<(Vec<f32>, usize), NavError> {
        let mut distances = vec![f32::INFINITY; self.cells.len()];
        let mut closed = vec![false; self.cells.len()];
        let mut heap: BinaryHeap<FlowHeapEntry> = BinaryHeap::new();

        for (idx, is_goal) in goal_mask.iter().enumerate() {
            if *is_goal {
                distances[idx] = 0.0;
                let coord = self.coord_from_index(idx)?;
                heap.push(FlowHeapEntry {
                    cost: 0.0,
                    x: coord.x,
                    y: coord.y,
                    idx: idx as u32,
                });
            }
        }

        let mut expanded: usize = 0;
        while let Some(entry) = heap.pop() {
            let idx = entry.idx as usize;
            if idx >= self.cells.len() {
                return Err(NavError::Limit("flow heap index out of bounds".to_owned()));
            }
            if closed[idx] {
                continue;
            }
            let current_dist = distances[idx];
            // Stale heap entry.
            if entry.cost.total_cmp(&current_dist) != Ordering::Equal {
                continue;
            }
            closed[idx] = true;
            expanded = expanded.saturating_add(1);
            if expanded > max_expansions {
                return Err(NavError::Limit(format!(
                    "flow field expansions exceeded limit {max_expansions}"
                )));
            }
            let current = self.coord_from_index(idx)?;
            self.relax_flow_neighbors(
                current,
                current_dist,
                diagonal,
                &mut distances,
                &closed,
                &mut heap,
            )?;
        }
        Ok((distances, expanded))
    }

    fn finalize_flow_directions(
        &self,
        goal_mask: &[bool],
        options: &FlowFieldOptions,
        distances: &mut [f32],
    ) -> Result<(Vec<u32>, Vec<[f32; 2]>), NavError> {
        let mut next = vec![u32::MAX; self.cells.len()];
        let mut directions = vec![[0.0_f32, 0.0_f32]; self.cells.len()];

        // Build next/direction for reachable cells. Deterministic neighbor order.
        for idx in 0..self.cells.len() {
            let dist = distances[idx];
            if !dist.is_finite() {
                continue;
            }
            if goal_mask[idx] {
                directions[idx] = [0.0, 0.0];
                next[idx] = u32::MAX;
                continue;
            }
            let coord = self.coord_from_index(idx)?;
            let mut best: Option<(f32, i32, i32, u32)> = None; // (dist, dir_rank not used; keep deterministic by order)
                                                               // neighbor order is fixed by FLOW_NEIGHBOR_DIRS
            for (order, (dx, dy, diagonal)) in FLOW_NEIGHBOR_DIRS.iter().copied().enumerate() {
                if diagonal && !options.diagonal {
                    continue;
                }
                let nx_i = i64::from(coord.x) + i64::from(dx);
                let ny_i = i64::from(coord.y) + i64::from(dy);
                if nx_i < 0 || ny_i < 0 || nx_i > i64::from(u32::MAX) || ny_i > i64::from(u32::MAX)
                {
                    continue;
                }
                let ncoord = GridCoord::new(nx_i as u32, ny_i as u32);
                if !self.contains(ncoord) {
                    continue;
                }
                let nidx = self.index(ncoord)?;
                if closed_state_unreachable(distances[nidx]) {
                    continue;
                }
                if !self.cells[nidx].is_walkable() {
                    continue;
                }
                if diagonal && !self.can_move_diagonal(coord, dx, dy)? {
                    continue;
                }
                let nd = distances[nidx];
                if !nd.is_finite() {
                    continue;
                }
                // Must strictly improve toward goal.
                if nd < dist {
                    let is_better = match best {
                        None => true,
                        Some((best_d, best_order, _, _)) => {
                            nd.total_cmp(&best_d) == Ordering::Less
                                || (nd.to_bits() == best_d.to_bits() && (order as i32) < best_order)
                        }
                    };
                    if is_better {
                        best = Some((nd, order as i32, 0, nidx as u32));
                    }
                }
            }
            if let Some((_best_d, _order, _, nidx_u32)) = best {
                let ncoord = self.coord_from_index(nidx_u32 as usize)?;
                let dir_x = (i64::from(ncoord.x) - i64::from(coord.x)) as f32;
                let dir_y = (i64::from(ncoord.y) - i64::from(coord.y)) as f32;
                let len = (dir_x * dir_x + dir_y * dir_y).sqrt();
                if !len.is_finite() || len <= 0.0 {
                    return Err(NavError::InvalidConfig(
                        "flow direction normalization failed".to_owned(),
                    ));
                }
                directions[idx] = [dir_x / len, dir_y / len];
                next[idx] = nidx_u32;
            } else if goal_mask[idx] {
                directions[idx] = [0.0, 0.0];
                next[idx] = u32::MAX;
            } else {
                // Reachable by distance but no strictly decreasing neighbor (should not happen in a valid Dijkstra field).
                // Keep as unreachable-like to avoid cycles.
                directions[idx] = [0.0, 0.0];
                next[idx] = u32::MAX;
                distances[idx] = f32::INFINITY;
            }
        }
        Ok((next, directions))
    }

    fn relax_flow_neighbors(
        &self,
        current: GridCoord,
        current_dist: f32,
        allow_diagonal: bool,
        distances: &mut [f32],
        closed: &[bool],
        heap: &mut BinaryHeap<FlowHeapEntry>,
    ) -> Result<(), NavError> {
        for (dx, dy, diagonal) in FLOW_NEIGHBOR_DIRS {
            if diagonal && !allow_diagonal {
                continue;
            }
            let nx_i = i64::from(current.x) + i64::from(dx);
            let ny_i = i64::from(current.y) + i64::from(dy);
            if nx_i < 0 || ny_i < 0 || nx_i > i64::from(u32::MAX) || ny_i > i64::from(u32::MAX) {
                continue;
            }
            let ncoord = GridCoord::new(nx_i as u32, ny_i as u32);
            if !self.contains(ncoord) {
                continue;
            }
            let nidx = self.index(ncoord)?;
            if closed[nidx] || !self.cells[nidx].is_walkable() {
                continue;
            }
            if diagonal && !self.can_move_diagonal(current, dx, dy)? {
                continue;
            }
            let step_cost = if diagonal {
                self.config.cell_size * std::f32::consts::SQRT_2
            } else {
                self.config.cell_size
            };
            if !step_cost.is_finite() || step_cost <= 0.0 {
                return Err(NavError::InvalidConfig(
                    "non-finite flow step cost".to_owned(),
                ));
            }
            let tentative = current_dist + step_cost;
            if !tentative.is_finite() {
                return Err(NavError::Limit("flow distance overflowed f32".to_owned()));
            }
            if tentative < distances[nidx] {
                distances[nidx] = tentative;
                heap.push(FlowHeapEntry {
                    cost: tentative,
                    x: ncoord.x,
                    y: ncoord.y,
                    idx: nidx as u32,
                });
            }
        }
        Ok(())
    }
}

/// Validates a flow field invariants for reachable cells.
pub fn validate_flow_field(field: &FlowField) -> Result<(), NavError> {
    if field.width == 0 || field.height == 0 {
        return Err(NavError::InvalidConfig(
            "flow field dimensions must be non-zero".to_owned(),
        ));
    }
    let expected = (field.width as usize)
        .checked_mul(field.height as usize)
        .ok_or_else(|| NavError::Limit("flow field size overflow".to_owned()))?;
    if field.distances.len() != expected
        || field.next.len() != expected
        || field.directions.len() != expected
        || field.goal_mask.len() != expected
        || field.blocked_mask.len() != expected
    {
        return Err(NavError::InvalidConfig(
            "flow field arrays have inconsistent lengths".to_owned(),
        ));
    }
    validate_finite_f32(field.cell_size, "flow.cell_size")?;
    if field.cell_size <= 0.0 {
        return Err(NavError::InvalidConfig(
            "flow.cell_size must be greater than zero".to_owned(),
        ));
    }
    for idx in 0..expected {
        let coord = field
            .coord_from_index(idx)
            .ok_or_else(|| NavError::InvalidConfig("flow field coord index invalid".to_owned()))?;
        let dist = field.distances[idx];
        let dir = field.directions[idx];
        if !dir[0].is_finite() || !dir[1].is_finite() {
            return Err(NavError::InvalidConfig(
                "flow field direction is not finite".to_owned(),
            ));
        }
        if field.blocked_mask[idx] {
            if dist.is_finite() || field.next[idx] != u32::MAX || dir != [0.0, 0.0] {
                return Err(NavError::InvalidConfig(
                    "blocked flow cell must be unreachable with zero direction".to_owned(),
                ));
            }
            continue;
        }
        if dist.is_finite() {
            if dist < 0.0 {
                return Err(NavError::InvalidConfig(
                    "flow distance must not be negative".to_owned(),
                ));
            }
            validate_reachable_flow_cell(field, idx, coord, dist, dir, expected)?;
        } else if field.next[idx] != u32::MAX || dir != [0.0, 0.0] {
            return Err(NavError::InvalidConfig(
                "unreachable flow cell must have no next step and zero direction".to_owned(),
            ));
        }
    }
    Ok(())
}

fn validate_reachable_flow_cell(
    field: &FlowField,
    idx: usize,
    coord: GridCoord,
    dist: f32,
    dir: [f32; 2],
    expected: usize,
) -> Result<(), NavError> {
    if field.goal_mask[idx] {
        if dist != 0.0 || field.next[idx] != u32::MAX || dir != [0.0, 0.0] {
            return Err(NavError::InvalidConfig(
                "goal flow cell must have zero distance and no next step".to_owned(),
            ));
        }
        return Ok(());
    }
    let next = field.next[idx];
    if next == u32::MAX {
        return Err(NavError::InvalidConfig(
            "reachable non-goal flow cell must have next step".to_owned(),
        ));
    }
    let next_idx = next as usize;
    if next_idx >= expected {
        return Err(NavError::OutOfBounds(
            "flow next index out of bounds".to_owned(),
        ));
    }
    let next_dist = field.distances[next_idx];
    if !next_dist.is_finite() || next_dist >= dist {
        return Err(NavError::InvalidConfig(
            "flow next step must decrease distance".to_owned(),
        ));
    }
    let next_coord = field
        .coord_from_index(next_idx)
        .ok_or_else(|| NavError::InvalidConfig("flow next coord invalid".to_owned()))?;
    let dx = i64::from(next_coord.x) - i64::from(coord.x);
    let dy = i64::from(next_coord.y) - i64::from(coord.y);
    let manhattan = dx.abs().max(dy.abs());
    if manhattan != 1 {
        return Err(NavError::InvalidConfig(
            "flow next step must be to an adjacent cell".to_owned(),
        ));
    }
    let is_diagonal = dx != 0 && dy != 0;
    if is_diagonal && !field.diagonal {
        return Err(NavError::InvalidConfig(
            "flow uses diagonal step but field is 4-connected".to_owned(),
        ));
    }
    let len = (dir[0] * dir[0] + dir[1] * dir[1]).sqrt();
    if !len.is_finite() || (len - 1.0).abs() > 0.001 {
        return Err(NavError::InvalidConfig(
            "flow direction must be normalized".to_owned(),
        ));
    }
    let ex = dx as f32;
    let ey = dy as f32;
    let elen = (ex * ex + ey * ey).sqrt();
    if !elen.is_finite() || elen <= 0.0 {
        return Err(NavError::InvalidConfig(
            "flow direction has invalid length".to_owned(),
        ));
    }
    if (dir[0] - ex / elen).abs() > 0.001 || (dir[1] - ey / elen).abs() > 0.001 {
        return Err(NavError::InvalidConfig(
            "flow direction does not match next cell".to_owned(),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct FlowHeapEntry {
    cost: f32,
    x: u32,
    y: u32,
    idx: u32,
}

impl PartialEq for FlowHeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits()
            && self.x == other.x
            && self.y == other.y
            && self.idx == other.idx
    }
}

impl Eq for FlowHeapEntry {}

impl PartialOrd for FlowHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FlowHeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by cost, then deterministic tie-break by (y, x, idx).
        let c = other.cost.total_cmp(&self.cost);
        if c != Ordering::Equal {
            return c;
        }
        let coord = (other.y, other.x).cmp(&(self.y, self.x));
        if coord != Ordering::Equal {
            return coord;
        }
        other.idx.cmp(&self.idx)
    }
}

const FLOW_NEIGHBOR_DIRS: [(i32, i32, bool); 8] = [
    (0, -1, false),
    (1, 0, false),
    (0, 1, false),
    (-1, 0, false),
    (1, -1, true),
    (1, 1, true),
    (-1, 1, true),
    (-1, -1, true),
];

fn closed_state_unreachable(distance: f32) -> bool {
    !distance.is_finite()
}

/// A crowd agent for simple deterministic local separation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrowdAgent {
    /// Agent position on the navigation plane (X, Z in Y-up convention).
    pub position: NavPoint,
    /// Collision/separation radius. Must be finite and >= 0.
    pub radius: f32,
    /// Optional velocity hint (not required). Must be finite when provided.
    pub velocity: Option<[f32; 2]>,
}

impl CrowdAgent {
    /// Creates a crowd agent.
    #[must_use]
    pub const fn new(position: NavPoint, radius: f32) -> Self {
        Self {
            position,
            radius,
            velocity: None,
        }
    }
}

/// Limits/options for deterministic separation steering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeparationOptions {
    /// Maximum number of agents supported by this helper.
    pub max_agents: usize,
    /// Maximum neighbors considered per agent (after deterministic selection).
    pub max_neighbors: usize,
}

impl Default for SeparationOptions {
    fn default() -> Self {
        Self {
            max_agents: 1024,
            max_neighbors: 32,
        }
    }
}

/// Computes deterministic local separation vectors for agents.
///
/// The algorithm is O(n^2) over the provided agents and is intentionally bounded by
/// `options.max_agents` to keep cost predictable. For each agent it considers other
/// agents within `radius_i + radius_j` and emits a normalized-away accumulator.
/// Output vectors are finite; zero when no separation is needed.
pub fn separate_agents(
    agents: &[CrowdAgent],
    options: SeparationOptions,
) -> Result<Vec<[f32; 2]>, NavError> {
    if options.max_agents == 0 {
        return Err(NavError::InvalidConfig(
            "separation max_agents must be greater than zero".to_owned(),
        ));
    }
    if options.max_neighbors == 0 {
        return Err(NavError::InvalidConfig(
            "separation max_neighbors must be greater than zero".to_owned(),
        ));
    }
    if agents.len() > options.max_agents {
        return Err(NavError::Limit(format!(
            "separation agent count {} exceeds max_agents {}",
            agents.len(),
            options.max_agents
        )));
    }
    for (idx, agent) in agents.iter().enumerate() {
        validate_finite_f32(agent.position.x, "agent.position.x")?;
        validate_finite_f32(agent.position.y, "agent.position.y")?;
        validate_finite_f32(agent.radius, "agent.radius")?;
        if agent.radius < 0.0 {
            return Err(NavError::InvalidConfig(format!(
                "agent[{idx}].radius must be >= 0"
            )));
        }
        if let Some(v) = agent.velocity {
            validate_finite_f32(v[0], "agent.velocity.x")?;
            validate_finite_f32(v[1], "agent.velocity.y")?;
        }
    }

    let mut out = vec![[0.0_f32, 0.0_f32]; agents.len()];
    for i in 0..agents.len() {
        // Collect candidate neighbors deterministically (index order) with overlap metric.
        let mut candidates: Vec<(usize, f32)> = Vec::new();
        for j in 0..agents.len() {
            if i == j {
                continue;
            }
            let dx = agents[i].position.x - agents[j].position.x;
            let dy = agents[i].position.y - agents[j].position.y;
            let dist_sq = dx * dx + dy * dy;
            if !dist_sq.is_finite() {
                return Err(NavError::Limit(
                    "separation distance overflowed f32".to_owned(),
                ));
            }
            let min_dist = agents[i].radius + agents[j].radius;
            let min_dist_sq = min_dist * min_dist;
            if dist_sq < min_dist_sq {
                candidates.push((j, dist_sq));
            }
        }
        // Deterministic: sort by (distance_sq, index).
        candidates.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        if candidates.len() > options.max_neighbors {
            candidates.truncate(options.max_neighbors);
        }
        let mut sx = 0.0_f32;
        let mut sy = 0.0_f32;
        for (j, dist_sq) in candidates {
            let dx = agents[i].position.x - agents[j].position.x;
            let dy = agents[i].position.y - agents[j].position.y;
            if dist_sq <= 1.0e-12 {
                // Deterministic fallback direction based on indices.
                let angle = ((i as f32) * 1.618_034_f32 + (j as f32) * 0.754_877_7_f32)
                    % std::f32::consts::TAU;
                sx += angle.cos();
                sy += angle.sin();
                continue;
            }
            let dist = dist_sq.sqrt();
            if !dist.is_finite() || dist <= 0.0 {
                continue;
            }
            let min_dist = agents[i].radius + agents[j].radius;
            let strength = ((min_dist - dist) / min_dist.max(1.0e-6)).clamp(0.0, 1.0);
            sx += (dx / dist) * strength;
            sy += (dy / dist) * strength;
        }
        let len = (sx * sx + sy * sy).sqrt();
        if len.is_finite() && len > 1.0e-6 {
            out[i] = [sx / len, sy / len];
        } else {
            out[i] = [0.0, 0.0];
        }
    }
    Ok(out)
}

fn validate_finite_f32(value: f32, name: &'static str) -> Result<(), NavError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(NavError::NonFinite(name))
    }
}

fn checked_cell_count(width: u32, height: u32) -> Result<usize, NavError> {
    let count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| NavError::Limit("grid cell count overflow".to_owned()))?;
    Ok(count)
}

fn heuristic_octile(a: GridCoord, b: GridCoord, cell_size: f32) -> f32 {
    let dx = (i64::from(a.x) - i64::from(b.x)).abs() as f32;
    let dy = (i64::from(a.y) - i64::from(b.y)).abs() as f32;
    let min_d = dx.min(dy);
    let max_d = dx.max(dy);
    let h = ((std::f32::consts::SQRT_2 - 1.0) * min_d + max_d) * cell_size;
    if h.is_finite() {
        h
    } else {
        f32::MAX
    }
}

fn path_cost_cells(grid: &NavGrid, cells: &[GridCoord]) -> Result<f32, NavError> {
    if cells.is_empty() {
        return Err(NavError::InvalidConfig(
            "path cost requires a non-empty path".to_owned(),
        ));
    }
    let mut cost: f32 = 0.0;
    for window in cells.windows(2) {
        let a = window[0];
        let b = window[1];
        let dx = (i64::from(a.x) - i64::from(b.x)).abs();
        let dy = (i64::from(a.y) - i64::from(b.y)).abs();
        let step = match (dx, dy) {
            (0, 0) => 0.0,
            (1, 0) | (0, 1) => grid.config.cell_size,
            (1, 1) => grid.config.cell_size * std::f32::consts::SQRT_2,
            _ => {
                return Err(NavError::InvalidConfig(
                    "path contains non-adjacent step".to_owned(),
                ))
            }
        };
        cost += step;
        if !cost.is_finite() {
            return Err(NavError::Limit("path cost overflowed f32".to_owned()));
        }
    }
    Ok(cost)
}

struct AstarContext {
    g_score: Vec<f32>,
    came_from: Vec<u32>,
    closed: Vec<bool>,
    open: BinaryHeap<HeapEntry>,
}

#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    f: f32,
    h: f32,
    x: u32,
    y: u32,
    idx: u32,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.f.to_bits() == other.f.to_bits()
            && self.h.to_bits() == other.h.to_bits()
            && self.x == other.x
            && self.y == other.y
            && self.idx == other.idx
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is a max-heap; reverse ordering for min-f, then min-h, then min-y/x.
        let f_ord = other.f.total_cmp(&self.f);
        if f_ord != Ordering::Equal {
            return f_ord;
        }
        let h_ord = other.h.total_cmp(&self.h);
        if h_ord != Ordering::Equal {
            return h_ord;
        }
        // Deterministic coordinate tie-break: smaller (y, x) is preferred.
        let coord_ord = (other.y, other.x).cmp(&(self.y, self.x));
        if coord_ord != Ordering::Equal {
            return coord_ord;
        }
        other.idx.cmp(&self.idx)
    }
}

fn ogon_limits_for_navgrid() -> OgonLimits {
    OgonLimits {
        max_input_bytes: MAX_NAVGRID_OGON_BYTES,
        max_tokens: 4096,
        max_nodes: 1,
        max_edges: 0,
        max_endpoints_per_edge: 0,
        max_tags_per_item: 0,
        max_attributes_per_item: 16,
        max_depth: 8,
        max_container_entries: 16,
        max_string_bytes: MAX_GRID_CELLS,
        max_identifier_bytes: 64,
        max_base64_bytes: 0,
        max_metadata_entries: 8,
        max_data_blocks: 0,
        max_tables: 0,
        max_templates: 0,
        max_schemas: 0,
        max_table_rows: 0,
        max_table_columns: 0,
        max_template_depth: 0,
        max_template_body_bytes: 0,
        max_include_depth: 0,
        max_include_files: 0,
        max_include_file_bytes: 0,
        max_include_total_bytes: 0,
        max_stream_frames: 0,
    }
}

fn navgrid_ogon_metadata() -> Result<OgonMetadata, NavGridOgonError> {
    let mut custom = BTreeMap::new();
    custom.insert("format".to_owned(), NAVGRID_OGON_FORMAT.to_owned());
    custom.insert("schema".to_owned(), NAVGRID_OGON_SCHEMA.to_owned());
    Ok(OgonMetadata {
        version: Some(OGON_VERSION.to_owned()),
        author: None,
        description: None,
        custom,
    })
}

fn validate_navgrid_ogon_metadata(metadata: &OgonMetadata) -> Result<(), NavGridOgonError> {
    match metadata.get("version") {
        Some(OGON_VERSION) => {}
        Some(other) => {
            return Err(NavGridOgonError::InvalidMetadata(format!(
                "unsupported OGON version {other:?}"
            )))
        }
        None => {
            return Err(NavGridOgonError::InvalidMetadata(
                "missing OGON version metadata".to_owned(),
            ))
        }
    }
    match metadata.get("format") {
        Some(NAVGRID_OGON_FORMAT) => {}
        Some(other) => {
            return Err(NavGridOgonError::InvalidMetadata(format!(
                "unsupported navgrid format {other:?}"
            )))
        }
        None => {
            return Err(NavGridOgonError::InvalidMetadata(
                "missing navgrid format metadata".to_owned(),
            ))
        }
    }
    match metadata.get("schema") {
        Some(NAVGRID_OGON_SCHEMA) => {}
        Some(other) => {
            return Err(NavGridOgonError::InvalidMetadata(format!(
                "unsupported navgrid schema {other:?}"
            )))
        }
        None => {
            return Err(NavGridOgonError::InvalidMetadata(
                "missing navgrid schema metadata".to_owned(),
            ))
        }
    }
    for key in metadata.custom.keys() {
        if key != "format" && key != "schema" {
            return Err(NavGridOgonError::InvalidMetadata(format!(
                "unknown navgrid metadata key {key:?}"
            )));
        }
    }
    if metadata.author.is_some() || metadata.description.is_some() {
        return Err(NavGridOgonError::InvalidMetadata(
            "navgrid OGON metadata must not contain author/description".to_owned(),
        ));
    }
    Ok(())
}

fn validate_navgrid_ogon_shape(document: &OgonDocument) -> Result<(), NavGridOgonError> {
    if !document.schemas.is_empty() {
        return Err(NavGridOgonError::InvalidShape(
            "navgrid OGON must not contain schemas".to_owned(),
        ));
    }
    if !document.graph.edges.is_empty() {
        return Err(NavGridOgonError::InvalidShape(
            "navgrid OGON must not contain edges".to_owned(),
        ));
    }
    if !document.graph.data_blocks.is_empty()
        || !document.graph.tables.is_empty()
        || !document.graph.templates.is_empty()
    {
        return Err(NavGridOgonError::InvalidShape(
            "navgrid OGON must not contain data/table/template blocks".to_owned(),
        ));
    }
    if document.graph.nodes.len() != 1 {
        return Err(NavGridOgonError::InvalidShape(format!(
            "navgrid OGON must contain exactly one NavGrid node (got {})",
            document.graph.nodes.len()
        )));
    }
    Ok(())
}

fn ogon_i64_field(node: &OgonNode, key: &str) -> Result<i64, NavGridOgonError> {
    match node.get_attribute(key) {
        Some(OgonValue::Int(value)) => Ok(*value),
        Some(other) => Err(NavGridOgonError::InvalidField(format!(
            "field {key:?} must be integer, got {}",
            other.type_name()
        ))),
        None => Err(NavGridOgonError::InvalidField(format!(
            "missing field {key:?}"
        ))),
    }
}

fn ogon_f32_field(node: &OgonNode, key: &str) -> Result<f32, NavGridOgonError> {
    let value = match node.get_attribute(key) {
        Some(OgonValue::Float(value)) => *value,
        Some(OgonValue::Int(value)) => *value as f64,
        Some(other) => {
            return Err(NavGridOgonError::InvalidField(format!(
                "field {key:?} must be number, got {}",
                other.type_name()
            )))
        }
        None => {
            return Err(NavGridOgonError::InvalidField(format!(
                "missing field {key:?}"
            )))
        }
    };
    if !value.is_finite() {
        return Err(NavGridOgonError::InvalidField(format!(
            "field {key:?} must be finite"
        )));
    }
    let as_f32 = value as f32;
    if !as_f32.is_finite() {
        return Err(NavGridOgonError::InvalidField(format!(
            "field {key:?} is out of f32 range"
        )));
    }
    if (f64::from(as_f32) != value) && (value > f64::from(f32::MAX) || value < f64::from(f32::MIN))
    {
        return Err(NavGridOgonError::InvalidField(format!(
            "field {key:?} is out of f32 range"
        )));
    }
    Ok(as_f32)
}

fn ogon_u32_field(node: &OgonNode, key: &str) -> Result<u32, NavGridOgonError> {
    let value = ogon_i64_field(node, key)?;
    if value < 0 || value > i64::from(u32::MAX) {
        return Err(NavGridOgonError::InvalidField(format!(
            "field {key:?} is out of u32 range: {value}"
        )));
    }
    Ok(value as u32)
}

fn ogon_string_field<'a>(node: &'a OgonNode, key: &str) -> Result<&'a str, NavGridOgonError> {
    match node.get_attribute(key) {
        Some(OgonValue::String(value)) => Ok(value.as_str()),
        Some(other) => Err(NavGridOgonError::InvalidField(format!(
            "field {key:?} must be string, got {}",
            other.type_name()
        ))),
        None => Err(NavGridOgonError::InvalidField(format!(
            "missing field {key:?}"
        ))),
    }
}

fn ensure_no_unknown_navgrid_fields(node: &OgonNode) -> Result<(), NavGridOgonError> {
    const ALLOWED: &[&str] = &[
        "width",
        "height",
        "cell_size",
        "origin_x",
        "origin_y",
        "cells",
    ];
    for key in node.attributes.keys() {
        if !ALLOWED.iter().any(|allowed| allowed == &key.as_str()) {
            return Err(NavGridOgonError::InvalidField(format!(
                "unknown field {key:?}"
            )));
        }
    }
    for key in ALLOWED {
        if node.get_attribute(key).is_none() {
            return Err(NavGridOgonError::InvalidField(format!(
                "missing field {key:?}"
            )));
        }
    }
    Ok(())
}

fn encode_navgrid_cells(
    cells: &[Cell],
    width: u32,
    height: u32,
) -> Result<String, NavGridOgonError> {
    let count = checked_cell_count(width, height).map_err(NavGridOgonError::from)?;
    if cells.len() != count {
        return Err(NavGridOgonError::InvalidGrid(format!(
            "cell buffer length {} does not match {}x{} ({count})",
            cells.len(),
            width,
            height
        )));
    }
    let mut out = String::with_capacity(count);
    for cell in cells {
        out.push(match cell {
            Cell::Walkable => '.',
            Cell::Blocked => '#',
        });
    }
    Ok(out)
}

fn decode_navgrid_cells(
    text: &str,
    width: u32,
    height: u32,
) -> Result<Vec<Cell>, NavGridOgonError> {
    let expected = checked_cell_count(width, height).map_err(NavGridOgonError::from)?;
    if text.len() != expected {
        return Err(NavGridOgonError::InvalidGrid(format!(
            "cells string length {} does not match width*height {} ({}x{})",
            text.len(),
            expected,
            width,
            height
        )));
    }
    if expected > MAX_GRID_CELLS {
        return Err(NavGridOgonError::Limit(format!(
            "cell count {expected} exceeds MAX_GRID_CELLS {MAX_GRID_CELLS}"
        )));
    }
    let mut cells = Vec::with_capacity(expected);
    for (idx, ch) in text.bytes().enumerate() {
        let cell = match ch {
            b'.' => Cell::Walkable,
            b'#' => Cell::Blocked,
            _ => {
                return Err(NavGridOgonError::InvalidGrid(format!(
                    "invalid cell character 0x{ch:02X} at index {idx}"
                )))
            }
        };
        cells.push(cell);
    }
    Ok(cells)
}

fn read_navgrid_text_file_limited(
    path: &Path,
    max_bytes: usize,
) -> Result<String, NavGridOgonError> {
    let metadata = fs::metadata(path).map_err(|error| {
        NavGridOgonError::Io(format!(
            "failed to read metadata for {}: {error}",
            path.display()
        ))
    })?;
    if !metadata.is_file() {
        return Err(NavGridOgonError::Io(format!(
            "path is not a regular file: {}",
            path.display()
        )));
    }
    let len = usize::try_from(metadata.len())
        .map_err(|_| NavGridOgonError::Limit(format!("file is too large: {}", path.display())))?;
    if len > max_bytes {
        return Err(NavGridOgonError::Limit(format!(
            "file {} exceeds {max_bytes} bytes",
            path.display()
        )));
    }
    let bytes = fs::read(path).map_err(|error| {
        NavGridOgonError::Io(format!("failed to read {}: {error}", path.display()))
    })?;
    if bytes.len() > max_bytes {
        return Err(NavGridOgonError::Limit(format!(
            "file {} exceeds {max_bytes} bytes",
            path.display()
        )));
    }
    String::from_utf8(bytes).map_err(|error| {
        NavGridOgonError::Io(format!(
            "file {} is not UTF-8 text: {error}",
            path.display()
        ))
    })
}

fn atomic_write_navgrid_text_file(path: &Path, text: &str) -> Result<(), NavGridOgonError> {
    if text.len() > MAX_NAVGRID_OGON_BYTES {
        return Err(NavGridOgonError::Limit(format!(
            "output exceeds {MAX_NAVGRID_OGON_BYTES} bytes"
        )));
    }
    if path.exists() {
        let metadata = fs::metadata(path).map_err(|error| {
            NavGridOgonError::Io(format!(
                "failed to inspect target {}: {error}",
                path.display()
            ))
        })?;
        if !metadata.is_file() {
            return Err(NavGridOgonError::Io(format!(
                "target path is not a regular file: {}",
                path.display()
            )));
        }
    }

    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    if !parent.as_os_str().is_empty() {
        fs::create_dir_all(parent).map_err(|error| {
            NavGridOgonError::Io(format!(
                "failed to create parent directory {}: {error}",
                parent.display()
            ))
        })?;
    }
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            NavGridOgonError::Io(format!("invalid target file name: {}", path.display()))
        })?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let sequence = NAVGRID_TEMP_FILE_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
    let temp_name = format!(".{file_name}.tmp-{}-{nonce}-{sequence}", std::process::id());
    let temp_path: PathBuf = parent.join(temp_name);

    let mut file = fs::File::create(&temp_path).map_err(|error| {
        NavGridOgonError::Io(format!(
            "failed to create temp file {}: {error}",
            temp_path.display()
        ))
    })?;
    file.write_all(text.as_bytes()).map_err(|error| {
        let _ = fs::remove_file(&temp_path);
        NavGridOgonError::Io(format!(
            "failed to write temp file {}: {error}",
            temp_path.display()
        ))
    })?;
    file.sync_all().map_err(|error| {
        let _ = fs::remove_file(&temp_path);
        NavGridOgonError::Io(format!(
            "failed to sync temp file {}: {error}",
            temp_path.display()
        ))
    })?;
    drop(file);

    if let Err(first_error) = fs::rename(&temp_path, path) {
        if !path.exists() {
            let _ = fs::remove_file(&temp_path);
            return Err(NavGridOgonError::Io(format!(
                "failed to rename temp file {} to {}: {first_error}",
                temp_path.display(),
                path.display()
            )));
        }
        fs::remove_file(path).map_err(|error| {
            let _ = fs::remove_file(&temp_path);
            NavGridOgonError::Io(format!(
                "failed to replace existing file {}: {error}",
                path.display()
            ))
        })?;
        fs::rename(&temp_path, path).map_err(|error| {
            let _ = fs::remove_file(&temp_path);
            NavGridOgonError::Io(format!(
                "failed to rename temp file {} to {}: {error}",
                temp_path.display(),
                path.display()
            ))
        })?;
    }
    Ok(())
}

impl NavGrid {
    /// Serializes this navgrid as a deterministic schema-1 OGON document.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, NavGridOgonError> {
        self.config.validate().map_err(NavGridOgonError::from)?;
        let expected = checked_cell_count(self.config.width, self.config.height)
            .map_err(NavGridOgonError::from)?;
        if self.cells.len() != expected {
            return Err(NavGridOgonError::InvalidGrid(format!(
                "cell buffer length {} does not match {}x{}",
                self.cells.len(),
                self.config.width,
                self.config.height
            )));
        }

        let mut node = OgonNode::new(NAVGRID_NODE_TYPE, NAVGRID_NODE_ID);
        node.attributes.insert(
            "cell_size".to_owned(),
            OgonValue::Float(f64::from(self.config.cell_size)),
        );
        node.attributes.insert(
            "cells".to_owned(),
            OgonValue::String(encode_navgrid_cells(
                &self.cells,
                self.config.width,
                self.config.height,
            )?),
        );
        node.attributes.insert(
            "height".to_owned(),
            OgonValue::Int(i64::from(self.config.height)),
        );
        node.attributes.insert(
            "origin_x".to_owned(),
            OgonValue::Float(f64::from(self.config.origin.x)),
        );
        node.attributes.insert(
            "origin_y".to_owned(),
            OgonValue::Float(f64::from(self.config.origin.y)),
        );
        node.attributes.insert(
            "width".to_owned(),
            OgonValue::Int(i64::from(self.config.width)),
        );

        let mut document = OgonDocument {
            metadata: navgrid_ogon_metadata()?,
            ..OgonDocument::default()
        };
        document
            .graph
            .add_node(node)
            .map_err(NavGridOgonError::from)?;
        validate_navgrid_ogon_metadata(&document.metadata)?;
        validate_navgrid_ogon_shape(&document)?;
        Ok(document)
    }

    /// Serializes this navgrid as canonical OGON text (`format=3tone.ai.navgrid`, schema=1).
    ///
    /// The output is deterministic: serializing the same grid twice yields identical text.
    pub fn to_ogon_string(&self) -> Result<String, NavGridOgonError> {
        let document = self.to_ogon_document()?;
        let text = document.to_ogon_with_limits(&ogon_limits_for_navgrid())?;
        if text.len() > MAX_NAVGRID_OGON_BYTES {
            return Err(NavGridOgonError::Limit(format!(
                "navgrid OGON output exceeds {MAX_NAVGRID_OGON_BYTES} bytes"
            )));
        }
        Ok(text)
    }

    /// Parses a navgrid from a strict schema-1 OGON document.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, NavGridOgonError> {
        validate_navgrid_ogon_metadata(&document.metadata)?;
        validate_navgrid_ogon_shape(document)?;

        let node = document
            .graph
            .nodes
            .first()
            .ok_or_else(|| NavGridOgonError::InvalidShape("missing NavGrid node".to_owned()))?;
        if node.type_name != NAVGRID_NODE_TYPE {
            return Err(NavGridOgonError::InvalidShape(format!(
                "expected node type {NAVGRID_NODE_TYPE:?}, got {:?}",
                node.type_name
            )));
        }
        if node.id != NAVGRID_NODE_ID {
            return Err(NavGridOgonError::InvalidShape(format!(
                "expected node id {NAVGRID_NODE_ID:?}, got {:?}",
                node.id
            )));
        }
        if !node.tags.is_empty() {
            return Err(NavGridOgonError::InvalidShape(
                "navgrid node must not have tags".to_owned(),
            ));
        }
        ensure_no_unknown_navgrid_fields(node)?;

        let width = ogon_u32_field(node, "width")?;
        let height = ogon_u32_field(node, "height")?;
        let cell_size = ogon_f32_field(node, "cell_size")?;
        let origin_x = ogon_f32_field(node, "origin_x")?;
        let origin_y = ogon_f32_field(node, "origin_y")?;

        let config = NavGridConfig {
            origin: NavPoint::new(origin_x, origin_y),
            cell_size,
            width,
            height,
        };
        config.validate().map_err(NavGridOgonError::from)?;

        let expected = checked_cell_count(width, height).map_err(NavGridOgonError::from)?;
        if expected > MAX_GRID_CELLS {
            return Err(NavGridOgonError::Limit(format!(
                "cell count {expected} exceeds MAX_GRID_CELLS {MAX_GRID_CELLS}"
            )));
        }

        let cells_text = ogon_string_field(node, "cells")?;
        if cells_text.len() > MAX_GRID_CELLS {
            return Err(NavGridOgonError::Limit(format!(
                "cells string length {} exceeds MAX_GRID_CELLS {}",
                cells_text.len(),
                MAX_GRID_CELLS
            )));
        }
        let cells = decode_navgrid_cells(cells_text, width, height)?;

        let grid = Self { config, cells };
        debug_assert_eq!(grid.cells.len(), expected);
        Ok(grid)
    }

    /// Parses a navgrid from strict schema-1 OGON text.
    ///
    /// This parse is transactional: invalid input returns an error and no grid is produced.
    /// JSON input (`{`/`[`), empty/oversized input, invalid metadata/shape/fields/cells,
    /// and limit violations are rejected with typed errors.
    pub fn from_ogon_string(text: &str) -> Result<Self, NavGridOgonError> {
        if text.len() > MAX_NAVGRID_OGON_BYTES {
            return Err(NavGridOgonError::Limit(format!(
                "navgrid OGON input exceeds {MAX_NAVGRID_OGON_BYTES} bytes"
            )));
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(NavGridOgonError::InvalidShape(
                "navgrid OGON input is empty".to_owned(),
            ));
        }
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            return Err(NavGridOgonError::InvalidShape(
                "JSON input is not accepted for navgrid OGON".to_owned(),
            ));
        }
        let options = OgonParseOptions {
            limits: ogon_limits_for_navgrid(),
            ..OgonParseOptions::default()
        };
        let document = OgonDocument::parse_with_options(text, &options)?;
        Self::from_ogon_document(&document)
    }

    /// Saves the navgrid as OGON text atomically (temp file + rename).
    ///
    /// The parent directory is created if missing. On failure the temporary file is
    /// cleaned up; the destination is only replaced after the temp file is fully written
    /// and synced.
    pub fn save_to_file(&self, path: impl AsRef<Path>) -> Result<(), NavGridOgonError> {
        let text = self.to_ogon_string()?;
        atomic_write_navgrid_text_file(path.as_ref(), &text)
    }

    /// Loads a navgrid from an OGON file transactionally.
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, NavGridOgonError> {
        let text = read_navgrid_text_file_limited(path.as_ref(), MAX_NAVGRID_OGON_BYTES)?;
        Self::from_ogon_string(&text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(w: u32, h: u32) -> NavGridConfig {
        NavGridConfig {
            origin: NavPoint::new(0.0, 0.0),
            cell_size: 1.0,
            width: w,
            height: h,
        }
    }

    fn make_grid() -> NavGrid {
        // 5x5:
        // .....
        // .###.
        // .#...
        // .###.
        // .....
        let mut g = NavGrid::new(cfg(5, 5)).expect("grid");
        for x in 1..=3 {
            g.set_blocked(GridCoord::new(x, 1)).expect("set");
            g.set_blocked(GridCoord::new(x, 3)).expect("set");
        }
        g.set_blocked(GridCoord::new(1, 2)).expect("set");
        g
    }

    #[test]
    fn config_validation_rejects_bad_values() {
        let bad = NavGridConfig {
            origin: NavPoint::new(0.0, 0.0),
            cell_size: 0.0,
            width: 1,
            height: 1,
        };
        assert!(matches!(bad.validate(), Err(NavError::InvalidConfig(_))));
        let bad = NavGridConfig {
            origin: NavPoint::new(f32::NAN, 0.0),
            cell_size: 1.0,
            width: 1,
            height: 1,
        };
        assert!(matches!(
            bad.validate(),
            Err(NavError::NonFinite("origin.x"))
        ));
        let bad = NavGridConfig {
            origin: NavPoint::new(0.0, f32::INFINITY),
            cell_size: 1.0,
            width: 1,
            height: 1,
        };
        assert!(matches!(
            bad.validate(),
            Err(NavError::NonFinite("origin.y"))
        ));
        let bad = NavGridConfig {
            origin: NavPoint::new(0.0, 0.0),
            cell_size: f32::NAN,
            width: 1,
            height: 1,
        };
        assert!(matches!(
            bad.validate(),
            Err(NavError::NonFinite("cell_size"))
        ));
        let bad = NavGridConfig {
            origin: NavPoint::new(0.0, 0.0),
            cell_size: 1.0,
            width: 0,
            height: 1,
        };
        assert!(matches!(bad.validate(), Err(NavError::InvalidConfig(_))));
        let bad = NavGridConfig {
            origin: NavPoint::new(0.0, 0.0),
            cell_size: 1.0,
            width: MAX_GRID_DIM + 1,
            height: 1,
        };
        assert!(matches!(bad.validate(), Err(NavError::InvalidConfig(_))));
    }

    #[test]
    fn from_mask_and_ascii_roundtrip_basic() {
        let c = cfg(3, 2);
        let g = NavGrid::from_mask(c, b"..#.#.").expect("mask");
        assert!(g.is_walkable(GridCoord::new(0, 0)).expect("w"));
        assert!(!g.is_walkable(GridCoord::new(2, 0)).expect("b"));
        let g2 = NavGrid::from_ascii_rows(c, "..#\n.#.").expect("ascii");
        assert_eq!(g, g2);
    }

    #[test]
    fn world_grid_conversion_and_bounds() {
        let g = NavGrid::new(NavGridConfig {
            origin: NavPoint::new(10.0, 20.0),
            cell_size: 2.0,
            width: 4,
            height: 3,
        })
        .expect("g");
        let c = g.world_to_grid(NavPoint::new(10.0, 20.0)).expect("c");
        assert_eq!(c, GridCoord::new(0, 0));
        let c = g.world_to_grid(NavPoint::new(11.9, 21.9)).expect("c");
        assert_eq!(c, GridCoord::new(0, 0));
        let c = g.world_to_grid(NavPoint::new(12.0, 20.0)).expect("c");
        assert_eq!(c, GridCoord::new(1, 0));
        let p = g.grid_to_world_center(GridCoord::new(1, 2)).expect("p");
        assert_eq!(p, NavPoint::new(13.0, 25.0));
        assert!(matches!(
            g.world_to_grid(NavPoint::new(9.9, 20.0)),
            Err(NavError::OutOfBounds(_))
        ));
        assert!(matches!(
            g.world_to_grid(NavPoint::new(18.0, 20.0)),
            Err(NavError::OutOfBounds(_))
        ));
        assert!(matches!(
            g.world_to_grid(NavPoint::new(f32::NAN, 0.0)),
            Err(NavError::NonFinite("world.x"))
        ));
    }

    #[test]
    fn path_simple_straight_line() {
        let g = NavGrid::new(cfg(5, 1)).expect("g");
        let res = g
            .find_path_cells(
                GridCoord::new(0, 0),
                GridCoord::new(4, 0),
                PathLimits::default(),
            )
            .expect("path");
        assert_eq!(res.cells.first().copied(), Some(GridCoord::new(0, 0)));
        assert_eq!(res.cells.last().copied(), Some(GridCoord::new(4, 0)));
        assert_eq!(res.cells.len(), 5);
        assert!((res.cost - 4.0).abs() < 0.001);
    }

    #[test]
    fn path_avoids_wall_and_is_deterministic() {
        let g = make_grid();
        let limits = PathLimits::default();
        let a = g
            .find_path_cells(GridCoord::new(0, 2), GridCoord::new(4, 2), limits)
            .expect("a");
        let b = g
            .find_path_cells(GridCoord::new(0, 2), GridCoord::new(4, 2), limits)
            .expect("b");
        assert_eq!(a.cells, b.cells);
        assert_eq!(a.waypoints, b.waypoints);
        assert!(a.cells.iter().all(|c| g.is_walkable(*c).expect("walk")));
        // Must not pass through blocked (1,2).
        assert!(!a.cells.contains(&GridCoord::new(1, 2)));
        g.validate_path(&a.cells).expect("valid");
    }

    #[test]
    fn diagonal_corner_cutting_forbidden() {
        // .#
        // #.
        // moving diagonally from (0,0) to (1,1) would cut corners and must be disallowed.
        let mut g = NavGrid::new(cfg(2, 2)).expect("g");
        g.set_blocked(GridCoord::new(1, 0)).expect("b");
        g.set_blocked(GridCoord::new(0, 1)).expect("b");
        let err = g
            .find_path_cells(
                GridCoord::new(0, 0),
                GridCoord::new(1, 1),
                PathLimits::default(),
            )
            .unwrap_err();
        assert!(matches!(err, NavError::Unreachable));
        assert!(!g
            .line_of_sight(GridCoord::new(0, 0), GridCoord::new(1, 1))
            .expect("los"));
    }

    #[test]
    fn diagonal_allowed_when_adjacent_clear() {
        let g = NavGrid::new(cfg(2, 2)).expect("g");
        let res = g
            .find_path_cells(
                GridCoord::new(0, 0),
                GridCoord::new(1, 1),
                PathLimits::default(),
            )
            .expect("path");
        assert_eq!(res.cells, vec![GridCoord::new(0, 0), GridCoord::new(1, 1)]);
        assert!((res.cost - std::f32::consts::SQRT_2).abs() < 0.001);
        assert!(g
            .line_of_sight(GridCoord::new(0, 0), GridCoord::new(1, 1))
            .expect("los"));
    }

    #[test]
    fn blocked_start_goal_and_out_of_bounds() {
        let mut g = NavGrid::new(cfg(3, 3)).expect("g");
        g.set_blocked(GridCoord::new(0, 0)).expect("b");
        let err = g
            .find_path_cells(
                GridCoord::new(0, 0),
                GridCoord::new(2, 2),
                PathLimits::default(),
            )
            .unwrap_err();
        assert!(matches!(err, NavError::BlockedStartGoal(_)));
        let err = g
            .find_path_cells(
                GridCoord::new(2, 2),
                GridCoord::new(9, 9),
                PathLimits::default(),
            )
            .unwrap_err();
        assert!(matches!(err, NavError::OutOfBounds(_)));
    }

    #[test]
    fn unreachable_returns_error() {
        let mut g = NavGrid::new(cfg(3, 3)).expect("g");
        for y in 0..3 {
            g.set_blocked(GridCoord::new(1, y)).expect("b");
        }
        let err = g
            .find_path_cells(
                GridCoord::new(0, 1),
                GridCoord::new(2, 1),
                PathLimits::default(),
            )
            .unwrap_err();
        assert!(matches!(err, NavError::Unreachable));
    }

    #[test]
    fn nearest_walkable_tie_break_is_deterministic() {
        let mut g = NavGrid::new(cfg(5, 5)).expect("g");
        // block center
        g.set_blocked(GridCoord::new(2, 2)).expect("b");
        let p = g.grid_to_world_center(GridCoord::new(2, 2)).expect("p");
        let a = g.nearest_walkable(p, 2).expect("a");
        let b = g.nearest_walkable(p, 2).expect("b");
        assert_eq!(a, b);
        // ring radius 1: candidates include (1,1),(2,1),(3,1),(1,2),(3,2),(1,3),(2,3),(3,3)
        // deterministic tie-break is min (y,x) => (1,1)
        assert_eq!(a, GridCoord::new(1, 1));
    }

    #[test]
    fn line_of_sight_respects_walls() {
        let mut g = NavGrid::new(cfg(5, 5)).expect("g");
        g.set_blocked(GridCoord::new(2, 0)).expect("b");
        g.set_blocked(GridCoord::new(2, 1)).expect("b");
        g.set_blocked(GridCoord::new(2, 2)).expect("b");
        g.set_blocked(GridCoord::new(2, 3)).expect("b");
        assert!(!g
            .line_of_sight(GridCoord::new(0, 2), GridCoord::new(4, 2))
            .expect("los"));
        assert!(g
            .line_of_sight(GridCoord::new(0, 4), GridCoord::new(4, 4))
            .expect("los"));
    }

    #[test]
    fn smooth_path_reduces_waypoints_and_stays_valid() {
        let g = NavGrid::new(cfg(10, 3)).expect("g");
        let raw: Vec<GridCoord> = (0..10).map(|x| GridCoord::new(x, 1)).collect();
        let smoothed = g.smooth_path(&raw).expect("smooth");
        assert!(smoothed.len() <= raw.len());
        assert_eq!(smoothed.first().copied(), raw.first().copied());
        assert_eq!(smoothed.last().copied(), raw.last().copied());
        g.validate_path(&smoothed).expect("valid");
        // straight corridor should smooth to endpoints
        assert_eq!(smoothed.len(), 2);
    }

    #[test]
    fn limits_are_enforced() {
        let g = NavGrid::new(cfg(20, 20)).expect("g");
        let limits = PathLimits::new(1, 1, 100);
        let err = g
            .find_path_cells(GridCoord::new(0, 0), GridCoord::new(19, 19), limits)
            .unwrap_err();
        assert!(matches!(err, NavError::Limit(_)));
    }

    #[test]
    fn empty_and_single_cell_cases() {
        let err = NavGrid::new(cfg(0, 1)).unwrap_err();
        assert!(matches!(err, NavError::InvalidConfig(_)));
        let g = NavGrid::new(cfg(1, 1)).expect("g");
        let res = g
            .find_path_cells(
                GridCoord::new(0, 0),
                GridCoord::new(0, 0),
                PathLimits::default(),
            )
            .expect("path");
        assert_eq!(res.cells.len(), 1);
        assert_eq!(res.cost, 0.0);
    }

    #[test]
    fn large_grid_has_no_panic_and_finds_path() {
        let g = NavGrid::new(cfg(128, 128)).expect("g");
        let res = g
            .find_path_cells(
                GridCoord::new(0, 0),
                GridCoord::new(127, 127),
                PathLimits::new(200_000, 200_000, 100_000),
            )
            .expect("path");
        assert_eq!(res.cells.first().copied(), Some(GridCoord::new(0, 0)));
        assert_eq!(res.cells.last().copied(), Some(GridCoord::new(127, 127)));
        g.validate_path(&res.cells).expect("valid");
    }

    #[test]
    fn distance_field_basic() {
        let mut g = NavGrid::new(cfg(3, 1)).expect("g");
        g.set_blocked(GridCoord::new(1, 0)).expect("b");
        let d = g
            .distance_field(GridCoord::new(2, 0), PathLimits::default())
            .expect("d");
        assert_eq!(d[2], 0.0);
        assert!(d[1].is_infinite()); // blocked
        assert!(d[0].is_infinite()); // unreachable around blocked middle
    }

    #[test]
    fn validate_path_rejects_discontinuity_and_corner_cut() {
        let mut g = NavGrid::new(cfg(2, 2)).expect("g");
        g.set_blocked(GridCoord::new(1, 0)).expect("b");
        g.set_blocked(GridCoord::new(0, 1)).expect("b");
        let bad = vec![GridCoord::new(0, 0), GridCoord::new(1, 1)];
        let err = g.validate_path(&bad).unwrap_err();
        assert!(matches!(
            err,
            NavError::InvalidConfig(_) | NavError::BlockedStartGoal(_)
        ));

        let mut g2 = NavGrid::new(cfg(3, 1)).expect("g");
        g2.set_blocked(GridCoord::new(1, 0)).expect("b");
        let disc = vec![GridCoord::new(0, 0), GridCoord::new(2, 0)];
        let err = g2.validate_path(&disc).unwrap_err();
        assert!(matches!(err, NavError::InvalidConfig(_)));
    }

    #[test]
    fn path_cost_reports_non_adjacent() {
        let g = NavGrid::new(cfg(5, 5)).expect("g");
        let err = g
            .path_cost(&[GridCoord::new(0, 0), GridCoord::new(2, 0)])
            .unwrap_err();
        assert!(matches!(err, NavError::InvalidConfig(_)));
    }

    #[test]
    fn flow_field_basic_directions_and_distances() {
        let mut g = NavGrid::new(cfg(5, 5)).expect("g");
        // wall with a narrow passage at (2,2)
        for x in 0..5 {
            if x != 2 {
                g.set_blocked(GridCoord::new(x, 1)).expect("b");
            }
        }
        let goal = GridCoord::new(4, 0);
        let field = g
            .flow_field(goal, &FlowFieldOptions::default())
            .expect("field");
        assert_eq!(field.direction_at(goal), Some([0.0, 0.0]));
        assert_eq!(field.distance_at(goal), Some(0.0));
        // A cell left of goal should point right.
        let d = field.direction_at(GridCoord::new(3, 0)).expect("dir");
        assert!(d[0] > 0.9 && d[1].abs() < 0.1);
        // Cell below the wall must route around passage, not through blocked wall.
        let start = GridCoord::new(0, 2);
        let path = field.flow_path(start, Some(64)).expect("flow path");
        assert_eq!(path.first().copied(), Some(start));
        assert_eq!(path.last().copied(), Some(goal));
        // Must pass through the passage (2,1) or adjacent route around wall.
        assert!(path.iter().any(|c| c.y <= 1));
        assert!(path.iter().all(|c| g.is_walkable(*c).expect("walkable")));
        validate_flow_field(&field).expect("validate");
    }

    #[test]
    fn flow_field_no_corner_cutting() {
        let mut g = NavGrid::new(cfg(2, 2)).expect("g");
        g.set_blocked(GridCoord::new(1, 0)).expect("b");
        g.set_blocked(GridCoord::new(0, 1)).expect("b");
        let field = g
            .flow_field(GridCoord::new(1, 1), &FlowFieldOptions::default())
            .expect("field");
        // (0,0) cannot cut corner to (1,1).
        assert_eq!(field.direction_at(GridCoord::new(0, 0)), None);
        assert_eq!(field.distance_at(GridCoord::new(0, 0)), None);
        validate_flow_field(&field).expect("validate");
    }

    #[test]
    fn flow_field_multi_goal_and_unreachable() {
        let mut g = NavGrid::new(cfg(6, 3)).expect("g");
        // split into left and right regions by a wall
        for y in 0..3 {
            g.set_blocked(GridCoord::new(3, y)).expect("b");
        }
        let goals = [GridCoord::new(0, 0), GridCoord::new(5, 2)];
        let field = g
            .flow_field_to_any(&goals, &FlowFieldOptions::default())
            .expect("field");
        assert_eq!(field.distance_at(GridCoord::new(0, 0)), Some(0.0));
        assert_eq!(field.distance_at(GridCoord::new(5, 2)), Some(0.0));
        // left side reaches left goal
        let p_left = field.flow_path(GridCoord::new(2, 2), Some(32)).expect("p");
        assert_eq!(p_left.last().copied(), Some(GridCoord::new(0, 0)));
        // right side reaches right goal
        let p_right = field.flow_path(GridCoord::new(4, 0), Some(32)).expect("p");
        assert_eq!(p_right.last().copied(), Some(GridCoord::new(5, 2)));
        // blocked wall cell unreachable
        assert_eq!(field.direction_at(GridCoord::new(3, 1)), None);
        validate_flow_field(&field).expect("validate");
    }

    #[test]
    fn flow_field_errors_and_limits() {
        let mut g = NavGrid::new(cfg(3, 3)).expect("g");
        g.set_blocked(GridCoord::new(1, 1)).expect("b");
        let err = g
            .flow_field(GridCoord::new(1, 1), &FlowFieldOptions::default())
            .unwrap_err();
        assert!(matches!(err, NavError::BlockedStartGoal(_)));
        let err = g
            .flow_field(GridCoord::new(9, 9), &FlowFieldOptions::default())
            .unwrap_err();
        assert!(matches!(err, NavError::OutOfBounds(_)));
        let err = g
            .flow_field_to_any(&[], &FlowFieldOptions::default())
            .unwrap_err();
        assert!(matches!(err, NavError::InvalidConfig(_)));

        let opts = FlowFieldOptions {
            diagonal: true,
            max_expansions: Some(1),
            default_cost: None,
        };
        let err = g.flow_field(GridCoord::new(0, 0), &opts).unwrap_err();
        assert!(matches!(err, NavError::Limit(_)));
    }

    #[test]
    fn flow_field_deterministic_and_matches_astar_reasonably() {
        let mut g = NavGrid::new(cfg(10, 8)).expect("g");
        for y in 0..6 {
            g.set_blocked(GridCoord::new(5, y)).expect("b");
        }
        // opening at (5,6)/(5,7)
        let goal = GridCoord::new(9, 0);
        let opts = FlowFieldOptions::default();
        let f1 = g.flow_field(goal, &opts).expect("f1");
        let f2 = g.flow_field(goal, &opts).expect("f2");
        // Deterministic build: distances and directions bit-identical.
        assert_eq!(f1.distances.len(), f2.distances.len());
        for i in 0..f1.distances.len() {
            assert_eq!(f1.distances[i].to_bits(), f2.distances[i].to_bits());
            assert_eq!(f1.directions[i][0].to_bits(), f2.directions[i][0].to_bits());
            assert_eq!(f1.directions[i][1].to_bits(), f2.directions[i][1].to_bits());
            assert_eq!(f1.next[i], f2.next[i]);
        }
        let start = GridCoord::new(0, 0);
        let flow = f1.flow_path(start, Some(256)).expect("flow");
        let astar = g
            .find_path_cells(start, goal, PathLimits::new(10_000, 10_000, 10_000))
            .expect("astar");
        g.validate_path(&flow).expect("flow valid");
        g.validate_path(&astar.cells).expect("astar valid");
        // Both reach goal; flow path is a reasonable alternative (not wildly longer).
        assert_eq!(flow.last().copied(), Some(goal));
        let flow_cost = g.path_cost(&flow).expect("cost");
        let astar_cost = astar.cost;
        assert!(flow_cost <= astar_cost * 1.6 + 0.001);
        validate_flow_field(&f1).expect("validate");
    }

    #[test]
    fn flow_field_large_map_and_sample_direction() {
        let g = NavGrid::new(cfg(128, 128)).expect("g");
        let goal = GridCoord::new(127, 127);
        let field = g
            .flow_field(goal, &FlowFieldOptions::default())
            .expect("field");
        let start = GridCoord::new(0, 0);
        let dir = field.direction_at(start).expect("dir");
        assert!(dir[0] > 0.0 || dir[1] > 0.0);
        let wp = g.grid_to_world_center(start).expect("wp");
        let sampled = field.sample_direction(wp).expect("sample");
        assert_eq!(sampled, Some(dir));
        let path = field.flow_path(start, Some(40_000)).expect("path");
        assert_eq!(path.first().copied(), Some(start));
        assert_eq!(path.last().copied(), Some(goal));
        validate_flow_field(&field).expect("validate");
    }

    #[test]
    fn flow_field_small_and_validation_rejects_bad_cells() {
        let g = NavGrid::new(cfg(1, 1)).expect("g");
        let field = g
            .flow_field(GridCoord::new(0, 0), &FlowFieldOptions::default())
            .expect("field");
        assert_eq!(field.direction_at(GridCoord::new(0, 0)), Some([0.0, 0.0]));
        assert!(
            field
                .flow_path(GridCoord::new(0, 0), Some(1))
                .expect("p")
                .len()
                == 1
        );
        validate_flow_field(&field).expect("validate");

        let err = field
            .sample_direction(NavPoint::new(f32::NAN, 0.0))
            .unwrap_err();
        assert!(matches!(err, NavError::NonFinite(_)));
        let err = field
            .sample_direction(NavPoint::new(-1.0, -1.0))
            .unwrap_err();
        assert!(matches!(err, NavError::OutOfBounds(_)));

        let bad = FlowField {
            width: 1,
            height: 1,
            origin: NavPoint::new(0.0, 0.0),
            cell_size: 1.0,
            diagonal: true,
            goal_mask: vec![false],
            blocked_mask: vec![false],
            distances: vec![1.0],
            next: vec![u32::MAX],
            directions: vec![[0.0, 0.0]],
            stats: FlowFieldStats {
                reachable_cells: 1,
                goal_cells: 0,
                expanded_nodes: 0,
            },
        };
        let err = validate_flow_field(&bad).unwrap_err();
        assert!(matches!(err, NavError::InvalidConfig(_)));
    }

    #[test]
    fn separate_agents_basic_deterministic_and_limits() {
        let agents = vec![
            CrowdAgent::new(NavPoint::new(0.0, 0.0), 1.0),
            CrowdAgent::new(NavPoint::new(0.5, 0.0), 1.0),
            CrowdAgent::new(NavPoint::new(10.0, 10.0), 1.0),
        ];
        let a = separate_agents(&agents, SeparationOptions::default()).expect("sep");
        let b = separate_agents(&agents, SeparationOptions::default()).expect("sep");
        assert_eq!(a, b);
        assert!(a[0][0] < 0.0); // pushed left away from agent 1
        assert!(a[1][0] > 0.0); // pushed right
        assert_eq!(a[2], [0.0, 0.0]);

        let err = separate_agents(
            &agents,
            SeparationOptions {
                max_agents: 2,
                max_neighbors: 8,
            },
        )
        .unwrap_err();
        assert!(matches!(err, NavError::Limit(_)));

        let bad = vec![CrowdAgent::new(NavPoint::new(f32::NAN, 0.0), 1.0)];
        let err = separate_agents(&bad, SeparationOptions::default()).unwrap_err();
        assert!(matches!(err, NavError::NonFinite(_)));
    }

    fn navgrid_test_temp_path(name: &str) -> std::path::PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        std::env::temp_dir().join(format!(
            "threetone-navgrid-{name}-{}-{nonce}.ogon",
            std::process::id()
        ))
    }

    fn sample_navgrid_for_ogon() -> NavGrid {
        let mut g = NavGrid::new(NavGridConfig {
            origin: NavPoint::new(-2.0, 3.5),
            cell_size: 0.5,
            width: 5,
            height: 4,
        })
        .expect("grid");
        g.set_blocked(GridCoord::new(1, 0)).expect("b");
        g.set_blocked(GridCoord::new(1, 1)).expect("b");
        g.set_blocked(GridCoord::new(3, 2)).expect("b");
        g.set_walkable(GridCoord::new(2, 2)).expect("w");
        g
    }

    #[test]
    fn ogon_round_trip_preserves_grid_and_behavior() {
        let g = sample_navgrid_for_ogon();
        let text = g.to_ogon_string().expect("serialize");
        let restored = NavGrid::from_ogon_string(&text).expect("parse");
        assert_eq!(restored.config(), g.config());
        for y in 0..g.height() {
            for x in 0..g.width() {
                let c = GridCoord::new(x, y);
                assert_eq!(
                    restored.cell(c).expect("cell"),
                    g.cell(c).expect("cell"),
                    "cell {x},{y}"
                );
            }
        }

        let start = GridCoord::new(0, 0);
        let goal = GridCoord::new(4, 3);
        let limits = PathLimits::default();
        let p1 = g.find_path_cells(start, goal, limits).expect("path");
        let p2 = restored
            .find_path_cells(start, goal, limits)
            .expect("path restored");
        assert_eq!(p1.cells, p2.cells);
        assert_eq!(p1.cost.to_bits(), p2.cost.to_bits());

        let f1 = g
            .flow_field(goal, &FlowFieldOptions::default())
            .expect("flow");
        let f2 = restored
            .flow_field(goal, &FlowFieldOptions::default())
            .expect("flow restored");
        assert_eq!(f1.stats(), f2.stats());
        for y in 0..g.height() {
            for x in 0..g.width() {
                let c = GridCoord::new(x, y);
                assert_eq!(f1.direction_at(c), f2.direction_at(c), "dir {x},{y}");
                let d1 = f1.distance_at(c).map(f32::to_bits);
                let d2 = f2.distance_at(c).map(f32::to_bits);
                assert_eq!(d1, d2, "dist {x},{y}");
            }
        }
    }

    #[test]
    fn ogon_round_trip_empty_single_and_large() {
        let g1 = NavGrid::new(cfg(1, 1)).expect("1x1");
        let t1 = g1.to_ogon_string().expect("t1");
        let r1 = NavGrid::from_ogon_string(&t1).expect("r1");
        assert_eq!(r1.config(), g1.config());
        assert_eq!(r1.cell(GridCoord::new(0, 0)).expect("c"), Cell::Walkable);

        let mut g2 = NavGrid::new_blocked(cfg(3, 2)).expect("3x2");
        g2.set_walkable(GridCoord::new(2, 1)).expect("w");
        let t2 = g2.to_ogon_string().expect("t2");
        let r2 = NavGrid::from_ogon_string(&t2).expect("r2");
        assert_eq!(r2.cell(GridCoord::new(0, 0)).expect("c"), Cell::Blocked);
        assert_eq!(r2.cell(GridCoord::new(2, 1)).expect("c"), Cell::Walkable);

        let g3 = NavGrid::new(cfg(128, 128)).expect("128");
        let t3 = g3.to_ogon_string().expect("t3");
        let r3 = NavGrid::from_ogon_string(&t3).expect("r3");
        assert_eq!(r3.width(), 128);
        assert_eq!(r3.height(), 128);
        assert_eq!(
            r3.cell(GridCoord::new(127, 127)).expect("c"),
            Cell::Walkable
        );
    }

    #[test]
    fn ogon_is_deterministic() {
        let g = sample_navgrid_for_ogon();
        let a = g.to_ogon_string().expect("a");
        let b = g.to_ogon_string().expect("b");
        assert_eq!(a, b);
    }

    #[test]
    fn ogon_rejects_invalid_inputs() {
        let base = sample_navgrid_for_ogon().to_ogon_string().expect("base");
        assert!(matches!(
            NavGrid::from_ogon_string(""),
            Err(NavGridOgonError::InvalidShape(_))
        ));
        assert!(matches!(
            NavGrid::from_ogon_string("{\"json\":true}"),
            Err(NavGridOgonError::InvalidShape(_))
        ));
        assert!(matches!(
            NavGrid::from_ogon_string("[1,2]"),
            Err(NavGridOgonError::InvalidShape(_))
        ));

        // broken metadata format
        let bad = base.replace("3tone.ai.navgrid", "3tone.other");
        assert!(matches!(
            NavGrid::from_ogon_string(&bad),
            Err(NavGridOgonError::InvalidMetadata(_))
        ));
        // bad schema
        let bad = base.replace("#!schema \"1\"", "#!schema \"2\"");
        assert_ne!(bad, base, "schema replacement must mutate the OGON text");
        assert!(matches!(
            NavGrid::from_ogon_string(&bad),
            Err(NavGridOgonError::InvalidMetadata(_))
        ));

        // unknown field
        let bad = base.replace("width=5", "width=5 nope=1");
        assert!(matches!(
            NavGrid::from_ogon_string(&bad),
            Err(NavGridOgonError::InvalidField(_) | NavGridOgonError::Ogon(_))
        ));

        // missing field (remove origin_y)
        let bad = base.replace(", origin_y=3.5", "");
        assert_ne!(bad, base, "origin_y removal must mutate OGON");
        assert!(matches!(
            NavGrid::from_ogon_string(&bad),
            Err(NavGridOgonError::InvalidField(_))
        ));

        // bad type
        let bad = base.replace("width=5", "width=\"5\"");
        assert!(matches!(
            NavGrid::from_ogon_string(&bad),
            Err(NavGridOgonError::InvalidField(_))
        ));

        // NaN/Inf
        let bad = base.replace("cell_size=0.5", "cell_size=NaN");
        assert!(matches!(
            NavGrid::from_ogon_string(&bad),
            Err(NavGridOgonError::InvalidField(_) | NavGridOgonError::Ogon(_))
        ));
        let bad = base.replace("origin_x=-2.0", "origin_x=Infinity");
        assert!(matches!(
            NavGrid::from_ogon_string(&bad),
            Err(NavGridOgonError::InvalidField(_) | NavGridOgonError::Ogon(_))
        ));

        // negative/overflow width
        let bad = base.replace("width=5", "width=-1");
        assert!(matches!(
            NavGrid::from_ogon_string(&bad),
            Err(NavGridOgonError::InvalidField(_))
        ));
        let bad = base.replace("width=5", "width=5000000000");
        assert!(matches!(
            NavGrid::from_ogon_string(&bad),
            Err(NavGridOgonError::InvalidField(_))
        ));

        // wrong cells length
        let bad = base.replace("cells=\".#....#......#......\"", "cells=\".#..\"");
        assert_ne!(bad, base, "cells-length replacement must mutate OGON");
        assert!(matches!(
            NavGrid::from_ogon_string(&bad),
            Err(NavGridOgonError::InvalidGrid(_))
        ));

        // unknown symbol
        let bad = base.replace(
            "cells=\".#....#......#......\"",
            "cells=\"?#....#......#......\"",
        );
        assert_ne!(bad, base, "unknown-symbol replacement must mutate OGON");
        assert!(matches!(
            NavGrid::from_ogon_string(&bad),
            Err(NavGridOgonError::InvalidGrid(_))
        ));

        // duplicate node
        let dup = format!("{base}\n@NavGrid navgrid2 (width=1 height=1 cell_size=1.0 origin_x=0.0 origin_y=0.0 cells=\".\")");
        assert!(matches!(
            NavGrid::from_ogon_string(&dup),
            Err(NavGridOgonError::InvalidShape(_)
                | NavGridOgonError::Ogon(_)
                | NavGridOgonError::Limit(_))
        ));

        // oversized input
        let huge = "x".repeat(MAX_NAVGRID_OGON_BYTES + 1);
        assert!(matches!(
            NavGrid::from_ogon_string(&huge),
            Err(NavGridOgonError::Limit(_))
        ));
    }

    #[test]
    fn ogon_save_load_round_trip_and_errors() {
        use std::io::Write as _;
        let g = sample_navgrid_for_ogon();
        let path = navgrid_test_temp_path("roundtrip");
        let _ = std::fs::remove_file(&path);
        g.save_to_file(&path).expect("save");
        let loaded = NavGrid::load_from_file(&path).expect("load");
        assert_eq!(loaded.config(), g.config());
        assert_eq!(
            loaded.to_ogon_string().expect("t"),
            g.to_ogon_string().expect("t2")
        );
        let _ = std::fs::remove_file(&path);

        // missing file
        let missing = navgrid_test_temp_path("missing");
        let _ = std::fs::remove_file(&missing);
        let err = NavGrid::load_from_file(&missing).unwrap_err();
        assert!(matches!(err, NavGridOgonError::Io(_)));

        // invalid UTF-8
        let bad = navgrid_test_temp_path("badutf8");
        std::fs::write(&bad, [0xff_u8, 0xfe, 0xfd]).expect("write");
        let err = NavGrid::load_from_file(&bad).unwrap_err();
        assert!(matches!(err, NavGridOgonError::Io(_)));
        let _ = std::fs::remove_file(&bad);

        // broken/JSON/oversized
        let bad = navgrid_test_temp_path("broken");
        std::fs::write(&bad, "{not ogon}").expect("write");
        let err = NavGrid::load_from_file(&bad).unwrap_err();
        assert!(matches!(
            err,
            NavGridOgonError::InvalidShape(_) | NavGridOgonError::Ogon(_)
        ));
        let _ = std::fs::remove_file(&bad);

        let bad = navgrid_test_temp_path("json");
        std::fs::write(&bad, "[1,2,3]").expect("write");
        let err = NavGrid::load_from_file(&bad).unwrap_err();
        assert!(matches!(err, NavGridOgonError::InvalidShape(_)));
        let _ = std::fs::remove_file(&bad);

        let big = navgrid_test_temp_path("oversized");
        let mut f = std::fs::File::create(&big).expect("create");
        let chunk = vec![b'a'; 1024];
        let mut written: usize = 0;
        while written <= MAX_NAVGRID_OGON_BYTES {
            f.write_all(&chunk).expect("write chunk");
            written += chunk.len();
        }
        drop(f);
        let err = NavGrid::load_from_file(&big).unwrap_err();
        assert!(matches!(err, NavGridOgonError::Limit(_)));
        let _ = std::fs::remove_file(&big);

        // save to directory target fails (no temp left behind; we can't easily assert temp absence but we check error)
        let dir = std::env::temp_dir();
        let err = g.save_to_file(&dir).unwrap_err();
        assert!(matches!(err, NavGridOgonError::Io(_)));
    }
}
