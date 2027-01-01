use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::error::Error;
use std::fmt;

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
}
