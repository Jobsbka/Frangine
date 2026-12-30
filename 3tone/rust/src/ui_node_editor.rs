//! Headless model and view for the node-graph editor.
//!
//! The module owns a deterministic graph document (nodes with typed input/output
//! ports and directed links) plus the editor view state: pan/zoom camera, spatial
//! hit-testing, selection, node drag, marquee selection, link-drag preview, and a
//! minimap projection. It performs no rendering, windowing, or platform calls.
//!
//! # Coordinate contract
//!
//! - **World space** is `y`-down logical units. A node's `position` is the top-left
//!   corner of its rectangle and its `size` is strictly positive on both axes, so
//!   the world rectangle of a node is `[pos.x, pos.x + size.x] x [pos.y,
//!   pos.y + size.y]`.
//! - **Screen space** is `y`-down logical pixels. The camera maps world to screen
//!   through [`GaUiTransform`] built as `translation = pan`, `rotation = 0`,
//!   `scale = [zoom, zoom]`:
//!   `screen = pan + zoom * world`, `world = (screen - pan) / zoom`. `pan` is a
//!   screen-space translation, so [`EditorCamera::pan_by`] adds its delta directly
//!   to `pan`. Zoom is validated into `MIN_ZOOM..=MAX_ZOOM` (`0.1..=8.0`);
//!   [`EditorCamera::set_zoom`] rejects out-of-range values and
//!   [`EditorCamera::zoom_by`] clamps the resulting zoom into that range.
//!
//! # Node and port conventions
//!
//! - Node ids and link ids are deterministic per-editor counters starting at `1`
//!   and never reused after removal. Collection iteration order (nodes and links)
//!   is ascending id order, which equals addition order.
//! - `topmost` means the node added last, i.e. the highest id; hit-testing scans
//!   nodes in reverse id order.
//! - Ports are laid out in world space along the node height. For a port list of
//!   `n` entries, index `i` (zero-based) sits at
//!   `y = pos.y + size.y * (i + 1) / (n + 1)`. Inputs sit on the left edge
//!   (`x = pos.x`), outputs on the right edge (`x = pos.x + size.x`). The formula is
//!   evaluated in `f64` and rounded back to `f32`.
//! - `MAX_PORTS_PER_NODE` bounds `inputs.len() + outputs.len()`. Port names and
//!   data types must be non-empty; all strings are capped at `MAX_STRING_LEN`
//!   UTF-8 bytes.
//!
//! # Link contract
//!
//! A link is always directed `Output -> Input`. `connect` validates direction,
//! node and port existence, no self-connection, duplicate `(from, to)` port pair,
//! exact string equality of port data types, and acyclicity (a cycle exists when
//! the destination node can already reach the source node). All checks run before
//! any state mutation; errors never leave partial changes. Multiple links may
//! target the same input port as long as their source ports differ.
//!
//! Links are drawn and hit-tested in screen space as a cubic Bezier curve from
//! the output port screen position `p0` to the input port screen position `p3`:
//! `offset = max(LINK_CURVE_MIN_OFFSET, |p3.x - p0.x| * 0.5)`,
//! `c1 = (p0.x + offset, p0.y)`, `c2 = (p3.x - offset, p3.y)`. Distance from a
//! screen point to the curve is the minimum distance to the piecewise-linear
//! approximation with `LINK_CURVE_SEGMENTS` equal parameter steps. A link is hit
//! when that distance is `<= tolerance_screen` (inclusive). Among all hits the
//! nearest link wins; exact distance ties resolve to the smallest [`LinkId`].
//!
//! # Hit-testing and interaction policies
//!
//! - All hit-tests are allocation-free and deterministic. Non-finite points,
//!   non-finite tolerances, negative tolerances, or negative hit radii return
//!   `None`; invalid geometry is skipped.
//! - `hit_node` uses an inclusive boundary test on the screen-space node rect.
//! - `hit_port` scans nodes topmost-first; within the first node that has a port
//!   within `radius_screen` (inclusive), it returns the nearest port. Ports are
//!   scanned outputs in reverse index order then inputs in reverse index order,
//!   and an exact distance tie keeps the first scanned port.
//! - Selection stores nodes and links in `BTreeSet`s. `select_only_node` and
//!   `select_only_link` replace the whole selection; `clear_selection` empties
//!   both. Removing a node removes it from selection and removes all incident
//!   links (and their ids from the link selection); `remove_node` on an unknown
//!   node returns `UnknownNode` (it is not idempotent).
//! - Node drag captures the world-space offset between pointer and node position
//!   at `begin_node_drag`; `update_node_drag` sets `position = pointer - offset`.
//!   Begin/update/end outside an active drag return `NoActiveDrag`; non-finite or
//!   overflowing inputs return an error without mutating the node.
//! - Marquee endpoints are stored in screen space. `marquee_rect` returns the
//!   normalized screen-space rectangle for drawing. Selection uses the
//!   world-space rectangle obtained by mapping the screen rect corners through
//!   the camera and selects nodes whose world rect intersects it **inclusively**
//!   (shared edges count). A degenerate marquee with zero width or height selects
//!   nothing. Selection is recomputed on every update; the camera is sampled on
//!   each update. `end_marquee` returns the selected node ids sorted ascending
//!   and clears the marquee state while keeping the selection.
//! - Link drag may start only from an existing output port. `end_link_drag`
//!   always clears the drag state; `None` cancels with `Ok(None)`, while an
//!   invalid target clears the drag and returns the corresponding error without
//!   creating a link. A successful target creates the link via `connect`.
//! - `minimap` maps the world bounding box of all nodes into `mapping` with
//!   uniform scale (aspect preserved), centered, using a padding of
//!   `MINIMAP_PADDING_FRACTION` (2%) of the smaller mapping extent on every side.
//!   Node rects are clamped to `mapping` and returned in ascending node id order.
//!   The result is independent of the camera. An empty editor returns an empty
//!   vector; the mapping rectangle is still validated first.
//! - `hit_link` geometry is evaluated in `f64` for deterministic ties and stable
//!   rounding. No operation uses `RandomState`, time, or global state.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::ui_core::{ClipRect, Color, Rect, UiDrawList, UiError, UiShader, UiVertex, Vec2};
use crate::ui_ga::{GaUiPoint, GaUiTransform, UiGaError};

// ---------------------------------------------------------------------------
// Limits and constants
// ---------------------------------------------------------------------------

/// Maximum number of nodes in one editor.
pub const MAX_NODES: usize = 1024;

/// Maximum number of links in one editor.
pub const MAX_LINKS: usize = 4096;

/// Maximum combined number of inputs and outputs on one node.
pub const MAX_PORTS_PER_NODE: usize = 64;

/// Maximum length of titles, port names, and data types in UTF-8 bytes.
pub const MAX_STRING_LEN: usize = 256;

/// Minimum camera zoom.
pub const MIN_ZOOM: f32 = 0.1;

/// Maximum camera zoom.
pub const MAX_ZOOM: f32 = 8.0;

/// Suggested on-screen hit radius for ports, in logical pixels.
pub const DEFAULT_PORT_HIT_RADIUS: f32 = 8.0;

/// Minimum horizontal control offset of a link Bezier curve in screen pixels.
pub const LINK_CURVE_MIN_OFFSET: f32 = 40.0;

/// Number of linear segments used to approximate a link Bezier curve.
pub const LINK_CURVE_SEGMENTS: usize = 32;

/// Minimap padding as a fraction of the smaller mapping extent on each side.
pub const MINIMAP_PADDING_FRACTION: f32 = 0.02;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Typed errors produced by node-editor operations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EditorError {
    /// A node id does not exist in the editor.
    UnknownNode(EditorNodeId),
    /// A link id does not exist in the editor.
    UnknownLink(LinkId),
    /// A port reference does not exist on its node.
    UnknownPort(PortRef),
    /// A port was supplied with the wrong direction for the operation.
    WrongDirection {
        /// The offending port reference.
        port: PortRef,
        /// The direction required by the operation.
        expected: PortDirection,
    },
    /// The output and input port data types differ.
    TypeMismatch {
        /// Output port data type.
        from: String,
        /// Input port data type.
        to: String,
    },
    /// A link with the same source and destination port already exists.
    DuplicateLink {
        /// Source output port.
        from: PortRef,
        /// Destination input port.
        to: PortRef,
    },
    /// A node cannot be connected to itself.
    SelfConnection(EditorNodeId),
    /// The requested link would introduce a directed cycle.
    CycleDetected,
    /// Adding a node would exceed [`MAX_NODES`].
    TooManyNodes {
        /// Requested total node count.
        count: usize,
        /// Configured maximum.
        limit: usize,
    },
    /// Adding a link would exceed [`MAX_LINKS`].
    TooManyLinks {
        /// Requested total link count.
        count: usize,
        /// Configured maximum.
        limit: usize,
    },
    /// A node has too many ports.
    TooManyPorts {
        /// Requested combined port count.
        count: usize,
        /// Configured maximum.
        limit: usize,
    },
    /// A size or radius is non-positive or negative where a positive value is
    /// required.
    InvalidSize,
    /// An input or intermediate value is `NaN` or infinite.
    NonFinite,
    /// A zoom value is outside [`MIN_ZOOM`]`..=`[`MAX_ZOOM`] or invalid.
    InvalidZoom,
    /// An interaction update/end was requested without an active drag.
    NoActiveDrag,
    /// Checked arithmetic or an `f32` conversion overflowed.
    NumericOverflow,
    /// A required string field is empty.
    EmptyString {
        /// Field identifier for diagnostics.
        field: &'static str,
    },
    /// A string field exceeds [`MAX_STRING_LEN`] UTF-8 bytes.
    StringTooLong {
        /// Field identifier for diagnostics.
        field: &'static str,
        /// Actual length in bytes.
        len: usize,
        /// Configured maximum.
        limit: usize,
    },
    /// A fallible container reservation failed.
    AllocationFailed,
    /// Underlying UI GA geometry error.
    Ga(UiGaError),
}

impl fmt::Display for EditorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownNode(id) => write!(f, "unknown editor node {id}"),
            Self::UnknownLink(id) => write!(f, "unknown editor link {id}"),
            Self::UnknownPort(port) => write!(f, "unknown port {port}"),
            Self::WrongDirection { port, expected } => {
                write!(f, "port {port} has wrong direction; expected {expected}")
            }
            Self::TypeMismatch { from, to } => {
                write!(f, "port type mismatch: {from} cannot connect to {to}")
            }
            Self::DuplicateLink { from, to } => {
                write!(f, "link from {from} to {to} already exists")
            }
            Self::SelfConnection(id) => write!(f, "node {id} cannot connect to itself"),
            Self::CycleDetected => f.write_str("link would create a cycle"),
            Self::TooManyNodes { count, limit } => {
                write!(f, "node count {count} exceeds maximum {limit}")
            }
            Self::TooManyLinks { count, limit } => {
                write!(f, "link count {count} exceeds maximum {limit}")
            }
            Self::TooManyPorts { count, limit } => {
                write!(f, "port count {count} exceeds maximum {limit}")
            }
            Self::InvalidSize => f.write_str("invalid size: expected positive dimensions"),
            Self::NonFinite => f.write_str("node editor value must be finite"),
            Self::InvalidZoom => {
                write!(
                    f,
                    "invalid camera zoom: expected value in {MIN_ZOOM}..={MAX_ZOOM}"
                )
            }
            Self::NoActiveDrag => f.write_str("no active node editor drag interaction"),
            Self::NumericOverflow => f.write_str("numeric overflow in node editor geometry"),
            Self::EmptyString { field } => write!(f, "{field} must not be empty"),
            Self::StringTooLong { field, len, limit } => {
                write!(f, "{field} length {len} exceeds maximum {limit}")
            }
            Self::AllocationFailed => f.write_str("memory allocation failed in node editor"),
            Self::Ga(error) => write!(f, "UI GA geometry error: {error}"),
        }
    }
}

impl std::error::Error for EditorError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Ga(error) => Some(error),
            _ => None,
        }
    }
}

impl From<UiGaError> for EditorError {
    fn from(error: UiGaError) -> Self {
        match error {
            UiGaError::NonFinite => Self::NonFinite,
            UiGaError::InvalidSize => Self::InvalidSize,
            UiGaError::InvalidScale => Self::InvalidZoom,
            UiGaError::NumericOverflow => Self::NumericOverflow,
            other @ (UiGaError::InvalidTransform | UiGaError::Ga(_)) => Self::Ga(other),
        }
    }
}

// ---------------------------------------------------------------------------
// Identifiers and value types
// ---------------------------------------------------------------------------

/// Stable identifier of an editor node within one editor instance.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct EditorNodeId(u64);

impl EditorNodeId {
    /// Wrap a raw node id.
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Return the raw node id.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for EditorNodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Stable identifier of an editor link within one editor instance.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct LinkId(u64);

impl LinkId {
    /// Wrap a raw link id.
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Return the raw link id.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for LinkId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Direction of a port on a node.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum PortDirection {
    /// An input port, placed on the left edge of the node.
    Input,
    /// An output port, placed on the right edge of the node.
    Output,
}

impl fmt::Display for PortDirection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input => f.write_str("input"),
            Self::Output => f.write_str("output"),
        }
    }
}

/// Reference to a concrete port on a node.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PortRef {
    /// Owning node.
    pub node: EditorNodeId,
    /// Zero-based port index in the node's input or output list.
    pub port: u32,
    /// Port direction.
    pub direction: PortDirection,
}

impl fmt::Display for PortRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} port {} on node {}",
            self.direction, self.port, self.node
        )
    }
}

/// Declarative specification of one port.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PortSpec {
    /// Non-empty port name, at most [`MAX_STRING_LEN`] UTF-8 bytes.
    pub name: String,
    /// Non-empty data type string, at most [`MAX_STRING_LEN`] UTF-8 bytes.
    pub data_type: String,
}

impl PortSpec {
    /// Create a port specification.
    #[must_use]
    pub fn new(name: impl Into<String>, data_type: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            data_type: data_type.into(),
        }
    }
}

/// Declarative specification used to create an [`EditorNode`].
#[derive(Clone, Debug, PartialEq)]
pub struct NodeSpec {
    /// Node title, at most [`MAX_STRING_LEN`] UTF-8 bytes (may be empty).
    pub title: String,
    /// World-space top-left corner; both components must be finite.
    pub position: [f32; 2],
    /// World-space size; both components must be finite and strictly positive.
    pub size: [f32; 2],
    /// Input ports in display order.
    pub inputs: Vec<PortSpec>,
    /// Output ports in display order.
    pub outputs: Vec<PortSpec>,
}

impl NodeSpec {
    /// Create a node specification.
    #[must_use]
    pub fn new(
        title: impl Into<String>,
        position: [f32; 2],
        size: [f32; 2],
        inputs: Vec<PortSpec>,
        outputs: Vec<PortSpec>,
    ) -> Self {
        Self {
            title: title.into(),
            position,
            size,
            inputs,
            outputs,
        }
    }
}

/// Validated node stored in a [`NodeEditor`].
#[derive(Clone, Debug, PartialEq)]
pub struct EditorNode {
    id: EditorNodeId,
    title: String,
    position: [f32; 2],
    size: [f32; 2],
    inputs: Vec<PortSpec>,
    outputs: Vec<PortSpec>,
}

impl EditorNode {
    /// Node identifier.
    #[must_use]
    pub const fn id(&self) -> EditorNodeId {
        self.id
    }

    /// Node title.
    #[must_use]
    pub fn title(&self) -> &str {
        &self.title
    }

    /// World-space top-left corner.
    #[must_use]
    pub const fn position(&self) -> [f32; 2] {
        self.position
    }

    /// World-space size.
    #[must_use]
    pub const fn size(&self) -> [f32; 2] {
        self.size
    }

    /// Input port specifications in display order.
    #[must_use]
    pub fn inputs(&self) -> &[PortSpec] {
        &self.inputs
    }

    /// Output port specifications in display order.
    #[must_use]
    pub fn outputs(&self) -> &[PortSpec] {
        &self.outputs
    }

    /// World-space axis-aligned bounding rectangle.
    #[must_use]
    pub fn rect(&self) -> Rect {
        Rect {
            min: Vec2::new(self.position[0], self.position[1]),
            max: Vec2::new(
                self.position[0] + self.size[0],
                self.position[1] + self.size[1],
            ),
        }
    }
}

/// Directed connection from an output port to an input port.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EditorLink {
    id: LinkId,
    from: PortRef,
    to: PortRef,
}

impl EditorLink {
    /// Link identifier.
    #[must_use]
    pub const fn id(&self) -> LinkId {
        self.id
    }

    /// Source output port.
    #[must_use]
    pub const fn from(&self) -> PortRef {
        self.from
    }

    /// Destination input port.
    #[must_use]
    pub const fn to(&self) -> PortRef {
        self.to
    }
}

/// Projection of one node into minimap mapping coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MinimapNode {
    /// Editor node represented by `rect`.
    pub node: EditorNodeId,
    /// Screen-space rectangle inside the mapping rectangle.
    pub rect: Rect,
}

// ---------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------

/// Pan/zoom camera for the node canvas.
///
/// `screen = pan + zoom * world` using a [`GaUiTransform`] with zero rotation and
/// uniform scale `[zoom, zoom]`. `pan` is a screen-space translation in logical
/// pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EditorCamera {
    pan: [f32; 2],
    zoom: f32,
}

impl EditorCamera {
    /// Create a camera, requiring finite pan and zoom in
    /// [`MIN_ZOOM`]`..=`[`MAX_ZOOM`].
    pub fn new(pan: [f32; 2], zoom: f32) -> Result<Self, EditorError> {
        ensure_finite_point(pan)?;
        if !zoom.is_finite() {
            return Err(EditorError::NonFinite);
        }
        if !(MIN_ZOOM..=MAX_ZOOM).contains(&zoom) {
            return Err(EditorError::InvalidZoom);
        }
        Ok(Self { pan, zoom })
    }

    /// Screen-space pan translation.
    #[must_use]
    pub const fn pan(&self) -> [f32; 2] {
        self.pan
    }

    /// Uniform zoom factor in [`MIN_ZOOM`]`..=`[`MAX_ZOOM`].
    #[must_use]
    pub const fn zoom(&self) -> f32 {
        self.zoom
    }

    /// Replace the pan translation; non-finite values are rejected without
    /// mutation.
    pub fn set_pan(&mut self, pan: [f32; 2]) -> Result<(), EditorError> {
        ensure_finite_point(pan)?;
        self.pan = pan;
        Ok(())
    }

    /// Replace the zoom; non-finite values return `NonFinite`, values outside
    /// [`MIN_ZOOM`]`..=`[`MAX_ZOOM`] return `InvalidZoom`, both without mutation.
    pub fn set_zoom(&mut self, zoom: f32) -> Result<(), EditorError> {
        if !zoom.is_finite() {
            return Err(EditorError::NonFinite);
        }
        if !(MIN_ZOOM..=MAX_ZOOM).contains(&zoom) {
            return Err(EditorError::InvalidZoom);
        }
        self.zoom = zoom;
        Ok(())
    }

    /// Multiply zoom by `factor` and clamp the result into
    /// [`MIN_ZOOM`]`..=`[`MAX_ZOOM`].
    ///
    /// A non-finite factor returns `NonFinite`; a finite factor `<= 0` returns
    /// `InvalidZoom`. Returns the resulting zoom.
    pub fn zoom_by(&mut self, factor: f32) -> Result<f32, EditorError> {
        if !factor.is_finite() {
            return Err(EditorError::NonFinite);
        }
        if factor <= 0.0 {
            return Err(EditorError::InvalidZoom);
        }
        let product = f64::from(self.zoom) * f64::from(factor);
        let clamped = if product <= f64::from(MIN_ZOOM) {
            MIN_ZOOM
        } else if product >= f64::from(MAX_ZOOM) {
            MAX_ZOOM
        } else {
            product as f32
        };
        self.zoom = clamped;
        Ok(clamped)
    }

    /// Translate the camera by a screen-space delta.
    ///
    /// The delta is added directly to `pan`; non-finite deltas return `NonFinite`
    /// and results outside the finite `f32` range return `NumericOverflow`
    /// without mutation.
    pub fn pan_by(&mut self, delta_screen: [f32; 2]) -> Result<(), EditorError> {
        ensure_finite_point(delta_screen)?;
        let x = checked_f32(f64::from(self.pan[0]) + f64::from(delta_screen[0]))?;
        let y = checked_f32(f64::from(self.pan[1]) + f64::from(delta_screen[1]))?;
        self.pan = [x, y];
        Ok(())
    }

    /// Build the [`GaUiTransform`] representing this camera.
    ///
    /// The transform has `translation = pan`, `rotation = 0`, and
    /// `scale = [zoom, zoom]`.
    pub fn transform(&self) -> Result<GaUiTransform, EditorError> {
        Ok(GaUiTransform::new(self.pan, 0.0, [self.zoom, self.zoom])?)
    }

    /// Map a finite world point to screen coordinates through `GaUiTransform`.
    pub fn world_to_screen(&self, world_point: [f32; 2]) -> Result<[f32; 2], EditorError> {
        ensure_finite_point(world_point)?;
        let transform = self.transform()?;
        let mapped = transform.apply_point(GaUiPoint {
            x: world_point[0],
            y: world_point[1],
        })?;
        Ok([mapped.x, mapped.y])
    }

    /// Map a finite screen point to world coordinates through
    /// [`GaUiTransform::inverse_apply_point`].
    pub fn screen_to_world(&self, screen_point: [f32; 2]) -> Result<[f32; 2], EditorError> {
        ensure_finite_point(screen_point)?;
        let transform = self.transform()?;
        let mapped = transform.inverse_apply_point(GaUiPoint {
            x: screen_point[0],
            y: screen_point[1],
        })?;
        Ok([mapped.x, mapped.y])
    }
}

impl Default for EditorCamera {
    fn default() -> Self {
        Self {
            pan: [0.0, 0.0],
            zoom: 1.0,
        }
    }
}

// ---------------------------------------------------------------------------
// Internal interaction state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
struct NodeDragState {
    node: EditorNodeId,
    offset: [f32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct MarqueeState {
    start_screen: [f32; 2],
    current_screen: [f32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct LinkDragState {
    from: PortRef,
    pointer_world: [f32; 2],
}

// ---------------------------------------------------------------------------
// Validation and numeric helpers
// ---------------------------------------------------------------------------

fn ensure_finite_point(point: [f32; 2]) -> Result<(), EditorError> {
    if point[0].is_finite() && point[1].is_finite() {
        Ok(())
    } else {
        Err(EditorError::NonFinite)
    }
}

fn checked_f32(value: f64) -> Result<f32, EditorError> {
    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
        return Err(EditorError::NumericOverflow);
    }
    Ok(value as f32)
}

fn checked_sum_f32(left: f32, right: f32) -> Result<f32, EditorError> {
    checked_f32(f64::from(left) + f64::from(right))
}

fn validate_string(
    value: &str,
    field: &'static str,
    require_non_empty: bool,
) -> Result<(), EditorError> {
    if require_non_empty && value.is_empty() {
        return Err(EditorError::EmptyString { field });
    }
    let len = value.len();
    if len > MAX_STRING_LEN {
        return Err(EditorError::StringTooLong {
            field,
            len,
            limit: MAX_STRING_LEN,
        });
    }
    Ok(())
}

fn validate_port_spec(
    port: &PortSpec,
    name_field: &'static str,
    type_field: &'static str,
) -> Result<(), EditorError> {
    validate_string(&port.name, name_field, true)?;
    validate_string(&port.data_type, type_field, true)
}

fn validate_node_spec(spec: &NodeSpec) -> Result<(), EditorError> {
    if !spec.position[0].is_finite()
        || !spec.position[1].is_finite()
        || !spec.size[0].is_finite()
        || !spec.size[1].is_finite()
    {
        return Err(EditorError::NonFinite);
    }
    if spec.size[0] <= 0.0 || spec.size[1] <= 0.0 {
        return Err(EditorError::InvalidSize);
    }
    let _ = checked_sum_f32(spec.position[0], spec.size[0])?;
    let _ = checked_sum_f32(spec.position[1], spec.size[1])?;
    validate_string(&spec.title, "node title", false)?;
    let total = spec
        .inputs
        .len()
        .checked_add(spec.outputs.len())
        .ok_or(EditorError::NumericOverflow)?;
    if total > MAX_PORTS_PER_NODE {
        return Err(EditorError::TooManyPorts {
            count: total,
            limit: MAX_PORTS_PER_NODE,
        });
    }
    for port in &spec.inputs {
        validate_port_spec(port, "input port name", "input port data_type")?;
    }
    for port in &spec.outputs {
        validate_port_spec(port, "output port name", "output port data_type")?;
    }
    Ok(())
}

fn validate_mapping(rect: Rect) -> Result<(), EditorError> {
    if !rect.min.x.is_finite()
        || !rect.min.y.is_finite()
        || !rect.max.x.is_finite()
        || !rect.max.y.is_finite()
    {
        return Err(EditorError::NonFinite);
    }
    if rect.max.x <= rect.min.x || rect.max.y <= rect.min.y {
        return Err(EditorError::InvalidSize);
    }
    Ok(())
}

fn normalized_screen_rect(start: [f32; 2], current: [f32; 2]) -> Rect {
    Rect {
        min: Vec2::new(start[0].min(current[0]), start[1].min(current[1])),
        max: Vec2::new(start[0].max(current[0]), start[1].max(current[1])),
    }
}

fn cubic_bezier_point(p0: [f64; 2], c1: [f64; 2], c2: [f64; 2], p3: [f64; 2], t: f64) -> [f64; 2] {
    let u = 1.0 - t;
    let b0 = u * u * u;
    let b1 = 3.0 * u * u * t;
    let b2 = 3.0 * u * t * t;
    let b3 = t * t * t;
    [
        p0[0] * b0 + c1[0] * b1 + c2[0] * b2 + p3[0] * b3,
        p0[1] * b0 + c1[1] * b1 + c2[1] * b2 + p3[1] * b3,
    ]
}

fn distance_sq_to_segment(point: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let length_sq = abx * abx + aby * aby;
    let t = if length_sq <= 0.0 {
        0.0
    } else {
        (((point[0] - a[0]) * abx + (point[1] - a[1]) * aby) / length_sq).clamp(0.0, 1.0)
    };
    let qx = a[0] + abx * t;
    let qy = a[1] + aby * t;
    let dx = point[0] - qx;
    let dy = point[1] - qy;
    dx * dx + dy * dy
}

fn distance_sq_to_link(from: [f32; 2], to: [f32; 2], point: [f32; 2]) -> f64 {
    let p0 = [f64::from(from[0]), f64::from(from[1])];
    let p3 = [f64::from(to[0]), f64::from(to[1])];
    let offset = f64::from(LINK_CURVE_MIN_OFFSET).max((p3[0] - p0[0]).abs() * 0.5);
    let c1 = [p0[0] + offset, p0[1]];
    let c2 = [p3[0] - offset, p3[1]];
    let query = [f64::from(point[0]), f64::from(point[1])];
    let mut previous = p0;
    let mut best = f64::INFINITY;
    let total = LINK_CURVE_SEGMENTS;
    let mut step = 1;
    while step <= total {
        let t = step as f64 / total as f64;
        let current = cubic_bezier_point(p0, c1, c2, p3, t);
        let distance = distance_sq_to_segment(query, previous, current);
        if distance < best {
            best = distance;
        }
        previous = current;
        step += 1;
    }
    best
}

// ---------------------------------------------------------------------------
// Node editor
// ---------------------------------------------------------------------------

/// Headless node-graph editor model and view state.
#[derive(Clone, Debug, PartialEq)]
pub struct NodeEditor {
    nodes: BTreeMap<EditorNodeId, EditorNode>,
    links: BTreeMap<LinkId, EditorLink>,
    next_node_id: u64,
    next_link_id: u64,
    camera: EditorCamera,
    selected_nodes: BTreeSet<EditorNodeId>,
    selected_links: BTreeSet<LinkId>,
    node_drag: Option<NodeDragState>,
    marquee: Option<MarqueeState>,
    link_drag: Option<LinkDragState>,
}

impl NodeEditor {
    /// Create an empty editor with an identity camera and no active interaction.
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: BTreeMap::new(),
            links: BTreeMap::new(),
            next_node_id: 1,
            next_link_id: 1,
            camera: EditorCamera::default(),
            selected_nodes: BTreeSet::new(),
            selected_links: BTreeSet::new(),
            node_drag: None,
            marquee: None,
            link_drag: None,
        }
    }

    /// Current camera.
    #[must_use]
    pub const fn camera(&self) -> &EditorCamera {
        &self.camera
    }

    /// Mutable camera; methods on [`EditorCamera`] enforce its invariants.
    pub fn camera_mut(&mut self) -> &mut EditorCamera {
        &mut self.camera
    }

    // -- Document mutation --------------------------------------------------

    /// Validate `spec` and add a node with the next deterministic id.
    ///
    /// All validation happens before mutation; a failed call leaves the editor
    /// unchanged.
    pub fn add_node(&mut self, spec: NodeSpec) -> Result<EditorNodeId, EditorError> {
        validate_node_spec(&spec)?;
        if self.nodes.len() >= MAX_NODES {
            return Err(EditorError::TooManyNodes {
                count: self.nodes.len() + 1,
                limit: MAX_NODES,
            });
        }
        let id = EditorNodeId(self.next_node_id);
        let next = self
            .next_node_id
            .checked_add(1)
            .ok_or(EditorError::NumericOverflow)?;
        let node = EditorNode {
            id,
            title: spec.title,
            position: spec.position,
            size: spec.size,
            inputs: spec.inputs,
            outputs: spec.outputs,
        };
        self.nodes.insert(id, node);
        self.next_node_id = next;
        Ok(id)
    }

    /// Remove a node and every incident link, clearing related selection and
    /// interaction state.
    ///
    /// Returns `UnknownNode` when `id` does not exist.
    pub fn remove_node(&mut self, id: EditorNodeId) -> Result<(), EditorError> {
        if self.nodes.remove(&id).is_none() {
            return Err(EditorError::UnknownNode(id));
        }
        self.links
            .retain(|_, link| link.from.node != id && link.to.node != id);
        let links = &self.links;
        self.selected_links
            .retain(|link_id| links.contains_key(link_id));
        self.selected_nodes.remove(&id);
        if let Some(drag) = self.node_drag {
            if drag.node == id {
                self.node_drag = None;
            }
        }
        if let Some(drag) = self.link_drag {
            if drag.from.node == id {
                self.link_drag = None;
            }
        }
        Ok(())
    }

    /// Look up a node by id.
    pub fn node(&self, id: EditorNodeId) -> Result<&EditorNode, EditorError> {
        self.nodes.get(&id).ok_or(EditorError::UnknownNode(id))
    }

    /// Look up a link by id.
    pub fn link(&self, id: LinkId) -> Result<&EditorLink, EditorError> {
        self.links.get(&id).ok_or(EditorError::UnknownLink(id))
    }

    /// Iterate nodes in ascending id (addition) order.
    pub fn nodes(&self) -> impl Iterator<Item = &EditorNode> {
        self.nodes.values()
    }

    /// Iterate links in ascending id order.
    pub fn links(&self) -> impl Iterator<Item = &EditorLink> {
        self.links.values()
    }

    /// Number of nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of links.
    #[must_use]
    pub fn link_count(&self) -> usize {
        self.links.len()
    }

    /// All ports of a node: inputs in index order, then outputs in index order.
    pub fn ports_of(&self, id: EditorNodeId) -> Result<Vec<PortRef>, EditorError> {
        let node = self.node(id)?;
        let total = node
            .inputs()
            .len()
            .checked_add(node.outputs().len())
            .ok_or(EditorError::NumericOverflow)?;
        let mut ports = Vec::new();
        ports
            .try_reserve(total)
            .map_err(|_| EditorError::AllocationFailed)?;
        for index in 0..node.inputs().len() {
            let port = u32::try_from(index).map_err(|_| EditorError::NumericOverflow)?;
            ports.push(PortRef {
                node: id,
                port,
                direction: PortDirection::Input,
            });
        }
        for index in 0..node.outputs().len() {
            let port = u32::try_from(index).map_err(|_| EditorError::NumericOverflow)?;
            ports.push(PortRef {
                node: id,
                port,
                direction: PortDirection::Output,
            });
        }
        Ok(ports)
    }

    /// Set a node's world position after validating finiteness and bounds.
    pub fn set_node_position(
        &mut self,
        id: EditorNodeId,
        position: [f32; 2],
    ) -> Result<(), EditorError> {
        let size = self.node(id)?.size();
        ensure_finite_point(position)?;
        let _ = checked_sum_f32(position[0], size[0])?;
        let _ = checked_sum_f32(position[1], size[1])?;
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or(EditorError::UnknownNode(id))?;
        node.position = position;
        Ok(())
    }

    fn validate_port_exists(&self, port: PortRef) -> Result<(), EditorError> {
        let node = self.node(port.node)?;
        let index = usize::try_from(port.port).map_err(|_| EditorError::UnknownPort(port))?;
        let list = match port.direction {
            PortDirection::Input => node.inputs(),
            PortDirection::Output => node.outputs(),
        };
        if index >= list.len() {
            return Err(EditorError::UnknownPort(port));
        }
        Ok(())
    }

    /// Connect an output port to an input port.
    ///
    /// Validates directions, node/port existence, self-connections, duplicate
    /// `(from, to)` pairs, data type equality, acyclicity, and link capacity
    /// before mutating anything.
    pub fn connect(
        &mut self,
        from_output: PortRef,
        to_input: PortRef,
    ) -> Result<LinkId, EditorError> {
        if from_output.direction != PortDirection::Output {
            return Err(EditorError::WrongDirection {
                port: from_output,
                expected: PortDirection::Output,
            });
        }
        if to_input.direction != PortDirection::Input {
            return Err(EditorError::WrongDirection {
                port: to_input,
                expected: PortDirection::Input,
            });
        }
        let from_node = self.node(from_output.node)?;
        let to_node = self.node(to_input.node)?;
        let from_index =
            usize::try_from(from_output.port).map_err(|_| EditorError::UnknownPort(from_output))?;
        let to_index =
            usize::try_from(to_input.port).map_err(|_| EditorError::UnknownPort(to_input))?;
        let from_spec = from_node
            .outputs()
            .get(from_index)
            .ok_or(EditorError::UnknownPort(from_output))?;
        let to_spec = to_node
            .inputs()
            .get(to_index)
            .ok_or(EditorError::UnknownPort(to_input))?;
        if from_output.node == to_input.node {
            return Err(EditorError::SelfConnection(from_output.node));
        }
        if self
            .links
            .values()
            .any(|link| link.from == from_output && link.to == to_input)
        {
            return Err(EditorError::DuplicateLink {
                from: from_output,
                to: to_input,
            });
        }
        if from_spec.data_type != to_spec.data_type {
            return Err(EditorError::TypeMismatch {
                from: from_spec.data_type.clone(),
                to: to_spec.data_type.clone(),
            });
        }
        if self.has_path(to_input.node, from_output.node)? {
            return Err(EditorError::CycleDetected);
        }
        if self.links.len() >= MAX_LINKS {
            return Err(EditorError::TooManyLinks {
                count: self.links.len() + 1,
                limit: MAX_LINKS,
            });
        }
        let id = LinkId(self.next_link_id);
        let next = self
            .next_link_id
            .checked_add(1)
            .ok_or(EditorError::NumericOverflow)?;
        self.links.insert(
            id,
            EditorLink {
                id,
                from: from_output,
                to: to_input,
            },
        );
        self.next_link_id = next;
        Ok(id)
    }

    /// Remove a link and clear it from the link selection.
    pub fn disconnect(&mut self, link_id: LinkId) -> Result<(), EditorError> {
        if self.links.remove(&link_id).is_none() {
            return Err(EditorError::UnknownLink(link_id));
        }
        self.selected_links.remove(&link_id);
        Ok(())
    }

    /// Whether a directed path exists from `from` to `to`.
    ///
    /// Both nodes must exist. A node always has a zero-length path to itself.
    pub fn has_path(&self, from: EditorNodeId, to: EditorNodeId) -> Result<bool, EditorError> {
        if !self.nodes.contains_key(&from) {
            return Err(EditorError::UnknownNode(from));
        }
        if !self.nodes.contains_key(&to) {
            return Err(EditorError::UnknownNode(to));
        }
        if from == to {
            return Ok(true);
        }
        let mut visited: BTreeSet<EditorNodeId> = BTreeSet::new();
        let mut stack = vec![from];
        while let Some(current) = stack.pop() {
            if current == to {
                return Ok(true);
            }
            if !visited.insert(current) {
                continue;
            }
            for link in self.links.values() {
                if link.from.node == current {
                    stack.push(link.to.node);
                }
            }
        }
        Ok(false)
    }

    // -- Selection ----------------------------------------------------------

    /// Selected node ids in ascending order.
    #[must_use]
    pub const fn selected_nodes(&self) -> &BTreeSet<EditorNodeId> {
        &self.selected_nodes
    }

    /// Selected link ids in ascending order.
    #[must_use]
    pub const fn selected_links(&self) -> &BTreeSet<LinkId> {
        &self.selected_links
    }

    /// Select exactly one node, clearing link selection.
    pub fn select_only_node(&mut self, id: EditorNodeId) -> Result<(), EditorError> {
        if !self.nodes.contains_key(&id) {
            return Err(EditorError::UnknownNode(id));
        }
        self.selected_nodes.clear();
        self.selected_links.clear();
        self.selected_nodes.insert(id);
        Ok(())
    }

    /// Select exactly one link, clearing node selection.
    pub fn select_only_link(&mut self, id: LinkId) -> Result<(), EditorError> {
        if !self.links.contains_key(&id) {
            return Err(EditorError::UnknownLink(id));
        }
        self.selected_nodes.clear();
        self.selected_links.clear();
        self.selected_links.insert(id);
        Ok(())
    }

    /// Toggle a node in the node selection.
    pub fn toggle_node_selection(&mut self, id: EditorNodeId) -> Result<(), EditorError> {
        if !self.nodes.contains_key(&id) {
            return Err(EditorError::UnknownNode(id));
        }
        if !self.selected_nodes.remove(&id) {
            self.selected_nodes.insert(id);
        }
        Ok(())
    }

    /// Toggle a link in the link selection.
    pub fn toggle_link_selection(&mut self, id: LinkId) -> Result<(), EditorError> {
        if !self.links.contains_key(&id) {
            return Err(EditorError::UnknownLink(id));
        }
        if !self.selected_links.remove(&id) {
            self.selected_links.insert(id);
        }
        Ok(())
    }

    /// Clear both node and link selection.
    pub fn clear_selection(&mut self) {
        self.selected_nodes.clear();
        self.selected_links.clear();
    }

    // -- Port geometry and hit-testing -------------------------------------

    /// World-space center of a port using the documented vertical distribution
    /// formula.
    pub fn port_world_position(&self, port: PortRef) -> Result<[f32; 2], EditorError> {
        let node = self.node(port.node)?;
        let index = usize::try_from(port.port).map_err(|_| EditorError::UnknownPort(port))?;
        let (x, count) = match port.direction {
            PortDirection::Input => (node.position()[0], node.inputs().len()),
            PortDirection::Output => {
                let x = checked_sum_f32(node.position()[0], node.size()[0])?;
                (x, node.outputs().len())
            }
        };
        if index >= count {
            return Err(EditorError::UnknownPort(port));
        }
        let numerator = index.checked_add(1).ok_or(EditorError::NumericOverflow)?;
        let denominator = count.checked_add(1).ok_or(EditorError::NumericOverflow)?;
        let fraction = numerator as f64 / denominator as f64;
        let y = f64::from(node.position()[1]) + f64::from(node.size()[1]) * fraction;
        let y = checked_f32(y)?;
        Ok([x, y])
    }

    /// Screen-space center of a port.
    pub fn port_screen_position(&self, port: PortRef) -> Result<[f32; 2], EditorError> {
        let world = self.port_world_position(port)?;
        self.camera.world_to_screen(world)
    }

    /// Screen-space square rectangle around a port with the given screen radius.
    ///
    /// A non-finite radius returns `NonFinite`; a negative radius returns
    /// `InvalidSize`; zero radius yields a zero-area rectangle.
    pub fn port_screen_rect(&self, port: PortRef, radius_screen: f32) -> Result<Rect, EditorError> {
        if !radius_screen.is_finite() {
            return Err(EditorError::NonFinite);
        }
        if radius_screen < 0.0 {
            return Err(EditorError::InvalidSize);
        }
        let center = self.port_screen_position(port)?;
        let radius = f64::from(radius_screen);
        let min_x = checked_f32(f64::from(center[0]) - radius)?;
        let min_y = checked_f32(f64::from(center[1]) - radius)?;
        let max_x = checked_f32(f64::from(center[0]) + radius)?;
        let max_y = checked_f32(f64::from(center[1]) + radius)?;
        Ok(Rect {
            min: Vec2::new(min_x, min_y),
            max: Vec2::new(max_x, max_y),
        })
    }

    fn screen_rect_of(&self, node: &EditorNode) -> Result<Rect, EditorError> {
        let rect = node.rect();
        let min = self.camera.world_to_screen([rect.min.x, rect.min.y])?;
        let max = self.camera.world_to_screen([rect.max.x, rect.max.y])?;
        Ok(Rect {
            min: Vec2::new(min[0], min[1]),
            max: Vec2::new(max[0], max[1]),
        })
    }

    /// Screen-space rectangle of a node.
    pub fn node_screen_rect(&self, id: EditorNodeId) -> Result<Rect, EditorError> {
        let node = self.node(id)?;
        self.screen_rect_of(node)
    }

    /// Topmost node whose screen rectangle contains `screen_point`, edges
    /// inclusive. Returns `None` for non-finite points.
    pub fn hit_node(&self, screen_point: [f32; 2]) -> Option<EditorNodeId> {
        if !screen_point[0].is_finite() || !screen_point[1].is_finite() {
            return None;
        }
        let point = Vec2::new(screen_point[0], screen_point[1]);
        for node in self.nodes.values().rev() {
            let Ok(rect) = self.screen_rect_of(node) else {
                continue;
            };
            if rect.contains(point) {
                return Some(node.id());
            }
        }
        None
    }

    /// Nearest port within `radius_screen` on the topmost node that has one.
    ///
    /// Returns `None` for non-finite points, non-finite or negative radii.
    pub fn hit_port(&self, screen_point: [f32; 2], radius_screen: f32) -> Option<PortRef> {
        if !screen_point[0].is_finite()
            || !screen_point[1].is_finite()
            || !radius_screen.is_finite()
            || radius_screen < 0.0
        {
            return None;
        }
        let radius_sq = f64::from(radius_screen) * f64::from(radius_screen);
        let px = f64::from(screen_point[0]);
        let py = f64::from(screen_point[1]);
        for node in self.nodes.values().rev() {
            let mut best: Option<(f64, PortRef)> = None;
            let mut consider = |port: PortRef| {
                let Ok(world) = self.port_world_position(port) else {
                    return;
                };
                let Ok(screen) = self.camera.world_to_screen(world) else {
                    return;
                };
                let dx = f64::from(screen[0]) - px;
                let dy = f64::from(screen[1]) - py;
                let distance_sq = dx * dx + dy * dy;
                if distance_sq <= radius_sq {
                    let replace = match best {
                        None => true,
                        Some((current, _)) => distance_sq < current,
                    };
                    if replace {
                        best = Some((distance_sq, port));
                    }
                }
            };
            for index in (0..node.outputs().len()).rev() {
                if let Ok(port_index) = u32::try_from(index) {
                    consider(PortRef {
                        node: node.id(),
                        port: port_index,
                        direction: PortDirection::Output,
                    });
                }
            }
            for index in (0..node.inputs().len()).rev() {
                if let Ok(port_index) = u32::try_from(index) {
                    consider(PortRef {
                        node: node.id(),
                        port: port_index,
                        direction: PortDirection::Input,
                    });
                }
            }
            if let Some((_, port)) = best {
                return Some(port);
            }
        }
        None
    }

    /// Nearest link whose screen-space Bezier approximation is within
    /// `tolerance_screen` (inclusive). Exact ties choose the smaller link id.
    pub fn hit_link(&self, screen_point: [f32; 2], tolerance_screen: f32) -> Option<LinkId> {
        if !screen_point[0].is_finite()
            || !screen_point[1].is_finite()
            || !tolerance_screen.is_finite()
            || tolerance_screen < 0.0
        {
            return None;
        }
        let tolerance_sq = f64::from(tolerance_screen) * f64::from(tolerance_screen);
        let mut best: Option<(f64, LinkId)> = None;
        for link in self.links.values() {
            let Ok(from_world) = self.port_world_position(link.from) else {
                continue;
            };
            let Ok(to_world) = self.port_world_position(link.to) else {
                continue;
            };
            let Ok(from_screen) = self.camera.world_to_screen(from_world) else {
                continue;
            };
            let Ok(to_screen) = self.camera.world_to_screen(to_world) else {
                continue;
            };
            let distance_sq = distance_sq_to_link(from_screen, to_screen, screen_point);
            if distance_sq <= tolerance_sq {
                let replace = match best {
                    None => true,
                    Some((current, _)) => distance_sq < current,
                };
                if replace {
                    best = Some((distance_sq, link.id));
                }
            }
        }
        best.map(|(_, id)| id)
    }

    // -- Node drag ----------------------------------------------------------

    /// Begin dragging a node, capturing the pointer-to-position world offset.
    ///
    /// Replaces any active node drag. The node position is not changed until
    /// [`Self::update_node_drag`].
    pub fn begin_node_drag(
        &mut self,
        node: EditorNodeId,
        pointer_world: [f32; 2],
    ) -> Result<(), EditorError> {
        let current = self.node(node)?.position();
        ensure_finite_point(pointer_world)?;
        let offset_x = checked_f32(f64::from(pointer_world[0]) - f64::from(current[0]))?;
        let offset_y = checked_f32(f64::from(pointer_world[1]) - f64::from(current[1]))?;
        self.node_drag = Some(NodeDragState {
            node,
            offset: [offset_x, offset_y],
        });
        Ok(())
    }

    /// Update the active node drag so the node position equals
    /// `pointer_world - captured_offset`.
    pub fn update_node_drag(&mut self, pointer_world: [f32; 2]) -> Result<(), EditorError> {
        let drag = self.node_drag.ok_or(EditorError::NoActiveDrag)?;
        ensure_finite_point(pointer_world)?;
        let size = self.node(drag.node)?.size();
        let position = [
            checked_f32(f64::from(pointer_world[0]) - f64::from(drag.offset[0]))?,
            checked_f32(f64::from(pointer_world[1]) - f64::from(drag.offset[1]))?,
        ];
        let _ = checked_sum_f32(position[0], size[0])?;
        let _ = checked_sum_f32(position[1], size[1])?;
        let node = self
            .nodes
            .get_mut(&drag.node)
            .ok_or(EditorError::UnknownNode(drag.node))?;
        node.position = position;
        Ok(())
    }

    /// Finish the active node drag and return the dragged node id.
    pub fn end_node_drag(&mut self) -> Result<Option<EditorNodeId>, EditorError> {
        let drag = self.node_drag.take().ok_or(EditorError::NoActiveDrag)?;
        Ok(Some(drag.node))
    }

    // -- Marquee selection --------------------------------------------------

    fn marquee_selection(
        &self,
        start: [f32; 2],
        current: [f32; 2],
    ) -> Result<BTreeSet<EditorNodeId>, EditorError> {
        let min_x = start[0].min(current[0]);
        let min_y = start[1].min(current[1]);
        let max_x = start[0].max(current[0]);
        let max_y = start[1].max(current[1]);
        if max_x == min_x || max_y == min_y {
            return Ok(BTreeSet::new());
        }
        let world_min = self.camera.screen_to_world([min_x, min_y])?;
        let world_max = self.camera.screen_to_world([max_x, max_y])?;
        let world_rect = Rect {
            min: Vec2::new(world_min[0], world_min[1]),
            max: Vec2::new(world_max[0], world_max[1]),
        };
        let mut selection = BTreeSet::new();
        for node in self.nodes.values() {
            if world_rect.intersects(node.rect()) {
                selection.insert(node.id());
            }
        }
        Ok(selection)
    }

    /// Begin a marquee selection at a finite screen point, clearing selection.
    pub fn begin_marquee(&mut self, screen_point: [f32; 2]) -> Result<(), EditorError> {
        ensure_finite_point(screen_point)?;
        self.marquee = Some(MarqueeState {
            start_screen: screen_point,
            current_screen: screen_point,
        });
        self.selected_nodes.clear();
        self.selected_links.clear();
        Ok(())
    }

    /// Update the active marquee endpoint and recompute selected nodes.
    pub fn update_marquee(&mut self, screen_point: [f32; 2]) -> Result<(), EditorError> {
        let state = self.marquee.ok_or(EditorError::NoActiveDrag)?;
        ensure_finite_point(screen_point)?;
        let selection = self.marquee_selection(state.start_screen, screen_point)?;
        self.marquee = Some(MarqueeState {
            start_screen: state.start_screen,
            current_screen: screen_point,
        });
        self.selected_nodes = selection;
        self.selected_links.clear();
        Ok(())
    }

    /// Finish the active marquee, returning selected node ids in ascending
    /// order. The selection remains; the marquee state is cleared.
    pub fn end_marquee(&mut self) -> Result<Vec<EditorNodeId>, EditorError> {
        let _ = self.marquee.take().ok_or(EditorError::NoActiveDrag)?;
        let mut result = Vec::new();
        result
            .try_reserve(self.selected_nodes.len())
            .map_err(|_| EditorError::AllocationFailed)?;
        result.extend(self.selected_nodes.iter().copied());
        Ok(result)
    }

    /// Normalized screen-space marquee rectangle for drawing while a marquee is
    /// active.
    #[must_use]
    pub fn marquee_rect(&self) -> Option<Rect> {
        self.marquee
            .map(|state| normalized_screen_rect(state.start_screen, state.current_screen))
    }

    // -- Link drag ----------------------------------------------------------

    /// Begin dragging a new link from an existing output port.
    ///
    /// Replaces any active link drag. An input port returns `WrongDirection`.
    pub fn begin_link_drag(
        &mut self,
        from_port: PortRef,
        pointer_world: [f32; 2],
    ) -> Result<(), EditorError> {
        if from_port.direction != PortDirection::Output {
            return Err(EditorError::WrongDirection {
                port: from_port,
                expected: PortDirection::Output,
            });
        }
        self.validate_port_exists(from_port)?;
        ensure_finite_point(pointer_world)?;
        self.link_drag = Some(LinkDragState {
            from: from_port,
            pointer_world,
        });
        Ok(())
    }

    /// Update the active link-drag pointer in world coordinates.
    pub fn update_link_drag(&mut self, pointer_world: [f32; 2]) -> Result<(), EditorError> {
        let state = self.link_drag.ok_or(EditorError::NoActiveDrag)?;
        ensure_finite_point(pointer_world)?;
        self.link_drag = Some(LinkDragState {
            from: state.from,
            pointer_world,
        });
        Ok(())
    }

    /// Active link-drag preview as `(source output port, pointer in world)`.
    #[must_use]
    pub fn link_drag_preview(&self) -> Option<(PortRef, [f32; 2])> {
        self.link_drag
            .map(|state| (state.from, state.pointer_world))
    }

    /// Cancel the active link drag, returning whether one was active.
    pub fn cancel_link_drag(&mut self) -> bool {
        self.link_drag.take().is_some()
    }

    /// Finish the active link drag.
    ///
    /// The drag state is always cleared. `None` cancels with `Ok(None)`. For a
    /// target port the target must be an input; a valid target creates the link
    /// through [`Self::connect`] and returns `Ok(Some(id))`. Any invalid target
    /// returns the underlying error and leaves the graph unchanged.
    pub fn end_link_drag(
        &mut self,
        target_port: Option<PortRef>,
    ) -> Result<Option<LinkId>, EditorError> {
        let drag = self.link_drag.ok_or(EditorError::NoActiveDrag)?;
        let Some(target) = target_port else {
            self.link_drag = None;
            return Ok(None);
        };
        let link_id = self.connect(drag.from, target)?;
        self.link_drag = None;
        Ok(Some(link_id))
    }

    // -- Minimap ------------------------------------------------------------

    /// Project every node into `mapping` with preserved aspect ratio and 2%
    /// padding. The result is independent of the camera and ordered by node id.
    pub fn minimap(&self, mapping: Rect) -> Result<Vec<MinimapNode>, EditorError> {
        validate_mapping(mapping)?;
        if self.nodes.is_empty() {
            return Ok(Vec::new());
        }
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for node in self.nodes.values() {
            let position = node.position();
            let size = node.size();
            let left = f64::from(position[0]);
            let top = f64::from(position[1]);
            let right = left + f64::from(size[0]);
            let bottom = top + f64::from(size[1]);
            if left < min_x {
                min_x = left;
            }
            if top < min_y {
                min_y = top;
            }
            if right > max_x {
                max_x = right;
            }
            if bottom > max_y {
                max_y = bottom;
            }
        }
        let world_width = max_x - min_x;
        let world_height = max_y - min_y;
        if !world_width.is_finite()
            || !world_height.is_finite()
            || world_width <= 0.0
            || world_height <= 0.0
        {
            return Err(EditorError::InvalidSize);
        }
        let map_left = f64::from(mapping.min.x);
        let map_top = f64::from(mapping.min.y);
        let map_right = f64::from(mapping.max.x);
        let map_bottom = f64::from(mapping.max.y);
        let map_width = map_right - map_left;
        let map_height = map_bottom - map_top;
        let padding = f64::from(MINIMAP_PADDING_FRACTION) * map_width.min(map_height);
        let inner_width = map_width - 2.0 * padding;
        let inner_height = map_height - 2.0 * padding;
        if !inner_width.is_finite()
            || !inner_height.is_finite()
            || inner_width <= 0.0
            || inner_height <= 0.0
        {
            return Err(EditorError::InvalidSize);
        }
        let scale = (inner_width / world_width).min(inner_height / world_height);
        if !scale.is_finite() || scale <= 0.0 {
            return Err(EditorError::NumericOverflow);
        }
        let offset_x = map_left + padding + (inner_width - world_width * scale) * 0.5;
        let offset_y = map_top + padding + (inner_height - world_height * scale) * 0.5;
        let mut result = Vec::new();
        result
            .try_reserve(self.nodes.len())
            .map_err(|_| EditorError::AllocationFailed)?;
        for node in self.nodes.values() {
            let position = node.position();
            let size = node.size();
            let left = f64::from(position[0]);
            let top = f64::from(position[1]);
            let right = left + f64::from(size[0]);
            let bottom = top + f64::from(size[1]);
            let mut x0 = offset_x + (left - min_x) * scale;
            let mut x1 = offset_x + (right - min_x) * scale;
            let mut y0 = offset_y + (top - min_y) * scale;
            let mut y1 = offset_y + (bottom - min_y) * scale;
            x0 = x0.clamp(map_left, map_right);
            x1 = x1.clamp(map_left, map_right);
            y0 = y0.clamp(map_top, map_bottom);
            y1 = y1.clamp(map_top, map_bottom);
            if x0 > x1 {
                std::mem::swap(&mut x0, &mut x1);
            }
            if y0 > y1 {
                std::mem::swap(&mut y0, &mut y1);
            }
            result.push(MinimapNode {
                node: node.id(),
                rect: Rect {
                    min: Vec2::new(checked_f32(x0)?, checked_f32(y0)?),
                    max: Vec2::new(checked_f32(x1)?, checked_f32(y1)?),
                },
            });
        }
        Ok(result)
    }

    /// Build a deterministic draw list for the whole node-graph canvas.
    ///
    /// `viewport` is the canvas rectangle in logical screen pixels; the camera maps
    /// world coordinates to local screen coordinates that are translated by
    /// `viewport.min`. Every primitive is emitted as a solid [`UiShader::Rect`] quad
    /// (atlas id `0`) clipped to `viewport` and scaled by `pixels_per_point` (`ppp`).
    ///
    /// The list contains, in draw order: canvas grid lines, link curves colored by
    /// source port type, node bodies with title bars and typed port markers, the
    /// marquee rectangle, the active link-drag preview, and a bottom-right minimap
    /// when the viewport is large enough. Text labels are not rasterized; callers
    /// draw titles and port names over this list using [`NodeEditor::node_screen_rect`]
    /// and [`NodeEditor::port_screen_position`].
    ///
    /// # Errors
    /// Returns [`EditorError::NonFinite`] or [`EditorError::InvalidSize`] for an
    /// invalid viewport or `ppp`, and geometry errors if a mapped primitive cannot be
    /// represented without overflow.
    pub fn build_draw_list(
        &self,
        viewport: Rect,
        pixels_per_point: f32,
    ) -> Result<UiDrawList, EditorError> {
        viewport.validate().map_err(map_ui_error)?;
        if !viewport.min.is_finite() || !viewport.max.is_finite() {
            return Err(EditorError::NonFinite);
        }
        if !pixels_per_point.is_finite() {
            return Err(EditorError::NonFinite);
        }
        if pixels_per_point <= 0.0 {
            return Err(EditorError::InvalidSize);
        }
        let mut list = UiDrawList::new();
        if viewport.is_empty() {
            return Ok(list);
        }
        let clip = ClipRect::from_logical(viewport, pixels_per_point).map_err(map_ui_error)?;
        let offset = viewport.min;
        list.push_clip(clip).map_err(map_ui_error)?;
        let result = self.draw_canvas(&mut list, viewport, offset, pixels_per_point);
        let _ = list.pop_clip();
        result?;
        Ok(list)
    }

    fn draw_canvas(
        &self,
        list: &mut UiDrawList,
        viewport: Rect,
        offset: Vec2,
        ppp: f32,
    ) -> Result<(), EditorError> {
        self.draw_grid(list, viewport, ppp)?;
        self.draw_links(list, offset, ppp)?;
        self.draw_nodes(list, offset, ppp)?;
        self.draw_overlays(list, viewport, offset, ppp)
    }

    fn draw_links(&self, list: &mut UiDrawList, offset: Vec2, ppp: f32) -> Result<(), EditorError> {
        let selected_link_color = Color::new(140, 200, 255, 255);
        for link in self.links.values() {
            let from = port_decorated_position(self, link.from, offset)?;
            let to = port_decorated_position(self, link.to, offset)?;
            let data_type = self
                .node(link.from.node)
                .ok()
                .and_then(|node| node.outputs().get(link.from.port as usize))
                .map_or("", |port| port.data_type.as_str());
            let selected = self.selected_links.contains(&link.id);
            let color = if selected {
                selected_link_color
            } else {
                port_type_color(data_type)
            };
            let thickness = if selected { 2.6 } else { 1.8 };
            push_bezier(list, from, to, thickness, ppp, color)?;
        }
        Ok(())
    }

    fn draw_nodes(&self, list: &mut UiDrawList, offset: Vec2, ppp: f32) -> Result<(), EditorError> {
        let zoom = self.camera.zoom();
        for node in self.nodes.values() {
            let local = self.node_screen_rect(node.id())?;
            let rect = translate_rect(local, offset)?;
            let selected = self.selected_nodes.contains(&node.id());
            let header_height = (rect.height() * 0.28).clamp(4.0, 26.0);
            let header_max_y = (rect.min.y + header_height).min(rect.max.y);
            let header =
                Rect::new(rect.min, Vec2::new(rect.max.x, header_max_y)).map_err(map_ui_error)?;
            let header_color = if selected {
                Color::new(54, 86, 132, 255)
            } else {
                Color::new(54, 60, 72, 255)
            };
            push_rect(list, rect, ppp, Color::new(30, 34, 42, 255))?;
            push_rect(list, header, ppp, header_color)?;
            if selected {
                push_outline(list, rect, 2.0, ppp, Color::new(76, 141, 255, 255))?;
            } else {
                push_outline(list, rect, 1.0, ppp, Color::new(78, 88, 102, 255))?;
            }

            let half = (4.5 * zoom).clamp(2.0, 6.0);
            for (index, spec) in node.inputs().iter().enumerate() {
                if let Ok(port) = u32::try_from(index) {
                    let port_ref = PortRef {
                        node: node.id(),
                        port,
                        direction: PortDirection::Input,
                    };
                    draw_port_marker(self, list, port_ref, offset, half, ppp, &spec.data_type)?;
                }
            }
            for (index, spec) in node.outputs().iter().enumerate() {
                if let Ok(port) = u32::try_from(index) {
                    let port_ref = PortRef {
                        node: node.id(),
                        port,
                        direction: PortDirection::Output,
                    };
                    draw_port_marker(self, list, port_ref, offset, half, ppp, &spec.data_type)?;
                }
            }
        }
        Ok(())
    }

    fn draw_overlays(
        &self,
        list: &mut UiDrawList,
        viewport: Rect,
        offset: Vec2,
        ppp: f32,
    ) -> Result<(), EditorError> {
        if let Some(local_marquee) = self.marquee_rect() {
            let marquee = translate_rect(local_marquee, offset)?;
            push_rect(list, marquee, ppp, Color::new(76, 141, 255, 56))?;
            push_outline(list, marquee, 1.5, ppp, Color::new(140, 196, 255, 255))?;
        }

        if let Some((port, pointer_world)) = self.link_drag_preview() {
            if let (Ok(from_local), Ok(pointer_local)) = (
                self.port_screen_position(port),
                self.camera.world_to_screen(pointer_world),
            ) {
                let from = Vec2::new(offset.x + from_local[0], offset.y + from_local[1]);
                let to = Vec2::new(offset.x + pointer_local[0], offset.y + pointer_local[1]);
                let data_type = self
                    .node(port.node)
                    .ok()
                    .and_then(|node| node.outputs().get(port.port as usize))
                    .map_or("", |spec| spec.data_type.as_str());
                push_bezier(
                    list,
                    [from.x, from.y],
                    [to.x, to.y],
                    2.2,
                    ppp,
                    port_type_color(data_type),
                )?;
            }
        }

        let minimap_width = (viewport.width() * 0.22).clamp(90.0, 160.0);
        let minimap_height = minimap_width * 0.62;
        if viewport.width() >= 220.0 && viewport.height() >= 160.0 {
            let margin = 10.0;
            let mapping = Rect::new(
                Vec2::new(
                    viewport.max.x - margin - minimap_width,
                    viewport.max.y - margin - minimap_height,
                ),
                Vec2::new(viewport.max.x - margin, viewport.max.y - margin),
            )
            .map_err(map_ui_error)?;
            push_rect(list, mapping, ppp, Color::new(14, 18, 24, 214))?;
            push_outline(list, mapping, 1.0, ppp, Color::new(72, 82, 98, 255))?;
            if let Ok(nodes) = self.minimap(mapping) {
                for projected in nodes {
                    let color = if self.selected_nodes.contains(&projected.node) {
                        Color::new(110, 176, 255, 255)
                    } else {
                        Color::new(132, 148, 170, 255)
                    };
                    push_rect(list, projected.rect, ppp, color)?;
                }
            }
        }
        Ok(())
    }

    fn draw_grid(
        &self,
        list: &mut UiDrawList,
        viewport: Rect,
        ppp: f32,
    ) -> Result<(), EditorError> {
        let zoom = self.camera.zoom();
        let pan = self.camera.pan();
        let step_world = 40.0_f32;
        let world_min = self
            .camera
            .screen_to_world([0.0, 0.0])
            .map_err(|_| EditorError::NonFinite)?;
        let world_max = self
            .camera
            .screen_to_world([viewport.width(), viewport.height()])
            .map_err(|_| EditorError::NonFinite)?;
        if !world_min[0].is_finite()
            || !world_min[1].is_finite()
            || !world_max[0].is_finite()
            || !world_max[1].is_finite()
        {
            return Err(EditorError::NonFinite);
        }
        let color = Color::new(34, 40, 50, 255);
        let major = Color::new(44, 52, 66, 255);
        let max_lines = 400_i64;

        let kx_min = (f64::from(world_min[0]) / f64::from(step_world)).floor() as i64;
        let kx_max = (f64::from(world_max[0]) / f64::from(step_world)).ceil() as i64;
        if kx_max.saturating_sub(kx_min) <= max_lines {
            for k in kx_min..=kx_max {
                let world_x = k as f32 * step_world;
                let local_x = pan[0] + zoom * world_x;
                let x = viewport.min.x + local_x;
                if !x.is_finite() || x < viewport.min.x || x > viewport.max.x {
                    continue;
                }
                let line_color = if k % 5 == 0 { major } else { color };
                let line = Rect::new(
                    Vec2::new(x, viewport.min.y),
                    Vec2::new((x + 1.0).min(viewport.max.x), viewport.max.y),
                )
                .map_err(map_ui_error)?;
                push_rect(list, line, ppp, line_color)?;
            }
        }
        let ky_min = (f64::from(world_min[1]) / f64::from(step_world)).floor() as i64;
        let ky_max = (f64::from(world_max[1]) / f64::from(step_world)).ceil() as i64;
        if ky_max.saturating_sub(ky_min) <= max_lines {
            for k in ky_min..=ky_max {
                let world_y = k as f32 * step_world;
                let local_y = pan[1] + zoom * world_y;
                let y = viewport.min.y + local_y;
                if !y.is_finite() || y < viewport.min.y || y > viewport.max.y {
                    continue;
                }
                let line_color = if k % 5 == 0 { major } else { color };
                let line = Rect::new(
                    Vec2::new(viewport.min.x, y),
                    Vec2::new(viewport.max.x, (y + 1.0).min(viewport.max.y)),
                )
                .map_err(map_ui_error)?;
                push_rect(list, line, ppp, line_color)?;
            }
        }
        Ok(())
    }
}

fn map_ui_error(error: UiError) -> EditorError {
    match error {
        UiError::NonFiniteValue { .. } => EditorError::NonFinite,
        UiError::InvalidRange { .. } | UiError::InvalidGeometry { .. } => EditorError::InvalidSize,
        _ => EditorError::NumericOverflow,
    }
}

fn port_type_color(data_type: &str) -> Color {
    match data_type {
        "number" | "integer" => Color::new(96, 170, 255, 255),
        "texture" => Color::new(255, 170, 80, 255),
        "vec3" => Color::new(196, 120, 255, 255),
        "bool" => Color::new(120, 210, 140, 255),
        _ => Color::new(170, 180, 192, 255),
    }
}

fn translate_rect(rect: Rect, offset: Vec2) -> Result<Rect, EditorError> {
    let min_x = rect.min.x + offset.x;
    let min_y = rect.min.y + offset.y;
    let max_x = rect.max.x + offset.x;
    let max_y = rect.max.y + offset.y;
    if ![min_x, min_y, max_x, max_y].iter().all(|v| v.is_finite()) {
        return Err(EditorError::NonFinite);
    }
    Rect::new(Vec2::new(min_x, min_y), Vec2::new(max_x, max_y)).map_err(map_ui_error)
}

fn port_decorated_position(
    editor: &NodeEditor,
    port: PortRef,
    offset: Vec2,
) -> Result<[f32; 2], EditorError> {
    let local = editor.port_screen_position(port)?;
    let x = local[0] + offset.x;
    let y = local[1] + offset.y;
    if x.is_finite() && y.is_finite() {
        Ok([x, y])
    } else {
        Err(EditorError::NonFinite)
    }
}

fn draw_port_marker(
    editor: &NodeEditor,
    list: &mut UiDrawList,
    port: PortRef,
    offset: Vec2,
    half: f32,
    ppp: f32,
    data_type: &str,
) -> Result<(), EditorError> {
    let position = port_decorated_position(editor, port, offset)?;
    let rect = Rect::new(
        Vec2::new(position[0] - half, position[1] - half),
        Vec2::new(position[0] + half, position[1] + half),
    )
    .map_err(map_ui_error)?;
    push_rect(list, rect, ppp, port_type_color(data_type))?;
    push_outline(list, rect, 1.0, ppp, Color::new(18, 22, 28, 255))
}

fn push_rect(list: &mut UiDrawList, rect: Rect, ppp: f32, color: Color) -> Result<(), EditorError> {
    let physical = rect.to_physical(ppp).map_err(map_ui_error)?;
    list.rect(physical, color, 0, UiShader::Rect)
        .map_err(map_ui_error)
}

fn push_outline(
    list: &mut UiDrawList,
    rect: Rect,
    thickness: f32,
    ppp: f32,
    color: Color,
) -> Result<(), EditorError> {
    let physical = rect.to_physical(ppp).map_err(map_ui_error)?;
    list.rect_outline(physical, thickness * ppp, color, 0, UiShader::Rect)
        .map_err(map_ui_error)
}

fn push_segment(
    list: &mut UiDrawList,
    a: [f32; 2],
    b: [f32; 2],
    thickness: f32,
    ppp: f32,
    color: Color,
) -> Result<(), EditorError> {
    let dx = f64::from(b[0]) - f64::from(a[0]);
    let dy = f64::from(b[1]) - f64::from(a[1]);
    let length = (dx * dx + dy * dy).sqrt();
    if !length.is_finite() || length <= 1.0e-6 {
        return Ok(());
    }
    let half = f64::from(thickness) * 0.5;
    let nx = (-dy / length * half) as f32;
    let ny = (dx / length * half) as f32;
    let scale = |x: f32, y: f32| -> Result<Vec2, EditorError> {
        let px = x * ppp;
        let py = y * ppp;
        if px.is_finite() && py.is_finite() {
            Ok(Vec2::new(px, py))
        } else {
            Err(EditorError::NonFinite)
        }
    };
    let zero = Vec2::ZERO;
    let vertices = [
        UiVertex::new(scale(a[0] + nx, a[1] + ny)?, zero, color, 0),
        UiVertex::new(scale(b[0] + nx, b[1] + ny)?, zero, color, 0),
        UiVertex::new(scale(b[0] - nx, b[1] - ny)?, zero, color, 0),
        UiVertex::new(scale(a[0] - nx, a[1] - ny)?, zero, color, 0),
    ];
    list.quad(0, UiShader::Rect, vertices, [0, 1, 2, 0, 2, 3])
        .map_err(map_ui_error)
}

fn push_bezier(
    list: &mut UiDrawList,
    p0: [f32; 2],
    p3: [f32; 2],
    thickness: f32,
    ppp: f32,
    color: Color,
) -> Result<(), EditorError> {
    let offset = LINK_CURVE_MIN_OFFSET.max((p3[0] - p0[0]).abs() * 0.5);
    let c1 = [p0[0] + offset, p0[1]];
    let c2 = [p3[0] - offset, p3[1]];
    let mut previous = p0;
    for step in 1..=LINK_CURVE_SEGMENTS {
        let t = step as f32 / LINK_CURVE_SEGMENTS as f32;
        let inverse = 1.0 - t;
        let w0 = inverse * inverse * inverse;
        let w1 = 3.0 * inverse * inverse * t;
        let w2 = 3.0 * inverse * t * t;
        let w3 = t * t * t;
        let point = [
            w0 * p0[0] + w1 * c1[0] + w2 * c2[0] + w3 * p3[0],
            w0 * p0[1] + w1 * c1[1] + w2 * c2[1] + w3 * p3[1],
        ];
        if !point[0].is_finite() || !point[1].is_finite() {
            return Err(EditorError::NonFinite);
        }
        push_segment(list, previous, point, thickness, ppp, color)?;
        previous = point;
    }
    Ok(())
}

impl Default for NodeEditor {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    const EPS: f32 = 1e-3;

    fn assert_close(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual} (tolerance {tolerance})"
        );
    }

    fn assert_point_close(actual: [f32; 2], expected: [f32; 2], tolerance: f32) {
        assert_close(actual[0], expected[0], tolerance);
        assert_close(actual[1], expected[1], tolerance);
    }

    fn port(name: &str, data_type: &str) -> PortSpec {
        PortSpec::new(name, data_type)
    }

    fn spec(
        title: &str,
        position: [f32; 2],
        size: [f32; 2],
        inputs: Vec<PortSpec>,
        outputs: Vec<PortSpec>,
    ) -> NodeSpec {
        NodeSpec::new(title, position, size, inputs, outputs)
    }

    fn add(
        editor: &mut NodeEditor,
        title: &str,
        position: [f32; 2],
        size: [f32; 2],
        inputs: Vec<PortSpec>,
        outputs: Vec<PortSpec>,
    ) -> EditorNodeId {
        editor
            .add_node(spec(title, position, size, inputs, outputs))
            .expect("add node")
    }

    fn output(node: EditorNodeId, port: u32) -> PortRef {
        PortRef {
            node,
            port,
            direction: PortDirection::Output,
        }
    }

    fn input(node: EditorNodeId, port: u32) -> PortRef {
        PortRef {
            node,
            port,
            direction: PortDirection::Input,
        }
    }

    fn rect(x: f32, y: f32, width: f32, height: f32) -> Rect {
        Rect::new(Vec2::new(x, y), Vec2::new(x + width, y + height)).expect("valid rect")
    }

    #[test]
    fn add_remove_nodes_and_cleanup() {
        let mut editor = NodeEditor::new();
        assert_eq!(editor.node_count(), 0);
        assert_eq!(editor.link_count(), 0);
        assert_eq!(editor.camera().pan(), [0.0, 0.0]);
        assert_eq!(editor.camera().zoom(), 1.0);

        let a = add(
            &mut editor,
            "A",
            [0.0, 0.0],
            [100.0, 80.0],
            vec![port("in", "number")],
            vec![port("out", "number"), port("other", "text")],
        );
        let b = add(
            &mut editor,
            "B",
            [300.0, 0.0],
            [100.0, 80.0],
            vec![port("in", "number")],
            vec![],
        );
        assert_eq!(a.get(), 1);
        assert_eq!(b.get(), 2);
        assert_eq!(a.to_string(), "1");
        assert_eq!(editor.node_count(), 2);
        let node = editor.node(a).expect("node a");
        assert_eq!(node.id(), a);
        assert_eq!(node.title(), "A");
        assert_eq!(node.position(), [0.0, 0.0]);
        assert_eq!(node.size(), [100.0, 80.0]);
        assert_eq!(node.inputs().len(), 1);
        assert_eq!(node.outputs().len(), 2);
        assert_eq!(node.rect(), rect(0.0, 0.0, 100.0, 80.0));
        let titles: Vec<&str> = editor.nodes().map(EditorNode::title).collect();
        assert_eq!(titles, vec!["A", "B"]);
        let ports = editor.ports_of(a).expect("ports");
        assert_eq!(ports, vec![input(a, 0), output(a, 0), output(a, 1)]);
        assert_eq!(editor.ports_of(b).expect("ports b"), vec![input(b, 0)]);
        assert_eq!(
            editor.ports_of(EditorNodeId::new(99)),
            Err(EditorError::UnknownNode(EditorNodeId::new(99)))
        );

        let link = editor.connect(output(a, 0), input(b, 0)).expect("connect");
        assert_eq!(link.get(), 1);
        assert_eq!(editor.link_count(), 1);
        editor.select_only_link(link).expect("select link");
        editor.toggle_node_selection(b).expect("toggle b");
        assert_eq!(editor.selected_nodes().len(), 1);
        assert_eq!(editor.selected_links().len(), 1);
        assert!(editor.selected_nodes().contains(&b));

        editor.remove_node(b).expect("remove b");
        assert_eq!(editor.node_count(), 1);
        assert_eq!(editor.link_count(), 0);
        assert!(editor.selected_nodes().is_empty());
        assert!(editor.selected_links().is_empty());
        assert_eq!(editor.node(b), Err(EditorError::UnknownNode(b)));
        assert_eq!(editor.remove_node(b), Err(EditorError::UnknownNode(b)));
        assert_eq!(editor.links().count(), 0);
    }

    #[test]
    fn removing_node_clears_active_drag() {
        let mut editor = NodeEditor::new();
        let a = add(&mut editor, "A", [0.0, 0.0], [50.0, 50.0], vec![], vec![]);
        editor.begin_node_drag(a, [10.0, 10.0]).expect("begin");
        editor.update_node_drag([20.0, 20.0]).expect("update");
        editor.remove_node(a).expect("remove");
        assert_eq!(editor.end_node_drag(), Err(EditorError::NoActiveDrag));
        assert_eq!(
            editor.update_node_drag([30.0, 30.0]),
            Err(EditorError::NoActiveDrag)
        );
    }

    #[test]
    fn add_node_rejects_invalid_specs_without_mutation() {
        let mut editor = NodeEditor::new();
        assert_eq!(
            editor.add_node(spec("zero", [0.0, 0.0], [0.0, 10.0], vec![], vec![])),
            Err(EditorError::InvalidSize)
        );
        assert_eq!(
            editor.add_node(spec("neg", [0.0, 0.0], [10.0, -1.0], vec![], vec![])),
            Err(EditorError::InvalidSize)
        );
        assert_eq!(
            editor.add_node(spec("nan", [f32::NAN, 0.0], [10.0, 10.0], vec![], vec![])),
            Err(EditorError::NonFinite)
        );
        assert_eq!(
            editor.add_node(spec(
                "inf",
                [0.0, 0.0],
                [f32::INFINITY, 10.0],
                vec![],
                vec![]
            )),
            Err(EditorError::NonFinite)
        );
        assert_eq!(
            editor.add_node(spec(
                "overflow",
                [f32::MAX, 0.0],
                [f32::MAX, 10.0],
                vec![],
                vec![]
            )),
            Err(EditorError::NumericOverflow)
        );
        assert_eq!(editor.node_count(), 0);
        // Empty title is allowed (only length-limited).
        let ok = editor
            .add_node(spec("", [0.0, 0.0], [10.0, 10.0], vec![], vec![]))
            .expect("empty title allowed");
        assert_eq!(editor.node(ok).expect("node").title(), "");
    }

    #[test]
    fn add_node_rejects_invalid_strings_and_ports() {
        let mut editor = NodeEditor::new();
        let long = "x".repeat(MAX_STRING_LEN + 1);
        assert_eq!(
            editor.add_node(spec(&long, [0.0, 0.0], [10.0, 10.0], vec![], vec![])),
            Err(EditorError::StringTooLong {
                field: "node title",
                len: MAX_STRING_LEN + 1,
                limit: MAX_STRING_LEN
            })
        );
        assert_eq!(
            editor.add_node(spec(
                "empty name",
                [0.0, 0.0],
                [10.0, 10.0],
                vec![port("", "number")],
                vec![]
            )),
            Err(EditorError::EmptyString {
                field: "input port name"
            })
        );
        assert_eq!(
            editor.add_node(spec(
                "empty type",
                [0.0, 0.0],
                [10.0, 10.0],
                vec![],
                vec![port("out", "")]
            )),
            Err(EditorError::EmptyString {
                field: "output port data_type"
            })
        );
        assert_eq!(
            editor.add_node(spec(
                "long port",
                [0.0, 0.0],
                [10.0, 10.0],
                vec![],
                vec![port(&long, "number")]
            )),
            Err(EditorError::StringTooLong {
                field: "output port name",
                len: MAX_STRING_LEN + 1,
                limit: MAX_STRING_LEN
            })
        );
        let too_many_inputs: Vec<PortSpec> = (0..=MAX_PORTS_PER_NODE)
            .map(|i| port(&format!("p{i}"), "number"))
            .collect();
        assert_eq!(
            editor.add_node(spec(
                "ports",
                [0.0, 0.0],
                [10.0, 10.0],
                too_many_inputs,
                vec![]
            )),
            Err(EditorError::TooManyPorts {
                count: MAX_PORTS_PER_NODE + 1,
                limit: MAX_PORTS_PER_NODE
            })
        );
        let inputs: Vec<PortSpec> = (0..33).map(|i| port(&format!("i{i}"), "n")).collect();
        let outputs: Vec<PortSpec> = (0..32).map(|i| port(&format!("o{i}"), "n")).collect();
        assert_eq!(
            editor.add_node(spec("ports2", [0.0, 0.0], [10.0, 10.0], inputs, outputs)),
            Err(EditorError::TooManyPorts {
                count: 65,
                limit: MAX_PORTS_PER_NODE
            })
        );
        assert_eq!(editor.node_count(), 0);
    }

    #[test]
    fn add_node_limit_nodes_and_links() {
        let mut editor = NodeEditor::new();
        for index in 0..MAX_NODES {
            editor
                .add_node(spec(
                    &format!("n{index}"),
                    [index as f32, 0.0],
                    [10.0, 10.0],
                    vec![],
                    vec![],
                ))
                .expect("within node limit");
        }
        assert_eq!(
            editor.add_node(spec("overflow", [0.0, 0.0], [10.0, 10.0], vec![], vec![])),
            Err(EditorError::TooManyNodes {
                count: MAX_NODES + 1,
                limit: MAX_NODES
            })
        );
        assert_eq!(editor.node_count(), MAX_NODES);

        let mut links = NodeEditor::new();
        let output_count = MAX_PORTS_PER_NODE;
        let input_count = MAX_PORTS_PER_NODE;
        let mut sources = Vec::new();
        for index in 0..output_count {
            let ports: Vec<PortSpec> = (0..output_count)
                .map(|p| port(&format!("o{p}"), "number"))
                .collect();
            sources.push(add(
                &mut links,
                &format!("s{index}"),
                [0.0, 0.0],
                [10.0, 10.0],
                vec![],
                ports,
            ));
        }
        let mut sinks = Vec::new();
        for index in 0..input_count {
            let ports: Vec<PortSpec> = (0..input_count)
                .map(|p| port(&format!("i{p}"), "number"))
                .collect();
            sinks.push(add(
                &mut links,
                &format!("t{index}"),
                [100.0, 0.0],
                [10.0, 10.0],
                ports,
                vec![],
            ));
        }
        for source in &sources {
            for sink in &sinks {
                links
                    .connect(output(*source, 0), input(*sink, 0))
                    .expect("link within limit");
            }
        }
        assert_eq!(links.link_count(), MAX_LINKS);
        assert_eq!(
            links.connect(output(sources[0], 0), input(sinks[0], 1)),
            Err(EditorError::TooManyLinks {
                count: MAX_LINKS + 1,
                limit: MAX_LINKS
            })
        );
        assert_eq!(links.link_count(), MAX_LINKS);
    }

    #[test]
    fn connect_errors_and_atomicity() {
        let mut editor = NodeEditor::new();
        let a = add(
            &mut editor,
            "A",
            [0.0, 0.0],
            [100.0, 80.0],
            vec![port("in", "number")],
            vec![port("num", "number"), port("txt", "text")],
        );
        let b = add(
            &mut editor,
            "B",
            [200.0, 0.0],
            [100.0, 80.0],
            vec![port("num", "number"), port("txt", "text")],
            vec![],
        );
        let missing = EditorNodeId::new(99);
        assert_eq!(
            editor.connect(input(a, 0), input(b, 0)),
            Err(EditorError::WrongDirection {
                port: input(a, 0),
                expected: PortDirection::Output
            })
        );
        assert_eq!(
            editor.connect(output(a, 0), output(a, 0)),
            Err(EditorError::WrongDirection {
                port: output(a, 0),
                expected: PortDirection::Input
            })
        );
        assert_eq!(
            editor.connect(output(missing, 0), input(b, 0)),
            Err(EditorError::UnknownNode(missing))
        );
        assert_eq!(
            editor.connect(output(a, 0), input(missing, 0)),
            Err(EditorError::UnknownNode(missing))
        );
        assert_eq!(
            editor.connect(output(a, 5), input(b, 0)),
            Err(EditorError::UnknownPort(output(a, 5)))
        );
        assert_eq!(
            editor.connect(output(a, 0), input(b, 5)),
            Err(EditorError::UnknownPort(input(b, 5)))
        );
        assert_eq!(
            editor.connect(output(a, 0), input(a, 0)),
            Err(EditorError::SelfConnection(a))
        );
        assert_eq!(
            editor.connect(output(a, 1), input(b, 0)),
            Err(EditorError::TypeMismatch {
                from: "text".to_string(),
                to: "number".to_string()
            })
        );
        assert_eq!(editor.link_count(), 0);

        let link = editor.connect(output(a, 0), input(b, 0)).expect("connect");
        assert_eq!(link.to_string(), "1");
        let stored = editor.link(link).expect("link");
        assert_eq!(stored.id(), link);
        assert_eq!(stored.from(), output(a, 0));
        assert_eq!(stored.to(), input(b, 0));
        assert_eq!(
            editor.link(LinkId::new(99)),
            Err(EditorError::UnknownLink(LinkId::new(99)))
        );
        assert_eq!(
            editor.connect(output(a, 0), input(b, 0)),
            Err(EditorError::DuplicateLink {
                from: output(a, 0),
                to: input(b, 0)
            })
        );
        assert_eq!(editor.link_count(), 1);
    }

    #[test]
    fn connect_cycle_disconnect_and_has_path() {
        let mut editor = NodeEditor::new();
        let a = add(
            &mut editor,
            "A",
            [0.0, 0.0],
            [100.0, 80.0],
            vec![port("in", "number")],
            vec![port("out", "number")],
        );
        let b = add(
            &mut editor,
            "B",
            [150.0, 0.0],
            [100.0, 80.0],
            vec![port("in", "number")],
            vec![port("out", "number")],
        );
        let c = add(
            &mut editor,
            "C",
            [300.0, 0.0],
            [100.0, 80.0],
            vec![port("in", "number")],
            vec![port("out", "number")],
        );
        let ab = editor.connect(output(a, 0), input(b, 0)).expect("ab");
        let bc = editor.connect(output(b, 0), input(c, 0)).expect("bc");
        assert_ne!(ab, bc);
        assert_eq!(editor.link_count(), 2);
        let before: Vec<EditorLink> = editor.links().copied().collect();
        assert_eq!(
            editor.connect(output(c, 0), input(a, 0)),
            Err(EditorError::CycleDetected)
        );
        assert_eq!(editor.links().copied().collect::<Vec<_>>(), before);
        assert_eq!(editor.link_count(), 2);

        assert_eq!(editor.has_path(a, c), Ok(true));
        assert_eq!(editor.has_path(a, b), Ok(true));
        assert_eq!(editor.has_path(c, a), Ok(false));
        assert_eq!(editor.has_path(a, a), Ok(true));
        assert_eq!(
            editor.has_path(a, EditorNodeId::new(99)),
            Err(EditorError::UnknownNode(EditorNodeId::new(99)))
        );
        assert_eq!(
            editor.has_path(EditorNodeId::new(99), a),
            Err(EditorError::UnknownNode(EditorNodeId::new(99)))
        );

        // Removing the middle link breaks the path and allows the reverse link.
        editor.select_only_link(ab).expect("select link");
        editor.disconnect(bc).expect("disconnect");
        assert_eq!(editor.link_count(), 1);
        assert_eq!(editor.has_path(a, c), Ok(false));
        assert_eq!(editor.disconnect(bc), Err(EditorError::UnknownLink(bc)));
        let ca = editor.connect(output(c, 0), input(a, 0)).expect("ca");
        assert_eq!(editor.link_count(), 2);
        assert_eq!(editor.has_path(c, a), Ok(true));
        assert_eq!(editor.has_path(a, c), Ok(false));
        assert_ne!(ca, bc);
    }

    #[test]
    fn camera_validation_pan_and_roundtrip() {
        let mut camera = EditorCamera::default();
        assert_eq!(camera.pan(), [0.0, 0.0]);
        assert_eq!(camera.zoom(), 1.0);
        assert_eq!(
            EditorCamera::new([f32::NAN, 0.0], 1.0),
            Err(EditorError::NonFinite)
        );
        assert_eq!(
            EditorCamera::new([0.0, 0.0], f32::INFINITY),
            Err(EditorError::NonFinite)
        );
        assert_eq!(
            EditorCamera::new([0.0, 0.0], 0.05),
            Err(EditorError::InvalidZoom)
        );
        assert_eq!(
            EditorCamera::new([0.0, 0.0], 9.0),
            Err(EditorError::InvalidZoom)
        );
        camera.set_pan([10.0, -5.0]).expect("pan");
        camera.set_zoom(2.0).expect("zoom");
        let transform = camera.transform().expect("transform");
        assert_eq!(transform.translation_xy(), [10.0, -5.0]);
        assert_eq!(transform.rotation_angle(), 0.0);
        assert_eq!(transform.scale_xy(), [2.0, 2.0]);
        assert_point_close(
            camera.world_to_screen([3.0, 4.0]).expect("world to screen"),
            [16.0, 3.0],
            EPS,
        );
        assert_point_close(
            camera
                .screen_to_world([16.0, 3.0])
                .expect("screen to world"),
            [3.0, 4.0],
            EPS,
        );
        for world in [[0.0, 0.0], [-12.5, 7.25], [100.0, -200.0], [0.125, 0.5]] {
            let screen = camera.world_to_screen(world).expect("forward");
            let back = camera.screen_to_world(screen).expect("back");
            assert_point_close(back, world, EPS);
        }
        assert_eq!(
            camera.world_to_screen([f32::NAN, 0.0]),
            Err(EditorError::NonFinite)
        );
        assert_eq!(
            camera.screen_to_world([0.0, f32::INFINITY]),
            Err(EditorError::NonFinite)
        );
        camera.set_pan([0.0, 0.0]).expect("reset pan");
        camera.set_zoom(MAX_ZOOM).expect("max zoom");
        assert_eq!(
            camera.world_to_screen([f32::MAX, 0.0]),
            Err(EditorError::NumericOverflow)
        );

        camera.set_zoom(0.5).expect("zoom");
        assert_eq!(camera.set_zoom(0.05), Err(EditorError::InvalidZoom));
        assert_eq!(camera.zoom(), 0.5);
        assert_eq!(camera.set_zoom(f32::NAN), Err(EditorError::NonFinite));
        assert_eq!(camera.zoom(), 0.5);
        assert_eq!(camera.zoom_by(100.0), Ok(MAX_ZOOM));
        assert_eq!(camera.zoom_by(0.0001), Ok(MIN_ZOOM));
        assert_eq!(camera.zoom_by(0.0), Err(EditorError::InvalidZoom));
        assert_eq!(camera.zoom_by(-2.0), Err(EditorError::InvalidZoom));
        assert_eq!(camera.zoom_by(f32::NAN), Err(EditorError::NonFinite));
        assert_eq!(camera.zoom(), MIN_ZOOM);

        camera.set_pan([1.0, 2.0]).expect("pan");
        camera.pan_by([5.0, -2.0]).expect("pan by");
        assert_eq!(camera.pan(), [6.0, 0.0]);
        assert_eq!(camera.pan_by([f32::NAN, 0.0]), Err(EditorError::NonFinite));
        assert_eq!(camera.pan(), [6.0, 0.0]);
        camera.set_pan([f32::MAX, 0.0]).expect("max pan");
        assert_eq!(
            camera.pan_by([f32::MAX, 0.0]),
            Err(EditorError::NumericOverflow)
        );
        assert_eq!(camera.pan(), [f32::MAX, 0.0]);
    }

    #[test]
    fn hit_node_topmost_boundaries_and_camera() {
        let mut editor = NodeEditor::new();
        let a = add(&mut editor, "A", [0.0, 0.0], [100.0, 100.0], vec![], vec![]);
        let b = add(
            &mut editor,
            "B",
            [50.0, 50.0],
            [100.0, 100.0],
            vec![],
            vec![],
        );
        assert_eq!(editor.hit_node([75.0, 75.0]), Some(b));
        assert_eq!(editor.hit_node([25.0, 25.0]), Some(a));
        assert_eq!(editor.hit_node([100.0, 25.0]), Some(a));
        assert_eq!(editor.hit_node([150.0, 150.0]), Some(b));
        assert_eq!(editor.hit_node([200.0, 200.0]), None);
        assert_eq!(editor.hit_node([f32::NAN, 0.0]), None);
        assert_eq!(editor.node_screen_rect(a), Ok(rect(0.0, 0.0, 100.0, 100.0)));

        editor.camera_mut().set_pan([10.0, 20.0]).expect("pan");
        editor.camera_mut().set_zoom(2.0).expect("zoom");
        assert_eq!(
            editor.node_screen_rect(a),
            Ok(rect(10.0, 20.0, 200.0, 200.0))
        );
        assert_eq!(editor.hit_node([10.0, 20.0]), Some(a));
        assert_eq!(editor.hit_node([9.9, 20.0]), None);
        assert_eq!(editor.hit_node([19.0, 29.0]), Some(a));
        assert_eq!(editor.hit_node([120.0, 120.0]), Some(b));
        // Screen point for B world corner (150, 150) -> pan + 2 * (150, 150).
        assert_eq!(editor.hit_node([310.0, 320.0]), Some(b));
        assert_eq!(editor.hit_node([320.0, 320.0]), None);
        assert_eq!(
            editor.node_screen_rect(EditorNodeId::new(99)),
            Err(EditorError::UnknownNode(EditorNodeId::new(99)))
        );
    }

    #[test]
    fn port_positions_and_hit_port_with_camera() {
        let mut editor = NodeEditor::new();
        let n = add(
            &mut editor,
            "N",
            [10.0, 20.0],
            [100.0, 60.0],
            vec![port("a", "number"), port("b", "number")],
            vec![port("out", "number")],
        );
        assert_point_close(
            editor.port_world_position(input(n, 0)).expect("in0"),
            [10.0, 40.0],
            1e-4,
        );
        assert_point_close(
            editor.port_world_position(input(n, 1)).expect("in1"),
            [10.0, 60.0],
            1e-4,
        );
        assert_point_close(
            editor.port_world_position(output(n, 0)).expect("out0"),
            [110.0, 50.0],
            1e-4,
        );
        assert_eq!(
            editor.port_world_position(input(n, 2)),
            Err(EditorError::UnknownPort(input(n, 2)))
        );
        assert_eq!(
            editor.port_world_position(output(EditorNodeId::new(99), 0)),
            Err(EditorError::UnknownNode(EditorNodeId::new(99)))
        );
        editor.camera_mut().set_pan([5.0, 7.0]).expect("pan");
        editor.camera_mut().set_zoom(2.0).expect("zoom");
        assert_point_close(
            editor
                .port_screen_position(input(n, 0))
                .expect("screen in0"),
            [25.0, 87.0],
            EPS,
        );
        assert_point_close(
            editor
                .port_screen_position(input(n, 1))
                .expect("screen in1"),
            [25.0, 127.0],
            EPS,
        );
        assert_point_close(
            editor
                .port_screen_position(output(n, 0))
                .expect("screen out0"),
            [225.0, 107.0],
            EPS,
        );
        assert_eq!(
            editor.port_screen_rect(input(n, 0), 4.0),
            Ok(rect(21.0, 83.0, 8.0, 8.0))
        );
        assert_eq!(
            editor.port_screen_rect(input(n, 0), f32::NAN),
            Err(EditorError::NonFinite)
        );
        assert_eq!(
            editor.port_screen_rect(input(n, 0), -1.0),
            Err(EditorError::InvalidSize)
        );

        assert_eq!(
            editor.hit_port([25.0, 87.0], DEFAULT_PORT_HIT_RADIUS),
            Some(input(n, 0))
        );
        assert_eq!(editor.hit_port([26.5, 87.0], 2.0), Some(input(n, 0)));
        assert_eq!(editor.hit_port([28.0, 87.0], 2.0), None);
        assert_eq!(editor.hit_port([25.0, 120.0], 20.0), Some(input(n, 1)));
        assert_eq!(editor.hit_port([225.0, 107.0], 3.0), Some(output(n, 0)));
        assert_eq!(editor.hit_port([25.0, 87.0], f32::NAN), None);
        assert_eq!(editor.hit_port([25.0, 87.0], -1.0), None);
        assert_eq!(editor.hit_port([f32::NAN, 87.0], 5.0), None);

        let m = add(
            &mut editor,
            "M",
            [10.0, 20.0],
            [100.0, 60.0],
            vec![port("single", "number")],
            vec![],
        );
        // M single input at world y = 20 + 60 * 1 / 2 = 50 -> screen (25, 107).
        assert_eq!(editor.hit_port([25.0, 107.0], 3.0), Some(input(m, 0)));
    }

    #[test]
    fn hit_link_curve_near_far_nearest_and_determinism() {
        let mut editor = NodeEditor::new();
        let a = add(
            &mut editor,
            "A",
            [0.0, 0.0],
            [100.0, 80.0],
            vec![],
            vec![port("out", "number")],
        );
        let b = add(
            &mut editor,
            "B",
            [300.0, 100.0],
            [100.0, 80.0],
            vec![port("in", "number")],
            vec![],
        );
        let c = add(
            &mut editor,
            "C",
            [300.0, 300.0],
            [100.0, 80.0],
            vec![port("in", "number")],
            vec![],
        );
        let ab = editor.connect(output(a, 0), input(b, 0)).expect("ab");
        let ac = editor.connect(output(a, 0), input(c, 0)).expect("ac");
        assert_ne!(ab, ac);
        // Link AB: p0=(100,40), p3=(300,140), c1=(200,40), c2=(200,140);
        // the curve passes through (200,90) at t=0.5.
        assert_eq!(editor.hit_link([200.0, 90.0], 0.5), Some(ab));
        assert_eq!(editor.hit_link([200.0, 95.0], 10.0), Some(ab));
        assert_eq!(editor.hit_link([50.0, 500.0], 5.0), None);
        assert_eq!(editor.hit_link([200.0, 90.0], f32::NAN), None);
        assert_eq!(editor.hit_link([200.0, 90.0], -1.0), None);
        assert_eq!(editor.hit_link([f32::NAN, 90.0], 5.0), None);
        // Link AC: p0=(100,40), p3=(300,340), c1=(200,40), c2=(200,340);
        // midpoint at t=0.5 is (200, 190).
        assert_eq!(editor.hit_link([200.0, 190.0], 0.5), Some(ac));
        // A point near AC is far from AB and vice versa.
        assert_eq!(editor.hit_link([200.0, 185.0], 8.0), Some(ac));
        let reference = editor.hit_link([200.0, 90.0], 1.0);
        assert_eq!(reference, Some(ab));
        for _ in 0..50 {
            assert_eq!(editor.hit_link([200.0, 90.0], 1.0), reference);
        }
        // Camera-aware screen hit-test.
        editor.camera_mut().set_pan([10.0, 20.0]).expect("pan");
        editor.camera_mut().set_zoom(2.0).expect("zoom");
        // World curve midpoint (200,90) -> screen (410, 200).
        assert_eq!(editor.hit_link([410.0, 200.0], 1.0), Some(ab));
        assert_eq!(editor.hit_link([200.0, 90.0], 1.0), None);
    }

    #[test]
    fn hit_link_tie_prefers_smaller_link_id() {
        let mut editor = NodeEditor::new();
        let a = add(
            &mut editor,
            "A",
            [0.0, 0.0],
            [100.0, 80.0],
            vec![],
            vec![port("out", "number")],
        );
        let b = add(
            &mut editor,
            "B",
            [300.0, 100.0],
            [100.0, 80.0],
            vec![port("in", "number")],
            vec![],
        );
        let a2 = add(
            &mut editor,
            "A2",
            [0.0, 0.0],
            [100.0, 80.0],
            vec![],
            vec![port("out", "number")],
        );
        let b2 = add(
            &mut editor,
            "B2",
            [300.0, 100.0],
            [100.0, 80.0],
            vec![port("in", "number")],
            vec![],
        );
        let first = editor.connect(output(a, 0), input(b, 0)).expect("first");
        let second = editor.connect(output(a2, 0), input(b2, 0)).expect("second");
        assert!(first < second);
        let hit = editor.hit_link([200.0, 90.0], 1.0);
        assert_eq!(hit, Some(first));
        for _ in 0..20 {
            assert_eq!(editor.hit_link([200.0, 90.0], 1.0), Some(first));
        }
    }

    #[test]
    fn node_drag_capture_offset_and_errors() {
        let mut editor = NodeEditor::new();
        let a = add(
            &mut editor,
            "A",
            [100.0, 50.0],
            [80.0, 60.0],
            vec![],
            vec![],
        );
        assert_eq!(editor.end_node_drag(), Err(EditorError::NoActiveDrag));
        assert_eq!(
            editor.update_node_drag([0.0, 0.0]),
            Err(EditorError::NoActiveDrag)
        );
        assert_eq!(
            editor.begin_node_drag(EditorNodeId::new(99), [0.0, 0.0]),
            Err(EditorError::UnknownNode(EditorNodeId::new(99)))
        );
        assert_eq!(
            editor.begin_node_drag(a, [f32::NAN, 0.0]),
            Err(EditorError::NonFinite)
        );
        assert_eq!(
            editor.update_node_drag([0.0, 0.0]),
            Err(EditorError::NoActiveDrag)
        );

        editor.begin_node_drag(a, [110.0, 55.0]).expect("begin");
        editor.update_node_drag([130.0, 75.0]).expect("update");
        assert_eq!(editor.node(a).expect("node").position(), [120.0, 70.0]);
        assert_eq!(
            editor.update_node_drag([f32::INFINITY, 0.0]),
            Err(EditorError::NonFinite)
        );
        assert_eq!(editor.node(a).expect("node").position(), [120.0, 70.0]);
        editor.update_node_drag([90.0, 40.0]).expect("update back");
        assert_eq!(editor.node(a).expect("node").position(), [80.0, 35.0]);
        assert_eq!(editor.end_node_drag(), Ok(Some(a)));
        assert_eq!(editor.end_node_drag(), Err(EditorError::NoActiveDrag));
        assert_eq!(editor.node(a).expect("node").position(), [80.0, 35.0]);

        // Position updates validate finiteness, bounds, and node existence.
        assert_eq!(
            editor.set_node_position(a, [f32::NAN, 0.0]),
            Err(EditorError::NonFinite)
        );
        assert_eq!(
            editor.set_node_position(EditorNodeId::new(99), [0.0, 0.0]),
            Err(EditorError::UnknownNode(EditorNodeId::new(99)))
        );
        assert_eq!(editor.node(a).expect("node").position(), [80.0, 35.0]);
        let huge = add(
            &mut editor,
            "Huge",
            [0.0, 0.0],
            [f32::MAX, 60.0],
            vec![],
            vec![],
        );
        assert_eq!(
            editor.set_node_position(huge, [f32::MAX, 0.0]),
            Err(EditorError::NumericOverflow)
        );
        assert_eq!(editor.node(huge).expect("node").position(), [0.0, 0.0]);
        editor.set_node_position(a, [5.0, 6.0]).expect("set");
        assert_eq!(editor.node(a).expect("node").position(), [5.0, 6.0]);
        editor
            .begin_node_drag(a, [5.0, 6.0])
            .expect("begin at corner");
        assert_eq!(editor.update_node_drag([20.0, 30.0]), Ok(()));
        assert_eq!(editor.node(a).expect("node").position(), [20.0, 30.0]);
        assert_eq!(editor.end_node_drag(), Ok(Some(a)));
        editor.begin_node_drag(huge, [0.0, 0.0]).expect("drag huge");
        assert_eq!(
            editor.update_node_drag([f32::MAX, 0.0]),
            Err(EditorError::NumericOverflow)
        );
        assert_eq!(editor.node(huge).expect("node").position(), [0.0, 0.0]);
        assert_eq!(editor.end_node_drag(), Ok(Some(huge)));
    }

    #[test]
    fn marquee_selection_policy_and_camera() {
        let mut editor = NodeEditor::new();
        let a = add(&mut editor, "A", [0.0, 0.0], [100.0, 100.0], vec![], vec![]);
        let b = add(
            &mut editor,
            "B",
            [200.0, 0.0],
            [100.0, 100.0],
            vec![],
            vec![],
        );
        let c = add(
            &mut editor,
            "C",
            [0.0, 200.0],
            [100.0, 100.0],
            vec![],
            vec![],
        );
        assert_eq!(editor.end_marquee(), Err(EditorError::NoActiveDrag));
        assert_eq!(
            editor.update_marquee([0.0, 0.0]),
            Err(EditorError::NoActiveDrag)
        );
        assert_eq!(
            editor.begin_marquee([f32::NAN, 0.0]),
            Err(EditorError::NonFinite)
        );

        editor.begin_marquee([50.0, 50.0]).expect("begin");
        assert_eq!(editor.marquee_rect(), Some(rect(50.0, 50.0, 0.0, 0.0)));
        assert!(editor.selected_nodes().is_empty());
        editor.update_marquee([250.0, 150.0]).expect("update");
        assert_eq!(editor.marquee_rect(), Some(rect(50.0, 50.0, 200.0, 100.0)));
        assert_eq!(
            editor.selected_nodes().iter().copied().collect::<Vec<_>>(),
            vec![a, b]
        );
        assert_eq!(editor.end_marquee(), Ok(vec![a, b]));
        assert_eq!(editor.marquee_rect(), None);
        assert_eq!(editor.selected_nodes().len(), 2);
        assert_eq!(editor.end_marquee(), Err(EditorError::NoActiveDrag));

        // Inclusive touching edges: marquee x in [100, 200] touches A and B.
        editor.begin_marquee([200.0, 100.0]).expect("begin");
        editor.update_marquee([100.0, 0.0]).expect("reverse update");
        assert_eq!(editor.marquee_rect(), Some(rect(100.0, 0.0, 100.0, 100.0)));
        assert_eq!(
            editor.selected_nodes().iter().copied().collect::<Vec<_>>(),
            vec![a, b]
        );
        assert_eq!(editor.end_marquee(), Ok(vec![a, b]));

        // Degenerate marquee selects nothing.
        editor.begin_marquee([50.0, 50.0]).expect("begin");
        editor.update_marquee([50.0, 150.0]).expect("vertical only");
        assert!(editor.selected_nodes().is_empty());
        assert_eq!(editor.end_marquee(), Ok(vec![]));

        // Marquee in empty space clears the selection.
        editor.select_only_node(a).expect("select");
        editor.begin_marquee([400.0, 400.0]).expect("begin");
        editor.update_marquee([500.0, 500.0]).expect("update");
        assert!(editor.selected_nodes().is_empty());
        assert_eq!(editor.end_marquee(), Ok(vec![]));

        // Camera pan/zoom maps screen marquee to world selection.
        editor.camera_mut().set_pan([10.0, 20.0]).expect("pan");
        editor.camera_mut().set_zoom(2.0).expect("zoom");
        editor.begin_marquee([0.0, 0.0]).expect("begin");
        editor.update_marquee([220.0, 230.0]).expect("update");
        assert_eq!(
            editor.selected_nodes().iter().copied().collect::<Vec<_>>(),
            vec![a]
        );
        assert_eq!(editor.end_marquee(), Ok(vec![a]));
        assert!(editor.selected_nodes().iter().all(|id| *id != c));

        // Erroneous update leaves marquee and selection unchanged.
        editor.begin_marquee([50.0, 50.0]).expect("begin");
        editor.update_marquee([250.0, 150.0]).expect("update");
        let before_rect = editor.marquee_rect();
        let before_selection: Vec<EditorNodeId> = editor.selected_nodes().iter().copied().collect();
        assert_eq!(
            editor.update_marquee([f32::NAN, 0.0]),
            Err(EditorError::NonFinite)
        );
        assert_eq!(editor.marquee_rect(), before_rect);
        assert_eq!(
            editor.selected_nodes().iter().copied().collect::<Vec<_>>(),
            before_selection
        );
    }

    #[test]
    fn link_drag_create_preview_and_cancel() {
        let mut editor = NodeEditor::new();
        let a = add(
            &mut editor,
            "A",
            [0.0, 0.0],
            [100.0, 80.0],
            vec![port("in", "number")],
            vec![port("out", "number")],
        );
        let b = add(
            &mut editor,
            "B",
            [300.0, 0.0],
            [100.0, 80.0],
            vec![port("in", "number")],
            vec![port("out", "number")],
        );
        assert_eq!(editor.link_drag_preview(), None);
        assert_eq!(editor.end_link_drag(None), Err(EditorError::NoActiveDrag));
        assert_eq!(
            editor.update_link_drag([0.0, 0.0]),
            Err(EditorError::NoActiveDrag)
        );
        assert_eq!(
            editor.begin_link_drag(input(a, 0), [0.0, 0.0]),
            Err(EditorError::WrongDirection {
                port: input(a, 0),
                expected: PortDirection::Output
            })
        );
        assert_eq!(
            editor.begin_link_drag(output(EditorNodeId::new(99), 0), [0.0, 0.0]),
            Err(EditorError::UnknownNode(EditorNodeId::new(99)))
        );
        assert_eq!(
            editor.begin_link_drag(output(a, 5), [0.0, 0.0]),
            Err(EditorError::UnknownPort(output(a, 5)))
        );
        assert_eq!(
            editor.begin_link_drag(output(a, 0), [f32::NAN, 0.0]),
            Err(EditorError::NonFinite)
        );

        editor
            .begin_link_drag(output(a, 0), [150.0, 50.0])
            .expect("begin");
        assert_eq!(
            editor.link_drag_preview(),
            Some((output(a, 0), [150.0, 50.0]))
        );
        editor.update_link_drag([180.0, 60.0]).expect("update");
        assert_eq!(
            editor.link_drag_preview(),
            Some((output(a, 0), [180.0, 60.0]))
        );
        assert_eq!(
            editor.update_link_drag([f32::INFINITY, 0.0]),
            Err(EditorError::NonFinite)
        );
        assert_eq!(
            editor.link_drag_preview(),
            Some((output(a, 0), [180.0, 60.0]))
        );
        let ab = editor
            .end_link_drag(Some(input(b, 0)))
            .expect("create")
            .expect("link id");
        assert_eq!(ab.get(), 1);
        assert_eq!(editor.link_count(), 1);
        assert_eq!(editor.link_drag_preview(), None);

        // Cancel and release in empty space.
        editor
            .begin_link_drag(output(a, 0), [200.0, 200.0])
            .expect("begin");
        assert!(editor.cancel_link_drag());
        assert!(!editor.cancel_link_drag());
        assert_eq!(editor.link_drag_preview(), None);
        editor
            .begin_link_drag(output(a, 0), [200.0, 200.0])
            .expect("begin");
        assert_eq!(editor.end_link_drag(None), Ok(None));
        assert_eq!(editor.link_count(), 1);
        assert_eq!(editor.link(ab).expect("link").from(), output(a, 0));
    }

    #[test]
    fn link_drag_invalid_targets_preserve_drag_without_mutation() {
        let mut editor = NodeEditor::new();
        let a = add(
            &mut editor,
            "A",
            [0.0, 0.0],
            [100.0, 80.0],
            vec![port("in", "number")],
            vec![port("out", "number")],
        );
        let b = add(
            &mut editor,
            "B",
            [300.0, 0.0],
            [100.0, 80.0],
            vec![port("in", "number")],
            vec![port("out", "number")],
        );
        let c = add(
            &mut editor,
            "C",
            [300.0, 200.0],
            [100.0, 80.0],
            vec![port("in", "text")],
            vec![],
        );
        editor.connect(output(a, 0), input(b, 0)).expect("a->b");

        editor
            .begin_link_drag(output(a, 0), [200.0, 200.0])
            .expect("begin");
        let preview = editor.link_drag_preview().expect("preview");
        assert_eq!(
            editor.end_link_drag(Some(output(b, 0))),
            Err(EditorError::WrongDirection {
                port: output(b, 0),
                expected: PortDirection::Input
            })
        );
        assert_eq!(editor.link_drag_preview(), Some(preview));
        assert_eq!(editor.link_count(), 1);

        assert_eq!(
            editor.end_link_drag(Some(input(c, 0))),
            Err(EditorError::TypeMismatch {
                from: "number".to_string(),
                to: "text".to_string()
            })
        );
        assert_eq!(editor.link_drag_preview(), Some(preview));
        assert_eq!(editor.link_count(), 1);

        assert_eq!(
            editor.end_link_drag(Some(input(a, 0))),
            Err(EditorError::SelfConnection(a))
        );
        assert_eq!(editor.link_drag_preview(), Some(preview));
        assert_eq!(editor.link_count(), 1);

        assert_eq!(
            editor.end_link_drag(Some(input(b, 7))),
            Err(EditorError::UnknownPort(input(b, 7)))
        );
        assert_eq!(editor.link_drag_preview(), Some(preview));

        assert_eq!(
            editor.end_link_drag(Some(input(b, 0))),
            Err(EditorError::DuplicateLink {
                from: output(a, 0),
                to: input(b, 0),
            })
        );
        assert_eq!(editor.link_drag_preview(), Some(preview));
        assert_eq!(editor.link_count(), 1);

        // Cancel is the explicit way to drop a failed/aborted drag.
        assert_eq!(editor.end_link_drag(None), Ok(None));
        assert_eq!(editor.link_drag_preview(), None);
        assert_eq!(editor.link_count(), 1);

        // A->B exists; dragging B output back to A input must detect the cycle but keep drag.
        editor
            .begin_link_drag(output(b, 0), [200.0, 200.0])
            .expect("begin");
        let preview_b = editor.link_drag_preview().expect("preview b");
        assert_eq!(
            editor.end_link_drag(Some(input(a, 0))),
            Err(EditorError::CycleDetected)
        );
        assert_eq!(editor.link_drag_preview(), Some(preview_b));
        assert_eq!(editor.link_count(), 1);
        assert_eq!(editor.end_link_drag(None), Ok(None));
    }

    #[test]
    fn minimap_empty_bbox_mapping_and_determinism() {
        let mut editor = NodeEditor::new();
        assert_eq!(editor.minimap(rect(0.0, 0.0, 100.0, 100.0)), Ok(vec![]));
        assert_eq!(
            editor.minimap(rect(0.0, 0.0, 0.0, 100.0)),
            Err(EditorError::InvalidSize)
        );
        let negative_mapping = Rect {
            min: Vec2::new(0.0, 0.0),
            max: Vec2::new(100.0, -1.0),
        };
        assert_eq!(
            editor.minimap(negative_mapping),
            Err(EditorError::InvalidSize)
        );
        let nan_mapping = Rect {
            min: Vec2::new(f32::NAN, 0.0),
            max: Vec2::new(100.0, 100.0),
        };
        assert_eq!(editor.minimap(nan_mapping), Err(EditorError::NonFinite));

        let a = add(&mut editor, "A", [0.0, 0.0], [100.0, 50.0], vec![], vec![]);
        let b = add(
            &mut editor,
            "B",
            [200.0, 100.0],
            [100.0, 50.0],
            vec![],
            vec![],
        );
        let mapping = rect(10.0, 20.0, 100.0, 100.0);
        let projected = editor.minimap(mapping).expect("minimap");
        assert_eq!(projected.len(), 2);
        assert_eq!(projected[0].node, a);
        assert_eq!(projected[1].node, b);
        for item in &projected {
            assert!(item.rect.min.x >= mapping.min.x - EPS);
            assert!(item.rect.min.y >= mapping.min.y - EPS);
            assert!(item.rect.max.x <= mapping.max.x + EPS);
            assert!(item.rect.max.y <= mapping.max.y + EPS);
            assert!(item.rect.width() > 0.0);
            assert!(item.rect.height() > 0.0);
        }
        // World bbox 300x150 in 100x100 mapping with 2% padding -> scale 0.32,
        // centered vertically.
        let expected_a = rect(12.0, 46.0, 32.0, 16.0);
        let expected_b = rect(76.0, 78.0, 32.0, 16.0);
        assert_point_close(
            [projected[0].rect.min.x, projected[0].rect.min.y],
            [expected_a.min.x, expected_a.min.y],
            EPS,
        );
        assert_point_close(
            [projected[0].rect.max.x, projected[0].rect.max.y],
            [expected_a.max.x, expected_a.max.y],
            EPS,
        );
        assert_point_close(
            [projected[1].rect.min.x, projected[1].rect.min.y],
            [expected_b.min.x, expected_b.min.y],
            EPS,
        );
        assert_point_close(
            [projected[1].rect.max.x, projected[1].rect.max.y],
            [expected_b.max.x, expected_b.max.y],
            EPS,
        );
        // Aspect ratio preserved per node.
        let ratio = projected[0].rect.width() / projected[0].rect.height();
        assert_close(ratio, 2.0, EPS);
        // Deterministic and independent of the camera.
        assert_eq!(editor.minimap(mapping), Ok(projected.clone()));
        editor.camera_mut().set_pan([123.0, -45.0]).expect("pan");
        editor.camera_mut().set_zoom(3.0).expect("zoom");
        assert_eq!(editor.minimap(mapping), Ok(projected));
        // Wide mapping: aspect still preserved and everything stays inside.
        let wide = rect(0.0, 0.0, 400.0, 100.0);
        let wide_projection = editor.minimap(wide).expect("wide minimap");
        for item in &wide_projection {
            assert!(item.rect.min.x >= wide.min.x - EPS);
            assert!(item.rect.max.x <= wide.max.x + EPS);
            assert!(item.rect.min.y >= wide.min.y - EPS);
            assert!(item.rect.max.y <= wide.max.y + EPS);
        }
        let ratio2 = wide_projection[0].rect.width() / wide_projection[0].rect.height();
        assert_close(ratio2, 2.0, EPS);
    }

    #[test]
    fn selection_helpers_and_errors() {
        let mut editor = NodeEditor::new();
        let a = add(
            &mut editor,
            "A",
            [0.0, 0.0],
            [50.0, 50.0],
            vec![port("i", "n")],
            vec![port("o", "n")],
        );
        let b = add(
            &mut editor,
            "B",
            [100.0, 0.0],
            [50.0, 50.0],
            vec![port("i", "n")],
            vec![],
        );
        assert_eq!(
            editor.select_only_node(EditorNodeId::new(9)),
            Err(EditorError::UnknownNode(EditorNodeId::new(9)))
        );
        let link = editor.connect(output(a, 0), input(b, 0)).expect("link");
        assert_eq!(
            editor.select_only_link(LinkId::new(9)),
            Err(EditorError::UnknownLink(LinkId::new(9)))
        );
        assert_eq!(
            editor.toggle_node_selection(EditorNodeId::new(9)),
            Err(EditorError::UnknownNode(EditorNodeId::new(9)))
        );
        assert_eq!(
            editor.toggle_link_selection(LinkId::new(9)),
            Err(EditorError::UnknownLink(LinkId::new(9)))
        );
        editor.select_only_link(link).expect("select link");
        assert!(editor.selected_nodes().is_empty());
        assert!(editor.selected_links().contains(&link));
        editor.select_only_node(a).expect("select a");
        assert!(editor.selected_links().is_empty());
        assert!(editor.selected_nodes().contains(&a));
        editor.toggle_node_selection(b).expect("toggle b");
        assert_eq!(editor.selected_nodes().len(), 2);
        editor.toggle_node_selection(a).expect("toggle a off");
        assert_eq!(
            editor.selected_nodes().iter().copied().collect::<Vec<_>>(),
            vec![b]
        );
        editor.toggle_link_selection(link).expect("toggle link");
        assert!(editor.selected_links().contains(&link));
        editor.toggle_link_selection(link).expect("toggle link off");
        assert!(editor.selected_links().is_empty());
        editor.clear_selection();
        assert!(editor.selected_nodes().is_empty());
        assert!(editor.selected_links().is_empty());
        // Removing a node drops its selected links.
        editor.select_only_link(link).expect("select link");
        editor.remove_node(b).expect("remove b");
        assert!(editor.selected_links().is_empty());
    }

    #[test]
    fn errors_display_source_and_from_ga() {
        let errors = vec![
            EditorError::UnknownNode(EditorNodeId::new(1)),
            EditorError::UnknownLink(LinkId::new(2)),
            EditorError::UnknownPort(input(EditorNodeId::new(3), 4)),
            EditorError::WrongDirection {
                port: input(EditorNodeId::new(3), 4),
                expected: PortDirection::Output,
            },
            EditorError::TypeMismatch {
                from: "a".to_string(),
                to: "b".to_string(),
            },
            EditorError::DuplicateLink {
                from: output(EditorNodeId::new(1), 0),
                to: input(EditorNodeId::new(2), 0),
            },
            EditorError::SelfConnection(EditorNodeId::new(1)),
            EditorError::CycleDetected,
            EditorError::TooManyNodes { count: 2, limit: 1 },
            EditorError::TooManyLinks { count: 2, limit: 1 },
            EditorError::TooManyPorts { count: 2, limit: 1 },
            EditorError::InvalidSize,
            EditorError::NonFinite,
            EditorError::InvalidZoom,
            EditorError::NoActiveDrag,
            EditorError::NumericOverflow,
            EditorError::EmptyString { field: "name" },
            EditorError::StringTooLong {
                field: "name",
                len: 300,
                limit: 256,
            },
            EditorError::AllocationFailed,
            EditorError::Ga(UiGaError::NonFinite),
        ];
        for error in &errors {
            let text = error.to_string();
            assert!(!text.is_empty());
            if matches!(error, EditorError::Ga(_)) {
                assert!(error.source().is_some());
            } else {
                assert!(error.source().is_none());
            }
            let dynamic: &dyn Error = error;
            assert_eq!(dynamic.to_string(), text);
        }
        assert_eq!(
            EditorError::from(UiGaError::NonFinite),
            EditorError::NonFinite
        );
        assert_eq!(
            EditorError::from(UiGaError::InvalidSize),
            EditorError::InvalidSize
        );
        assert_eq!(
            EditorError::from(UiGaError::InvalidScale),
            EditorError::InvalidZoom
        );
        assert_eq!(
            EditorError::from(UiGaError::NumericOverflow),
            EditorError::NumericOverflow
        );
        assert_eq!(
            EditorError::from(UiGaError::InvalidTransform),
            EditorError::Ga(UiGaError::InvalidTransform)
        );
    }

    #[test]
    fn deterministic_sequences_produce_equal_editors() {
        fn build() -> NodeEditor {
            let mut editor = NodeEditor::new();
            let a = add(
                &mut editor,
                "A",
                [10.0, 20.0],
                [120.0, 80.0],
                vec![port("in", "number")],
                vec![port("out", "number")],
            );
            let b = add(
                &mut editor,
                "B",
                [300.0, 120.0],
                [120.0, 80.0],
                vec![port("in", "number")],
                vec![],
            );
            let link = editor.connect(output(a, 0), input(b, 0)).expect("link");
            editor.select_only_node(a).expect("select");
            editor.camera_mut().set_pan([5.0, -3.0]).expect("pan");
            editor.camera_mut().set_zoom(1.5).expect("zoom");
            editor.begin_node_drag(a, [20.0, 25.0]).expect("drag");
            editor.update_node_drag([25.0, 30.0]).expect("move");
            let _ = editor.end_node_drag();
            editor.begin_marquee([0.0, 0.0]).expect("marquee");
            editor.update_marquee([500.0, 300.0]).expect("rect");
            let _ = editor.end_marquee();
            assert!(editor.selected_links().is_empty());
            assert!(!editor.selected_nodes().is_empty());
            editor.select_only_link(link).expect("select link");
            editor
        }
        let first = build();
        let second = build();
        assert_eq!(first, second);
        assert_eq!(
            first.minimap(rect(0.0, 0.0, 200.0, 200.0)),
            second.minimap(rect(0.0, 0.0, 200.0, 200.0))
        );
    }

    #[test]
    fn library_source_has_no_forbidden_patterns() {
        let source = include_str!("ui_node_editor.rs");
        let production = source
            .split_once("#[cfg(test)]")
            .map_or(source, |(before, _)| before);
        for pattern in ["unwrap(", "expect(", "panic!", "#[allow", "unsafe"] {
            assert!(
                !production.contains(pattern),
                "forbidden pattern {pattern} in library code"
            );
        }
    }
}

#[cfg(test)]
mod draw_list_tests {
    use super::*;

    fn sample_editor() -> NodeEditor {
        let mut editor = NodeEditor::new();
        let number = editor
            .add_node(NodeSpec::new(
                "Number",
                [20.0, 20.0],
                [160.0, 80.0],
                vec![],
                vec![PortSpec::new("value", "number")],
            ))
            .unwrap();
        let gain = editor
            .add_node(NodeSpec::new(
                "Gain",
                [240.0, 20.0],
                [160.0, 90.0],
                vec![PortSpec::new("input", "number")],
                vec![PortSpec::new("output", "number")],
            ))
            .unwrap();
        let from = PortRef {
            node: number,
            port: 0,
            direction: PortDirection::Output,
        };
        let to = PortRef {
            node: gain,
            port: 0,
            direction: PortDirection::Input,
        };
        editor.connect(from, to).unwrap();
        editor
    }

    #[test]
    fn build_draw_list_emits_batches_and_validates_inputs() {
        let editor = sample_editor();
        let viewport = Rect::new(Vec2::new(0.0, 0.0), Vec2::new(640.0, 420.0)).unwrap();
        let list = editor.build_draw_list(viewport, 1.0).unwrap();
        assert!(!list.is_empty());
        assert!(list.validate().is_ok());
        assert!(list.batches.iter().all(|batch| batch.atlas_id == 0));
        assert!(list
            .batches
            .iter()
            .all(|batch| batch.shader == UiShader::Rect));
        assert!(list.textures.is_empty());

        let zero = Rect::new(Vec2::new(0.0, 0.0), Vec2::new(0.0, 0.0)).unwrap();
        assert!(editor.build_draw_list(zero, 1.0).unwrap().is_empty());
        assert_eq!(
            editor.build_draw_list(viewport, 0.0).unwrap_err(),
            EditorError::InvalidSize
        );
        assert_eq!(
            editor.build_draw_list(viewport, f32::NAN).unwrap_err(),
            EditorError::NonFinite
        );
    }

    #[test]
    fn build_draw_list_offsets_geometry_by_viewport_origin_and_scales_ppp() {
        let editor = sample_editor();
        let origin = Rect::new(Vec2::new(100.0, 50.0), Vec2::new(740.0, 470.0)).unwrap();
        let shifted = editor.build_draw_list(origin, 1.0).unwrap();
        let local = editor
            .build_draw_list(
                Rect::new(Vec2::new(0.0, 0.0), Vec2::new(640.0, 420.0)).unwrap(),
                1.0,
            )
            .unwrap();
        let min_shifted = shifted
            .batches
            .iter()
            .flat_map(|batch| batch.vertices.iter())
            .map(|vertex| vertex.pos.x)
            .fold(f32::INFINITY, f32::min);
        assert!(min_shifted >= 100.0);

        let scaled = editor
            .build_draw_list(
                Rect::new(Vec2::new(0.0, 0.0), Vec2::new(640.0, 420.0)).unwrap(),
                2.0,
            )
            .unwrap();
        let max_local = local
            .batches
            .iter()
            .flat_map(|batch| batch.vertices.iter())
            .map(|vertex| vertex.pos.x)
            .fold(0.0_f32, f32::max);
        let max_scaled = scaled
            .batches
            .iter()
            .flat_map(|batch| batch.vertices.iter())
            .map(|vertex| vertex.pos.x)
            .fold(0.0_f32, f32::max);
        assert!((max_scaled - max_local * 2.0).abs() <= 2.0);
        for batch in &scaled.batches {
            if let Some(scissor) = batch.scissor {
                let rect = scissor.rect();
                assert!(rect.max.x <= 1280.0 + 1e-3);
                assert!(rect.max.y <= 840.0 + 1e-3);
            }
        }
    }

    #[test]
    fn build_draw_list_renders_marquee_link_drag_and_minimap_without_panicking() {
        let mut editor = sample_editor();
        let viewport = Rect::new(Vec2::new(10.0, 20.0), Vec2::new(650.0, 440.0)).unwrap();
        let baseline = editor.build_draw_list(viewport, 1.0).unwrap();
        let baseline_vertices = baseline.total_vertices();

        editor.begin_marquee([30.0, 30.0]).unwrap();
        editor.update_marquee([500.0, 300.0]).unwrap();
        let with_marquee = editor.build_draw_list(viewport, 1.0).unwrap();
        assert!(with_marquee.total_vertices() > baseline_vertices);
        editor.end_marquee().unwrap();

        let output = PortRef {
            node: EditorNodeId::new(1),
            port: 0,
            direction: PortDirection::Output,
        };
        editor.begin_link_drag(output, [40.0, 40.0]).unwrap();
        editor.update_link_drag([200.0, 160.0]).unwrap();
        let with_link = editor.build_draw_list(viewport, 1.0).unwrap();
        assert!(with_link.total_vertices() > baseline_vertices);
        editor.cancel_link_drag();

        let empty = NodeEditor::new();
        let empty_list = empty.build_draw_list(viewport, 1.0).unwrap();
        assert!(!empty_list.is_empty());
    }
}
