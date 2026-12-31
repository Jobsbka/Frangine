//! Retained HUD tree: generational node arena, deterministic layout, hit testing, JSON.
//!
//! The module is a pure, headless state model for game HUDs and menus. It owns no
//! renderer or platform state; frontends consume [`HudTree::layout`] placements or
//! [`HudTree::to_draw_list`] and feed input back through [`HudTree::hit_test`].
//!
//! # Arena and tree invariants
//! - Nodes live in a generational arena. [`HudNodeId`] pairs a slot index with a
//!   generation; removing a node bumps the slot generation, so every old id becomes
//!   stale (`HudError::StaleNode`) while the slot can be reused for a new node with a
//!   distinct id. Out-of-range ids report `HudError::UnknownNode`.
//! - Live node count is bounded by [`MAX_NODES`]; children per node by
//!   [`MAX_CHILDREN`]; nesting depth by [`MAX_DEPTH`] (roots are depth 0, a child of a
//!   node at depth `d` has depth `d + 1`); text length by [`MAX_TEXT_BYTES`] UTF-8
//!   bytes.
//! - Only `Row` and `Column` nodes may have children. Adding a child to an anchor
//!   node, or switching a node with children to `HudLayout::Anchor`, fails with
//!   `HudError::InvalidLayout`.
//! - Every mutation validates all inputs and limits before changing state; failed
//!   operations leave the tree untouched. [`HudTree::remove_node`] recursively
//!   removes the whole subtree and frees its slots.
//!
//! # Layout policy
//! Layout is deterministic: roots are visited in creation order, children in
//! insertion order (depth-first pre-order). Hidden nodes and their entire subtrees
//! are skipped and produce no placement. All geometry is logical pixels; coordinates
//! are not clamped to the viewport.
//!
//! - [`HudLayout::Anchor`] places a root relative to the viewport:
//!   `Start = 0`, `Center = (viewport - size) / 2`, `End = viewport - size`, then
//!   `offset` is added. The result may extend outside the viewport but must remain
//!   finite and have non-negative size. Inside a `Row`/`Column` parent an anchor
//!   child contributes only its fixed `size`; its alignment and offset are ignored.
//! - [`HudLayout::Row`] and [`HudLayout::Column`] are flex-like containers without
//!   wrapping, growth, or cross-axis alignment in this increment. A root container
//!   occupies the whole viewport. Inside a parent container, an anchor child keeps
//!   its fixed size while a nested container child receives an equal share of the
//!   remaining main-axis extent and the full cross-axis content extent. Children are
//!   placed from the content-box start (container min plus `padding`) with `gap`
//!   between visible children. `padding` must fit the container, fixed main-axis and
//!   cross-axis sizes must fit the content box, and the remaining main-axis extent
//!   must be non-negative; otherwise layout fails with `HudError::InvalidSize`.
//! - Viewports must be finite ordered rectangles with finite width and height;
//!   otherwise layout fails with `HudError::InvalidRect`. Degenerate zero-size
//!   viewports are accepted when the content fits.
//! - Placements are returned in paint order: ascending `z`, stable for equal `z`
//!   (ties keep traversal order, where a later item is painted above an earlier one).
//! - [`HudTree::hit_test`] returns the topmost interactive placement containing the
//!   point (edges inclusive) in reverse paint order. Points outside the viewport
//!   return `None`. Non-finite points fail with `HudError::NonFinite`.
//!
//! # JSON schema 1
//! Trees serialize through [`crate::json`] as a flat node list with temporary ids:
//! ```json
//! {
//!   "schema": 1,
//!   "nodes": [
//!     {
//!       "id": 1,
//!       "parent": null,
//!       "visible": true,
//!       "layout": {
//!         "kind": "anchor",
//!         "horizontal": "start",
//!         "vertical": "start",
//!         "offset": [10.0, 20.0],
//!         "size": [100.0, 40.0]
//!       },
//!       "style": {
//!         "background": "#000000FF",
//!         "text_color": "#FFFFFFFF",
//!         "padding": 4.0,
//!         "border_color": null,
//!         "border_width": 0.0
//!       },
//!       "text": "Score",
//!       "interactive": false,
//!       "z": 0
//!     }
//!   ]
//! }
//! ```
//! - `nodes` is emitted depth-first pre-order (root order, then children order).
//!   Parsing accepts any record order, but rejects duplicate ids, missing parents,
//!   parent cycles, excessive depth/children/nodes, non-integer or out-of-range
//!   numbers, negative sizes/paddings, unknown keys/kinds, wrong types, and invalid
//!   colors. Loading builds a fresh tree transactionally; an error exposes no partial
//!   state. After loading, node ids are allocated fresh in pre-order while structure
//!   and ordering are preserved.
//! - Layout kinds are `"anchor"` with exactly `horizontal`, `vertical`, `offset`,
//!   `size`; `"row"` and `"column"` with exactly `gap` and `padding`.
//! - Colors use `#RGB`, `#RGBA`, `#RRGGBB`, or `#RRGGBBAA` strings (serialized as
//!   `#RRGGBBAA`); `background` and `border_color` are `null` or a color string.
//! - `f32` values round-trip through the shared `f64`-based JSON number layer.

use std::collections::BTreeMap;
use std::fmt;

use crate::json::{self, Value as JsonValue};
use crate::ui_core::{Color, Rect, UiDrawList, UiError, UiShader, Vec2};

// ---------------------------------------------------------------------------
// Limits, schema, errors
// ---------------------------------------------------------------------------

/// Maximum number of live nodes in one tree.
pub const MAX_NODES: usize = 4096;

/// Maximum nesting depth; roots are depth 0.
pub const MAX_DEPTH: usize = 32;

/// Maximum number of children of a single node.
pub const MAX_CHILDREN: usize = 256;

/// Maximum UTF-8 byte length of a node's text.
pub const MAX_TEXT_BYTES: usize = 4096;

/// Current JSON schema version.
pub const HUD_SCHEMA: u64 = 1;

/// Largest integer represented unambiguously by the shared `f64` JSON layer.
const MAX_SAFE_JSON_INT: u64 = 9_007_199_254_740_991;

/// Typed errors produced by retained HUD operations.
#[derive(Clone, Debug, PartialEq)]
pub enum HudError {
    /// The id refers to a slot index that was never allocated.
    UnknownNode(HudNodeId),
    /// The id refers to a removed node or a stale generation.
    StaleNode(HudNodeId),
    /// Adding a node would exceed [`MAX_DEPTH`].
    DepthExceeded {
        /// Requested depth.
        depth: usize,
        /// Configured maximum depth.
        limit: usize,
    },
    /// Adding a node would exceed [`MAX_NODES`].
    TooManyNodes {
        /// Requested live node count.
        count: usize,
        /// Configured maximum node count.
        limit: usize,
    },
    /// Adding a child would exceed [`MAX_CHILDREN`].
    TooManyChildren {
        /// Requested child count.
        count: usize,
        /// Configured maximum child count.
        limit: usize,
    },
    /// A viewport or generated rectangle was non-finite or not ordered.
    InvalidRect,
    /// A size, padding, gap, or flex distribution was negative or did not fit.
    InvalidSize,
    /// Text exceeds [`MAX_TEXT_BYTES`] UTF-8 bytes.
    InvalidText,
    /// A floating-point input was NaN or infinite.
    NonFinite,
    /// The layout shape is not supported for the requested tree position.
    InvalidLayout,
    /// JSON structure, keys, types, or semantic content are invalid.
    InvalidJson(String),
    /// The JSON schema version is not supported.
    UnsupportedSchema(u64),
    /// A required allocation could not be reserved.
    AllocationFailed,
    /// The shared JSON parser or writer rejected the document.
    Json(json::JsonError),
}

impl fmt::Display for HudError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownNode(id) => write!(f, "unknown HUD node {id}"),
            Self::StaleNode(id) => write!(f, "stale HUD node {id}"),
            Self::DepthExceeded { depth, limit } => {
                write!(f, "HUD depth {depth} exceeds maximum {limit}")
            }
            Self::TooManyNodes { count, limit } => {
                write!(f, "HUD node count {count} exceeds maximum {limit}")
            }
            Self::TooManyChildren { count, limit } => {
                write!(f, "HUD child count {count} exceeds maximum {limit}")
            }
            Self::InvalidRect => f.write_str("invalid HUD rectangle or viewport"),
            Self::InvalidSize => f.write_str("invalid HUD size, padding, or layout overflow"),
            Self::InvalidText => {
                write!(f, "HUD text exceeds {MAX_TEXT_BYTES} bytes")
            }
            Self::NonFinite => f.write_str("non-finite HUD value"),
            Self::InvalidLayout => {
                f.write_str("HUD children require a Row or Column parent layout")
            }
            Self::InvalidJson(message) => write!(f, "invalid HUD JSON: {message}"),
            Self::UnsupportedSchema(version) => {
                write!(f, "unsupported HUD JSON schema version {version}")
            }
            Self::AllocationFailed => f.write_str("failed to reserve HUD storage"),
            Self::Json(error) => write!(f, "HUD JSON error: {error}"),
        }
    }
}

impl std::error::Error for HudError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(error) => Some(error),
            _ => None,
        }
    }
}

impl From<json::JsonError> for HudError {
    fn from(error: json::JsonError) -> Self {
        Self::Json(error)
    }
}

impl From<UiError> for HudError {
    fn from(error: UiError) -> Self {
        match error {
            UiError::NonFiniteValue { .. } => Self::NonFinite,
            UiError::InvalidRange { .. } => Self::InvalidSize,
            UiError::Serialization(message) => Self::InvalidJson(message),
            UiError::ArithmeticOverflow(_) | UiError::LimitExceeded { .. } => {
                Self::AllocationFailed
            }
            UiError::InvalidGeometry { .. }
            | UiError::IdStackUnderflow
            | UiError::IdStackEmpty
            | UiError::UnknownLayer(_)
            | UiError::DuplicateWidget(_)
            | UiError::DuplicateLayer(_)
            | UiError::InvalidFrameState { .. } => Self::InvalidRect,
        }
    }
}

fn invalid_json(message: impl Into<String>) -> HudError {
    HudError::InvalidJson(message.into())
}

// ---------------------------------------------------------------------------
// Node ids and arena
// ---------------------------------------------------------------------------

/// Generational identifier of a HUD node.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct HudNodeId {
    index: u32,
    generation: u32,
}

impl HudNodeId {
    /// Arena slot index.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.index
    }

    /// Slot generation at allocation time.
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

impl fmt::Display for HudNodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.index, self.generation)
    }
}

/// Direction of an anchored edge.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum HudAlign {
    /// Start edge: `0`.
    Start,
    /// Center: `(viewport - size) / 2`.
    Center,
    /// End edge: `viewport - size`.
    End,
}

impl HudAlign {
    /// Stable lowercase name used in JSON.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Center => "center",
            Self::End => "end",
        }
    }

    fn factor(self) -> f32 {
        match self {
            Self::Start => 0.0,
            Self::Center => 0.5,
            Self::End => 1.0,
        }
    }

    fn parse(text: &str) -> Result<Self, HudError> {
        match text {
            "start" => Ok(Self::Start),
            "center" => Ok(Self::Center),
            "end" => Ok(Self::End),
            other => Err(invalid_json(format!("unknown HUD alignment '{other}'"))),
        }
    }
}

impl fmt::Display for HudAlign {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Layout box of a HUD node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HudLayout {
    /// Root placement relative to the viewport with a fixed non-negative size.
    Anchor {
        /// Horizontal alignment.
        horizontal: HudAlign,
        /// Vertical alignment.
        vertical: HudAlign,
        /// Offset added after alignment.
        offset: [f32; 2],
        /// Non-negative logical size `[width, height]`.
        size: [f32; 2],
    },
    /// Horizontal flex-like container (children flow left to right).
    Row {
        /// Gap between visible children.
        gap: f32,
        /// Padding on every side of the container rect.
        padding: f32,
    },
    /// Vertical flex-like container (children flow top to bottom).
    Column {
        /// Gap between visible children.
        gap: f32,
        /// Padding on every side of the container rect.
        padding: f32,
    },
}

impl HudLayout {
    /// Validate finiteness, non-negative sizes, and non-negative gap/padding.
    pub fn validate(&self) -> Result<(), HudError> {
        match *self {
            Self::Anchor { offset, size, .. } => {
                if offset.iter().any(|value| !value.is_finite())
                    || size.iter().any(|value| !value.is_finite())
                {
                    return Err(HudError::NonFinite);
                }
                if size.iter().any(|value| *value < 0.0) {
                    return Err(HudError::InvalidSize);
                }
                Ok(())
            }
            Self::Row { gap, padding } | Self::Column { gap, padding } => {
                if !gap.is_finite() || !padding.is_finite() {
                    return Err(HudError::NonFinite);
                }
                if gap < 0.0 || padding < 0.0 {
                    return Err(HudError::InvalidSize);
                }
                Ok(())
            }
        }
    }

    /// Whether this layout is a flex-like container.
    #[must_use]
    pub const fn is_container(self) -> bool {
        matches!(self, Self::Row { .. } | Self::Column { .. })
    }
}

/// Visual style of a HUD node.
///
/// `padding` is visual inset metadata for frontends and does not affect layout
/// placement (containers use their own `padding` field for layout).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HudStyle {
    /// Optional fill color.
    pub background: Option<Color>,
    /// Text color.
    pub text_color: Color,
    /// Non-negative visual padding metadata.
    pub padding: f32,
    /// Optional border color.
    pub border_color: Option<Color>,
    /// Non-negative border thickness metadata.
    pub border_width: f32,
}

impl Default for HudStyle {
    fn default() -> Self {
        Self {
            background: None,
            text_color: Color::WHITE,
            padding: 0.0,
            border_color: None,
            border_width: 0.0,
        }
    }
}

impl HudStyle {
    /// Validate finiteness and non-negative padding/border width.
    pub fn validate(&self) -> Result<(), HudError> {
        if !self.padding.is_finite() || !self.border_width.is_finite() {
            return Err(HudError::NonFinite);
        }
        if self.padding < 0.0 || self.border_width < 0.0 {
            return Err(HudError::InvalidSize);
        }
        Ok(())
    }
}

/// Creation payload for [`HudTree::add_node`].
#[derive(Clone, Debug, PartialEq)]
pub struct HudNodeSpec {
    /// Whether the node and its subtree participate in layout and hit testing.
    pub visible: bool,
    /// Layout box.
    pub layout: HudLayout,
    /// Visual style.
    pub style: HudStyle,
    /// Optional text content.
    pub text: Option<String>,
    /// Whether the node participates in hit testing.
    pub interactive: bool,
    /// Paint and hit-test order; higher values are above lower ones.
    pub z: i32,
}

impl Default for HudNodeSpec {
    fn default() -> Self {
        Self {
            visible: true,
            layout: HudLayout::Anchor {
                horizontal: HudAlign::Start,
                vertical: HudAlign::Start,
                offset: [0.0, 0.0],
                size: [0.0, 0.0],
            },
            style: HudStyle::default(),
            text: None,
            interactive: false,
            z: 0,
        }
    }
}

/// Retained HUD node with private fields and read-only accessors.
#[derive(Clone, Debug, PartialEq)]
pub struct HudNode {
    parent: Option<HudNodeId>,
    children: Vec<HudNodeId>,
    visible: bool,
    layout: HudLayout,
    style: HudStyle,
    text: Option<String>,
    interactive: bool,
    z: i32,
}

impl HudNode {
    /// Parent node, or `None` for a root.
    #[must_use]
    pub const fn parent(&self) -> Option<HudNodeId> {
        self.parent
    }

    /// Children in insertion order.
    #[must_use]
    pub fn children(&self) -> &[HudNodeId] {
        &self.children
    }

    /// Whether the node and its subtree are visible.
    #[must_use]
    pub const fn visible(&self) -> bool {
        self.visible
    }

    /// Layout box.
    #[must_use]
    pub const fn layout(&self) -> HudLayout {
        self.layout
    }

    /// Visual style.
    #[must_use]
    pub const fn style(&self) -> HudStyle {
        self.style
    }

    /// Text content, if any.
    #[must_use]
    pub fn text(&self) -> Option<&str> {
        self.text.as_deref()
    }

    /// Whether the node is interactive.
    #[must_use]
    pub const fn interactive(&self) -> bool {
        self.interactive
    }

    /// Paint and hit-test order.
    #[must_use]
    pub const fn z(&self) -> i32 {
        self.z
    }
}

/// Layout result for one visible node.
#[derive(Clone, Debug, PartialEq)]
pub struct HudPlacement {
    /// Node id.
    pub node: HudNodeId,
    /// Logical-pixel rectangle.
    pub rect: Rect,
    /// Cloned text content, if any.
    pub text: Option<String>,
    /// Visual style.
    pub style: HudStyle,
    /// Paint and hit-test order.
    pub z: i32,
}

#[derive(Clone, Debug, PartialEq)]
struct Slot {
    generation: u32,
    node: Option<HudNode>,
    next_free: Option<u32>,
}

/// Generational HUD arena plus ordered roots.
#[derive(Clone, Debug, PartialEq)]
pub struct HudTree {
    slots: Vec<Slot>,
    free_head: Option<u32>,
    roots: Vec<HudNodeId>,
    live: usize,
}

impl Default for HudTree {
    fn default() -> Self {
        Self::new()
    }
}

fn next_generation(generation: u32) -> u32 {
    let next = generation.wrapping_add(1);
    if next == 0 {
        1
    } else {
        next
    }
}

fn validate_text(text: &str) -> Result<(), HudError> {
    if text.len() > MAX_TEXT_BYTES {
        Err(HudError::InvalidText)
    } else {
        Ok(())
    }
}

impl HudTree {
    /// Create an empty tree.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_head: None,
            roots: Vec::new(),
            live: 0,
        }
    }

    /// Number of live nodes.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.live
    }

    /// Whether the tree has no nodes.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// Root nodes in creation order.
    #[must_use]
    pub fn roots(&self) -> &[HudNodeId] {
        &self.roots
    }

    fn slot_ref(&self, id: HudNodeId) -> Result<&Slot, HudError> {
        let index = id.index as usize;
        let slot = self.slots.get(index).ok_or(HudError::UnknownNode(id))?;
        if slot.generation != id.generation || slot.node.is_none() {
            return Err(HudError::StaleNode(id));
        }
        Ok(slot)
    }

    fn slot_mut(&mut self, id: HudNodeId) -> Result<&mut Slot, HudError> {
        let index = id.index as usize;
        let slot = self.slots.get_mut(index).ok_or(HudError::UnknownNode(id))?;
        if slot.generation != id.generation || slot.node.is_none() {
            return Err(HudError::StaleNode(id));
        }
        Ok(slot)
    }

    /// Borrow a node by id.
    pub fn node(&self, id: HudNodeId) -> Result<&HudNode, HudError> {
        let slot = self.slot_ref(id)?;
        slot.node.as_ref().ok_or(HudError::StaleNode(id))
    }

    fn node_mut(&mut self, id: HudNodeId) -> Result<&mut HudNode, HudError> {
        let slot = self.slot_mut(id)?;
        slot.node.as_mut().ok_or(HudError::StaleNode(id))
    }

    /// Children of `id` in insertion order.
    pub fn children(&self, id: HudNodeId) -> Result<&[HudNodeId], HudError> {
        Ok(self.node(id)?.children())
    }

    /// Depth of `id`; roots have depth 0.
    fn depth_of(&self, id: HudNodeId) -> Result<usize, HudError> {
        let mut current = Some(id);
        let mut depth = 0usize;
        while let Some(node_id) = current {
            let node = self.node(node_id)?;
            current = node.parent();
            if current.is_some() {
                depth = depth.saturating_add(1);
                if depth > MAX_DEPTH {
                    return Err(HudError::DepthExceeded {
                        depth,
                        limit: MAX_DEPTH,
                    });
                }
            }
        }
        Ok(depth)
    }

    fn validate_add(&self, parent: Option<HudNodeId>, spec: &HudNodeSpec) -> Result<(), HudError> {
        if let Some(parent_id) = parent {
            let parent_node = self.node(parent_id)?;
            let depth = self.depth_of(parent_id)?.saturating_add(1);
            if depth > MAX_DEPTH {
                return Err(HudError::DepthExceeded {
                    depth,
                    limit: MAX_DEPTH,
                });
            }
            if !parent_node.layout().is_container() {
                return Err(HudError::InvalidLayout);
            }
            if parent_node.children().len() >= MAX_CHILDREN {
                return Err(HudError::TooManyChildren {
                    count: parent_node.children().len().saturating_add(1),
                    limit: MAX_CHILDREN,
                });
            }
        }
        spec.layout.validate()?;
        spec.style.validate()?;
        if let Some(text) = &spec.text {
            validate_text(text)?;
        }
        if self.live >= MAX_NODES {
            return Err(HudError::TooManyNodes {
                count: self.live.saturating_add(1),
                limit: MAX_NODES,
            });
        }
        Ok(())
    }

    fn reserve_add(&mut self, parent: Option<HudNodeId>) -> Result<(), HudError> {
        if self.free_head.is_none() {
            self.slots
                .try_reserve(1)
                .map_err(|_| HudError::AllocationFailed)?;
        }
        if let Some(parent_id) = parent {
            let parent_index = parent_id.index as usize;
            let parent_slot = self
                .slots
                .get_mut(parent_index)
                .ok_or(HudError::UnknownNode(parent_id))?;
            let parent_node = parent_slot
                .node
                .as_mut()
                .ok_or(HudError::StaleNode(parent_id))?;
            parent_node
                .children
                .try_reserve(1)
                .map_err(|_| HudError::AllocationFailed)?;
        } else {
            self.roots
                .try_reserve(1)
                .map_err(|_| HudError::AllocationFailed)?;
        }
        Ok(())
    }

    fn allocate_slot(&mut self) -> Result<u32, HudError> {
        if let Some(free_index) = self.free_head {
            let slot = self
                .slots
                .get_mut(free_index as usize)
                .ok_or(HudError::AllocationFailed)?;
            self.free_head = slot.next_free;
            slot.next_free = None;
            return Ok(free_index);
        }
        let slots_len = self.slots.len();
        let index = u32::try_from(slots_len).map_err(|_| HudError::AllocationFailed)?;
        self.slots.push(Slot {
            generation: 1,
            node: None,
            next_free: None,
        });
        Ok(index)
    }

    /// Add a node under `parent`, or as a root when `parent` is `None`.
    pub fn add_node(
        &mut self,
        parent: Option<HudNodeId>,
        spec: HudNodeSpec,
    ) -> Result<HudNodeId, HudError> {
        self.validate_add(parent, &spec)?;
        self.reserve_add(parent)?;
        let index = self.allocate_slot()?;
        let slot = self
            .slots
            .get_mut(index as usize)
            .ok_or(HudError::AllocationFailed)?;
        let id = HudNodeId {
            index,
            generation: slot.generation,
        };
        slot.node = Some(HudNode {
            parent,
            children: Vec::new(),
            visible: spec.visible,
            layout: spec.layout,
            style: spec.style,
            text: spec.text,
            interactive: spec.interactive,
            z: spec.z,
        });
        if let Some(parent_id) = parent {
            let parent_index = parent_id.index as usize;
            if let Some(parent_slot) = self.slots.get_mut(parent_index) {
                if let Some(parent_node) = parent_slot.node.as_mut() {
                    parent_node.children.push(id);
                }
            }
        } else {
            self.roots.push(id);
        }
        self.live = self.live.saturating_add(1);
        Ok(id)
    }

    /// Remove a node and its entire subtree; every removed id becomes stale.
    pub fn remove_node(&mut self, id: HudNodeId) -> Result<(), HudError> {
        let parent = self.node(id)?.parent();
        match parent {
            Some(parent_id) => {
                let parent_node = self.node_mut(parent_id)?;
                parent_node.children.retain(|child| *child != id);
            }
            None => self.roots.retain(|root| *root != id),
        }
        self.free_subtree(id.index);
        Ok(())
    }

    fn free_subtree(&mut self, index: u32) {
        let mut stack = vec![index];
        while let Some(current) = stack.pop() {
            let children = {
                let Some(slot) = self.slots.get_mut(current as usize) else {
                    continue;
                };
                let Some(node) = slot.node.take() else {
                    continue;
                };
                slot.generation = next_generation(slot.generation);
                slot.next_free = self.free_head;
                self.free_head = Some(current);
                node.children
            };
            self.live = self.live.saturating_sub(1);
            for child in children {
                stack.push(child.index);
            }
        }
    }

    /// Change visibility of a node.
    pub fn set_visible(&mut self, id: HudNodeId, visible: bool) -> Result<(), HudError> {
        self.node_mut(id)?.visible = visible;
        Ok(())
    }

    /// Replace or clear the text of a node.
    pub fn set_text(&mut self, id: HudNodeId, text: Option<String>) -> Result<(), HudError> {
        if let Some(value) = &text {
            validate_text(value)?;
        }
        self.node_mut(id)?.text = text;
        Ok(())
    }

    /// Replace the style of a node.
    pub fn set_style(&mut self, id: HudNodeId, style: HudStyle) -> Result<(), HudError> {
        style.validate()?;
        self.node_mut(id)?.style = style;
        Ok(())
    }

    /// Replace the layout of a node.
    ///
    /// Switching a node that has children to [`HudLayout::Anchor`] fails with
    /// `HudError::InvalidLayout` without changing the tree.
    pub fn set_layout(&mut self, id: HudNodeId, layout: HudLayout) -> Result<(), HudError> {
        layout.validate()?;
        let node = self.node_mut(id)?;
        if !node.children().is_empty() && !layout.is_container() {
            return Err(HudError::InvalidLayout);
        }
        node.layout = layout;
        Ok(())
    }

    /// Compute deterministic placements in paint order (ascending `z`).
    pub fn layout(&self, viewport: Rect) -> Result<Vec<HudPlacement>, HudError> {
        validate_viewport(viewport)?;
        let mut placements = Vec::new();
        for root in &self.roots {
            let node = self.node(*root)?;
            if !node.visible() {
                continue;
            }
            let rect = match node.layout() {
                HudLayout::Anchor {
                    horizontal,
                    vertical,
                    offset,
                    size,
                } => anchor_rect(viewport, horizontal, vertical, offset, size)?,
                HudLayout::Row { .. } | HudLayout::Column { .. } => viewport,
            };
            self.layout_node(*root, rect, &mut placements)?;
        }
        placements.sort_by_key(|placement| placement.z);
        Ok(placements)
    }

    fn layout_node(
        &self,
        id: HudNodeId,
        assigned: Rect,
        placements: &mut Vec<HudPlacement>,
    ) -> Result<(), HudError> {
        let node = self.node(id)?;
        if !node.visible() {
            return Ok(());
        }
        node.layout().validate()?;
        placements.push(HudPlacement {
            node: id,
            rect: assigned,
            text: node.text().map(str::to_owned),
            style: node.style(),
            z: node.z(),
        });
        match node.layout() {
            HudLayout::Anchor { .. } => {
                if node.children().is_empty() {
                    Ok(())
                } else {
                    Err(HudError::InvalidLayout)
                }
            }
            HudLayout::Row { gap, padding } => {
                self.layout_flex(node.children(), assigned, true, gap, padding, placements)
            }
            HudLayout::Column { gap, padding } => {
                self.layout_flex(node.children(), assigned, false, gap, padding, placements)
            }
        }
    }

    fn plan_flex(
        &self,
        children: &[HudNodeId],
        container: Rect,
        horizontal: bool,
        gap: f32,
        padding: f32,
    ) -> Result<FlexPlan, HudError> {
        let width = container.width();
        let height = container.height();
        if !width.is_finite() || !height.is_finite() {
            return Err(HudError::InvalidRect);
        }
        let padded = padding * 2.0;
        if !padded.is_finite() {
            return Err(HudError::InvalidSize);
        }
        let content_width = width - padded;
        let content_height = height - padded;
        if !content_width.is_finite()
            || !content_height.is_finite()
            || content_width < 0.0
            || content_height < 0.0
        {
            return Err(HudError::InvalidSize);
        }
        let content_min = Vec2::new(container.min.x + padding, container.min.y + padding);
        if !content_min.is_finite() {
            return Err(HudError::NonFinite);
        }
        let (content_main, content_cross) = if horizontal {
            (content_width, content_height)
        } else {
            (content_height, content_width)
        };
        let mut visible_count = 0usize;
        let mut flex_count = 0usize;
        let mut fixed_main = 0.0f32;
        for child_id in children {
            let child = self.node(*child_id)?;
            if !child.visible() {
                continue;
            }
            visible_count = visible_count.saturating_add(1);
            match child.layout() {
                HudLayout::Anchor { size, .. } => {
                    let main = if horizontal { size[0] } else { size[1] };
                    let cross = if horizontal { size[1] } else { size[0] };
                    if !main.is_finite() || !cross.is_finite() || main < 0.0 || cross < 0.0 {
                        return Err(HudError::InvalidSize);
                    }
                    if cross > content_cross {
                        return Err(HudError::InvalidSize);
                    }
                    fixed_main += main;
                    if !fixed_main.is_finite() {
                        return Err(HudError::InvalidSize);
                    }
                }
                HudLayout::Row { .. } | HudLayout::Column { .. } => {
                    flex_count = flex_count.saturating_add(1);
                }
            }
        }
        let gap_total = if visible_count > 1 {
            gap * (visible_count as f32 - 1.0)
        } else {
            0.0
        };
        if !fixed_main.is_finite() || !gap_total.is_finite() {
            return Err(HudError::InvalidSize);
        }
        let remaining = content_main - fixed_main - gap_total;
        if !remaining.is_finite() || remaining < 0.0 {
            return Err(HudError::InvalidSize);
        }
        let flex_main = if flex_count > 0 {
            let share = remaining / flex_count as f32;
            if !share.is_finite() || share < 0.0 {
                return Err(HudError::InvalidSize);
            }
            share
        } else {
            0.0
        };
        Ok(FlexPlan {
            content_min,
            content_cross,
            flex_main,
        })
    }

    fn layout_flex(
        &self,
        children: &[HudNodeId],
        container: Rect,
        horizontal: bool,
        gap: f32,
        padding: f32,
        placements: &mut Vec<HudPlacement>,
    ) -> Result<(), HudError> {
        let plan = self.plan_flex(children, container, horizontal, gap, padding)?;
        let mut cursor = if horizontal {
            plan.content_min.x
        } else {
            plan.content_min.y
        };
        for child_id in children {
            let child = self.node(*child_id)?;
            if !child.visible() {
                continue;
            }
            let (main_size, cross_size) = match child.layout() {
                HudLayout::Anchor { size, .. } => {
                    if horizontal {
                        (size[0], size[1])
                    } else {
                        (size[1], size[0])
                    }
                }
                HudLayout::Row { .. } | HudLayout::Column { .. } => {
                    (plan.flex_main, plan.content_cross)
                }
            };
            let child_rect = if horizontal {
                Rect::from_pos_size(
                    Vec2::new(cursor, plan.content_min.y),
                    Vec2::new(main_size, cross_size),
                )?
            } else {
                Rect::from_pos_size(
                    Vec2::new(plan.content_min.x, cursor),
                    Vec2::new(cross_size, main_size),
                )?
            };
            let next_cursor = cursor + main_size + gap;
            if !next_cursor.is_finite() {
                return Err(HudError::NonFinite);
            }
            cursor = next_cursor;
            self.layout_node(*child_id, child_rect, placements)?;
        }
        Ok(())
    }

    /// Return the topmost interactive node containing `point`.
    pub fn hit_test(&self, viewport: Rect, point: Vec2) -> Result<Option<HudNodeId>, HudError> {
        if !point.is_finite() {
            return Err(HudError::NonFinite);
        }
        let placements = self.layout(viewport)?;
        if !viewport.contains(point) {
            return Ok(None);
        }
        for placement in placements.iter().rev() {
            let node = self.node(placement.node)?;
            if node.interactive() && placement.rect.contains(point) {
                return Ok(Some(placement.node));
            }
        }
        Ok(None)
    }

    /// Build a draw list with background fills and borders in paint order.
    ///
    /// Text is not drawn; frontends render text from placements through the text
    /// subsystem. Logical coordinates are passed through at 1:1 physical scale.
    pub fn to_draw_list(&self, viewport: Rect) -> Result<UiDrawList, HudError> {
        let placements = self.layout(viewport)?;
        let mut list = UiDrawList::new();
        for placement in &placements {
            if placement.rect.is_empty() {
                continue;
            }
            if let Some(background) = placement.style.background {
                list.rect_logical(placement.rect, 1.0, background, 0, UiShader::Rect)?;
            }
            if let (Some(border), true) = (
                placement.style.border_color,
                placement.style.border_width > 0.0,
            ) {
                list.rect_outline(
                    placement.rect,
                    placement.style.border_width,
                    border,
                    0,
                    UiShader::Rect,
                )?;
            }
        }
        Ok(list)
    }

    /// Alias for [`HudTree::to_draw_list`].
    pub fn draw_list(&self, viewport: Rect) -> Result<UiDrawList, HudError> {
        self.to_draw_list(viewport)
    }
}

struct FlexPlan {
    content_min: Vec2,
    content_cross: f32,
    flex_main: f32,
}

fn validate_viewport(viewport: Rect) -> Result<(), HudError> {
    if !viewport.min.is_finite() || !viewport.max.is_finite() {
        return Err(HudError::InvalidRect);
    }
    let width = viewport.width();
    let height = viewport.height();
    if !width.is_finite() || !height.is_finite() || width < 0.0 || height < 0.0 {
        return Err(HudError::InvalidRect);
    }
    Ok(())
}

fn anchor_rect(
    viewport: Rect,
    horizontal: HudAlign,
    vertical: HudAlign,
    offset: [f32; 2],
    size: [f32; 2],
) -> Result<Rect, HudError> {
    if offset.iter().any(|value| !value.is_finite()) || size.iter().any(|value| !value.is_finite())
    {
        return Err(HudError::NonFinite);
    }
    if size[0] < 0.0 || size[1] < 0.0 {
        return Err(HudError::InvalidSize);
    }
    let x = viewport.min.x + (viewport.width() - size[0]) * horizontal.factor() + offset[0];
    let y = viewport.min.y + (viewport.height() - size[1]) * vertical.factor() + offset[1];
    if !x.is_finite() || !y.is_finite() {
        return Err(HudError::InvalidRect);
    }
    Rect::from_pos_size(Vec2::new(x, y), Vec2::new(size[0], size[1])).map_err(HudError::from)
}

// ---------------------------------------------------------------------------
// JSON schema 1
// ---------------------------------------------------------------------------

fn check_object_keys(value: &JsonValue, allowed: &[&str], context: &str) -> Result<(), HudError> {
    let entries = value
        .as_object()
        .ok_or_else(|| invalid_json(format!("{context} must be an object")))?;
    for (key, _) in entries {
        if !allowed.contains(&key.as_str()) {
            return Err(invalid_json(format!("unknown field '{key}' in {context}")));
        }
    }
    Ok(())
}

fn required_field<'a>(
    value: &'a JsonValue,
    key: &str,
    context: &str,
) -> Result<&'a JsonValue, HudError> {
    value
        .get(key)
        .ok_or_else(|| invalid_json(format!("missing field '{key}' in {context}")))
}

fn number_field(value: &JsonValue, key: &str, context: &str) -> Result<f32, HudError> {
    let field = required_field(value, key, context)?;
    let JsonValue::Number(number) = field else {
        return Err(invalid_json(format!(
            "'{key}' in {context} must be a number"
        )));
    };
    if !number.is_finite() {
        return Err(HudError::NonFinite);
    }
    let converted = *number as f32;
    if !converted.is_finite() {
        return Err(HudError::NonFinite);
    }
    Ok(converted)
}

fn pair_from_json(value: &JsonValue, context: &str) -> Result<[f32; 2], HudError> {
    let array = value
        .as_array()
        .ok_or_else(|| invalid_json(format!("{context} must be an array of two numbers")))?;
    if array.len() != 2 {
        return Err(invalid_json(format!(
            "{context} must contain exactly two numbers"
        )));
    }
    let mut result = [0.0f32; 2];
    for (slot, item) in result.iter_mut().zip(array) {
        let JsonValue::Number(number) = item else {
            return Err(invalid_json(format!("{context} entries must be numbers")));
        };
        if !number.is_finite() {
            return Err(HudError::NonFinite);
        }
        let converted = *number as f32;
        if !converted.is_finite() {
            return Err(HudError::NonFinite);
        }
        *slot = converted;
    }
    Ok(result)
}

fn color_from_json(value: &JsonValue, field: &str) -> Result<Color, HudError> {
    let text = value
        .as_str()
        .ok_or_else(|| invalid_json(format!("'{field}' must be a color string")))?;
    Color::from_hex(text)
        .map_err(|error| invalid_json(format!("invalid color in '{field}': {error}")))
}

fn optional_color_from_json(value: &JsonValue, field: &str) -> Result<Option<Color>, HudError> {
    match value {
        JsonValue::Null => Ok(None),
        JsonValue::String(_) => color_from_json(value, field).map(Some),
        _ => Err(invalid_json(format!(
            "'{field}' must be null or a color string"
        ))),
    }
}

fn layout_from_json(value: &JsonValue) -> Result<HudLayout, HudError> {
    let entries = value
        .as_object()
        .ok_or_else(|| invalid_json("layout must be an object"))?;
    let kind = required_field(value, "kind", "layout")?
        .as_str()
        .ok_or_else(|| invalid_json("layout 'kind' must be a string"))?;
    let layout = match kind {
        "anchor" => {
            for (key, _) in entries {
                if !matches!(
                    key.as_str(),
                    "kind" | "horizontal" | "vertical" | "offset" | "size"
                ) {
                    return Err(invalid_json(format!(
                        "unknown field '{key}' in anchor layout"
                    )));
                }
            }
            let horizontal = HudAlign::parse(
                required_field(value, "horizontal", "anchor layout")?
                    .as_str()
                    .ok_or_else(|| invalid_json("anchor 'horizontal' must be a string"))?,
            )?;
            let vertical = HudAlign::parse(
                required_field(value, "vertical", "anchor layout")?
                    .as_str()
                    .ok_or_else(|| invalid_json("anchor 'vertical' must be a string"))?,
            )?;
            let offset = pair_from_json(
                required_field(value, "offset", "anchor layout")?,
                "anchor 'offset'",
            )?;
            let size = pair_from_json(
                required_field(value, "size", "anchor layout")?,
                "anchor 'size'",
            )?;
            HudLayout::Anchor {
                horizontal,
                vertical,
                offset,
                size,
            }
        }
        "row" | "column" => {
            for (key, _) in entries {
                if !matches!(key.as_str(), "kind" | "gap" | "padding") {
                    return Err(invalid_json(format!(
                        "unknown field '{key}' in {kind} layout"
                    )));
                }
            }
            let gap = number_field(value, "gap", &format!("{kind} layout"))?;
            let padding = number_field(value, "padding", &format!("{kind} layout"))?;
            if kind == "row" {
                HudLayout::Row { gap, padding }
            } else {
                HudLayout::Column { gap, padding }
            }
        }
        other => {
            return Err(invalid_json(format!("unknown HUD layout kind '{other}'")));
        }
    };
    layout.validate()?;
    Ok(layout)
}

fn style_from_json(value: &JsonValue) -> Result<HudStyle, HudError> {
    check_object_keys(
        value,
        &[
            "background",
            "text_color",
            "padding",
            "border_color",
            "border_width",
        ],
        "style",
    )?;
    let background =
        optional_color_from_json(required_field(value, "background", "style")?, "background")?;
    let text_color = color_from_json(required_field(value, "text_color", "style")?, "text_color")?;
    let padding = number_field(value, "padding", "style")?;
    let border_color = optional_color_from_json(
        required_field(value, "border_color", "style")?,
        "border_color",
    )?;
    let border_width = number_field(value, "border_width", "style")?;
    let style = HudStyle {
        background,
        text_color,
        padding,
        border_color,
        border_width,
    };
    style.validate()?;
    Ok(style)
}

fn parse_json_u64(value: &JsonValue, context: &str) -> Result<u64, HudError> {
    let raw = value
        .as_u64()
        .ok_or_else(|| invalid_json(format!("{context} must be a non-negative integer")))?;
    if raw > MAX_SAFE_JSON_INT {
        return Err(invalid_json(format!(
            "{context} exceeds the exact JSON integer range"
        )));
    }
    Ok(raw)
}

fn parse_bool(value: &JsonValue, field: &str) -> Result<bool, HudError> {
    match value {
        JsonValue::Bool(flag) => Ok(*flag),
        _ => Err(invalid_json(format!("'{field}' must be a boolean"))),
    }
}

fn parse_z(value: &JsonValue) -> Result<i32, HudError> {
    let JsonValue::Number(number) = value else {
        return Err(invalid_json("'z' must be an integer"));
    };
    if !number.is_finite() || number.fract() != 0.0 {
        return Err(invalid_json("'z' must be a finite integer"));
    }
    if *number < f64::from(i32::MIN) || *number > f64::from(i32::MAX) {
        return Err(invalid_json("'z' is out of the i32 range"));
    }
    Ok(*number as i32)
}

fn parse_text(value: &JsonValue) -> Result<Option<String>, HudError> {
    match value {
        JsonValue::Null => Ok(None),
        JsonValue::String(text) => {
            validate_text(text)?;
            Ok(Some(text.clone()))
        }
        _ => Err(invalid_json("'text' must be null or a string")),
    }
}

struct ParsedNode {
    parent: Option<u64>,
    spec: HudNodeSpec,
}

fn parse_node_record(value: &JsonValue) -> Result<(u64, ParsedNode), HudError> {
    check_object_keys(
        value,
        &[
            "id",
            "parent",
            "visible",
            "layout",
            "style",
            "text",
            "interactive",
            "z",
        ],
        "HUD node",
    )?;
    let id = parse_json_u64(required_field(value, "id", "HUD node")?, "HUD node id")?;
    let parent = match required_field(value, "parent", "HUD node")? {
        JsonValue::Null => None,
        other => Some(parse_json_u64(other, "HUD node parent")?),
    };
    let visible = parse_bool(required_field(value, "visible", "HUD node")?, "visible")?;
    let layout = layout_from_json(required_field(value, "layout", "HUD node")?)?;
    let style = style_from_json(required_field(value, "style", "HUD node")?)?;
    let text = parse_text(required_field(value, "text", "HUD node")?)?;
    let interactive = parse_bool(
        required_field(value, "interactive", "HUD node")?,
        "interactive",
    )?;
    let z = parse_z(required_field(value, "z", "HUD node")?)?;
    Ok((
        id,
        ParsedNode {
            parent,
            spec: HudNodeSpec {
                visible,
                layout,
                style,
                text,
                interactive,
                z,
            },
        },
    ))
}

fn validate_parsed_structure(
    parsed: &[ParsedNode],
    ids: &BTreeMap<u64, usize>,
) -> Result<Vec<Vec<usize>>, HudError> {
    let count = parsed.len();
    let mut parent_indices = Vec::with_capacity(count);
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); count];
    for (index, record) in parsed.iter().enumerate() {
        let parent_index = match record.parent {
            Some(parent_id) => Some(
                *ids.get(&parent_id)
                    .ok_or_else(|| invalid_json(format!("unknown parent id {parent_id}")))?,
            ),
            None => None,
        };
        parent_indices.push(parent_index);
        if let Some(parent_index) = parent_index {
            if let Some(list) = children.get_mut(parent_index) {
                list.push(index);
                if list.len() > MAX_CHILDREN {
                    return Err(HudError::TooManyChildren {
                        count: list.len(),
                        limit: MAX_CHILDREN,
                    });
                }
            }
        }
    }
    detect_cycles_and_depth(&parent_indices)?;
    Ok(children)
}

fn detect_cycles_and_depth(parent_indices: &[Option<usize>]) -> Result<(), HudError> {
    let count = parent_indices.len();
    let mut color = vec![0u8; count];
    let mut depths = vec![0usize; count];
    for start in 0..count {
        if color.get(start) == Some(&2) {
            continue;
        }
        let mut path = Vec::new();
        let mut current = Some(start);
        while let Some(index) = current {
            match color.get(index) {
                Some(0) => {
                    if let Some(slot) = color.get_mut(index) {
                        *slot = 1;
                    }
                    path.push(index);
                    current = parent_indices.get(index).copied().flatten();
                }
                Some(1) => return Err(invalid_json("HUD node parent cycle")),
                _ => current = None,
            }
        }
        while let Some(index) = path.pop() {
            let depth = match parent_indices.get(index).copied().flatten() {
                Some(parent) => depths.get(parent).copied().unwrap_or(0).saturating_add(1),
                None => 0,
            };
            if depth > MAX_DEPTH {
                return Err(HudError::DepthExceeded {
                    depth,
                    limit: MAX_DEPTH,
                });
            }
            if let Some(slot) = depths.get_mut(index) {
                *slot = depth;
            }
            if let Some(slot) = color.get_mut(index) {
                *slot = 2;
            }
        }
    }
    Ok(())
}

fn build_parsed_subtree(
    tree: &mut HudTree,
    index: usize,
    parent: Option<HudNodeId>,
    parsed: &[ParsedNode],
    children: &[Vec<usize>],
) -> Result<HudNodeId, HudError> {
    let record = parsed
        .get(index)
        .ok_or_else(|| invalid_json("internal parsed node index out of range"))?;
    let root_id = tree.add_node(parent, record.spec.clone())?;
    let mut stack: Vec<(HudNodeId, usize)> = Vec::new();
    if let Some(list) = children.get(index) {
        for &child_index in list.iter().rev() {
            stack.push((root_id, child_index));
        }
    }
    while let Some((parent_id, child_index)) = stack.pop() {
        let record = parsed
            .get(child_index)
            .ok_or_else(|| invalid_json("internal parsed node index out of range"))?;
        let id = tree.add_node(Some(parent_id), record.spec.clone())?;
        if let Some(list) = children.get(child_index) {
            for &grandchild in list.iter().rev() {
                stack.push((id, grandchild));
            }
        }
    }
    Ok(root_id)
}

fn align_to_json(align: HudAlign) -> JsonValue {
    JsonValue::string(align.as_str())
}

fn layout_to_json(layout: HudLayout) -> Result<JsonValue, HudError> {
    let mut object = JsonValue::object();
    match layout {
        HudLayout::Anchor {
            horizontal,
            vertical,
            offset,
            size,
        } => {
            object.insert("kind", JsonValue::string("anchor"))?;
            object.insert("horizontal", align_to_json(horizontal))?;
            object.insert("vertical", align_to_json(vertical))?;
            let offset_values = offset
                .iter()
                .map(|value| JsonValue::number(f64::from(*value)))
                .collect::<Result<Vec<_>, _>>()?;
            let size_values = size
                .iter()
                .map(|value| JsonValue::number(f64::from(*value)))
                .collect::<Result<Vec<_>, _>>()?;
            object.insert("offset", JsonValue::Array(offset_values))?;
            object.insert("size", JsonValue::Array(size_values))?;
        }
        HudLayout::Row { gap, padding } | HudLayout::Column { gap, padding } => {
            let kind = if matches!(layout, HudLayout::Row { .. }) {
                "row"
            } else {
                "column"
            };
            object.insert("kind", JsonValue::string(kind))?;
            object.insert("gap", JsonValue::number(f64::from(gap))?)?;
            object.insert("padding", JsonValue::number(f64::from(padding))?)?;
        }
    }
    Ok(object)
}

fn optional_color_to_json(color: Option<Color>) -> JsonValue {
    match color {
        Some(value) => JsonValue::string(value.to_hex()),
        None => JsonValue::Null,
    }
}

fn style_to_json(style: HudStyle) -> Result<JsonValue, HudError> {
    let mut object = JsonValue::object();
    object.insert("background", optional_color_to_json(style.background))?;
    object.insert("text_color", JsonValue::string(style.text_color.to_hex()))?;
    object.insert("padding", JsonValue::number(f64::from(style.padding))?)?;
    object.insert("border_color", optional_color_to_json(style.border_color))?;
    object.insert(
        "border_width",
        JsonValue::number(f64::from(style.border_width))?,
    )?;
    Ok(object)
}

fn emit_node_records(
    tree: &HudTree,
    id: HudNodeId,
    parent_temp: Option<u64>,
    next_temp: &mut u64,
    out: &mut Vec<JsonValue>,
) -> Result<(), HudError> {
    let node = tree.node(id)?;
    let temp = *next_temp;
    *next_temp = next_temp.checked_add(1).ok_or(HudError::AllocationFailed)?;
    let mut record = JsonValue::object();
    record.insert("id", JsonValue::number(temp as f64)?)?;
    record.insert(
        "parent",
        match parent_temp {
            Some(parent) => JsonValue::number(parent as f64)?,
            None => JsonValue::Null,
        },
    )?;
    record.insert("visible", JsonValue::Bool(node.visible()))?;
    record.insert("layout", layout_to_json(node.layout())?)?;
    record.insert("style", style_to_json(node.style())?)?;
    record.insert(
        "text",
        match node.text() {
            Some(text) => JsonValue::string(text),
            None => JsonValue::Null,
        },
    )?;
    record.insert("interactive", JsonValue::Bool(node.interactive()))?;
    record.insert("z", JsonValue::number(f64::from(node.z()))?)?;
    out.push(record);
    for &child in node.children() {
        emit_node_records(tree, child, Some(temp), next_temp, out)?;
    }
    Ok(())
}

fn parse_schema(value: &JsonValue) -> Result<(), HudError> {
    let JsonValue::Number(number) = required_field(value, "schema", "HUD tree")? else {
        return Err(invalid_json("'schema' must be a number"));
    };
    if !number.is_finite() {
        return Err(invalid_json("'schema' must be finite"));
    }
    if *number < 0.0 || number.fract() != 0.0 || *number > u64::MAX as f64 {
        return Err(invalid_json("'schema' must be a non-negative integer"));
    }
    let version = *number as u64;
    if version != HUD_SCHEMA {
        return Err(HudError::UnsupportedSchema(version));
    }
    Ok(())
}

impl HudTree {
    /// Serialize the tree to schema-1 [`json::Value`] form.
    pub fn to_json(&self) -> Result<JsonValue, HudError> {
        let mut nodes = Vec::new();
        let mut next_temp = 1u64;
        for root in &self.roots {
            emit_node_records(self, *root, None, &mut next_temp, &mut nodes)?;
        }
        let mut document = JsonValue::object();
        document.insert("schema", JsonValue::number(HUD_SCHEMA as f64)?)?;
        document.insert("nodes", JsonValue::Array(nodes))?;
        Ok(document)
    }

    /// Parse a strict schema-1 [`json::Value`] into a fresh tree.
    pub fn from_json(value: &JsonValue) -> Result<Self, HudError> {
        check_object_keys(value, &["schema", "nodes"], "HUD tree")?;
        parse_schema(value)?;
        let nodes_value = required_field(value, "nodes", "HUD tree")?;
        let nodes_array = nodes_value
            .as_array()
            .ok_or_else(|| invalid_json("'nodes' must be an array"))?;
        if nodes_array.len() > MAX_NODES {
            return Err(HudError::TooManyNodes {
                count: nodes_array.len(),
                limit: MAX_NODES,
            });
        }
        let mut parsed = Vec::new();
        parsed
            .try_reserve(nodes_array.len())
            .map_err(|_| HudError::AllocationFailed)?;
        let mut ids = BTreeMap::new();
        for item in nodes_array {
            let (temp_id, node) = parse_node_record(item)?;
            if ids.insert(temp_id, parsed.len()).is_some() {
                return Err(invalid_json(format!("duplicate HUD node id {temp_id}")));
            }
            parsed.push(node);
        }
        let children = validate_parsed_structure(&parsed, &ids)?;
        let mut tree = HudTree::new();
        for (index, record) in parsed.iter().enumerate() {
            if record.parent.is_none() {
                build_parsed_subtree(&mut tree, index, None, &parsed, &children)?;
            }
        }
        Ok(tree)
    }

    /// Serialize the tree to a deterministic pretty-printed JSON string.
    pub fn to_json_str(&self) -> Result<String, HudError> {
        let value = self.to_json()?;
        Ok(json::to_string_pretty(&value)?)
    }

    /// Parse a strict schema-1 JSON string into a fresh tree.
    pub fn from_json_str(text: &str) -> Result<Self, HudError> {
        let value = json::parse(text)?;
        Self::from_json(&value)
    }
}

// ---------------------------------------------------------------------------
// FP-HUD для Рыцаря (first-person): маркер напарника, компас, миникарта,
// индикаторы состояния/подсказок/боя без третьего лица.
// ---------------------------------------------------------------------------

/// Maximum number of markers tracked by [`FpHud`].
pub const MAX_FP_MARKERS: usize = 64;

/// Maximum number of points on the [`FpMinimap`].
pub const MAX_FP_MINIMAP_POINTS: usize = 256;

/// Maximum UTF-8 byte length of an FP-HUD label.
pub const MAX_FP_LABEL_BYTES: usize = 128;

/// Typed errors for FP-HUD operations.
#[derive(Clone, Debug, PartialEq)]
pub enum FpHudError {
    /// A floating-point input was NaN or infinite.
    NonFinite,
    /// A value was outside its documented domain.
    InvalidValue {
        /// Short English description.
        context: &'static str,
    },
    /// A capacity limit was exceeded.
    LimitExceeded {
        /// Requested count.
        count: usize,
        /// Configured maximum.
        limit: usize,
    },
    /// A label was empty or too long.
    InvalidLabel,
}

impl fmt::Display for FpHudError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => f.write_str("non-finite FP-HUD value"),
            Self::InvalidValue { context } => {
                write!(f, "invalid FP-HUD value: {context}")
            }
            Self::LimitExceeded { count, limit } => {
                write!(f, "FP-HUD count {count} exceeds maximum {limit}")
            }
            Self::InvalidLabel => f.write_str("invalid FP-HUD label"),
        }
    }
}

impl std::error::Error for FpHudError {}

/// Kind of a minimap point.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum FpMapPointKind {
    /// Companion (kitten).
    Companion,
    /// Objective / target.
    Objective,
    /// Enemy / threat.
    Threat,
    /// Generic point of interest.
    PointOfInterest,
}

impl FpMapPointKind {
    /// Stable lowercase name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Companion => "companion",
            Self::Objective => "objective",
            Self::Threat => "threat",
            Self::PointOfInterest => "poi",
        }
    }
}

/// A point on the minimap in world coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FpMinimapPoint {
    /// Stable point id.
    pub id: u32,
    /// World position `[x, z]` (top-down).
    pub position: [f32; 2],
    /// Point kind.
    pub kind: FpMapPointKind,
}

impl FpMinimapPoint {
    fn validate(&self) -> Result<(), FpHudError> {
        if !self.position[0].is_finite() || !self.position[1].is_finite() {
            return Err(FpHudError::NonFinite);
        }
        Ok(())
    }
}

/// Deterministic minimap state.
#[derive(Clone, Debug, PartialEq)]
pub struct FpMinimap {
    /// World-space center `[x, z]`.
    pub center: [f32; 2],
    /// World units per minimap pixel (must be > 0).
    pub scale: f32,
    /// Radius in minimap pixels (must be > 0).
    pub radius: f32,
    points: BTreeMap<u32, FpMinimapPoint>,
}

impl FpMinimap {
    /// Create an empty minimap with validated parameters.
    pub fn new(center: [f32; 2], scale: f32, radius: f32) -> Result<Self, FpHudError> {
        if !center[0].is_finite() || !center[1].is_finite() {
            return Err(FpHudError::NonFinite);
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(FpHudError::InvalidValue {
                context: "minimap scale",
            });
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(FpHudError::InvalidValue {
                context: "minimap radius",
            });
        }
        Ok(Self {
            center,
            scale,
            radius,
            points: BTreeMap::new(),
        })
    }

    /// Add or replace a point.
    pub fn set_point(&mut self, point: FpMinimapPoint) -> Result<(), FpHudError> {
        point.validate()?;
        if !self.points.contains_key(&point.id) && self.points.len() >= MAX_FP_MINIMAP_POINTS {
            return Err(FpHudError::LimitExceeded {
                count: self.points.len().saturating_add(1),
                limit: MAX_FP_MINIMAP_POINTS,
            });
        }
        self.points.insert(point.id, point);
        Ok(())
    }

    /// Remove a point by id.
    pub fn remove_point(&mut self, id: u32) -> Option<FpMinimapPoint> {
        self.points.remove(&id)
    }

    /// Number of points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the minimap has no points.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Borrow a point by id.
    #[must_use]
    pub fn point(&self, id: u32) -> Option<&FpMinimapPoint> {
        self.points.get(&id)
    }

    /// Deterministic iterator over points in id order.
    pub fn points(&self) -> impl Iterator<Item = &FpMinimapPoint> {
        self.points.values()
    }

    /// Project a world point to minimap pixel offset relative to center.
    /// Returns `None` if outside the minimap radius.
    #[must_use]
    pub fn project(&self, world: [f32; 2]) -> Option<[f32; 2]> {
        if !world[0].is_finite() || !world[1].is_finite() {
            return None;
        }
        let dx = (world[0] - self.center[0]) / self.scale;
        let dy = (world[1] - self.center[1]) / self.scale;
        if !dx.is_finite() || !dy.is_finite() {
            return None;
        }
        let dist = (dx * dx + dy * dy).sqrt();
        if dist > self.radius {
            return None;
        }
        Some([dx, dy])
    }
}

/// Compass state with heading in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FpCompass {
    /// Heading in radians (0 = north, clockwise positive).
    pub heading: f32,
    /// Label for north (Russian by default).
    pub north_label: &'static str,
}

impl FpCompass {
    /// Create a validated compass.
    pub fn new(heading: f32) -> Result<Self, FpHudError> {
        if !heading.is_finite() {
            return Err(FpHudError::NonFinite);
        }
        Ok(Self {
            heading,
            north_label: "С",
        })
    }

    /// Rotate heading by `delta` radians, validating finiteness.
    pub fn rotate(&mut self, delta: f32) -> Result<(), FpHudError> {
        if !delta.is_finite() {
            return Err(FpHudError::NonFinite);
        }
        let sum = self.heading + delta;
        if !sum.is_finite() {
            return Err(FpHudError::NonFinite);
        }
        self.heading = sum;
        Ok(())
    }
}

/// Status indicators for the knight (first-person).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FpStatus {
    /// Health in `0.0..=1.0`.
    pub health: f32,
    /// Stamina in `0.0..=1.0`.
    pub stamina: f32,
    /// Whether the companion is on the knight's shoulder/helmet.
    pub companion_riding: bool,
    /// Whether the knight is in combat.
    pub in_combat: bool,
}

impl FpStatus {
    /// Create a validated status.
    pub fn new(health: f32, stamina: f32) -> Result<Self, FpHudError> {
        if !health.is_finite() || !stamina.is_finite() {
            return Err(FpHudError::NonFinite);
        }
        if !(0.0..=1.0).contains(&health) {
            return Err(FpHudError::InvalidValue {
                context: "health range",
            });
        }
        if !(0.0..=1.0).contains(&stamina) {
            return Err(FpHudError::InvalidValue {
                context: "stamina range",
            });
        }
        Ok(Self {
            health,
            stamina,
            companion_riding: false,
            in_combat: false,
        })
    }

    /// Clamp and set health.
    pub fn set_health(&mut self, value: f32) -> Result<(), FpHudError> {
        if !value.is_finite() {
            return Err(FpHudError::NonFinite);
        }
        self.health = value.clamp(0.0, 1.0);
        Ok(())
    }

    /// Clamp and set stamina.
    pub fn set_stamina(&mut self, value: f32) -> Result<(), FpHudError> {
        if !value.is_finite() {
            return Err(FpHudError::NonFinite);
        }
        self.stamina = value.clamp(0.0, 1.0);
        Ok(())
    }
}

/// Combat prompt shown to the first-person knight.
#[derive(Clone, Debug, PartialEq)]
pub struct FpCombatPrompt {
    /// Russian text by default.
    pub text: String,
    /// Time remaining in seconds (must be >= 0).
    pub remaining: f32,
}

impl FpCombatPrompt {
    /// Create a validated combat prompt.
    pub fn new(text: String, remaining: f32) -> Result<Self, FpHudError> {
        if text.is_empty() || text.len() > MAX_FP_LABEL_BYTES {
            return Err(FpHudError::InvalidLabel);
        }
        if !remaining.is_finite() || remaining < 0.0 {
            return Err(FpHudError::InvalidValue {
                context: "prompt remaining",
            });
        }
        Ok(Self { text, remaining })
    }
}

/// Companion marker projection for the first-person knight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FpCompanionMarker {
    /// Screen-space position `[x, y]` in pixels (finite).
    pub screen: [f32; 2],
    /// Whether the companion is on screen.
    pub on_screen: bool,
    /// Direction angle in radians toward the companion when off-screen.
    pub arrow_angle: f32,
    /// Distance in world units (>= 0).
    pub distance: f32,
    /// Default Russian label.
    pub label: &'static str,
}

impl FpCompanionMarker {
    /// Build a marker from world positions. `camera_forward`/`right` are unit
    /// vectors; `viewport` is `[width, height]`.
    pub fn project(
        knight_eye: [f32; 3],
        companion: [f32; 3],
        camera_forward: [f32; 3],
        camera_right: [f32; 3],
        viewport: [f32; 2],
    ) -> Result<Self, FpHudError> {
        for v in [knight_eye, companion, camera_forward, camera_right] {
            if v.iter().any(|x| !x.is_finite()) {
                return Err(FpHudError::NonFinite);
            }
        }
        if viewport.iter().any(|x| !x.is_finite()) || viewport[0] <= 0.0 || viewport[1] <= 0.0 {
            return Err(FpHudError::InvalidValue {
                context: "viewport",
            });
        }
        let dx = companion[0] - knight_eye[0];
        let dy = companion[1] - knight_eye[1];
        let dz = companion[2] - knight_eye[2];
        let distance = (dx * dx + dy * dy + dz * dz).sqrt();
        // forward dot gives depth; right dot gives lateral.
        let depth = dx * camera_forward[0] + dy * camera_forward[1] + dz * camera_forward[2];
        let lateral = dx * camera_right[0] + dy * camera_right[1] + dz * camera_right[2];
        let on_screen = depth > 0.0;
        let (screen_x, screen_y, arrow_angle) = if on_screen {
            let fov_scale = viewport[0] * 0.5;
            let sx = viewport[0] * 0.5 + lateral / depth.max(1e-4) * fov_scale;
            let sy = viewport[1] * 0.5;
            (sx, sy, 0.0)
        } else {
            let angle = lateral.atan2(-depth.max(1e-4));
            (viewport[0] * 0.5, viewport[1] * 0.5, angle)
        };
        if !screen_x.is_finite() || !screen_y.is_finite() || !arrow_angle.is_finite() {
            return Err(FpHudError::NonFinite);
        }
        Ok(Self {
            screen: [screen_x, screen_y],
            on_screen,
            arrow_angle,
            distance,
            label: "Напарник",
        })
    }
}

/// Aggregate first-person HUD state.
#[derive(Clone, Debug, PartialEq)]
pub struct FpHud {
    /// Optional off-screen companion marker.
    pub companion: Option<FpCompanionMarker>,
    /// Compass state.
    pub compass: FpCompass,
    /// Minimap state.
    pub minimap: FpMinimap,
    /// Status bars state.
    pub status: FpStatus,
    /// Optional combat interaction prompt.
    pub prompt: Option<FpCombatPrompt>,
}

impl FpHud {
    /// Create with defaults (Russian labels).
    pub fn new(minimap_center: [f32; 2], scale: f32, radius: f32) -> Result<Self, FpHudError> {
        Ok(Self {
            companion: None,
            compass: FpCompass::new(0.0)?,
            minimap: FpMinimap::new(minimap_center, scale, radius)?,
            status: FpStatus::new(1.0, 1.0)?,
            prompt: None,
        })
    }

    /// Set companion marker.
    pub fn set_companion(&mut self, marker: FpCompanionMarker) {
        self.companion = Some(marker);
    }

    /// Clear companion marker.
    pub fn clear_companion(&mut self) {
        self.companion = None;
    }

    /// Set combat prompt.
    pub fn set_prompt(&mut self, prompt: FpCombatPrompt) {
        self.prompt = Some(prompt);
    }

    /// Clear combat prompt.
    pub fn clear_prompt(&mut self) {
        self.prompt = None;
    }
}

#[cfg(test)]
mod fp_hud_tests {
    use super::*;

    #[test]
    fn minimap_validation_and_projection() {
        let mut map = FpMinimap::new([0.0, 0.0], 2.0, 5.0).unwrap();
        assert!(map.is_empty());
        map.set_point(FpMinimapPoint {
            id: 1,
            position: [3.0, 4.0],
            kind: FpMapPointKind::Objective,
        })
        .unwrap();
        assert_eq!(map.len(), 1);
        assert_eq!(map.point(1).unwrap().kind, FpMapPointKind::Objective);
        assert!(map.project([3.0, 4.0]).is_some());
        assert!(map.project([100.0, 100.0]).is_none());
        // limit
        let mut big = FpMinimap::new([0.0, 0.0], 1.0, 10.0).unwrap();
        for i in 0..MAX_FP_MINIMAP_POINTS {
            big.set_point(FpMinimapPoint {
                id: i as u32,
                position: [0.0, 0.0],
                kind: FpMapPointKind::PointOfInterest,
            })
            .unwrap();
        }
        assert!(big
            .set_point(FpMinimapPoint {
                id: 9999,
                position: [0.0, 0.0],
                kind: FpMapPointKind::PointOfInterest,
            })
            .is_err());
    }

    #[test]
    fn minimap_rejects_bad_params() {
        assert!(FpMinimap::new([0.0, 0.0], 0.0, 5.0).is_err());
        assert!(FpMinimap::new([0.0, 0.0], 2.0, -1.0).is_err());
        assert!(FpMinimap::new([f32::NAN, 0.0], 2.0, 5.0).is_err());
        let mut map = FpMinimap::new([0.0, 0.0], 2.0, 5.0).unwrap();
        assert!(map
            .set_point(FpMinimapPoint {
                id: 1,
                position: [f32::INFINITY, 0.0],
                kind: FpMapPointKind::Threat,
            })
            .is_err());
    }

    #[test]
    fn compass_and_status_validation() {
        let mut c = FpCompass::new(0.0).unwrap();
        c.rotate(1.0).unwrap();
        assert!(c.rotate(f32::NAN).is_err());
        assert!(FpCompass::new(f32::INFINITY).is_err());

        let mut s = FpStatus::new(1.0, 1.0).unwrap();
        assert!(s.set_health(0.5).is_ok());
        assert_eq!(s.health, 0.5);
        assert!(s.set_health(f32::NAN).is_err());
        assert!(FpStatus::new(1.5, 1.0).is_err());
        assert!(FpStatus::new(1.0, -0.1).is_err());
    }

    #[test]
    fn combat_prompt_validation() {
        assert!(FpCombatPrompt::new(String::new(), 1.0).is_err());
        assert!(FpCombatPrompt::new("x".repeat(MAX_FP_LABEL_BYTES + 1), 1.0).is_err());
        assert!(FpCombatPrompt::new("Подсказка".to_owned(), -1.0).is_err());
        let p = FpCombatPrompt::new("Блок".to_owned(), 2.0).unwrap();
        assert_eq!(p.text, "Блок");
    }

    #[test]
    fn companion_marker_projection() {
        let m = FpCompanionMarker::project(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [800.0, 600.0],
        )
        .unwrap();
        assert!(m.on_screen);
        assert_eq!(m.label, "Напарник");
        assert!(m.distance > 0.0);
        // off-screen
        let m2 = FpCompanionMarker::project(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -5.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [800.0, 600.0],
        )
        .unwrap();
        assert!(!m2.on_screen);
        // invalid
        assert!(FpCompanionMarker::project(
            [f32::NAN, 0.0, 0.0],
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [800.0, 600.0],
        )
        .is_err());
        assert!(FpCompanionMarker::project(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 600.0],
        )
        .is_err());
    }

    #[test]
    fn fp_hud_aggregate() {
        let mut hud = FpHud::new([0.0, 0.0], 2.0, 5.0).unwrap();
        let m = FpCompanionMarker::project(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [800.0, 600.0],
        )
        .unwrap();
        hud.set_companion(m);
        assert!(hud.companion.is_some());
        hud.clear_companion();
        assert!(hud.companion.is_none());
        hud.set_prompt(FpCombatPrompt::new("Бой".to_owned(), 1.0).unwrap());
        assert!(hud.prompt.is_some());
        hud.clear_prompt();
        assert!(hud.prompt.is_none());
        assert!(FpHud::new([0.0, 0.0], 0.0, 5.0).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as StdError;

    const EPS: f32 = 1e-3;

    fn anchor(
        horizontal: HudAlign,
        vertical: HudAlign,
        offset: [f32; 2],
        size: [f32; 2],
    ) -> HudLayout {
        HudLayout::Anchor {
            horizontal,
            vertical,
            offset,
            size,
        }
    }

    fn spec(layout: HudLayout) -> HudNodeSpec {
        HudNodeSpec {
            layout,
            ..HudNodeSpec::default()
        }
    }

    fn viewport(w: f32, h: f32) -> Rect {
        Rect::new(Vec2::new(0.0, 0.0), Vec2::new(w, h)).unwrap()
    }

    fn assert_rect(actual: Rect, min_x: f32, min_y: f32, max_x: f32, max_y: f32) {
        assert!(
            (actual.min.x - min_x).abs() <= EPS
                && (actual.min.y - min_y).abs() <= EPS
                && (actual.max.x - max_x).abs() <= EPS
                && (actual.max.y - max_y).abs() <= EPS,
            "{actual:?} != ({min_x}, {min_y})..({max_x}, {max_y})"
        );
    }

    #[test]
    fn arena_add_remove_stale_and_generation_reuse() {
        let mut tree = HudTree::new();
        assert!(tree.is_empty());
        assert_eq!(tree.len(), 0);
        let root = tree
            .add_node(
                None,
                spec(HudLayout::Row {
                    gap: 0.0,
                    padding: 0.0,
                }),
            )
            .unwrap();
        assert_eq!(tree.len(), 1);
        assert_eq!(tree.roots(), &[root]);
        let child = tree
            .add_node(
                Some(root),
                spec(HudLayout::Row {
                    gap: 0.0,
                    padding: 0.0,
                }),
            )
            .unwrap();
        assert_eq!(tree.children(root).unwrap(), &[child]);
        assert_eq!(tree.node(child).unwrap().parent(), Some(root));
        tree.remove_node(child).unwrap();
        assert_eq!(tree.len(), 1);
        assert_eq!(tree.node(child), Err(HudError::StaleNode(child)));
        assert_eq!(tree.children(root).unwrap().len(), 0);
        let reused = tree
            .add_node(
                Some(root),
                spec(HudLayout::Row {
                    gap: 0.0,
                    padding: 0.0,
                }),
            )
            .unwrap();
        assert_eq!(reused.index(), child.index());
        assert_ne!(reused, child);
        assert!(reused.generation() > child.generation());
        assert_eq!(tree.node(child), Err(HudError::StaleNode(child)));
        assert!(tree.node(reused).is_ok());
        tree.remove_node(root).unwrap();
        assert!(tree.is_empty());
        assert_eq!(tree.node(root), Err(HudError::StaleNode(root)));
        assert_eq!(tree.node(reused), Err(HudError::StaleNode(reused)));
        assert_eq!(
            tree.node(HudNodeId {
                index: 99,
                generation: 1
            }),
            Err(HudError::UnknownNode(HudNodeId {
                index: 99,
                generation: 1
            }))
        );
    }

    #[test]
    fn arena_child_limit_is_atomic() {
        let mut tree = HudTree::new();
        let parent = tree
            .add_node(
                None,
                spec(HudLayout::Column {
                    gap: 1.0,
                    padding: 0.0,
                }),
            )
            .unwrap();
        for _ in 0..MAX_CHILDREN {
            tree.add_node(
                Some(parent),
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [1.0, 1.0],
                )),
            )
            .unwrap();
        }
        let before = tree.clone();
        assert_eq!(
            tree.add_node(
                Some(parent),
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [1.0, 1.0]
                ))
            ),
            Err(HudError::TooManyChildren {
                count: MAX_CHILDREN + 1,
                limit: MAX_CHILDREN
            })
        );
        assert_eq!(tree, before);
    }

    #[test]
    fn arena_depth_limit_is_atomic() {
        let mut chain = HudTree::new();
        let mut current = chain
            .add_node(
                None,
                spec(HudLayout::Column {
                    gap: 0.0,
                    padding: 0.0,
                }),
            )
            .unwrap();
        for _ in 0..MAX_DEPTH {
            current = chain
                .add_node(
                    Some(current),
                    spec(HudLayout::Column {
                        gap: 0.0,
                        padding: 0.0,
                    }),
                )
                .unwrap();
        }
        let before_chain = chain.clone();
        assert_eq!(
            chain.add_node(
                Some(current),
                spec(HudLayout::Column {
                    gap: 0.0,
                    padding: 0.0
                })
            ),
            Err(HudError::DepthExceeded {
                depth: MAX_DEPTH + 1,
                limit: MAX_DEPTH
            })
        );
        assert_eq!(chain, before_chain);
    }

    #[test]
    fn arena_node_limit_is_atomic() {
        let mut many = HudTree::new();
        for _ in 0..MAX_NODES {
            many.add_node(
                None,
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [1.0, 1.0],
                )),
            )
            .unwrap();
        }
        let before_many = many.clone();
        assert_eq!(
            many.add_node(
                None,
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [1.0, 1.0]
                ))
            ),
            Err(HudError::TooManyNodes {
                count: MAX_NODES + 1,
                limit: MAX_NODES
            })
        );
        assert_eq!(many, before_many);
    }

    #[test]
    fn mutations_reject_invalid_inputs_atomically() {
        let mut tree = HudTree::new();
        let root = tree
            .add_node(
                None,
                spec(HudLayout::Row {
                    gap: 0.0,
                    padding: 0.0,
                }),
            )
            .unwrap();
        let child = tree
            .add_node(
                Some(root),
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [5.0, 5.0],
                )),
            )
            .unwrap();
        let snapshot = tree.clone();
        assert_eq!(
            tree.add_node(
                Some(child),
                spec(HudLayout::Row {
                    gap: 0.0,
                    padding: 0.0
                })
            ),
            Err(HudError::InvalidLayout)
        );
        assert_eq!(
            tree.set_layout(
                root,
                anchor(HudAlign::Start, HudAlign::Start, [0.0, 0.0], [1.0, 1.0])
            ),
            Err(HudError::InvalidLayout)
        );
        assert_eq!(
            tree.set_layout(
                child,
                HudLayout::Row {
                    gap: -1.0,
                    padding: 0.0
                }
            ),
            Err(HudError::InvalidSize)
        );
        assert_eq!(
            tree.set_layout(
                child,
                HudLayout::Row {
                    gap: f32::NAN,
                    padding: 0.0
                }
            ),
            Err(HudError::NonFinite)
        );
        assert_eq!(
            tree.set_style(
                child,
                HudStyle {
                    padding: -0.5,
                    ..HudStyle::default()
                }
            ),
            Err(HudError::InvalidSize)
        );
        assert_eq!(
            tree.set_text(child, Some("x".repeat(MAX_TEXT_BYTES + 1))),
            Err(HudError::InvalidText)
        );
        assert_eq!(
            tree.add_node(
                None,
                spec(HudLayout::Anchor {
                    horizontal: HudAlign::Start,
                    vertical: HudAlign::Start,
                    offset: [f32::INFINITY, 0.0],
                    size: [1.0, 1.0],
                })
            ),
            Err(HudError::NonFinite)
        );
        assert_eq!(
            tree.add_node(
                None,
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [-1.0, 1.0]
                ))
            ),
            Err(HudError::InvalidSize)
        );
        assert_eq!(tree, snapshot);
    }

    #[test]
    fn mutations_apply_valid_updates() {
        let mut tree = HudTree::new();
        let root = tree
            .add_node(
                None,
                spec(HudLayout::Row {
                    gap: 0.0,
                    padding: 0.0,
                }),
            )
            .unwrap();
        let child = tree
            .add_node(
                Some(root),
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [5.0, 5.0],
                )),
            )
            .unwrap();
        let valid_text = "x".repeat(MAX_TEXT_BYTES);
        tree.set_text(child, Some(valid_text.clone())).unwrap();
        assert_eq!(tree.node(child).unwrap().text(), Some(valid_text.as_str()));
        tree.set_text(child, None).unwrap();
        assert_eq!(tree.node(child).unwrap().text(), None);
        tree.set_visible(child, false).unwrap();
        assert!(!tree.node(child).unwrap().visible());
        tree.set_style(
            child,
            HudStyle {
                background: Some(Color::BLACK),
                ..HudStyle::default()
            },
        )
        .unwrap();
        assert_eq!(
            tree.node(child).unwrap().style().background,
            Some(Color::BLACK)
        );
    }

    #[test]
    fn anchor_layout_is_exact_on_1000x600() {
        let mut tree = HudTree::new();
        let top_left = tree
            .add_node(
                None,
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [10.0, 20.0],
                    [100.0, 50.0],
                )),
            )
            .unwrap();
        let center = tree
            .add_node(
                None,
                spec(anchor(
                    HudAlign::Center,
                    HudAlign::Center,
                    [6.0, -4.0],
                    [200.0, 100.0],
                )),
            )
            .unwrap();
        let bottom_right = tree
            .add_node(
                None,
                spec(anchor(
                    HudAlign::End,
                    HudAlign::End,
                    [-10.0, -20.0],
                    [120.0, 40.0],
                )),
            )
            .unwrap();
        let placements = tree.layout(viewport(1000.0, 600.0)).unwrap();
        assert_eq!(placements.len(), 3);
        let find = |id: HudNodeId| {
            placements
                .iter()
                .find(|placement| placement.node == id)
                .unwrap()
                .rect
        };
        assert_rect(find(top_left), 10.0, 20.0, 110.0, 70.0);
        assert_rect(find(center), 406.0, 246.0, 606.0, 346.0);
        assert_rect(find(bottom_right), 870.0, 540.0, 990.0, 580.0);
    }

    #[test]
    fn row_column_gap_padding_and_nesting_are_exact() {
        let mut tree = HudTree::new();
        let root = tree
            .add_node(
                None,
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [400.0, 200.0],
                )),
            )
            .unwrap();
        // Root anchor cannot host children; add a viewport-filling row instead.
        tree.remove_node(root).unwrap();
        let row = tree
            .add_node(
                None,
                spec(HudLayout::Row {
                    gap: 10.0,
                    padding: 20.0,
                }),
            )
            .unwrap();
        let a = tree
            .add_node(
                Some(row),
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [50.0, 30.0],
                )),
            )
            .unwrap();
        let nested = tree
            .add_node(
                Some(row),
                spec(HudLayout::Column {
                    gap: 5.0,
                    padding: 10.0,
                }),
            )
            .unwrap();
        let b = tree
            .add_node(
                Some(nested),
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [280.0, 20.0],
                )),
            )
            .unwrap();
        let c = tree
            .add_node(
                Some(nested),
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [280.0, 30.0],
                )),
            )
            .unwrap();
        let placements = tree.layout(viewport(400.0, 200.0)).unwrap();
        let find = |id: HudNodeId| {
            placements
                .iter()
                .find(|placement| placement.node == id)
                .unwrap()
                .rect
        };
        // Row content box: (20,20) size 360x160. Fixed child a width 50, gap 10;
        // nested fills remaining width 300 and full height 160.
        assert_rect(find(row), 0.0, 0.0, 400.0, 200.0);
        assert_rect(find(a), 20.0, 20.0, 70.0, 50.0);
        assert_rect(find(nested), 80.0, 20.0, 380.0, 180.0);
        // Nested column content box: (90,30) size 280x140.
        assert_rect(find(b), 90.0, 30.0, 370.0, 50.0);
        assert_rect(find(c), 90.0, 55.0, 370.0, 85.0);
    }

    #[test]
    fn hidden_subtree_is_skipped_and_placements_sort_by_z() {
        let mut tree = HudTree::new();
        let root = tree
            .add_node(
                None,
                spec(HudLayout::Column {
                    gap: 0.0,
                    padding: 0.0,
                }),
            )
            .unwrap();
        let mut high = spec(anchor(
            HudAlign::Start,
            HudAlign::Start,
            [0.0, 0.0],
            [10.0, 10.0],
        ));
        high.z = 5;
        let high_id = tree.add_node(Some(root), high).unwrap();
        let mut low = spec(anchor(
            HudAlign::Start,
            HudAlign::Start,
            [0.0, 0.0],
            [10.0, 10.0],
        ));
        low.z = -2;
        let low_id = tree.add_node(Some(root), low).unwrap();
        let mut same = spec(anchor(
            HudAlign::Start,
            HudAlign::Start,
            [0.0, 0.0],
            [10.0, 10.0],
        ));
        same.z = 5;
        let same_id = tree.add_node(Some(root), same).unwrap();
        let hidden_root = tree
            .add_node(
                None,
                spec(HudLayout::Row {
                    gap: 0.0,
                    padding: 0.0,
                }),
            )
            .unwrap();
        let hidden_child = tree
            .add_node(
                Some(hidden_root),
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [10.0, 10.0],
                )),
            )
            .unwrap();
        tree.set_visible(hidden_root, false).unwrap();

        let first = tree.layout(viewport(100.0, 100.0)).unwrap();
        let second = tree.layout(viewport(100.0, 100.0)).unwrap();
        assert_eq!(first, second);
        let order: Vec<HudNodeId> = first.iter().map(|placement| placement.node).collect();
        assert_eq!(order, vec![low_id, root, high_id, same_id]);
        assert!(!order.contains(&hidden_root));
        assert!(!order.contains(&hidden_child));
        assert_eq!(first.last().unwrap().z, 5);
    }

    #[test]
    fn layout_rejects_bad_viewports() {
        let mut tree = HudTree::new();
        tree.add_node(
            None,
            spec(anchor(
                HudAlign::Start,
                HudAlign::Start,
                [0.0, 0.0],
                [10.0, 10.0],
            )),
        )
        .unwrap();
        assert_eq!(
            tree.layout(Rect {
                min: Vec2::new(0.0, 0.0),
                max: Vec2::new(f32::NAN, 10.0)
            }),
            Err(HudError::InvalidRect)
        );
        assert_eq!(
            tree.layout(Rect {
                min: Vec2::new(10.0, 0.0),
                max: Vec2::new(0.0, 10.0)
            }),
            Err(HudError::InvalidRect)
        );
        assert_eq!(
            tree.layout(Rect {
                min: Vec2::new(-f32::MAX, 0.0),
                max: Vec2::new(f32::MAX, 10.0)
            }),
            Err(HudError::InvalidRect)
        );
    }

    #[test]
    fn flex_layout_rejects_small_viewport_and_cross_overflow() {
        let mut flex = HudTree::new();
        let row = flex
            .add_node(
                None,
                spec(HudLayout::Row {
                    gap: 10.0,
                    padding: 5.0,
                }),
            )
            .unwrap();
        flex.add_node(
            Some(row),
            spec(anchor(
                HudAlign::Start,
                HudAlign::Start,
                [0.0, 0.0],
                [60.0, 10.0],
            )),
        )
        .unwrap();
        // Content width = 100 - 10 = 90, fixed child width 60, gap 10 -> 20 spare.
        assert!(flex.layout(viewport(100.0, 50.0)).is_ok());
        // Content width = 60 - 10 = 50 < 60 -> invalid size.
        assert_eq!(
            flex.layout(viewport(60.0, 50.0)),
            Err(HudError::InvalidSize)
        );
        // Cross axis child height 10 > content height 52 - 10 = 42? make it fail.
        let mut cross = HudTree::new();
        let col = cross
            .add_node(
                None,
                spec(HudLayout::Column {
                    gap: 0.0,
                    padding: 5.0,
                }),
            )
            .unwrap();
        cross
            .add_node(
                Some(col),
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [10.0, 100.0],
                )),
            )
            .unwrap();
        assert_eq!(
            cross.layout(viewport(50.0, 50.0)),
            Err(HudError::InvalidSize)
        );
        assert_eq!(
            cross.layout(viewport(50.0, 200.0)).map(|list| list.len()),
            Ok(2)
        );
        // Hidden children are excluded from flex space accounting.
        let mut hidden = HudTree::new();
        let col = hidden
            .add_node(
                None,
                spec(HudLayout::Column {
                    gap: 0.0,
                    padding: 0.0,
                }),
            )
            .unwrap();
        let child = hidden
            .add_node(
                Some(col),
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [10.0, 100.0],
                )),
            )
            .unwrap();
        hidden.set_visible(child, false).unwrap();
        assert_eq!(hidden.layout(viewport(1.0, 1.0)).unwrap().len(), 1);
    }

    #[test]
    fn hit_test_respects_z_visibility_interactivity_and_bounds() {
        let mut tree = HudTree::new();
        let mut bottom = spec(anchor(
            HudAlign::Start,
            HudAlign::Start,
            [0.0, 0.0],
            [100.0, 100.0],
        ));
        bottom.interactive = true;
        bottom.z = 1;
        let bottom_id = tree.add_node(None, bottom).unwrap();
        let mut top = spec(anchor(
            HudAlign::Start,
            HudAlign::Start,
            [50.0, 50.0],
            [100.0, 100.0],
        ));
        top.interactive = true;
        top.z = 2;
        let top_id = tree.add_node(None, top).unwrap();
        let mut passive = spec(anchor(
            HudAlign::Start,
            HudAlign::Start,
            [20.0, 20.0],
            [100.0, 100.0],
        ));
        passive.z = 10;
        let passive_id = tree.add_node(None, passive).unwrap();
        let vp = viewport(400.0, 400.0);
        assert_eq!(
            tree.hit_test(vp, Vec2::new(75.0, 75.0)).unwrap(),
            Some(top_id)
        );
        assert_eq!(
            tree.hit_test(vp, Vec2::new(25.0, 25.0)).unwrap(),
            Some(bottom_id)
        );
        assert_eq!(
            tree.hit_test(vp, Vec2::new(0.0, 0.0)).unwrap(),
            Some(bottom_id)
        );
        assert_eq!(
            tree.hit_test(vp, Vec2::new(100.0, 0.0)).unwrap(),
            Some(bottom_id)
        );
        assert_eq!(
            tree.hit_test(vp, Vec2::new(150.0, 150.0)).unwrap(),
            Some(top_id)
        );
        assert_eq!(tree.hit_test(vp, Vec2::new(200.0, 200.0)).unwrap(), None);
        assert_eq!(tree.hit_test(vp, Vec2::new(-1.0, 5.0)).unwrap(), None);
        assert_eq!(
            tree.hit_test(vp, Vec2::new(f32::NAN, 5.0)),
            Err(HudError::NonFinite)
        );
        tree.set_visible(top_id, false).unwrap();
        assert_eq!(
            tree.hit_test(vp, Vec2::new(75.0, 75.0)).unwrap(),
            Some(bottom_id)
        );
        tree.set_visible(passive_id, true).unwrap();
        assert_eq!(
            tree.hit_test(vp, Vec2::new(25.0, 25.0)).unwrap(),
            Some(bottom_id)
        );
        // Equal z: later traversal entry is on top.
        let mut equal = HudTree::new();
        let first = equal
            .add_node(None, {
                let mut s = spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [100.0, 100.0],
                ));
                s.interactive = true;
                s
            })
            .unwrap();
        let second = equal
            .add_node(None, {
                let mut s = spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [100.0, 100.0],
                ));
                s.interactive = true;
                s
            })
            .unwrap();
        assert_ne!(first, second);
        assert_eq!(
            equal
                .hit_test(viewport(200.0, 200.0), Vec2::new(1.0, 1.0))
                .unwrap(),
            Some(second)
        );
    }

    #[test]
    fn draw_list_emits_backgrounds_and_borders_in_paint_order() {
        let mut tree = HudTree::new();
        let mut low = spec(anchor(
            HudAlign::Start,
            HudAlign::Start,
            [0.0, 0.0],
            [100.0, 50.0],
        ));
        low.z = 1;
        low.style = HudStyle {
            background: Some(Color::RED),
            border_color: Some(Color::BLUE),
            border_width: 2.0,
            ..HudStyle::default()
        };
        let low_id = tree.add_node(None, low).unwrap();
        let mut high = spec(anchor(
            HudAlign::Start,
            HudAlign::Start,
            [10.0, 10.0],
            [20.0, 20.0],
        ));
        high.z = 2;
        high.style.background = Some(Color::GREEN);
        let high_id = tree.add_node(None, high).unwrap();
        let list = tree.to_draw_list(viewport(200.0, 200.0)).unwrap();
        assert!(!list.is_empty());
        let placements = tree.layout(viewport(200.0, 200.0)).unwrap();
        let order: Vec<HudNodeId> = placements.iter().map(|placement| placement.node).collect();
        assert_eq!(order, vec![low_id, high_id]);
        // Layout validates exactly like to_draw_list.
        assert_eq!(
            tree.draw_list(Rect {
                min: Vec2::new(0.0, 0.0),
                max: Vec2::new(f32::INFINITY, 10.0)
            }),
            Err(HudError::InvalidRect)
        );
    }

    fn sample_tree() -> HudTree {
        let mut tree = HudTree::new();
        let row = tree
            .add_node(
                None,
                HudNodeSpec {
                    visible: true,
                    layout: HudLayout::Row {
                        gap: 4.5,
                        padding: 2.0,
                    },
                    style: HudStyle {
                        background: Some(Color::new(1, 2, 3, 4)),
                        text_color: Color::new(250, 240, 230, 220),
                        padding: 3.25,
                        border_color: Some(Color::new(10, 20, 30, 40)),
                        border_width: 1.5,
                    },
                    text: Some("root text \u{262f}".to_owned()),
                    interactive: true,
                    z: -3,
                },
            )
            .unwrap();
        let _hidden_child = tree
            .add_node(
                Some(row),
                HudNodeSpec {
                    visible: false,
                    layout: anchor(HudAlign::End, HudAlign::Center, [-7.5, 8.25], [42.0, 13.0]),
                    style: HudStyle {
                        background: None,
                        text_color: Color::WHITE,
                        padding: 0.0,
                        border_color: None,
                        border_width: 0.0,
                    },
                    text: None,
                    interactive: false,
                    z: 7,
                },
            )
            .unwrap();
        let container = tree
            .add_node(
                Some(row),
                HudNodeSpec {
                    layout: HudLayout::Column {
                        gap: 1.0,
                        padding: 0.5,
                    },
                    text: Some("nested".to_owned()),
                    ..HudNodeSpec::default()
                },
            )
            .unwrap();
        tree.add_node(
            Some(container),
            HudNodeSpec {
                layout: anchor(HudAlign::Center, HudAlign::End, [1.0, 2.0], [10.0, 4.0]),
                text: Some("leaf".to_owned()),
                ..HudNodeSpec::default()
            },
        )
        .unwrap();
        tree.add_node(
            None,
            HudNodeSpec {
                layout: anchor(HudAlign::Center, HudAlign::End, [0.0, 0.0], [1.0, 1.0]),
                z: i32::MAX,
                ..HudNodeSpec::default()
            },
        )
        .unwrap();
        tree
    }

    #[test]
    fn json_round_trip_preserves_structure_style_text_and_layout() {
        let tree = sample_tree();
        let text = tree.to_json_str().unwrap();
        let parsed = HudTree::from_json_str(&text).unwrap();
        // Ids are reallocated fresh, also after removal holes.
        let mut tree_with_hole = tree.clone();
        let removed = tree_with_hole.roots()[0];
        let child_list = tree_with_hole.children(removed).unwrap().to_vec();
        tree_with_hole.remove_node(child_list[0]).unwrap();
        let restored_hole = HudTree::from_json_str(&tree_with_hole.to_json_str().unwrap()).unwrap();
        assert_eq!(restored_hole.len(), tree_with_hole.len());
        assert_eq!(
            restored_hole.to_json_str().unwrap(),
            tree_with_hole.to_json_str().unwrap()
        );
        assert_eq!(parsed.len(), tree.len());
        assert_eq!(parsed.to_json_str().unwrap(), text);
        let original_roots = tree.layout(viewport(320.0, 200.0)).unwrap();
        let parsed_placements = parsed.layout(viewport(320.0, 200.0)).unwrap();
        // Compare layout data while ignoring reallocated ids.
        let strip = |list: &[HudPlacement]| {
            list.iter()
                .map(|placement| {
                    (
                        placement.rect,
                        placement.text.clone(),
                        placement.style,
                        placement.z,
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(strip(&original_roots), strip(&parsed_placements));
        let restored_node = parsed.node(parsed.roots()[0]).unwrap();
        assert_eq!(restored_node.text(), Some("root text \u{262f}"));
        assert!(restored_node.interactive());
        assert!(!parsed
            .node(parsed.children(parsed.roots()[0]).unwrap()[0])
            .unwrap()
            .visible());
        assert_eq!(restored_node.z(), -3);
    }

    #[test]
    fn json_accepts_out_of_order_records_and_preserves_child_order() {
        let json = r##"{
            "schema": 1,
            "nodes": [
                {"id": 20, "parent": 10, "visible": true,
                 "layout": {"kind": "anchor", "horizontal": "start", "vertical": "start", "offset": [0, 0], "size": [5, 5]},
                 "style": {"background": null, "text_color": "#FFFFFF", "padding": 0, "border_color": null, "border_width": 0},
                 "text": "second", "interactive": false, "z": 0},
                {"id": 10, "parent": null, "visible": true,
                 "layout": {"kind": "row", "gap": 0, "padding": 0},
                 "style": {"background": null, "text_color": "#FFFFFF", "padding": 0, "border_color": null, "border_width": 0},
                 "text": null, "interactive": false, "z": 0},
                {"id": 15, "parent": 10, "visible": true,
                 "layout": {"kind": "anchor", "horizontal": "start", "vertical": "start", "offset": [0, 0], "size": [5, 5]},
                 "style": {"background": null, "text_color": "#FFFFFF", "padding": 0, "border_color": null, "border_width": 0},
                 "text": "first", "interactive": false, "z": 0}
            ]
        }"##;
        let tree = HudTree::from_json_str(json).unwrap();
        let placements = tree.layout(viewport(100.0, 100.0)).unwrap();
        let texts: Vec<Option<&str>> = placements
            .iter()
            .filter_map(|placement| placement.text.as_deref())
            .map(Some)
            .collect();
        // Child ordering follows the order child records appear in the array.
        assert_eq!(texts, vec![Some("second"), Some("first")]);
    }

    #[test]
    fn json_rejects_strict_structural_errors() {
        let base = json::to_string(&sample_tree().to_json().unwrap()).unwrap();
        assert!(matches!(
            HudTree::from_json_str("{"),
            Err(HudError::Json(_))
        ));
        let schema_two = base.replace("\"schema\":1", "\"schema\":2");
        assert_eq!(
            HudTree::from_json_str(&schema_two).unwrap_err(),
            HudError::UnsupportedSchema(2)
        );
        let unknown_top = base.replace("\"schema\":1", "\"schema\":1,\"extra\":0");
        assert!(matches!(
            HudTree::from_json_str(&unknown_top),
            Err(HudError::InvalidJson(_))
        ));
        let unknown_node_key = base.replacen("\"z\":-3", "\"bogus\":1,\"z\":-3", 1);
        assert!(matches!(
            HudTree::from_json_str(&unknown_node_key),
            Err(HudError::InvalidJson(_))
        ));
        let unknown_kind = base.replacen("\"kind\":\"anchor\"", "\"kind\":\"grid\"", 1);
        assert!(matches!(
            HudTree::from_json_str(&unknown_kind),
            Err(HudError::InvalidJson(_))
        ));
        let unknown_layout_key =
            base.replacen("\"kind\":\"row\"", "\"kind\":\"row\",\"wrap\":true", 1);
        assert!(matches!(
            HudTree::from_json_str(&unknown_layout_key),
            Err(HudError::InvalidJson(_))
        ));
        let wrong_type = base.replacen("\"visible\":true", "\"visible\":1", 1);
        assert!(matches!(
            HudTree::from_json_str(&wrong_type),
            Err(HudError::InvalidJson(_))
        ));
        let duplicate_id = base.replacen("\"id\":2", "\"id\":1", 1);
        assert!(matches!(
            HudTree::from_json_str(&duplicate_id),
            Err(HudError::InvalidJson(_))
        ));
        let missing_parent = base.replacen("\"parent\":null", "\"parent\":999", 1);
        assert!(matches!(
            HudTree::from_json_str(&missing_parent),
            Err(HudError::InvalidJson(_))
        ));
        let cycle_json = r##"{"schema":1,"nodes":[
            {"id":1,"parent":2,"visible":true,"layout":{"kind":"row","gap":0,"padding":0},
             "style":{"background":null,"text_color":"#FFFFFF","padding":0,"border_color":null,"border_width":0},
             "text":null,"interactive":false,"z":0},
            {"id":2,"parent":1,"visible":true,"layout":{"kind":"row","gap":0,"padding":0},
             "style":{"background":null,"text_color":"#FFFFFF","padding":0,"border_color":null,"border_width":0},
             "text":null,"interactive":false,"z":0}
        ]}"##;
        assert!(matches!(
            HudTree::from_json_str(cycle_json),
            Err(HudError::InvalidJson(_))
        ));
        let bad_size = base.replacen("\"size\":[42,13]", "\"size\":[-1,13]", 1);
        assert_eq!(
            HudTree::from_json_str(&bad_size).unwrap_err(),
            HudError::InvalidSize
        );
        let bad_color = base.replacen("#FFFFFF", "#GGGGGG", 1);
        assert!(matches!(
            HudTree::from_json_str(&bad_color),
            Err(HudError::InvalidJson(_))
        ));
        let huge_text = base.replacen(
            "\"nested\"",
            &format!("\"{}\"", "a".repeat(MAX_TEXT_BYTES + 1)),
            1,
        );
        assert_eq!(
            HudTree::from_json_str(&huge_text).unwrap_err(),
            HudError::InvalidText
        );
        let bad_z = base.replacen("\"z\":-3", "\"z\":1.5", 1);
        assert!(matches!(
            HudTree::from_json_str(&bad_z),
            Err(HudError::InvalidJson(_))
        ));
        // A child of an anchor node is structurally rejected.
        let anchor_parent = r##"{"schema":1,"nodes":[
            {"id":1,"parent":null,"visible":true,
             "layout":{"kind":"anchor","horizontal":"start","vertical":"start","offset":[0,0],"size":[10,10]},
             "style":{"background":null,"text_color":"#FFFFFF","padding":0,"border_color":null,"border_width":0},
             "text":null,"interactive":false,"z":0},
            {"id":2,"parent":1,"visible":true,
             "layout":{"kind":"anchor","horizontal":"start","vertical":"start","offset":[0,0],"size":[10,10]},
             "style":{"background":null,"text_color":"#FFFFFF","padding":0,"border_color":null,"border_width":0},
             "text":null,"interactive":false,"z":0}
        ]}"##;
        assert_eq!(
            HudTree::from_json_str(anchor_parent).unwrap_err(),
            HudError::InvalidLayout
        );
    }

    #[test]
    fn json_rejects_depth_node_and_child_limits() {
        let node_json = |id: u64, parent: Option<u64>| {
            let parent_text = match parent {
                Some(parent_id) => parent_id.to_string(),
                None => "null".to_owned(),
            };
            format!(
                "{{\"id\":{id},\"parent\":{parent_text},\"visible\":true,\"layout\":{{\"kind\":\"column\",\"gap\":0,\"padding\":0}},\"style\":{{\"background\":null,\"text_color\":\"#FFFFFF\",\"padding\":0,\"border_color\":null,\"border_width\":0}},\"text\":null,\"interactive\":false,\"z\":0}}"
            )
        };
        let mut deep_nodes = Vec::new();
        for index in 0..=MAX_DEPTH + 1 {
            let parent = if index == 0 { None } else { Some(index as u64) };
            deep_nodes.push(node_json((index + 1) as u64, parent));
        }
        let deep = format!("{{\"schema\":1,\"nodes\":[{}]}}", deep_nodes.join(","));
        assert_eq!(
            HudTree::from_json_str(&deep).unwrap_err(),
            HudError::DepthExceeded {
                depth: MAX_DEPTH + 1,
                limit: MAX_DEPTH
            }
        );
        let mut many_nodes = Vec::new();
        for index in 0..=MAX_NODES {
            many_nodes.push(node_json((index + 1) as u64, None));
        }
        let many = format!("{{\"schema\":1,\"nodes\":[{}]}}", many_nodes.join(","));
        assert_eq!(
            HudTree::from_json_str(&many).unwrap_err(),
            HudError::TooManyNodes {
                count: MAX_NODES + 1,
                limit: MAX_NODES
            }
        );
        let mut too_many_children = Vec::new();
        too_many_children.push(node_json(1, None));
        for index in 0..=MAX_CHILDREN {
            too_many_children.push(node_json((index + 2) as u64, Some(1)));
        }
        let children = format!(
            "{{\"schema\":1,\"nodes\":[{}]}}",
            too_many_children.join(",")
        );
        assert_eq!(
            HudTree::from_json_str(&children).unwrap_err(),
            HudError::TooManyChildren {
                count: MAX_CHILDREN + 1,
                limit: MAX_CHILDREN
            }
        );
    }

    #[test]
    fn json_errors_have_display_error_and_source_chain() {
        let from_parse = HudTree::from_json_str("{").unwrap_err();
        assert!(matches!(from_parse, HudError::Json(_)));
        assert!(!from_parse.to_string().is_empty());
        assert!(from_parse.source().is_some());
        let from_schema = HudTree::from_json_str("{\"schema\":9,\"nodes\":[]}").unwrap_err();
        assert_eq!(from_schema, HudError::UnsupportedSchema(9));
        assert!(from_schema.to_string().contains("schema version 9"));
        assert!(from_schema.source().is_none());
        let json_error = HudError::from(json::JsonError::Type);
        assert_eq!(json_error, HudError::Json(json::JsonError::Type));
        assert!(json_error.source().is_some());
        let ui_error = HudError::from(UiError::NonFiniteValue { context: "x" });
        assert_eq!(ui_error, HudError::NonFinite);
        let ui_range = HudError::from(UiError::InvalidRange {
            context: "x",
            value: -1.0,
        });
        assert_eq!(ui_range, HudError::InvalidSize);
        assert!(ui_error.to_string().contains("non-finite"));
    }

    #[test]
    fn empty_tree_json_and_layout_round_trip() {
        let tree = HudTree::new();
        let text = tree.to_json_str().unwrap();
        let restored = HudTree::from_json_str(&text).unwrap();
        assert!(restored.is_empty());
        assert_eq!(restored.to_json_str().unwrap(), text);
        assert!(restored.layout(viewport(100.0, 100.0)).unwrap().is_empty());
        assert_eq!(
            restored.hit_test(viewport(100.0, 100.0), Vec2::new(1.0, 1.0)),
            Ok(None)
        );
        assert!(restored
            .to_draw_list(viewport(100.0, 100.0))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn rejects_invalid_geometry_limits_and_deep_nesting() {
        let mut tree = HudTree::new();
        let bad = anchor(
            HudAlign::Start,
            HudAlign::Start,
            [f32::NAN, 0.0],
            [1.0, 1.0],
        );
        let err = tree.add_node(None, spec(bad)).unwrap_err();
        assert!(matches!(err, HudError::NonFinite));

        let bad = anchor(HudAlign::Start, HudAlign::Start, [0.0, 0.0], [1.0, -1.0]);
        let err = tree.add_node(None, spec(bad)).unwrap_err();
        assert!(matches!(err, HudError::InvalidSize));

        let mut tree = HudTree::new();
        let mut parent = tree
            .add_node(
                None,
                spec(HudLayout::Column {
                    gap: 0.0,
                    padding: 0.0,
                }),
            )
            .unwrap();
        let mut depth = 0usize; // parent depth
        while depth < MAX_DEPTH {
            parent = tree
                .add_node(
                    Some(parent),
                    spec(HudLayout::Column {
                        gap: 0.0,
                        padding: 0.0,
                    }),
                )
                .unwrap();
            depth += 1;
        }
        let err = tree
            .add_node(
                Some(parent),
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [1.0, 1.0],
                )),
            )
            .unwrap_err();
        assert!(matches!(err, HudError::DepthExceeded { .. }));

        let mut tree = HudTree::new();
        let container = tree
            .add_node(
                None,
                spec(HudLayout::Row {
                    gap: 0.0,
                    padding: 0.0,
                }),
            )
            .unwrap();
        for _ in 0..MAX_CHILDREN {
            tree.add_node(
                Some(container),
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [1.0, 1.0],
                )),
            )
            .unwrap();
        }
        let err = tree
            .add_node(
                Some(container),
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [1.0, 1.0],
                )),
            )
            .unwrap_err();
        assert!(matches!(err, HudError::TooManyChildren { .. }));
    }

    #[test]
    fn layout_is_deterministic_and_handles_empty_zero_size_edge_cases() {
        let mut tree = HudTree::new();
        let root = tree
            .add_node(
                None,
                spec(HudLayout::Row {
                    gap: 2.0,
                    padding: 0.0,
                }),
            )
            .unwrap();
        let a = tree
            .add_node(
                Some(root),
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [10.0, 0.0],
                )),
            )
            .unwrap();
        let empty = tree
            .add_node(
                Some(root),
                spec(HudLayout::Column {
                    gap: 0.0,
                    padding: 0.0,
                }),
            )
            .unwrap();
        let b = tree
            .add_node(
                Some(root),
                spec(anchor(
                    HudAlign::Start,
                    HudAlign::Start,
                    [0.0, 0.0],
                    [10.0, 5.0],
                )),
            )
            .unwrap();
        let vp = viewport(100.0, 20.0);
        let p1 = tree.layout(vp).unwrap();
        let p2 = tree.layout(vp).unwrap();
        assert_eq!(p1, p2);
        assert_eq!(
            p1.iter().map(|p| p.node).collect::<Vec<_>>(),
            vec![root, a, empty, b]
        );
        let pa = p1.iter().find(|p| p.node == a).unwrap();
        let pb = p1.iter().find(|p| p.node == b).unwrap();
        assert_rect(pa.rect, 0.0, 0.0, 10.0, 0.0);
        assert_rect(pb.rect, 90.0, 0.0, 100.0, 5.0);
    }

    #[test]
    fn layout_benchmark_smoke() {
        let mut tree = HudTree::new();
        let root = tree
            .add_node(
                None,
                spec(HudLayout::Column {
                    gap: 1.0,
                    padding: 0.0,
                }),
            )
            .unwrap();
        for i in 0..128u32 {
            let row = tree
                .add_node(
                    Some(root),
                    spec(HudLayout::Row {
                        gap: 1.0,
                        padding: 0.0,
                    }),
                )
                .unwrap();
            for j in 0..4u32 {
                let _ = tree
                    .add_node(
                        Some(row),
                        spec(anchor(
                            HudAlign::Start,
                            HudAlign::Start,
                            [0.0, 0.0],
                            [10.0 + j as f32, 8.0 + (i % 3) as f32],
                        )),
                    )
                    .unwrap();
            }
        }
        let vp = viewport(2000.0, 2000.0);
        let t0 = std::time::Instant::now();
        let a = tree.layout(vp).unwrap();
        let b = tree.layout(vp).unwrap();
        let dt = t0.elapsed();
        assert_eq!(a, b);
        assert!(!a.is_empty());
        assert!(dt.as_secs() < 5, "layout smoke too slow: {dt:?}");
    }

    #[test]
    fn library_source_has_no_forbidden_patterns() {
        let source = include_str!("ui_hud.rs");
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
