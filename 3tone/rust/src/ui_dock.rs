//! Docking model for the editor: binary split tree, tabbed leaves, and floating panels.
//!
//! The module is a pure, deterministic state model. It owns no renderer, window, or
//! platform state; [`DockLayout::layout`] projects the tree onto logical-pixel
//! rectangles that a frontend can draw. Floating panels are kept in a separate list
//! and are never part of the split tree.
//!
//! # Tree invariants
//! - The root is either empty (`None`) or a non-empty `Node`.
//! - Every leaf has at least one tab, at most [`MAX_TABS_PER_LEAF`] tabs, and a
//!   valid `active` index into its `tabs` vector.
//! - Every leaf or split is non-empty; a split always has exactly two children.
//! - Every [`PanelId`] occurs at most once across all leaves and floating entries.
//! - A split ratio is finite and within [`MIN_RATIO`]`..=`[`MAX_RATIO`].
//! - `MAX_PANELS` bounds the total number of open panels (tabs plus floating).
//! - `MAX_DEPTH` bounds split nesting: a leaf at the root has depth `0`, splitting a
//!   leaf at depth `d` produces children at depth `d + 1`, and depth may not exceed
//!   [`MAX_DEPTH`].
//! - Every mutation validates all inputs and limits before changing state; errors
//!   never leave partial mutations.
//! - Focus (`focused`) is either `None` for an empty layout or an open panel.
//!
//! # Ratio policy
//! - Split operations clamp finite ratios into [`MIN_RATIO`]`..=`[`MAX_RATIO`]
//!   and reject non-finite ratios with [`DockError::InvalidRatio`].
//! - JSON parsing is strict: finite ratios outside the inclusive range are rejected
//!   with [`DockError::InvalidRatio`].
//! - [`DockLayout::set_split_ratio`] addresses a split by its tree path (empty path is
//!   the root; `false` is `first`, `true` is `second`), clamps finite ratios into
//!   [`MIN_RATIO`]`..=`[`MAX_RATIO`], and rejects non-finite ratios with
//!   [`DockError::InvalidRatio`]. Unknown paths fail with [`DockError::UnknownSplit`]
//!   without mutation.
//!
//! # Splitter policy
//! - [`DockLayout::splitter_handles`] traverses splits depth-first (`first` before
//!   `second`) and returns a [`DockSplitter`] for each split in pre-order.
//! - Each handle is a thin logical-pixel band of thickness [`SPLITTER_THICKNESS`]
//!   centered on the split boundary and spanning the full parent extent on the
//!   perpendicular axis. It always lies inside its parent rectangle because the split
//!   position keeps at least [`MIN_LEAF_SIZE`] on both sides.
//!
//! # Layout policy
//! - A non-empty tree requires a finite valid viewport at least [`MIN_LEAF_SIZE`]
//!   wide and high, otherwise [`DockError::InvalidGeometry`]. An empty tree returns
//!   an empty layout after validating that the viewport is a finite ordered rect.
//! - A split along its axis requires the parent extent to be at least
//!   `2 * MIN_LEAF_SIZE` and splits it proportionally to the stored ratio. The split
//!   position is clamped so both children receive at least [`MIN_LEAF_SIZE`]; a
//!   parent that is too small fails with [`DockError::InvalidGeometry`].
//! - `SplitDir::Horizontal` places `first` on the left and `second` on the right
//!   (split along X); `SplitDir::Vertical` places `first` on top and `second` below
//!   (split along Y). Both children exactly partition the parent rectangle, so leaf
//!   interiors never overlap and all leaves stay inside the viewport.
//! - Leaves are traversed depth-first, `first` before `second`; each leaf yields one
//!   [`DockPlacement`] containing its rect, active panel, tabs, and active index.
//!   Floating panels are excluded from [`DockLayout::layout`] and remain available via
//!   [`DockLayout::floating`].
//!
//! # Focus and tab rules
//! - Each leaf stores its own active tab index. The global `focused` panel is tracked
//!   for the whole layout; focusing or opening a docked panel also makes it the active
//!   tab of its leaf.
//! - Opening an already open panel focuses it instead of creating a duplicate.
//! - A newly opened panel becomes a tab in the focused docked leaf, or in the last
//!   leaf in traversal order when focus is floating or absent; the new tab becomes
//!   active and focused.
//! - Closing the active tab of a leaf activates the tab that takes the same index, or
//!   the new last tab when the closed tab was at the end. Closing a leaf's last tab
//!   removes the leaf and collapses its parent split. If the closed panel was focused,
//!   focus falls back to the first leaf's active tab, then to the first floating
//!   panel, then to `None`.
//!
//! # JSON schema 1
//! ```json
//! {
//!   "schema": 1,
//!   "root": null,
//!   "floating": [
//!     {
//!       "panel": 1,
//!       "rect": {
//!         "min": { "x": 10.0, "y": 20.0 },
//!         "max": { "x": 110.0, "y": 120.0 }
//!       }
//!     }
//!   ]
//! }
//! ```
//! - `root` is `null` or a node object. Leaf nodes have exactly
//!   `{"kind":"leaf","tabs":[...],"active":n}`; split nodes have exactly
//!   `{"kind":"split","dir":"horizontal"|"vertical","ratio":0.x,"first":node,
//!   "second":node}`.
//! - Unknown keys, missing keys, wrong types, duplicate panel ids, empty leaves,
//!   out-of-range active indices, invalid directions, non-positive or non-finite
//!   floating rects, invalid ratios, and limit/depth violations are rejected.
//! - Focus is not persisted; loading restores focus to the active tab of the first
//!   leaf, or to the first floating panel when the tree is empty.
//! - Panel ids are emitted as JSON integers up to `2^53 - 1`. Because the shared
//!   [`crate::json`] value layer stores numbers as `f64`, larger ids (common for
//!   [`PanelId::named`]) are emitted as canonical decimal strings and the parser
//!   accepts both forms; numeric ids above `2^53 - 1` are rejected to prevent silent
//!   precision loss. This keeps round-trips exact for every `u64` id.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::json::{self, Value as JsonValue};
use crate::ogon::{self, OgonValue};
use crate::ui_core::{Rect, Vec2};

// ---------------------------------------------------------------------------
// Limits and schema
// ---------------------------------------------------------------------------

/// Maximum number of open panels across the split tree and floating list.
pub const MAX_PANELS: usize = 256;

/// Maximum split nesting depth (number of ancestor splits of a leaf).
pub const MAX_DEPTH: usize = 32;

/// Maximum number of tabs in one leaf.
pub const MAX_TABS_PER_LEAF: usize = 64;

/// Minimum allowed split ratio.
pub const MIN_RATIO: f32 = 0.1;

/// Maximum allowed split ratio.
pub const MAX_RATIO: f32 = 0.9;

/// Minimum logical extent of a leaf along both axes during layout.
pub const MIN_LEAF_SIZE: f32 = 8.0;

/// Thickness in logical pixels of a splitter hit/draw band centered on a split boundary.
pub const SPLITTER_THICKNESS: f32 = 6.0;

/// Current JSON schema version.
pub const DOCK_SCHEMA: u64 = 1;

/// Largest integer that the shared `f64`-based JSON number layer represents
/// unambiguously and whose successor is beyond exact `f64` integer range.
const MAX_SAFE_JSON_INT: u64 = 9_007_199_254_740_991;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Typed errors produced by dock layout operations and persistence.
#[derive(Clone, Debug, PartialEq)]
pub enum DockError {
    /// The panel is not open in the layout (neither docked nor floating).
    UnknownPanel(PanelId),
    /// The panel is already open where the operation requires a new panel.
    PanelAlreadyOpen(PanelId),
    /// The panel exists in the tree, but the operation requires it to be floating.
    NotFloating(PanelId),
    /// The panel exists in the floating list, but the operation requires a docked tab.
    NotDocked(PanelId),
    /// A tree path does not name a split node (empty path names the root).
    UnknownSplit(Vec<bool>),
    /// A rectangle is non-finite, inverted, or does not have positive width and height.
    InvalidRect,
    /// A split ratio is non-finite or outside [`MIN_RATIO`]`..=`[`MAX_RATIO`].
    InvalidRatio(f32),
    /// Splitting would create a leaf deeper than [`MAX_DEPTH`].
    DepthExceeded {
        /// Requested depth that exceeded the limit.
        depth: usize,
        /// Configured maximum depth.
        limit: usize,
    },
    /// Adding a panel would exceed [`MAX_PANELS`].
    TooManyPanels {
        /// Requested total panel count.
        count: usize,
        /// Configured maximum panel count.
        limit: usize,
    },
    /// Adding a tab to a leaf would exceed [`MAX_TABS_PER_LEAF`].
    TooManyTabs {
        /// Requested tab count in the leaf.
        count: usize,
        /// Configured maximum tab count per leaf.
        limit: usize,
    },
    /// A layout or validation step encountered an impossible geometry or tree shape.
    InvalidGeometry,
    /// No docked panel is focused, so focused splitting has no target leaf.
    NoFocusedPanel,
    /// JSON structure, keys, types, or semantic content are invalid.
    InvalidJson(String),
    /// The JSON schema version is not supported.
    UnsupportedSchema(u64),
    /// The shared JSON parser or writer rejected the document.
    Json(json::JsonError),
    /// OGON structure, keys, types, or semantic content are invalid.
    InvalidOgon(String),
    /// The shared OGON parser or writer rejected the document.
    Ogon(ogon::OgonError),
}

impl fmt::Display for DockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownPanel(panel) => write!(f, "unknown dock panel {panel}"),
            Self::PanelAlreadyOpen(panel) => write!(f, "dock panel {panel} is already open"),
            Self::NotFloating(panel) => write!(f, "dock panel {panel} is not floating"),
            Self::NotDocked(panel) => write!(f, "dock panel {panel} is not docked"),
            Self::UnknownSplit(path) => write!(f, "unknown dock split path {path:?}"),
            Self::InvalidRect => {
                f.write_str("invalid dock rectangle: expected finite positive width and height")
            }
            Self::InvalidRatio(value) => write!(
                f,
                "invalid split ratio {value}: expected finite value in {MIN_RATIO}..={MAX_RATIO}"
            ),
            Self::DepthExceeded { depth, limit } => {
                write!(f, "dock depth {depth} exceeds maximum {limit}")
            }
            Self::TooManyPanels { count, limit } => {
                write!(f, "dock panel count {count} exceeds maximum {limit}")
            }
            Self::TooManyTabs { count, limit } => {
                write!(f, "leaf tab count {count} exceeds maximum {limit}")
            }
            Self::InvalidGeometry => {
                f.write_str("invalid dock geometry: viewport or split extent is too small")
            }
            Self::NoFocusedPanel => f.write_str("no focused docked panel to split"),
            Self::InvalidJson(message) => write!(f, "invalid dock JSON: {message}"),
            Self::UnsupportedSchema(version) => {
                write!(f, "unsupported dock JSON schema version {version}")
            }
            Self::Json(error) => write!(f, "dock JSON error: {error}"),
            Self::InvalidOgon(message) => write!(f, "invalid dock OGON: {message}"),
            Self::Ogon(error) => write!(f, "dock OGON error: {error}"),
        }
    }
}

impl std::error::Error for DockError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(error) => Some(error),
            Self::Ogon(error) => Some(error),
            _ => None,
        }
    }
}

impl From<json::JsonError> for DockError {
    fn from(error: json::JsonError) -> Self {
        Self::Json(error)
    }
}

impl From<ogon::OgonError> for DockError {
    fn from(error: ogon::OgonError) -> Self {
        Self::Ogon(error)
    }
}

fn invalid_json(message: impl Into<String>) -> DockError {
    DockError::InvalidJson(message.into())
}

fn invalid_ogon(message: impl Into<String>) -> DockError {
    DockError::InvalidOgon(message.into())
}

// ---------------------------------------------------------------------------
// Public value types
// ---------------------------------------------------------------------------

/// Stable logical panel identifier.
///
/// [`PanelId::named`] hashes a UTF-8 name with 64-bit FNV-1a, so names stay stable
/// across sessions and platforms without `RandomState` or time.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PanelId(u64);

impl PanelId {
    /// Wrap a raw identifier.
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Derive a deterministic identifier from a UTF-8 name using FNV-1a 64.
    #[must_use]
    pub fn named(name: &str) -> Self {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for byte in name.as_bytes() {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Self(hash)
    }

    /// Return the raw identifier.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for PanelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Direction of a binary split.
///
/// `Horizontal` places `first` left and `second` right (split along X); `Vertical`
/// places `first` on top and `second` below (split along Y).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SplitDir {
    /// Children sit left/right and divide the horizontal extent.
    Horizontal,
    /// Children sit top/bottom and divide the vertical extent.
    Vertical,
}

impl SplitDir {
    /// Lowercase name used in the JSON schema.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Horizontal => "horizontal",
            Self::Vertical => "vertical",
        }
    }
}

impl fmt::Display for SplitDir {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A floating panel with a validated logical-pixel rectangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatingPanel {
    /// Panel displayed by the floating window.
    pub panel: PanelId,
    /// Logical-pixel rectangle; must be finite with positive width and height.
    pub rect: Rect,
}

impl FloatingPanel {
    /// Create a floating panel, validating that `rect` is finite and positive.
    pub fn new(panel: PanelId, rect: Rect) -> Result<Self, DockError> {
        Ok(Self {
            panel,
            rect: validate_positive_rect(rect)?,
        })
    }
}

/// Tabs and active index of one dock leaf, returned in traversal order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DockLeaf {
    /// Tabs in insertion order.
    pub tabs: Vec<PanelId>,
    /// Index of the active tab in `tabs`.
    pub active: usize,
}

/// Geometry and tab data for one leaf produced by [`DockLayout::layout`].
#[derive(Clone, Debug, PartialEq)]
pub struct DockPlacement {
    /// Logical-pixel rectangle of the whole leaf (tab strip plus content).
    pub rect: Rect,
    /// Panel active in this leaf.
    pub panel: PanelId,
    /// Tabs in insertion order.
    pub tabs: Vec<PanelId>,
    /// Index of the active tab in `tabs`.
    pub active: usize,
}

/// Splitter handle produced by [`DockLayout::splitter_handles`].
///
/// `path` addresses the split node in the tree (`false` = `first`, `true` = `second`,
/// empty = root). `rect` is the logical-pixel handle band centered on the split
/// boundary with thickness [`SPLITTER_THICKNESS`].
#[derive(Clone, Debug, PartialEq)]
pub struct DockSplitter {
    /// Tree path from the root to the split node.
    pub path: Vec<bool>,
    /// Split axis.
    pub dir: SplitDir,
    /// Logical-pixel hit/draw band around the split boundary.
    pub rect: Rect,
    /// Current split ratio.
    pub ratio: f32,
}

/// Private binary split-tree node.
#[derive(Clone, Debug, PartialEq)]
enum Node {
    Leaf {
        tabs: Vec<PanelId>,
        active: usize,
    },
    Split {
        dir: SplitDir,
        ratio: f32,
        first: Box<Node>,
        second: Box<Node>,
    },
}

/// Outcome of removing a panel from a subtree.
struct Removal {
    /// Replacement subtree, or `None` when the subtree became empty.
    node: Option<Node>,
    /// Whether the panel was found and removed.
    removed: bool,
}

impl Node {
    fn contains(&self, panel: PanelId) -> bool {
        match self {
            Self::Leaf { tabs, .. } => tabs.contains(&panel),
            Self::Split { first, second, .. } => first.contains(panel) || second.contains(panel),
        }
    }

    fn panel_count(&self) -> usize {
        match self {
            Self::Leaf { tabs, .. } => tabs.len(),
            Self::Split { first, second, .. } => {
                first.panel_count().saturating_add(second.panel_count())
            }
        }
    }

    fn active_panel_of(&self) -> Option<PanelId> {
        match self {
            Self::Leaf { tabs, active } => tabs.get(*active).copied(),
            Self::Split { first, second, .. } => {
                first.active_panel_of().or_else(|| second.active_panel_of())
            }
        }
    }

    fn collect_panels(&self, out: &mut Vec<PanelId>) {
        match self {
            Self::Leaf { tabs, .. } => out.extend_from_slice(tabs),
            Self::Split { first, second, .. } => {
                first.collect_panels(out);
                second.collect_panels(out);
            }
        }
    }

    fn collect_leaves(&self, out: &mut Vec<DockLeaf>) {
        match self {
            Self::Leaf { tabs, active } => out.push(DockLeaf {
                tabs: tabs.clone(),
                active: *active,
            }),
            Self::Split { first, second, .. } => {
                first.collect_leaves(out);
                second.collect_leaves(out);
            }
        }
    }

    fn leaf_data(&self, panel: PanelId) -> Option<(&[PanelId], usize)> {
        match self {
            Self::Leaf { tabs, active } => {
                tabs.contains(&panel).then_some((tabs.as_slice(), *active))
            }
            Self::Split { first, second, .. } => {
                first.leaf_data(panel).or_else(|| second.leaf_data(panel))
            }
        }
    }

    fn leaf_depth(&self, panel: PanelId) -> Option<usize> {
        match self {
            Self::Leaf { tabs, .. } => tabs.contains(&panel).then_some(0),
            Self::Split { first, second, .. } => {
                if first.contains(panel) {
                    first.leaf_depth(panel).map(|depth| depth + 1)
                } else if second.contains(panel) {
                    second.leaf_depth(panel).map(|depth| depth + 1)
                } else {
                    None
                }
            }
        }
    }

    fn shares_leaf(&self, left: PanelId, right: PanelId) -> bool {
        match self {
            Self::Leaf { tabs, .. } => tabs.contains(&left) && tabs.contains(&right),
            Self::Split { first, second, .. } => {
                first.shares_leaf(left, right) || second.shares_leaf(left, right)
            }
        }
    }

    fn last_leaf_tab_count(&self) -> usize {
        match self {
            Self::Leaf { tabs, .. } => tabs.len(),
            Self::Split { second, .. } => second.last_leaf_tab_count(),
        }
    }

    /// Make `panel` active in the leaf containing it. Returns `true` if found.
    fn activate_in_tree(&mut self, panel: PanelId) -> bool {
        match self {
            Self::Leaf { tabs, active } => match tabs.iter().position(|tab| *tab == panel) {
                Some(index) => {
                    *active = index;
                    true
                }
                None => false,
            },
            Self::Split { first, second, .. } => {
                if first.contains(panel) {
                    first.activate_in_tree(panel)
                } else if second.contains(panel) {
                    second.activate_in_tree(panel)
                } else {
                    false
                }
            }
        }
    }

    /// Append `panel` to the leaf containing `anchor`. Returns `true` if found.
    fn append_tab(&mut self, anchor: PanelId, panel: PanelId) -> bool {
        match self {
            Self::Leaf { tabs, active } => {
                if !tabs.contains(&anchor) {
                    return false;
                }
                tabs.push(panel);
                *active = tabs.len().saturating_sub(1);
                true
            }
            Self::Split { first, second, .. } => {
                if first.contains(anchor) {
                    first.append_tab(anchor, panel)
                } else if second.contains(anchor) {
                    second.append_tab(anchor, panel)
                } else {
                    false
                }
            }
        }
    }

    /// Append `panel` to the last leaf in traversal order.
    fn append_to_last_leaf(&mut self, panel: PanelId) {
        match self {
            Self::Leaf { tabs, active } => {
                tabs.push(panel);
                *active = tabs.len().saturating_sub(1);
            }
            Self::Split { second, .. } => second.append_to_last_leaf(panel),
        }
    }

    /// Replace the leaf containing `anchor` with a split of the existing leaf and
    /// a new leaf containing `new_panel`.
    fn replace_leaf_with_split(
        &mut self,
        anchor: PanelId,
        dir: SplitDir,
        ratio: f32,
        new_panel: PanelId,
    ) -> bool {
        match self {
            Self::Leaf { tabs, active } => {
                if !tabs.contains(&anchor) {
                    return false;
                }
                let existing = Self::Leaf {
                    tabs: tabs.clone(),
                    active: *active,
                };
                let created = Self::Leaf {
                    tabs: vec![new_panel],
                    active: 0,
                };
                *self = Self::Split {
                    dir,
                    ratio,
                    first: Box::new(existing),
                    second: Box::new(created),
                };
                true
            }
            Self::Split { first, second, .. } => {
                if first.contains(anchor) {
                    first.replace_leaf_with_split(anchor, dir, ratio, new_panel)
                } else if second.contains(anchor) {
                    second.replace_leaf_with_split(anchor, dir, ratio, new_panel)
                } else {
                    false
                }
            }
        }
    }
}

fn active_after_removal(index: usize, active: usize, len_before: usize) -> usize {
    let len_after = len_before.saturating_sub(1);
    let mut next = if index < active {
        active.saturating_sub(1)
    } else {
        active
    };
    if next >= len_after {
        next = len_after.saturating_sub(1);
    }
    next
}

fn remove_from_node(node: Node, panel: PanelId) -> Removal {
    match node {
        Node::Leaf {
            mut tabs,
            mut active,
        } => {
            let Some(index) = tabs.iter().position(|tab| *tab == panel) else {
                return Removal {
                    node: Some(Node::Leaf { tabs, active }),
                    removed: false,
                };
            };
            tabs.remove(index);
            if tabs.is_empty() {
                return Removal {
                    node: None,
                    removed: true,
                };
            }
            active = active_after_removal(index, active, tabs.len() + 1);
            Removal {
                node: Some(Node::Leaf { tabs, active }),
                removed: true,
            }
        }
        Node::Split {
            dir,
            ratio,
            first,
            second,
        } => {
            if first.contains(panel) {
                let outcome = remove_from_node(*first, panel);
                if !outcome.removed {
                    return Removal {
                        node: outcome.node.map(|old_first| Node::Split {
                            dir,
                            ratio,
                            first: Box::new(old_first),
                            second,
                        }),
                        removed: false,
                    };
                }
                match outcome.node {
                    Some(new_first) => Removal {
                        node: Some(Node::Split {
                            dir,
                            ratio,
                            first: Box::new(new_first),
                            second,
                        }),
                        removed: true,
                    },
                    None => Removal {
                        node: Some(*second),
                        removed: true,
                    },
                }
            } else if second.contains(panel) {
                let outcome = remove_from_node(*second, panel);
                if !outcome.removed {
                    return Removal {
                        node: outcome.node.map(|old_second| Node::Split {
                            dir,
                            ratio,
                            first,
                            second: Box::new(old_second),
                        }),
                        removed: false,
                    };
                }
                match outcome.node {
                    Some(new_second) => Removal {
                        node: Some(Node::Split {
                            dir,
                            ratio,
                            first,
                            second: Box::new(new_second),
                        }),
                        removed: true,
                    },
                    None => Removal {
                        node: Some(*first),
                        removed: true,
                    },
                }
            } else {
                Removal {
                    node: Some(Node::Split {
                        dir,
                        ratio,
                        first,
                        second,
                    }),
                    removed: false,
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

/// Owned docking layout: split tree, tabs, floating panels, and focus.
#[derive(Clone, Debug, PartialEq)]
pub struct DockLayout {
    root: Option<Node>,
    floating: Vec<FloatingPanel>,
    focused: Option<PanelId>,
}

impl Default for DockLayout {
    fn default() -> Self {
        Self::new()
    }
}

impl DockLayout {
    /// Create an empty layout.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            root: None,
            floating: Vec::new(),
            focused: None,
        }
    }

    /// Whether the layout has no docked or floating panels.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.root.is_none() && self.floating.is_empty()
    }

    /// Total number of open panels (docked tabs plus floating panels).
    #[must_use]
    pub fn panel_count(&self) -> usize {
        let tree = self.root.as_ref().map_or(0, Node::panel_count);
        tree.saturating_add(self.floating.len())
    }

    /// All open panels in deterministic order: tree panels in tab/traversal order,
    /// then floating panels in list order.
    #[must_use]
    pub fn panels(&self) -> Vec<PanelId> {
        let mut panels = Vec::with_capacity(self.panel_count());
        if let Some(root) = &self.root {
            root.collect_panels(&mut panels);
        }
        panels.extend(self.floating.iter().map(|entry| entry.panel));
        panels
    }

    /// Docked leaves in deterministic first-to-second traversal order.
    #[must_use]
    pub fn leaves(&self) -> Vec<DockLeaf> {
        let mut leaves = Vec::new();
        if let Some(root) = &self.root {
            root.collect_leaves(&mut leaves);
        }
        leaves
    }

    /// Floating panels in insertion order.
    #[must_use]
    pub fn floating(&self) -> &[FloatingPanel] {
        &self.floating
    }

    /// Currently focused panel, if any.
    #[must_use]
    pub fn focused(&self) -> Option<PanelId> {
        self.focused
    }

    /// The globally focused panel (docked or floating).
    #[must_use]
    pub fn active_panel(&self) -> Option<PanelId> {
        self.focused
    }

    /// Whether the panel is open in the tree or floating list.
    #[must_use]
    pub fn is_open(&self, panel: PanelId) -> bool {
        self.is_docked(panel) || self.floating.iter().any(|entry| entry.panel == panel)
    }

    fn is_docked(&self, panel: PanelId) -> bool {
        self.root.as_ref().is_some_and(|root| root.contains(panel))
    }

    fn activate_docked(&mut self, panel: PanelId) -> bool {
        let Some(root) = self.root.as_mut() else {
            return false;
        };
        if root.activate_in_tree(panel) {
            self.focused = Some(panel);
            true
        } else {
            false
        }
    }

    /// Open a panel as a tab, or focus it if it is already docked or floating.
    ///
    /// New panels join the focused docked leaf, or the last leaf in traversal order
    /// when focus is floating or absent. A new tab becomes active and focused.
    pub fn open_panel(&mut self, panel: PanelId) -> Result<(), DockError> {
        if self.is_docked(panel) {
            if self.activate_docked(panel) {
                return Ok(());
            }
            return Err(DockError::UnknownPanel(panel));
        }
        if self.floating.iter().any(|entry| entry.panel == panel) {
            self.focused = Some(panel);
            return Ok(());
        }
        let count = self.panel_count();
        if count >= MAX_PANELS {
            return Err(DockError::TooManyPanels {
                count: count.saturating_add(1),
                limit: MAX_PANELS,
            });
        }
        if let Some(root) = self.root.as_mut() {
            let target_anchor = self.focused.filter(|focused| root.contains(*focused));
            let target_len = match target_anchor {
                Some(anchor) => root.leaf_data(anchor).map_or(0, |(tabs, _)| tabs.len()),
                None => root.last_leaf_tab_count(),
            };
            if target_len >= MAX_TABS_PER_LEAF {
                return Err(DockError::TooManyTabs {
                    count: target_len.saturating_add(1),
                    limit: MAX_TABS_PER_LEAF,
                });
            }
            let added = if let Some(anchor) = target_anchor {
                root.append_tab(anchor, panel)
            } else {
                root.append_to_last_leaf(panel);
                true
            };
            if !added {
                return Err(DockError::InvalidGeometry);
            }
        } else {
            self.root = Some(Node::Leaf {
                tabs: vec![panel],
                active: 0,
            });
        }
        self.focused = Some(panel);
        Ok(())
    }

    /// Close a docked tab or floating panel.
    ///
    /// Removing the last tab of a leaf deletes the leaf and collapses its parent
    /// split. An unknown panel returns [`DockError::UnknownPanel`] without mutation.
    pub fn close_panel(&mut self, panel: PanelId) -> Result<(), DockError> {
        let was_focused = self.focused == Some(panel);
        if self.is_docked(panel) {
            let focus_candidate = if was_focused {
                self.root
                    .as_ref()
                    .and_then(|root| root.leaf_data(panel))
                    .and_then(|(tabs, active)| {
                        let index = tabs.iter().position(|tab| *tab == panel)?;
                        let len_after = tabs.len().checked_sub(1)?;
                        if len_after == 0 {
                            return None;
                        }
                        let next = active_after_removal(index, active, tabs.len());
                        tabs.iter().copied().filter(|tab| *tab != panel).nth(next)
                    })
            } else {
                None
            };
            let Some(root) = self.root.take() else {
                return Err(DockError::UnknownPanel(panel));
            };
            let backup = root.clone();
            let removal = remove_from_node(root, panel);
            if !removal.removed {
                self.root = Some(backup);
                return Err(DockError::UnknownPanel(panel));
            }
            self.root = removal.node;
            if was_focused {
                self.focused = focus_candidate
                    .or_else(|| self.root.as_ref().and_then(Node::active_panel_of))
                    .or_else(|| self.floating.first().map(|entry| entry.panel));
            }
            Ok(())
        } else if let Some(index) = self.floating.iter().position(|entry| entry.panel == panel) {
            self.floating.remove(index);
            if was_focused {
                self.focused = self
                    .root
                    .as_ref()
                    .and_then(Node::active_panel_of)
                    .or_else(|| self.floating.first().map(|entry| entry.panel));
            }
            Ok(())
        } else {
            Err(DockError::UnknownPanel(panel))
        }
    }

    /// Focus a docked or floating panel.
    ///
    /// For a docked panel, this also activates its tab in the leaf.
    pub fn focus_panel(&mut self, panel: PanelId) -> Result<(), DockError> {
        if self.is_docked(panel) {
            if self.activate_docked(panel) {
                return Ok(());
            }
            return Err(DockError::UnknownPanel(panel));
        }
        if self.floating.iter().any(|entry| entry.panel == panel) {
            self.focused = Some(panel);
            return Ok(());
        }
        Err(DockError::UnknownPanel(panel))
    }

    /// Activate a docked tab in its leaf and focus it.
    pub fn activate_tab(&mut self, panel: PanelId) -> Result<(), DockError> {
        if self.is_docked(panel) {
            if self.activate_docked(panel) {
                return Ok(());
            }
            Err(DockError::UnknownPanel(panel))
        } else if self.floating.iter().any(|entry| entry.panel == panel) {
            Err(DockError::NotDocked(panel))
        } else {
            Err(DockError::UnknownPanel(panel))
        }
    }

    /// Split the leaf containing `panel_in_leaf`, placing `new_panel` in a new
    /// second leaf (right or bottom of the existing leaf, which becomes first).
    ///
    /// Finite ratios are clamped into [`MIN_RATIO`]`..=`[`MAX_RATIO`]; non-finite
    /// ratios fail with [`DockError::InvalidRatio`]. The new panel becomes focused.
    pub fn split_leaf(
        &mut self,
        panel_in_leaf: PanelId,
        dir: SplitDir,
        ratio: f32,
        new_panel: PanelId,
    ) -> Result<(), DockError> {
        if !self.is_open(panel_in_leaf) {
            return Err(DockError::UnknownPanel(panel_in_leaf));
        }
        if self
            .floating
            .iter()
            .any(|entry| entry.panel == panel_in_leaf)
        {
            return Err(DockError::NotDocked(panel_in_leaf));
        }
        if self.is_open(new_panel) {
            return Err(DockError::PanelAlreadyOpen(new_panel));
        }
        let clamped = clamp_ratio(ratio)?;
        let count = self.panel_count();
        if count >= MAX_PANELS {
            return Err(DockError::TooManyPanels {
                count: count.saturating_add(1),
                limit: MAX_PANELS,
            });
        }
        let Some(root) = self.root.as_mut() else {
            return Err(DockError::UnknownPanel(panel_in_leaf));
        };
        let Some(depth) = root.leaf_depth(panel_in_leaf) else {
            return Err(DockError::UnknownPanel(panel_in_leaf));
        };
        if depth >= MAX_DEPTH {
            return Err(DockError::DepthExceeded {
                depth: depth.saturating_add(1),
                limit: MAX_DEPTH,
            });
        }
        if !root.replace_leaf_with_split(panel_in_leaf, dir, clamped, new_panel) {
            return Err(DockError::InvalidGeometry);
        }
        self.focused = Some(new_panel);
        Ok(())
    }

    /// Split the leaf containing the currently focused docked panel.
    pub fn split_focused(
        &mut self,
        dir: SplitDir,
        ratio: f32,
        new_panel: PanelId,
    ) -> Result<(), DockError> {
        let Some(focused) = self.focused else {
            return Err(DockError::NoFocusedPanel);
        };
        if self.floating.iter().any(|entry| entry.panel == focused) {
            return Err(DockError::NotDocked(focused));
        }
        self.split_leaf(focused, dir, ratio, new_panel)
    }

    /// Move a docked tab into the leaf containing `target_panel`.
    ///
    /// The moved tab is appended to the target leaf and becomes active and focused.
    /// If `panel` and `target_panel` already share a leaf, `panel` is just activated.
    /// A source leaf that becomes empty is removed and its parent split collapses.
    pub fn move_tab(&mut self, panel: PanelId, target_panel: PanelId) -> Result<(), DockError> {
        if !self.is_open(panel) {
            return Err(DockError::UnknownPanel(panel));
        }
        if self.floating.iter().any(|entry| entry.panel == panel) {
            return Err(DockError::NotDocked(panel));
        }
        if !self.is_open(target_panel) {
            return Err(DockError::UnknownPanel(target_panel));
        }
        if self
            .floating
            .iter()
            .any(|entry| entry.panel == target_panel)
        {
            return Err(DockError::NotDocked(target_panel));
        }
        let Some(root) = self.root.as_ref() else {
            return Err(DockError::UnknownPanel(panel));
        };
        if root.shares_leaf(panel, target_panel) {
            if self.activate_docked(panel) {
                return Ok(());
            }
            return Err(DockError::UnknownPanel(panel));
        }
        let target_len = root
            .leaf_data(target_panel)
            .map_or(0, |(tabs, _)| tabs.len());
        if target_len >= MAX_TABS_PER_LEAF {
            return Err(DockError::TooManyTabs {
                count: target_len.saturating_add(1),
                limit: MAX_TABS_PER_LEAF,
            });
        }
        let Some(root) = self.root.take() else {
            return Err(DockError::UnknownPanel(panel));
        };
        let backup = root.clone();
        let removal = remove_from_node(root, panel);
        if !removal.removed {
            self.root = Some(backup);
            return Err(DockError::UnknownPanel(panel));
        }
        let Some(mut new_root) = removal.node else {
            self.root = Some(backup);
            return Err(DockError::InvalidGeometry);
        };
        if !new_root.append_tab(target_panel, panel) {
            self.root = Some(backup);
            return Err(DockError::UnknownPanel(target_panel));
        }
        self.root = Some(new_root);
        self.focused = Some(panel);
        Ok(())
    }

    /// Dock `panel` into the leaf containing `target_panel`.
    ///
    /// Floating panels are re-docked like [`DockLayout::dock_floating`]; docked
    /// panels are moved like [`DockLayout::move_tab`].
    pub fn dock_panel(&mut self, panel: PanelId, target_panel: PanelId) -> Result<(), DockError> {
        if self.floating.iter().any(|entry| entry.panel == panel) {
            self.dock_floating(panel, target_panel)
        } else if self.is_open(panel) {
            self.move_tab(panel, target_panel)
        } else {
            Err(DockError::UnknownPanel(panel))
        }
    }

    /// Float a docked panel in `rect`, removing it from the split tree.
    ///
    /// The rectangle must be finite with positive width and height. The floating
    /// entry is appended to the floating list and becomes focused; the source leaf
    /// collapses when it had no other tabs.
    pub fn float_panel(&mut self, panel: PanelId, rect: Rect) -> Result<(), DockError> {
        if self.floating.iter().any(|entry| entry.panel == panel) {
            return Err(DockError::PanelAlreadyOpen(panel));
        }
        if !self.is_docked(panel) {
            return Err(DockError::UnknownPanel(panel));
        }
        let rect = validate_positive_rect(rect)?;
        let Some(root) = self.root.take() else {
            return Err(DockError::UnknownPanel(panel));
        };
        let backup = root.clone();
        let removal = remove_from_node(root, panel);
        if !removal.removed {
            self.root = Some(backup);
            return Err(DockError::UnknownPanel(panel));
        }
        self.root = removal.node;
        self.floating.push(FloatingPanel { panel, rect });
        self.focused = Some(panel);
        Ok(())
    }

    /// Dock a floating panel into the leaf containing `target_panel` as a new tab.
    ///
    /// The tab is appended, becomes active and focused, and leaves the floating list.
    pub fn dock_floating(
        &mut self,
        panel: PanelId,
        target_panel: PanelId,
    ) -> Result<(), DockError> {
        let Some(float_index) = self.floating.iter().position(|entry| entry.panel == panel) else {
            if self.is_docked(panel) {
                return Err(DockError::NotFloating(panel));
            }
            return Err(DockError::UnknownPanel(panel));
        };
        if !self.is_open(target_panel) {
            return Err(DockError::UnknownPanel(target_panel));
        }
        if self
            .floating
            .iter()
            .any(|entry| entry.panel == target_panel)
        {
            return Err(DockError::NotDocked(target_panel));
        }
        let Some(entry) = self.floating.get(float_index).copied() else {
            return Err(DockError::UnknownPanel(panel));
        };
        let target_len = {
            let Some(root) = self.root.as_ref() else {
                return Err(DockError::UnknownPanel(target_panel));
            };
            let Some((tabs, _)) = root.leaf_data(target_panel) else {
                return Err(DockError::UnknownPanel(target_panel));
            };
            tabs.len()
        };
        if target_len >= MAX_TABS_PER_LEAF {
            return Err(DockError::TooManyTabs {
                count: target_len.saturating_add(1),
                limit: MAX_TABS_PER_LEAF,
            });
        }
        self.floating.remove(float_index);
        let Some(root) = self.root.as_mut() else {
            self.floating.insert(float_index, entry);
            return Err(DockError::InvalidGeometry);
        };
        if !root.append_tab(target_panel, panel) {
            self.floating.insert(float_index, entry);
            return Err(DockError::InvalidGeometry);
        }
        self.focused = Some(panel);
        Ok(())
    }

    /// Compute deterministic leaf placements for `viewport`.
    ///
    /// Traversal is depth-first `first` before `second`. Leaves are partitioned by
    /// split ratios with a minimum leaf extent of [`MIN_LEAF_SIZE`]; floating panels
    /// are not included.
    pub fn layout(&self, viewport: Rect) -> Result<Vec<DockPlacement>, DockError> {
        validate_layout_viewport(viewport, self.root.is_some())?;
        let Some(root) = &self.root else {
            return Ok(Vec::new());
        };
        let mut placements = Vec::new();
        layout_node(root, viewport, &mut placements)?;
        Ok(placements)
    }

    /// Compute splitter handles for `viewport` in deterministic pre-order.
    ///
    /// Traversal visits a split before its `first` subtree and then its `second`
    /// subtree. Each handle band is [`SPLITTER_THICKNESS`] logical pixels thick,
    /// centered on the split boundary, and spans the parent split rectangle on the
    /// perpendicular axis. An empty tree returns no handles after validating that
    /// `viewport` is a finite ordered rectangle; a non-empty tree additionally requires
    /// the viewport to be at least [`MIN_LEAF_SIZE`] on both axes.
    pub fn splitter_handles(&self, viewport: Rect) -> Result<Vec<DockSplitter>, DockError> {
        validate_layout_viewport(viewport, self.root.is_some())?;
        let Some(root) = &self.root else {
            return Ok(Vec::new());
        };
        let mut handles = Vec::new();
        let mut path = Vec::new();
        collect_splitters(root, viewport, &mut path, &mut handles)?;
        Ok(handles)
    }

    /// Return the parent rectangle of the split addressed by `path`.
    ///
    /// The path is a sequence of child selectors from the root (`false` = `first`,
    /// `true` = `second`); an empty path addresses the root split. Unknown paths and
    /// paths that end on a leaf return [`DockError::UnknownSplit`] without mutation.
    /// The viewport is validated with the same policy as [`DockLayout::layout`].
    pub fn split_rect_for_path(&self, viewport: Rect, path: &[bool]) -> Result<Rect, DockError> {
        validate_layout_viewport(viewport, self.root.is_some())?;
        let Some(root) = &self.root else {
            return Err(DockError::UnknownSplit(path.to_vec()));
        };
        let mut node = root;
        let mut rect = viewport;
        for step in path {
            let Node::Split {
                dir,
                ratio,
                first,
                second,
            } = node
            else {
                return Err(DockError::UnknownSplit(path.to_vec()));
            };
            if !(MIN_RATIO..=MAX_RATIO).contains(ratio) {
                return Err(DockError::InvalidRatio(*ratio));
            }
            let (first_rect, second_rect) = split_rect(rect, *dir, *ratio)?;
            if *step {
                node = second;
                rect = second_rect;
            } else {
                node = first;
                rect = first_rect;
            }
        }
        match node {
            Node::Split { .. } => Ok(rect),
            Node::Leaf { .. } => Err(DockError::UnknownSplit(path.to_vec())),
        }
    }

    /// Change the ratio of the split addressed by `path`.
    ///
    /// Finite ratios are clamped into [`MIN_RATIO`]`..=`[`MAX_RATIO`]; non-finite
    /// ratios fail with [`DockError::InvalidRatio`]. Unknown paths, paths that end on a
    /// leaf, and layouts without a split fail with [`DockError::UnknownSplit`]. Errors
    /// never mutate the layout.
    pub fn set_split_ratio(&mut self, path: &[bool], ratio: f32) -> Result<(), DockError> {
        let clamped = clamp_ratio(ratio)?;
        let Some(root) = self.root.as_mut() else {
            return Err(DockError::UnknownSplit(path.to_vec()));
        };
        set_ratio_in_node(root, path, path, clamped)
    }

    /// Hit-test the docked leaf containing `point` in `viewport`.
    ///
    /// Returns `Ok(None)` when the tree has no docked leaves or the point lies outside
    /// all leaf rectangles. Leaf edges are inclusive; if a point lies on a shared edge
    /// the first leaf in traversal order wins. Floating panels are excluded because
    /// they are not part of the split tree. A non-finite point or invalid viewport is
    /// an error; a non-finite tree geometry (for example a viewport smaller than
    /// [`MIN_LEAF_SIZE`]) fails with [`DockError::InvalidGeometry`].
    pub fn leaf_at(&self, viewport: Rect, point: Vec2) -> Result<Option<DockPlacement>, DockError> {
        if !point.is_finite() {
            return Err(DockError::InvalidGeometry);
        }
        let placements = self.layout(viewport)?;
        Ok(placements
            .into_iter()
            .find(|placement| placement.rect.contains(point)))
    }

    /// Move an existing floating panel to a new validated logical-pixel rectangle.
    ///
    /// The panel must be floating; docked panels fail with [`DockError::NotFloating`]
    /// and unknown panels with [`DockError::UnknownPanel`]. Non-finite, inverted, or
    /// zero-area rectangles fail with [`DockError::InvalidRect`]. Focus and list order
    /// are unchanged and errors never mutate the layout.
    pub fn set_floating_rect(&mut self, panel: PanelId, rect: Rect) -> Result<(), DockError> {
        if self.is_docked(panel) {
            return Err(DockError::NotFloating(panel));
        }
        let Some(entry) = self.floating.iter_mut().find(|entry| entry.panel == panel) else {
            return Err(DockError::UnknownPanel(panel));
        };
        let rect = validate_positive_rect(rect)?;
        entry.rect = rect;
        Ok(())
    }

    /// Verify all structural invariants of the layout.
    ///
    /// Every public constructor and mutation maintains these invariants; this method
    /// is exposed for diagnostics and tests and is also checked during serialization.
    pub fn validate(&self) -> Result<(), DockError> {
        let mut seen = BTreeSet::new();
        let mut count = 0usize;
        if let Some(root) = &self.root {
            validate_node(root, 0, &mut seen, &mut count)?;
        }
        for entry in &self.floating {
            validate_positive_rect(entry.rect)?;
            if !seen.insert(entry.panel) {
                return Err(DockError::PanelAlreadyOpen(entry.panel));
            }
            count = count.saturating_add(1);
            if count > MAX_PANELS {
                return Err(DockError::TooManyPanels {
                    count,
                    limit: MAX_PANELS,
                });
            }
        }
        if let Some(focused) = self.focused {
            if !seen.contains(&focused) {
                return Err(DockError::UnknownPanel(focused));
            }
        } else if !seen.is_empty() {
            return Err(DockError::InvalidGeometry);
        }
        Ok(())
    }

    /// Serialize the layout to schema-1 [`json::Value`] form.
    pub fn to_json(&self) -> Result<JsonValue, DockError> {
        self.validate()?;
        let mut object = JsonValue::object();
        object.insert("schema", JsonValue::number(DOCK_SCHEMA as f64)?)?;
        let root_value = match &self.root {
            Some(root) => node_to_json(root)?,
            None => JsonValue::Null,
        };
        object.insert("root", root_value)?;
        let floating = self
            .floating
            .iter()
            .map(floating_to_json)
            .collect::<Result<Vec<_>, DockError>>()?;
        object.insert("floating", JsonValue::Array(floating))?;
        Ok(object)
    }

    /// Parse a strict schema-1 [`json::Value`] into a new layout.
    pub fn from_json(value: &JsonValue) -> Result<Self, DockError> {
        check_object_keys(value, &["schema", "root", "floating"], "dock layout")?;
        let schema_value = required_field(value, "schema", "dock layout")?;
        let JsonValue::Number(number) = schema_value else {
            return Err(invalid_json("'schema' must be a number"));
        };
        if !number.is_finite() {
            return Err(invalid_json("'schema' must be finite"));
        }
        if *number < 0.0 || number.fract() != 0.0 || *number > u64::MAX as f64 {
            return Err(invalid_json("'schema' must be a non-negative integer"));
        }
        let version = *number as u64;
        if version != DOCK_SCHEMA {
            return Err(DockError::UnsupportedSchema(version));
        }
        let mut seen = BTreeSet::new();
        let mut count = 0usize;
        let root_value = required_field(value, "root", "dock layout")?;
        let root = match root_value {
            JsonValue::Null => None,
            other => Some(node_from_json(other, 0, &mut seen, &mut count)?),
        };
        let floating_value = required_field(value, "floating", "dock layout")?;
        let floating_array = floating_value
            .as_array()
            .ok_or_else(|| invalid_json("'floating' must be an array"))?;
        let mut floating = Vec::with_capacity(floating_array.len());
        for item in floating_array {
            floating.push(floating_from_json(item, &mut seen, &mut count)?);
        }
        let focused = root
            .as_ref()
            .and_then(Node::active_panel_of)
            .or_else(|| floating.first().map(|entry| entry.panel));
        let layout = Self {
            root,
            floating,
            focused,
        };
        layout.validate()?;
        Ok(layout)
    }

    /// Serialize the layout to a deterministic pretty-printed JSON string.
    pub fn to_json_str(&self) -> Result<String, DockError> {
        let value = self.to_json()?;
        json::to_string_pretty(&value).map_err(DockError::from)
    }

    /// Parse a strict schema-1 JSON string into a new layout.
    pub fn from_json_str(text: &str) -> Result<Self, DockError> {
        let value = json::parse(text).map_err(DockError::from)?;
        Self::from_json(&value)
    }

    /// Serialize the layout to a strict schema-1 OGON value.
    ///
    /// The returned value is an object with keys `schema`, `root`, and `floating`,
    /// matching the logical layout schema. The representation is deterministic
    /// (object keys are emitted in canonical order by the OGON serializer).
    pub fn to_ogon_value(&self) -> Result<OgonValue, DockError> {
        self.validate()?;
        let mut object = BTreeMap::new();
        object.insert("schema".to_string(), OgonValue::Int(DOCK_SCHEMA as i64));
        let root_value = match &self.root {
            Some(root) => node_to_ogon(root)?,
            None => OgonValue::Null,
        };
        object.insert("root".to_string(), root_value);
        let floating = self
            .floating
            .iter()
            .map(floating_to_ogon)
            .collect::<Result<Vec<_>, DockError>>()?;
        object.insert("floating".to_string(), OgonValue::Array(floating));
        Ok(OgonValue::Object(object))
    }

    /// Parse a strict schema-1 OGON value into a new layout.
    ///
    /// Unknown fields, missing fields, wrong types, duplicate panel ids, invalid
    /// ratios/rectangles, unsupported schema versions, and limit violations are
    /// rejected with typed errors. A JSON document/value is not accepted here;
    /// use the OGON codec.
    pub fn from_ogon_value(value: &OgonValue) -> Result<Self, DockError> {
        check_ogon_object_keys(value, &["schema", "root", "floating"], "dock layout")?;
        let schema_value = required_ogon_field(value, "schema", "dock layout")?;
        let version = match schema_value {
            OgonValue::Int(number) => {
                if *number < 0 {
                    return Err(invalid_ogon("'schema' must be a non-negative integer"));
                }
                *number as u64
            }
            OgonValue::Float(number) => {
                if !number.is_finite() || *number < 0.0 || number.fract() != 0.0 {
                    return Err(invalid_ogon("'schema' must be a non-negative integer"));
                }
                *number as u64
            }
            _ => return Err(invalid_ogon("'schema' must be an integer")),
        };
        if version != DOCK_SCHEMA {
            return Err(DockError::UnsupportedSchema(version));
        }
        let mut seen = BTreeSet::new();
        let mut count = 0usize;
        let root_value = required_ogon_field(value, "root", "dock layout")?;
        let root = match root_value {
            OgonValue::Null => None,
            other => Some(node_from_ogon(other, 0, &mut seen, &mut count)?),
        };
        let floating_value = required_ogon_field(value, "floating", "dock layout")?;
        let floating_array = floating_value
            .as_array()
            .ok_or_else(|| invalid_ogon("'floating' must be an array"))?;
        let mut floating = Vec::with_capacity(floating_array.len());
        for item in floating_array {
            floating.push(floating_from_ogon(item, &mut seen, &mut count)?);
        }
        let focused = root
            .as_ref()
            .and_then(Node::active_panel_of)
            .or_else(|| floating.first().map(|entry| entry.panel));
        let layout = Self {
            root,
            floating,
            focused,
        };
        layout.validate()?;
        Ok(layout)
    }

    /// Serialize the layout to a deterministic canonical OGON string.
    ///
    /// The string is the canonical OGON representation of the layout value.
    pub fn to_ogon_string(&self) -> Result<String, DockError> {
        let value = self.to_ogon_value()?;
        value.to_ogon_string().map_err(DockError::from)
    }

    /// Parse a strict schema-1 OGON layout string.
    ///
    /// Accepts the canonical OGON value string produced by [`Self::to_ogon_string`].
    /// JSON documents are rejected.
    pub fn from_ogon_str(text: &str) -> Result<Self, DockError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(invalid_ogon("dock layout OGON is empty"));
        }
        // Parse as an OGON value by wrapping in a minimal OGON document.
        let wrapped = format!(
            "#!ogon version {}\n@Data _ (v={trimmed})\n",
            ogon::OGON_VERSION
        );
        let document = ogon::OgonDocument::parse(&wrapped).map_err(DockError::from)?;
        let node = document
            .graph
            .nodes
            .first()
            .ok_or_else(|| invalid_ogon("dock layout OGON wrapper is missing value"))?;
        let value = node
            .attributes
            .get("v")
            .ok_or_else(|| invalid_ogon("dock layout OGON wrapper is missing value"))?;
        Self::from_ogon_value(value)
    }
}

fn validate_layout_viewport(viewport: Rect, has_root: bool) -> Result<(), DockError> {
    viewport.validate().map_err(|_| DockError::InvalidRect)?;
    if !has_root {
        return Ok(());
    }
    let width = viewport.width();
    let height = viewport.height();
    if !width.is_finite() || !height.is_finite() || width < MIN_LEAF_SIZE || height < MIN_LEAF_SIZE
    {
        return Err(DockError::InvalidGeometry);
    }
    Ok(())
}

fn collect_splitters(
    node: &Node,
    rect: Rect,
    path: &mut Vec<bool>,
    out: &mut Vec<DockSplitter>,
) -> Result<(), DockError> {
    match node {
        Node::Leaf { .. } => Ok(()),
        Node::Split {
            dir,
            ratio,
            first,
            second,
        } => {
            if !(MIN_RATIO..=MAX_RATIO).contains(ratio) {
                return Err(DockError::InvalidRatio(*ratio));
            }
            let (first_rect, second_rect) = split_rect(rect, *dir, *ratio)?;
            let handle_rect = splitter_handle_rect(rect, *dir, first_rect)?;
            out.push(DockSplitter {
                path: path.clone(),
                dir: *dir,
                rect: handle_rect,
                ratio: *ratio,
            });
            path.push(false);
            collect_splitters(first, first_rect, path, out)?;
            let Some(last) = path.last_mut() else {
                return Err(DockError::InvalidGeometry);
            };
            *last = true;
            collect_splitters(second, second_rect, path, out)?;
            path.pop();
            Ok(())
        }
    }
}

fn splitter_handle_rect(parent: Rect, dir: SplitDir, first_rect: Rect) -> Result<Rect, DockError> {
    let half = SPLITTER_THICKNESS * 0.5;
    match dir {
        SplitDir::Horizontal => {
            let boundary = first_rect.max.x;
            Rect::new(
                Vec2::new(boundary - half, parent.min.y),
                Vec2::new(boundary + half, parent.max.y),
            )
            .map_err(|_| DockError::InvalidGeometry)
        }
        SplitDir::Vertical => {
            let boundary = first_rect.max.y;
            Rect::new(
                Vec2::new(parent.min.x, boundary - half),
                Vec2::new(parent.max.x, boundary + half),
            )
            .map_err(|_| DockError::InvalidGeometry)
        }
    }
}

fn set_ratio_in_node(
    node: &mut Node,
    remaining: &[bool],
    full_path: &[bool],
    ratio: f32,
) -> Result<(), DockError> {
    match node {
        Node::Leaf { .. } => Err(DockError::UnknownSplit(full_path.to_vec())),
        Node::Split {
            ratio: slot,
            first,
            second,
            ..
        } => match remaining.split_first() {
            None => {
                *slot = ratio;
                Ok(())
            }
            Some((false, rest)) => set_ratio_in_node(first, rest, full_path, ratio),
            Some((true, rest)) => set_ratio_in_node(second, rest, full_path, ratio),
        },
    }
}

fn clamp_ratio(ratio: f32) -> Result<f32, DockError> {
    if !ratio.is_finite() {
        return Err(DockError::InvalidRatio(ratio));
    }
    Ok(ratio.clamp(MIN_RATIO, MAX_RATIO))
}

fn validate_positive_rect(rect: Rect) -> Result<Rect, DockError> {
    if !rect.min.is_finite() || !rect.max.is_finite() {
        return Err(DockError::InvalidRect);
    }
    let width = rect.max.x - rect.min.x;
    let height = rect.max.y - rect.min.y;
    if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
        return Err(DockError::InvalidRect);
    }
    Ok(rect)
}

fn valid_leaf_rect(rect: Rect) -> bool {
    if !rect.min.is_finite() || !rect.max.is_finite() {
        return false;
    }
    let width = rect.width();
    let height = rect.height();
    width.is_finite() && height.is_finite() && width >= MIN_LEAF_SIZE && height >= MIN_LEAF_SIZE
}

fn layout_node(
    node: &Node,
    rect: Rect,
    placements: &mut Vec<DockPlacement>,
) -> Result<(), DockError> {
    match node {
        Node::Leaf { tabs, active } => {
            let panel = tabs
                .get(*active)
                .copied()
                .ok_or(DockError::InvalidGeometry)?;
            placements.push(DockPlacement {
                rect,
                panel,
                tabs: tabs.clone(),
                active: *active,
            });
            Ok(())
        }
        Node::Split {
            dir,
            ratio,
            first,
            second,
        } => {
            if !(MIN_RATIO..=MAX_RATIO).contains(ratio) {
                return Err(DockError::InvalidRatio(*ratio));
            }
            let (first_rect, second_rect) = split_rect(rect, *dir, *ratio)?;
            layout_node(first, first_rect, placements)?;
            layout_node(second, second_rect, placements)
        }
    }
}

fn split_rect(rect: Rect, dir: SplitDir, ratio: f32) -> Result<(Rect, Rect), DockError> {
    match dir {
        SplitDir::Horizontal => {
            let extent = rect.width();
            if !extent.is_finite() || extent < 2.0 * MIN_LEAF_SIZE {
                return Err(DockError::InvalidGeometry);
            }
            let scaled = extent * ratio;
            if !scaled.is_finite() {
                return Err(DockError::InvalidGeometry);
            }
            let first_extent = scaled.clamp(MIN_LEAF_SIZE, extent - MIN_LEAF_SIZE);
            let split_x = rect.min.x + first_extent;
            if !split_x.is_finite() {
                return Err(DockError::InvalidGeometry);
            }
            let first = Rect {
                min: rect.min,
                max: Vec2::new(split_x, rect.max.y),
            };
            let second = Rect {
                min: Vec2::new(split_x, rect.min.y),
                max: rect.max,
            };
            if !valid_leaf_rect(first) || !valid_leaf_rect(second) {
                return Err(DockError::InvalidGeometry);
            }
            Ok((first, second))
        }
        SplitDir::Vertical => {
            let extent = rect.height();
            if !extent.is_finite() || extent < 2.0 * MIN_LEAF_SIZE {
                return Err(DockError::InvalidGeometry);
            }
            let scaled = extent * ratio;
            if !scaled.is_finite() {
                return Err(DockError::InvalidGeometry);
            }
            let first_extent = scaled.clamp(MIN_LEAF_SIZE, extent - MIN_LEAF_SIZE);
            let split_y = rect.min.y + first_extent;
            if !split_y.is_finite() {
                return Err(DockError::InvalidGeometry);
            }
            let first = Rect {
                min: rect.min,
                max: Vec2::new(rect.max.x, split_y),
            };
            let second = Rect {
                min: Vec2::new(rect.min.x, split_y),
                max: rect.max,
            };
            if !valid_leaf_rect(first) || !valid_leaf_rect(second) {
                return Err(DockError::InvalidGeometry);
            }
            Ok((first, second))
        }
    }
}

fn validate_node(
    node: &Node,
    depth: usize,
    seen: &mut BTreeSet<PanelId>,
    count: &mut usize,
) -> Result<(), DockError> {
    if depth > MAX_DEPTH {
        return Err(DockError::DepthExceeded {
            depth,
            limit: MAX_DEPTH,
        });
    }
    match node {
        Node::Leaf { tabs, active } => {
            if tabs.is_empty() {
                return Err(DockError::InvalidGeometry);
            }
            if tabs.len() > MAX_TABS_PER_LEAF {
                return Err(DockError::TooManyTabs {
                    count: tabs.len(),
                    limit: MAX_TABS_PER_LEAF,
                });
            }
            if *active >= tabs.len() {
                return Err(DockError::InvalidGeometry);
            }
            for tab in tabs {
                if !seen.insert(*tab) {
                    return Err(DockError::PanelAlreadyOpen(*tab));
                }
                *count = count.saturating_add(1);
                if *count > MAX_PANELS {
                    return Err(DockError::TooManyPanels {
                        count: *count,
                        limit: MAX_PANELS,
                    });
                }
            }
            Ok(())
        }
        Node::Split {
            ratio,
            first,
            second,
            ..
        } => {
            if !(MIN_RATIO..=MAX_RATIO).contains(ratio) {
                return Err(DockError::InvalidRatio(*ratio));
            }
            let child_depth = depth.saturating_add(1);
            if child_depth > MAX_DEPTH {
                return Err(DockError::DepthExceeded {
                    depth: child_depth,
                    limit: MAX_DEPTH,
                });
            }
            validate_node(first, child_depth, seen, count)?;
            validate_node(second, child_depth, seen, count)
        }
    }
}

// ---------------------------------------------------------------------------
// JSON helpers
// ---------------------------------------------------------------------------

fn panel_id_to_json(panel: PanelId) -> Result<JsonValue, DockError> {
    let raw = panel.get();
    if raw <= MAX_SAFE_JSON_INT {
        Ok(JsonValue::number(raw as f64)?)
    } else {
        Ok(JsonValue::string(raw.to_string()))
    }
}

fn parse_decimal_u64(text: &str) -> Option<u64> {
    let bytes = text.as_bytes();
    if bytes.is_empty() || bytes.iter().any(|byte| !byte.is_ascii_digit()) {
        return None;
    }
    if bytes.len() > 1 && bytes.first() == Some(&b'0') {
        return None;
    }
    text.parse::<u64>().ok()
}

fn panel_id_from_json(value: &JsonValue) -> Result<PanelId, DockError> {
    match value {
        JsonValue::Number(_) => {
            let raw = value
                .as_u64()
                .ok_or_else(|| invalid_json("panel id must be a non-negative integer"))?;
            if raw > MAX_SAFE_JSON_INT {
                return Err(invalid_json(
                    "panel ids above 2^53 - 1 must be encoded as decimal strings",
                ));
            }
            Ok(PanelId(raw))
        }
        JsonValue::String(text) => parse_decimal_u64(text).map(PanelId).ok_or_else(|| {
            invalid_json("panel id string must be a canonical decimal unsigned integer")
        }),
        _ => Err(invalid_json(
            "panel id must be an unsigned integer or decimal string",
        )),
    }
}

fn check_object_keys(value: &JsonValue, allowed: &[&str], context: &str) -> Result<(), DockError> {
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
) -> Result<&'a JsonValue, DockError> {
    value
        .get(key)
        .ok_or_else(|| invalid_json(format!("missing field '{key}' in {context}")))
}

fn number_field(value: &JsonValue, key: &str, context: &str) -> Result<f32, DockError> {
    let field = required_field(value, key, context)?;
    let JsonValue::Number(number) = field else {
        return Err(invalid_json(format!(
            "'{key}' in {context} must be a number"
        )));
    };
    if !number.is_finite() {
        return Err(invalid_json(format!("'{key}' in {context} must be finite")));
    }
    let converted = *number as f32;
    if !converted.is_finite() {
        return Err(invalid_json(format!(
            "'{key}' in {context} is out of range"
        )));
    }
    Ok(converted)
}

fn ratio_from_json(value: &JsonValue) -> Result<f32, DockError> {
    let JsonValue::Number(number) = value else {
        return Err(invalid_json("split 'ratio' must be a number"));
    };
    if !number.is_finite() {
        return Err(DockError::InvalidRatio(*number as f32));
    }
    let ratio = *number as f32;
    if !(MIN_RATIO..=MAX_RATIO).contains(&ratio) {
        return Err(DockError::InvalidRatio(ratio));
    }
    Ok(ratio)
}

fn point_from_json(value: &JsonValue) -> Result<Vec2, DockError> {
    check_object_keys(value, &["x", "y"], "rect point")?;
    let x = number_field(value, "x", "rect point")?;
    let y = number_field(value, "y", "rect point")?;
    Ok(Vec2::new(x, y))
}

fn rect_from_json(value: &JsonValue) -> Result<Rect, DockError> {
    check_object_keys(value, &["min", "max"], "rect")?;
    let min = point_from_json(required_field(value, "min", "rect")?)?;
    let max = point_from_json(required_field(value, "max", "rect")?)?;
    validate_positive_rect(Rect { min, max })
}

fn node_from_json(
    value: &JsonValue,
    depth: usize,
    seen: &mut BTreeSet<PanelId>,
    count: &mut usize,
) -> Result<Node, DockError> {
    let entries = value
        .as_object()
        .ok_or_else(|| invalid_json("dock node must be an object"))?;
    let kind_value = required_field(value, "kind", "dock node")?;
    let kind = kind_value
        .as_str()
        .ok_or_else(|| invalid_json("dock node 'kind' must be a string"))?;
    match kind {
        "leaf" => {
            for (key, _) in entries {
                if !matches!(key.as_str(), "kind" | "tabs" | "active") {
                    return Err(invalid_json(format!("unknown field '{key}' in leaf node")));
                }
            }
            let tabs_value = required_field(value, "tabs", "leaf node")?;
            let tabs_array = tabs_value
                .as_array()
                .ok_or_else(|| invalid_json("leaf 'tabs' must be an array"))?;
            if tabs_array.is_empty() {
                return Err(invalid_json("leaf 'tabs' must not be empty"));
            }
            if tabs_array.len() > MAX_TABS_PER_LEAF {
                return Err(DockError::TooManyTabs {
                    count: tabs_array.len(),
                    limit: MAX_TABS_PER_LEAF,
                });
            }
            let mut tabs = Vec::with_capacity(tabs_array.len());
            for item in tabs_array {
                let panel = panel_id_from_json(item)?;
                if !seen.insert(panel) {
                    return Err(invalid_json(format!("duplicate panel id {panel}")));
                }
                *count = count.saturating_add(1);
                if *count > MAX_PANELS {
                    return Err(DockError::TooManyPanels {
                        count: *count,
                        limit: MAX_PANELS,
                    });
                }
                tabs.push(panel);
            }
            let active_value = required_field(value, "active", "leaf node")?;
            let active_u64 = active_value
                .as_u64()
                .ok_or_else(|| invalid_json("leaf 'active' must be a non-negative integer"))?;
            let active = usize::try_from(active_u64)
                .map_err(|_| invalid_json("leaf 'active' is out of range"))?;
            if active >= tabs.len() {
                return Err(invalid_json(format!(
                    "leaf 'active' {active} is out of range for {} tabs",
                    tabs.len()
                )));
            }
            Ok(Node::Leaf { tabs, active })
        }
        "split" => {
            let child_depth = depth.saturating_add(1);
            if child_depth > MAX_DEPTH {
                return Err(DockError::DepthExceeded {
                    depth: child_depth,
                    limit: MAX_DEPTH,
                });
            }
            for (key, _) in entries {
                if !matches!(key.as_str(), "kind" | "dir" | "ratio" | "first" | "second") {
                    return Err(invalid_json(format!("unknown field '{key}' in split node")));
                }
            }
            let dir_value = required_field(value, "dir", "split node")?;
            let dir_text = dir_value
                .as_str()
                .ok_or_else(|| invalid_json("split 'dir' must be a string"))?;
            let dir = match dir_text {
                "horizontal" => SplitDir::Horizontal,
                "vertical" => SplitDir::Vertical,
                other => {
                    return Err(invalid_json(format!("unknown split direction '{other}'")));
                }
            };
            let ratio = ratio_from_json(required_field(value, "ratio", "split node")?)?;
            let first_value = required_field(value, "first", "split node")?;
            let second_value = required_field(value, "second", "split node")?;
            let first = node_from_json(first_value, child_depth, seen, count)?;
            let second = node_from_json(second_value, child_depth, seen, count)?;
            Ok(Node::Split {
                dir,
                ratio,
                first: Box::new(first),
                second: Box::new(second),
            })
        }
        other => Err(invalid_json(format!("unknown dock node kind '{other}'"))),
    }
}

fn floating_from_json(
    value: &JsonValue,
    seen: &mut BTreeSet<PanelId>,
    count: &mut usize,
) -> Result<FloatingPanel, DockError> {
    check_object_keys(value, &["panel", "rect"], "floating entry")?;
    let panel = panel_id_from_json(required_field(value, "panel", "floating entry")?)?;
    if !seen.insert(panel) {
        return Err(invalid_json(format!("duplicate panel id {panel}")));
    }
    *count = count.saturating_add(1);
    if *count > MAX_PANELS {
        return Err(DockError::TooManyPanels {
            count: *count,
            limit: MAX_PANELS,
        });
    }
    let rect = rect_from_json(required_field(value, "rect", "floating entry")?)?;
    Ok(FloatingPanel { panel, rect })
}

fn node_to_json(node: &Node) -> Result<JsonValue, DockError> {
    let mut object = JsonValue::object();
    match node {
        Node::Leaf { tabs, active } => {
            object.insert("kind", JsonValue::string("leaf"))?;
            let tabs_json = tabs
                .iter()
                .map(|panel| panel_id_to_json(*panel))
                .collect::<Result<Vec<_>, DockError>>()?;
            object.insert("tabs", JsonValue::Array(tabs_json))?;
            object.insert("active", JsonValue::number(*active as f64)?)?;
        }
        Node::Split {
            dir,
            ratio,
            first,
            second,
        } => {
            object.insert("kind", JsonValue::string("split"))?;
            object.insert("dir", JsonValue::string(dir.as_str()))?;
            object.insert("ratio", JsonValue::number(f64::from(*ratio))?)?;
            object.insert("first", node_to_json(first)?)?;
            object.insert("second", node_to_json(second)?)?;
        }
    }
    Ok(object)
}

fn point_to_json(point: Vec2) -> Result<JsonValue, DockError> {
    let mut object = JsonValue::object();
    object.insert("x", JsonValue::number(f64::from(point.x))?)?;
    object.insert("y", JsonValue::number(f64::from(point.y))?)?;
    Ok(object)
}

fn rect_to_json(rect: Rect) -> Result<JsonValue, DockError> {
    let mut object = JsonValue::object();
    object.insert("min", point_to_json(rect.min)?)?;
    object.insert("max", point_to_json(rect.max)?)?;
    Ok(object)
}

fn floating_to_json(entry: &FloatingPanel) -> Result<JsonValue, DockError> {
    let mut object = JsonValue::object();
    object.insert("panel", panel_id_to_json(entry.panel)?)?;
    object.insert("rect", rect_to_json(entry.rect)?)?;
    Ok(object)
}

fn check_ogon_object_keys(
    value: &OgonValue,
    allowed: &[&str],
    context: &str,
) -> Result<(), DockError> {
    let entries = value
        .as_object()
        .ok_or_else(|| invalid_ogon(format!("{context} must be an object")))?;
    for key in entries.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(invalid_ogon(format!("unknown field '{key}' in {context}")));
        }
    }
    Ok(())
}

fn required_ogon_field<'a>(
    value: &'a OgonValue,
    key: &str,
    context: &str,
) -> Result<&'a OgonValue, DockError> {
    value
        .get(key)
        .ok_or_else(|| invalid_ogon(format!("missing field '{key}' in {context}")))
}

fn ogon_finite_f32(value: &OgonValue, key: &str, context: &str) -> Result<f32, DockError> {
    let number = match value {
        OgonValue::Int(number) => *number as f64,
        OgonValue::Float(number) => *number,
        _ => {
            return Err(invalid_ogon(format!(
                "'{key}' in {context} must be a number"
            )))
        }
    };
    if !number.is_finite() {
        return Err(invalid_ogon(format!("'{key}' in {context} must be finite")));
    }
    let converted = number as f32;
    if !converted.is_finite() {
        return Err(invalid_ogon(format!(
            "'{key}' in {context} is out of range"
        )));
    }
    Ok(converted)
}

fn panel_id_to_ogon(panel: PanelId) -> OgonValue {
    let raw = panel.get();
    if raw <= MAX_SAFE_JSON_INT {
        OgonValue::Int(raw as i64)
    } else {
        OgonValue::String(raw.to_string())
    }
}

fn panel_id_from_ogon(value: &OgonValue) -> Result<PanelId, DockError> {
    match value {
        OgonValue::Int(number) => {
            if *number < 0 {
                return Err(invalid_ogon("panel id must be a non-negative integer"));
            }
            let raw = *number as u64;
            if raw > MAX_SAFE_JSON_INT {
                return Err(invalid_ogon(format!(
                    "panel id integer {raw} exceeds 2^53 - 1 and would lose precision"
                )));
            }
            Ok(PanelId::new(raw))
        }
        OgonValue::Float(number) => {
            if !number.is_finite() || *number < 0.0 || number.fract() != 0.0 {
                return Err(invalid_ogon("panel id must be a non-negative integer"));
            }
            let raw = *number as u64;
            if raw > MAX_SAFE_JSON_INT {
                return Err(invalid_ogon(format!(
                    "panel id integer {raw} exceeds 2^53 - 1 and would lose precision"
                )));
            }
            Ok(PanelId::new(raw))
        }
        OgonValue::String(text) => {
            if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err(invalid_ogon(
                    "panel id string must be a canonical decimal u64",
                ));
            }
            if text.len() > 1 && text.starts_with('0') {
                return Err(invalid_ogon("panel id string must not have leading zeros"));
            }
            let raw = text
                .parse::<u64>()
                .map_err(|_| invalid_ogon(format!("panel id '{text}' is out of range for u64")))?;
            Ok(PanelId::new(raw))
        }
        _ => Err(invalid_ogon(
            "panel id must be an integer or canonical decimal string",
        )),
    }
}

fn point_to_ogon(point: Vec2) -> OgonValue {
    let mut object = BTreeMap::new();
    object.insert("x".to_string(), OgonValue::Float(f64::from(point.x)));
    object.insert("y".to_string(), OgonValue::Float(f64::from(point.y)));
    OgonValue::Object(object)
}

fn point_from_ogon(value: &OgonValue) -> Result<Vec2, DockError> {
    check_ogon_object_keys(value, &["x", "y"], "rect point")?;
    let x = ogon_finite_f32(
        required_ogon_field(value, "x", "rect point")?,
        "x",
        "rect point",
    )?;
    let y = ogon_finite_f32(
        required_ogon_field(value, "y", "rect point")?,
        "y",
        "rect point",
    )?;
    Ok(Vec2::new(x, y))
}

fn rect_to_ogon(rect: Rect) -> OgonValue {
    let mut object = BTreeMap::new();
    object.insert("min".to_string(), point_to_ogon(rect.min));
    object.insert("max".to_string(), point_to_ogon(rect.max));
    OgonValue::Object(object)
}

fn rect_from_ogon(value: &OgonValue) -> Result<Rect, DockError> {
    check_ogon_object_keys(value, &["min", "max"], "rect")?;
    let min = point_from_ogon(required_ogon_field(value, "min", "rect")?)?;
    let max = point_from_ogon(required_ogon_field(value, "max", "rect")?)?;
    validate_positive_rect(Rect { min, max })
}

fn ratio_from_ogon(value: &OgonValue) -> Result<f32, DockError> {
    let number = match value {
        OgonValue::Int(number) => *number as f64,
        OgonValue::Float(number) => *number,
        _ => return Err(invalid_ogon("split 'ratio' must be a number")),
    };
    if !number.is_finite() {
        return Err(DockError::InvalidRatio(number as f32));
    }
    let ratio = number as f32;
    if !(MIN_RATIO..=MAX_RATIO).contains(&ratio) {
        return Err(DockError::InvalidRatio(ratio));
    }
    Ok(ratio)
}

fn node_to_ogon(node: &Node) -> Result<OgonValue, DockError> {
    let mut object = BTreeMap::new();
    match node {
        Node::Leaf { tabs, active } => {
            object.insert("kind".to_string(), OgonValue::String("leaf".to_string()));
            let tabs_value = tabs.iter().map(|panel| panel_id_to_ogon(*panel)).collect();
            object.insert("tabs".to_string(), OgonValue::Array(tabs_value));
            object.insert("active".to_string(), OgonValue::Int(*active as i64));
        }
        Node::Split {
            dir,
            ratio,
            first,
            second,
        } => {
            object.insert("kind".to_string(), OgonValue::String("split".to_string()));
            object.insert(
                "dir".to_string(),
                OgonValue::String(dir.as_str().to_string()),
            );
            object.insert("ratio".to_string(), OgonValue::Float(f64::from(*ratio)));
            object.insert("first".to_string(), node_to_ogon(first)?);
            object.insert("second".to_string(), node_to_ogon(second)?);
        }
    }
    Ok(OgonValue::Object(object))
}

fn node_from_ogon(
    value: &OgonValue,
    depth: usize,
    seen: &mut BTreeSet<PanelId>,
    count: &mut usize,
) -> Result<Node, DockError> {
    let entries = value
        .as_object()
        .ok_or_else(|| invalid_ogon("dock node must be an object"))?;
    let kind_value = required_ogon_field(value, "kind", "dock node")?;
    let kind = kind_value
        .as_str()
        .ok_or_else(|| invalid_ogon("dock node 'kind' must be a string"))?;
    match kind {
        "leaf" => leaf_node_from_ogon(value, entries, seen, count),
        "split" => split_node_from_ogon(value, entries, depth, seen, count),
        other => Err(invalid_ogon(format!("unknown dock node kind '{other}'"))),
    }
}

fn leaf_node_from_ogon(
    value: &OgonValue,
    entries: &BTreeMap<String, OgonValue>,
    seen: &mut BTreeSet<PanelId>,
    count: &mut usize,
) -> Result<Node, DockError> {
    for key in entries.keys() {
        if !matches!(key.as_str(), "kind" | "tabs" | "active") {
            return Err(invalid_ogon(format!("unknown field '{key}' in leaf node")));
        }
    }
    let tabs_value = required_ogon_field(value, "tabs", "leaf node")?;
    let tabs_array = tabs_value
        .as_array()
        .ok_or_else(|| invalid_ogon("leaf 'tabs' must be an array"))?;
    if tabs_array.is_empty() {
        return Err(invalid_ogon("leaf 'tabs' must not be empty"));
    }
    if tabs_array.len() > MAX_TABS_PER_LEAF {
        return Err(DockError::TooManyTabs {
            count: tabs_array.len(),
            limit: MAX_TABS_PER_LEAF,
        });
    }
    let mut tabs = Vec::with_capacity(tabs_array.len());
    for item in tabs_array {
        let panel = panel_id_from_ogon(item)?;
        if !seen.insert(panel) {
            return Err(invalid_ogon(format!("duplicate panel id {panel}")));
        }
        *count = count.saturating_add(1);
        if *count > MAX_PANELS {
            return Err(DockError::TooManyPanels {
                count: *count,
                limit: MAX_PANELS,
            });
        }
        tabs.push(panel);
    }
    let active_value = required_ogon_field(value, "active", "leaf node")?;
    let active_u64 = match active_value {
        OgonValue::Int(number) if *number >= 0 => *number as u64,
        OgonValue::Float(number)
            if number.is_finite() && *number >= 0.0 && number.fract() == 0.0 =>
        {
            *number as u64
        }
        _ => return Err(invalid_ogon("leaf 'active' must be a non-negative integer")),
    };
    let active =
        usize::try_from(active_u64).map_err(|_| invalid_ogon("leaf 'active' is out of range"))?;
    if active >= tabs.len() {
        return Err(invalid_ogon(format!(
            "leaf 'active' {active} is out of range for {} tabs",
            tabs.len()
        )));
    }
    Ok(Node::Leaf { tabs, active })
}

fn split_node_from_ogon(
    value: &OgonValue,
    entries: &BTreeMap<String, OgonValue>,
    depth: usize,
    seen: &mut BTreeSet<PanelId>,
    count: &mut usize,
) -> Result<Node, DockError> {
    let child_depth = depth.saturating_add(1);
    if child_depth > MAX_DEPTH {
        return Err(DockError::DepthExceeded {
            depth: child_depth,
            limit: MAX_DEPTH,
        });
    }
    for key in entries.keys() {
        if !matches!(key.as_str(), "kind" | "dir" | "ratio" | "first" | "second") {
            return Err(invalid_ogon(format!("unknown field '{key}' in split node")));
        }
    }
    let dir_value = required_ogon_field(value, "dir", "split node")?;
    let dir_text = dir_value
        .as_str()
        .ok_or_else(|| invalid_ogon("split 'dir' must be a string"))?;
    let dir = match dir_text {
        "horizontal" => SplitDir::Horizontal,
        "vertical" => SplitDir::Vertical,
        other => {
            return Err(invalid_ogon(format!("unknown split direction '{other}'")));
        }
    };
    let ratio = ratio_from_ogon(required_ogon_field(value, "ratio", "split node")?)?;
    let first = node_from_ogon(
        required_ogon_field(value, "first", "split node")?,
        child_depth,
        seen,
        count,
    )?;
    let second = node_from_ogon(
        required_ogon_field(value, "second", "split node")?,
        child_depth,
        seen,
        count,
    )?;
    Ok(Node::Split {
        dir,
        ratio,
        first: Box::new(first),
        second: Box::new(second),
    })
}

fn floating_to_ogon(entry: &FloatingPanel) -> Result<OgonValue, DockError> {
    let mut object = BTreeMap::new();
    object.insert("panel".to_string(), panel_id_to_ogon(entry.panel));
    object.insert("rect".to_string(), rect_to_ogon(entry.rect));
    Ok(OgonValue::Object(object))
}

fn floating_from_ogon(
    value: &OgonValue,
    seen: &mut BTreeSet<PanelId>,
    count: &mut usize,
) -> Result<FloatingPanel, DockError> {
    check_ogon_object_keys(value, &["panel", "rect"], "floating entry")?;
    let panel = panel_id_from_ogon(required_ogon_field(value, "panel", "floating entry")?)?;
    if !seen.insert(panel) {
        return Err(invalid_ogon(format!("duplicate panel id {panel}")));
    }
    *count = count.saturating_add(1);
    if *count > MAX_PANELS {
        return Err(DockError::TooManyPanels {
            count: *count,
            limit: MAX_PANELS,
        });
    }
    let rect = rect_from_ogon(required_ogon_field(value, "rect", "floating entry")?)?;
    Ok(FloatingPanel { panel, rect })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::Value as Json;
    use std::error::Error as StdError;

    const EPS: f32 = 1e-3;

    fn rect(min_x: f32, min_y: f32, max_x: f32, max_y: f32) -> Rect {
        Rect::new(Vec2::new(min_x, min_y), Vec2::new(max_x, max_y)).unwrap()
    }

    fn assert_rect_close(actual: Rect, expected: Rect) {
        assert!(
            (actual.min.x - expected.min.x).abs() <= EPS,
            "{actual:?} != {expected:?}"
        );
        assert!(
            (actual.min.y - expected.min.y).abs() <= EPS,
            "{actual:?} != {expected:?}"
        );
        assert!(
            (actual.max.x - expected.max.x).abs() <= EPS,
            "{actual:?} != {expected:?}"
        );
        assert!(
            (actual.max.y - expected.max.y).abs() <= EPS,
            "{actual:?} != {expected:?}"
        );
    }

    fn assert_interiors_disjoint(placements: &[DockPlacement]) {
        for (index, left) in placements.iter().enumerate() {
            for right in placements.iter().skip(index + 1) {
                let disjoint = left.rect.max.x <= right.rect.min.x
                    || right.rect.max.x <= left.rect.min.x
                    || left.rect.max.y <= right.rect.min.y
                    || right.rect.max.y <= left.rect.min.y;
                assert!(
                    disjoint,
                    "leaf rects overlap: {:?} and {:?}",
                    left.rect, right.rect
                );
            }
        }
    }

    fn p(raw: u64) -> PanelId {
        PanelId::new(raw)
    }

    #[test]
    fn panel_id_new_display_and_named_are_deterministic() {
        let raw = PanelId::new(42);
        assert_eq!(raw.get(), 42);
        assert_eq!(raw.to_string(), "42");
        assert_eq!(PanelId::named("inspector"), PanelId::named("inspector"));
        assert_ne!(PanelId::named("inspector"), PanelId::named("console"));
        assert_ne!(PanelId::named("console"), PanelId::named("console "));
        assert_eq!(
            PanelId::named("\u{043f}\u{0430}\u{043d}\u{0435}\u{043b}\u{044c}"),
            PanelId::named("\u{043f}\u{0430}\u{043d}\u{0435}\u{043b}\u{044c}")
        );
        assert_ne!(PanelId::named("panel"), PanelId::named("panel2"));
    }

    #[test]
    fn panel_id_named_matches_fnv1a_64_vectors() {
        assert_eq!(PanelId::named("").get(), 0xcbf2_9ce4_8422_2325);
        assert_eq!(PanelId::named("a").get(), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(PanelId::named("foobar").get(), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn open_focus_and_duplicates_behave_deterministically() {
        let mut dock = DockLayout::new();
        assert!(dock.is_empty());
        assert_eq!(dock.active_panel(), None);
        assert_eq!(dock.open_panel(p(1)), Ok(()));
        assert_eq!(dock.open_panel(p(2)), Ok(()));
        assert_eq!(dock.panel_count(), 2);
        assert_eq!(
            dock.leaves(),
            vec![DockLeaf {
                tabs: vec![p(1), p(2)],
                active: 1
            }]
        );
        assert_eq!(dock.active_panel(), Some(p(2)));

        assert_eq!(dock.open_panel(p(1)), Ok(()));
        assert_eq!(dock.panel_count(), 2);
        assert_eq!(
            dock.leaves(),
            vec![DockLeaf {
                tabs: vec![p(1), p(2)],
                active: 0
            }]
        );
        assert_eq!(dock.active_panel(), Some(p(1)));
        assert_eq!(dock.panels(), vec![p(1), p(2)]);

        assert_eq!(dock.focus_panel(p(2)), Ok(()));
        assert_eq!(dock.active_panel(), Some(p(2)));
        let snapshot = dock.to_json_str().unwrap();
        assert_eq!(dock.focus_panel(p(99)), Err(DockError::UnknownPanel(p(99))));
        assert_eq!(snapshot, dock.to_json_str().unwrap());
    }

    #[test]
    fn close_active_tab_uses_index_then_last_rule() {
        let mut dock = DockLayout::new();
        for panel in [p(1), p(2), p(3)] {
            dock.open_panel(panel).unwrap();
        }
        assert_eq!(dock.leaves()[0].active, 2);
        dock.close_panel(p(3)).unwrap();
        assert_eq!(
            dock.leaves(),
            vec![DockLeaf {
                tabs: vec![p(1), p(2)],
                active: 1
            }]
        );
        assert_eq!(dock.active_panel(), Some(p(2)));

        dock.open_panel(p(3)).unwrap();
        dock.activate_tab(p(2)).unwrap();
        dock.close_panel(p(2)).unwrap();
        assert_eq!(
            dock.leaves(),
            vec![DockLeaf {
                tabs: vec![p(1), p(3)],
                active: 1
            }]
        );
        assert_eq!(dock.active_panel(), Some(p(3)));

        dock.activate_tab(p(1)).unwrap();
        dock.close_panel(p(1)).unwrap();
        assert_eq!(
            dock.leaves(),
            vec![DockLeaf {
                tabs: vec![p(3)],
                active: 0
            }]
        );
        assert_eq!(dock.active_panel(), Some(p(3)));

        dock.close_panel(p(3)).unwrap();
        assert!(dock.is_empty());
        assert_eq!(dock.active_panel(), None);
        assert_eq!(dock.leaves(), Vec::new());
        assert_eq!(dock.close_panel(p(3)), Err(DockError::UnknownPanel(p(3))));
    }

    #[test]
    fn close_collapses_parent_split_and_falls_back_focus() {
        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.split_leaf(p(1), SplitDir::Horizontal, 0.5, p(2))
            .unwrap();
        dock.open_panel(p(3)).unwrap();
        assert_eq!(dock.active_panel(), Some(p(3)));
        assert_eq!(dock.leaves().len(), 2);

        dock.close_panel(p(2)).unwrap();
        assert_eq!(
            dock.leaves(),
            vec![
                DockLeaf {
                    tabs: vec![p(1)],
                    active: 0
                },
                DockLeaf {
                    tabs: vec![p(3)],
                    active: 0
                }
            ]
        );
        dock.close_panel(p(3)).unwrap();
        assert_eq!(
            dock.leaves(),
            vec![DockLeaf {
                tabs: vec![p(1)],
                active: 0
            }]
        );
        assert_eq!(dock.active_panel(), Some(p(1)));

        let mut dock2 = DockLayout::new();
        dock2.open_panel(p(1)).unwrap();
        dock2
            .split_leaf(p(1), SplitDir::Vertical, 0.4, p(2))
            .unwrap();
        dock2.close_panel(p(2)).unwrap();
        let placements = dock2.layout(rect(0.0, 0.0, 100.0, 100.0)).unwrap();
        assert_eq!(placements.len(), 1);
        assert_eq!(placements[0].panel, p(1));
        assert_rect_close(placements[0].rect, rect(0.0, 0.0, 100.0, 100.0));
    }

    #[test]
    fn activate_tab_and_focus_rules() {
        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.open_panel(p(2)).unwrap();
        assert_eq!(dock.activate_tab(p(1)), Ok(()));
        assert_eq!(dock.leaves()[0].active, 0);
        assert_eq!(dock.active_panel(), Some(p(1)));
        assert_eq!(dock.activate_tab(p(7)), Err(DockError::UnknownPanel(p(7))));

        dock.float_panel(p(2), rect(10.0, 10.0, 50.0, 50.0))
            .unwrap();
        assert_eq!(dock.active_panel(), Some(p(2)));
        assert_eq!(dock.activate_tab(p(2)), Err(DockError::NotDocked(p(2))));
        assert_eq!(dock.focus_panel(p(1)), Ok(()));
        assert!(!dock.activate_docked(p(2)));
        dock.open_panel(p(2)).unwrap();
        assert_eq!(dock.active_panel(), Some(p(2)));
        assert_eq!(dock.floating().len(), 1);
        assert_eq!(dock.panel_count(), 2);
    }

    #[test]
    fn split_layout_horizontal_vertical_and_ratios() {
        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.split_leaf(p(1), SplitDir::Horizontal, 0.5, p(2))
            .unwrap();
        let viewport = rect(0.0, 0.0, 1000.0, 800.0);
        let placements = dock.layout(viewport).unwrap();
        assert_eq!(placements.len(), 2);
        assert_eq!(placements[0].panel, p(1));
        assert_eq!(placements[1].panel, p(2));
        assert_rect_close(placements[0].rect, rect(0.0, 0.0, 500.0, 800.0));
        assert_rect_close(placements[1].rect, rect(500.0, 0.0, 1000.0, 800.0));
        assert_eq!(placements[0].rect.max.x, placements[1].rect.min.x);
        assert_interiors_disjoint(&placements);
        for placement in &placements {
            assert!(viewport.contains_rect(placement.rect));
        }

        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.split_leaf(p(1), SplitDir::Horizontal, 0.3, p(2))
            .unwrap();
        let placements = dock.layout(viewport).unwrap();
        assert_rect_close(placements[0].rect, rect(0.0, 0.0, 300.0, 800.0));
        assert_rect_close(placements[1].rect, rect(300.0, 0.0, 1000.0, 800.0));
        assert_eq!(placements[0].rect.max.x, placements[1].rect.min.x);
        assert_interiors_disjoint(&placements);

        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.split_leaf(p(1), SplitDir::Vertical, 0.5, p(2))
            .unwrap();
        let placements = dock.layout(viewport).unwrap();
        assert_rect_close(placements[0].rect, rect(0.0, 0.0, 1000.0, 400.0));
        assert_rect_close(placements[1].rect, rect(0.0, 400.0, 1000.0, 800.0));
        assert_eq!(placements[0].rect.max.y, placements[1].rect.min.y);
        assert_interiors_disjoint(&placements);
    }

    #[test]
    fn nested_splits_layout_in_first_to_second_order() {
        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.split_leaf(p(1), SplitDir::Horizontal, 0.5, p(2))
            .unwrap();
        dock.split_leaf(p(2), SplitDir::Vertical, 0.5, p(3))
            .unwrap();
        dock.split_leaf(p(1), SplitDir::Vertical, 0.3, p(4))
            .unwrap();
        let viewport = rect(0.0, 0.0, 1000.0, 800.0);
        let placements = dock.layout(viewport).unwrap();
        assert_eq!(
            placements.iter().map(|item| item.panel).collect::<Vec<_>>(),
            vec![p(1), p(4), p(2), p(3)]
        );
        assert_rect_close(placements[0].rect, rect(0.0, 0.0, 500.0, 240.0));
        assert_rect_close(placements[1].rect, rect(0.0, 240.0, 500.0, 800.0));
        assert_rect_close(placements[2].rect, rect(500.0, 0.0, 1000.0, 400.0));
        assert_rect_close(placements[3].rect, rect(500.0, 400.0, 1000.0, 800.0));
        assert_interiors_disjoint(&placements);
        for placement in &placements {
            assert!(viewport.contains_rect(placement.rect));
        }

        dock.focus_panel(p(1)).unwrap();
        dock.open_panel(p(5)).unwrap();
        let placements = dock.layout(viewport).unwrap();
        assert_eq!(placements[0].panel, p(5));
        assert_eq!(placements[0].tabs, vec![p(1), p(5)]);
        assert_eq!(placements[0].active, 1);
        assert_rect_close(placements[0].rect, rect(0.0, 0.0, 500.0, 240.0));
        dock.activate_tab(p(1)).unwrap();
        let placements = dock.layout(viewport).unwrap();
        assert_eq!(placements[0].panel, p(1));
        assert_eq!(placements[0].active, 0);
    }

    #[test]
    fn split_ratio_clamps_and_rejects_non_finite() {
        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.split_leaf(p(1), SplitDir::Horizontal, 0.0, p(2))
            .unwrap();
        let placements = dock.layout(rect(0.0, 0.0, 100.0, 100.0)).unwrap();
        assert_rect_close(placements[0].rect, rect(0.0, 0.0, 10.0, 100.0));

        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.split_leaf(p(1), SplitDir::Horizontal, 5.0, p(2))
            .unwrap();
        let placements = dock.layout(rect(0.0, 0.0, 100.0, 100.0)).unwrap();
        assert_rect_close(placements[0].rect, rect(0.0, 0.0, 90.0, 100.0));

        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        let before = dock.to_json_str().unwrap();
        assert!(matches!(
            dock.split_leaf(p(1), SplitDir::Horizontal, f32::NAN, p(2)),
            Err(DockError::InvalidRatio(value)) if value.is_nan()
        ));
        assert_eq!(before, dock.to_json_str().unwrap());
        assert!(matches!(
            dock.split_leaf(p(1), SplitDir::Horizontal, f32::INFINITY, p(2)),
            Err(DockError::InvalidRatio(_))
        ));
        assert_eq!(before, dock.to_json_str().unwrap());
    }

    #[test]
    fn layout_enforces_min_leaf_size_policy() {
        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.split_leaf(p(1), SplitDir::Horizontal, 0.1, p(2))
            .unwrap();
        let placements = dock.layout(rect(0.0, 0.0, 50.0, 50.0)).unwrap();
        assert_rect_close(placements[0].rect, rect(0.0, 0.0, 8.0, 50.0));
        assert_rect_close(placements[1].rect, rect(8.0, 0.0, 50.0, 50.0));

        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.split_leaf(p(1), SplitDir::Vertical, 0.9, p(2))
            .unwrap();
        let placements = dock.layout(rect(0.0, 0.0, 50.0, 50.0)).unwrap();
        assert_rect_close(placements[0].rect, rect(0.0, 0.0, 50.0, 42.0));
        assert_rect_close(placements[1].rect, rect(0.0, 42.0, 50.0, 50.0));

        let narrow = dock.layout(rect(0.0, 0.0, 50.0, 15.0));
        assert_eq!(narrow, Err(DockError::InvalidGeometry));

        let mut single = DockLayout::new();
        single.open_panel(p(1)).unwrap();
        assert_eq!(
            single.layout(rect(0.0, 0.0, 4.0, 100.0)),
            Err(DockError::InvalidGeometry)
        );
        assert_eq!(
            single.layout(rect(0.0, 0.0, 100.0, 4.0)),
            Err(DockError::InvalidGeometry)
        );
        let nan_viewport = Rect {
            min: Vec2::new(0.0, 0.0),
            max: Vec2::new(f32::NAN, 100.0),
        };
        assert_eq!(single.layout(nan_viewport), Err(DockError::InvalidRect));
        let inverted_viewport = Rect {
            min: Vec2::new(10.0, 10.0),
            max: Vec2::new(0.0, 100.0),
        };
        assert_eq!(
            single.layout(inverted_viewport),
            Err(DockError::InvalidRect)
        );

        let empty = DockLayout::new();
        assert_eq!(empty.layout(rect(0.0, 0.0, 0.0, 0.0)), Ok(Vec::new()));
        let infinite_viewport = Rect {
            min: Vec2::new(0.0, 0.0),
            max: Vec2::new(f32::INFINITY, 10.0),
        };
        assert_eq!(empty.layout(infinite_viewport), Err(DockError::InvalidRect));
    }

    #[test]
    fn split_errors_preserve_state() {
        let mut dock = DockLayout::new();
        assert_eq!(
            dock.split_focused(SplitDir::Horizontal, 0.5, p(1)),
            Err(DockError::NoFocusedPanel)
        );
        dock.open_panel(p(1)).unwrap();
        dock.split_leaf(p(1), SplitDir::Horizontal, 0.5, p(2))
            .unwrap();
        let before = dock.to_json_str().unwrap();
        assert_eq!(
            dock.split_leaf(p(9), SplitDir::Horizontal, 0.5, p(3)),
            Err(DockError::UnknownPanel(p(9)))
        );
        assert_eq!(
            dock.split_leaf(p(1), SplitDir::Horizontal, 0.5, p(2)),
            Err(DockError::PanelAlreadyOpen(p(2)))
        );
        assert_eq!(
            dock.split_leaf(p(1), SplitDir::Horizontal, 0.5, p(1)),
            Err(DockError::PanelAlreadyOpen(p(1)))
        );
        assert_eq!(before, dock.to_json_str().unwrap());

        dock.float_panel(p(1), rect(0.0, 0.0, 50.0, 50.0)).unwrap();
        assert_eq!(
            dock.split_leaf(p(1), SplitDir::Horizontal, 0.5, p(3)),
            Err(DockError::NotDocked(p(1)))
        );
        dock.focus_panel(p(1)).unwrap();
        assert_eq!(
            dock.split_focused(SplitDir::Horizontal, 0.5, p(3)),
            Err(DockError::NotDocked(p(1)))
        );
        let before = dock.to_json_str().unwrap();
        assert_eq!(before, dock.to_json_str().unwrap());
    }

    #[test]
    fn move_tab_moves_between_leaves_and_collapses_source() {
        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.split_leaf(p(1), SplitDir::Horizontal, 0.5, p(2))
            .unwrap();
        dock.open_panel(p(3)).unwrap();
        assert_eq!(
            dock.leaves()[1],
            DockLeaf {
                tabs: vec![p(2), p(3)],
                active: 1
            }
        );

        dock.move_tab(p(2), p(1)).unwrap();
        assert_eq!(
            dock.leaves(),
            vec![
                DockLeaf {
                    tabs: vec![p(1), p(2)],
                    active: 1
                },
                DockLeaf {
                    tabs: vec![p(3)],
                    active: 0
                },
            ]
        );
        assert_eq!(dock.active_panel(), Some(p(2)));
        let mut panels = dock.panels();
        panels.sort();
        assert_eq!(panels, vec![p(1), p(2), p(3)]);

        dock.move_tab(p(1), p(2)).unwrap();
        assert_eq!(
            dock.leaves()[0],
            DockLeaf {
                tabs: vec![p(1), p(2)],
                active: 0
            }
        );
        assert_eq!(dock.panel_count(), 3);

        dock.move_tab(p(3), p(1)).unwrap();
        assert_eq!(
            dock.leaves(),
            vec![DockLeaf {
                tabs: vec![p(1), p(2), p(3)],
                active: 2
            }]
        );
        assert_eq!(dock.leaves().len(), 1);

        let mut dock2 = DockLayout::new();
        dock2.open_panel(p(1)).unwrap();
        dock2
            .split_leaf(p(1), SplitDir::Vertical, 0.5, p(2))
            .unwrap();
        dock2.move_tab(p(2), p(1)).unwrap();
        let placements = dock2.layout(rect(0.0, 0.0, 100.0, 100.0)).unwrap();
        assert_eq!(placements.len(), 1);
        assert_eq!(placements[0].tabs, vec![p(1), p(2)]);
        assert_rect_close(placements[0].rect, rect(0.0, 0.0, 100.0, 100.0));
    }

    #[test]
    fn move_tab_errors_preserve_state() {
        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.split_leaf(p(1), SplitDir::Horizontal, 0.5, p(2))
            .unwrap();
        dock.float_panel(p(2), rect(0.0, 0.0, 20.0, 20.0)).unwrap();
        let before = dock.to_json_str().unwrap();
        assert_eq!(
            dock.move_tab(p(9), p(1)),
            Err(DockError::UnknownPanel(p(9)))
        );
        assert_eq!(
            dock.move_tab(p(1), p(9)),
            Err(DockError::UnknownPanel(p(9)))
        );
        assert_eq!(dock.move_tab(p(2), p(1)), Err(DockError::NotDocked(p(2))));
        assert_eq!(dock.move_tab(p(1), p(2)), Err(DockError::NotDocked(p(2))));
        assert_eq!(before, dock.to_json_str().unwrap());
    }

    #[test]
    fn float_and_dock_floating_round_trip() {
        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.split_leaf(p(1), SplitDir::Horizontal, 0.5, p(2))
            .unwrap();
        let floating_rect = rect(10.0, 20.0, 110.0, 120.0);
        dock.float_panel(p(2), floating_rect).unwrap();
        assert_eq!(dock.panel_count(), 2);
        assert_eq!(
            dock.leaves(),
            vec![DockLeaf {
                tabs: vec![p(1)],
                active: 0
            }]
        );
        assert_eq!(
            dock.floating(),
            &[FloatingPanel {
                panel: p(2),
                rect: floating_rect
            }]
        );
        assert_eq!(dock.active_panel(), Some(p(2)));
        assert_eq!(dock.layout(rect(0.0, 0.0, 200.0, 200.0)).unwrap().len(), 1);
        assert_eq!(
            dock.float_panel(p(2), floating_rect),
            Err(DockError::PanelAlreadyOpen(p(2)))
        );
        assert_eq!(
            dock.float_panel(p(9), floating_rect),
            Err(DockError::UnknownPanel(p(9)))
        );

        dock.dock_floating(p(2), p(1)).unwrap();
        assert!(dock.floating().is_empty());
        assert_eq!(
            dock.leaves(),
            vec![DockLeaf {
                tabs: vec![p(1), p(2)],
                active: 1
            }]
        );
        assert_eq!(dock.active_panel(), Some(p(2)));
        assert_eq!(
            dock.dock_floating(p(2), p(1)),
            Err(DockError::NotFloating(p(2)))
        );
        assert_eq!(
            dock.dock_floating(p(9), p(1)),
            Err(DockError::UnknownPanel(p(9)))
        );

        dock.float_panel(p(1), floating_rect).unwrap();
        dock.float_panel(p(2), rect(0.0, 0.0, 10.0, 10.0)).unwrap();
        assert_eq!(dock.floating().len(), 2);
        assert!(dock
            .layout(rect(0.0, 0.0, 100.0, 100.0))
            .unwrap()
            .is_empty());
        assert_eq!(dock.panels(), vec![p(1), p(2)]);
        assert_eq!(
            dock.dock_floating(p(1), p(2)),
            Err(DockError::NotDocked(p(2)))
        );
        assert_eq!(dock.floating().len(), 2);
        assert_eq!(
            dock.dock_panel(p(1), p(9)),
            Err(DockError::UnknownPanel(p(9)))
        );
        assert_eq!(dock.floating().len(), 2);
    }

    #[test]
    fn float_validation_and_last_docked_panel() {
        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        let invalid_rects = [
            Rect {
                min: Vec2::new(f32::NAN, 0.0),
                max: Vec2::new(10.0, 10.0),
            },
            Rect {
                min: Vec2::new(0.0, 0.0),
                max: Vec2::new(f32::INFINITY, 10.0),
            },
            Rect {
                min: Vec2::new(0.0, 0.0),
                max: Vec2::new(0.0, 10.0),
            },
            Rect {
                min: Vec2::new(0.0, 0.0),
                max: Vec2::new(10.0, -5.0),
            },
            Rect {
                min: Vec2::new(10.0, 0.0),
                max: Vec2::new(5.0, 10.0),
            },
        ];
        let before = dock.to_json_str().unwrap();
        for bad in invalid_rects {
            assert_eq!(dock.float_panel(p(1), bad), Err(DockError::InvalidRect));
            assert_eq!(before, dock.to_json_str().unwrap());
        }

        dock.float_panel(p(1), rect(5.0, 5.0, 45.0, 45.0)).unwrap();
        assert!(!dock.is_empty());
        assert_eq!(dock.leaves(), Vec::new());
        assert_eq!(dock.layout(rect(0.0, 0.0, 100.0, 100.0)), Ok(Vec::new()));
        assert_eq!(dock.active_panel(), Some(p(1)));
        assert_eq!(dock.close_panel(p(1)), Ok(()));
        assert!(dock.is_empty());
        assert_eq!(dock.active_panel(), None);
    }

    #[test]
    fn dock_panel_dispatches_docked_and_floating() {
        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.open_panel(p(2)).unwrap();
        dock.split_leaf(p(2), SplitDir::Horizontal, 0.5, p(3))
            .unwrap();
        dock.dock_panel(p(2), p(3)).unwrap();
        assert_eq!(dock.leaves()[1].tabs, vec![p(3), p(2)]);
        dock.float_panel(p(2), rect(0.0, 0.0, 10.0, 10.0)).unwrap();
        dock.dock_panel(p(2), p(1)).unwrap();
        assert!(dock.floating().is_empty());
        assert_eq!(dock.leaves()[0].tabs, vec![p(1), p(2)]);
        assert_eq!(
            dock.dock_panel(p(9), p(1)),
            Err(DockError::UnknownPanel(p(9)))
        );
    }

    #[test]
    fn limits_are_checked_without_mutation() {
        let mut dock = DockLayout::new();
        for index in 0..MAX_TABS_PER_LEAF {
            dock.open_panel(p(index as u64 + 1)).unwrap();
        }
        assert_eq!(dock.panel_count(), MAX_TABS_PER_LEAF);
        let before = dock.to_json_str().unwrap();
        assert_eq!(
            dock.open_panel(p(1000)),
            Err(DockError::TooManyTabs {
                count: MAX_TABS_PER_LEAF + 1,
                limit: MAX_TABS_PER_LEAF,
            })
        );
        assert_eq!(before, dock.to_json_str().unwrap());

        let mut dock = DockLayout::new();
        let mut next = 1u64;
        for leaf in 0..4 {
            if leaf > 0 {
                dock.split_focused(SplitDir::Horizontal, 0.5, p(next))
                    .unwrap();
                next += 1;
            }
            let to_open = if leaf == 0 {
                MAX_TABS_PER_LEAF
            } else {
                MAX_TABS_PER_LEAF - 1
            };
            for _ in 0..to_open {
                dock.open_panel(p(next)).unwrap();
                next += 1;
            }
        }
        assert_eq!(dock.panel_count(), MAX_PANELS);
        assert_eq!(dock.leaves().len(), 4);
        let before = dock.to_json_str().unwrap();
        assert_eq!(
            dock.open_panel(p(10_000)),
            Err(DockError::TooManyPanels {
                count: MAX_PANELS + 1,
                limit: MAX_PANELS,
            })
        );
        assert_eq!(
            dock.split_leaf(p(1), SplitDir::Horizontal, 0.5, p(10_001)),
            Err(DockError::TooManyPanels {
                count: MAX_PANELS + 1,
                limit: MAX_PANELS,
            })
        );
        assert_eq!(before, dock.to_json_str().unwrap());
        dock.open_panel(p(1)).unwrap();
        assert_eq!(dock.panel_count(), MAX_PANELS);
    }

    #[test]
    fn depth_limit_is_checked_without_mutation() {
        let mut dock = DockLayout::new();
        dock.open_panel(p(0)).unwrap();
        let mut active = p(0);
        for depth in 1..=MAX_DEPTH {
            let next = p(depth as u64);
            dock.split_focused(SplitDir::Horizontal, 0.5, next).unwrap();
            active = next;
        }
        assert_eq!(dock.active_panel(), Some(active));
        assert_eq!(dock.panel_count(), MAX_DEPTH + 1);
        let before = dock.to_json_str().unwrap();
        assert_eq!(
            dock.split_focused(SplitDir::Horizontal, 0.5, p(999)),
            Err(DockError::DepthExceeded {
                depth: MAX_DEPTH + 1,
                limit: MAX_DEPTH,
            })
        );
        assert_eq!(
            dock.split_leaf(p(MAX_DEPTH as u64), SplitDir::Horizontal, 0.5, p(999)),
            Err(DockError::DepthExceeded {
                depth: MAX_DEPTH + 1,
                limit: MAX_DEPTH,
            })
        );
        assert_eq!(before, dock.to_json_str().unwrap());
        assert_eq!(dock.validate(), Ok(()));
    }

    fn sample_layout() -> DockLayout {
        let a = PanelId::named("editor.inspector");
        let b = PanelId::named("editor.console");
        let c = PanelId::named("editor.content");
        let d = PanelId::new(7);
        let e = PanelId::new(8);
        let f = PanelId::named("editor.timeline");
        let g = PanelId::new(11);
        let mut dock = DockLayout::new();
        dock.open_panel(a).unwrap();
        dock.open_panel(b).unwrap();
        dock.split_leaf(b, SplitDir::Vertical, 0.3, c).unwrap();
        dock.split_leaf(c, SplitDir::Horizontal, 0.7, d).unwrap();
        dock.open_panel(e).unwrap();
        dock.float_panel(e, rect(10.5, 20.25, 110.5, 120.25))
            .unwrap();
        dock.open_panel(f).unwrap();
        dock.split_leaf(f, SplitDir::Horizontal, 0.6, g).unwrap();
        dock.float_panel(g, rect(-30.0, 0.0, 10.0, 40.0)).unwrap();
        dock
    }

    #[test]
    fn json_round_trip_preserves_tree_tabs_active_ratio_and_floating() {
        let dock = sample_layout();
        let json_text = dock.to_json_str().unwrap();
        let restored = DockLayout::from_json_str(&json_text).unwrap();
        assert_eq!(restored.root, dock.root);
        assert_eq!(restored.floating, dock.floating);
        assert_eq!(restored.leaves(), dock.leaves());
        assert_eq!(restored.panels(), dock.panels());
        assert_eq!(restored.focused(), Some(PanelId::named("editor.console")));
        assert_eq!(
            restored.layout(rect(0.0, 0.0, 1200.0, 900.0)),
            dock.layout(rect(0.0, 0.0, 1200.0, 900.0))
        );
        assert_eq!(restored.to_json_str().unwrap(), json_text);
        assert_eq!(restored.validate(), Ok(()));

        let parsed = json::parse(&json_text).unwrap();
        assert_eq!(parsed.get("schema").and_then(Json::as_u64), Some(1));
        let root = parsed.get("root").unwrap();
        assert_eq!(root.get("kind").and_then(Json::as_str), Some("split"));
        assert_eq!(root.get("dir").and_then(Json::as_str), Some("vertical"));
        let floating = parsed.get("floating").and_then(Json::as_array).unwrap();
        assert_eq!(floating.len(), 2);
        assert_eq!(floating[0].get("panel").and_then(Json::as_u64), Some(8));
        assert_eq!(floating[1].get("panel").and_then(Json::as_u64), Some(11));
        let rect_value = floating[0].get("rect").unwrap();
        assert!(matches!(
            rect_value
                .get("min")
                .and_then(|point| point.get("x")),
            Some(Json::Number(value)) if (*value - 10.5).abs() < 1e-6
        ));
        assert!(matches!(
            rect_value
                .get("max")
                .and_then(|point| point.get("y")),
            Some(Json::Number(value)) if (*value - 120.25).abs() < 1e-6
        ));
    }

    #[test]
    fn json_named_ids_round_trip_losslessly_with_string_encoding() {
        let name = "editor.inspector";
        let id = PanelId::named(name);
        assert!(id.get() > MAX_SAFE_JSON_INT);
        let mut dock = DockLayout::new();
        dock.open_panel(id).unwrap();
        dock.open_panel(PanelId::new(5)).unwrap();
        let value = dock.to_json().unwrap();
        let root = value.get("root").unwrap();
        let tabs = root.get("tabs").and_then(Json::as_array).unwrap();
        assert!(matches!(tabs[0], Json::String(_)));
        assert_eq!(tabs[0].as_str(), Some(id.get().to_string().as_str()));
        assert_eq!(tabs[1].as_u64(), Some(5));
        let text = dock.to_json_str().unwrap();
        let restored = DockLayout::from_json_str(&text).unwrap();
        assert_eq!(restored.panels(), vec![id, PanelId::new(5)]);
        assert_eq!(restored.to_json_str().unwrap(), text);
    }

    #[test]
    fn json_accepts_decimal_string_ids_and_rejects_malformed_ones() {
        let valid = r#"{"schema":1,"root":{"kind":"leaf","tabs":["18446744073709551615",0,9007199254740991],"active":1},"floating":[]}"#;
        let dock = DockLayout::from_json_str(valid).unwrap();
        assert_eq!(
            dock.panels(),
            vec![
                PanelId::new(u64::MAX),
                PanelId::new(0),
                PanelId::new(MAX_SAFE_JSON_INT)
            ]
        );
        for bad in [
            r#"{"schema":1,"root":{"kind":"leaf","tabs":["01"],"active":0},"floating":[]}"#,
            r#"{"schema":1,"root":{"kind":"leaf","tabs":[""],"active":0},"floating":[]}"#,
            r#"{"schema":1,"root":{"kind":"leaf","tabs":["+1"],"active":0},"floating":[]}"#,
            r#"{"schema":1,"root":{"kind":"leaf","tabs":["99999999999999999999"],"active":0},"floating":[]}"#,
            r#"{"schema":1,"root":{"kind":"leaf","tabs":[9007199254740992],"active":0},"floating":[]}"#,
            r#"{"schema":1,"root":{"kind":"leaf","tabs":[true],"active":0},"floating":[]}"#,
        ] {
            assert!(
                matches!(
                    DockLayout::from_json_str(bad),
                    Err(DockError::InvalidJson(_))
                ),
                "expected InvalidJson for {bad}"
            );
        }
    }

    #[test]
    fn json_rejects_schema_keys_types_and_kinds() {
        let cases: &[(&str, &str)] = &[
            (r#"{"schema":2,"root":null,"floating":[]}"#, "schema"),
            (r#"{"schema":-1,"root":null,"floating":[]}"#, "schema"),
            (r#"{"schema":1.5,"root":null,"floating":[]}"#, "schema"),
            (r#"{"schema":"1","root":null,"floating":[]}"#, "schema"),
            (
                r#"{"schema":1,"root":null,"floating":[],"extra":0}"#,
                "extra",
            ),
            (r#"{"schema":1,"root":null}"#, "missing"),
            (r#"{"schema":1,"floating":[]}"#, "missing"),
            (r#"{"schema":1,"root":null,"floating":{}}"#, "floating"),
            (r#"{"schema":1,"root":[],"floating":[]}"#, "object"),
            (
                r#"{"schema":1,"root":{"kind":"grid"},"floating":[]}"#,
                "kind",
            ),
            (r#"{"schema":1,"root":{"kind":1},"floating":[]}"#, "kind"),
            (
                r#"{"schema":1,"root":{"kind":"leaf","tabs":[1],"active":0,"x":1},"floating":[]}"#,
                "unknown",
            ),
            (
                r#"{"schema":1,"root":{"kind":"leaf","tabs":[],"active":0},"floating":[]}"#,
                "empty",
            ),
            (
                r#"{"schema":1,"root":{"kind":"leaf","tabs":[1],"active":1},"floating":[]}"#,
                "active",
            ),
            (
                r#"{"schema":1,"root":{"kind":"leaf","tabs":[1],"active":-1},"floating":[]}"#,
                "active",
            ),
            (
                r#"{"schema":1,"root":{"kind":"leaf","tabs":[1],"active":0.5},"floating":[]}"#,
                "active",
            ),
            (
                r#"{"schema":1,"root":{"kind":"leaf","tabs":[1,1],"active":0},"floating":[]}"#,
                "duplicate",
            ),
            (
                r#"{"schema":1,"root":{"kind":"split","dir":"diagonal","ratio":0.5,"first":{"kind":"leaf","tabs":[1],"active":0},"second":{"kind":"leaf","tabs":[2],"active":0}},"floating":[]}"#,
                "dir",
            ),
            (
                r#"{"schema":1,"root":{"kind":"split","dir":"horizontal","ratio":0.5,"first":{"kind":"leaf","tabs":[1],"active":0}},"floating":[]}"#,
                "second",
            ),
            (
                r#"{"schema":1,"root":{"kind":"split","dir":"horizontal","ratio":0.5,"first":{"kind":"leaf","tabs":[1],"active":0},"second":{"kind":"leaf","tabs":[1],"active":0}},"floating":[]}"#,
                "duplicate",
            ),
            (
                r#"{"schema":1,"root":{"kind":"split","dir":"horizontal","ratio":0.5,"first":{"kind":"leaf","tabs":[1],"active":0},"second":{"kind":"leaf","tabs":[2],"active":0},"extra":1},"floating":[]}"#,
                "unknown",
            ),
            (
                r#"{"schema":1,"root":null,"floating":[{"panel":1,"rect":{"min":{"x":0,"y":0},"max":{"x":10,"y":10}}},{"panel":1,"rect":{"min":{"x":0,"y":0},"max":{"x":10,"y":10}}}]}"#,
                "duplicate",
            ),
        ];
        for (text, needle) in cases {
            let error = DockLayout::from_json_str(text).unwrap_err();
            match error {
                DockError::UnsupportedSchema(2) => assert_eq!(*needle, "schema"),
                DockError::InvalidJson(message) => {
                    assert!(
                        message.contains(needle),
                        "message '{message}' should contain '{needle}' for {text}"
                    );
                }
                other => panic!("unexpected error {other:?} for {text}"),
            }
        }
        assert_eq!(
            DockLayout::from_json_str(r#"{"schema":2,"root":null,"floating":[]}"#),
            Err(DockError::UnsupportedSchema(2))
        );
    }

    #[test]
    fn json_rejects_invalid_ratios_and_rects() {
        for ratio in ["0.0", "1.0", "-0.5", "0.05", "0.95"] {
            let text = format!(
                r#"{{"schema":1,"root":{{"kind":"split","dir":"horizontal","ratio":{ratio},"first":{{"kind":"leaf","tabs":[1],"active":0}},"second":{{"kind":"leaf","tabs":[2],"active":0}}}},"floating":[]}}"#
            );
            assert!(
                matches!(
                    DockLayout::from_json_str(&text),
                    Err(DockError::InvalidRatio(_))
                ),
                "ratio {ratio} must be rejected"
            );
        }
        let wrong_type = r#"{"schema":1,"root":{"kind":"split","dir":"horizontal","ratio":"0.5","first":{"kind":"leaf","tabs":[1],"active":0},"second":{"kind":"leaf","tabs":[2],"active":0}},"floating":[]}"#;
        assert!(matches!(
            DockLayout::from_json_str(wrong_type),
            Err(DockError::InvalidJson(_))
        ));
        let nan_ratio = Json::Object(vec![
            ("schema".to_string(), Json::number(1.0).unwrap()),
            (
                "root".to_string(),
                Json::Object(vec![
                    ("kind".to_string(), Json::string("split")),
                    ("dir".to_string(), Json::string("horizontal")),
                    ("ratio".to_string(), Json::Number(f64::NAN)),
                    (
                        "first".to_string(),
                        Json::Object(vec![
                            ("kind".to_string(), Json::string("leaf")),
                            (
                                "tabs".to_string(),
                                Json::Array(vec![Json::number(1.0).unwrap()]),
                            ),
                            ("active".to_string(), Json::number(0.0).unwrap()),
                        ]),
                    ),
                    (
                        "second".to_string(),
                        Json::Object(vec![
                            ("kind".to_string(), Json::string("leaf")),
                            (
                                "tabs".to_string(),
                                Json::Array(vec![Json::number(2.0).unwrap()]),
                            ),
                            ("active".to_string(), Json::number(0.0).unwrap()),
                        ]),
                    ),
                ]),
            ),
            ("floating".to_string(), Json::Array(Vec::new())),
        ]);
        assert!(matches!(
            DockLayout::from_json(&nan_ratio),
            Err(DockError::InvalidRatio(value)) if value.is_nan()
        ));

        let rect_cases = [
            r#"{"schema":1,"root":null,"floating":[{"panel":1,"rect":{"min":{"x":0,"y":0},"max":{"x":0,"y":10}}}]}"#,
            r#"{"schema":1,"root":null,"floating":[{"panel":1,"rect":{"min":{"x":0,"y":0},"max":{"x":-5,"y":10}}}]}"#,
            r#"{"schema":1,"root":null,"floating":[{"panel":1,"rect":{"min":{"x":0,"y":0},"max":{"x":10,"y":10,"z":1}}}]}"#,
            r#"{"schema":1,"root":null,"floating":[{"panel":1,"rect":{"min":{"x":"0","y":0},"max":{"x":10,"y":10}}}]}"#,
            r#"{"schema":1,"root":null,"floating":[{"panel":1,"rect":{"min":{"x":0,"y":0}}}]}"#,
            r#"{"schema":1,"root":null,"floating":[{"panel":1,"rect":{"min":{"x":0,"y":0},"max":{"x":10,"y":10}},"extra":1}]}"#,
        ];
        let zero_width = DockLayout::from_json_str(rect_cases[0]);
        assert_eq!(zero_width, Err(DockError::InvalidRect));
        assert_eq!(
            DockLayout::from_json_str(rect_cases[1]),
            Err(DockError::InvalidRect)
        );
        for text in &rect_cases[2..] {
            assert!(
                matches!(
                    DockLayout::from_json_str(text),
                    Err(DockError::InvalidJson(_))
                ),
                "expected InvalidJson for {text}"
            );
        }
        let floating_only_invalid = [
            r#"{"schema":1,"root":null,"floating":[{"panel":1}]}"#,
            r#"{"schema":1,"root":null,"floating":[{"panel":1,"rect":{"min":{"x":0,"y":0},"max":{"x":10,"y":10}}},{"panel":1,"rect":{"min":{"x":0,"y":0},"max":{"x":10,"y":10}}}]}"#,
            r#"{"schema":1,"root":{"kind":"leaf","tabs":[1],"active":0},"floating":[{"panel":1,"rect":{"min":{"x":0,"y":0},"max":{"x":10,"y":10}}}]}"#,
        ];
        for text in floating_only_invalid {
            assert!(matches!(
                DockLayout::from_json_str(text),
                Err(DockError::InvalidJson(_))
            ));
        }
    }

    #[test]
    fn json_rejects_limits_and_deep_trees() {
        let mut leaf_tabs = Vec::new();
        for index in 0..=MAX_TABS_PER_LEAF {
            leaf_tabs.push(format!("{}", index + 1));
        }
        let too_many_tabs = format!(
            r#"{{"schema":1,"root":{{"kind":"leaf","tabs":[{}],"active":0}},"floating":[]}}"#,
            leaf_tabs.join(",")
        );
        assert_eq!(
            DockLayout::from_json_str(&too_many_tabs),
            Err(DockError::TooManyTabs {
                count: MAX_TABS_PER_LEAF + 1,
                limit: MAX_TABS_PER_LEAF,
            })
        );

        let mut panels = Vec::new();
        for index in 0..=MAX_PANELS {
            panels.push(format!(
                r#"{{"panel":{},"rect":{{"min":{{"x":0,"y":0}},"max":{{"x":10,"y":10}}}}}}"#,
                index + 1
            ));
        }
        let too_many_panels = format!(
            r#"{{"schema":1,"root":null,"floating":[{}]}}"#,
            panels.join(",")
        );
        assert_eq!(
            DockLayout::from_json_str(&too_many_panels),
            Err(DockError::TooManyPanels {
                count: MAX_PANELS + 1,
                limit: MAX_PANELS,
            })
        );

        let mut node = r#"{"kind":"leaf","tabs":[999],"active":0}"#.to_string();
        for depth in 0..=MAX_DEPTH {
            node = format!(
                r#"{{"kind":"split","dir":"horizontal","ratio":0.5,"first":{{"kind":"leaf","tabs":[{}],"active":0}},"second":{node}}}"#,
                depth + 1
            );
        }
        let deep = format!(r#"{{"schema":1,"root":{node},"floating":[]}}"#);
        let error = DockLayout::from_json_str(&deep).unwrap_err();
        match error {
            DockError::DepthExceeded { depth, limit } => {
                assert_eq!(limit, MAX_DEPTH);
                assert_eq!(depth, MAX_DEPTH + 1);
            }
            other => panic!("unexpected error {other:?}"),
        }
    }

    #[test]
    fn error_display_and_source_contract() {
        let errors = [
            DockError::UnknownPanel(p(3)),
            DockError::PanelAlreadyOpen(p(3)),
            DockError::NotFloating(p(3)),
            DockError::NotDocked(p(3)),
            DockError::InvalidRect,
            DockError::InvalidRatio(0.0),
            DockError::DepthExceeded {
                depth: 33,
                limit: 32,
            },
            DockError::TooManyPanels {
                count: 257,
                limit: 256,
            },
            DockError::TooManyTabs {
                count: 65,
                limit: 64,
            },
            DockError::InvalidGeometry,
            DockError::NoFocusedPanel,
            DockError::InvalidJson("bad".to_string()),
            DockError::UnsupportedSchema(2),
        ];
        for error in &errors {
            assert!(!error.to_string().is_empty());
            let dynamic: &dyn std::error::Error = error;
            assert!(dynamic.source().is_none());
        }
        let json_error = DockError::Json(json::JsonError::Type);
        assert!(json_error.source().is_some());
        let json_text = json_error.to_string();
        assert!(json_text.contains("неожиданный тип JSON"));
        assert!(json_text
            .chars()
            .any(|ch| ('\u{0410}'..='\u{044f}').contains(&ch) || ch == 'ё' || ch == 'Ё'));
        let parsed = DockLayout::from_json_str("{").unwrap_err();
        assert!(matches!(parsed, DockError::Json(_)));
        assert!(StdError::source(&parsed).is_some());
        assert_eq!(
            DockError::from(json::JsonError::DuplicateKey),
            DockError::Json(json::JsonError::DuplicateKey)
        );
    }

    #[test]
    fn layout_and_json_are_deterministic() {
        let first = sample_layout();
        let second = sample_layout();
        assert_eq!(first.to_json_str().unwrap(), second.to_json_str().unwrap());
        let viewport = rect(0.0, 0.0, 1200.0, 900.0);
        let layout_a = first.layout(viewport).unwrap();
        let layout_b = second.layout(viewport).unwrap();
        assert_eq!(layout_a, layout_b);
        assert_eq!(first.layout(viewport).unwrap(), layout_a);
        assert_interiors_disjoint(&layout_a);
        for placement in &layout_a {
            assert!(viewport.contains_rect(placement.rect));
            assert!(placement.rect.width() >= MIN_LEAF_SIZE);
            assert!(placement.rect.height() >= MIN_LEAF_SIZE);
            assert_eq!(placement.tabs.get(placement.active), Some(&placement.panel));
        }
        assert_eq!(first.validate(), Ok(()));
    }

    #[test]
    fn floating_panel_constructor_validates_rect() {
        let valid = FloatingPanel::new(p(1), rect(0.0, 0.0, 10.0, 10.0)).unwrap();
        assert_eq!(valid.panel, p(1));
        assert_eq!(
            FloatingPanel::new(p(1), rect(0.0, 0.0, 0.0, 10.0)),
            Err(DockError::InvalidRect)
        );
        assert_eq!(SplitDir::Horizontal.to_string(), "horizontal");
        assert_eq!(SplitDir::Vertical.as_str(), "vertical");
    }

    #[test]
    fn splitter_handles_are_deterministic_and_cover_nested_splits() {
        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.split_leaf(p(1), SplitDir::Horizontal, 0.5, p(2))
            .unwrap();
        dock.split_leaf(p(2), SplitDir::Vertical, 0.25, p(3))
            .unwrap();
        let viewport = rect(0.0, 0.0, 1000.0, 800.0);
        let handles = dock.splitter_handles(viewport).unwrap();
        assert_eq!(handles.len(), 2);
        assert_eq!(handles[0].path, Vec::<bool>::new());
        assert_eq!(handles[0].dir, SplitDir::Horizontal);
        assert_eq!(handles[0].ratio, 0.5);
        assert_rect_close(
            handles[0].rect,
            rect(
                500.0 - SPLITTER_THICKNESS * 0.5,
                0.0,
                500.0 + SPLITTER_THICKNESS * 0.5,
                800.0,
            ),
        );
        assert_eq!(handles[1].path, vec![true]);
        assert_eq!(handles[1].dir, SplitDir::Vertical);
        assert_eq!(handles[1].ratio, 0.25);
        assert_rect_close(
            handles[1].rect,
            rect(
                500.0,
                200.0 - SPLITTER_THICKNESS * 0.5,
                1000.0,
                200.0 + SPLITTER_THICKNESS * 0.5,
            ),
        );
        assert_eq!(dock.splitter_handles(viewport).unwrap(), handles);
        assert_eq!(
            dock.layout(viewport).unwrap(),
            dock.layout(viewport).unwrap()
        );
        for handle in &handles {
            assert!(viewport.contains_rect(handle.rect));
        }
        let json_before = dock.to_json_str().unwrap();
        assert_eq!(json_before, dock.to_json_str().unwrap());

        let empty = DockLayout::new();
        assert_eq!(
            empty.splitter_handles(rect(0.0, 0.0, 0.0, 0.0)),
            Ok(Vec::new())
        );
        assert_eq!(
            empty.splitter_handles(Rect {
                min: Vec2::new(0.0, 0.0),
                max: Vec2::new(f32::NAN, 10.0),
            }),
            Err(DockError::InvalidRect)
        );
        assert_eq!(
            dock.splitter_handles(rect(0.0, 0.0, 4.0, 100.0)),
            Err(DockError::InvalidGeometry)
        );
        let mut single = DockLayout::new();
        single.open_panel(p(1)).unwrap();
        assert_eq!(single.splitter_handles(viewport), Ok(Vec::new()));
        assert_eq!(dock.split_rect_for_path(viewport, &[]), Ok(viewport));
        assert_eq!(
            dock.split_rect_for_path(viewport, &[true]),
            Ok(rect(500.0, 0.0, 1000.0, 800.0))
        );
        assert_eq!(
            dock.split_rect_for_path(viewport, &[false]),
            Err(DockError::UnknownSplit(vec![false]))
        );
        assert_eq!(
            empty.split_rect_for_path(viewport, &[]),
            Err(DockError::UnknownSplit(Vec::new()))
        );
    }

    #[test]
    fn set_split_ratio_updates_layout_clamps_and_rejects_without_mutation() {
        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.split_leaf(p(1), SplitDir::Horizontal, 0.5, p(2))
            .unwrap();
        dock.split_leaf(p(2), SplitDir::Vertical, 0.25, p(3))
            .unwrap();
        let viewport = rect(0.0, 0.0, 1000.0, 800.0);

        dock.set_split_ratio(&[], 0.3).unwrap();
        let placements = dock.layout(viewport).unwrap();
        assert_rect_close(placements[0].rect, rect(0.0, 0.0, 300.0, 800.0));
        assert_rect_close(placements[1].rect, rect(300.0, 0.0, 1000.0, 200.0));

        dock.set_split_ratio(&[true], 0.6).unwrap();
        let placements = dock.layout(viewport).unwrap();
        assert_rect_close(placements[1].rect, rect(300.0, 0.0, 1000.0, 480.0));
        assert_rect_close(placements[2].rect, rect(300.0, 480.0, 1000.0, 800.0));
        let handles = dock.splitter_handles(viewport).unwrap();
        assert_rect_close(
            handles[1].rect,
            rect(
                300.0,
                480.0 - SPLITTER_THICKNESS * 0.5,
                1000.0,
                480.0 + SPLITTER_THICKNESS * 0.5,
            ),
        );

        dock.set_split_ratio(&[], -1.0).unwrap();
        assert_rect_close(
            dock.layout(viewport).unwrap()[0].rect,
            rect(0.0, 0.0, 100.0, 800.0),
        );
        dock.set_split_ratio(&[], 5.0).unwrap();
        assert_rect_close(
            dock.layout(viewport).unwrap()[0].rect,
            rect(0.0, 0.0, 900.0, 800.0),
        );

        let before = dock.to_json_str().unwrap();
        assert!(matches!(
            dock.set_split_ratio(&[], f32::NAN),
            Err(DockError::InvalidRatio(value)) if value.is_nan()
        ));
        assert!(matches!(
            dock.set_split_ratio(&[], f32::INFINITY),
            Err(DockError::InvalidRatio(_))
        ));
        assert_eq!(
            dock.set_split_ratio(&[false], 0.5),
            Err(DockError::UnknownSplit(vec![false]))
        );
        assert_eq!(
            dock.set_split_ratio(&[true, true], 0.5),
            Err(DockError::UnknownSplit(vec![true, true]))
        );
        assert_eq!(before, dock.to_json_str().unwrap());
        assert_eq!(dock.validate(), Ok(()));

        let restored = DockLayout::from_json_str(&before).unwrap();
        assert_eq!(
            restored.layout(viewport).unwrap(),
            dock.layout(viewport).unwrap()
        );
        assert_eq!(
            restored.splitter_handles(viewport).unwrap(),
            dock.splitter_handles(viewport).unwrap()
        );

        let mut leaf_only = DockLayout::new();
        leaf_only.open_panel(p(1)).unwrap();
        let leaf_before = leaf_only.to_json_str().unwrap();
        assert_eq!(
            leaf_only.set_split_ratio(&[], 0.5),
            Err(DockError::UnknownSplit(Vec::new()))
        );
        assert_eq!(leaf_before, leaf_only.to_json_str().unwrap());
        let mut empty = DockLayout::new();
        assert_eq!(
            empty.set_split_ratio(&[], 0.5),
            Err(DockError::UnknownSplit(Vec::new()))
        );
    }

    #[test]
    fn leaf_at_hit_tests_leaves_and_excludes_floating() {
        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.split_leaf(p(1), SplitDir::Horizontal, 0.5, p(2))
            .unwrap();
        let viewport = rect(0.0, 0.0, 1000.0, 800.0);
        let left = dock.leaf_at(viewport, Vec2::new(100.0, 100.0)).unwrap();
        assert_eq!(left.as_ref().map(|leaf| leaf.panel), Some(p(1)));
        assert_rect_close(
            left.map(|leaf| leaf.rect).unwrap_or_default(),
            rect(0.0, 0.0, 500.0, 800.0),
        );
        let right = dock.leaf_at(viewport, Vec2::new(600.0, 100.0)).unwrap();
        assert_eq!(right.as_ref().map(|leaf| leaf.panel), Some(p(2)));
        assert_eq!(
            dock.leaf_at(viewport, Vec2::new(500.0, 100.0))
                .unwrap()
                .map(|leaf| leaf.panel),
            Some(p(1))
        );
        assert_eq!(
            dock.leaf_at(viewport, Vec2::new(-1.0, 100.0)).unwrap(),
            None
        );
        assert_eq!(
            dock.leaf_at(viewport, Vec2::new(100.0, 900.0)).unwrap(),
            None
        );

        dock.float_panel(p(2), rect(10.0, 10.0, 210.0, 210.0))
            .unwrap();
        let under_floating = dock.leaf_at(viewport, Vec2::new(50.0, 50.0)).unwrap();
        assert_eq!(
            under_floating.map(|leaf| leaf.panel),
            Some(p(1)),
            "floating panels are excluded from leaf hit-testing"
        );

        let before = dock.to_json_str().unwrap();
        assert_eq!(
            dock.leaf_at(viewport, Vec2::new(f32::NAN, 0.0)),
            Err(DockError::InvalidGeometry)
        );
        assert_eq!(
            dock.leaf_at(
                Rect {
                    min: Vec2::new(0.0, 0.0),
                    max: Vec2::new(f32::INFINITY, 10.0),
                },
                Vec2::ZERO,
            ),
            Err(DockError::InvalidRect)
        );
        assert_eq!(
            dock.leaf_at(rect(0.0, 0.0, 4.0, 4.0), Vec2::ZERO),
            Err(DockError::InvalidGeometry)
        );
        assert_eq!(before, dock.to_json_str().unwrap());

        let empty = DockLayout::new();
        assert_eq!(
            empty.leaf_at(rect(0.0, 0.0, 0.0, 0.0), Vec2::ZERO),
            Ok(None)
        );
    }

    #[test]
    fn set_floating_rect_moves_floating_panel_and_validates() {
        let mut dock = DockLayout::new();
        dock.open_panel(p(1)).unwrap();
        dock.float_panel(p(1), rect(10.0, 20.0, 110.0, 120.0))
            .unwrap();
        let moved = rect(40.0, 60.0, 200.0, 180.0);
        assert_eq!(dock.set_floating_rect(p(1), moved), Ok(()));
        assert_eq!(dock.floating()[0].rect, moved);
        assert_eq!(dock.active_panel(), Some(p(1)));
        let text = dock.to_json_str().unwrap();
        let restored = DockLayout::from_json_str(&text).unwrap();
        assert_eq!(restored.floating(), dock.floating());

        let before = dock.to_json_str().unwrap();
        let bad_rects = [
            Rect {
                min: Vec2::new(0.0, 0.0),
                max: Vec2::new(0.0, 10.0),
            },
            Rect {
                min: Vec2::new(10.0, 10.0),
                max: Vec2::new(0.0, 20.0),
            },
            Rect {
                min: Vec2::new(f32::NAN, 0.0),
                max: Vec2::new(10.0, 10.0),
            },
            Rect {
                min: Vec2::new(0.0, 0.0),
                max: Vec2::new(10.0, f32::INFINITY),
            },
        ];
        for bad in bad_rects {
            assert_eq!(
                dock.set_floating_rect(p(1), bad),
                Err(DockError::InvalidRect)
            );
            assert_eq!(before, dock.to_json_str().unwrap());
        }
        assert_eq!(
            dock.set_floating_rect(p(9), moved),
            Err(DockError::UnknownPanel(p(9)))
        );
        assert_eq!(before, dock.to_json_str().unwrap());
        dock.open_panel(p(2)).unwrap();
        let with_docked = dock.to_json_str().unwrap();
        assert_eq!(
            dock.set_floating_rect(p(2), moved),
            Err(DockError::NotFloating(p(2)))
        );
        assert_eq!(with_docked, dock.to_json_str().unwrap());
    }

    #[test]
    fn unknown_split_error_contract() {
        let error = DockError::UnknownSplit(vec![false, true]);
        assert!(error.to_string().contains("[false, true]"));
        let dynamic: &dyn StdError = &error;
        assert!(dynamic.source().is_none());
    }

    fn sample_workspace_layout() -> DockLayout {
        let mut dock = DockLayout::new();
        let outliner = PanelId::named("workspace.outliner");
        let viewport = PanelId::named("workspace.viewport");
        let inspector = PanelId::named("workspace.inspector");
        let console = PanelId::named("workspace.console");
        let floating = PanelId::named("workspace.floating");
        dock.open_panel(outliner).unwrap();
        dock.split_leaf(outliner, SplitDir::Horizontal, 0.18, viewport)
            .unwrap();
        dock.split_leaf(viewport, SplitDir::Horizontal, 0.70, inspector)
            .unwrap();
        dock.focus_panel(inspector).unwrap();
        dock.open_panel(console).unwrap();
        dock.open_panel(floating).unwrap();
        dock.float_panel(floating, rect(900.0, 40.0, 1200.0, 320.0))
            .unwrap();
        dock.focus_panel(outliner).unwrap();
        dock
    }

    #[test]
    fn ogon_round_trip_preserves_tree_tabs_active_ratio_and_floating() {
        let dock = sample_workspace_layout();
        let value = dock.to_ogon_value().unwrap();
        let restored = DockLayout::from_ogon_value(&value).unwrap();
        assert_eq!(restored, dock);
        let text = dock.to_ogon_string().unwrap();
        let reparsed = DockLayout::from_ogon_str(&text).unwrap();
        assert_eq!(reparsed, dock);
        let vp = rect(0.0, 0.0, 1280.0, 720.0);
        let reparsed_layout = reparsed.layout(vp).unwrap();
        let original_layout = dock.layout(vp).unwrap();
        assert_eq!(reparsed_layout.len(), original_layout.len());
        for (left, right) in reparsed_layout.iter().zip(original_layout.iter()) {
            assert_eq!(left.panel, right.panel);
            assert_eq!(left.tabs, right.tabs);
            assert_eq!(left.active, right.active);
            assert_rect_close(left.rect, right.rect);
        }
    }

    #[test]
    fn ogon_round_trip_empty_and_default_layouts() {
        let empty = DockLayout::new();
        let text = empty.to_ogon_string().unwrap();
        let restored = DockLayout::from_ogon_str(&text).unwrap();
        assert!(restored.is_empty());
        assert_eq!(restored, empty);

        let mut default_like = DockLayout::new();
        default_like
            .open_panel(PanelId::named("content.browser"))
            .unwrap();
        let text = default_like.to_ogon_string().unwrap();
        let restored = DockLayout::from_ogon_str(&text).unwrap();
        assert_eq!(restored, default_like);
        assert_eq!(restored.focused(), Some(PanelId::named("content.browser")));
    }

    #[test]
    fn ogon_codec_is_canonical_and_deterministic() {
        let dock = sample_workspace_layout();
        let a = dock.to_ogon_string().unwrap();
        let b = dock.to_ogon_string().unwrap();
        assert_eq!(a, b);
        let reparsed = DockLayout::from_ogon_str(&a).unwrap();
        let c = reparsed.to_ogon_string().unwrap();
        assert_eq!(a, c);
        assert!(a.contains("schema=1"));
        assert!(
            a.contains("kind=\"leaf\"") || a.contains("kind=leaf") || a.contains("kind=\"leaf\"")
        );
        assert!(a.contains("floating=["));
    }

    #[test]
    fn ogon_codec_rejects_json_document_and_invalid_input() {
        let json = r#"{"schema":1,"root":null,"floating":[]}"#;
        let error = DockLayout::from_ogon_str(json).unwrap_err();
        assert!(matches!(
            error,
            DockError::Ogon(_) | DockError::InvalidOgon(_)
        ));

        let error = DockLayout::from_ogon_str("").unwrap_err();
        assert!(matches!(error, DockError::InvalidOgon(_)));

        let bad = "{schema=1 root=null floating=[] extra=1}";
        let error = DockLayout::from_ogon_str(bad).unwrap_err();
        assert!(matches!(error, DockError::InvalidOgon(_)));
        assert!(error.to_string().contains("unknown field"));
    }

    #[test]
    fn ogon_codec_rejects_unsupported_version_broken_and_limits() {
        use std::fmt::Write as _;

        let wrong_schema = "{schema=2 root=null floating=[]}";
        assert!(matches!(
            DockLayout::from_ogon_str(wrong_schema),
            Err(DockError::UnsupportedSchema(2))
        ));

        let bad_kind = "{schema=1 root={kind=\"wat\" tabs=[1] active=0} floating=[]}";
        let error = DockLayout::from_ogon_str(bad_kind).unwrap_err();
        assert!(matches!(
            error,
            DockError::InvalidOgon(_) | DockError::Ogon(_)
        ));

        let bad_ratio = "{schema=1 root={kind=\"split\" dir=\"horizontal\" ratio=0.0 first={kind=\"leaf\" tabs=[1] active=0} second={kind=\"leaf\" tabs=[2] active=0}} floating=[]}";
        let error = DockLayout::from_ogon_str(bad_ratio).unwrap_err();
        assert!(matches!(
            error,
            DockError::InvalidRatio(_) | DockError::Ogon(_) | DockError::InvalidOgon(_)
        ));

        let duplicate = "{schema=1 root={kind=\"leaf\" tabs=[1 1] active=0} floating=[]}";
        let error = DockLayout::from_ogon_str(duplicate).unwrap_err();
        assert!(matches!(
            error,
            DockError::InvalidOgon(_) | DockError::Ogon(_)
        ));

        let mut many_tabs = String::from("{schema=1 root={kind=\"leaf\" tabs=[");
        for index in 0..=MAX_TABS_PER_LEAF {
            if index > 0 {
                many_tabs.push(' ');
            }
            many_tabs.push_str(&index.to_string());
        }
        many_tabs.push_str("] active=0} floating=[]}");
        assert!(matches!(
            DockLayout::from_ogon_str(&many_tabs),
            Err(DockError::TooManyTabs { .. } | DockError::Ogon(_) | DockError::InvalidOgon(_))
        ));

        let mut many_panels =
            String::from("{schema=1 root={kind=\"leaf\" tabs=[1] active=0} floating=[");
        for index in 0..MAX_PANELS {
            if index > 0 {
                many_panels.push(' ');
            }
            let panel = index + 2;
            let _ = write!(
                many_panels,
                "{{panel={panel} rect={{min={{x=0.0 y=0.0}} max={{x=10.0 y=10.0}}}}}}"
            );
        }
        many_panels.push_str("]}");
        assert!(matches!(
            DockLayout::from_ogon_str(&many_panels),
            Err(DockError::TooManyPanels { .. } | DockError::Ogon(_) | DockError::InvalidOgon(_))
        ));
    }

    #[test]
    fn ogon_codec_rejects_non_finite_numbers() {
        let mut object = BTreeMap::new();
        object.insert("schema".to_string(), OgonValue::Int(1));
        let mut bad_leaf = BTreeMap::new();
        bad_leaf.insert("kind".to_string(), OgonValue::String("leaf".to_string()));
        bad_leaf.insert(
            "tabs".to_string(),
            OgonValue::Array(vec![OgonValue::Int(1)]),
        );
        bad_leaf.insert("active".to_string(), OgonValue::Int(0));
        let mut split = BTreeMap::new();
        split.insert("kind".to_string(), OgonValue::String("split".to_string()));
        split.insert(
            "dir".to_string(),
            OgonValue::String("horizontal".to_string()),
        );
        split.insert("ratio".to_string(), OgonValue::Float(f64::NAN));
        split.insert("first".to_string(), OgonValue::Object(bad_leaf.clone()));
        split.insert("second".to_string(), OgonValue::Object(bad_leaf));
        object.insert("root".to_string(), OgonValue::Object(split));
        object.insert("floating".to_string(), OgonValue::Array(Vec::new()));
        let err = DockLayout::from_ogon_value(&OgonValue::Object(object)).unwrap_err();
        assert!(matches!(err, DockError::InvalidRatio(_)));
    }
}
