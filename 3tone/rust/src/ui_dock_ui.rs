//! Headless dock UI: draw-list construction and pointer interactions for a
//! [`DockLayout`].
//!
//! This module owns a [`DockLayout`] plus transient drag state and turns them into a
//! validated [`UiDrawList`] for a frontend. It never touches GL or a windowing system.
//! All public interaction coordinates and layout rectangles are **logical pixels**;
//! [`DockUiState::build_draw_list`] converts them to physical pixels with
//! `pixels_per_point` (`ppp`) at the draw-list boundary. Text is not rasterized: tab
//! rectangles, close-button rectangles, splitter handles, and floating rectangles are
//! exposed through [`DockUiState::tab_rects`], [`DockUiState::splitter_rects`], and
//! [`DockUiState::floating_rects`] for a text/label frontend.
//!
//! # Interaction contract
//! - Hit-test priority is topmost first: floating panels (last in the floating list
//!   first; title bar starts a move drag, body focuses), then splitter handles, then
//!   tab close buttons, then tabs, then docked leaf bodies.
//! - A tab press activates and focuses the tab and starts a tab drag. Releasing over a
//!   different docked leaf moves the tab into that leaf; releasing outside the docked
//!   viewport floats the panel in a default-sized window anchored at the pointer with
//!   the original grab offset; releasing over the same leaf or a floating panel cancels
//!   the move. A movement threshold of [`DRAG_THRESHOLD`] logical pixels distinguishes
//!   a click from a drag.
//! - A splitter press starts a resize drag. Moves compute a new ratio from the pointer
//!   position relative to the split's parent rectangle, clamping into
//!   [`crate::ui_dock::MIN_RATIO`]`..=`[`crate::ui_dock::MAX_RATIO`]. The ratio is
//!   updated live; [`DockUiState::cancel_drag`] restores the ratio from drag start.
//! - A floating title-bar press starts a move drag. Moves translate the floating
//!   rectangle and clamp it so the title bar stays inside the viewport (a window wider
//!   than the viewport aligns to the viewport's left edge). Releasing over a docked leaf
//!   docks the floating panel into that leaf; releasing elsewhere keeps the moved
//!   rectangle. [`DockUiState::cancel_drag`] restores the original rectangle.
//! - Every interaction validates finiteness and layout/viewport geometry before
//!   mutating. Errors are typed [`DockUiError`] values and leave the layout and drag
//!   state unchanged.
//! - `pointer_down` fails with [`DockUiError::DragInProgress`] while another drag is
//!   active; call [`DockUiState::cancel_drag`] or release the active pointer first.
//!
//! # Draw-list contract
//! - Every primitive is a [`UiShader::Rect`] quad with atlas id `0` and coordinates in
//!   physical pixels (`logical * ppp`). The root scissor clips to the viewport, each
//!   docked leaf is clipped to its leaf rectangle, and each floating window is clipped
//!   to its own rectangle.
//! - Submission order is: docked leaves in traversal order (leaf background, tab bar,
//!   tabs, active-tab accent, close buttons), splitter bands, floating windows
//!   (background, title bar, border), drag preview outline, then the drop-target
//!   highlight on top. Deterministic for identical state and inputs.

use std::fmt;

use crate::ui_core::{ClipRect, Color, Rect, UiDrawList, UiError, UiShader, Vec2};
use crate::ui_dock::{
    DockError, DockLayout, DockPlacement, DockSplitter, PanelId, SplitDir, MAX_RATIO, MIN_RATIO,
};

// ---------------------------------------------------------------------------
// Defaults and limits
// ---------------------------------------------------------------------------

/// Default tab-bar and floating title-bar height in logical pixels.
pub const DEFAULT_TAB_BAR_HEIGHT: f32 = 28.0;
/// Default tab width in logical pixels.
pub const DEFAULT_TAB_WIDTH: f32 = 120.0;
/// Default close-button square size in logical pixels.
pub const DEFAULT_CLOSE_BUTTON: f32 = 18.0;
/// Default floating panel width created by dragging a tab outside the docks.
pub const DEFAULT_FLOATING_WIDTH: f32 = 320.0;
/// Default floating panel height created by dragging a tab outside the docks.
pub const DEFAULT_FLOATING_HEIGHT: f32 = 240.0;
/// Pointer movement in logical pixels required before a tab/floating drag acts as a drag.
pub const DRAG_THRESHOLD: f32 = 4.0;
/// Floating window border thickness in logical pixels.
pub const FLOATING_BORDER_THICKNESS: f32 = 1.0;
/// Drop-target outline thickness in logical pixels.
pub const DROP_TARGET_THICKNESS: f32 = 2.0;
/// Height of the active-tab accent line in logical pixels.
pub const ACTIVE_TAB_ACCENT_HEIGHT: f32 = 2.0;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Typed errors produced by dock UI configuration, interaction, and drawing.
#[derive(Clone, Debug, PartialEq)]
pub enum DockUiError {
    /// Underlying dock layout error.
    Dock(DockError),
    /// Underlying UI core error.
    Ui(UiError),
    /// A UI configuration dimension is non-finite or not greater than zero.
    InvalidConfig {
        /// Name of the invalid configuration field.
        field: &'static str,
        /// Rejected value.
        value: f32,
    },
    /// A pointer coordinate was NaN or infinite.
    InvalidPoint,
    /// A pointer press arrived while a drag was already active.
    DragInProgress,
}

impl fmt::Display for DockUiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dock(error) => write!(f, "dock UI layout error: {error}"),
            Self::Ui(error) => write!(f, "dock UI draw error: {error}"),
            Self::InvalidConfig { field, value } => write!(
                f,
                "invalid dock UI configuration '{field}' = {value}: expected finite positive value"
            ),
            Self::InvalidPoint => f.write_str("invalid dock pointer coordinate: expected finite"),
            Self::DragInProgress => f.write_str("dock UI drag already in progress"),
        }
    }
}

impl std::error::Error for DockUiError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Dock(error) => Some(error),
            Self::Ui(error) => Some(error),
            Self::InvalidConfig { .. } | Self::InvalidPoint | Self::DragInProgress => None,
        }
    }
}

impl From<DockError> for DockUiError {
    fn from(error: DockError) -> Self {
        Self::Dock(error)
    }
}

impl From<UiError> for DockUiError {
    fn from(error: UiError) -> Self {
        Self::Ui(error)
    }
}

// ---------------------------------------------------------------------------
// Configuration and style
// ---------------------------------------------------------------------------

/// Sizing configuration for [`DockUiState`], in logical pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DockUiConfig {
    /// Height of every leaf tab strip and floating title bar.
    pub tab_bar_height: f32,
    /// Width of one tab before clipping to the leaf width.
    pub tab_width: f32,
    /// Nominal square close-button size.
    pub close_button: f32,
}

impl Default for DockUiConfig {
    fn default() -> Self {
        Self {
            tab_bar_height: DEFAULT_TAB_BAR_HEIGHT,
            tab_width: DEFAULT_TAB_WIDTH,
            close_button: DEFAULT_CLOSE_BUTTON,
        }
    }
}

impl DockUiConfig {
    /// Validate that every dimension is finite and greater than zero.
    pub fn validate(&self) -> Result<(), DockUiError> {
        let fields = [
            ("tab_bar_height", self.tab_bar_height),
            ("tab_width", self.tab_width),
            ("close_button", self.close_button),
        ];
        for (field, value) in fields {
            if !value.is_finite() || value <= 0.0 {
                return Err(DockUiError::InvalidConfig { field, value });
            }
        }
        Ok(())
    }
}

/// Colors used to build the dock draw list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DockStyle {
    /// Fill of a docked leaf content area.
    pub leaf_background: Color,
    /// Fill of a leaf tab strip behind the tabs.
    pub tab_bar_background: Color,
    /// Fill of an inactive tab.
    pub tab_background: Color,
    /// Fill of the active tab in each leaf.
    pub active_tab_background: Color,
    /// Accent line along the top of the active tab.
    pub active_tab_accent: Color,
    /// Fill of a close-button square.
    pub close_button: Color,
    /// Fill of a splitter handle band.
    pub splitter: Color,
    /// Fill of a splitter handle band while it is being resized.
    pub splitter_active: Color,
    /// Fill of a floating window body.
    pub floating_background: Color,
    /// Color of a floating window border.
    pub floating_border: Color,
    /// Fill of a floating window title bar.
    pub floating_title_background: Color,
    /// Translucent fill drawn over a drop-target leaf.
    pub drop_target_fill: Color,
    /// Outline drawn around a drop-target leaf.
    pub drop_target_outline: Color,
    /// Outline of a floating-window drag preview outside the dock viewport.
    pub drag_preview: Color,
}

impl Default for DockStyle {
    fn default() -> Self {
        Self {
            leaf_background: Color::new(36, 38, 44, 255),
            tab_bar_background: Color::new(24, 26, 31, 255),
            tab_background: Color::new(44, 47, 55, 255),
            active_tab_background: Color::new(64, 70, 84, 255),
            active_tab_accent: Color::new(90, 150, 240, 255),
            close_button: Color::new(180, 70, 70, 255),
            splitter: Color::new(20, 21, 25, 255),
            splitter_active: Color::new(90, 150, 240, 255),
            floating_background: Color::new(46, 49, 58, 255),
            floating_border: Color::new(110, 116, 130, 255),
            floating_title_background: Color::new(30, 32, 38, 255),
            drop_target_fill: Color::new(90, 150, 240, 80),
            drop_target_outline: Color::new(90, 150, 240, 255),
            drag_preview: Color::new(140, 150, 170, 255),
        }
    }
}

// ---------------------------------------------------------------------------
// Events, previews, and exposed geometry
// ---------------------------------------------------------------------------

/// Result of a pointer interaction with [`DockUiState`].
#[derive(Clone, Debug, PartialEq)]
pub enum DockUiEvent {
    /// The pointer action changed nothing.
    None,
    /// A splitter resize drag started.
    SplitterDragStarted {
        /// Tree path of the split.
        path: Vec<bool>,
        /// Split axis.
        dir: SplitDir,
    },
    /// A resize drag updated the split ratio to the clamped value.
    RatioChanged {
        /// Tree path of the split.
        path: Vec<bool>,
        /// New clamped ratio.
        ratio: f32,
    },
    /// A tab was activated and focused, and a tab drag started.
    Activated {
        /// Activated panel.
        panel: PanelId,
    },
    /// A tab's close button was pressed and the panel was closed.
    Closed {
        /// Closed panel.
        panel: PanelId,
    },
    /// A tab drag was released over another leaf and moved the tab.
    MovedTab {
        /// Moved panel.
        panel: PanelId,
        /// Panel active in the target leaf.
        target_panel: PanelId,
    },
    /// A docked tab drag was released outside the dock viewport and floated it.
    Floated {
        /// Floated panel.
        panel: PanelId,
        /// New floating logical-pixel rectangle.
        rect: Rect,
    },
    /// A floating title-bar press started a move drag.
    FloatingDragStarted {
        /// Dragged floating panel.
        panel: PanelId,
    },
    /// A floating drag updated the floating rectangle.
    MovedFloating {
        /// Moved floating panel.
        panel: PanelId,
        /// New logical-pixel rectangle.
        rect: Rect,
    },
    /// A floating drag was released over a docked leaf and docked the panel.
    Docked {
        /// Docked panel.
        panel: PanelId,
        /// Panel active in the target leaf.
        target_panel: PanelId,
    },
    /// A floating panel body or docked leaf body was clicked and focused.
    Focused {
        /// Focused panel.
        panel: PanelId,
    },
}

/// Snapshot of the active drag used to draw previews.
#[derive(Clone, Debug, PartialEq)]
pub enum DockDragPreview {
    /// A splitter is being resized; `rect` is its current handle band.
    Splitter {
        /// Split tree path.
        path: Vec<bool>,
        /// Split axis.
        dir: SplitDir,
        /// Current logical-pixel splitter handle rectangle.
        rect: Rect,
    },
    /// A tab is being dragged.
    Tab {
        /// Dragged panel.
        panel: PanelId,
        /// Current pointer position in logical pixels.
        pointer: Vec2,
        /// Leaf rectangle that would receive the tab on release, if any.
        drop_target: Option<Rect>,
        /// Floating rectangle that would be created by releasing outside the viewport.
        floating_preview: Option<Rect>,
    },
    /// A floating window is being dragged.
    Floating {
        /// Dragged floating panel.
        panel: PanelId,
        /// Current pointer position in logical pixels.
        pointer: Vec2,
        /// Current logical-pixel floating rectangle.
        rect: Rect,
        /// Leaf rectangle that would receive the floating panel on release, if any.
        drop_target: Option<Rect>,
    },
}

impl DockDragPreview {
    /// The logical-pixel leaf rectangle highlighted as a drop target, if any.
    #[must_use]
    pub fn drop_target(&self) -> Option<Rect> {
        match self {
            Self::Tab { drop_target, .. } | Self::Floating { drop_target, .. } => *drop_target,
            Self::Splitter { .. } => None,
        }
    }
}

/// Geometry of one visible docked tab, in logical pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct DockTabRect {
    /// Panel displayed by the tab.
    pub panel: PanelId,
    /// Tab rectangle clipped to the leaf width.
    pub rect: Rect,
    /// Close-button rectangle contained in `rect`.
    pub close_rect: Rect,
    /// Whether the tab is active in its leaf.
    pub active: bool,
    /// Rectangle of the owning leaf.
    pub leaf_rect: Rect,
    /// Active panel of the owning leaf.
    pub leaf_panel: PanelId,
}

/// Geometry of one floating window, in logical pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DockFloatingRect {
    /// Floating panel id.
    pub panel: PanelId,
    /// Full floating window rectangle.
    pub rect: Rect,
    /// Title-bar rectangle at the top of `rect`.
    pub title_rect: Rect,
}

/// Alias for the stateful dock view.
pub type DockView = DockUiState;

// ---------------------------------------------------------------------------
// Private drag state
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum DragState {
    Splitter {
        path: Vec<bool>,
        dir: SplitDir,
        offset: f32,
        start_ratio: f32,
        viewport: Rect,
    },
    Tab {
        panel: PanelId,
        origin: Vec2,
        grab_offset: Vec2,
        pointer: Vec2,
        viewport: Rect,
        moved: bool,
    },
    Floating {
        panel: PanelId,
        origin: Vec2,
        grab_offset: Vec2,
        start_rect: Rect,
        pointer: Vec2,
        viewport: Rect,
        moved: bool,
    },
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// Owned dock layout, configuration, style, and active pointer drag.
#[derive(Clone, Debug, PartialEq)]
pub struct DockUiState {
    layout: DockLayout,
    config: DockUiConfig,
    style: DockStyle,
    drag: Option<DragState>,
}

impl DockUiState {
    /// Create a dock UI state with default configuration and style.
    ///
    /// The default configuration is always valid; use [`DockUiState::with_config`] to
    /// supply and validate custom dimensions.
    #[must_use]
    pub fn new(layout: DockLayout) -> Self {
        Self {
            layout,
            config: DockUiConfig::default(),
            style: DockStyle::default(),
            drag: None,
        }
    }

    /// Create a dock UI state with validated configuration and style.
    pub fn with_config(layout: DockLayout, config: DockUiConfig) -> Result<Self, DockUiError> {
        Self::with_config_and_style(layout, config, DockStyle::default())
    }

    /// Create a dock UI state with validated configuration and a custom style.
    pub fn with_config_and_style(
        layout: DockLayout,
        config: DockUiConfig,
        style: DockStyle,
    ) -> Result<Self, DockUiError> {
        config.validate()?;
        layout.validate()?;
        Ok(Self {
            layout,
            config,
            style,
            drag: None,
        })
    }

    /// Current validated configuration.
    #[must_use]
    pub fn config(&self) -> DockUiConfig {
        self.config
    }

    /// Current style.
    #[must_use]
    pub fn style(&self) -> &DockStyle {
        &self.style
    }

    /// Replace the draw-list style.
    pub fn set_style(&mut self, style: DockStyle) {
        self.style = style;
    }

    /// Borrow the underlying layout.
    #[must_use]
    pub fn layout(&self) -> &DockLayout {
        &self.layout
    }

    /// Mutably borrow the underlying layout for external commands such as opening,
    /// closing, or focusing a panel from a menu.
    ///
    /// The caller must keep the layout valid (use the checked [`DockLayout`] mutators)
    /// and should not mutate it while `is_dragging()` is true; call [`Self::cancel_drag`]
    /// first. Mutations that invalidate the active drag geometry are rejected by the
    /// next pointer update with a typed [`DockUiError`].
    pub fn layout_mut(&mut self) -> &mut DockLayout {
        &mut self.layout
    }

    /// Consume the state and return the underlying layout, dropping any active drag.
    #[must_use]
    pub fn into_layout(self) -> DockLayout {
        self.layout
    }

    /// Whether a pointer drag is in progress.
    #[must_use]
    pub fn is_dragging(&self) -> bool {
        self.drag.is_some()
    }

    /// Current drag preview, if a drag is in progress.
    ///
    /// Returns `None` if no drag is active or, for a splitter drag, if the underlying
    /// layout geometry can no longer be computed.
    #[must_use]
    pub fn drag_preview(&self) -> Option<DockDragPreview> {
        let drag = self.drag.as_ref()?;
        match drag {
            DragState::Splitter {
                path,
                dir,
                viewport,
                ..
            } => {
                let handles = self.layout.splitter_handles(*viewport).ok()?;
                let handle = handles.into_iter().find(|handle| handle.path == *path)?;
                Some(DockDragPreview::Splitter {
                    path: handle.path,
                    dir: *dir,
                    rect: handle.rect,
                })
            }
            DragState::Tab {
                panel,
                grab_offset,
                pointer,
                viewport,
                moved,
                ..
            } => {
                let drop_target = if *moved {
                    self.drop_target_rect(*viewport, *pointer, Some(*panel))
                } else {
                    None
                };
                let floating_preview = if *moved && !viewport.contains(*pointer) {
                    floating_rect_for_drop(*pointer, *grab_offset).ok()
                } else {
                    None
                };
                Some(DockDragPreview::Tab {
                    panel: *panel,
                    pointer: *pointer,
                    drop_target,
                    floating_preview,
                })
            }
            DragState::Floating {
                panel,
                pointer,
                viewport,
                moved,
                ..
            } => {
                let rect = self
                    .layout
                    .floating()
                    .iter()
                    .find(|entry| entry.panel == *panel)
                    .map(|entry| entry.rect)?;
                let drop_target = if *moved {
                    self.drop_target_rect(*viewport, *pointer, Some(*panel))
                } else {
                    None
                };
                Some(DockDragPreview::Floating {
                    panel: *panel,
                    pointer: *pointer,
                    rect,
                    drop_target,
                })
            }
        }
    }

    /// Visible tab and close-button rectangles in logical pixels.
    ///
    /// Tabs are listed in leaf traversal order, then tab insertion order. Tabs that
    /// would lie completely beyond the leaf's right edge are omitted; a partially
    /// visible tab is clipped to the leaf width.
    pub fn tab_rects(&self, viewport: Rect) -> Result<Vec<DockTabRect>, DockUiError> {
        self.layout.validate()?;
        let placements = self.layout.layout(viewport)?;
        Ok(self.tabs_for_placements(&placements))
    }

    /// Splitter handle rectangles in logical pixels.
    pub fn splitter_rects(&self, viewport: Rect) -> Result<Vec<DockSplitter>, DockUiError> {
        self.layout.validate()?;
        Ok(self.layout.splitter_handles(viewport)?)
    }

    /// Floating window rectangles and title bars in list order.
    #[must_use]
    pub fn floating_rects(&self) -> Vec<DockFloatingRect> {
        self.layout
            .floating()
            .iter()
            .map(|entry| DockFloatingRect {
                panel: entry.panel,
                rect: entry.rect,
                title_rect: floating_title_rect(entry.rect, &self.config),
            })
            .collect()
    }

    fn tabs_for_placements(&self, placements: &[DockPlacement]) -> Vec<DockTabRect> {
        let mut tabs = Vec::new();
        for placement in placements {
            tabs.extend(leaf_tab_rects(placement, &self.config));
        }
        tabs
    }

    fn drop_target_rect(
        &self,
        viewport: Rect,
        point: Vec2,
        exclude_panel: Option<PanelId>,
    ) -> Option<Rect> {
        if !viewport.contains(point) {
            return None;
        }
        let over_floating = self
            .layout
            .floating()
            .iter()
            .any(|entry| Some(entry.panel) != exclude_panel && entry.rect.contains(point));
        if over_floating {
            return None;
        }
        let leaf = self.layout.leaf_at(viewport, point).ok().flatten()?;
        if let Some(panel) = exclude_panel {
            if leaf.tabs.contains(&panel) {
                return None;
            }
        }
        Some(leaf.rect)
    }

    // -----------------------------------------------------------------------
    // Draw list
    // -----------------------------------------------------------------------

    /// Build a deterministic, validated draw list for `viewport` at `ppp`.
    ///
    /// `viewport` is in logical pixels and `ppp` must be finite and greater than zero.
    /// Every primitive uses [`UiShader::Rect`] and atlas id `0`; text labels are left
    /// to the frontend (see [`DockUiState::tab_rects`]).
    pub fn build_draw_list(&self, viewport: Rect, ppp: f32) -> Result<UiDrawList, DockUiError> {
        self.config.validate()?;
        self.layout.validate()?;
        if !ppp.is_finite() || ppp <= 0.0 {
            return Err(UiError::InvalidRange {
                context: "pixels_per_point",
                value: ppp,
            }
            .into());
        }
        let placements = self.layout.layout(viewport)?;
        let handles = self.layout.splitter_handles(viewport)?;
        let preview = self.drag_preview();
        let mut list = UiDrawList::new();
        let root_clip = ClipRect::from_logical(viewport, ppp)?;
        list.with_clip(root_clip, |list| -> Result<(), UiError> {
            for placement in &placements {
                let clip = ClipRect::from_logical(placement.rect, ppp)?;
                let tabs = leaf_tab_rects(placement, &self.config);
                list.with_clip(clip, |list| -> Result<(), UiError> {
                    draw_leaf(list, placement, &tabs, &self.config, &self.style, ppp)
                })?;
            }
            for handle in &handles {
                let active = matches!(
                    &preview,
                    Some(DockDragPreview::Splitter { path, .. }) if path == &handle.path
                );
                let color = if active {
                    self.style.splitter_active
                } else {
                    self.style.splitter
                };
                push_rect(list, handle.rect, ppp, color)?;
            }
            for entry in self.layout.floating() {
                let clip = ClipRect::from_logical(entry.rect, ppp)?;
                list.with_clip(clip, |list| -> Result<(), UiError> {
                    draw_floating(list, entry.rect, &self.config, &self.style, ppp)
                })?;
            }
            if let Some(preview) = &preview {
                if let DockDragPreview::Tab {
                    floating_preview: Some(rect),
                    ..
                } = preview
                {
                    push_outline(
                        list,
                        *rect,
                        DROP_TARGET_THICKNESS,
                        ppp,
                        self.style.drag_preview,
                    )?;
                }
                if let Some(target) = preview.drop_target() {
                    push_rect(list, target, ppp, self.style.drop_target_fill)?;
                    push_outline(
                        list,
                        target,
                        DROP_TARGET_THICKNESS,
                        ppp,
                        self.style.drop_target_outline,
                    )?;
                }
            }
            Ok(())
        })?;
        Ok(list)
    }

    // -----------------------------------------------------------------------
    // Pointer interactions
    // -----------------------------------------------------------------------

    /// Handle a primary pointer press at logical-pixel `point`.
    ///
    /// See the module documentation for hit-test priority and drag policies. Returns
    /// [`DockUiError::DragInProgress`] if another drag is active.
    pub fn pointer_down(
        &mut self,
        viewport: Rect,
        point: Vec2,
    ) -> Result<DockUiEvent, DockUiError> {
        validate_point(point)?;
        if self.drag.is_some() {
            return Err(DockUiError::DragInProgress);
        }
        self.layout.validate()?;
        let placements = self.layout.layout(viewport)?;
        let handles = self.layout.splitter_handles(viewport)?;

        let floating_len = self.layout.floating().len();
        for index in (0..floating_len).rev() {
            let Some(entry) = self.layout.floating().get(index).copied() else {
                continue;
            };
            let title = floating_title_rect(entry.rect, &self.config);
            if title.contains(point) {
                self.layout.focus_panel(entry.panel)?;
                self.drag = Some(DragState::Floating {
                    panel: entry.panel,
                    origin: point,
                    grab_offset: point - entry.rect.min,
                    start_rect: entry.rect,
                    pointer: point,
                    viewport,
                    moved: false,
                });
                return Ok(DockUiEvent::FloatingDragStarted { panel: entry.panel });
            }
            if entry.rect.contains(point) {
                self.layout.focus_panel(entry.panel)?;
                return Ok(DockUiEvent::Focused { panel: entry.panel });
            }
        }

        for handle in &handles {
            if handle.rect.contains(point) {
                let boundary = splitter_boundary(handle);
                let offset = match handle.dir {
                    SplitDir::Horizontal => point.x - boundary,
                    SplitDir::Vertical => point.y - boundary,
                };
                self.drag = Some(DragState::Splitter {
                    path: handle.path.clone(),
                    dir: handle.dir,
                    offset,
                    start_ratio: handle.ratio,
                    viewport,
                });
                return Ok(DockUiEvent::SplitterDragStarted {
                    path: handle.path.clone(),
                    dir: handle.dir,
                });
            }
        }

        let tabs = self.tabs_for_placements(&placements);
        for tab in &tabs {
            if tab.close_rect.contains(point) {
                self.layout.close_panel(tab.panel)?;
                return Ok(DockUiEvent::Closed { panel: tab.panel });
            }
            if tab.rect.contains(point) {
                self.layout.activate_tab(tab.panel)?;
                self.drag = Some(DragState::Tab {
                    panel: tab.panel,
                    origin: point,
                    grab_offset: point - tab.rect.min,
                    pointer: point,
                    viewport,
                    moved: false,
                });
                return Ok(DockUiEvent::Activated { panel: tab.panel });
            }
        }

        for placement in &placements {
            if placement.rect.contains(point) {
                self.layout.focus_panel(placement.panel)?;
                return Ok(DockUiEvent::Focused {
                    panel: placement.panel,
                });
            }
        }
        Ok(DockUiEvent::None)
    }

    /// Handle a pointer move at logical-pixel `point`, updating any active drag.
    pub fn pointer_move(
        &mut self,
        viewport: Rect,
        point: Vec2,
    ) -> Result<DockUiEvent, DockUiError> {
        validate_point(point)?;
        self.layout.validate()?;
        let _ = self.layout.layout(viewport)?;
        let Some(drag) = self.drag.take() else {
            return Ok(DockUiEvent::None);
        };
        let outcome = self.apply_pointer_move(&drag, viewport, point);
        match outcome {
            Ok(event) => {
                self.drag = Some(update_drag_state(drag, viewport, point));
                Ok(event)
            }
            Err(error) => {
                self.drag = Some(drag);
                Err(error)
            }
        }
    }

    fn apply_pointer_move(
        &mut self,
        drag: &DragState,
        viewport: Rect,
        point: Vec2,
    ) -> Result<DockUiEvent, DockUiError> {
        match drag {
            DragState::Splitter {
                path, dir, offset, ..
            } => {
                let ratio = self.apply_splitter_ratio(viewport, point, path, *dir, *offset)?;
                Ok(DockUiEvent::RatioChanged {
                    path: path.clone(),
                    ratio,
                })
            }
            DragState::Tab { .. } => Ok(DockUiEvent::None),
            DragState::Floating {
                panel,
                origin,
                start_rect,
                moved,
                ..
            } => {
                if !*moved && within_threshold(*origin, point) {
                    return Ok(DockUiEvent::None);
                }
                let delta = point - *origin;
                let rect = clamp_floating_rect(*start_rect, delta, viewport, &self.config)?;
                self.layout.set_floating_rect(*panel, rect)?;
                Ok(DockUiEvent::MovedFloating {
                    panel: *panel,
                    rect,
                })
            }
        }
    }

    fn apply_splitter_ratio(
        &mut self,
        viewport: Rect,
        point: Vec2,
        path: &[bool],
        dir: SplitDir,
        offset: f32,
    ) -> Result<f32, DockUiError> {
        let parent = self.layout.split_rect_for_path(viewport, path)?;
        let (coordinate, minimum, extent) = match dir {
            SplitDir::Horizontal => (point.x - offset, parent.min.x, parent.width()),
            SplitDir::Vertical => (point.y - offset, parent.min.y, parent.height()),
        };
        if !coordinate.is_finite() || !extent.is_finite() || extent <= 0.0 {
            return Err(DockError::InvalidGeometry.into());
        }
        let ratio = (coordinate - minimum) / extent;
        if !ratio.is_finite() {
            return Err(DockError::InvalidRatio(ratio).into());
        }
        self.layout.set_split_ratio(path, ratio)?;
        Ok(ratio.clamp(MIN_RATIO, MAX_RATIO))
    }

    /// Handle a pointer release at logical-pixel `point`, completing any active drag.
    pub fn pointer_up(&mut self, viewport: Rect, point: Vec2) -> Result<DockUiEvent, DockUiError> {
        validate_point(point)?;
        self.layout.validate()?;
        let placements = self.layout.layout(viewport)?;
        let Some(drag) = self.drag.take() else {
            return Ok(DockUiEvent::None);
        };
        let outcome = self.finish_drag(viewport, &placements, &drag, point);
        match outcome {
            Ok(event) => Ok(event),
            Err(error) => {
                self.drag = Some(drag);
                Err(error)
            }
        }
    }

    fn finish_drag(
        &mut self,
        viewport: Rect,
        placements: &[DockPlacement],
        drag: &DragState,
        point: Vec2,
    ) -> Result<DockUiEvent, DockUiError> {
        match drag {
            DragState::Splitter {
                path, dir, offset, ..
            } => {
                let ratio = self.apply_splitter_ratio(viewport, point, path, *dir, *offset)?;
                Ok(DockUiEvent::RatioChanged {
                    path: path.clone(),
                    ratio,
                })
            }
            DragState::Tab {
                panel,
                origin,
                grab_offset,
                moved,
                ..
            } => {
                if !*moved && within_threshold(*origin, point) {
                    return Ok(DockUiEvent::None);
                }
                if !viewport.contains(point) {
                    let rect = floating_rect_for_drop(point, *grab_offset)?;
                    self.layout.float_panel(*panel, rect)?;
                    return Ok(DockUiEvent::Floated {
                        panel: *panel,
                        rect,
                    });
                }
                if self
                    .layout
                    .floating()
                    .iter()
                    .any(|entry| entry.rect.contains(point))
                {
                    return Ok(DockUiEvent::None);
                }
                let Some(placement) = placements
                    .iter()
                    .find(|placement| placement.rect.contains(point))
                else {
                    return Ok(DockUiEvent::None);
                };
                if placement.tabs.contains(panel) {
                    return Ok(DockUiEvent::None);
                }
                self.layout.move_tab(*panel, placement.panel)?;
                Ok(DockUiEvent::MovedTab {
                    panel: *panel,
                    target_panel: placement.panel,
                })
            }
            DragState::Floating {
                panel,
                origin,
                start_rect,
                moved,
                ..
            } => {
                if !*moved && within_threshold(*origin, point) {
                    return Ok(DockUiEvent::None);
                }
                let over_other_floating = self
                    .layout
                    .floating()
                    .iter()
                    .any(|entry| entry.panel != *panel && entry.rect.contains(point));
                if viewport.contains(point) && !over_other_floating {
                    if let Some(placement) = placements
                        .iter()
                        .find(|placement| placement.rect.contains(point))
                    {
                        self.layout.dock_floating(*panel, placement.panel)?;
                        return Ok(DockUiEvent::Docked {
                            panel: *panel,
                            target_panel: placement.panel,
                        });
                    }
                }
                let delta = point - *origin;
                let rect = clamp_floating_rect(*start_rect, delta, viewport, &self.config)?;
                self.layout.set_floating_rect(*panel, rect)?;
                Ok(DockUiEvent::MovedFloating {
                    panel: *panel,
                    rect,
                })
            }
        }
    }

    /// Cancel the active drag, restoring resize/move mutations made since its start.
    ///
    /// A tab drag only clears the drag state (tab activation from the press remains).
    /// Does nothing when no drag is active.
    pub fn cancel_drag(&mut self) -> Result<(), DockUiError> {
        let Some(drag) = self.drag.take() else {
            return Ok(());
        };
        let result = match &drag {
            DragState::Splitter {
                path, start_ratio, ..
            } => self
                .layout
                .set_split_ratio(path, *start_ratio)
                .map_err(DockUiError::from),
            DragState::Floating {
                panel, start_rect, ..
            } => self
                .layout
                .set_floating_rect(*panel, *start_rect)
                .map_err(DockUiError::from),
            DragState::Tab { .. } => Ok(()),
        };
        if let Err(error) = result {
            self.drag = Some(drag);
            return Err(error);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

fn validate_point(point: Vec2) -> Result<(), DockUiError> {
    if point.is_finite() {
        Ok(())
    } else {
        Err(DockUiError::InvalidPoint)
    }
}

fn within_threshold(origin: Vec2, point: Vec2) -> bool {
    let delta = point - origin;
    let limit = DRAG_THRESHOLD;
    delta.x * delta.x + delta.y * delta.y <= limit * limit
}

fn splitter_boundary(handle: &DockSplitter) -> f32 {
    match handle.dir {
        SplitDir::Horizontal => (handle.rect.min.x + handle.rect.max.x) * 0.5,
        SplitDir::Vertical => (handle.rect.min.y + handle.rect.max.y) * 0.5,
    }
}

fn floating_title_rect(rect: Rect, config: &DockUiConfig) -> Rect {
    let height = config.tab_bar_height.min(rect.height());
    let top = rect.min.y + height;
    let max_y = if top.is_finite() {
        top.min(rect.max.y)
    } else {
        rect.max.y
    };
    Rect::new(rect.min, Vec2::new(rect.max.x, max_y)).unwrap_or(rect)
}

fn close_rect_for_tab(tab: Rect, config: &DockUiConfig) -> Rect {
    let size = config.close_button.min(tab.width()).min(tab.height());
    if !size.is_finite() || size <= 0.0 {
        return tab;
    }
    let margin = ((tab.width() - size) * 0.5).clamp(0.0, 2.0);
    let min_x = (tab.max.x - size - margin).clamp(tab.min.x, tab.max.x - size);
    let min_y = (tab.min.y + (tab.height() - size) * 0.5).clamp(tab.min.y, tab.max.y - size);
    let max_x = min_x + size;
    let max_y = min_y + size;
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return tab;
    }
    Rect::new(Vec2::new(min_x, min_y), Vec2::new(max_x, max_y)).unwrap_or(tab)
}

fn leaf_tab_rects(placement: &DockPlacement, config: &DockUiConfig) -> Vec<DockTabRect> {
    let leaf = placement.rect;
    let strip_height = config.tab_bar_height.min(leaf.height());
    let strip_bottom = leaf.min.y + strip_height;
    if !strip_height.is_finite() || strip_height <= 0.0 || !strip_bottom.is_finite() {
        return Vec::new();
    }
    let mut tabs = Vec::new();
    let mut offset = 0.0_f32;
    for (index, panel) in placement.tabs.iter().enumerate() {
        let left = leaf.min.x + offset;
        if !left.is_finite() || left >= leaf.max.x {
            break;
        }
        let right = (left + config.tab_width).min(leaf.max.x);
        if !right.is_finite() || right <= left {
            break;
        }
        let tab_rect = Rect {
            min: Vec2::new(left, leaf.min.y),
            max: Vec2::new(right, strip_bottom),
        };
        tabs.push(DockTabRect {
            panel: *panel,
            rect: tab_rect,
            close_rect: close_rect_for_tab(tab_rect, config),
            active: index == placement.active,
            leaf_rect: leaf,
            leaf_panel: placement.panel,
        });
        offset += config.tab_width;
        if !offset.is_finite() {
            break;
        }
    }
    tabs
}

fn update_drag_state(mut drag: DragState, viewport: Rect, point: Vec2) -> DragState {
    match &mut drag {
        DragState::Splitter {
            viewport: stored, ..
        } => *stored = viewport,
        DragState::Tab {
            origin,
            pointer,
            viewport: stored,
            moved,
            ..
        }
        | DragState::Floating {
            origin,
            pointer,
            viewport: stored,
            moved,
            ..
        } => {
            *pointer = point;
            *stored = viewport;
            if !within_threshold(*origin, *pointer) {
                *moved = true;
            }
        }
    }
    drag
}

fn floating_rect_for_drop(point: Vec2, grab_offset: Vec2) -> Result<Rect, DockUiError> {
    let min = point - grab_offset;
    let max = Vec2::new(
        min.x + DEFAULT_FLOATING_WIDTH,
        min.y + DEFAULT_FLOATING_HEIGHT,
    );
    if !min.is_finite() || !max.is_finite() {
        return Err(DockError::InvalidRect.into());
    }
    Rect::new(min, max).map_err(DockUiError::from)
}

fn clamp_floating_rect(
    start: Rect,
    delta: Vec2,
    viewport: Rect,
    config: &DockUiConfig,
) -> Result<Rect, DockUiError> {
    viewport
        .validate()
        .map_err(|_| DockUiError::Dock(DockError::InvalidRect))?;
    let desired = start.min + delta;
    let width = start.width();
    let height = start.height();
    if !desired.is_finite()
        || !width.is_finite()
        || !height.is_finite()
        || width <= 0.0
        || height <= 0.0
    {
        return Err(DockError::InvalidRect.into());
    }
    let title_height = config.tab_bar_height.min(height);
    let max_x = (viewport.max.x - width).max(viewport.min.x);
    let max_y = (viewport.max.y - title_height).max(viewport.min.y);
    if !max_x.is_finite() || !max_y.is_finite() || max_x < viewport.min.x || max_y < viewport.min.y
    {
        return Err(DockError::InvalidRect.into());
    }
    let x = desired.x.clamp(viewport.min.x, max_x);
    let y = desired.y.clamp(viewport.min.y, max_y);
    let max = Vec2::new(x + width, y + height);
    if !max.is_finite() {
        return Err(DockError::InvalidRect.into());
    }
    Rect::new(Vec2::new(x, y), max).map_err(DockUiError::from)
}

// ---------------------------------------------------------------------------
// Draw helpers
// ---------------------------------------------------------------------------

fn push_rect(list: &mut UiDrawList, logical: Rect, ppp: f32, color: Color) -> Result<(), UiError> {
    if logical.width() <= 0.0 || logical.height() <= 0.0 {
        return Ok(());
    }
    let physical = logical.to_physical(ppp)?;
    list.rect(physical, color, 0, UiShader::Rect)
}

fn push_outline(
    list: &mut UiDrawList,
    logical: Rect,
    thickness: f32,
    ppp: f32,
    color: Color,
) -> Result<(), UiError> {
    if logical.width() <= 0.0 || logical.height() <= 0.0 || thickness <= 0.0 {
        return Ok(());
    }
    let physical = logical.to_physical(ppp)?;
    let physical_thickness = thickness * ppp;
    if !physical_thickness.is_finite() || physical_thickness <= 0.0 {
        return Ok(());
    }
    list.rect_outline(physical, physical_thickness, color, 0, UiShader::Rect)
}

fn draw_leaf(
    list: &mut UiDrawList,
    placement: &DockPlacement,
    tabs: &[DockTabRect],
    config: &DockUiConfig,
    style: &DockStyle,
    ppp: f32,
) -> Result<(), UiError> {
    push_rect(list, placement.rect, ppp, style.leaf_background)?;
    let strip_height = config.tab_bar_height.min(placement.rect.height());
    if strip_height > 0.0 {
        let strip = Rect {
            min: placement.rect.min,
            max: Vec2::new(placement.rect.max.x, placement.rect.min.y + strip_height),
        };
        push_rect(list, strip, ppp, style.tab_bar_background)?;
    }
    for tab in tabs {
        let color = if tab.active {
            style.active_tab_background
        } else {
            style.tab_background
        };
        push_rect(list, tab.rect, ppp, color)?;
        if tab.active {
            let accent_height = ACTIVE_TAB_ACCENT_HEIGHT.min(tab.rect.height());
            let accent = Rect {
                min: tab.rect.min,
                max: Vec2::new(tab.rect.max.x, tab.rect.min.y + accent_height),
            };
            push_rect(list, accent, ppp, style.active_tab_accent)?;
        }
        push_rect(list, tab.close_rect, ppp, style.close_button)?;
    }
    Ok(())
}

fn draw_floating(
    list: &mut UiDrawList,
    rect: Rect,
    config: &DockUiConfig,
    style: &DockStyle,
    ppp: f32,
) -> Result<(), UiError> {
    push_rect(list, rect, ppp, style.floating_background)?;
    let border = FLOATING_BORDER_THICKNESS
        .min(rect.width() * 0.25)
        .min(rect.height() * 0.25);
    let inner_min = rect.min + Vec2::new(border, border);
    let inner_max = rect.max - Vec2::new(border, border);
    let inner = Rect::new(inner_min, inner_max).unwrap_or(rect);
    let title_height = config.tab_bar_height.min(inner.height());
    let title_max_y = (inner.min.y + title_height).min(inner.max.y);
    if title_height > 0.0 && title_max_y > inner.min.y {
        let title = Rect {
            min: inner.min,
            max: Vec2::new(inner.max.x, title_max_y),
        };
        push_rect(list, title, ppp, style.floating_title_background)?;
    }
    push_outline(
        list,
        rect,
        FLOATING_BORDER_THICKNESS,
        ppp,
        style.floating_border,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::TextureAsset;
    use crate::ui_core::UiError as CoreUiError;
    use crate::ui_dock::DockError as LayoutError;
    use crate::ui_render::render_to_texture;
    use std::collections::BTreeMap;
    use std::error::Error as StdError;

    const EPS: f32 = 1e-3;

    fn p(raw: u64) -> PanelId {
        PanelId::new(raw)
    }

    fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Rect {
        Rect::new(Vec2::new(x0, y0), Vec2::new(x1, y1)).unwrap()
    }

    fn viewport() -> Rect {
        rect(0.0, 0.0, 800.0, 600.0)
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

    fn two_leaf_layout() -> DockLayout {
        let mut layout = DockLayout::new();
        layout.open_panel(p(1)).unwrap();
        layout
            .split_leaf(p(1), SplitDir::Horizontal, 0.5, p(2))
            .unwrap();
        layout
    }

    fn two_leaf_state() -> DockUiState {
        DockUiState::new(two_leaf_layout())
    }

    fn colors_in_list(list: &UiDrawList) -> Vec<Color> {
        list.batches
            .iter()
            .flat_map(|batch| batch.vertices.iter().map(|vertex| vertex.color))
            .collect()
    }

    fn assert_contains_color(list: &UiDrawList, color: Color) {
        assert!(
            colors_in_list(list).contains(&color),
            "draw list does not contain color {color:?}"
        );
    }

    fn texture_pixel(texture: &TextureAsset, x: u32, y: u32) -> [u8; 4] {
        let width = texture.width as usize;
        let offset = (y as usize * width + x as usize) * 4;
        [
            texture.rgba8[offset],
            texture.rgba8[offset + 1],
            texture.rgba8[offset + 2],
            texture.rgba8[offset + 3],
        ]
    }

    #[test]
    fn splitter_drag_resizes_neighbors_clamps_and_cancels() {
        let mut state = two_leaf_state();
        let vp = viewport();
        let event = state.pointer_down(vp, Vec2::new(400.0, 300.0)).unwrap();
        assert_eq!(
            event,
            DockUiEvent::SplitterDragStarted {
                path: Vec::new(),
                dir: SplitDir::Horizontal,
            }
        );
        assert!(state.is_dragging());
        match state.drag_preview() {
            Some(DockDragPreview::Splitter {
                path,
                dir,
                rect: handle_rect,
            }) => {
                assert!(path.is_empty());
                assert_eq!(dir, SplitDir::Horizontal);
                assert_rect_close(handle_rect, rect(397.0, 0.0, 403.0, 600.0));
            }
            other => panic!("unexpected preview {other:?}"),
        }

        let event = state.pointer_move(vp, Vec2::new(520.0, 300.0)).unwrap();
        match event {
            DockUiEvent::RatioChanged { path, ratio } => {
                assert!(path.is_empty());
                assert!((ratio - 0.65).abs() <= EPS);
            }
            other => panic!("unexpected event {other:?}"),
        }
        let placements = state.layout().layout(vp).unwrap();
        assert_rect_close(placements[0].rect, rect(0.0, 0.0, 520.0, 600.0));
        assert_rect_close(placements[1].rect, rect(520.0, 0.0, 800.0, 600.0));

        let event = state.pointer_move(vp, Vec2::new(795.0, 300.0)).unwrap();
        match event {
            DockUiEvent::RatioChanged { ratio, .. } => assert!((ratio - MAX_RATIO).abs() <= EPS),
            other => panic!("unexpected event {other:?}"),
        }
        let placements = state.layout().layout(vp).unwrap();
        assert_rect_close(placements[0].rect, rect(0.0, 0.0, 720.0, 600.0));

        let event = state.pointer_move(vp, Vec2::new(5.0, 300.0)).unwrap();
        match event {
            DockUiEvent::RatioChanged { ratio, .. } => assert!((ratio - MIN_RATIO).abs() <= EPS),
            other => panic!("unexpected event {other:?}"),
        }
        let placements = state.layout().layout(vp).unwrap();
        assert_rect_close(placements[0].rect, rect(0.0, 0.0, 80.0, 600.0));

        let event = state.pointer_up(vp, Vec2::new(5.0, 300.0)).unwrap();
        assert!(matches!(event, DockUiEvent::RatioChanged { .. }));
        assert!(!state.is_dragging());
        assert!(state.drag_preview().is_none());

        let mut cancelling = two_leaf_state();
        let before = cancelling.layout().to_json_str().unwrap();
        cancelling
            .pointer_down(vp, Vec2::new(400.0, 300.0))
            .unwrap();
        cancelling
            .pointer_move(vp, Vec2::new(500.0, 300.0))
            .unwrap();
        assert_rect_close(
            cancelling.layout().layout(vp).unwrap()[0].rect,
            rect(0.0, 0.0, 500.0, 600.0),
        );
        cancelling.cancel_drag().unwrap();
        assert!(!cancelling.is_dragging());
        assert_eq!(cancelling.layout().to_json_str().unwrap(), before);
        cancelling.cancel_drag().unwrap();

        let mut offset_state = two_leaf_state();
        offset_state
            .pointer_down(vp, Vec2::new(403.0, 300.0))
            .unwrap();
        match offset_state
            .pointer_move(vp, Vec2::new(523.0, 300.0))
            .unwrap()
        {
            DockUiEvent::RatioChanged { ratio, .. } => {
                assert!((ratio - 0.65).abs() <= EPS);
            }
            other => panic!("unexpected event {other:?}"),
        }
        assert_rect_close(
            offset_state.layout().layout(vp).unwrap()[0].rect,
            rect(0.0, 0.0, 520.0, 600.0),
        );
    }

    #[test]
    fn vertical_splitter_drag_updates_ratio() {
        let mut layout = DockLayout::new();
        layout.open_panel(p(1)).unwrap();
        layout
            .split_leaf(p(1), SplitDir::Vertical, 0.5, p(2))
            .unwrap();
        let mut state = DockUiState::new(layout);
        let vp = viewport();
        let event = state.pointer_down(vp, Vec2::new(100.0, 300.0)).unwrap();
        assert_eq!(
            event,
            DockUiEvent::SplitterDragStarted {
                path: Vec::new(),
                dir: SplitDir::Vertical,
            }
        );
        match state.pointer_move(vp, Vec2::new(100.0, 420.0)).unwrap() {
            DockUiEvent::RatioChanged { ratio, .. } => {
                assert!((ratio - 0.7).abs() <= EPS);
            }
            other => panic!("unexpected event {other:?}"),
        }
        let placements = state.layout().layout(vp).unwrap();
        assert_rect_close(placements[0].rect, rect(0.0, 0.0, 800.0, 420.0));
        assert_rect_close(placements[1].rect, rect(0.0, 420.0, 800.0, 600.0));
    }

    #[test]
    fn clicking_tab_activates_and_close_closes_or_collapses() {
        let mut layout = DockLayout::new();
        layout.open_panel(p(1)).unwrap();
        layout.open_panel(p(2)).unwrap();
        let mut state = DockUiState::new(layout);
        let vp = viewport();
        let tabs = state.tab_rects(vp).unwrap();
        assert_eq!(tabs.len(), 2);
        assert_eq!(tabs[0].panel, p(1));
        assert!(!tabs[0].active);
        assert!(tabs[1].active);
        assert_rect_close(tabs[0].rect, rect(0.0, 0.0, 120.0, 28.0));
        assert_rect_close(tabs[0].close_rect, rect(100.0, 5.0, 118.0, 23.0));

        let event = state.pointer_down(vp, Vec2::new(20.0, 10.0)).unwrap();
        assert_eq!(event, DockUiEvent::Activated { panel: p(1) });
        assert!(state.is_dragging());
        assert_eq!(state.layout().leaves()[0].active, 0);
        assert_eq!(state.layout().active_panel(), Some(p(1)));
        assert_eq!(
            state.pointer_up(vp, Vec2::new(20.0, 10.0)).unwrap(),
            DockUiEvent::None
        );
        assert!(!state.is_dragging());

        let close_point = tabs[0].close_rect.center();
        let event = state.pointer_down(vp, close_point).unwrap();
        assert_eq!(event, DockUiEvent::Closed { panel: p(1) });
        assert!(!state.is_dragging());
        assert_eq!(state.layout().leaves()[0].tabs, vec![p(2)]);
        assert_eq!(state.layout().panel_count(), 1);

        let remaining = state.tab_rects(vp).unwrap();
        let event = state
            .pointer_down(vp, remaining[0].close_rect.center())
            .unwrap();
        assert_eq!(event, DockUiEvent::Closed { panel: p(2) });
        assert!(state.layout().is_empty());
        assert_eq!(state.tab_rects(vp).unwrap(), Vec::new());

        let mut split_state = two_leaf_state();
        let tabs = split_state.tab_rects(vp).unwrap();
        let leaf2_tab = tabs.iter().find(|tab| tab.panel == p(2)).cloned().unwrap();
        let event = split_state
            .pointer_down(vp, leaf2_tab.close_rect.center())
            .unwrap();
        assert_eq!(event, DockUiEvent::Closed { panel: p(2) });
        assert_eq!(split_state.layout().leaves().len(), 1);
        assert_eq!(split_state.splitter_rects(vp).unwrap(), Vec::new());
        let placements = split_state.layout().layout(vp).unwrap();
        assert_eq!(placements.len(), 1);
        assert_rect_close(placements[0].rect, rect(0.0, 0.0, 800.0, 600.0));
    }

    #[test]
    fn dragging_tab_to_other_leaf_moves_it() {
        let mut state = two_leaf_state();
        let vp = viewport();
        let event = state.pointer_down(vp, Vec2::new(20.0, 10.0)).unwrap();
        assert_eq!(event, DockUiEvent::Activated { panel: p(1) });
        let event = state.pointer_move(vp, Vec2::new(600.0, 300.0)).unwrap();
        assert_eq!(event, DockUiEvent::None);
        match state.drag_preview() {
            Some(DockDragPreview::Tab {
                panel,
                pointer,
                drop_target,
                floating_preview,
            }) => {
                assert_eq!(panel, p(1));
                assert_eq!(pointer, Vec2::new(600.0, 300.0));
                assert_rect_close(
                    drop_target.unwrap_or_default(),
                    rect(400.0, 0.0, 800.0, 600.0),
                );
                assert!(floating_preview.is_none());
            }
            other => panic!("unexpected preview {other:?}"),
        }
        let event = state.pointer_up(vp, Vec2::new(600.0, 300.0)).unwrap();
        assert_eq!(
            event,
            DockUiEvent::MovedTab {
                panel: p(1),
                target_panel: p(2),
            }
        );
        assert!(!state.is_dragging());
        let leaves = state.layout().leaves();
        assert_eq!(leaves.len(), 1);
        assert_eq!(leaves[0].tabs, vec![p(2), p(1)]);
        assert_eq!(leaves[0].active, 1);
        assert_eq!(state.layout().active_panel(), Some(p(1)));
        assert!(state.layout().floating().is_empty());
    }

    #[test]
    fn dragging_tab_outside_floats_panel() {
        let mut state = two_leaf_state();
        let vp = viewport();
        state.pointer_down(vp, Vec2::new(20.0, 10.0)).unwrap();
        let event = state.pointer_move(vp, Vec2::new(-50.0, 100.0)).unwrap();
        assert_eq!(event, DockUiEvent::None);
        match state.drag_preview() {
            Some(DockDragPreview::Tab {
                drop_target,
                floating_preview,
                ..
            }) => {
                assert!(drop_target.is_none());
                let preview = floating_preview.unwrap_or_default();
                assert_rect_close(preview, rect(-70.0, 90.0, 250.0, 330.0));
            }
            other => panic!("unexpected preview {other:?}"),
        }
        let event = state.pointer_up(vp, Vec2::new(-50.0, 100.0)).unwrap();
        match event {
            DockUiEvent::Floated {
                panel,
                rect: floated,
            } => {
                assert_eq!(panel, p(1));
                assert_rect_close(floated, rect(-70.0, 90.0, 250.0, 330.0));
            }
            other => panic!("unexpected event {other:?}"),
        }
        assert!(!state.is_dragging());
        assert_eq!(state.layout().floating().len(), 1);
        assert_eq!(state.layout().floating()[0].panel, p(1));
        assert_rect_close(
            state.layout().floating()[0].rect,
            rect(-70.0, 90.0, 250.0, 330.0),
        );
        let leaves = state.layout().leaves();
        assert_eq!(leaves.len(), 1);
        assert_eq!(leaves[0].tabs, vec![p(2)]);
        assert_eq!(state.layout().active_panel(), Some(p(1)));
    }

    #[test]
    fn floating_body_click_focuses_without_drag() {
        let mut layout = DockLayout::new();
        layout.open_panel(p(1)).unwrap();
        layout
            .float_panel(p(1), rect(100.0, 100.0, 300.0, 300.0))
            .unwrap();
        layout.open_panel(p(2)).unwrap();
        let mut state = DockUiState::new(layout);
        let vp = viewport();
        assert_eq!(state.layout().active_panel(), Some(p(2)));
        assert_eq!(
            state.pointer_down(vp, Vec2::new(200.0, 200.0)).unwrap(),
            DockUiEvent::Focused { panel: p(1) }
        );
        assert!(!state.is_dragging());
        assert_eq!(state.layout().active_panel(), Some(p(1)));
        assert_eq!(
            state.pointer_up(vp, Vec2::new(200.0, 200.0)).unwrap(),
            DockUiEvent::None
        );
    }

    #[test]
    fn floating_title_drag_moves_clamps_and_cancels() {
        let mut layout = DockLayout::new();
        layout.open_panel(p(1)).unwrap();
        layout
            .float_panel(p(1), rect(100.0, 100.0, 300.0, 300.0))
            .unwrap();
        let mut state = DockUiState::new(layout);
        let vp = viewport();
        let floats = state.floating_rects();
        assert_eq!(floats.len(), 1);
        assert_rect_close(floats[0].title_rect, rect(100.0, 100.0, 300.0, 128.0));

        let event = state.pointer_down(vp, Vec2::new(120.0, 110.0)).unwrap();
        assert_eq!(event, DockUiEvent::FloatingDragStarted { panel: p(1) });
        assert!(state.is_dragging());
        let event = state.pointer_move(vp, Vec2::new(150.0, 130.0)).unwrap();
        match event {
            DockUiEvent::MovedFloating { panel, rect: moved } => {
                assert_eq!(panel, p(1));
                assert_rect_close(moved, rect(130.0, 120.0, 330.0, 320.0));
            }
            other => panic!("unexpected event {other:?}"),
        }
        assert_rect_close(
            state.layout().floating()[0].rect,
            rect(130.0, 120.0, 330.0, 320.0),
        );
        let event = state.pointer_up(vp, Vec2::new(150.0, 130.0)).unwrap();
        assert_eq!(
            event,
            DockUiEvent::MovedFloating {
                panel: p(1),
                rect: rect(130.0, 120.0, 330.0, 320.0),
            }
        );
        assert!(!state.is_dragging());
        assert_rect_close(
            state.layout().floating()[0].rect,
            rect(130.0, 120.0, 330.0, 320.0),
        );

        state.pointer_down(vp, Vec2::new(150.0, 130.0)).unwrap();
        let event = state.pointer_move(vp, Vec2::new(1000.0, 700.0)).unwrap();
        match event {
            DockUiEvent::MovedFloating { rect: moved, .. } => {
                assert_rect_close(moved, rect(600.0, 572.0, 800.0, 772.0));
            }
            other => panic!("unexpected event {other:?}"),
        }
        assert_rect_close(
            state.layout().floating()[0].rect,
            rect(600.0, 572.0, 800.0, 772.0),
        );
        state.cancel_drag().unwrap();
        assert!(!state.is_dragging());
        assert_rect_close(
            state.layout().floating()[0].rect,
            rect(130.0, 120.0, 330.0, 320.0),
        );
    }

    #[test]
    fn floating_click_without_drag_does_not_dock_and_drop_docks() {
        let mut layout = DockLayout::new();
        layout.open_panel(p(1)).unwrap();
        layout
            .float_panel(p(1), rect(100.0, 100.0, 300.0, 300.0))
            .unwrap();
        layout.open_panel(p(2)).unwrap();
        let mut state = DockUiState::new(layout);
        let vp = viewport();
        state.pointer_down(vp, Vec2::new(120.0, 110.0)).unwrap();
        assert_eq!(
            state.pointer_up(vp, Vec2::new(121.0, 110.0)).unwrap(),
            DockUiEvent::None
        );
        assert_eq!(state.layout().floating().len(), 1);

        state.pointer_down(vp, Vec2::new(120.0, 110.0)).unwrap();
        let event = state.pointer_move(vp, Vec2::new(500.0, 300.0)).unwrap();
        assert!(matches!(event, DockUiEvent::MovedFloating { .. }));
        match state.drag_preview() {
            Some(DockDragPreview::Floating {
                panel,
                drop_target,
                rect: current,
                ..
            }) => {
                assert_eq!(panel, p(1));
                assert_rect_close(drop_target.unwrap_or_default(), vp);
                assert_rect_close(current, rect(480.0, 290.0, 680.0, 490.0));
            }
            other => panic!("unexpected preview {other:?}"),
        }
        let event = state.pointer_up(vp, Vec2::new(500.0, 300.0)).unwrap();
        assert_eq!(
            event,
            DockUiEvent::Docked {
                panel: p(1),
                target_panel: p(2),
            }
        );
        assert!(!state.is_dragging());
        assert!(state.layout().floating().is_empty());
        let leaves = state.layout().leaves();
        assert_eq!(leaves.len(), 1);
        assert_eq!(leaves[0].tabs, vec![p(2), p(1)]);
        assert_eq!(leaves[0].active, 1);
        assert_eq!(state.layout().active_panel(), Some(p(1)));
    }

    #[test]
    fn invalid_inputs_and_errors_leave_layout_and_drag_unchanged() {
        let mut state = two_leaf_state();
        let vp = viewport();
        let before = state.layout().to_json_str().unwrap();

        assert_eq!(
            state.pointer_down(vp, Vec2::new(f32::NAN, 10.0)),
            Err(DockUiError::InvalidPoint)
        );
        assert_eq!(
            state.pointer_down(vp, Vec2::new(10.0, f32::INFINITY)),
            Err(DockUiError::InvalidPoint)
        );
        assert_eq!(
            state.pointer_down(
                Rect {
                    min: Vec2::new(0.0, 0.0),
                    max: Vec2::new(f32::NAN, 10.0),
                },
                Vec2::new(10.0, 10.0),
            ),
            Err(DockUiError::Dock(LayoutError::InvalidRect))
        );
        assert_eq!(
            state.pointer_down(rect(0.0, 0.0, 4.0, 4.0), Vec2::new(1.0, 1.0)),
            Err(DockUiError::Dock(LayoutError::InvalidGeometry))
        );
        assert_eq!(before, state.layout().to_json_str().unwrap());
        assert!(!state.is_dragging());

        state.pointer_down(vp, Vec2::new(400.0, 300.0)).unwrap();
        let dragged = state.layout().to_json_str().unwrap();
        assert_eq!(
            state.pointer_down(vp, Vec2::new(10.0, 10.0)),
            Err(DockUiError::DragInProgress)
        );
        assert_eq!(
            state.pointer_move(vp, Vec2::new(f32::NAN, 300.0)),
            Err(DockUiError::InvalidPoint)
        );
        assert_eq!(
            state.pointer_move(rect(0.0, 0.0, 4.0, 4.0), Vec2::new(500.0, 300.0)),
            Err(DockUiError::Dock(LayoutError::InvalidGeometry))
        );
        assert_eq!(
            state.pointer_up(vp, Vec2::new(500.0, f32::NAN)),
            Err(DockUiError::InvalidPoint)
        );
        assert_eq!(dragged, state.layout().to_json_str().unwrap());
        assert!(state.is_dragging());
        state.cancel_drag().unwrap();
        assert!(!state.is_dragging());
        assert_eq!(before, state.layout().to_json_str().unwrap());

        assert_eq!(
            state.pointer_move(vp, Vec2::new(10.0, 10.0)).unwrap(),
            DockUiEvent::None
        );
        assert_eq!(
            state.pointer_up(vp, Vec2::new(10.0, 10.0)).unwrap(),
            DockUiEvent::None
        );

        let empty = DockUiState::new(DockLayout::new());
        assert_eq!(
            empty
                .clone()
                .pointer_down(rect(0.0, 0.0, 0.0, 0.0), Vec2::ZERO),
            Ok(DockUiEvent::None)
        );
        assert!(empty.tab_rects(vp).unwrap().is_empty());
        assert!(empty.splitter_rects(vp).unwrap().is_empty());
        assert!(empty.floating_rects().is_empty());
    }

    #[test]
    fn config_and_draw_list_validation_errors() {
        let state = two_leaf_state();
        let vp = viewport();
        let before = state.layout().to_json_str().unwrap();
        let bad_ppp = [0.0_f32, -1.0, f32::NAN, f32::INFINITY];
        for ppp in bad_ppp {
            assert!(matches!(
                state.build_draw_list(vp, ppp),
                Err(DockUiError::Ui(CoreUiError::InvalidRange { .. }))
            ));
        }
        assert_eq!(
            state.build_draw_list(
                Rect {
                    min: Vec2::new(0.0, 0.0),
                    max: Vec2::new(f32::NAN, 10.0),
                },
                1.0,
            ),
            Err(DockUiError::Dock(LayoutError::InvalidRect))
        );
        assert_eq!(
            state.build_draw_list(rect(0.0, 0.0, 4.0, 4.0), 1.0),
            Err(DockUiError::Dock(LayoutError::InvalidGeometry))
        );
        assert_eq!(before, state.layout().to_json_str().unwrap());

        let config_cases = [
            (
                DockUiConfig {
                    tab_bar_height: 0.0,
                    ..DockUiConfig::default()
                },
                "tab_bar_height",
            ),
            (
                DockUiConfig {
                    tab_bar_height: f32::NAN,
                    ..DockUiConfig::default()
                },
                "tab_bar_height",
            ),
            (
                DockUiConfig {
                    tab_width: -1.0,
                    ..DockUiConfig::default()
                },
                "tab_width",
            ),
            (
                DockUiConfig {
                    close_button: f32::INFINITY,
                    ..DockUiConfig::default()
                },
                "close_button",
            ),
        ];
        for (config, field) in config_cases {
            match DockUiState::with_config(two_leaf_layout(), config) {
                Err(DockUiError::InvalidConfig { field: actual, .. }) => {
                    assert_eq!(actual, field);
                }
                other => panic!("unexpected result {other:?}"),
            }
        }
        let valid_config = DockUiConfig {
            tab_bar_height: 20.0,
            tab_width: 50.0,
            close_button: 10.0,
        };
        let custom = DockUiState::with_config(two_leaf_layout(), valid_config).unwrap();
        assert_eq!(custom.config(), valid_config);
        let tabs = custom.tab_rects(viewport()).unwrap();
        assert_eq!(tabs.len(), 2);
        assert_rect_close(tabs[0].rect, rect(0.0, 0.0, 50.0, 20.0));
        assert_rect_close(tabs[0].close_rect, rect(38.0, 5.0, 48.0, 15.0));
    }

    #[test]
    fn dock_ui_error_display_source_and_conversions() {
        let dock_error = DockError::UnknownPanel(p(9));
        let from_dock: DockUiError = dock_error.clone().into();
        assert_eq!(from_dock, DockUiError::Dock(dock_error));
        assert!(from_dock.source().is_some());
        assert!(!from_dock.to_string().is_empty());

        let ui_error = CoreUiError::InvalidGeometry { context: "test" };
        let from_ui: DockUiError = ui_error.clone().into();
        assert_eq!(from_ui, DockUiError::Ui(ui_error));
        assert!(from_ui.source().is_some());
        assert!(!from_ui.to_string().is_empty());

        let direct = [
            DockUiError::InvalidConfig {
                field: "tab_width",
                value: 0.0,
            },
            DockUiError::InvalidPoint,
            DockUiError::DragInProgress,
        ];
        for error in &direct {
            assert!(!error.to_string().is_empty());
            let dynamic: &dyn StdError = error;
            assert!(dynamic.source().is_none());
        }
    }

    #[test]
    fn tabs_clip_to_leaf_width_and_geometry_matches_draw_list() {
        let mut layout = DockLayout::new();
        layout.open_panel(p(1)).unwrap();
        layout.open_panel(p(2)).unwrap();
        layout.open_panel(p(3)).unwrap();
        layout.activate_tab(p(2)).unwrap();
        let config = DockUiConfig {
            tab_bar_height: 20.0,
            tab_width: 50.0,
            close_button: 10.0,
        };
        let state = DockUiState::with_config(layout, config).unwrap();
        let narrow = rect(0.0, 0.0, 100.0, 80.0);
        let tabs = state.tab_rects(narrow).unwrap();
        assert_eq!(tabs.len(), 2);
        assert_eq!(tabs[0].panel, p(1));
        assert_eq!(tabs[1].panel, p(2));
        assert!(!tabs[0].active);
        assert!(tabs[1].active);
        assert_rect_close(tabs[1].rect, rect(50.0, 0.0, 100.0, 20.0));
        assert_rect_close(tabs[1].close_rect, rect(88.0, 5.0, 98.0, 15.0));

        let wide = rect(0.0, 0.0, 90.0, 80.0);
        let tabs = state.tab_rects(wide).unwrap();
        assert_eq!(tabs.len(), 2);
        assert_rect_close(tabs[1].rect, rect(50.0, 0.0, 90.0, 20.0));
        assert_rect_close(tabs[1].close_rect, rect(78.0, 5.0, 88.0, 15.0));

        let list = state.build_draw_list(narrow, 1.0).unwrap();
        list.validate().unwrap();
        assert_contains_color(&list, state.style().active_tab_background);
        assert_contains_color(&list, state.style().close_button);
        assert!(state.splitter_rects(narrow).unwrap().is_empty());
    }

    #[test]
    fn draw_list_is_valid_scaled_by_ppp_ordered_and_deterministic() {
        let state = two_leaf_state();
        let vp = viewport();
        let style = *state.style();
        let list = state.build_draw_list(vp, 1.0).unwrap();
        list.validate().unwrap();
        assert!(!list.is_empty());
        assert!(list.batches.len() >= 3);
        for batch in &list.batches {
            assert_eq!(batch.shader, UiShader::Rect);
            assert_eq!(batch.atlas_id, 0);
            let scissor = batch.scissor.map(ClipRect::rect).unwrap_or_default();
            assert!(vp.contains_rect(scissor));
        }
        let first_scissor = list.batches[0]
            .scissor
            .map(ClipRect::rect)
            .unwrap_or_default();
        assert_rect_close(first_scissor, rect(0.0, 0.0, 400.0, 600.0));
        let second_scissor = list.batches[1]
            .scissor
            .map(ClipRect::rect)
            .unwrap_or_default();
        assert_rect_close(second_scissor, rect(400.0, 0.0, 800.0, 600.0));
        let third_scissor = list.batches[2]
            .scissor
            .map(ClipRect::rect)
            .unwrap_or_default();
        assert_rect_close(third_scissor, vp);

        let first_batch = &list.batches[0];
        assert_eq!(first_batch.vertices[0].color, style.leaf_background);
        assert_eq!(first_batch.vertices[0].pos, Vec2::ZERO);
        let colors: Vec<Color> = first_batch
            .vertices
            .iter()
            .map(|vertex| vertex.color)
            .collect();
        let active_index = colors
            .iter()
            .position(|color| *color == style.active_tab_background)
            .unwrap();
        let accent_index = colors
            .iter()
            .position(|color| *color == style.active_tab_accent)
            .unwrap();
        let close_index = colors
            .iter()
            .position(|color| *color == style.close_button)
            .unwrap();
        assert!(active_index < accent_index);
        assert!(accent_index < close_index);
        assert_contains_color(&list, style.tab_bar_background);
        assert_contains_color(&list, style.splitter);

        let scaled = state.build_draw_list(vp, 2.0).unwrap();
        scaled.validate().unwrap();
        assert_eq!(scaled.batches.len(), list.batches.len());
        let scaled_first_scissor = scaled.batches[0]
            .scissor
            .map(ClipRect::rect)
            .unwrap_or_default();
        assert_rect_close(scaled_first_scissor, rect(0.0, 0.0, 800.0, 1200.0));
        let mut max_x = f32::MIN;
        let mut max_y = f32::MIN;
        for batch in &scaled.batches {
            for vertex in &batch.vertices {
                max_x = max_x.max(vertex.pos.x);
                max_y = max_y.max(vertex.pos.y);
            }
        }
        assert!((max_x - 1600.0).abs() <= EPS);
        assert!((max_y - 1200.0).abs() <= EPS);
        for (unscaled_batch, scaled_batch) in list.batches.iter().zip(&scaled.batches) {
            assert_eq!(unscaled_batch.vertices.len(), scaled_batch.vertices.len());
            for (unscaled, scaled_vertex) in
                unscaled_batch.vertices.iter().zip(&scaled_batch.vertices)
            {
                assert!((scaled_vertex.pos.x - unscaled.pos.x * 2.0).abs() <= EPS);
                assert!((scaled_vertex.pos.y - unscaled.pos.y * 2.0).abs() <= EPS);
                assert_eq!(scaled_vertex.color, unscaled.color);
            }
        }

        assert_eq!(state.build_draw_list(vp, 1.0).unwrap(), list);
    }

    #[test]
    fn draw_list_contains_floating_windows_and_drag_overlays() {
        let mut layout = two_leaf_layout();
        layout.open_panel(p(3)).unwrap();
        layout
            .float_panel(p(3), rect(100.0, 100.0, 400.0, 300.0))
            .unwrap();
        let mut state = DockUiState::new(layout);
        let vp = viewport();
        let style = *state.style();
        let list = state.build_draw_list(vp, 1.0).unwrap();
        list.validate().unwrap();
        for color in [
            style.floating_background,
            style.floating_title_background,
            style.floating_border,
        ] {
            assert_contains_color(&list, color);
        }
        let floats = state.floating_rects();
        assert_eq!(floats.len(), 1);
        assert_eq!(floats[0].panel, p(3));
        assert_rect_close(floats[0].rect, rect(100.0, 100.0, 400.0, 300.0));
        assert_rect_close(floats[0].title_rect, rect(100.0, 100.0, 400.0, 128.0));

        state.pointer_down(vp, Vec2::new(20.0, 10.0)).unwrap();
        state.pointer_move(vp, Vec2::new(600.0, 300.0)).unwrap();
        let moved = state.build_draw_list(vp, 1.0).unwrap();
        moved.validate().unwrap();
        assert_contains_color(&moved, style.drop_target_fill);
        assert_contains_color(&moved, style.drop_target_outline);
        assert_contains_color(&moved, style.tab_bar_background);

        let mut resize_state = two_leaf_state();
        resize_state
            .pointer_down(vp, Vec2::new(400.0, 300.0))
            .unwrap();
        let active_list = resize_state.build_draw_list(vp, 1.0).unwrap();
        active_list.validate().unwrap();
        assert_contains_color(&active_list, resize_state.style().splitter_active);
    }

    #[test]
    fn headless_render_is_deterministic_and_paints_expected_pixels() {
        let mut layout = DockLayout::new();
        layout.open_panel(p(1)).unwrap();
        layout
            .split_leaf(p(1), SplitDir::Horizontal, 0.5, p(2))
            .unwrap();
        layout.open_panel(p(3)).unwrap();
        layout
            .float_panel(p(3), rect(20.0, 40.0, 180.0, 160.0))
            .unwrap();
        let state = DockUiState::new(layout);
        let vp = rect(0.0, 0.0, 320.0, 200.0);
        let list = state.build_draw_list(vp, 1.0).unwrap();
        list.validate().unwrap();
        let atlases = BTreeMap::new();
        let first = render_to_texture(&list, 320, 200, &atlases, [0, 0, 0, 0]).unwrap();
        let second = render_to_texture(&list, 320, 200, &atlases, [0, 0, 0, 0]).unwrap();
        assert_eq!(first.width, 320);
        assert_eq!(first.height, 200);
        assert_eq!(first.rgba8, second.rgba8);
        let style = *state.style();
        let expected = [
            ((50, 0), style.active_tab_accent),
            ((50, 10), style.active_tab_background),
            ((109, 14), style.close_button),
            ((10, 100), style.leaf_background),
            ((160, 180), style.splitter),
            ((250, 100), style.leaf_background),
            ((20, 100), style.floating_border),
            ((100, 50), style.floating_title_background),
            ((100, 130), style.floating_background),
        ];
        for ((x, y), color) in expected {
            assert_eq!(
                texture_pixel(&first, x, y),
                [color.r, color.g, color.b, color.a],
                "pixel ({x},{y})"
            );
        }
        assert_ne!(
            texture_pixel(&first, 10, 100),
            texture_pixel(&first, 100, 130)
        );
    }

    #[test]
    fn floating_drag_cancel_restores_rect_and_threshold_click_is_noop() {
        let mut layout = two_leaf_layout();
        layout.open_panel(p(3)).unwrap();
        let original = rect(100.0, 100.0, 300.0, 260.0);
        layout.float_panel(p(3), original).unwrap();
        let mut state = DockUiState::new(layout);
        let vp = viewport();

        let down = state.pointer_down(vp, Vec2::new(110.0, 110.0)).unwrap();
        assert_eq!(down, DockUiEvent::FloatingDragStarted { panel: p(3) });
        let moved = state.pointer_move(vp, Vec2::new(140.0, 130.0)).unwrap();
        match moved {
            DockUiEvent::MovedFloating { panel, rect: got } => {
                assert_eq!(panel, p(3));
                assert_rect_close(got, rect(130.0, 120.0, 330.0, 280.0));
            }
            other => panic!("unexpected event {other:?}"),
        }
        state.cancel_drag().unwrap();
        assert!(!state.is_dragging());
        let floats = state.floating_rects();
        assert_eq!(floats.len(), 1);
        assert_rect_close(floats[0].rect, original);

        // Small movement below threshold is treated as click/no-op on release.
        let mut tab_state = two_leaf_state();
        tab_state.pointer_down(vp, Vec2::new(20.0, 10.0)).unwrap();
        let tiny = tab_state.pointer_move(vp, Vec2::new(22.0, 11.0)).unwrap();
        assert_eq!(tiny, DockUiEvent::None);
        let up = tab_state.pointer_up(vp, Vec2::new(22.0, 11.0)).unwrap();
        assert_eq!(up, DockUiEvent::None);
        assert!(!tab_state.is_dragging());
        assert!(tab_state.layout().floating().is_empty());
    }

    #[test]
    fn floating_body_focus_and_no_drop_target_over_other_floating() {
        let mut layout = DockLayout::new();
        layout.open_panel(p(1)).unwrap();
        layout.open_panel(p(2)).unwrap();
        layout
            .float_panel(p(1), rect(20.0, 20.0, 220.0, 180.0))
            .unwrap();
        layout
            .float_panel(p(2), rect(260.0, 20.0, 460.0, 180.0))
            .unwrap();
        let mut state = DockUiState::new(layout);
        let vp = viewport();

        // Body click focuses but does not start drag.
        let focus = state.pointer_down(vp, Vec2::new(280.0, 100.0)).unwrap();
        assert_eq!(focus, DockUiEvent::Focused { panel: p(2) });
        assert!(!state.is_dragging());
        assert_eq!(state.layout().active_panel(), Some(p(2)));

        // Drag panel 2 over panel 1: no dock target should be offered.
        let down = state.pointer_down(vp, Vec2::new(280.0, 30.0)).unwrap();
        assert_eq!(down, DockUiEvent::FloatingDragStarted { panel: p(2) });
        let moved = state.pointer_move(vp, Vec2::new(100.0, 100.0)).unwrap();
        match moved {
            DockUiEvent::MovedFloating { panel, .. } => assert_eq!(panel, p(2)),
            other => panic!("unexpected event {other:?}"),
        }
        match state.drag_preview() {
            Some(DockDragPreview::Floating { drop_target, .. }) => {
                assert_eq!(drop_target, None);
            }
            other => panic!("unexpected preview {other:?}"),
        }
        let up = state.pointer_up(vp, Vec2::new(100.0, 100.0)).unwrap();
        match up {
            DockUiEvent::MovedFloating { panel, .. } => assert_eq!(panel, p(2)),
            other => panic!("unexpected event {other:?}"),
        }
        assert_eq!(state.layout().floating().len(), 2);
    }

    #[test]
    fn tab_drag_outside_viewport_creates_default_floating_rect() {
        let mut state = two_leaf_state();
        let vp = viewport();
        state.pointer_down(vp, Vec2::new(20.0, 10.0)).unwrap();
        state.pointer_move(vp, Vec2::new(900.0, 700.0)).unwrap();
        match state.drag_preview() {
            Some(DockDragPreview::Tab {
                panel,
                floating_preview,
                drop_target,
                ..
            }) => {
                assert_eq!(panel, p(1));
                assert_eq!(drop_target, None);
                assert_rect_close(
                    floating_preview.unwrap_or_default(),
                    rect(
                        880.0,
                        690.0,
                        880.0 + DEFAULT_FLOATING_WIDTH,
                        690.0 + DEFAULT_FLOATING_HEIGHT,
                    ),
                );
            }
            other => panic!("unexpected preview {other:?}"),
        }
        let event = state.pointer_up(vp, Vec2::new(900.0, 700.0)).unwrap();
        match event {
            DockUiEvent::Floated { panel, rect: got } => {
                assert_eq!(panel, p(1));
                assert_rect_close(
                    got,
                    rect(
                        880.0,
                        690.0,
                        880.0 + DEFAULT_FLOATING_WIDTH,
                        690.0 + DEFAULT_FLOATING_HEIGHT,
                    ),
                );
            }
            other => panic!("unexpected event {other:?}"),
        }
        assert_eq!(state.layout().floating().len(), 1);
    }

    #[test]
    fn clamp_keeps_oversized_floating_window_aligned_to_viewport_left_edge() {
        let mut layout = DockLayout::new();
        layout.open_panel(p(1)).unwrap();
        let start = rect(-50.0, 10.0, 950.0, 210.0);
        layout.float_panel(p(1), start).unwrap();
        let mut state = DockUiState::new(layout);
        let vp = rect(0.0, 0.0, 800.0, 600.0);
        state.pointer_down(vp, Vec2::new(10.0, 20.0)).unwrap();
        let moved = state.pointer_move(vp, Vec2::new(200.0, 20.0)).unwrap();
        match moved {
            DockUiEvent::MovedFloating { panel, rect: got } => {
                assert_eq!(panel, p(1));
                assert_rect_close(got, rect(0.0, 10.0, 1000.0, 210.0));
            }
            other => panic!("unexpected event {other:?}"),
        }
    }

    #[test]
    fn invalid_up_without_drag_and_invalid_drag_state_inputs_are_safe() {
        let mut state = two_leaf_state();
        let vp = viewport();
        assert_eq!(
            state.pointer_up(vp, Vec2::new(f32::NAN, 0.0)),
            Err(DockUiError::InvalidPoint)
        );
        assert_eq!(
            state.pointer_up(vp, Vec2::new(10.0, 10.0)).unwrap(),
            DockUiEvent::None
        );

        // Start a tab drag then force invalid viewport on move; drag state must remain.
        state.pointer_down(vp, Vec2::new(20.0, 10.0)).unwrap();
        let before = state.layout().to_json_str().unwrap();
        let bad_vp = rect(0.0, 0.0, 2.0, 2.0);
        assert!(matches!(
            state.pointer_move(bad_vp, Vec2::new(100.0, 100.0)),
            Err(DockUiError::Dock(LayoutError::InvalidGeometry))
        ));
        assert!(state.is_dragging());
        assert_eq!(before, state.layout().to_json_str().unwrap());
        state.cancel_drag().unwrap();
        assert!(!state.is_dragging());
    }

    #[test]
    fn deterministic_benchmark_smoke_build_draw_list_fold() {
        let mut layout = DockLayout::new();
        layout.open_panel(p(1)).unwrap();
        layout
            .split_leaf(p(1), SplitDir::Horizontal, 0.45, p(2))
            .unwrap();
        layout.open_panel(p(3)).unwrap();
        layout
            .split_leaf(p(2), SplitDir::Vertical, 0.35, p(4))
            .unwrap();
        layout.open_panel(p(5)).unwrap();
        layout
            .float_panel(p(5), rect(30.0, 40.0, 260.0, 220.0))
            .unwrap();
        let state = DockUiState::new(layout);
        let vp = rect(0.0, 0.0, 1024.0, 768.0);

        let checksum = |list: &UiDrawList| -> u64 {
            let mut acc: u64 = 0xcbf2_9ce4_8422_2325;
            for batch in &list.batches {
                acc = acc.wrapping_mul(1_099_511_628_211);
                acc ^= batch.vertices.len() as u64;
                acc = acc.wrapping_mul(1_099_511_628_211);
                acc ^= batch.indices.len() as u64;
                if let Some(scissor) = batch.scissor {
                    let r = scissor.rect();
                    for value in [r.min.x, r.min.y, r.max.x, r.max.y] {
                        acc ^= u64::from(value.to_bits());
                        acc = acc.wrapping_mul(1_099_511_628_211);
                    }
                }
                for vertex in &batch.vertices {
                    acc ^= u64::from(vertex.pos.x.to_bits());
                    acc = acc.wrapping_mul(1_099_511_628_211);
                    acc ^= u64::from(vertex.pos.y.to_bits());
                    acc = acc.wrapping_mul(1_099_511_628_211);
                    acc ^= u64::from(vertex.color.r);
                    acc ^= u64::from(vertex.color.g) << 8;
                    acc ^= u64::from(vertex.color.b) << 16;
                    acc ^= u64::from(vertex.color.a) << 24;
                }
            }
            acc
        };

        let mut fold: u64 = 0;
        let mut expected: Option<u64> = None;
        for _ in 0..64 {
            let list = state.build_draw_list(vp, 1.25).unwrap();
            list.validate().unwrap();
            let c = checksum(&list);
            match expected {
                Some(prev) => assert_eq!(prev, c),
                None => expected = Some(c),
            }
            fold = fold.wrapping_add(c).rotate_left(5) ^ c;
        }
        assert_eq!(
            expected,
            Some(checksum(&state.build_draw_list(vp, 1.25).unwrap()))
        );
        assert_ne!(fold, 0);
    }
}
