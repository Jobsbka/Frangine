//! Deterministic input recording and replay core (QA-001a).
//!
//! The module records per-frame [`InputSnapshot`] values into a versioned
//! [`ReplayRecording`], serializes recordings in canonical OGON
//! (`#!format "3tone.qa.replay"`, `#!schema "1"`), and replays them through
//! [`Replayer`] with deterministic clock/seek/progress semantics.
//!
//! `input::InputEvent` currently models keyboard keys, mouse buttons, cursor,
//! scroll and focus. Character/text and gamepad events are not part of the
//! input model yet; when they are added, [`ReplayInput`] and the OGON schema
//! must be extended with a new schema version. Every currently supported
//! `InputEvent` variant round-trips through [`ReplayInput`].
//!
//! JSON is intentionally rejected by the OGON codecs. All fallible operations
//! validate before mutating state: a failed `record_frame`, `push_frame`,
//! `seek`, `set_metadata` or parse leaves the receiver unchanged.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

use crate::input::{ButtonState, InputEvent, InputSnapshot, InputState, MAX_COORDINATE_ABS};
use crate::ogon::{OgonDocument, OgonError, OgonMetadata, OgonNode, OgonValue, OGON_VERSION};

/// Supported replay recording format version.
pub const REPLAY_VERSION: u32 = 1;
/// Canonical OGON format identifier for replay recordings.
pub const REPLAY_OGON_FORMAT: &str = "3tone.qa.replay";
/// Canonical OGON schema version for replay recordings.
pub const REPLAY_OGON_SCHEMA: &str = "1";
/// Maximum number of frames stored in one recording.
pub const MAX_REPLAY_FRAMES: usize = 65_536;
/// Maximum number of serialized inputs counted in one frame.
///
/// The count includes all six key/mouse code lists plus one slot for cursor and
/// one slot for scroll.
pub const MAX_REPLAY_INPUTS_PER_FRAME: usize = 8_192;
/// Maximum number of serialized inputs across all frames of one recording.
pub const MAX_REPLAY_TOTAL_INPUTS: usize = 1_000_000;
/// Maximum total recorded duration in seconds (24 hours).
pub const MAX_REPLAY_DURATION_SECONDS: f64 = 86_400.0;
/// Maximum single-frame delta time in seconds.
pub const MAX_FRAME_DT_SECONDS: f32 = 60.0;
/// Maximum UTF-8 byte length of the metadata title.
pub const MAX_REPLAY_TITLE_BYTES: usize = 256;
/// Maximum supported window width or height.
pub const MAX_REPLAY_WINDOW_DIMENSION: u32 = 16_384;
/// Maximum accepted OGON source/output size in bytes.
pub const MAX_REPLAY_SOURCE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum number of frame-level divergences stored in a diff report.
pub const MAX_REPLAY_DIFF_DETAILS: usize = 16;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const OGON_DATA_BLOCK_NAME: &str = "replay";
const OGON_DATA_KEYS: [&str; 3] = ["frames", "metadata", "version"];
const OGON_METADATA_KEYS: [&str; 2] = ["title", "window"];
const OGON_WINDOW_KEYS: [&str; 2] = ["height", "width"];
const OGON_FRAME_KEYS: [&str; 12] = [
    "cursor_x",
    "cursor_y",
    "dt_seconds",
    "focused",
    "keys_down",
    "keys_pressed",
    "keys_released",
    "mouse_buttons_down",
    "mouse_buttons_pressed",
    "mouse_buttons_released",
    "scroll_x",
    "scroll_y",
];

/// Category of replay limit that was exceeded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReplayLimit {
    /// Maximum frame count per recording.
    Frames,
    /// Maximum serialized inputs per frame.
    InputsPerFrame,
    /// Maximum serialized inputs across the recording.
    TotalInputs,
    /// Maximum total recording duration.
    Duration,
    /// Maximum single-frame delta time.
    DtSeconds,
    /// Maximum metadata/string byte length.
    StringBytes,
    /// Maximum window width/height.
    WindowDimension,
    /// Maximum OGON source/output byte length.
    SourceBytes,
}

impl fmt::Display for ReplayLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Frames => "frames",
            Self::InputsPerFrame => "inputs_per_frame",
            Self::TotalInputs => "total_inputs",
            Self::Duration => "duration",
            Self::DtSeconds => "dt_seconds",
            Self::StringBytes => "string_bytes",
            Self::WindowDimension => "window_dimension",
            Self::SourceBytes => "source_bytes",
        };
        f.write_str(name)
    }
}

/// Typed replay validation/playback/serialization error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReplayError {
    /// Recording format version or OGON schema is not supported.
    InvalidVersion {
        /// Version value encountered in the input.
        found: String,
        /// Version value expected by this implementation.
        expected: String,
    },
    /// Frame-level structural or parsed-value error.
    InvalidFrame {
        /// Zero-based frame index.
        index: usize,
        /// Human-readable reason.
        message: String,
    },
    /// A hard replay limit was exceeded.
    LimitExceeded {
        /// Category of the exceeded limit.
        kind: ReplayLimit,
        /// Human-readable details.
        detail: String,
    },
    /// A floating-point field was NaN or infinite.
    NonFinite {
        /// Name of the offending field.
        field: &'static str,
    },
    /// Invalid replay input/event value or argument.
    InvalidInput(String),
    /// Replay data ended unexpectedly while a value was still required.
    UnexpectedEof,
    /// Underlying strict OGON parser/serializer failure.
    Ogon(OgonError),
    /// A JSON document was supplied where strict OGON is required.
    JsonNotAllowed,
    /// OGON metadata/structure/value is not a valid replay document.
    InvalidOgon(String),
    /// Seek index is outside `0..=frame_count`.
    SeekOutOfBounds {
        /// Requested frame index.
        index: usize,
        /// Number of frames in the recording.
        frame_count: usize,
    },
    /// Replayed output differs from the recorded frame.
    PlaybackMismatch {
        /// Zero-based frame index where divergence was detected.
        frame_index: usize,
    },
    /// Two replay recordings differ.
    ReplayMismatch {
        /// Zero-based frame index where divergence was detected, or the common
        /// frame count when one recording is a shorter prefix.
        frame_index: usize,
        /// Human-readable divergence summary.
        message: String,
    },
}

impl fmt::Display for ReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidVersion { found, expected } => write!(
                f,
                "неподдерживаемая версия replay: {found} (ожидается {expected})"
            ),
            Self::InvalidFrame { index, message } => {
                write!(f, "ошибка кадра replay #{index}: {message}")
            }
            Self::LimitExceeded { kind, detail } => {
                write!(f, "превышен лимит replay ({kind}): {detail}")
            }
            Self::NonFinite { field } => {
                write!(f, "недопустимое нечисловое значение replay: {field}")
            }
            Self::InvalidInput(message) => write!(f, "некорректный ввод replay: {message}"),
            Self::UnexpectedEof => f.write_str("неожиданный конец данных replay"),
            Self::Ogon(source) => write!(f, "ошибка OGON replay: {source}"),
            Self::JsonNotAllowed => f.write_str("JSON запрещён для replay; ожидается строгий OGON"),
            Self::InvalidOgon(message) => write!(f, "некорректный OGON replay: {message}"),
            Self::SeekOutOfBounds { index, frame_count } => write!(
                f,
                "поиск replay за пределами записи: кадр {index}, всего кадров {frame_count}"
            ),
            Self::PlaybackMismatch { frame_index } => {
                write!(
                    f,
                    "воспроизведение replay расходится с записью в кадре {frame_index}"
                )
            }
            Self::ReplayMismatch {
                frame_index,
                message,
            } => {
                write!(
                    f,
                    "записи replay расходятся в кадре {frame_index}: {message}"
                )
            }
        }
    }
}

impl Error for ReplayError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Ogon(source) => Some(source),
            _ => None,
        }
    }
}

/// Serializable typed input event mirroring [`InputEvent`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ReplayInput {
    /// Keyboard key state change.
    Key {
        /// Platform key code.
        code: i32,
        /// New button state.
        state: ButtonState,
    },
    /// Mouse button state change.
    MouseButton {
        /// Platform mouse button code.
        code: i32,
        /// New button state.
        state: ButtonState,
    },
    /// Cursor moved to window coordinates.
    Cursor {
        /// Horizontal position.
        x: f64,
        /// Vertical position.
        y: f64,
    },
    /// Scroll wheel delta.
    Scroll {
        /// Horizontal scroll delta.
        x: f64,
        /// Vertical scroll delta.
        y: f64,
    },
    /// Window focus state changed.
    Focused {
        /// Whether the window gained focus.
        focused: bool,
    },
}

impl ReplayInput {
    /// Convert a native [`InputEvent`] into a validated replay event.
    ///
    /// Non-finite or out-of-range cursor/scroll coordinates are rejected with
    /// [`ReplayError::NonFinite`] / [`ReplayError::InvalidInput`] instead of
    /// being silently ignored as in `InputState`.
    pub fn from_input_event(event: InputEvent) -> Result<Self, ReplayError> {
        let converted = match event {
            InputEvent::Key { code, state } => Self::Key { code, state },
            InputEvent::MouseButton { code, state } => Self::MouseButton { code, state },
            InputEvent::Cursor { x, y } => Self::Cursor { x, y },
            InputEvent::Scroll { x, y } => Self::Scroll { x, y },
            InputEvent::Focused(focused) => Self::Focused { focused },
        };
        converted.validate()?;
        Ok(converted)
    }

    /// Convert a validated replay event back into a native [`InputEvent`].
    pub fn to_input_event(self) -> Result<InputEvent, ReplayError> {
        self.validate()?;
        Ok(match self {
            Self::Key { code, state } => InputEvent::Key { code, state },
            Self::MouseButton { code, state } => InputEvent::MouseButton { code, state },
            Self::Cursor { x, y } => InputEvent::Cursor { x, y },
            Self::Scroll { x, y } => InputEvent::Scroll { x, y },
            Self::Focused { focused } => InputEvent::Focused(focused),
        })
    }

    /// Validate this event's numeric fields.
    pub fn validate(&self) -> Result<(), ReplayError> {
        match self {
            Self::Key { .. } | Self::MouseButton { .. } | Self::Focused { .. } => Ok(()),
            Self::Cursor { x, y } => {
                validate_coordinate(*x, "cursor.x")?;
                validate_coordinate(*y, "cursor.y")
            }
            Self::Scroll { x, y } => {
                validate_coordinate(*x, "scroll.x")?;
                validate_coordinate(*y, "scroll.y")
            }
        }
    }

    /// Serialize this event into a strict typed OGON value.
    pub fn to_ogon_value(&self) -> Result<OgonValue, ReplayError> {
        self.validate()?;
        let mut object = BTreeMap::new();
        match self {
            Self::Key { code, state } => {
                object.insert("type".to_owned(), OgonValue::String("key".to_owned()));
                object.insert("code".to_owned(), OgonValue::Int(i64::from(*code)));
                object.insert(
                    "state".to_owned(),
                    OgonValue::String(button_state_name(*state).to_owned()),
                );
            }
            Self::MouseButton { code, state } => {
                object.insert(
                    "type".to_owned(),
                    OgonValue::String("mouse_button".to_owned()),
                );
                object.insert("code".to_owned(), OgonValue::Int(i64::from(*code)));
                object.insert(
                    "state".to_owned(),
                    OgonValue::String(button_state_name(*state).to_owned()),
                );
            }
            Self::Cursor { x, y } => {
                object.insert("type".to_owned(), OgonValue::String("cursor".to_owned()));
                object.insert("x".to_owned(), OgonValue::Float(*x));
                object.insert("y".to_owned(), OgonValue::Float(*y));
            }
            Self::Scroll { x, y } => {
                object.insert("type".to_owned(), OgonValue::String("scroll".to_owned()));
                object.insert("x".to_owned(), OgonValue::Float(*x));
                object.insert("y".to_owned(), OgonValue::Float(*y));
            }
            Self::Focused { focused } => {
                object.insert("type".to_owned(), OgonValue::String("focused".to_owned()));
                object.insert("focused".to_owned(), OgonValue::Bool(*focused));
            }
        }
        Ok(OgonValue::Object(object))
    }

    /// Parse a replay event from a strict typed OGON value.
    ///
    /// Unknown event types, unknown/missing fields and invalid values are
    /// rejected with [`ReplayError::InvalidInput`] / [`ReplayError::NonFinite`].
    pub fn from_ogon_value(value: &OgonValue) -> Result<Self, ReplayError> {
        let object = value.as_object().ok_or_else(|| {
            ReplayError::InvalidInput("replay input must be an OGON object".to_owned())
        })?;
        let type_value = object.get("type").ok_or_else(|| {
            ReplayError::InvalidInput("replay input is missing 'type'".to_owned())
        })?;
        let kind = type_value.as_str().ok_or_else(|| {
            ReplayError::InvalidInput("replay input 'type' must be a string".to_owned())
        })?;
        let event = match kind {
            "key" | "mouse_button" => {
                let allowed = ["code", "state", "type"];
                check_exact_object_keys(object, &allowed, "replay input")
                    .map_err(ReplayError::InvalidInput)?;
                let code = parse_i32_field(object, "code", "replay input")
                    .map_err(ReplayError::InvalidInput)?;
                let state = parse_button_state_field(object, "state", "replay input")
                    .map_err(ReplayError::InvalidInput)?;
                if kind == "key" {
                    Self::Key { code, state }
                } else {
                    Self::MouseButton { code, state }
                }
            }
            "cursor" | "scroll" => {
                let allowed = ["type", "x", "y"];
                check_exact_object_keys(object, &allowed, "replay input")
                    .map_err(ReplayError::InvalidInput)?;
                let x = parse_f64_field_loose(object, "x", "replay input")
                    .map_err(ReplayError::InvalidInput)?;
                let y = parse_f64_field_loose(object, "y", "replay input")
                    .map_err(ReplayError::InvalidInput)?;
                if kind == "cursor" {
                    Self::Cursor { x, y }
                } else {
                    Self::Scroll { x, y }
                }
            }
            "focused" => {
                let allowed = ["focused", "type"];
                check_exact_object_keys(object, &allowed, "replay input")
                    .map_err(ReplayError::InvalidInput)?;
                let focused = parse_bool_field(object, "focused", "replay input")
                    .map_err(ReplayError::InvalidInput)?;
                Self::Focused { focused }
            }
            other => {
                return Err(ReplayError::InvalidInput(format!(
                    "unknown replay input type {other:?}"
                )));
            }
        };
        event.validate()?;
        Ok(event)
    }

    /// Serialize this event to its canonical OGON value string.
    pub fn to_ogon_string(&self) -> Result<String, ReplayError> {
        self.to_ogon_value()?
            .to_ogon_string()
            .map_err(ReplayError::Ogon)
    }

    /// Parse a replay event from a canonical OGON value string.
    pub fn from_ogon_str(text: &str) -> Result<Self, ReplayError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(ReplayError::InvalidInput(
                "replay input OGON is empty".to_owned(),
            ));
        }
        let wrapped =
            format!("#!ogon version {OGON_VERSION}\n@ReplayInput \"value\" (value={trimmed})\n");
        let document = OgonDocument::parse(&wrapped).map_err(ReplayError::Ogon)?;
        validate_replay_input_document(&document)?;
        let node =
            document.graph.nodes.first().ok_or_else(|| {
                ReplayError::InvalidInput("replay input wrapper is empty".to_owned())
            })?;
        let value = node.get_attribute("value").ok_or_else(|| {
            ReplayError::InvalidInput("replay input wrapper is missing value".to_owned())
        })?;
        Self::from_ogon_value(value)
    }
}

/// Optional window dimensions captured with a recording.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReplayWindowSize {
    /// Window width in logical pixels.
    pub width: u32,
    /// Window height in logical pixels.
    pub height: u32,
}

impl ReplayWindowSize {
    /// Validate and construct window dimensions.
    pub fn new(width: u32, height: u32) -> Result<Self, ReplayError> {
        let size = Self { width, height };
        validate_window_size(size)?;
        Ok(size)
    }
}

/// Optional descriptive metadata attached to a recording.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ReplayMetadata {
    /// Recording title (UTF-8, NUL-free, bounded by [`MAX_REPLAY_TITLE_BYTES`]).
    pub title: String,
    /// Optional recorded window size.
    pub window_size: Option<ReplayWindowSize>,
}

impl ReplayMetadata {
    /// Construct metadata with a validated title and no window size.
    pub fn new(title: impl Into<String>) -> Result<Self, ReplayError> {
        let metadata = Self {
            title: title.into(),
            window_size: None,
        };
        metadata.validate()?;
        Ok(metadata)
    }

    /// Return a copy with validated window dimensions.
    pub fn with_window_size(mut self, size: ReplayWindowSize) -> Result<Self, ReplayError> {
        self.window_size = Some(size);
        self.validate()?;
        Ok(self)
    }

    /// Validate metadata fields against replay limits.
    pub fn validate(&self) -> Result<(), ReplayError> {
        if self.title.len() > MAX_REPLAY_TITLE_BYTES {
            return Err(ReplayError::LimitExceeded {
                kind: ReplayLimit::StringBytes,
                detail: format!(
                    "title is {} bytes, maximum is {MAX_REPLAY_TITLE_BYTES}",
                    self.title.len()
                ),
            });
        }
        if self.title.contains('\0') {
            return Err(ReplayError::InvalidInput(
                "metadata title must not contain NUL".to_owned(),
            ));
        }
        if let Some(window) = self.window_size {
            validate_window_size(window)?;
        }
        Ok(())
    }
}

/// One recorded frame: delta time plus the exact input snapshot of that frame.
#[derive(Clone, Debug, PartialEq)]
pub struct ReplayFrame {
    /// Frame delta time in seconds (`0.0..=MAX_FRAME_DT_SECONDS`, finite).
    pub dt_seconds: f32,
    /// Exact input snapshot observed for this frame.
    pub snapshot: InputSnapshot,
}

impl ReplayFrame {
    /// Validate and construct a frame from an owned snapshot.
    pub fn new(dt_seconds: f32, snapshot: InputSnapshot) -> Result<Self, ReplayError> {
        let frame = Self {
            dt_seconds,
            snapshot,
        };
        frame.validate()?;
        Ok(frame)
    }

    /// Validate and construct a frame from a borrowed snapshot.
    pub fn from_snapshot(dt_seconds: f32, snapshot: &InputSnapshot) -> Result<Self, ReplayError> {
        Self::new(dt_seconds, snapshot.clone())
    }

    /// Apply a raw event batch to a fresh [`InputState`] and capture its frame.
    ///
    /// Every event is validated through [`ReplayInput`] first, so invalid
    /// coordinates fail with typed errors instead of being silently ignored.
    pub fn from_input_events(dt_seconds: f32, events: &[InputEvent]) -> Result<Self, ReplayError> {
        let mut native = Vec::with_capacity(events.len());
        for event in events {
            let replay_input = ReplayInput::from_input_event(*event)?;
            native.push(replay_input.to_input_event()?);
        }
        let mut state = InputState::new();
        let snapshot = state
            .update_checked(native)
            .map_err(|error| ReplayError::InvalidInput(error.to_string()))?;
        Self::from_snapshot(dt_seconds, &snapshot)
    }

    /// Number of serialized inputs counted for this frame.
    ///
    /// Equals the sum of all six key/mouse code list lengths plus two constant
    /// slots for cursor and scroll.
    pub fn input_count(&self) -> usize {
        let mut count = 2usize;
        for len in [
            self.snapshot.keys_down.len(),
            self.snapshot.keys_pressed.len(),
            self.snapshot.keys_released.len(),
            self.snapshot.mouse_buttons_down.len(),
            self.snapshot.mouse_buttons_pressed.len(),
            self.snapshot.mouse_buttons_released.len(),
        ] {
            count = count.saturating_add(len);
        }
        count
    }

    /// Validate delta time and snapshot invariants.
    pub fn validate(&self) -> Result<(), ReplayError> {
        validate_dt(self.dt_seconds)?;
        validate_snapshot(&self.snapshot)?;
        if self.input_count() > MAX_REPLAY_INPUTS_PER_FRAME {
            return Err(ReplayError::LimitExceeded {
                kind: ReplayLimit::InputsPerFrame,
                detail: format!(
                    "frame has {} inputs, maximum is {MAX_REPLAY_INPUTS_PER_FRAME}",
                    self.input_count()
                ),
            });
        }
        Ok(())
    }
}

/// Versioned, deterministic input recording.
#[derive(Clone, Debug, PartialEq)]
pub struct ReplayRecording {
    version: u32,
    metadata: ReplayMetadata,
    frames: Vec<ReplayFrame>,
    total_inputs: usize,
    total_duration_seconds: f64,
}

impl Default for ReplayRecording {
    fn default() -> Self {
        Self::new()
    }
}

impl ReplayRecording {
    /// Create an empty recording with [`REPLAY_VERSION`] and default metadata.
    #[must_use]
    pub fn new() -> Self {
        Self {
            version: REPLAY_VERSION,
            metadata: ReplayMetadata::default(),
            frames: Vec::new(),
            total_inputs: 0,
            total_duration_seconds: 0.0,
        }
    }

    /// Build a validated recording from validated parts.
    ///
    /// This is the transactional constructor used by the OGON parser; all
    /// limits and frame invariants are checked before the value is returned.
    pub fn from_frames(
        version: u32,
        metadata: ReplayMetadata,
        frames: Vec<ReplayFrame>,
    ) -> Result<Self, ReplayError> {
        let (total_inputs, total_duration_seconds) =
            validate_recording_parts(version, &metadata, &frames)?;
        Ok(Self {
            version,
            metadata,
            frames,
            total_inputs,
            total_duration_seconds,
        })
    }

    /// Recording format version.
    #[must_use]
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Recording metadata.
    #[must_use]
    pub fn metadata(&self) -> &ReplayMetadata {
        &self.metadata
    }

    /// Replace metadata after validating it; on error metadata is unchanged.
    pub fn set_metadata(&mut self, metadata: ReplayMetadata) -> Result<(), ReplayError> {
        metadata.validate()?;
        self.metadata = metadata;
        Ok(())
    }

    /// Recorded frames in playback order.
    #[must_use]
    pub fn frames(&self) -> &[ReplayFrame] {
        &self.frames
    }

    /// Number of recorded frames.
    #[must_use]
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// Whether the recording has no frames.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Frame at `index`, if present.
    #[must_use]
    pub fn frame(&self, index: usize) -> Option<&ReplayFrame> {
        self.frames.get(index)
    }

    /// Total serialized input count across all frames.
    #[must_use]
    pub fn total_inputs(&self) -> usize {
        self.total_inputs
    }

    /// Total recorded duration in seconds.
    #[must_use]
    pub fn total_duration_seconds(&self) -> f64 {
        self.total_duration_seconds
    }

    /// Record one frame from a snapshot.
    ///
    /// Validation and all limits are checked before mutating the recording; on
    /// error the recording is unchanged.
    pub fn record_frame(
        &mut self,
        dt_seconds: f32,
        snapshot: &InputSnapshot,
    ) -> Result<(), ReplayError> {
        let frame = ReplayFrame::from_snapshot(dt_seconds, snapshot)?;
        self.push_frame(frame)
    }

    /// Append an already constructed frame, validating it and all limits.
    ///
    /// The recording is unchanged on error.
    pub fn push_frame(&mut self, frame: ReplayFrame) -> Result<(), ReplayError> {
        validate_frame_at(&frame, self.frames.len())?;
        if self.frames.len() >= MAX_REPLAY_FRAMES {
            return Err(ReplayError::LimitExceeded {
                kind: ReplayLimit::Frames,
                detail: format!("maximum frames per recording is {MAX_REPLAY_FRAMES}"),
            });
        }
        let new_total_inputs = self
            .total_inputs
            .checked_add(frame.input_count())
            .ok_or_else(|| ReplayError::LimitExceeded {
                kind: ReplayLimit::TotalInputs,
                detail: "total input count overflow".to_owned(),
            })?;
        if new_total_inputs > MAX_REPLAY_TOTAL_INPUTS {
            return Err(ReplayError::LimitExceeded {
                kind: ReplayLimit::TotalInputs,
                detail: format!(
                    "recording would have {new_total_inputs} inputs, maximum is {MAX_REPLAY_TOTAL_INPUTS}"
                ),
            });
        }
        let new_duration = self.total_duration_seconds + f64::from(frame.dt_seconds);
        if !new_duration.is_finite() || new_duration > MAX_REPLAY_DURATION_SECONDS {
            return Err(ReplayError::LimitExceeded {
                kind: ReplayLimit::Duration,
                detail: format!(
                    "recording duration would exceed {MAX_REPLAY_DURATION_SECONDS} seconds"
                ),
            });
        }
        self.frames.push(frame);
        self.total_inputs = new_total_inputs;
        self.total_duration_seconds = new_duration;
        Ok(())
    }

    /// Validate version, metadata, every frame and all aggregate limits.
    pub fn validate(&self) -> Result<(), ReplayError> {
        validate_recording_parts(self.version, &self.metadata, &self.frames)?;
        Ok(())
    }

    /// Deterministic FNV-1a 64-bit hash of the recording contents.
    ///
    /// The hash covers version, metadata, frame order, delta-time bits and all
    /// snapshot values (floats hashed by canonical IEEE-754 bits) with explicit
    /// length/option tags, so equal recordings produce equal hashes on every
    /// architecture.
    #[must_use]
    pub fn determinism_hash(&self) -> u64 {
        let mut hasher = Fnv1a64::new();
        hasher.write(b"3tone.qa.replay");
        hasher.write_u32(self.version);
        hasher.write_len(self.metadata.title.len());
        hasher.write(self.metadata.title.as_bytes());
        match self.metadata.window_size {
            Some(window) => {
                hasher.write_u8(1);
                hasher.write_u32(window.width);
                hasher.write_u32(window.height);
            }
            None => hasher.write_u8(0),
        }
        hasher.write_len(self.frames.len());
        for frame in &self.frames {
            hasher.write_u32(frame.dt_seconds.to_bits());
            let snapshot = &frame.snapshot;
            hash_code_list(&mut hasher, &snapshot.keys_down);
            hash_code_list(&mut hasher, &snapshot.keys_pressed);
            hash_code_list(&mut hasher, &snapshot.keys_released);
            hash_code_list(&mut hasher, &snapshot.mouse_buttons_down);
            hash_code_list(&mut hasher, &snapshot.mouse_buttons_pressed);
            hash_code_list(&mut hasher, &snapshot.mouse_buttons_released);
            hasher.write_u64(snapshot.cursor.0.to_bits());
            hasher.write_u64(snapshot.cursor.1.to_bits());
            hasher.write_u64(snapshot.scroll_delta.0.to_bits());
            hasher.write_u64(snapshot.scroll_delta.1.to_bits());
            hasher.write_u8(u8::from(snapshot.focused));
        }
        hasher.finish()
    }

    /// Replay the recording from the beginning and verify it matches itself.
    ///
    /// Returns [`ReplayError::PlaybackMismatch`] if any replayed frame differs
    /// from the stored frame, and [`ReplayError::UnexpectedEof`] if playback
    /// ends early.
    pub fn verify_playback(&self) -> Result<(), ReplayError> {
        self.validate()?;
        let mut replayer = Replayer::new(self.clone())?;
        for index in 0..self.frames.len() {
            let expected = self
                .frames
                .get(index)
                .ok_or_else(|| ReplayError::InvalidFrame {
                    index,
                    message: "missing expected frame".to_owned(),
                })?;
            let Some(actual) = replayer.next_frame()? else {
                return Err(ReplayError::UnexpectedEof);
            };
            if actual != expected {
                return Err(ReplayError::PlaybackMismatch { frame_index: index });
            }
        }
        if replayer.next_frame()?.is_some() {
            return Err(ReplayError::PlaybackMismatch {
                frame_index: self.frames.len(),
            });
        }
        if replayer.recording().determinism_hash() != self.determinism_hash() {
            return Err(ReplayError::PlaybackMismatch { frame_index: 0 });
        }
        Ok(())
    }

    /// Serialize the recording into a strict OGON document.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, ReplayError> {
        self.validate()?;
        let mut custom = BTreeMap::new();
        custom.insert("format".to_owned(), REPLAY_OGON_FORMAT.to_owned());
        custom.insert("schema".to_owned(), REPLAY_OGON_SCHEMA.to_owned());
        let metadata = OgonMetadata {
            version: Some(OGON_VERSION.to_owned()),
            author: None,
            description: None,
            custom,
        };
        let mut document = OgonDocument::new();
        document.metadata = metadata;

        let mut meta_object = BTreeMap::new();
        meta_object.insert(
            "title".to_owned(),
            OgonValue::String(self.metadata.title.clone()),
        );
        let window_value = match self.metadata.window_size {
            Some(window) => {
                let mut window_object = BTreeMap::new();
                window_object.insert("width".to_owned(), OgonValue::Int(i64::from(window.width)));
                window_object.insert(
                    "height".to_owned(),
                    OgonValue::Int(i64::from(window.height)),
                );
                OgonValue::Object(window_object)
            }
            None => OgonValue::Null,
        };
        meta_object.insert("window".to_owned(), window_value);

        let mut frame_values = Vec::with_capacity(self.frames.len());
        for frame in &self.frames {
            frame_values.push(frame_to_ogon_value(frame));
        }
        let mut root = BTreeMap::new();
        root.insert(
            "version".to_owned(),
            OgonValue::Int(i64::from(self.version)),
        );
        root.insert("metadata".to_owned(), OgonValue::Object(meta_object));
        root.insert("frames".to_owned(), OgonValue::Array(frame_values));
        document
            .graph
            .insert_data_block(OGON_DATA_BLOCK_NAME, OgonValue::Object(root))
            .map_err(ReplayError::Ogon)?;
        Ok(document)
    }

    /// Serialize the recording to a canonical OGON string.
    pub fn to_ogon_string(&self) -> Result<String, ReplayError> {
        let document = self.to_ogon_document()?;
        let text = document.to_ogon().map_err(ReplayError::Ogon)?;
        if text.len() > MAX_REPLAY_SOURCE_BYTES {
            return Err(ReplayError::LimitExceeded {
                kind: ReplayLimit::SourceBytes,
                detail: format!(
                    "serialized replay is {} bytes, maximum is {MAX_REPLAY_SOURCE_BYTES}",
                    text.len()
                ),
            });
        }
        Ok(text)
    }

    /// Parse a recording from a strict OGON document.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, ReplayError> {
        validate_ogon_metadata(&document.metadata)?;
        if !document.schemas.is_empty() {
            return Err(ReplayError::InvalidOgon(
                "replay OGON document must not contain schemas".to_owned(),
            ));
        }
        if !document.graph.nodes.is_empty()
            || !document.graph.edges.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(ReplayError::InvalidOgon(
                "replay OGON document must contain only the replay data block".to_owned(),
            ));
        }
        if document.graph.data_blocks.len() != 1 {
            return Err(ReplayError::InvalidOgon(format!(
                "replay OGON document must contain exactly one data block, got {}",
                document.graph.data_blocks.len()
            )));
        }
        let block = document
            .graph
            .data_blocks
            .get(OGON_DATA_BLOCK_NAME)
            .ok_or_else(|| {
                ReplayError::InvalidOgon(format!(
                    "replay OGON document is missing data block {OGON_DATA_BLOCK_NAME:?}"
                ))
            })?;
        let root = block.as_object().ok_or_else(|| {
            ReplayError::InvalidOgon("replay data block must be an object".to_owned())
        })?;
        check_exact_object_keys(root, &OGON_DATA_KEYS, "replay data")
            .map_err(ReplayError::InvalidOgon)?;

        let version_value = root.get("version").ok_or_else(|| {
            ReplayError::InvalidOgon("replay data is missing 'version'".to_owned())
        })?;
        let version_int = version_value.as_int().ok_or_else(|| {
            ReplayError::InvalidOgon("replay 'version' must be an integer".to_owned())
        })?;
        if version_int <= 0 || version_int > i64::from(u32::MAX) {
            return Err(ReplayError::InvalidVersion {
                found: version_int.to_string(),
                expected: REPLAY_VERSION.to_string(),
            });
        }
        let version = u32::try_from(version_int).map_err(|_| ReplayError::InvalidVersion {
            found: version_int.to_string(),
            expected: REPLAY_VERSION.to_string(),
        })?;
        if version != REPLAY_VERSION {
            return Err(ReplayError::InvalidVersion {
                found: version.to_string(),
                expected: REPLAY_VERSION.to_string(),
            });
        }

        let metadata_value = root.get("metadata").ok_or_else(|| {
            ReplayError::InvalidOgon("replay data is missing 'metadata'".to_owned())
        })?;
        let metadata = parse_ogon_metadata(metadata_value)?;

        let frames_value = root.get("frames").ok_or_else(|| {
            ReplayError::InvalidOgon("replay data is missing 'frames'".to_owned())
        })?;
        let frames_array = frames_value.as_array().ok_or_else(|| {
            ReplayError::InvalidOgon("replay 'frames' must be an array".to_owned())
        })?;
        if frames_array.len() > MAX_REPLAY_FRAMES {
            return Err(ReplayError::LimitExceeded {
                kind: ReplayLimit::Frames,
                detail: format!(
                    "replay has {} frames, maximum is {MAX_REPLAY_FRAMES}",
                    frames_array.len()
                ),
            });
        }
        let mut frames = Vec::with_capacity(frames_array.len());
        for (index, value) in frames_array.iter().enumerate() {
            frames.push(parse_ogon_frame(value, index)?);
        }
        Self::from_frames(version, metadata, frames)
    }

    /// Parse a recording from a canonical OGON string.
    ///
    /// JSON input, empty input, unsupported schemas, malformed OGON and any
    /// unknown/missing/invalid fields are rejected with typed errors.
    pub fn from_ogon_str(text: &str) -> Result<Self, ReplayError> {
        if text.len() > MAX_REPLAY_SOURCE_BYTES {
            return Err(ReplayError::LimitExceeded {
                kind: ReplayLimit::SourceBytes,
                detail: format!(
                    "replay OGON source is {} bytes, maximum is {MAX_REPLAY_SOURCE_BYTES}",
                    text.len()
                ),
            });
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(ReplayError::InvalidOgon("replay OGON is empty".to_owned()));
        }
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            return Err(ReplayError::JsonNotAllowed);
        }
        let document = OgonDocument::parse(text).map_err(ReplayError::Ogon)?;
        Self::from_ogon_document(&document)
    }
}

/// Deterministic replay cursor over an immutable [`ReplayRecording`].
#[derive(Clone, Debug, PartialEq)]
pub struct Replayer {
    recording: ReplayRecording,
    next_index: usize,
    elapsed_seconds: f64,
    clock_seconds: f64,
}

impl Replayer {
    /// Create a replayer after validating the recording.
    pub fn new(recording: ReplayRecording) -> Result<Self, ReplayError> {
        recording.validate()?;
        Ok(Self {
            recording,
            next_index: 0,
            elapsed_seconds: 0.0,
            clock_seconds: 0.0,
        })
    }

    /// Recording being replayed.
    #[must_use]
    pub fn recording(&self) -> &ReplayRecording {
        &self.recording
    }

    /// Number of frames in the recording.
    #[must_use]
    pub fn len(&self) -> usize {
        self.recording.frames.len()
    }

    /// Whether the recording has no frames.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.recording.frames.is_empty()
    }

    /// Index of the next frame to return.
    #[must_use]
    pub fn position(&self) -> usize {
        self.next_index
    }

    /// Whether all frames have been consumed.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.next_index >= self.recording.frames.len()
    }

    /// Fraction of consumed frames in `0.0..=1.0`.
    ///
    /// An empty recording reports `0.0`.
    #[must_use]
    pub fn progress(&self) -> f64 {
        let total = self.recording.frames.len();
        if total == 0 {
            0.0
        } else {
            self.next_index as f64 / total as f64
        }
    }

    /// Sum of delta times of the frames consumed so far.
    #[must_use]
    pub fn elapsed_seconds(&self) -> f64 {
        self.elapsed_seconds
    }

    /// Return the next frame in sequence regardless of playback clock.
    pub fn next_frame(&mut self) -> Result<Option<&ReplayFrame>, ReplayError> {
        if self.next_index >= self.recording.frames.len() {
            return Ok(None);
        }
        let index = self.next_index;
        let Some(frame) = self.recording.frames.get(index) else {
            return Ok(None);
        };
        let new_elapsed = self.elapsed_seconds + f64::from(frame.dt_seconds);
        if !new_elapsed.is_finite() {
            return Err(ReplayError::LimitExceeded {
                kind: ReplayLimit::Duration,
                detail: "replay elapsed time is not finite".to_owned(),
            });
        }
        self.next_index = index.saturating_add(1);
        self.elapsed_seconds = new_elapsed;
        Ok(self.recording.frames.get(index))
    }

    /// Advance the playback clock by `dt_seconds` and return the next due frame.
    ///
    /// A frame becomes due when its start time (the sum of previous frame
    /// deltas) is less than or equal to the playback clock. At most one frame
    /// is returned per call; call again to drain additional due zero-duration
    /// frames. Negative deltas are rejected with [`ReplayError::InvalidInput`],
    /// non-finite deltas with [`ReplayError::NonFinite`].
    pub fn advance(&mut self, dt_seconds: f64) -> Result<Option<&ReplayFrame>, ReplayError> {
        if !dt_seconds.is_finite() {
            return Err(ReplayError::NonFinite {
                field: "advance.dt_seconds",
            });
        }
        if dt_seconds < 0.0 {
            return Err(ReplayError::InvalidInput(
                "advance dt_seconds must be non-negative".to_owned(),
            ));
        }
        if dt_seconds > MAX_REPLAY_DURATION_SECONDS {
            return Err(ReplayError::LimitExceeded {
                kind: ReplayLimit::Duration,
                detail: format!("advance dt_seconds exceeds {MAX_REPLAY_DURATION_SECONDS} seconds"),
            });
        }
        let new_clock = self.clock_seconds + dt_seconds;
        if !new_clock.is_finite() {
            return Err(ReplayError::LimitExceeded {
                kind: ReplayLimit::Duration,
                detail: "replay playback clock is not finite".to_owned(),
            });
        }
        self.clock_seconds = new_clock;
        if self.next_index >= self.recording.frames.len() {
            return Ok(None);
        }
        if self.elapsed_seconds <= self.clock_seconds {
            self.next_frame()
        } else {
            Ok(None)
        }
    }

    /// Move the cursor to `frame_index` (`0..=len`) and synchronize the clock.
    ///
    /// On an out-of-range index the replayer is unchanged.
    pub fn seek(&mut self, frame_index: usize) -> Result<(), ReplayError> {
        let total = self.recording.frames.len();
        if frame_index > total {
            return Err(ReplayError::SeekOutOfBounds {
                index: frame_index,
                frame_count: total,
            });
        }
        let mut elapsed = 0.0_f64;
        for frame in self.recording.frames.iter().take(frame_index) {
            elapsed += f64::from(frame.dt_seconds);
            if !elapsed.is_finite() {
                return Err(ReplayError::LimitExceeded {
                    kind: ReplayLimit::Duration,
                    detail: "replay seek elapsed time is not finite".to_owned(),
                });
            }
        }
        self.next_index = frame_index;
        self.elapsed_seconds = elapsed;
        self.clock_seconds = elapsed;
        Ok(())
    }

    /// Reset playback to the beginning (clock and elapsed time to zero).
    pub fn reset(&mut self) {
        self.next_index = 0;
        self.elapsed_seconds = 0.0;
        self.clock_seconds = 0.0;
    }
}

// ---------------------------------------------------------------------------
// Replay diff / comparison (QA-001d)
// ---------------------------------------------------------------------------

/// Which side of a replay comparison is missing a frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReplayDiffSide {
    /// The left/first recording.
    Left,
    /// The right/second recording.
    Right,
}

impl fmt::Display for ReplayDiffSide {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Left => f.write_str("left"),
            Self::Right => f.write_str("right"),
        }
    }
}

/// Kind of a frame-level replay difference.
#[derive(Clone, Debug, PartialEq)]
pub enum ReplayFrameDiffKind {
    /// Frame delta time differs.
    DtMismatch {
        /// Delta time in the left recording.
        left: f32,
        /// Delta time in the right recording.
        right: f32,
    },
    /// Serialized input count differs.
    InputCountMismatch {
        /// Input count in the left recording.
        left: usize,
        /// Input count in the right recording.
        right: usize,
    },
    /// A specific snapshot field differs.
    SnapshotMismatch {
        /// Stable field name.
        field: &'static str,
    },
    /// One recording has no frame at this index.
    MissingFrame {
        /// Which side is missing the frame.
        missing_side: ReplayDiffSide,
    },
}

/// One reported frame-level difference.
#[derive(Clone, Debug, PartialEq)]
pub struct ReplayFrameDiff {
    /// Zero-based frame index.
    pub frame_index: usize,
    /// Difference kind.
    pub kind: ReplayFrameDiffKind,
}

impl ReplayFrameDiff {
    fn reason_text(&self) -> String {
        match &self.kind {
            ReplayFrameDiffKind::DtMismatch { left, right } => {
                format!("dt mismatch ({left} != {right})")
            }
            ReplayFrameDiffKind::InputCountMismatch { left, right } => {
                format!("input count mismatch ({left} != {right})")
            }
            ReplayFrameDiffKind::SnapshotMismatch { field } => {
                format!("snapshot mismatch ({field})")
            }
            ReplayFrameDiffKind::MissingFrame { missing_side } => {
                format!("missing frame on {missing_side}")
            }
        }
    }
}

/// Bounded deterministic diff report between two replay recordings.
#[derive(Clone, Debug, PartialEq)]
pub struct ReplayDiff {
    /// Number of frames in the left recording.
    pub frames_left: usize,
    /// Number of frames in the right recording.
    pub frames_right: usize,
    /// Number of frame indices present in both recordings.
    pub common_frames: usize,
    /// Total duration of the left recording in seconds.
    pub total_duration_left: f64,
    /// Total duration of the right recording in seconds.
    pub total_duration_right: f64,
    /// Determinism hash of the left recording.
    pub hash_left: u64,
    /// Determinism hash of the right recording.
    pub hash_right: u64,
    /// Total number of divergent frames found (may exceed stored details).
    pub divergence_count: usize,
    /// First divergent frame, if any.
    pub first_divergence: Option<ReplayFrameDiff>,
    /// Bounded list of first divergences (at most [`MAX_REPLAY_DIFF_DETAILS`]).
    pub divergences: Vec<ReplayFrameDiff>,
}

impl ReplayDiff {
    /// Whether both recordings are identical by frame and metadata content.
    #[must_use]
    pub fn is_identical(&self) -> bool {
        self.divergence_count == 0
            && self.frames_left == self.frames_right
            && self.hash_left == self.hash_right
    }

    /// First divergent frame, if any.
    #[must_use]
    pub fn first_divergence(&self) -> Option<&ReplayFrameDiff> {
        self.first_divergence.as_ref()
    }

    /// Human-readable deterministic summary for CLI/UI/tests.
    #[must_use]
    pub fn summary_string(&self) -> String {
        if self.is_identical() {
            return format!(
                "replay identical: frames={}, duration={:.6}s, hash={:016x}",
                self.frames_left, self.total_duration_left, self.hash_left
            );
        }
        let mut out = format!(
            "replay diff: left_frames={}, right_frames={}, common_frames={}, divergences={}, hash_left={:016x}, hash_right={:016x}, duration_delta={:.6}s",
            self.frames_left,
            self.frames_right,
            self.common_frames,
            self.divergence_count,
            self.hash_left,
            self.hash_right,
            self.total_duration_right - self.total_duration_left,
        );
        if let Some(first) = &self.first_divergence {
            out.push_str("; first=#");
            out.push_str(&first.frame_index.to_string());
            out.push(' ');
            out.push_str(&first.reason_text());
        } else if self.hash_left != self.hash_right {
            out.push_str("; metadata/hash mismatch");
        }
        out
    }
}

impl ReplayRecording {
    /// Compare two recordings exactly (bitwise/field equality after validation).
    ///
    /// Both recordings are validated first. The comparison is deterministic and
    /// reports the first and up to [`MAX_REPLAY_DIFF_DETAILS`] divergent frames.
    pub fn diff(&self, other: &Self) -> Result<ReplayDiff, ReplayError> {
        self.diff_with_tolerance(other, 0.0, 0.0)
    }

    /// Compare two recordings exactly (alias for [`Self::diff`]).
    pub fn diff_exact(&self, other: &Self) -> Result<ReplayDiff, ReplayError> {
        self.diff(other)
    }

    /// Compare two recordings with per-field tolerances.
    ///
    /// `dt_eps` applies to frame delta times (`f32`, seconds) and `coord_eps`
    /// applies to cursor/scroll coordinates (`f64`). Both tolerances must be
    /// finite and non-negative. Both recordings are validated before comparison.
    pub fn diff_with_tolerance(
        &self,
        other: &Self,
        dt_eps: f32,
        coord_eps: f64,
    ) -> Result<ReplayDiff, ReplayError> {
        validate_tolerance(dt_eps, "dt_eps")?;
        validate_tolerance_f64(coord_eps, "coord_eps")?;
        self.validate()?;
        other.validate()?;

        let frames_left = self.frames.len();
        let frames_right = other.frames.len();
        let common_frames = if frames_left < frames_right {
            frames_left
        } else {
            frames_right
        };
        let mut divergence_count: usize = 0;
        let mut first_divergence: Option<ReplayFrameDiff> = None;
        let mut divergences: Vec<ReplayFrameDiff> = Vec::new();

        for index in 0..common_frames {
            let Some(left) = self.frames.get(index) else {
                break;
            };
            let Some(right) = other.frames.get(index) else {
                break;
            };
            if let Some(kind) = diff_frames(left, right, dt_eps, coord_eps) {
                divergence_count = divergence_count.saturating_add(1);
                let diff = ReplayFrameDiff {
                    frame_index: index,
                    kind,
                };
                if first_divergence.is_none() {
                    first_divergence = Some(diff.clone());
                }
                if divergences.len() < MAX_REPLAY_DIFF_DETAILS {
                    divergences.push(diff);
                }
            }
        }

        if frames_left != frames_right {
            let (missing_side, start, end) = if frames_left < frames_right {
                (ReplayDiffSide::Left, frames_left, frames_right)
            } else {
                (ReplayDiffSide::Right, frames_right, frames_left)
            };
            let missing = end.saturating_sub(start);
            divergence_count = divergence_count.saturating_add(missing);
            let mut index = start;
            while index < end && divergences.len() < MAX_REPLAY_DIFF_DETAILS {
                let diff = ReplayFrameDiff {
                    frame_index: index,
                    kind: ReplayFrameDiffKind::MissingFrame { missing_side },
                };
                if first_divergence.is_none() {
                    first_divergence = Some(diff.clone());
                }
                divergences.push(diff);
                index = index.saturating_add(1);
            }
            if first_divergence.is_none() && missing > 0 {
                first_divergence = Some(ReplayFrameDiff {
                    frame_index: start,
                    kind: ReplayFrameDiffKind::MissingFrame { missing_side },
                });
            }
        }

        Ok(ReplayDiff {
            frames_left,
            frames_right,
            common_frames,
            total_duration_left: self.total_duration_seconds,
            total_duration_right: other.total_duration_seconds,
            hash_left: self.determinism_hash(),
            hash_right: other.determinism_hash(),
            divergence_count,
            first_divergence,
            divergences,
        })
    }

    /// Verify that two recordings are equivalent; returns a typed mismatch error.
    ///
    /// Equivalence requires identical frame count, identical frame content
    /// (exact comparison) and identical determinism hash.
    pub fn verify_equivalent(&self, other: &Self) -> Result<(), ReplayError> {
        let diff = self.diff(other)?;
        if diff.is_identical() {
            return Ok(());
        }
        let frame_index = diff
            .first_divergence
            .as_ref()
            .map_or(diff.common_frames, |item| item.frame_index);
        let message = if let Some(first) = diff.first_divergence.as_ref() {
            first.reason_text()
        } else if diff.hash_left != diff.hash_right {
            "metadata/hash mismatch".to_owned()
        } else {
            "recordings differ".to_owned()
        };
        Err(ReplayError::ReplayMismatch {
            frame_index,
            message,
        })
    }

    /// Copy a bounded frame subrange into a new recording with the same metadata.
    ///
    /// The range is `[start_frame, start_frame + count)` within the existing
    /// frame list. The resulting recording is validated before return.
    pub fn subrange(&self, start_frame: usize, count: usize) -> Result<Self, ReplayError> {
        self.validate()?;
        let end = start_frame
            .checked_add(count)
            .ok_or_else(|| ReplayError::InvalidInput("subrange end overflows usize".to_owned()))?;
        if end > self.frames.len() {
            return Err(ReplayError::InvalidInput(format!(
                "subrange [{start_frame}..{end}) is outside recording length {}",
                self.frames.len()
            )));
        }
        let mut frames = Vec::with_capacity(count);
        for frame in self.frames.iter().skip(start_frame).take(count) {
            frames.push(frame.clone());
        }
        Self::from_frames(self.version, self.metadata.clone(), frames)
    }
}

fn validate_tolerance(value: f32, field: &'static str) -> Result<(), ReplayError> {
    if !value.is_finite() {
        return Err(ReplayError::NonFinite { field });
    }
    if value < 0.0 {
        return Err(ReplayError::InvalidInput(format!(
            "{field} must be non-negative"
        )));
    }
    Ok(())
}

fn validate_tolerance_f64(value: f64, field: &'static str) -> Result<(), ReplayError> {
    if !value.is_finite() {
        return Err(ReplayError::NonFinite { field });
    }
    if value < 0.0 {
        return Err(ReplayError::InvalidInput(format!(
            "{field} must be non-negative"
        )));
    }
    Ok(())
}

fn diff_frames(
    left: &ReplayFrame,
    right: &ReplayFrame,
    dt_eps: f32,
    coord_eps: f64,
) -> Option<ReplayFrameDiffKind> {
    if !dt_eq(left.dt_seconds, right.dt_seconds, dt_eps) {
        return Some(ReplayFrameDiffKind::DtMismatch {
            left: left.dt_seconds,
            right: right.dt_seconds,
        });
    }
    let left_inputs = left.input_count();
    let right_inputs = right.input_count();
    if left_inputs != right_inputs {
        return Some(ReplayFrameDiffKind::InputCountMismatch {
            left: left_inputs,
            right: right_inputs,
        });
    }
    if left.snapshot.keys_down != right.snapshot.keys_down {
        return Some(ReplayFrameDiffKind::SnapshotMismatch { field: "keys_down" });
    }
    if left.snapshot.keys_pressed != right.snapshot.keys_pressed {
        return Some(ReplayFrameDiffKind::SnapshotMismatch {
            field: "keys_pressed",
        });
    }
    if left.snapshot.keys_released != right.snapshot.keys_released {
        return Some(ReplayFrameDiffKind::SnapshotMismatch {
            field: "keys_released",
        });
    }
    if left.snapshot.mouse_buttons_down != right.snapshot.mouse_buttons_down {
        return Some(ReplayFrameDiffKind::SnapshotMismatch {
            field: "mouse_buttons_down",
        });
    }
    if left.snapshot.mouse_buttons_pressed != right.snapshot.mouse_buttons_pressed {
        return Some(ReplayFrameDiffKind::SnapshotMismatch {
            field: "mouse_buttons_pressed",
        });
    }
    if left.snapshot.mouse_buttons_released != right.snapshot.mouse_buttons_released {
        return Some(ReplayFrameDiffKind::SnapshotMismatch {
            field: "mouse_buttons_released",
        });
    }
    if !coord_eq(left.snapshot.cursor.0, right.snapshot.cursor.0, coord_eps)
        || !coord_eq(left.snapshot.cursor.1, right.snapshot.cursor.1, coord_eps)
    {
        return Some(ReplayFrameDiffKind::SnapshotMismatch { field: "cursor" });
    }
    if !coord_eq(
        left.snapshot.scroll_delta.0,
        right.snapshot.scroll_delta.0,
        coord_eps,
    ) || !coord_eq(
        left.snapshot.scroll_delta.1,
        right.snapshot.scroll_delta.1,
        coord_eps,
    ) {
        return Some(ReplayFrameDiffKind::SnapshotMismatch {
            field: "scroll_delta",
        });
    }
    if left.snapshot.focused != right.snapshot.focused {
        return Some(ReplayFrameDiffKind::SnapshotMismatch { field: "focused" });
    }
    None
}

fn dt_eq(left: f32, right: f32, eps: f32) -> bool {
    if left == right {
        return true;
    }
    if eps == 0.0 {
        return false;
    }
    let diff = (left - right).abs();
    diff <= eps
}

fn coord_eq(left: f64, right: f64, eps: f64) -> bool {
    if left == right {
        return true;
    }
    if eps == 0.0 {
        return false;
    }
    let diff = (left - right).abs();
    diff <= eps
}

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------

fn validate_coordinate(value: f64, field: &'static str) -> Result<(), ReplayError> {
    if !value.is_finite() {
        return Err(ReplayError::NonFinite { field });
    }
    if value.abs() > MAX_COORDINATE_ABS {
        return Err(ReplayError::InvalidInput(format!(
            "{field}: coordinate {value} is outside ±{MAX_COORDINATE_ABS}"
        )));
    }
    Ok(())
}

fn validate_dt(dt_seconds: f32) -> Result<(), ReplayError> {
    if !dt_seconds.is_finite() {
        return Err(ReplayError::NonFinite {
            field: "dt_seconds",
        });
    }
    if dt_seconds < 0.0 {
        return Err(ReplayError::InvalidInput(
            "dt_seconds must be non-negative".to_owned(),
        ));
    }
    if dt_seconds > MAX_FRAME_DT_SECONDS {
        return Err(ReplayError::LimitExceeded {
            kind: ReplayLimit::DtSeconds,
            detail: format!("dt_seconds {dt_seconds} exceeds maximum {MAX_FRAME_DT_SECONDS}"),
        });
    }
    Ok(())
}

fn validate_window_size(window: ReplayWindowSize) -> Result<(), ReplayError> {
    if window.width == 0 || window.height == 0 {
        return Err(ReplayError::InvalidInput(
            "window dimensions must be positive".to_owned(),
        ));
    }
    if window.width > MAX_REPLAY_WINDOW_DIMENSION || window.height > MAX_REPLAY_WINDOW_DIMENSION {
        return Err(ReplayError::LimitExceeded {
            kind: ReplayLimit::WindowDimension,
            detail: format!(
                "window {}x{} exceeds maximum {MAX_REPLAY_WINDOW_DIMENSION}",
                window.width, window.height
            ),
        });
    }
    Ok(())
}

fn validate_snapshot(snapshot: &InputSnapshot) -> Result<(), ReplayError> {
    validate_coordinate(snapshot.cursor.0, "cursor.x")?;
    validate_coordinate(snapshot.cursor.1, "cursor.y")?;
    validate_coordinate(snapshot.scroll_delta.0, "scroll.x")?;
    validate_coordinate(snapshot.scroll_delta.1, "scroll.y")?;
    validate_strictly_sorted(&snapshot.keys_down, "keys_down")?;
    validate_strictly_sorted(&snapshot.mouse_buttons_down, "mouse_buttons_down")?;
    validate_unique_codes(&snapshot.keys_pressed, "keys_pressed")?;
    validate_unique_codes(&snapshot.keys_released, "keys_released")?;
    validate_unique_codes(&snapshot.mouse_buttons_pressed, "mouse_buttons_pressed")?;
    validate_unique_codes(&snapshot.mouse_buttons_released, "mouse_buttons_released")?;
    Ok(())
}

fn validate_strictly_sorted(values: &[i32], field: &str) -> Result<(), ReplayError> {
    let mut previous: Option<i32> = None;
    for &value in values {
        if let Some(prev) = previous {
            if value <= prev {
                return Err(ReplayError::InvalidInput(format!(
                    "{field} must be strictly sorted and duplicate-free"
                )));
            }
        }
        previous = Some(value);
    }
    Ok(())
}

fn validate_unique_codes(values: &[i32], field: &str) -> Result<(), ReplayError> {
    let mut seen = BTreeSet::new();
    for &value in values {
        if !seen.insert(value) {
            return Err(ReplayError::InvalidInput(format!(
                "{field} contains duplicate code {value}"
            )));
        }
    }
    Ok(())
}

fn validate_frame_at(frame: &ReplayFrame, index: usize) -> Result<(), ReplayError> {
    match frame.validate() {
        Ok(()) => Ok(()),
        Err(ReplayError::NonFinite { field }) => Err(ReplayError::NonFinite { field }),
        Err(ReplayError::LimitExceeded { kind, detail }) => {
            Err(ReplayError::LimitExceeded { kind, detail })
        }
        Err(other) => Err(ReplayError::InvalidFrame {
            index,
            message: other.to_string(),
        }),
    }
}

fn validate_recording_parts(
    version: u32,
    metadata: &ReplayMetadata,
    frames: &[ReplayFrame],
) -> Result<(usize, f64), ReplayError> {
    if version != REPLAY_VERSION {
        return Err(ReplayError::InvalidVersion {
            found: version.to_string(),
            expected: REPLAY_VERSION.to_string(),
        });
    }
    metadata.validate()?;
    if frames.len() > MAX_REPLAY_FRAMES {
        return Err(ReplayError::LimitExceeded {
            kind: ReplayLimit::Frames,
            detail: format!(
                "recording has {} frames, maximum is {MAX_REPLAY_FRAMES}",
                frames.len()
            ),
        });
    }
    let mut total_inputs = 0usize;
    let mut total_duration = 0.0_f64;
    for (index, frame) in frames.iter().enumerate() {
        validate_frame_at(frame, index)?;
        total_inputs = total_inputs
            .checked_add(frame.input_count())
            .ok_or_else(|| ReplayError::LimitExceeded {
                kind: ReplayLimit::TotalInputs,
                detail: "total input count overflow".to_owned(),
            })?;
        if total_inputs > MAX_REPLAY_TOTAL_INPUTS {
            return Err(ReplayError::LimitExceeded {
                kind: ReplayLimit::TotalInputs,
                detail: format!(
                    "recording has {total_inputs} inputs, maximum is {MAX_REPLAY_TOTAL_INPUTS}"
                ),
            });
        }
        total_duration += f64::from(frame.dt_seconds);
        if !total_duration.is_finite() || total_duration > MAX_REPLAY_DURATION_SECONDS {
            return Err(ReplayError::LimitExceeded {
                kind: ReplayLimit::Duration,
                detail: format!("recording duration exceeds {MAX_REPLAY_DURATION_SECONDS} seconds"),
            });
        }
    }
    Ok((total_inputs, total_duration))
}

// ---------------------------------------------------------------------------
// Hashing
// ---------------------------------------------------------------------------

struct Fnv1a64 {
    hash: u64,
}

impl Fnv1a64 {
    fn new() -> Self {
        Self {
            hash: FNV_OFFSET_BASIS,
        }
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.hash ^= u64::from(byte);
            self.hash = self.hash.wrapping_mul(FNV_PRIME);
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.write(&[value]);
    }

    fn write_u32(&mut self, value: u32) {
        self.write(&value.to_le_bytes());
    }

    fn write_u64(&mut self, value: u64) {
        self.write(&value.to_le_bytes());
    }

    fn write_len(&mut self, len: usize) {
        let value = u64::try_from(len).unwrap_or(u64::MAX);
        self.write_u64(value);
    }

    fn finish(self) -> u64 {
        self.hash
    }
}

fn hash_code_list(hasher: &mut Fnv1a64, values: &[i32]) {
    hasher.write_len(values.len());
    for &value in values {
        hasher.write_u32(u32::from_le_bytes(value.to_le_bytes()));
    }
}

// ---------------------------------------------------------------------------
// OGON helpers
// ---------------------------------------------------------------------------

fn button_state_name(state: ButtonState) -> &'static str {
    match state {
        ButtonState::Pressed => "pressed",
        ButtonState::Released => "released",
    }
}

fn parse_button_state_name(name: &str) -> Result<ButtonState, String> {
    match name {
        "pressed" => Ok(ButtonState::Pressed),
        "released" => Ok(ButtonState::Released),
        other => Err(format!("unknown button state {other:?}")),
    }
}

fn validate_replay_input_document(document: &OgonDocument) -> Result<(), ReplayError> {
    if document.metadata.version.as_deref() != Some(OGON_VERSION)
        || !document.metadata.custom.is_empty()
        || document.metadata.author.is_some()
        || document.metadata.description.is_some()
    {
        return Err(ReplayError::InvalidInput(
            "replay input wrapper has unexpected metadata".to_owned(),
        ));
    }
    if !document.schemas.is_empty()
        || document.graph.nodes.len() != 1
        || !document.graph.edges.is_empty()
        || !document.graph.data_blocks.is_empty()
        || !document.graph.tables.is_empty()
        || !document.graph.templates.is_empty()
    {
        return Err(ReplayError::InvalidInput(
            "replay input wrapper must contain exactly one node".to_owned(),
        ));
    }
    let node: &OgonNode = match document.graph.nodes.first() {
        Some(node) => node,
        None => {
            return Err(ReplayError::InvalidInput(
                "replay input wrapper is empty".to_owned(),
            ));
        }
    };
    if node.type_name != "ReplayInput" || node.id != "value" || node.attributes.len() != 1 {
        return Err(ReplayError::InvalidInput(
            "replay input wrapper has unexpected node".to_owned(),
        ));
    }
    Ok(())
}

fn check_exact_object_keys(
    object: &BTreeMap<String, OgonValue>,
    expected: &[&str],
    context: &str,
) -> Result<(), String> {
    for key in object.keys() {
        if !expected.contains(&key.as_str()) {
            return Err(format!("{context}: unknown field {key:?}"));
        }
    }
    for key in expected {
        if !object.contains_key(*key) {
            return Err(format!("{context}: missing field {key:?}"));
        }
    }
    Ok(())
}

fn parse_i32_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<i32, String> {
    let value = object
        .get(key)
        .ok_or_else(|| format!("{context}: missing field {key:?}"))?;
    parse_i32_value(value, key, context)
}

fn parse_i32_value(value: &OgonValue, field: &str, context: &str) -> Result<i32, String> {
    let number = value
        .as_int()
        .ok_or_else(|| format!("{context}: {field} must be an integer"))?;
    i32::try_from(number).map_err(|_| format!("{context}: {field} is outside i32 range"))
}

fn parse_button_state_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<ButtonState, String> {
    let value = object
        .get(key)
        .ok_or_else(|| format!("{context}: missing field {key:?}"))?;
    let name = value
        .as_str()
        .ok_or_else(|| format!("{context}: {key} must be a string"))?;
    parse_button_state_name(name).map_err(|message| format!("{context}: {message}"))
}

fn parse_bool_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<bool, String> {
    let value = object
        .get(key)
        .ok_or_else(|| format!("{context}: missing field {key:?}"))?;
    value
        .as_bool()
        .ok_or_else(|| format!("{context}: {key} must be a bool"))
}

fn ogon_value_f64(value: &OgonValue, field: &str, context: &str) -> Result<f64, String> {
    match value {
        OgonValue::Float(number) => {
            if number.is_finite() {
                Ok(*number)
            } else {
                Err(format!("{context}: {field} must be finite"))
            }
        }
        OgonValue::Int(number) => Ok(*number as f64),
        _ => Err(format!("{context}: {field} must be a number")),
    }
}

fn parse_f64_field_loose(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<f64, String> {
    let value = object
        .get(key)
        .ok_or_else(|| format!("{context}: missing field {key:?}"))?;
    ogon_value_f64(value, key, context)
}

fn validate_ogon_metadata(metadata: &OgonMetadata) -> Result<(), ReplayError> {
    if metadata.version.as_deref() != Some(OGON_VERSION) {
        return Err(ReplayError::InvalidOgon(format!(
            "expected OGON metadata version {OGON_VERSION:?}"
        )));
    }
    if metadata.author.is_some() || metadata.description.is_some() {
        return Err(ReplayError::InvalidOgon(
            "replay OGON must not use author/description metadata".to_owned(),
        ));
    }
    let format = metadata.custom.get("format").ok_or_else(|| {
        ReplayError::InvalidOgon("replay OGON metadata is missing 'format'".to_owned())
    })?;
    if format != REPLAY_OGON_FORMAT {
        return Err(ReplayError::InvalidOgon(format!(
            "unsupported replay OGON format {format:?}, expected {REPLAY_OGON_FORMAT:?}"
        )));
    }
    let schema = metadata.custom.get("schema").ok_or_else(|| {
        ReplayError::InvalidOgon("replay OGON metadata is missing 'schema'".to_owned())
    })?;
    if schema != REPLAY_OGON_SCHEMA {
        return Err(ReplayError::InvalidVersion {
            found: schema.clone(),
            expected: REPLAY_OGON_SCHEMA.to_owned(),
        });
    }
    for key in metadata.custom.keys() {
        if key != "format" && key != "schema" {
            return Err(ReplayError::InvalidOgon(format!(
                "unknown replay OGON metadata key {key:?}"
            )));
        }
    }
    Ok(())
}

fn frame_to_ogon_value(frame: &ReplayFrame) -> OgonValue {
    let snapshot = &frame.snapshot;
    let mut object = BTreeMap::new();
    object.insert(
        "dt_seconds".to_owned(),
        OgonValue::Float(f64::from(frame.dt_seconds)),
    );
    object.insert(
        "keys_down".to_owned(),
        code_list_to_ogon(&snapshot.keys_down),
    );
    object.insert(
        "keys_pressed".to_owned(),
        code_list_to_ogon(&snapshot.keys_pressed),
    );
    object.insert(
        "keys_released".to_owned(),
        code_list_to_ogon(&snapshot.keys_released),
    );
    object.insert(
        "mouse_buttons_down".to_owned(),
        code_list_to_ogon(&snapshot.mouse_buttons_down),
    );
    object.insert(
        "mouse_buttons_pressed".to_owned(),
        code_list_to_ogon(&snapshot.mouse_buttons_pressed),
    );
    object.insert(
        "mouse_buttons_released".to_owned(),
        code_list_to_ogon(&snapshot.mouse_buttons_released),
    );
    object.insert("cursor_x".to_owned(), OgonValue::Float(snapshot.cursor.0));
    object.insert("cursor_y".to_owned(), OgonValue::Float(snapshot.cursor.1));
    object.insert(
        "scroll_x".to_owned(),
        OgonValue::Float(snapshot.scroll_delta.0),
    );
    object.insert(
        "scroll_y".to_owned(),
        OgonValue::Float(snapshot.scroll_delta.1),
    );
    object.insert("focused".to_owned(), OgonValue::Bool(snapshot.focused));
    OgonValue::Object(object)
}

fn code_list_to_ogon(values: &[i32]) -> OgonValue {
    OgonValue::Array(
        values
            .iter()
            .map(|code| OgonValue::Int(i64::from(*code)))
            .collect(),
    )
}

fn parse_ogon_metadata(value: &OgonValue) -> Result<ReplayMetadata, ReplayError> {
    let object = value.as_object().ok_or_else(|| {
        ReplayError::InvalidOgon("replay 'metadata' must be an object".to_owned())
    })?;
    check_exact_object_keys(object, &OGON_METADATA_KEYS, "replay metadata")
        .map_err(ReplayError::InvalidOgon)?;
    let title_value = object
        .get("title")
        .ok_or_else(|| ReplayError::InvalidOgon("replay metadata is missing 'title'".to_owned()))?;
    let title = title_value.as_str().ok_or_else(|| {
        ReplayError::InvalidOgon("replay metadata 'title' must be a string".to_owned())
    })?;
    let window_value = object.get("window").ok_or_else(|| {
        ReplayError::InvalidOgon("replay metadata is missing 'window'".to_owned())
    })?;
    let window_size = match window_value {
        OgonValue::Null => None,
        OgonValue::Object(window_object) => {
            check_exact_object_keys(window_object, &OGON_WINDOW_KEYS, "replay window")
                .map_err(ReplayError::InvalidOgon)?;
            let width = parse_ogon_window_dimension(window_object, "width")?;
            let height = parse_ogon_window_dimension(window_object, "height")?;
            match ReplayWindowSize::new(width, height) {
                Ok(size) => Some(size),
                Err(ReplayError::LimitExceeded { kind, detail }) => {
                    return Err(ReplayError::LimitExceeded { kind, detail });
                }
                Err(other) => return Err(ReplayError::InvalidOgon(other.to_string())),
            }
        }
        _ => {
            return Err(ReplayError::InvalidOgon(
                "replay metadata 'window' must be null or an object".to_owned(),
            ));
        }
    };
    let metadata = ReplayMetadata {
        title: title.to_owned(),
        window_size,
    };
    metadata.validate()?;
    Ok(metadata)
}

fn parse_ogon_window_dimension(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
) -> Result<u32, ReplayError> {
    let value = object
        .get(key)
        .ok_or_else(|| ReplayError::InvalidOgon(format!("replay window is missing {key:?}")))?;
    let number = value.as_int().ok_or_else(|| {
        ReplayError::InvalidOgon(format!("replay window {key:?} must be an integer"))
    })?;
    u32::try_from(number).map_err(|_| {
        ReplayError::InvalidOgon(format!("replay window {key:?} is outside u32 range"))
    })
}

fn parse_ogon_frame(value: &OgonValue, index: usize) -> Result<ReplayFrame, ReplayError> {
    let object = value.as_object().ok_or_else(|| ReplayError::InvalidFrame {
        index,
        message: "frame must be an object".to_owned(),
    })?;
    check_exact_object_keys(object, &OGON_FRAME_KEYS, "replay frame")
        .map_err(|message| ReplayError::InvalidFrame { index, message })?;

    let dt_value = object
        .get("dt_seconds")
        .ok_or_else(|| ReplayError::InvalidFrame {
            index,
            message: "frame is missing 'dt_seconds'".to_owned(),
        })?;
    let dt_f64 = ogon_value_f64(dt_value, "dt_seconds", "replay frame")
        .map_err(|message| ReplayError::InvalidFrame { index, message })?;
    if !dt_f64.is_finite() {
        return Err(ReplayError::NonFinite {
            field: "dt_seconds",
        });
    }
    if dt_f64 < 0.0 {
        return Err(ReplayError::InvalidFrame {
            index,
            message: "dt_seconds must be non-negative".to_owned(),
        });
    }
    if dt_f64 > f64::from(MAX_FRAME_DT_SECONDS) {
        return Err(ReplayError::LimitExceeded {
            kind: ReplayLimit::DtSeconds,
            detail: format!("dt_seconds {dt_f64} exceeds maximum {MAX_FRAME_DT_SECONDS}"),
        });
    }

    let keys_down = parse_ogon_code_list(object, "keys_down", index)?;
    let keys_pressed = parse_ogon_code_list(object, "keys_pressed", index)?;
    let keys_released = parse_ogon_code_list(object, "keys_released", index)?;
    let mouse_buttons_down = parse_ogon_code_list(object, "mouse_buttons_down", index)?;
    let mouse_buttons_pressed = parse_ogon_code_list(object, "mouse_buttons_pressed", index)?;
    let mouse_buttons_released = parse_ogon_code_list(object, "mouse_buttons_released", index)?;

    let cursor_x = parse_ogon_float_field(object, "cursor_x", "cursor.x", index)?;
    let cursor_y = parse_ogon_float_field(object, "cursor_y", "cursor.y", index)?;
    let scroll_x = parse_ogon_float_field(object, "scroll_x", "scroll.x", index)?;
    let scroll_y = parse_ogon_float_field(object, "scroll_y", "scroll.y", index)?;
    let focused_value = object
        .get("focused")
        .ok_or_else(|| ReplayError::InvalidFrame {
            index,
            message: "frame is missing 'focused'".to_owned(),
        })?;
    let focused = focused_value
        .as_bool()
        .ok_or_else(|| ReplayError::InvalidFrame {
            index,
            message: "frame 'focused' must be a bool".to_owned(),
        })?;

    let frame = ReplayFrame {
        dt_seconds: dt_f64 as f32,
        snapshot: InputSnapshot {
            keys_down,
            keys_pressed,
            keys_released,
            mouse_buttons_down,
            mouse_buttons_pressed,
            mouse_buttons_released,
            cursor: (cursor_x, cursor_y),
            scroll_delta: (scroll_x, scroll_y),
            focused,
        },
    };
    validate_frame_at(&frame, index)?;
    Ok(frame)
}

fn parse_ogon_code_list(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    index: usize,
) -> Result<Vec<i32>, ReplayError> {
    let value = object.get(key).ok_or_else(|| ReplayError::InvalidFrame {
        index,
        message: format!("frame is missing {key:?}"),
    })?;
    let array = value.as_array().ok_or_else(|| ReplayError::InvalidFrame {
        index,
        message: format!("frame {key:?} must be an array"),
    })?;
    if array.len() > MAX_REPLAY_INPUTS_PER_FRAME {
        return Err(ReplayError::LimitExceeded {
            kind: ReplayLimit::InputsPerFrame,
            detail: format!(
                "frame {key:?} has {} entries, maximum is {MAX_REPLAY_INPUTS_PER_FRAME}",
                array.len()
            ),
        });
    }
    let mut codes = Vec::with_capacity(array.len());
    for item in array {
        let code = parse_i32_value(item, key, "replay frame")
            .map_err(|message| ReplayError::InvalidFrame { index, message })?;
        codes.push(code);
    }
    Ok(codes)
}

fn parse_ogon_float_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    field: &'static str,
    index: usize,
) -> Result<f64, ReplayError> {
    let value = object.get(key).ok_or_else(|| ReplayError::InvalidFrame {
        index,
        message: format!("frame is missing {key:?}"),
    })?;
    let number = ogon_value_f64(value, key, "replay frame")
        .map_err(|message| ReplayError::InvalidFrame { index, message })?;
    if !number.is_finite() {
        return Err(ReplayError::NonFinite { field });
    }
    validate_coordinate(number, field).map_err(|error| match error {
        ReplayError::NonFinite { field } => ReplayError::NonFinite { field },
        other => ReplayError::InvalidFrame {
            index,
            message: other.to_string(),
        },
    })?;
    Ok(number)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_events() -> [InputEvent; 5] {
        [
            InputEvent::Cursor { x: 12.5, y: -4.0 },
            InputEvent::Key {
                code: 65,
                state: ButtonState::Pressed,
            },
            InputEvent::MouseButton {
                code: 0,
                state: ButtonState::Pressed,
            },
            InputEvent::Scroll { x: 0.25, y: -1.5 },
            InputEvent::Focused(true),
        ]
    }

    fn sample_recording() -> Result<ReplayRecording, ReplayError> {
        let mut state = InputState::new();
        let mut recording = ReplayRecording::new();
        recording.set_metadata(
            ReplayMetadata::new("Тест записи")?
                .with_window_size(ReplayWindowSize::new(1280, 720)?)?,
        )?;
        let snapshots = [
            state.update_checked(sample_events()),
            state.update_checked([
                InputEvent::Cursor { x: 20.0, y: 30.0 },
                InputEvent::Key {
                    code: 65,
                    state: ButtonState::Pressed,
                },
                InputEvent::MouseButton {
                    code: 0,
                    state: ButtonState::Pressed,
                },
            ]),
            state.update_checked([
                InputEvent::Key {
                    code: 65,
                    state: ButtonState::Released,
                },
                InputEvent::MouseButton {
                    code: 0,
                    state: ButtonState::Released,
                },
                InputEvent::Scroll { x: 0.0, y: 2.0 },
            ]),
            state.update_checked([InputEvent::Focused(false)]),
        ];
        let dts = [0.016_f32, 0.033_f32, 0.0_f32, 0.05_f32];
        for (snapshot, dt) in snapshots.iter().zip(dts) {
            let snapshot = snapshot
                .as_ref()
                .map_err(|error| ReplayError::InvalidInput(error.to_string()))?;
            recording.record_frame(dt, snapshot)?;
        }
        Ok(recording)
    }

    fn expect_error<T>(result: Result<T, ReplayError>) -> Result<ReplayError, ReplayError> {
        match result {
            Ok(_) => Err(ReplayError::InvalidInput(
                "expected an error but operation succeeded".to_owned(),
            )),
            Err(error) => Ok(error),
        }
    }

    fn expect_frame(frame: Option<&ReplayFrame>) -> Result<&ReplayFrame, ReplayError> {
        frame.ok_or(ReplayError::UnexpectedEof)
    }

    #[test]
    fn input_event_round_trips_all_supported_variants() -> Result<(), ReplayError> {
        let events = [
            InputEvent::Key {
                code: 17,
                state: ButtonState::Pressed,
            },
            InputEvent::Key {
                code: -5,
                state: ButtonState::Released,
            },
            InputEvent::MouseButton {
                code: 2,
                state: ButtonState::Pressed,
            },
            InputEvent::MouseButton {
                code: 10_000,
                state: ButtonState::Released,
            },
            InputEvent::Cursor {
                x: -12.25,
                y: 900.0,
            },
            InputEvent::Scroll { x: 0.5, y: -3.0 },
            InputEvent::Focused(true),
            InputEvent::Focused(false),
        ];
        for event in events {
            let replay = ReplayInput::from_input_event(event)?;
            let native = replay.to_input_event()?;
            assert_eq!(native, event);
            assert_eq!(ReplayInput::from_input_event(native)?, replay);
        }
        Ok(())
    }

    #[test]
    fn replay_input_rejects_non_finite_and_out_of_bounds_coordinates() -> Result<(), ReplayError> {
        let nan = expect_error(ReplayInput::from_input_event(InputEvent::Cursor {
            x: f64::NAN,
            y: 0.0,
        }))?;
        assert_eq!(nan, ReplayError::NonFinite { field: "cursor.x" });
        let inf = expect_error(ReplayInput::from_input_event(InputEvent::Scroll {
            x: 1.0,
            y: f64::INFINITY,
        }))?;
        assert_eq!(inf, ReplayError::NonFinite { field: "scroll.y" });
        let out = expect_error(ReplayInput::from_input_event(InputEvent::Cursor {
            x: MAX_COORDINATE_ABS + 1.0,
            y: 0.0,
        }))?;
        assert!(matches!(out, ReplayError::InvalidInput(_)));
        let manual = ReplayInput::Cursor {
            x: 0.0,
            y: f64::NAN,
        };
        let err = expect_error(manual.to_input_event())?;
        assert_eq!(err, ReplayError::NonFinite { field: "cursor.y" });
        Ok(())
    }

    #[test]
    fn replay_input_ogon_round_trip_and_rejections() -> Result<(), ReplayError> {
        let inputs = [
            ReplayInput::Key {
                code: 65,
                state: ButtonState::Pressed,
            },
            ReplayInput::MouseButton {
                code: 0,
                state: ButtonState::Released,
            },
            ReplayInput::Cursor { x: 3.5, y: -7.25 },
            ReplayInput::Scroll { x: 0.0, y: 1.25 },
            ReplayInput::Focused { focused: false },
        ];
        for input in inputs {
            let value = input.to_ogon_value()?;
            let restored = ReplayInput::from_ogon_value(&value)?;
            assert_eq!(restored, input);
            let text = input.to_ogon_string()?;
            let from_text = ReplayInput::from_ogon_str(&text)?;
            assert_eq!(from_text, input);
            assert_eq!(input.to_ogon_string()?, text);
        }

        let unknown = OgonValue::String("gamepad".to_owned());
        let mut object = BTreeMap::new();
        object.insert("type".to_owned(), unknown);
        let err = expect_error(ReplayInput::from_ogon_value(&OgonValue::Object(object)))?;
        assert!(matches!(err, ReplayError::InvalidInput(_)));

        let mut missing = BTreeMap::new();
        missing.insert("type".to_owned(), OgonValue::String("key".to_owned()));
        let err = expect_error(ReplayInput::from_ogon_value(&OgonValue::Object(missing)))?;
        assert!(matches!(err, ReplayError::InvalidInput(_)));

        let mut bad_state = BTreeMap::new();
        bad_state.insert("type".to_owned(), OgonValue::String("key".to_owned()));
        bad_state.insert("code".to_owned(), OgonValue::Int(1));
        bad_state.insert("state".to_owned(), OgonValue::String("held".to_owned()));
        let err = expect_error(ReplayInput::from_ogon_value(&OgonValue::Object(bad_state)))?;
        assert!(matches!(err, ReplayError::InvalidInput(_)));

        let err = expect_error(ReplayInput::from_ogon_str(""))?;
        assert!(matches!(err, ReplayError::InvalidInput(_)));
        let err = expect_error(ReplayInput::from_ogon_str("{type=\"key\"}"))?;
        assert!(matches!(err, ReplayError::InvalidInput(_)));
        Ok(())
    }

    #[test]
    fn frame_from_input_events_records_snapshot() -> Result<(), ReplayError> {
        let frame = ReplayFrame::from_input_events(0.016, &sample_events())?;
        assert_eq!(frame.snapshot.cursor, (12.5, -4.0));
        assert_eq!(frame.snapshot.keys_pressed, vec![65]);
        assert_eq!(frame.snapshot.keys_down, vec![65]);
        assert_eq!(frame.snapshot.mouse_buttons_pressed, vec![0]);
        assert_eq!(frame.snapshot.scroll_delta, (0.25, -1.5));
        assert!(frame.snapshot.focused);
        let err = expect_error(ReplayFrame::from_input_events(
            0.016,
            &[InputEvent::Cursor {
                x: f64::NAN,
                y: 0.0,
            }],
        ))?;
        assert_eq!(err, ReplayError::NonFinite { field: "cursor.x" });
        Ok(())
    }

    #[test]
    fn record_playback_progress_and_frames() -> Result<(), ReplayError> {
        let recording = sample_recording()?;
        assert_eq!(recording.len(), 4);
        assert_eq!(recording.version(), REPLAY_VERSION);
        assert_eq!(recording.frames()[0].snapshot.keys_pressed, vec![65]);
        assert_eq!(recording.frames()[0].snapshot.keys_down, vec![65]);
        assert_eq!(recording.frames()[1].snapshot.keys_pressed.len(), 0);
        assert_eq!(recording.frames()[3].snapshot.keys_down.len(), 0);
        assert!(!recording.frames()[3].snapshot.focused);
        assert!((recording.total_duration_seconds() - 0.099).abs() < 1e-6);

        let mut replayer = Replayer::new(recording.clone())?;
        assert_eq!(replayer.position(), 0);
        assert_eq!(replayer.progress(), 0.0);
        assert!(!replayer.is_finished());
        for expected in recording.frames() {
            let actual = expect_frame(replayer.next_frame()?)?;
            assert_eq!(actual, expected);
        }
        assert_eq!(replayer.progress(), 1.0);
        assert!(replayer.is_finished());
        assert!(replayer.next_frame()?.is_none());
        assert_eq!(replayer.progress(), 1.0);
        assert!((replayer.elapsed_seconds() - recording.total_duration_seconds()).abs() < 1e-6);
        assert_eq!(recording.verify_playback()?, ());
        Ok(())
    }

    #[test]
    fn advance_uses_deterministic_clock_and_validates_dt() -> Result<(), ReplayError> {
        let mut recording = ReplayRecording::new();
        let snapshot = InputSnapshot::default();
        recording.record_frame(0.25, &snapshot)?;
        recording.record_frame(0.25, &snapshot)?;
        recording.record_frame(0.5, &snapshot)?;
        let mut replayer = Replayer::new(recording)?;

        assert_eq!(replayer.progress(), 0.0);
        let first = replayer.advance(0.0)?;
        assert!(first.is_some());
        assert_eq!(replayer.position(), 1);
        assert!(replayer.advance(0.1)?.is_none());
        assert_eq!(replayer.position(), 1);
        let second = replayer.advance(0.15)?;
        assert!(second.is_some());
        assert_eq!(replayer.position(), 2);
        let third = replayer.advance(0.5)?;
        assert!(third.is_some());
        assert_eq!(replayer.position(), 3);
        assert_eq!(replayer.progress(), 1.0);
        assert!(replayer.advance(10.0)?.is_none());

        let before = replayer.clone();
        let err = expect_error(replayer.advance(f64::NAN))?;
        assert_eq!(
            err,
            ReplayError::NonFinite {
                field: "advance.dt_seconds"
            }
        );
        let err = expect_error(replayer.advance(-0.1))?;
        assert!(matches!(err, ReplayError::InvalidInput(_)));
        assert_eq!(replayer, before);
        Ok(())
    }

    #[test]
    fn seek_reset_and_empty_recording() -> Result<(), ReplayError> {
        let recording = sample_recording()?;
        let mut replayer = Replayer::new(recording.clone())?;
        let _ = expect_frame(replayer.next_frame()?)?;
        let before = replayer.clone();
        let err = expect_error(replayer.seek(99))?;
        assert_eq!(
            err,
            ReplayError::SeekOutOfBounds {
                index: 99,
                frame_count: 4,
            }
        );
        assert_eq!(replayer, before);

        replayer.seek(2)?;
        assert_eq!(replayer.position(), 2);
        assert_eq!(replayer.progress(), 0.5);
        assert!(replayer.elapsed_seconds() > 0.0);
        let frame = expect_frame(replayer.next_frame()?)?;
        assert_eq!(frame, recording.frame(2).ok_or(ReplayError::UnexpectedEof)?);
        replayer.seek(4)?;
        assert_eq!(replayer.progress(), 1.0);
        assert!(replayer.next_frame()?.is_none());
        replayer.seek(0)?;
        assert_eq!(replayer.position(), 0);
        assert_eq!(replayer.elapsed_seconds(), 0.0);
        replayer.reset();
        assert_eq!(replayer.progress(), 0.0);

        let empty = ReplayRecording::new();
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.total_inputs(), 0);
        assert_eq!(empty.total_duration_seconds(), 0.0);
        let mut empty_player = Replayer::new(empty)?;
        assert_eq!(empty_player.progress(), 0.0);
        assert!(empty_player.is_empty());
        assert!(empty_player.next_frame()?.is_none());
        assert!(empty_player.advance(0.016)?.is_none());
        empty_player.seek(0)?;
        let err = expect_error(empty_player.seek(1))?;
        assert_eq!(
            err,
            ReplayError::SeekOutOfBounds {
                index: 1,
                frame_count: 0,
            }
        );
        Ok(())
    }

    #[test]
    fn ogon_round_trip_is_canonical_and_deterministic() -> Result<(), ReplayError> {
        let recording = sample_recording()?;
        let first = recording.to_ogon_string()?;
        let second = recording.to_ogon_string()?;
        assert_eq!(first, second);
        assert!(first.contains("#!ogon version 1.0"));
        assert!(first.contains("#!format \"3tone.qa.replay\""));
        assert!(first.contains("#!schema \"1\""));
        assert!(first.contains("@data \"replay\""));

        let restored = ReplayRecording::from_ogon_str(&first)?;
        assert_eq!(restored, recording);
        assert_eq!(restored.determinism_hash(), recording.determinism_hash());
        assert_eq!(restored.to_ogon_string()?, first);
        assert_eq!(restored.verify_playback()?, ());

        let mut empty = ReplayRecording::new();
        let empty_text = empty.to_ogon_string()?;
        let empty_restored = ReplayRecording::from_ogon_str(&empty_text)?;
        assert_eq!(empty_restored, empty);
        assert!(empty_restored.is_empty());
        empty.set_metadata(ReplayMetadata::default())?;
        assert_eq!(empty.to_ogon_string()?, empty_text);
        Ok(())
    }

    #[test]
    fn determinism_hash_tracks_content() -> Result<(), ReplayError> {
        let first = sample_recording()?;
        let second = sample_recording()?;
        assert_eq!(first.determinism_hash(), second.determinism_hash());
        assert_ne!(
            first.determinism_hash(),
            ReplayRecording::new().determinism_hash()
        );

        let mut changed = first.clone();
        changed.record_frame(0.01, &InputSnapshot::default())?;
        assert_ne!(changed.determinism_hash(), first.determinism_hash());

        let mut other_dt = ReplayRecording::new();
        other_dt.record_frame(0.02, &InputSnapshot::default())?;
        let mut base_dt = ReplayRecording::new();
        base_dt.record_frame(0.01, &InputSnapshot::default())?;
        assert_ne!(other_dt.determinism_hash(), base_dt.determinism_hash());

        let mut metadata_changed = first.clone();
        metadata_changed.set_metadata(ReplayMetadata::new("Другое")?)?;
        assert_ne!(
            metadata_changed.determinism_hash(),
            first.determinism_hash()
        );
        Ok(())
    }

    #[test]
    fn ogon_rejects_json_broken_documents_and_schema_errors() -> Result<(), ReplayError> {
        let err = expect_error(ReplayRecording::from_ogon_str("{\"format\":\"x\"}"))?;
        assert_eq!(err, ReplayError::JsonNotAllowed);
        let err = expect_error(ReplayRecording::from_ogon_str("  [1,2]"))?;
        assert_eq!(err, ReplayError::JsonNotAllowed);
        let err = expect_error(ReplayRecording::from_ogon_str("   "))?;
        assert!(matches!(err, ReplayError::InvalidOgon(_)));
        let err = expect_error(ReplayRecording::from_ogon_str("@data \"replay\" {"))?;
        assert!(matches!(err, ReplayError::Ogon(_)));

        let valid = sample_recording()?.to_ogon_string()?;
        let wrong_format = valid.replace("3tone.qa.replay", "3tone.other");
        let err = expect_error(ReplayRecording::from_ogon_str(&wrong_format))?;
        assert!(matches!(err, ReplayError::InvalidOgon(_)));
        let wrong_schema = valid.replace("#!schema \"1\"", "#!schema \"2\"");
        let err = expect_error(ReplayRecording::from_ogon_str(&wrong_schema))?;
        assert_eq!(
            err,
            ReplayError::InvalidVersion {
                found: "2".to_owned(),
                expected: "1".to_owned(),
            }
        );
        let missing_format = valid.replace("#!format \"3tone.qa.replay\"\n", "");
        let err = expect_error(ReplayRecording::from_ogon_str(&missing_format))?;
        assert!(matches!(err, ReplayError::InvalidOgon(_)));
        let extra_meta = format!("{valid}#!extra \"value\"\n");
        let err = expect_error(ReplayRecording::from_ogon_str(&extra_meta))?;
        assert!(matches!(err, ReplayError::InvalidOgon(_)));
        let author = format!("{valid}#!author \"me\"\n");
        let err = expect_error(ReplayRecording::from_ogon_str(&author))?;
        assert!(matches!(err, ReplayError::InvalidOgon(_)));
        let extra_node = format!("{valid}@Extra \"x\"\n");
        let err = expect_error(ReplayRecording::from_ogon_str(&extra_node))?;
        assert!(matches!(err, ReplayError::InvalidOgon(_)));
        let err = expect_error(ReplayRecording::from_ogon_str(
            &valid.replace("version=1", "version=2"),
        ))?;
        assert!(matches!(err, ReplayError::InvalidVersion { .. }));
        Ok(())
    }

    #[test]
    fn ogon_rejects_unknown_missing_duplicate_and_invalid_frame_fields() -> Result<(), ReplayError>
    {
        let valid = sample_recording()?.to_ogon_string()?;

        let unknown_field = valid.replace("focused=true", "focused=true, extra=1");
        let err = expect_error(ReplayRecording::from_ogon_str(&unknown_field))?;
        assert!(matches!(err, ReplayError::InvalidFrame { .. }));

        let missing_field = valid.replace("focused=true, ", "");
        let err = expect_error(ReplayRecording::from_ogon_str(&missing_field))?;
        assert!(matches!(err, ReplayError::InvalidFrame { .. }));

        let wrong_type = valid.replace("focused=true", "focused=1");
        let err = expect_error(ReplayRecording::from_ogon_str(&wrong_type))?;
        assert!(matches!(err, ReplayError::InvalidFrame { .. }));

        let duplicate_field = valid.replace(
            "dt_seconds=0.01600000075995922",
            "dt_seconds=0.016, dt_seconds=0.02",
        );
        let err = expect_error(ReplayRecording::from_ogon_str(&duplicate_field))?;
        assert!(matches!(
            err,
            ReplayError::Ogon(OgonError::DuplicateAttribute { .. })
        ));

        let negative_dt = valid.replace("dt_seconds=0.01600000075995922", "dt_seconds=-0.5");
        let err = expect_error(ReplayRecording::from_ogon_str(&negative_dt))?;
        assert!(matches!(err, ReplayError::InvalidFrame { .. }));

        let nan_dt = valid.replace("dt_seconds=0.01600000075995922", "dt_seconds=NaN");
        assert!(ReplayRecording::from_ogon_str(&nan_dt).is_err());

        let duplicate_codes = valid.replace("keys_pressed=[65]", "keys_pressed=[65, 65]");
        let err = expect_error(ReplayRecording::from_ogon_str(&duplicate_codes))?;
        assert!(matches!(err, ReplayError::InvalidFrame { .. }));

        let unsorted_codes = valid.replace("keys_down=[65]", "keys_down=[66, 65]");
        let err = expect_error(ReplayRecording::from_ogon_str(&unsorted_codes))?;
        assert!(matches!(err, ReplayError::InvalidFrame { .. }));

        let bad_window = valid.replace("width=1280", "width=0");
        let err = expect_error(ReplayRecording::from_ogon_str(&bad_window))?;
        assert!(matches!(err, ReplayError::InvalidOgon(_)));

        let unknown_meta_field = valid.replace("title=\"Тест записи\"", "title=\"x\", extra=\"y\"");
        let err = expect_error(ReplayRecording::from_ogon_str(&unknown_meta_field))?;
        assert!(matches!(err, ReplayError::InvalidOgon(_)));
        Ok(())
    }

    #[test]
    fn recording_errors_are_transactional() -> Result<(), ReplayError> {
        let mut recording = sample_recording()?;
        let before_len = recording.len();
        let before_hash = recording.determinism_hash();
        let before_ogon = recording.to_ogon_string()?;
        let snapshot = InputSnapshot::default();

        let err = expect_error(recording.record_frame(f32::NAN, &snapshot))?;
        assert_eq!(
            err,
            ReplayError::NonFinite {
                field: "dt_seconds"
            }
        );
        let err = expect_error(recording.record_frame(-0.001, &snapshot))?;
        assert!(matches!(err, ReplayError::InvalidInput(_)));
        let err = expect_error(recording.record_frame(MAX_FRAME_DT_SECONDS + 1.0, &snapshot))?;
        assert!(matches!(
            err,
            ReplayError::LimitExceeded {
                kind: ReplayLimit::DtSeconds,
                ..
            }
        ));

        let nan_cursor = InputSnapshot {
            cursor: (f64::NAN, 0.0),
            ..InputSnapshot::default()
        };
        let err = expect_error(recording.record_frame(0.016, &nan_cursor))?;
        assert_eq!(err, ReplayError::NonFinite { field: "cursor.x" });
        let unsorted_keys = InputSnapshot {
            keys_down: vec![2, 1],
            ..InputSnapshot::default()
        };
        let err = expect_error(recording.record_frame(0.016, &unsorted_keys))?;
        assert!(matches!(err, ReplayError::InvalidInput(_)));
        let duplicate_down = InputSnapshot {
            keys_down: vec![1, 1],
            ..InputSnapshot::default()
        };
        let err = expect_error(recording.record_frame(0.016, &duplicate_down))?;
        assert!(matches!(err, ReplayError::InvalidInput(_)));
        let duplicate_pressed = InputSnapshot {
            keys_pressed: vec![5, 5],
            ..InputSnapshot::default()
        };
        let err = expect_error(recording.record_frame(0.016, &duplicate_pressed))?;
        assert!(matches!(err, ReplayError::InvalidInput(_)));

        let err = expect_error(recording.set_metadata(ReplayMetadata {
            title: "x".repeat(MAX_REPLAY_TITLE_BYTES + 1),
            window_size: None,
        }))?;
        assert!(matches!(
            err,
            ReplayError::LimitExceeded {
                kind: ReplayLimit::StringBytes,
                ..
            }
        ));
        let err = expect_error(recording.set_metadata(ReplayMetadata {
            title: "ok".to_owned(),
            window_size: Some(ReplayWindowSize {
                width: 0,
                height: 10,
            }),
        }))?;
        assert!(matches!(err, ReplayError::InvalidInput(_)));

        assert_eq!(recording.len(), before_len);
        assert_eq!(recording.determinism_hash(), before_hash);
        assert_eq!(recording.to_ogon_string()?, before_ogon);
        Ok(())
    }

    #[test]
    fn limits_frames_inputs_duration_and_source() -> Result<(), ReplayError> {
        let snapshot = InputSnapshot::default();

        let too_many_inputs = InputSnapshot {
            keys_pressed: (0..(MAX_REPLAY_INPUTS_PER_FRAME as i32)).collect(),
            ..InputSnapshot::default()
        };
        let err = expect_error(ReplayFrame::from_snapshot(0.016, &too_many_inputs))?;
        assert!(matches!(
            err,
            ReplayError::LimitExceeded {
                kind: ReplayLimit::InputsPerFrame,
                ..
            }
        ));

        let frame = ReplayFrame::from_snapshot(0.0, &snapshot)?;
        let frames = vec![frame.clone(); MAX_REPLAY_FRAMES + 1];
        let err = expect_error(ReplayRecording::from_frames(
            REPLAY_VERSION,
            ReplayMetadata::default(),
            frames,
        ))?;
        assert!(matches!(
            err,
            ReplayError::LimitExceeded {
                kind: ReplayLimit::Frames,
                ..
            }
        ));

        let mut at_limit =
            ReplayRecording::from_frames(REPLAY_VERSION, ReplayMetadata::default(), Vec::new())?;
        for _ in 0..(MAX_REPLAY_FRAMES - 1) {
            at_limit.push_frame(frame.clone())?;
        }
        assert_eq!(at_limit.len(), MAX_REPLAY_FRAMES - 1);
        at_limit.push_frame(frame.clone())?;
        let err = expect_error(at_limit.push_frame(frame.clone()))?;
        assert!(matches!(
            err,
            ReplayError::LimitExceeded {
                kind: ReplayLimit::Frames,
                ..
            }
        ));

        let many = InputSnapshot {
            keys_pressed: (0..256).collect(),
            ..InputSnapshot::default()
        };
        let heavy_frame = ReplayFrame::from_snapshot(0.0, &many)?;
        let count = MAX_REPLAY_TOTAL_INPUTS / heavy_frame.input_count() + 2;
        let heavy_frames = vec![heavy_frame; count];
        let err = expect_error(ReplayRecording::from_frames(
            REPLAY_VERSION,
            ReplayMetadata::default(),
            heavy_frames,
        ))?;
        assert!(matches!(
            err,
            ReplayError::LimitExceeded {
                kind: ReplayLimit::TotalInputs,
                ..
            }
        ));

        let long_frame = ReplayFrame::from_snapshot(MAX_FRAME_DT_SECONDS, &snapshot)?;
        let count = (MAX_REPLAY_DURATION_SECONDS / f64::from(MAX_FRAME_DT_SECONDS)) as usize + 1;
        let long_frames = vec![long_frame; count];
        let err = expect_error(ReplayRecording::from_frames(
            REPLAY_VERSION,
            ReplayMetadata::default(),
            long_frames,
        ))?;
        assert!(matches!(
            err,
            ReplayError::LimitExceeded {
                kind: ReplayLimit::Duration,
                ..
            }
        ));

        let huge = " ".repeat(MAX_REPLAY_SOURCE_BYTES + 1);
        let err = expect_error(ReplayRecording::from_ogon_str(&huge))?;
        assert!(matches!(
            err,
            ReplayError::LimitExceeded {
                kind: ReplayLimit::SourceBytes,
                ..
            }
        ));

        let err = expect_error(ReplayWindowSize::new(MAX_REPLAY_WINDOW_DIMENSION + 1, 10))?;
        assert!(matches!(
            err,
            ReplayError::LimitExceeded {
                kind: ReplayLimit::WindowDimension,
                ..
            }
        ));
        Ok(())
    }

    #[test]
    fn invalid_versions_and_manual_frames_are_rejected() -> Result<(), ReplayError> {
        let err = expect_error(ReplayRecording::from_frames(
            2,
            ReplayMetadata::default(),
            Vec::new(),
        ))?;
        assert_eq!(
            err,
            ReplayError::InvalidVersion {
                found: "2".to_owned(),
                expected: "1".to_owned(),
            }
        );

        let bad_frame = ReplayFrame {
            dt_seconds: 0.016,
            snapshot: InputSnapshot {
                keys_down: vec![3, 2],
                ..InputSnapshot::default()
            },
        };
        let err = expect_error(ReplayRecording::from_frames(
            REPLAY_VERSION,
            ReplayMetadata::default(),
            vec![bad_frame],
        ))?;
        assert!(matches!(err, ReplayError::InvalidFrame { index: 0, .. }));

        let mut recording = ReplayRecording::new();
        let err = expect_error(recording.push_frame(ReplayFrame {
            dt_seconds: -1.0,
            snapshot: InputSnapshot::default(),
        }))?;
        assert!(matches!(err, ReplayError::InvalidFrame { index: 0, .. }));
        assert!(recording.is_empty());
        Ok(())
    }

    #[test]
    fn metadata_round_trip_and_validation() -> Result<(), ReplayError> {
        let metadata = ReplayMetadata::new("Кириллица")?
            .with_window_size(ReplayWindowSize::new(1920, 1080)?)?;
        let mut recording = ReplayRecording::new();
        recording.set_metadata(metadata.clone())?;
        recording.record_frame(0.016, &InputSnapshot::default())?;
        let text = recording.to_ogon_string()?;
        let restored = ReplayRecording::from_ogon_str(&text)?;
        assert_eq!(restored.metadata(), &metadata);
        assert_eq!(restored.frame(0), recording.frame(0));

        let err = expect_error(ReplayMetadata::new("a\0b"))?;
        assert!(matches!(err, ReplayError::InvalidInput(_)));
        let err = expect_error(ReplayMetadata::new("x".repeat(MAX_REPLAY_TITLE_BYTES + 1)))?;
        assert!(matches!(
            err,
            ReplayError::LimitExceeded {
                kind: ReplayLimit::StringBytes,
                ..
            }
        ));
        let err = expect_error(ReplayWindowSize::new(0, 1))?;
        assert!(matches!(err, ReplayError::InvalidInput(_)));
        Ok(())
    }

    #[test]
    fn dispatch_display_and_error_impl_are_available() -> Result<(), ReplayError> {
        let error = ReplayError::JsonNotAllowed;
        let text = error.to_string();
        assert!(text.contains("JSON"));
        assert!(error.source().is_none());
        let ogon_error = ReplayRecording::from_ogon_str("@data \"replay\" {")
            .err()
            .and_then(|err| match err {
                ReplayError::Ogon(inner) => Some(inner),
                _ => None,
            })
            .ok_or_else(|| ReplayError::InvalidInput("expected underlying OGON error".into()))?;
        let wrapped = ReplayError::Ogon(ogon_error);
        assert!(wrapped.source().is_some());
        assert!(wrapped.to_string().contains("OGON"));
        let mismatch = ReplayError::ReplayMismatch {
            frame_index: 3,
            message: "dt mismatch".to_owned(),
        };
        assert!(mismatch.to_string().contains('3'));
        assert!(mismatch.to_string().contains("dt mismatch"));
        assert!(mismatch.source().is_none());
        for limit in [
            ReplayLimit::Frames,
            ReplayLimit::InputsPerFrame,
            ReplayLimit::TotalInputs,
            ReplayLimit::Duration,
            ReplayLimit::DtSeconds,
            ReplayLimit::StringBytes,
            ReplayLimit::WindowDimension,
            ReplayLimit::SourceBytes,
        ] {
            assert!(!limit.to_string().is_empty());
        }
        Ok(())
    }

    fn recording_with_frames(frames: Vec<ReplayFrame>) -> Result<ReplayRecording, ReplayError> {
        ReplayRecording::from_frames(REPLAY_VERSION, ReplayMetadata::default(), frames)
    }

    fn frame_with_dt(dt_seconds: f32) -> Result<ReplayFrame, ReplayError> {
        ReplayFrame::from_snapshot(dt_seconds, &InputSnapshot::default())
    }

    fn frame_with_cursor(dt_seconds: f32, cursor: (f64, f64)) -> Result<ReplayFrame, ReplayError> {
        let snapshot = InputSnapshot {
            cursor,
            ..InputSnapshot::default()
        };
        ReplayFrame::from_snapshot(dt_seconds, &snapshot)
    }

    fn frame_with_keys(
        dt_seconds: f32,
        keys_pressed: Vec<i32>,
        keys_down: Vec<i32>,
    ) -> Result<ReplayFrame, ReplayError> {
        let snapshot = InputSnapshot {
            keys_down,
            keys_pressed,
            ..InputSnapshot::default()
        };
        ReplayFrame::from_snapshot(dt_seconds, &snapshot)
    }

    #[test]
    fn diff_identical_recordings_are_equal() -> Result<(), ReplayError> {
        let left = sample_recording()?;
        let right = sample_recording()?;
        let diff = left.diff(&right)?;
        assert!(diff.is_identical());
        assert_eq!(diff.frames_left, left.len());
        assert_eq!(diff.frames_right, right.len());
        assert_eq!(diff.common_frames, left.len());
        assert_eq!(diff.divergence_count, 0);
        assert!(diff.first_divergence().is_none());
        assert!(diff.divergences.is_empty());
        assert_eq!(diff.hash_left, diff.hash_right);
        assert_eq!(diff.hash_left, left.determinism_hash());
        let summary = diff.summary_string();
        assert!(summary.contains("replay identical"));
        assert!(summary.contains("frames=4"));
        assert_eq!(left.verify_equivalent(&right)?, ());
        Ok(())
    }

    #[test]
    fn diff_detects_dt_mismatch() -> Result<(), ReplayError> {
        let left = recording_with_frames(vec![frame_with_dt(0.016)?, frame_with_dt(0.020)?])?;
        let right = recording_with_frames(vec![frame_with_dt(0.016)?, frame_with_dt(0.033)?])?;
        let diff = left.diff_exact(&right)?;
        assert!(!diff.is_identical());
        assert_eq!(diff.divergence_count, 1);
        let first = diff
            .first_divergence()
            .ok_or_else(|| ReplayError::InvalidInput("expected first divergence".to_owned()))?;
        assert_eq!(first.frame_index, 1);
        match &first.kind {
            ReplayFrameDiffKind::DtMismatch { left, right } => {
                assert!((*left - 0.020_f32).abs() < 0.000_1);
                assert!((*right - 0.033_f32).abs() < 0.000_1);
            }
            other => {
                return Err(ReplayError::InvalidInput(format!(
                    "unexpected diff kind: {other:?}"
                )));
            }
        }
        let summary = diff.summary_string();
        assert!(summary.contains("replay diff"));
        assert!(summary.contains("first=#1"));
        assert!(summary.contains("dt mismatch"));
        let err = expect_error(left.verify_equivalent(&right))?;
        match err {
            ReplayError::ReplayMismatch {
                frame_index,
                message,
            } => {
                assert_eq!(frame_index, 1);
                assert!(message.contains("dt mismatch"));
            }
            other => {
                return Err(ReplayError::InvalidInput(format!(
                    "unexpected error: {other:?}"
                )));
            }
        }
        Ok(())
    }

    #[test]
    fn diff_detects_input_value_count_and_type_mismatches() -> Result<(), ReplayError> {
        let base = InputSnapshot::default();
        let left = recording_with_frames(vec![ReplayFrame::from_snapshot(0.016, &base)?])?;

        // Value mismatch with identical total input count: keys_pressed differs.
        let same_count_left =
            recording_with_frames(vec![frame_with_keys(0.016, vec![65], vec![65])?])?;
        let value_changed =
            recording_with_frames(vec![frame_with_keys(0.016, vec![66], vec![65])?])?;
        let diff = same_count_left.diff(&value_changed)?;
        let first = diff
            .first_divergence()
            .ok_or_else(|| ReplayError::InvalidInput("expected divergence".to_owned()))?;
        assert_eq!(
            first.kind,
            ReplayFrameDiffKind::SnapshotMismatch {
                field: "keys_pressed"
            }
        );

        // Count mismatch (same field type, different number of inputs).
        let count_changed =
            recording_with_frames(vec![frame_with_keys(0.016, vec![65, 66], vec![65, 66])?])?;
        let diff = left.diff(&count_changed)?;
        let first = diff
            .first_divergence()
            .ok_or_else(|| ReplayError::InvalidInput("expected divergence".to_owned()))?;
        assert!(matches!(
            first.kind,
            ReplayFrameDiffKind::InputCountMismatch { .. }
        ));

        // Value mismatch in a different field with identical total input count.
        let mouse_left = recording_with_frames(vec![ReplayFrame::from_snapshot(
            0.016,
            &InputSnapshot {
                mouse_buttons_pressed: vec![1],
                mouse_buttons_down: vec![1],
                ..InputSnapshot::default()
            },
        )?])?;
        let mouse_changed = recording_with_frames(vec![ReplayFrame::from_snapshot(
            0.016,
            &InputSnapshot {
                mouse_buttons_pressed: vec![1],
                mouse_buttons_down: vec![2],
                ..InputSnapshot::default()
            },
        )?])?;
        let diff = mouse_left.diff(&mouse_changed)?;
        let first = diff
            .first_divergence()
            .ok_or_else(|| ReplayError::InvalidInput("expected divergence".to_owned()))?;
        assert_eq!(
            first.kind,
            ReplayFrameDiffKind::SnapshotMismatch {
                field: "mouse_buttons_down"
            }
        );
        Ok(())
    }

    #[test]
    fn diff_detects_length_mismatch_prefix() -> Result<(), ReplayError> {
        let left = recording_with_frames(vec![frame_with_dt(0.016)?, frame_with_dt(0.016)?])?;
        let right = recording_with_frames(vec![
            frame_with_dt(0.016)?,
            frame_with_dt(0.016)?,
            frame_with_dt(0.016)?,
        ])?;
        let diff = left.diff(&right)?;
        assert!(!diff.is_identical());
        assert_eq!(diff.common_frames, 2);
        assert_eq!(diff.divergence_count, 1);
        let first = diff
            .first_divergence()
            .ok_or_else(|| ReplayError::InvalidInput("expected divergence".to_owned()))?;
        assert_eq!(first.frame_index, 2);
        assert_eq!(
            first.kind,
            ReplayFrameDiffKind::MissingFrame {
                missing_side: ReplayDiffSide::Left
            }
        );
        assert!(diff.summary_string().contains("missing frame on left"));
        Ok(())
    }

    #[test]
    fn diff_with_tolerance_accepts_small_delta_and_rejects_large() -> Result<(), ReplayError> {
        let left = recording_with_frames(vec![frame_with_cursor(0.016, (10.0, 20.0))?])?;
        let right = recording_with_frames(vec![frame_with_cursor(0.017, (10.5, 20.25))?])?;

        let within = left.diff_with_tolerance(&right, 0.01, 0.5)?;
        assert!(within.is_identical() || within.divergence_count == 0);
        assert_eq!(within.first_divergence(), None);

        let outside = left.diff_with_tolerance(&right, 0.0001, 0.1)?;
        assert!(!outside.is_identical());
        assert!(outside.divergence_count >= 1);
        let first = outside
            .first_divergence()
            .ok_or_else(|| ReplayError::InvalidInput("expected divergence".to_owned()))?;
        assert!(matches!(first.kind, ReplayFrameDiffKind::DtMismatch { .. }));
        Ok(())
    }

    #[test]
    fn diff_rejects_invalid_tolerances() -> Result<(), ReplayError> {
        let recording = sample_recording()?;
        let err = expect_error(recording.diff_with_tolerance(&recording, f32::NAN, 0.0))?;
        assert_eq!(err, ReplayError::NonFinite { field: "dt_eps" });
        let err = expect_error(recording.diff_with_tolerance(&recording, -0.1, 0.0))?;
        assert!(matches!(err, ReplayError::InvalidInput(_)));
        let err = expect_error(recording.diff_with_tolerance(&recording, 0.0, f64::INFINITY))?;
        assert_eq!(err, ReplayError::NonFinite { field: "coord_eps" });
        let err = expect_error(recording.diff_with_tolerance(&recording, 0.0, -1.0))?;
        assert!(matches!(err, ReplayError::InvalidInput(_)));
        Ok(())
    }

    #[test]
    fn diff_empty_recordings_and_metadata_hash_difference() -> Result<(), ReplayError> {
        let empty_a = ReplayRecording::new();
        let empty_b = ReplayRecording::new();
        let diff = empty_a.diff(&empty_b)?;
        assert!(diff.is_identical());
        assert!(diff.summary_string().contains("replay identical"));

        let mut meta = ReplayRecording::new();
        meta.set_metadata(ReplayMetadata::new("другая")?)?;
        let diff = empty_a.diff(&meta)?;
        assert!(!diff.is_identical());
        assert_eq!(diff.divergence_count, 0);
        assert!(diff.first_divergence().is_none());
        assert_ne!(diff.hash_left, diff.hash_right);
        assert!(diff.summary_string().contains("metadata/hash mismatch"));
        let err = expect_error(empty_a.verify_equivalent(&meta))?;
        assert!(matches!(err, ReplayError::ReplayMismatch { .. }));
        Ok(())
    }

    #[test]
    fn diff_rejects_invalid_recordings() -> Result<(), ReplayError> {
        let valid = sample_recording()?;
        let invalid = ReplayRecording {
            version: 2,
            metadata: ReplayMetadata::default(),
            frames: Vec::new(),
            total_inputs: 0,
            total_duration_seconds: 0.0,
        };
        let err = expect_error(valid.diff(&invalid))?;
        assert!(matches!(err, ReplayError::InvalidVersion { .. }));
        let err = expect_error(invalid.diff(&valid))?;
        assert!(matches!(err, ReplayError::InvalidVersion { .. }));
        Ok(())
    }

    #[test]
    fn diff_is_deterministic_and_bounded() -> Result<(), ReplayError> {
        let mut left_frames = Vec::new();
        let mut right_frames = Vec::new();
        for index in 0..40_u16 {
            left_frames.push(frame_with_dt(0.016)?);
            let dt = if index % 2 == 0 { 0.016 } else { 0.020 };
            right_frames.push(frame_with_dt(dt)?);
        }
        let left = recording_with_frames(left_frames)?;
        let right = recording_with_frames(right_frames)?;
        let diff_a = left.diff(&right)?;
        let diff_b = left.diff(&right)?;
        assert_eq!(diff_a, diff_b);
        assert_eq!(diff_a.divergence_count, 20);
        assert_eq!(diff_a.divergences.len(), MAX_REPLAY_DIFF_DETAILS);
        let first = diff_a
            .first_divergence()
            .ok_or_else(|| ReplayError::InvalidInput("expected divergence".to_owned()))?;
        assert_eq!(first.frame_index, 1);
        Ok(())
    }

    #[test]
    fn subrange_copies_frames_and_validates_bounds() -> Result<(), ReplayError> {
        let recording = sample_recording()?;
        let sub = recording.subrange(1, 2)?;
        assert_eq!(sub.len(), 2);
        assert_eq!(sub.metadata(), recording.metadata());
        assert_eq!(sub.frame(0), recording.frame(1));
        assert_eq!(sub.frame(1), recording.frame(2));
        assert!(sub.total_duration_seconds() > 0.0);
        sub.validate()?;

        let empty = recording.subrange(4, 0)?;
        assert!(empty.is_empty());
        assert_eq!(empty.metadata(), recording.metadata());

        let err = expect_error(recording.subrange(3, 2))?;
        assert!(matches!(err, ReplayError::InvalidInput(_)));
        let err = expect_error(recording.subrange(usize::MAX, 1))?;
        assert!(matches!(err, ReplayError::InvalidInput(_)));

        let invalid = ReplayRecording {
            version: 2,
            metadata: ReplayMetadata::default(),
            frames: Vec::new(),
            total_inputs: 0,
            total_duration_seconds: 0.0,
        };
        let err = expect_error(invalid.subrange(0, 0))?;
        assert!(matches!(err, ReplayError::InvalidVersion { .. }));
        Ok(())
    }
}
