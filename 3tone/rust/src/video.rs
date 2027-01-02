//! Zero-dependency video/NLE core: timeline project model, deterministic CPU
//! frame compositing, color grading integration, OGON codec, and PNG export.
//!
//! # Coordinate and compositing contract
//!
//! * A [`VideoProject`] owns a fixed canvas of `width x height` RGBA8 pixels and a
//!   timeline of `duration_frames` frames. Tracks are rendered in vector order
//!   (`tracks[0]` is the bottom layer, later tracks draw above earlier ones).
//! * Muted tracks and tracks with zero opacity are skipped entirely (including
//!   media lookups). Clips on a track are rendered in vector order; later clips
//!   draw over earlier clips, so overlapping clips are deterministic layering.
//! * Each track is composited into its own transparent RGBA8 layer first, then
//!   that layer is blended over the canvas with the track opacity multiplier.
//!   This keeps overlapping clips on one track from applying the track opacity
//!   twice.
//! * [`VideoTransform`] uses pixels with a top-left origin. `offset_x`/`offset_y`
//!   place the scaled source frame's top-left corner on the canvas and `scale`
//!   scales both axes uniformly. Sampling is deterministic nearest-neighbor:
//!   destination pixel `(cx, cy)` maps to source pixel
//!   `floor((cx - offset_x) / scale, (cy - offset_y) / scale)` when it lies
//!   inside `[offset, offset + source_size * scale)`.
//! * Clip alpha is `clip.opacity * fade_in * fade_out * transition`, applied as
//!   a multiplier on the source pixel alpha before source-over blending:
//!   - `fade_in_frames = N`: first `N` frames ramp as `(local + 1) / N`;
//!   - `fade_out_frames = N`: last `N` frames ramp as `(remaining) / N`,
//!     where `remaining` counts the current frame inclusively;
//!   - [`VideoTransition::CrossFade`] with `N` frames ramps the incoming clip
//!     alpha as `(local + 1) / (N + 1)` during its first `N` frames. Because
//!     alpha compositing is source-over, an opaque incoming clip over an
//!     overlapping opaque previous clip yields an exact linear cross-fade; when
//!     no previous clip overlaps, the incoming clip blends against the existing
//!     canvas content (lower tracks and/or project background/transparency).
//! * All blending uses integer arithmetic on straight RGBA8 values and f64 only
//!   for validated range ratios, so repeated renders are bit-identical.
//!
//! # Media contract
//!
//! A [`VideoMedia`] is a non-empty sequence of RGBA8 frames addressed by a
//! validated relative key (no leading `/`, no backslash, no drive colon, no
//! `.`/`..`/empty path segments). An active clip reads exactly
//! `source_start_frame + local_frame`; missing media, a missing frame index, or
//! an invalid texture is a typed error (no clamp or loop).

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fmt;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::assets::{AssetError, TextureAsset};
use crate::image::{self, ImageError};
use crate::ogon::{OgonDocument, OgonError, OgonMetadata, OgonNode, OgonValue};
use crate::render::{ColorGradeError, ColorGradeSettings, ToneMapOperator};

/// Minimum supported project frame rate.
pub const MIN_VIDEO_FPS: u32 = 1;
/// Maximum supported project frame rate.
pub const MAX_VIDEO_FPS: u32 = 240;
/// Minimum canvas dimension in pixels.
pub const MIN_VIDEO_DIMENSION: u32 = 1;
/// Maximum canvas dimension in pixels.
pub const MAX_VIDEO_DIMENSION: u32 = 4096;
/// Maximum canvas or media frame pixel count.
///
/// The compositor keeps one canvas buffer and one reusable track layer buffer,
/// so this limit bounds those two RGBA8 buffers to 64 MiB combined.
pub const MAX_VIDEO_PIXELS: usize = 8 * 1024 * 1024;
/// Minimum project timeline duration in frames.
pub const MIN_VIDEO_DURATION_FRAMES: u32 = 1;
/// Maximum project timeline duration in frames.
pub const MAX_VIDEO_DURATION_FRAMES: u32 = 1_000_000;
/// Maximum number of tracks in a project.
pub const MAX_VIDEO_TRACKS: usize = 64;
/// Maximum number of clips on one track.
pub const MAX_VIDEO_CLIPS_PER_TRACK: usize = 256;
/// Maximum UTF-8 byte length of a project, track, or clip name.
pub const MAX_VIDEO_NAME_BYTES: usize = 128;
/// Maximum UTF-8 byte length of a media key.
pub const MAX_VIDEO_MEDIA_KEY_BYTES: usize = 256;
/// Maximum number of frames in one media entry.
pub const MAX_VIDEO_MEDIA_FRAMES: usize = 1_000_000;
/// Maximum number of media entries in a [`VideoMediaStore`].
pub const MAX_VIDEO_MEDIA_ENTRIES: usize = 1024;
/// Maximum absolute pixel offset in [`VideoTransform`].
pub const MAX_VIDEO_TRANSFORM_OFFSET: i32 = 1_000_000;
/// Minimum allowed [`VideoTransform::scale`].
pub const MIN_VIDEO_SCALE: f32 = 0.05;
/// Maximum allowed [`VideoTransform::scale`].
pub const MAX_VIDEO_SCALE: f32 = 8.0;
/// OGON metadata `format` for a serialized [`VideoProject`].
pub const VIDEO_PROJECT_OGON_FORMAT: &str = "3tone.video.project";
/// OGON metadata `schema` version for a serialized [`VideoProject`].
pub const VIDEO_PROJECT_OGON_SCHEMA: &str = "1";
/// Maximum UTF-8 byte length of an OGON video project source or output.
pub const MAX_VIDEO_OGON_BYTES: usize = 1024 * 1024;

const VIDEO_CANVAS_OGON_NODE_TYPE: &str = "VideoProject";
const VIDEO_CANVAS_OGON_NODE_ID: &str = "project";

/// Typed errors produced by the video/NLE model, renderer, OGON codec, and
/// PNG export.
#[derive(Debug)]
pub enum VideoError {
    /// A project, track, or clip name is empty, too long, blank, or contains
    /// control characters.
    InvalidName {
        /// Field path of the offending name.
        context: String,
        /// Russian reason.
        reason: &'static str,
    },
    /// A clip media key is empty, too long, absolute, traversing, or has
    /// forbidden separators/characters.
    InvalidMediaKey {
        /// Offending media key.
        key: String,
        /// Russian reason.
        reason: &'static str,
    },
    /// Project FPS is outside `MIN_VIDEO_FPS..=MAX_VIDEO_FPS`.
    InvalidFps(u32),
    /// Canvas dimensions are zero or exceed `MAX_VIDEO_DIMENSION`.
    InvalidDimensions {
        /// Provided width.
        width: u32,
        /// Provided height.
        height: u32,
    },
    /// Timeline duration is outside `MIN_VIDEO_DURATION_FRAMES..=MAX_VIDEO_DURATION_FRAMES`.
    InvalidDuration {
        /// Provided duration.
        frames: u32,
        /// Inclusive minimum.
        min: u32,
        /// Inclusive maximum.
        max: u32,
    },
    /// A collection, pixel, or media limit was exceeded.
    LimitExceeded {
        /// Russian description of the counter.
        kind: &'static str,
        /// Configured limit.
        limit: usize,
        /// Actual or lower-bound count.
        found: usize,
    },
    /// Checked arithmetic overflowed while validating or rendering.
    Overflow {
        /// Russian description of the overflowed quantity.
        kind: &'static str,
    },
    /// Opacity is non-finite or outside `0..=1`.
    InvalidOpacity {
        /// Field path.
        context: String,
        /// Provided value.
        value: f64,
    },
    /// Clip transform offset or scale is non-finite or out of range.
    InvalidTransform {
        /// Field path.
        context: String,
        /// Russian reason.
        reason: &'static str,
    },
    /// Clip transition parameters are invalid.
    InvalidTransition {
        /// Field path.
        context: String,
        /// Russian reason.
        reason: &'static str,
    },
    /// Clip timeline placement, duration, fades, or source range is invalid.
    InvalidClip {
        /// Zero-based track index.
        track: usize,
        /// Zero-based clip index.
        clip: usize,
        /// Russian reason.
        reason: String,
    },
    /// A media texture or media entry is malformed.
    InvalidMedia {
        /// Field path or media key context.
        context: String,
        /// Russian reason.
        reason: &'static str,
    },
    /// Two tracks share the same name.
    DuplicateTrackName(String),
    /// Two clips on one track share the same name.
    DuplicateClipName {
        /// Zero-based track index.
        track: usize,
        /// Duplicated clip name.
        name: String,
    },
    /// Requested frame index is outside `0..project.duration_frames`.
    FrameOutOfRange {
        /// Requested frame.
        frame: u32,
        /// Project duration.
        duration: u32,
    },
    /// A visible clip references a media key absent from the store.
    MissingMedia(String),
    /// A visible clip's source frame index is outside its media frame list.
    MissingFrame {
        /// Media key.
        media: String,
        /// Requested source frame index.
        frame: u64,
        /// Number of frames available in the media entry.
        frames: usize,
    },
    /// Export path has no file name.
    InvalidExportPath {
        /// Offending path rendered for display.
        path: String,
    },
    /// Underlying color grading error.
    ColorGrade(ColorGradeError),
    /// Underlying PNG image error.
    Image(ImageError),
    /// Underlying texture asset construction error.
    Asset(AssetError),
    /// Filesystem error while exporting a PNG (temporary file or rename).
    ExportIo {
        /// Destination path rendered for display.
        path: String,
        /// Underlying I/O error.
        source: io::Error,
    },
    /// Underlying OGON parse/serialize error.
    Ogon(OgonError),
    /// Serialized OGON payload exceeds [`MAX_VIDEO_OGON_BYTES`].
    OgonTooLarge {
        /// Actual UTF-8 byte size.
        size: usize,
        /// Configured limit.
        limit: usize,
    },
    /// JSON input is not accepted by the OGON codec.
    JsonNotAllowed,
    /// OGON metadata `format` is not [`VIDEO_PROJECT_OGON_FORMAT`].
    UnsupportedFormat(String),
    /// OGON metadata `schema` is not [`VIDEO_PROJECT_OGON_SCHEMA`].
    UnsupportedSchema(String),
    /// OGON document shape/fields are invalid for a video project.
    Serialization(String),
}

impl fmt::Display for VideoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidName { context, reason } => {
                write!(f, "{context}: недопустимое имя: {reason}")
            }
            Self::InvalidMediaKey { key, reason } => {
                write!(f, "недопустимый ключ медиа {key:?}: {reason}")
            }
            Self::InvalidFps(fps) => write!(
                f,
                "частота кадров {fps} вне диапазона {MIN_VIDEO_FPS}..={MAX_VIDEO_FPS}"
            ),
            Self::InvalidDimensions { width, height } => write!(
                f,
                "размеры холста {width}x{height} вне диапазона \
                 {MIN_VIDEO_DIMENSION}..={MAX_VIDEO_DIMENSION}"
            ),
            Self::InvalidDuration { frames, min, max } => write!(
                f,
                "длительность проекта {frames} кадров вне диапазона {min}..={max}"
            ),
            Self::LimitExceeded { kind, limit, found } => {
                write!(f, "превышен лимит ({kind}): {found} при максимуме {limit}")
            }
            Self::Overflow { kind } => write!(f, "переполнение вычисления: {kind}"),
            Self::InvalidOpacity { context, value } => write!(
                f,
                "{context}: прозрачность {value} вне диапазона [0, 1] или не конечна"
            ),
            Self::InvalidTransform { context, reason } => {
                write!(f, "{context}: недопустимая трансформация: {reason}")
            }
            Self::InvalidTransition { context, reason } => {
                write!(f, "{context}: недопустимый переход: {reason}")
            }
            Self::InvalidClip {
                track,
                clip,
                reason,
            } => write!(f, "клип tracks[{track}].clips[{clip}] недопустим: {reason}"),
            Self::InvalidMedia { context, reason } => {
                write!(f, "{context}: недопустимое медиа: {reason}")
            }
            Self::DuplicateTrackName(name) => {
                write!(f, "дорожка с именем {name:?} уже существует")
            }
            Self::DuplicateClipName { track, name } => write!(
                f,
                "на дорожке {track} клип с именем {name:?} уже существует"
            ),
            Self::FrameOutOfRange { frame, duration } => {
                write!(f, "кадр {frame} вне диапазона проекта 0..{duration}")
            }
            Self::MissingMedia(key) => write!(f, "медиа {key:?} отсутствует в хранилище"),
            Self::MissingFrame {
                media,
                frame,
                frames,
            } => write!(f, "кадр {frame} медиа {media:?} вне диапазона 0..{frames}"),
            Self::InvalidExportPath { path } => {
                write!(f, "недопустимый путь экспорта {path:?}: нет имени файла")
            }
            Self::ColorGrade(error) => write!(f, "ошибка цветокоррекции: {error}"),
            Self::Image(error) => write!(f, "ошибка изображения: {error}"),
            Self::Asset(error) => write!(f, "ошибка текстуры: {error}"),
            Self::ExportIo { path, source } => {
                write!(f, "ошибка ввода-вывода при экспорте {path:?}: {source}")
            }
            Self::Ogon(error) => write!(f, "ошибка OGON: {error}"),
            Self::OgonTooLarge { size, limit } => write!(
                f,
                "размер OGON видео-проекта {size} байт превышает лимит {limit}"
            ),
            Self::JsonNotAllowed => {
                f.write_str("JSON не допускается для видео-проекта; используйте OGON")
            }
            Self::UnsupportedFormat(format) => {
                write!(f, "неподдерживаемый формат OGON видео-проекта: {format}")
            }
            Self::UnsupportedSchema(schema) => {
                write!(
                    f,
                    "неподдерживаемая версия схемы OGON видео-проекта: {schema}"
                )
            }
            Self::Serialization(message) => {
                write!(f, "недопустимый OGON видео-проекта: {message}")
            }
        }
    }
}

impl std::error::Error for VideoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ColorGrade(error) => Some(error),
            Self::Image(error) => Some(error),
            Self::Asset(error) => Some(error),
            Self::ExportIo { source, .. } => Some(source),
            Self::Ogon(error) => Some(error),
            _ => None,
        }
    }
}

impl From<OgonError> for VideoError {
    fn from(value: OgonError) -> Self {
        Self::Ogon(value)
    }
}

impl From<ColorGradeError> for VideoError {
    fn from(value: ColorGradeError) -> Self {
        Self::ColorGrade(value)
    }
}

impl From<ImageError> for VideoError {
    fn from(value: ImageError) -> Self {
        Self::Image(value)
    }
}

impl From<AssetError> for VideoError {
    fn from(value: AssetError) -> Self {
        Self::Asset(value)
    }
}

/// Deterministic transform of a clip frame placed on the canvas.
///
/// Offsets are in canvas pixels from the top-left origin; `scale` scales both
/// source axes uniformly about that corner (see module docs for nearest
/// sampling semantics). `Default` is identity: `offset = (0, 0)`, `scale = 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoTransform {
    /// Horizontal offset in canvas pixels of the scaled frame's left edge.
    pub offset_x: i32,
    /// Vertical offset in canvas pixels of the scaled frame's top edge.
    pub offset_y: i32,
    /// Uniform scale factor in `MIN_VIDEO_SCALE..=MAX_VIDEO_SCALE`.
    pub scale: f32,
}

impl Default for VideoTransform {
    fn default() -> Self {
        Self {
            offset_x: 0,
            offset_y: 0,
            scale: 1.0,
        }
    }
}

/// Incoming clip transition.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VideoTransition {
    /// Hard cut (no blend).
    #[default]
    Cut,
    /// Cross-fade incoming alpha over the first `frames` frames of the clip.
    ///
    /// The ramp is `(local + 1) / (frames + 1)` for `local < frames`; see the
    /// module documentation for how it composites against overlapping previous
    /// clips, lower tracks, and the background.
    CrossFade {
        /// Transition length in frames, `1..=clip.duration_frames`.
        frames: u32,
    },
}

/// One clip placed on a [`VideoTrack`].
#[derive(Clone, Debug, PartialEq)]
pub struct VideoClip {
    /// Optional display name (validated when present; unique within its track).
    pub name: Option<String>,
    /// Relative media key in the project's [`VideoMediaStore`].
    pub media: String,
    /// Timeline start frame (inclusive).
    pub start_frame: u32,
    /// Clip length in frames (`> 0`); `start_frame + duration_frames` must not
    /// exceed the project duration.
    pub duration_frames: u32,
    /// First source frame index in the media sequence.
    pub source_start_frame: u32,
    /// Clip opacity multiplier in `0.0..=1.0`.
    pub opacity: f32,
    /// Fade-in length in frames (`0..=duration_frames`).
    pub fade_in_frames: u32,
    /// Fade-out length in frames (`0..=duration_frames`).
    pub fade_out_frames: u32,
    /// Placement and scale on the canvas.
    pub transform: VideoTransform,
    /// Incoming transition.
    pub transition_in: VideoTransition,
}

impl VideoClip {
    /// Create an opaque, untransformed, cut clip with no fades and source
    /// offset zero.
    #[must_use]
    pub fn new(media: impl Into<String>, start_frame: u32, duration_frames: u32) -> Self {
        Self {
            name: None,
            media: media.into(),
            start_frame,
            duration_frames,
            source_start_frame: 0,
            opacity: 1.0,
            fade_in_frames: 0,
            fade_out_frames: 0,
            transform: VideoTransform::default(),
            transition_in: VideoTransition::Cut,
        }
    }
}

/// A timeline track rendered as one composited layer.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoTrack {
    /// Unique non-empty track name.
    pub name: String,
    /// Muted tracks are skipped completely during rendering.
    pub muted: bool,
    /// Whole-track opacity multiplier in `0.0..=1.0` applied after clips are
    /// composited into the track layer.
    pub opacity: f32,
    /// Clips in draw order (later clips draw over earlier clips).
    pub clips: Vec<VideoClip>,
}

impl VideoTrack {
    /// Create an unmuted, fully opaque track with the given clips.
    #[must_use]
    pub fn new(name: impl Into<String>, clips: Vec<VideoClip>) -> Self {
        Self {
            name: name.into(),
            muted: false,
            opacity: 1.0,
            clips,
        }
    }
}

/// Complete validated NLE project model.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoProject {
    /// Non-empty project name.
    pub name: String,
    /// Frame rate in `MIN_VIDEO_FPS..=MAX_VIDEO_FPS`.
    pub fps: u32,
    /// Canvas width in pixels.
    pub width: u32,
    /// Canvas height in pixels.
    pub height: u32,
    /// Timeline length in frames.
    pub duration_frames: u32,
    /// Canvas fill color `[r, g, b, a]` before tracks are composited.
    pub background: [u8; 4],
    /// Optional color grading applied after all tracks are composited.
    pub grade: Option<ColorGradeSettings>,
    /// Tracks in bottom-to-top render order.
    pub tracks: Vec<VideoTrack>,
}

impl VideoProject {
    /// Create an empty project with opaque black background and no grade.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        fps: u32,
        width: u32,
        height: u32,
        duration_frames: u32,
    ) -> Self {
        Self {
            name: name.into(),
            fps,
            width,
            height,
            duration_frames,
            background: [0, 0, 0, 255],
            grade: None,
            tracks: Vec::new(),
        }
    }

    /// Validate all project, track, clip, transform, transition, and grade
    /// invariants without mutating the project.
    pub fn validate(&self) -> Result<(), VideoError> {
        validate_name("project", &self.name)?;
        if !(MIN_VIDEO_FPS..=MAX_VIDEO_FPS).contains(&self.fps) {
            return Err(VideoError::InvalidFps(self.fps));
        }
        validate_project_dimensions(self.width, self.height)?;
        if !(MIN_VIDEO_DURATION_FRAMES..=MAX_VIDEO_DURATION_FRAMES).contains(&self.duration_frames)
        {
            return Err(VideoError::InvalidDuration {
                frames: self.duration_frames,
                min: MIN_VIDEO_DURATION_FRAMES,
                max: MAX_VIDEO_DURATION_FRAMES,
            });
        }
        if self.tracks.len() > MAX_VIDEO_TRACKS {
            return Err(VideoError::LimitExceeded {
                kind: "число дорожек",
                limit: MAX_VIDEO_TRACKS,
                found: self.tracks.len(),
            });
        }
        if let Some(grade) = &self.grade {
            grade.validate()?;
        }
        let mut track_names = BTreeSet::new();
        for (track_index, track) in self.tracks.iter().enumerate() {
            self.validate_track(track_index, track, &mut track_names)?;
        }
        Ok(())
    }

    fn validate_track(
        &self,
        track_index: usize,
        track: &VideoTrack,
        track_names: &mut BTreeSet<String>,
    ) -> Result<(), VideoError> {
        let context = format!("tracks[{track_index}]");
        validate_name(&context, &track.name)?;
        if !track_names.insert(track.name.clone()) {
            return Err(VideoError::DuplicateTrackName(track.name.clone()));
        }
        validate_opacity(&context, track.opacity)?;
        if track.clips.len() > MAX_VIDEO_CLIPS_PER_TRACK {
            return Err(VideoError::LimitExceeded {
                kind: "число клипов на дорожке",
                limit: MAX_VIDEO_CLIPS_PER_TRACK,
                found: track.clips.len(),
            });
        }
        let mut clip_names = BTreeSet::new();
        for (clip_index, clip) in track.clips.iter().enumerate() {
            let clip_context = format!("{context}.clips[{clip_index}]");
            if let Some(name) = &clip.name {
                validate_name(&clip_context, name)?;
                if !clip_names.insert(name.clone()) {
                    return Err(VideoError::DuplicateClipName {
                        track: track_index,
                        name: name.clone(),
                    });
                }
            }
            self.validate_clip(track_index, clip_index, clip, &clip_context)?;
        }
        Ok(())
    }

    fn validate_clip(
        &self,
        track_index: usize,
        clip_index: usize,
        clip: &VideoClip,
        context: &str,
    ) -> Result<(), VideoError> {
        let invalid_clip = |reason: &str| VideoError::InvalidClip {
            track: track_index,
            clip: clip_index,
            reason: reason.to_owned(),
        };
        validate_media_key(&clip.media)?;
        if clip.duration_frames == 0 {
            return Err(invalid_clip("длительность клипа должна быть положительной"));
        }
        let end = u64::from(clip.start_frame)
            .checked_add(u64::from(clip.duration_frames))
            .ok_or(VideoError::Overflow {
                kind: "конец клипа",
            })?;
        if end > u64::from(self.duration_frames) {
            return Err(invalid_clip("клип выходит за границу длительности проекта"));
        }
        let source_end = u64::from(clip.source_start_frame)
            .checked_add(u64::from(clip.duration_frames))
            .ok_or(VideoError::Overflow {
                kind: "конец исходного диапазона",
            })?;
        if source_end > MAX_VIDEO_MEDIA_FRAMES as u64 {
            return Err(invalid_clip(
                "исходный диапазон клипа превышает лимит кадров медиа",
            ));
        }
        validate_opacity(context, clip.opacity)?;
        if clip.fade_in_frames > clip.duration_frames {
            return Err(invalid_clip("fade_in_frames больше длительности клипа"));
        }
        if clip.fade_out_frames > clip.duration_frames {
            return Err(invalid_clip("fade_out_frames больше длительности клипа"));
        }
        validate_transform(context, &clip.transform)?;
        if let VideoTransition::CrossFade { frames } = clip.transition_in {
            if frames == 0 || frames > clip.duration_frames {
                return Err(VideoError::InvalidTransition {
                    context: context.to_owned(),
                    reason: "длина кроссфейда должна быть в диапазоне 1..=duration_frames",
                });
            }
        }
        Ok(())
    }

    /// Render one timeline frame into a canvas-sized RGBA8 texture.
    ///
    /// Validates the project, requires `frame_index < duration_frames`, and
    /// looks up every active visible clip's media frame strictly. With
    /// `grade == None` canvas bytes are returned unchanged; with a grade, the
    /// composited texture is passed through
    /// [`ColorGradeSettings::apply_to_image_asset`].
    pub fn render_frame(
        &self,
        frame_index: u32,
        media: &VideoMediaStore,
    ) -> Result<TextureAsset, VideoError> {
        self.validate()?;
        if frame_index >= self.duration_frames {
            return Err(VideoError::FrameOutOfRange {
                frame: frame_index,
                duration: self.duration_frames,
            });
        }
        let pixels = validate_project_dimensions(self.width, self.height)?;
        let bytes = pixels.checked_mul(4).ok_or(VideoError::Overflow {
            kind: "размер кадра",
        })?;
        let mut canvas = vec![0_u8; bytes];
        for pixel in canvas.chunks_exact_mut(4) {
            pixel.copy_from_slice(&self.background);
        }
        let mut layer = Vec::new();
        for track in &self.tracks {
            if track.muted || track.opacity <= 0.0 {
                continue;
            }
            if !track
                .clips
                .iter()
                .any(|clip| clip_covers_frame(clip, frame_index))
            {
                continue;
            }
            layer.clear();
            layer.resize(bytes, 0);
            for clip in &track.clips {
                if !clip_covers_frame(clip, frame_index) {
                    continue;
                }
                let local = frame_index - clip.start_frame;
                let source = lookup_clip_frame(clip, local, media)?;
                let factor = clip_alpha_factor(clip, local);
                if factor <= 0.0 {
                    continue;
                }
                composite_clip(
                    &mut layer,
                    self.width,
                    self.height,
                    source,
                    &clip.transform,
                    factor,
                );
            }
            composite_track(&mut canvas, &layer, track.opacity);
        }
        let texture = TextureAsset::new(self.width, self.height, canvas)?;
        match &self.grade {
            Some(grade) => grade
                .apply_to_image_asset(&texture)
                .map_err(VideoError::from),
            None => Ok(texture),
        }
    }

    /// Render a frame and encode it as a deterministic PNG.
    pub fn encode_frame_png(
        &self,
        frame_index: u32,
        media: &VideoMediaStore,
    ) -> Result<Vec<u8>, VideoError> {
        let texture = self.render_frame(frame_index, media)?;
        image::encode_png(&texture).map_err(VideoError::Image)
    }

    /// Render a frame and export it as PNG via a temporary file in the target
    /// directory followed by a rename, cleaning up the temporary file on error.
    pub fn export_frame_png(
        &self,
        frame_index: u32,
        media: &VideoMediaStore,
        path: impl AsRef<Path>,
    ) -> Result<(), VideoError> {
        let bytes = self.encode_frame_png(frame_index, media)?;
        write_atomic_png(path.as_ref(), &bytes)
    }
}

/// Sequence of RGBA8 frames stored under one media key.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoMedia {
    /// Non-empty frame sequence within [`MAX_VIDEO_MEDIA_FRAMES`].
    pub frames: Vec<TextureAsset>,
}

impl VideoMedia {
    /// Validate and construct a media sequence.
    pub fn new(frames: Vec<TextureAsset>) -> Result<Self, VideoError> {
        let media = Self { frames };
        media.validate()?;
        Ok(media)
    }

    /// Construct a single-frame media entry.
    pub fn single(frame: TextureAsset) -> Result<Self, VideoError> {
        Self::new(vec![frame])
    }

    /// Return the number of frames.
    #[must_use]
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// Return whether the sequence has no frames (invalid for rendering).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Validate frame count, dimensions, pixel limits, and RGBA buffer lengths.
    pub fn validate(&self) -> Result<(), VideoError> {
        if self.frames.is_empty() {
            return Err(VideoError::InvalidMedia {
                context: "media".to_owned(),
                reason: "медиа не содержит кадров",
            });
        }
        if self.frames.len() > MAX_VIDEO_MEDIA_FRAMES {
            return Err(VideoError::LimitExceeded {
                kind: "число кадров медиа",
                limit: MAX_VIDEO_MEDIA_FRAMES,
                found: self.frames.len(),
            });
        }
        for (index, frame) in self.frames.iter().enumerate() {
            validate_media_texture(&format!("media.frames[{index}]"), frame)?;
        }
        Ok(())
    }
}

/// Deterministic key-addressed media store for frame rendering.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VideoMediaStore {
    media: BTreeMap<String, VideoMedia>,
}

impl VideoMediaStore {
    /// Create an empty media store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Validate and insert media under a relative key, replacing an existing
    /// entry with the same key.
    pub fn insert(&mut self, key: impl Into<String>, media: VideoMedia) -> Result<(), VideoError> {
        let key = key.into();
        validate_media_key(&key)?;
        media.validate()?;
        if !self.media.contains_key(&key) && self.media.len() >= MAX_VIDEO_MEDIA_ENTRIES {
            return Err(VideoError::LimitExceeded {
                kind: "число медиа-записей",
                limit: MAX_VIDEO_MEDIA_ENTRIES,
                found: self.media.len().saturating_add(1),
            });
        }
        self.media.insert(key, media);
        Ok(())
    }

    /// Remove and return media by key.
    pub fn remove(&mut self, key: &str) -> Option<VideoMedia> {
        self.media.remove(key)
    }

    /// Look up media by key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&VideoMedia> {
        self.media.get(key)
    }

    /// Return whether a key is present.
    #[must_use]
    pub fn contains_key(&self, key: &str) -> bool {
        self.media.contains_key(key)
    }

    /// Number of stored media entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.media.len()
    }

    /// Whether the store is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.media.is_empty()
    }

    /// Iterate over keys in deterministic ascending order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.media.keys().map(String::as_str)
    }
}

/// Render one frame by delegating to [`VideoProject::render_frame`].
pub fn render_frame(
    project: &VideoProject,
    frame_index: u32,
    media: &VideoMediaStore,
) -> Result<TextureAsset, VideoError> {
    project.render_frame(frame_index, media)
}

/// Encode one rendered frame as PNG by delegating to
/// [`VideoProject::encode_frame_png`].
pub fn encode_frame_png(
    project: &VideoProject,
    frame_index: u32,
    media: &VideoMediaStore,
) -> Result<Vec<u8>, VideoError> {
    project.encode_frame_png(frame_index, media)
}

/// Export one rendered frame as PNG by delegating to
/// [`VideoProject::export_frame_png`].
pub fn export_frame_png(
    project: &VideoProject,
    frame_index: u32,
    media: &VideoMediaStore,
    path: impl AsRef<Path>,
) -> Result<(), VideoError> {
    project.export_frame_png(frame_index, media, path)
}

fn validate_name(context: &str, name: &str) -> Result<(), VideoError> {
    if name.is_empty() {
        return Err(VideoError::InvalidName {
            context: context.to_owned(),
            reason: "пустое имя",
        });
    }
    if name.len() > MAX_VIDEO_NAME_BYTES {
        return Err(VideoError::InvalidName {
            context: context.to_owned(),
            reason: "имя длиннее лимита",
        });
    }
    if name.chars().any(char::is_control) {
        return Err(VideoError::InvalidName {
            context: context.to_owned(),
            reason: "имя содержит управляющие символы",
        });
    }
    if name.trim().is_empty() {
        return Err(VideoError::InvalidName {
            context: context.to_owned(),
            reason: "имя состоит только из пробелов",
        });
    }
    Ok(())
}

fn validate_media_key(key: &str) -> Result<(), VideoError> {
    let invalid = |reason: &'static str| VideoError::InvalidMediaKey {
        key: key.to_owned(),
        reason,
    };
    if key.is_empty() {
        return Err(invalid("пустой ключ"));
    }
    if key.len() > MAX_VIDEO_MEDIA_KEY_BYTES {
        return Err(invalid("ключ длиннее лимита"));
    }
    if key.chars().any(char::is_control) {
        return Err(invalid("ключ содержит управляющие символы"));
    }
    if key.contains('\\') {
        return Err(invalid("обратный слэш запрещён"));
    }
    if key.contains(':') {
        return Err(invalid("двоеточие и буква диска запрещены"));
    }
    if key.starts_with('/') || key.ends_with('/') {
        return Err(invalid("абсолютный путь или завершающий разделитель"));
    }
    for segment in key.split('/') {
        if segment.is_empty() {
            return Err(invalid("пустой сегмент пути"));
        }
        if segment == "." || segment == ".." {
            return Err(invalid("сегменты . и .. запрещены"));
        }
    }
    Ok(())
}

fn validate_project_dimensions(width: u32, height: u32) -> Result<usize, VideoError> {
    if !(MIN_VIDEO_DIMENSION..=MAX_VIDEO_DIMENSION).contains(&width)
        || !(MIN_VIDEO_DIMENSION..=MAX_VIDEO_DIMENSION).contains(&height)
    {
        return Err(VideoError::InvalidDimensions { width, height });
    }
    let pixels = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or(VideoError::Overflow {
            kind: "число пикселей",
        })?;
    if pixels > MAX_VIDEO_PIXELS {
        return Err(VideoError::LimitExceeded {
            kind: "число пикселей холста",
            limit: MAX_VIDEO_PIXELS,
            found: pixels,
        });
    }
    Ok(pixels)
}

fn validate_media_texture(context: &str, texture: &TextureAsset) -> Result<usize, VideoError> {
    if !(MIN_VIDEO_DIMENSION..=MAX_VIDEO_DIMENSION).contains(&texture.width)
        || !(MIN_VIDEO_DIMENSION..=MAX_VIDEO_DIMENSION).contains(&texture.height)
    {
        return Err(VideoError::InvalidMedia {
            context: context.to_owned(),
            reason: "размеры кадра вне допустимого диапазона",
        });
    }
    let pixels = usize::try_from(texture.width)
        .ok()
        .and_then(|w| {
            usize::try_from(texture.height)
                .ok()
                .and_then(|h| w.checked_mul(h))
        })
        .ok_or(VideoError::Overflow {
            kind: "число пикселей кадра медиа",
        })?;
    if pixels > MAX_VIDEO_PIXELS {
        return Err(VideoError::LimitExceeded {
            kind: "число пикселей кадра медиа",
            limit: MAX_VIDEO_PIXELS,
            found: pixels,
        });
    }
    let required = pixels.checked_mul(4).ok_or(VideoError::Overflow {
        kind: "размер буфера кадра",
    })?;
    if texture.rgba8.len() != required {
        return Err(VideoError::InvalidMedia {
            context: context.to_owned(),
            reason: "длина RGBA-буфера не соответствует размерам кадра",
        });
    }
    Ok(pixels)
}

fn validate_opacity(context: &str, value: f32) -> Result<(), VideoError> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(VideoError::InvalidOpacity {
            context: context.to_owned(),
            value: f64::from(value),
        });
    }
    Ok(())
}

fn validate_transform(context: &str, transform: &VideoTransform) -> Result<(), VideoError> {
    let invalid = |reason: &'static str| VideoError::InvalidTransform {
        context: context.to_owned(),
        reason,
    };
    let max_offset = i64::from(MAX_VIDEO_TRANSFORM_OFFSET);
    if i64::from(transform.offset_x).abs() > max_offset
        || i64::from(transform.offset_y).abs() > max_offset
    {
        return Err(invalid("смещение вне допустимого диапазона"));
    }
    if !transform.scale.is_finite()
        || transform.scale < MIN_VIDEO_SCALE
        || transform.scale > MAX_VIDEO_SCALE
    {
        return Err(invalid("масштаб вне диапазона или не конечен"));
    }
    Ok(())
}

fn clip_covers_frame(clip: &VideoClip, frame_index: u32) -> bool {
    frame_index >= clip.start_frame && frame_index - clip.start_frame < clip.duration_frames
}

fn clip_alpha_factor(clip: &VideoClip, local: u32) -> f64 {
    let mut factor = f64::from(clip.opacity).clamp(0.0, 1.0);
    if clip.fade_in_frames > 0 && local < clip.fade_in_frames {
        let numerator = f64::from(local.saturating_add(1));
        factor *= (numerator / f64::from(clip.fade_in_frames)).min(1.0);
    }
    if clip.fade_out_frames > 0 {
        let remaining = clip.duration_frames.saturating_sub(local);
        if remaining > 0 && remaining <= clip.fade_out_frames {
            factor *= (f64::from(remaining) / f64::from(clip.fade_out_frames)).min(1.0);
        }
    }
    if let VideoTransition::CrossFade { frames } = clip.transition_in {
        if local < frames {
            let numerator = f64::from(local.saturating_add(1));
            factor *= numerator / f64::from(frames.saturating_add(1));
        }
    }
    factor.clamp(0.0, 1.0)
}

fn lookup_clip_frame<'a>(
    clip: &VideoClip,
    local: u32,
    media: &'a VideoMediaStore,
) -> Result<&'a TextureAsset, VideoError> {
    let entry = media
        .get(&clip.media)
        .ok_or_else(|| VideoError::MissingMedia(clip.media.clone()))?;
    let frames = &entry.frames;
    let frames_len = frames.len();
    if frames_len == 0 {
        return Err(VideoError::InvalidMedia {
            context: format!("media {:?}", clip.media),
            reason: "медиа не содержит кадров",
        });
    }
    let source_index = u64::from(clip.source_start_frame) + u64::from(local);
    let missing = || VideoError::MissingFrame {
        media: clip.media.clone(),
        frame: source_index,
        frames: frames_len,
    };
    let index = usize::try_from(source_index).map_err(|_| missing())?;
    let frame = frames.get(index).ok_or_else(missing)?;
    validate_media_texture(
        &format!("media {:?}.frames[{source_index}]", clip.media),
        frame,
    )?;
    Ok(frame)
}

fn clamp_bound(value: f64, max: usize) -> usize {
    if value <= 0.0 || value.is_nan() {
        0
    } else if value >= max as f64 {
        max
    } else {
        value.ceil() as usize
    }
}

fn composite_clip(
    layer: &mut [u8],
    canvas_width: u32,
    canvas_height: u32,
    source: &TextureAsset,
    transform: &VideoTransform,
    factor: f64,
) {
    let canvas_w = canvas_width as usize;
    let canvas_h = canvas_height as usize;
    let src_w = source.width as usize;
    let src_h = source.height as usize;
    if canvas_w == 0 || canvas_h == 0 || src_w == 0 || src_h == 0 {
        return;
    }
    let scale = f64::from(transform.scale);
    let left = f64::from(transform.offset_x);
    let top = f64::from(transform.offset_y);
    let right = left + src_w as f64 * scale;
    let bottom = top + src_h as f64 * scale;
    if right <= 0.0 || bottom <= 0.0 || left >= canvas_w as f64 || top >= canvas_h as f64 {
        return;
    }
    let x_start = clamp_bound(left, canvas_w);
    let x_end = clamp_bound(right, canvas_w);
    let y_start = clamp_bound(top, canvas_h);
    let y_end = clamp_bound(bottom, canvas_h);
    for cy in y_start..y_end {
        let v = (cy as f64 - top) / scale;
        if v < 0.0 || v >= src_h as f64 {
            continue;
        }
        let sy = v.floor() as usize;
        if sy >= src_h {
            continue;
        }
        for cx in x_start..x_end {
            let u = (cx as f64 - left) / scale;
            if u < 0.0 || u >= src_w as f64 {
                continue;
            }
            let sx = u.floor() as usize;
            if sx >= src_w {
                continue;
            }
            let source_offset = (sy * src_w + sx) * 4;
            let source_alpha = source.rgba8[source_offset + 3];
            let scaled = (f64::from(source_alpha) * factor + 0.5).floor();
            if scaled <= 0.0 {
                continue;
            }
            let alpha = if scaled >= 255.0 { 255 } else { scaled as u8 };
            let destination_offset = (cy * canvas_w + cx) * 4;
            let pixel = [
                source.rgba8[source_offset],
                source.rgba8[source_offset + 1],
                source.rgba8[source_offset + 2],
                alpha,
            ];
            blend_over(
                &mut layer[destination_offset..destination_offset + 4],
                pixel,
            );
        }
    }
}

fn composite_track(canvas: &mut [u8], layer: &[u8], opacity: f32) {
    let factor = f64::from(opacity).clamp(0.0, 1.0);
    if factor <= 0.0 {
        return;
    }
    for (destination, source) in canvas.chunks_exact_mut(4).zip(layer.chunks_exact(4)) {
        let alpha = if factor >= 1.0 {
            source[3]
        } else {
            let scaled = (f64::from(source[3]) * factor + 0.5).floor();
            if scaled <= 0.0 {
                continue;
            }
            if scaled >= 255.0 {
                255
            } else {
                scaled as u8
            }
        };
        if alpha == 0 {
            continue;
        }
        blend_over(destination, [source[0], source[1], source[2], alpha]);
    }
}

/// Deterministic integer source-over blending of straight RGBA8 pixels.
fn blend_over(destination: &mut [u8], source: [u8; 4]) {
    let source_alpha = u32::from(source[3]);
    if source_alpha == 0 {
        return;
    }
    let destination_alpha = u32::from(destination[3]);
    if source_alpha == 255 || destination_alpha == 0 {
        destination.copy_from_slice(&source);
        return;
    }
    let inverse = 255 - source_alpha;
    let alpha_numerator = source_alpha * 255 + destination_alpha * inverse;
    if alpha_numerator == 0 {
        return;
    }
    for (channel, value) in source.iter().take(3).enumerate() {
        let numerator = u32::from(*value) * source_alpha * 255
            + u32::from(destination[channel]) * destination_alpha * inverse;
        destination[channel] = ((numerator + alpha_numerator / 2) / alpha_numerator) as u8;
    }
    destination[3] = ((alpha_numerator + 127) / 255) as u8;
}

static EXPORT_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn write_atomic_png(path: &Path, bytes: &[u8]) -> Result<(), VideoError> {
    let path_text = path.display().to_string();
    let file_name = path
        .file_name()
        .ok_or_else(|| VideoError::InvalidExportPath {
            path: path_text.clone(),
        })?;
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let mut last_error: Option<io::Error> = None;
    for _ in 0..16 {
        let sequence = EXPORT_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut temp_name = OsString::from(".");
        temp_name.push(file_name);
        temp_name.push(format!(".tmp-{}-{sequence}", std::process::id()));
        let temp_path = parent.join(temp_name);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
        {
            Ok(mut file) => {
                if let Err(error) = file.write_all(bytes).and_then(|()| file.sync_all()) {
                    drop(file);
                    let _ = std::fs::remove_file(&temp_path);
                    return Err(VideoError::ExportIo {
                        path: path_text,
                        source: error,
                    });
                }
                drop(file);
                if let Err(error) = std::fs::rename(&temp_path, path) {
                    let _ = std::fs::remove_file(&temp_path);
                    return Err(VideoError::ExportIo {
                        path: path_text,
                        source: error,
                    });
                }
                return Ok(());
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                last_error = Some(error);
            }
            Err(error) => {
                return Err(VideoError::ExportIo {
                    path: path_text,
                    source: error,
                });
            }
        }
    }
    let error = match last_error {
        Some(error) => error,
        None => io::Error::new(
            io::ErrorKind::AlreadyExists,
            "не удалось создать уникальный временный файл",
        ),
    };
    Err(VideoError::ExportIo {
        path: path_text,
        source: error,
    })
}

fn video_ogon_error(message: impl Into<String>) -> VideoError {
    VideoError::Serialization(message.into())
}

fn video_expect_fields(
    object: &BTreeMap<String, OgonValue>,
    fields: &[&str],
    context: &str,
) -> Result<(), VideoError> {
    for key in object.keys() {
        if !fields.contains(&key.as_str()) {
            return Err(video_ogon_error(format!(
                "{context}: неизвестное поле {key}"
            )));
        }
    }
    for name in fields {
        if !object.contains_key(*name) {
            return Err(video_ogon_error(format!(
                "{context}: отсутствует поле {name}"
            )));
        }
    }
    Ok(())
}

fn video_ogon_field<'a>(
    object: &'a BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<&'a OgonValue, VideoError> {
    object
        .get(key)
        .ok_or_else(|| video_ogon_error(format!("{context}: отсутствует поле {key}")))
}

fn video_ogon_object<'a>(
    value: &'a OgonValue,
    context: &str,
) -> Result<&'a BTreeMap<String, OgonValue>, VideoError> {
    match value {
        OgonValue::Object(entries) => Ok(entries),
        _ => Err(video_ogon_error(format!("{context}: ожидался объект"))),
    }
}

fn video_ogon_array<'a>(
    value: &'a OgonValue,
    context: &str,
) -> Result<&'a [OgonValue], VideoError> {
    match value {
        OgonValue::Array(values) => Ok(values.as_slice()),
        _ => Err(video_ogon_error(format!("{context}: ожидался массив"))),
    }
}

fn video_ogon_u64(value: &OgonValue, context: &str) -> Result<u64, VideoError> {
    match value {
        OgonValue::Int(number) if *number >= 0 => Ok(*number as u64),
        _ => Err(video_ogon_error(format!(
            "{context}: ожидалось неотрицательное целое"
        ))),
    }
}

fn video_ogon_u32(value: &OgonValue, context: &str) -> Result<u32, VideoError> {
    let raw = video_ogon_u64(value, context)?;
    u32::try_from(raw)
        .map_err(|_| video_ogon_error(format!("{context}: значение вне диапазона u32")))
}

fn video_ogon_i32(value: &OgonValue, context: &str) -> Result<i32, VideoError> {
    match value {
        OgonValue::Int(number) => i32::try_from(*number)
            .map_err(|_| video_ogon_error(format!("{context}: значение вне диапазона i32"))),
        _ => Err(video_ogon_error(format!("{context}: ожидалось целое"))),
    }
}

fn video_ogon_u32_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<u32, VideoError> {
    video_ogon_u32(
        video_ogon_field(object, key, context)?,
        &format!("{context}.{key}"),
    )
}

fn video_ogon_i32_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<i32, VideoError> {
    video_ogon_i32(
        video_ogon_field(object, key, context)?,
        &format!("{context}.{key}"),
    )
}

fn video_ogon_f32(value: &OgonValue, context: &str) -> Result<f32, VideoError> {
    let number = match value {
        OgonValue::Float(number) => *number,
        OgonValue::Int(number) => *number as f64,
        _ => return Err(video_ogon_error(format!("{context}: ожидалось число"))),
    };
    if !number.is_finite() {
        return Err(video_ogon_error(format!(
            "{context}: недопустимое неконечное число"
        )));
    }
    let converted = number as f32;
    if !converted.is_finite() {
        return Err(video_ogon_error(format!(
            "{context}: число вне диапазона f32"
        )));
    }
    Ok(converted)
}

fn video_ogon_f32_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<f32, VideoError> {
    video_ogon_f32(
        video_ogon_field(object, key, context)?,
        &format!("{context}.{key}"),
    )
}

fn video_ogon_bool_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<bool, VideoError> {
    match video_ogon_field(object, key, context)? {
        OgonValue::Bool(flag) => Ok(*flag),
        _ => Err(video_ogon_error(format!("{context}.{key}: ожидался bool"))),
    }
}

fn video_ogon_string_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<String, VideoError> {
    match video_ogon_field(object, key, context)? {
        OgonValue::String(text) => Ok(text.clone()),
        _ => Err(video_ogon_error(format!(
            "{context}.{key}: ожидалась строка"
        ))),
    }
}

fn video_ogon_optional_string_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<Option<String>, VideoError> {
    match video_ogon_field(object, key, context)? {
        OgonValue::Null => Ok(None),
        OgonValue::String(text) => Ok(Some(text.clone())),
        _ => Err(video_ogon_error(format!(
            "{context}.{key}: ожидалась строка или null"
        ))),
    }
}

fn video_grade_to_ogon(grade: &ColorGradeSettings) -> OgonValue {
    let mut object = BTreeMap::new();
    object.insert(
        "exposure_ev".to_owned(),
        OgonValue::Float(f64::from(grade.exposure_ev)),
    );
    object.insert(
        "tone_map".to_owned(),
        OgonValue::String(grade.tone_map.as_str().to_owned()),
    );
    object.insert("gamma".to_owned(), OgonValue::Float(f64::from(grade.gamma)));
    object.insert(
        "contrast".to_owned(),
        OgonValue::Float(f64::from(grade.contrast)),
    );
    object.insert(
        "saturation".to_owned(),
        OgonValue::Float(f64::from(grade.saturation)),
    );
    object.insert(
        "temperature".to_owned(),
        OgonValue::Float(f64::from(grade.temperature)),
    );
    object.insert("tint".to_owned(), OgonValue::Float(f64::from(grade.tint)));
    object.insert(
        "vignette_intensity".to_owned(),
        OgonValue::Float(f64::from(grade.vignette_intensity)),
    );
    OgonValue::Object(object)
}

fn video_tone_map_from_name(name: &str, context: &str) -> Result<ToneMapOperator, VideoError> {
    match name {
        "none" => Ok(ToneMapOperator::None),
        "reinhard" => Ok(ToneMapOperator::Reinhard),
        "aces_fitted" => Ok(ToneMapOperator::AcesFitted),
        "neutral" => Ok(ToneMapOperator::Neutral),
        "filmic" => Ok(ToneMapOperator::Filmic),
        _ => Err(video_ogon_error(format!(
            "{context}: неизвестный оператор тональной компрессии {name:?}"
        ))),
    }
}

fn video_grade_from_ogon(
    value: &OgonValue,
    context: &str,
) -> Result<Option<ColorGradeSettings>, VideoError> {
    let object = match value {
        OgonValue::Null => return Ok(None),
        OgonValue::Object(entries) => entries,
        _ => {
            return Err(video_ogon_error(format!(
                "{context}: ожидался объект или null"
            )))
        }
    };
    video_expect_fields(
        object,
        &[
            "exposure_ev",
            "tone_map",
            "gamma",
            "contrast",
            "saturation",
            "temperature",
            "tint",
            "vignette_intensity",
        ],
        context,
    )?;
    let tone_map_name = video_ogon_string_field(object, "tone_map", context)?;
    let tone_map = video_tone_map_from_name(&tone_map_name, context)?;
    Ok(Some(ColorGradeSettings {
        exposure_ev: video_ogon_f32_field(object, "exposure_ev", context)?,
        tone_map,
        gamma: video_ogon_f32_field(object, "gamma", context)?,
        contrast: video_ogon_f32_field(object, "contrast", context)?,
        saturation: video_ogon_f32_field(object, "saturation", context)?,
        temperature: video_ogon_f32_field(object, "temperature", context)?,
        tint: video_ogon_f32_field(object, "tint", context)?,
        vignette_intensity: video_ogon_f32_field(object, "vignette_intensity", context)?,
    }))
}

fn video_transform_to_ogon(transform: &VideoTransform) -> OgonValue {
    let mut object = BTreeMap::new();
    object.insert(
        "offset_x".to_owned(),
        OgonValue::Int(i64::from(transform.offset_x)),
    );
    object.insert(
        "offset_y".to_owned(),
        OgonValue::Int(i64::from(transform.offset_y)),
    );
    object.insert(
        "scale".to_owned(),
        OgonValue::Float(f64::from(transform.scale)),
    );
    OgonValue::Object(object)
}

fn video_transform_from_ogon(
    value: &OgonValue,
    context: &str,
) -> Result<VideoTransform, VideoError> {
    let object = video_ogon_object(value, context)?;
    video_expect_fields(object, &["offset_x", "offset_y", "scale"], context)?;
    Ok(VideoTransform {
        offset_x: video_ogon_i32_field(object, "offset_x", context)?,
        offset_y: video_ogon_i32_field(object, "offset_y", context)?,
        scale: video_ogon_f32_field(object, "scale", context)?,
    })
}

fn video_transition_to_ogon(transition: VideoTransition) -> OgonValue {
    let (kind, frames) = match transition {
        VideoTransition::Cut => ("cut", 0),
        VideoTransition::CrossFade { frames } => ("crossfade", frames),
    };
    let mut object = BTreeMap::new();
    object.insert("kind".to_owned(), OgonValue::String(kind.to_owned()));
    object.insert("frames".to_owned(), OgonValue::Int(i64::from(frames)));
    OgonValue::Object(object)
}

fn video_transition_from_ogon(
    value: &OgonValue,
    context: &str,
) -> Result<VideoTransition, VideoError> {
    let object = video_ogon_object(value, context)?;
    video_expect_fields(object, &["kind", "frames"], context)?;
    let kind = video_ogon_string_field(object, "kind", context)?;
    let frames = video_ogon_u32_field(object, "frames", context)?;
    match kind.as_str() {
        "cut" => {
            if frames != 0 {
                return Err(video_ogon_error(format!(
                    "{context}: для перехода cut поле frames должно быть 0"
                )));
            }
            Ok(VideoTransition::Cut)
        }
        "crossfade" => Ok(VideoTransition::CrossFade { frames }),
        other => Err(video_ogon_error(format!(
            "{context}: неизвестный вид перехода {other:?}"
        ))),
    }
}

fn video_clip_to_ogon(clip: &VideoClip) -> OgonValue {
    let mut object = BTreeMap::new();
    object.insert(
        "name".to_owned(),
        match &clip.name {
            Some(name) => OgonValue::String(name.clone()),
            None => OgonValue::Null,
        },
    );
    object.insert("media".to_owned(), OgonValue::String(clip.media.clone()));
    object.insert(
        "start_frame".to_owned(),
        OgonValue::Int(i64::from(clip.start_frame)),
    );
    object.insert(
        "duration_frames".to_owned(),
        OgonValue::Int(i64::from(clip.duration_frames)),
    );
    object.insert(
        "source_start_frame".to_owned(),
        OgonValue::Int(i64::from(clip.source_start_frame)),
    );
    object.insert(
        "opacity".to_owned(),
        OgonValue::Float(f64::from(clip.opacity)),
    );
    object.insert(
        "fade_in_frames".to_owned(),
        OgonValue::Int(i64::from(clip.fade_in_frames)),
    );
    object.insert(
        "fade_out_frames".to_owned(),
        OgonValue::Int(i64::from(clip.fade_out_frames)),
    );
    object.insert(
        "transform".to_owned(),
        video_transform_to_ogon(&clip.transform),
    );
    object.insert(
        "transition_in".to_owned(),
        video_transition_to_ogon(clip.transition_in),
    );
    OgonValue::Object(object)
}

fn video_clip_from_ogon(value: &OgonValue, context: &str) -> Result<VideoClip, VideoError> {
    let object = video_ogon_object(value, context)?;
    video_expect_fields(
        object,
        &[
            "name",
            "media",
            "start_frame",
            "duration_frames",
            "source_start_frame",
            "opacity",
            "fade_in_frames",
            "fade_out_frames",
            "transform",
            "transition_in",
        ],
        context,
    )?;
    let name = video_ogon_optional_string_field(object, "name", context)?;
    let media = video_ogon_string_field(object, "media", context)?;
    let start_frame = video_ogon_u32_field(object, "start_frame", context)?;
    let duration_frames = video_ogon_u32_field(object, "duration_frames", context)?;
    let source_start_frame = video_ogon_u32_field(object, "source_start_frame", context)?;
    let opacity = video_ogon_f32_field(object, "opacity", context)?;
    let fade_in_frames = video_ogon_u32_field(object, "fade_in_frames", context)?;
    let fade_out_frames = video_ogon_u32_field(object, "fade_out_frames", context)?;
    let transform = video_transform_from_ogon(
        video_ogon_field(object, "transform", context)?,
        &format!("{context}.transform"),
    )?;
    let transition_in = video_transition_from_ogon(
        video_ogon_field(object, "transition_in", context)?,
        &format!("{context}.transition_in"),
    )?;
    Ok(VideoClip {
        name,
        media,
        start_frame,
        duration_frames,
        source_start_frame,
        opacity,
        fade_in_frames,
        fade_out_frames,
        transform,
        transition_in,
    })
}

fn video_track_to_ogon(track: &VideoTrack) -> OgonValue {
    let mut object = BTreeMap::new();
    object.insert("name".to_owned(), OgonValue::String(track.name.clone()));
    object.insert("muted".to_owned(), OgonValue::Bool(track.muted));
    object.insert(
        "opacity".to_owned(),
        OgonValue::Float(f64::from(track.opacity)),
    );
    let clips = track.clips.iter().map(video_clip_to_ogon).collect();
    object.insert("clips".to_owned(), OgonValue::Array(clips));
    OgonValue::Object(object)
}

fn video_track_from_ogon(value: &OgonValue, context: &str) -> Result<VideoTrack, VideoError> {
    let object = video_ogon_object(value, context)?;
    video_expect_fields(object, &["name", "muted", "opacity", "clips"], context)?;
    let name = video_ogon_string_field(object, "name", context)?;
    let muted = video_ogon_bool_field(object, "muted", context)?;
    let opacity = video_ogon_f32_field(object, "opacity", context)?;
    let clip_values = video_ogon_array(
        video_ogon_field(object, "clips", context)?,
        &format!("{context}.clips"),
    )?;
    if clip_values.len() > MAX_VIDEO_CLIPS_PER_TRACK {
        return Err(VideoError::LimitExceeded {
            kind: "число клипов на дорожке",
            limit: MAX_VIDEO_CLIPS_PER_TRACK,
            found: clip_values.len(),
        });
    }
    let mut clips = Vec::with_capacity(clip_values.len());
    for (index, clip_value) in clip_values.iter().enumerate() {
        clips.push(video_clip_from_ogon(
            clip_value,
            &format!("{context}.clips[{index}]"),
        )?);
    }
    Ok(VideoTrack {
        name,
        muted,
        opacity,
        clips,
    })
}

fn video_validate_ogon_metadata(metadata: &OgonMetadata) -> Result<(), VideoError> {
    match metadata.version.as_deref() {
        Some("1.0") => {}
        Some(other) => {
            return Err(video_ogon_error(format!(
                "версия OGON должна быть \"1.0\", получено {other:?}"
            )))
        }
        None => {
            return Err(video_ogon_error(
                "в метаданных OGON отсутствует #!ogon version 1.0",
            ))
        }
    }
    let format = metadata
        .custom
        .get("format")
        .ok_or_else(|| video_ogon_error("в метаданных OGON отсутствует #!format"))?;
    if format != VIDEO_PROJECT_OGON_FORMAT {
        return Err(VideoError::UnsupportedFormat(format.clone()));
    }
    let schema = metadata
        .custom
        .get("schema")
        .ok_or_else(|| video_ogon_error("в метаданных OGON отсутствует #!schema"))?;
    if schema != VIDEO_PROJECT_OGON_SCHEMA {
        return Err(VideoError::UnsupportedSchema(schema.clone()));
    }
    for key in metadata.custom.keys() {
        if key != "format" && key != "schema" {
            return Err(video_ogon_error(format!(
                "метаданные OGON содержат неподдерживаемое поле #!{key}"
            )));
        }
    }
    if metadata.author.is_some() {
        return Err(video_ogon_error(
            "метаданные OGON не должны содержать #!author",
        ));
    }
    if metadata.description.is_some() {
        return Err(video_ogon_error(
            "метаданные OGON не должны содержать #!description",
        ));
    }
    Ok(())
}

fn video_background_from_ogon(value: &OgonValue, context: &str) -> Result<[u8; 4], VideoError> {
    let items = video_ogon_array(value, context)?;
    if items.len() != 4 {
        return Err(video_ogon_error(format!(
            "{context}: ожидался массив из 4 компонент"
        )));
    }
    let mut background = [0_u8; 4];
    for (index, item) in items.iter().enumerate() {
        let raw = video_ogon_u64(item, &format!("{context}[{index}]"))?;
        if raw > 255 {
            return Err(video_ogon_error(format!(
                "{context}[{index}]: компонента вне диапазона 0..=255"
            )));
        }
        background[index] = raw as u8;
    }
    Ok(background)
}

impl VideoProject {
    /// Serialize the validated project to a canonical deterministic schema-1
    /// OGON [`OgonDocument`].
    ///
    /// The document contains `#!ogon version 1.0`,
    /// `#!format "3tone.video.project"`, `#!schema "1"`, and exactly one
    /// `@VideoProject project` node with all project, grade, track, clip,
    /// transform, and transition fields.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, VideoError> {
        self.validate()?;
        let mut custom = BTreeMap::new();
        custom.insert("format".to_owned(), VIDEO_PROJECT_OGON_FORMAT.to_owned());
        custom.insert("schema".to_owned(), VIDEO_PROJECT_OGON_SCHEMA.to_owned());
        let metadata = OgonMetadata {
            version: Some("1.0".to_owned()),
            author: None,
            description: None,
            custom,
        };
        let mut node = OgonNode::new(VIDEO_CANVAS_OGON_NODE_TYPE, VIDEO_CANVAS_OGON_NODE_ID);
        node.attributes
            .insert("name".to_owned(), OgonValue::String(self.name.clone()));
        node.attributes
            .insert("fps".to_owned(), OgonValue::Int(i64::from(self.fps)));
        node.attributes
            .insert("width".to_owned(), OgonValue::Int(i64::from(self.width)));
        node.attributes
            .insert("height".to_owned(), OgonValue::Int(i64::from(self.height)));
        node.attributes.insert(
            "duration_frames".to_owned(),
            OgonValue::Int(i64::from(self.duration_frames)),
        );
        node.attributes.insert(
            "background".to_owned(),
            OgonValue::Array(
                self.background
                    .iter()
                    .map(|component| OgonValue::Int(i64::from(*component)))
                    .collect(),
            ),
        );
        node.attributes.insert(
            "grade".to_owned(),
            match &self.grade {
                Some(grade) => video_grade_to_ogon(grade),
                None => OgonValue::Null,
            },
        );
        let tracks = self.tracks.iter().map(video_track_to_ogon).collect();
        node.attributes
            .insert("tracks".to_owned(), OgonValue::Array(tracks));
        let mut document = OgonDocument::new();
        document.metadata = metadata;
        document.graph.add_node(node)?;
        Ok(document)
    }

    /// Parse a strict schema-1 OGON [`OgonDocument`] into a validated project.
    ///
    /// Unknown/missing/duplicate fields, wrong types, NaN/Infinity, numeric
    /// overflow, wrong metadata, extra graph content, and limit violations are
    /// rejected with typed errors without returning a partial project.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, VideoError> {
        video_validate_ogon_metadata(&document.metadata)?;
        if !document.schemas.is_empty() {
            return Err(video_ogon_error(
                "OGON документ видео-проекта не должен содержать схемы",
            ));
        }
        if !document.graph.edges.is_empty() {
            return Err(video_ogon_error(
                "OGON документ видео-проекта не должен содержать рёбра",
            ));
        }
        if !document.graph.data_blocks.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(video_ogon_error(
                "OGON документ видео-проекта не должен содержать data/table/template блоки",
            ));
        }
        if document.graph.nodes.len() != 1 {
            return Err(video_ogon_error(
                "OGON документ видео-проекта должен содержать ровно один узел",
            ));
        }
        let node = document
            .graph
            .node_by_id(VIDEO_CANVAS_OGON_NODE_ID)
            .ok_or_else(|| video_ogon_error("OGON узел видео-проекта 'project' отсутствует"))?;
        if node.type_name != VIDEO_CANVAS_OGON_NODE_TYPE {
            return Err(video_ogon_error(format!(
                "тип узла видео-проекта должен быть 'VideoProject', получено {:?}",
                node.type_name
            )));
        }
        if !node.tags.is_empty() {
            return Err(video_ogon_error(
                "узел видео-проекта OGON не должен содержать теги",
            ));
        }
        video_expect_fields(
            &node.attributes,
            &[
                "name",
                "fps",
                "width",
                "height",
                "duration_frames",
                "background",
                "grade",
                "tracks",
            ],
            "project",
        )?;
        let name = video_ogon_string_field(&node.attributes, "name", "project")?;
        let fps = video_ogon_u32_field(&node.attributes, "fps", "project")?;
        let width = video_ogon_u32_field(&node.attributes, "width", "project")?;
        let height = video_ogon_u32_field(&node.attributes, "height", "project")?;
        let duration_frames = video_ogon_u32_field(&node.attributes, "duration_frames", "project")?;
        let background = video_background_from_ogon(
            video_ogon_field(&node.attributes, "background", "project")?,
            "project.background",
        )?;
        let grade = video_grade_from_ogon(
            video_ogon_field(&node.attributes, "grade", "project")?,
            "project.grade",
        )?;
        let track_values = video_ogon_array(
            video_ogon_field(&node.attributes, "tracks", "project")?,
            "project.tracks",
        )?;
        if track_values.len() > MAX_VIDEO_TRACKS {
            return Err(VideoError::LimitExceeded {
                kind: "число дорожек",
                limit: MAX_VIDEO_TRACKS,
                found: track_values.len(),
            });
        }
        let mut tracks = Vec::with_capacity(track_values.len());
        for (index, track_value) in track_values.iter().enumerate() {
            tracks.push(video_track_from_ogon(
                track_value,
                &format!("project.tracks[{index}]"),
            )?);
        }
        let project = Self {
            name,
            fps,
            width,
            height,
            duration_frames,
            background,
            grade,
            tracks,
        };
        project.validate()?;
        Ok(project)
    }

    /// Serialize the project to a canonical deterministic schema-1 OGON string.
    ///
    /// Output size is checked against [`MAX_VIDEO_OGON_BYTES`]. Invalid project
    /// state is rejected before serialization.
    pub fn to_ogon_string(&self) -> Result<String, VideoError> {
        let document = self.to_ogon_document()?;
        let text = document.to_ogon().map_err(VideoError::Ogon)?;
        if text.len() > MAX_VIDEO_OGON_BYTES {
            return Err(VideoError::OgonTooLarge {
                size: text.len(),
                limit: MAX_VIDEO_OGON_BYTES,
            });
        }
        Ok(text)
    }

    /// Parse a strict schema-1 OGON string into a validated project.
    ///
    /// JSON input, empty input, oversized input, malformed OGON, duplicate or
    /// unknown/missing fields, broken types, NaN/Infinity, overflow, and limit
    /// violations are rejected with typed errors.
    pub fn from_ogon_string(text: &str) -> Result<Self, VideoError> {
        if text.len() > MAX_VIDEO_OGON_BYTES {
            return Err(VideoError::OgonTooLarge {
                size: text.len(),
                limit: MAX_VIDEO_OGON_BYTES,
            });
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(video_ogon_error("OGON документ видео-проекта пуст"));
        }
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            return Err(VideoError::JsonNotAllowed);
        }
        let document = OgonDocument::parse(text).map_err(VideoError::Ogon)?;
        Self::from_ogon_document(&document)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as _;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicUsize;

    static TEST_DIR_COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Result<Self, Box<dyn std::error::Error>> {
            let sequence = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "threetone_video_test_{label}_{}_{sequence}",
                std::process::id()
            ));
            fs::create_dir_all(&path)?;
            Ok(Self { path })
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn solid_texture(width: u32, height: u32, color: [u8; 4]) -> Result<TextureAsset, VideoError> {
        let mut rgba8 = Vec::with_capacity(width as usize * height as usize * 4);
        for _ in 0..width * height {
            rgba8.extend_from_slice(&color);
        }
        TextureAsset::new(width, height, rgba8).map_err(VideoError::Asset)
    }

    fn pixel(tex: &TextureAsset, x: u32, y: u32) -> [u8; 4] {
        let index = ((y * tex.width + x) * 4) as usize;
        [
            tex.rgba8[index],
            tex.rgba8[index + 1],
            tex.rgba8[index + 2],
            tex.rgba8[index + 3],
        ]
    }

    fn base_project() -> VideoProject {
        VideoProject {
            name: "Clip".to_owned(),
            fps: 30,
            width: 4,
            height: 4,
            duration_frames: 8,
            background: [0, 0, 0, 255],
            grade: None,
            tracks: Vec::new(),
        }
    }

    fn store_with(key: &str, tex: TextureAsset) -> Result<VideoMediaStore, VideoError> {
        let mut store = VideoMediaStore::new();
        store.insert(key, VideoMedia::single(tex)?)?;
        Ok(store)
    }

    fn solid_frames(
        count: usize,
        width: u32,
        height: u32,
        color: [u8; 4],
    ) -> Result<VideoMedia, VideoError> {
        let mut frames = Vec::with_capacity(count);
        for _ in 0..count {
            frames.push(solid_texture(width, height, color)?);
        }
        VideoMedia::new(frames)
    }

    fn full_project() -> Result<VideoProject, VideoError> {
        let grade = ColorGradeSettings {
            exposure_ev: -1.5,
            tone_map: ToneMapOperator::Filmic,
            gamma: 2.4,
            contrast: 1.1,
            saturation: 0.9,
            temperature: 0.25,
            tint: -0.1,
            vignette_intensity: 0.3,
        };
        let clip_a = VideoClip {
            name: Some("Intro".to_owned()),
            media: "clips/intro.png".to_owned(),
            start_frame: 0,
            duration_frames: 6,
            source_start_frame: 2,
            opacity: 0.75,
            fade_in_frames: 2,
            fade_out_frames: 3,
            transform: VideoTransform {
                offset_x: -12,
                offset_y: 34,
                scale: 1.5,
            },
            transition_in: VideoTransition::Cut,
        };
        let clip_b = VideoClip {
            name: None,
            media: "клипы/сцена 1.png".to_owned(),
            start_frame: 4,
            duration_frames: 4,
            source_start_frame: 0,
            opacity: 1.0,
            fade_in_frames: 0,
            fade_out_frames: 4,
            transform: VideoTransform {
                offset_x: 5,
                offset_y: -7,
                scale: 0.25,
            },
            transition_in: VideoTransition::CrossFade { frames: 2 },
        };
        let track_a = VideoTrack {
            name: "Main".to_owned(),
            muted: false,
            opacity: 0.85,
            clips: vec![clip_a, clip_b],
        };
        let track_b = VideoTrack {
            name: "Overlay".to_owned(),
            muted: true,
            opacity: 1.0,
            clips: Vec::new(),
        };
        Ok(VideoProject {
            name: "Демо-ролик".to_owned(),
            fps: 60,
            width: 1280,
            height: 720,
            duration_frames: 120,
            background: [10, 20, 30, 255],
            grade: Some(grade),
            tracks: vec![track_a, track_b],
        })
    }

    #[test]
    fn validate_accepts_boundaries_and_rejects_bad_project_fields() {
        let mut project = base_project();
        project.validate().unwrap();

        project.fps = 1;
        project.validate().unwrap();
        project.fps = 240;
        project.validate().unwrap();
        project.fps = 0;
        assert!(matches!(project.validate(), Err(VideoError::InvalidFps(0))));
        project.fps = 241;
        assert!(matches!(
            project.validate(),
            Err(VideoError::InvalidFps(241))
        ));
        project.fps = 30;

        project.duration_frames = 0;
        assert!(matches!(
            project.validate(),
            Err(VideoError::InvalidDuration { .. })
        ));
        project.duration_frames = MAX_VIDEO_DURATION_FRAMES + 1;
        assert!(matches!(
            project.validate(),
            Err(VideoError::InvalidDuration { .. })
        ));
        project.duration_frames = 8;

        project.width = 0;
        assert!(matches!(
            project.validate(),
            Err(VideoError::InvalidDimensions { .. })
        ));
        project.width = 4096;
        project.height = 2048;
        project.validate().unwrap();
        project.height = 2049;
        assert!(matches!(
            project.validate(),
            Err(VideoError::LimitExceeded { .. })
        ));
        project.width = 4097;
        project.height = 1;
        assert!(matches!(
            project.validate(),
            Err(VideoError::InvalidDimensions { .. })
        ));
        project.width = 4;
        project.height = 4;

        project.name = String::new();
        assert!(matches!(
            project.validate(),
            Err(VideoError::InvalidName { .. })
        ));
        project.name = "bad\nname".to_owned();
        assert!(matches!(
            project.validate(),
            Err(VideoError::InvalidName { .. })
        ));
        project.name = "   ".to_owned();
        assert!(matches!(
            project.validate(),
            Err(VideoError::InvalidName { .. })
        ));
        project.name = "x".repeat(MAX_VIDEO_NAME_BYTES + 1);
        assert!(matches!(
            project.validate(),
            Err(VideoError::InvalidName { .. })
        ));
        project.name = "Clip".to_owned();
        project.validate().unwrap();
    }

    #[test]
    fn validate_rejects_bad_media_keys_and_opacity() {
        let bad_keys = [
            "",
            "/abs.png",
            "a/../b.png",
            "..",
            ".",
            "a//b.png",
            "a/./b.png",
            "C:/drive.png",
            "dir\\clip.png",
            "clip\nname.png",
        ];
        for key in bad_keys {
            let mut project = base_project();
            let mut clip = VideoClip::new(key, 0, 2);
            clip.name = None;
            project.tracks = vec![VideoTrack::new("T", vec![clip])];
            assert!(
                matches!(project.validate(), Err(VideoError::InvalidMediaKey { .. })),
                "key {key:?} should be rejected"
            );
        }
        let mut project = base_project();
        project.tracks = vec![VideoTrack::new(
            "T",
            vec![VideoClip::new("clips/сцена 1.png", 0, 2)],
        )];
        project.validate().unwrap();

        for value in [f32::NAN, f32::INFINITY, -0.01, 1.01] {
            let mut track_bad = base_project();
            track_bad.tracks = vec![VideoTrack {
                name: "T".to_owned(),
                muted: false,
                opacity: value,
                clips: Vec::new(),
            }];
            assert!(matches!(
                track_bad.validate(),
                Err(VideoError::InvalidOpacity { .. })
            ));
            let mut clip_bad = base_project();
            let clip = VideoClip {
                opacity: value,
                ..VideoClip::new("clip.png", 0, 2)
            };
            clip_bad.tracks = vec![VideoTrack::new("T", vec![clip])];
            assert!(matches!(
                clip_bad.validate(),
                Err(VideoError::InvalidOpacity { .. })
            ));
        }
        project.tracks.clear();
    }

    #[test]
    fn validate_rejects_bad_timeline_and_fades() {
        let make = |clip: VideoClip| VideoProject {
            tracks: vec![VideoTrack::new("T", vec![clip])],
            ..base_project()
        };
        assert!(matches!(
            make(VideoClip::new("clip.png", 0, 0)).validate(),
            Err(VideoError::InvalidClip { .. })
        ));
        assert!(matches!(
            make(VideoClip::new("clip.png", 7, 2)).validate(),
            Err(VideoError::InvalidClip { .. })
        ));
        let mut source_limit = make(VideoClip::new("clip.png", 0, 2));
        source_limit.tracks[0].clips[0].source_start_frame = MAX_VIDEO_MEDIA_FRAMES as u32;
        assert!(matches!(
            source_limit.validate(),
            Err(VideoError::InvalidClip { .. })
        ));

        let mut bad_fade = VideoClip::new("clip.png", 0, 2);
        bad_fade.fade_in_frames = 3;
        assert!(matches!(
            make(bad_fade).validate(),
            Err(VideoError::InvalidClip { .. })
        ));
        let mut bad_fade_out = VideoClip::new("clip.png", 0, 2);
        bad_fade_out.fade_out_frames = 3;
        assert!(matches!(
            make(bad_fade_out).validate(),
            Err(VideoError::InvalidClip { .. })
        ));
    }

    #[test]
    fn validate_rejects_bad_transform_transition_duplicates_and_grade() {
        let mut project = base_project();
        let make = |clip: VideoClip| VideoProject {
            tracks: vec![VideoTrack::new("T", vec![clip])],
            ..base_project()
        };
        let transforms = [
            VideoTransform {
                offset_x: MAX_VIDEO_TRANSFORM_OFFSET + 1,
                offset_y: 0,
                scale: 1.0,
            },
            VideoTransform {
                offset_x: 0,
                offset_y: -(MAX_VIDEO_TRANSFORM_OFFSET + 1),
                scale: 1.0,
            },
            VideoTransform {
                offset_x: 0,
                offset_y: 0,
                scale: 0.04,
            },
            VideoTransform {
                offset_x: 0,
                offset_y: 0,
                scale: 8.01,
            },
            VideoTransform {
                offset_x: 0,
                offset_y: 0,
                scale: f32::NAN,
            },
        ];
        for transform in transforms {
            let mut clip = VideoClip::new("clip.png", 0, 2);
            clip.transform = transform;
            assert!(matches!(
                make(clip).validate(),
                Err(VideoError::InvalidTransform { .. })
            ));
        }
        let mut scaled = VideoClip::new("clip.png", 0, 2);
        scaled.transform = VideoTransform {
            offset_x: MAX_VIDEO_TRANSFORM_OFFSET,
            offset_y: -MAX_VIDEO_TRANSFORM_OFFSET,
            scale: MAX_VIDEO_SCALE,
        };
        make(scaled).validate().unwrap();

        let mut zero_fade = VideoClip::new("clip.png", 0, 2);
        zero_fade.transition_in = VideoTransition::CrossFade { frames: 0 };
        assert!(matches!(
            make(zero_fade).validate(),
            Err(VideoError::InvalidTransition { .. })
        ));
        let mut long_fade = VideoClip::new("clip.png", 0, 2);
        long_fade.transition_in = VideoTransition::CrossFade { frames: 3 };
        assert!(matches!(
            make(long_fade).validate(),
            Err(VideoError::InvalidTransition { .. })
        ));
        let mut exact_fade = VideoClip::new("clip.png", 0, 2);
        exact_fade.transition_in = VideoTransition::CrossFade { frames: 2 };
        make(exact_fade).validate().unwrap();

        let mut duplicate_tracks = base_project();
        duplicate_tracks.tracks = vec![
            VideoTrack::new("Same", vec![]),
            VideoTrack::new("Same", vec![]),
        ];
        assert!(matches!(
            duplicate_tracks.validate(),
            Err(VideoError::DuplicateTrackName(_))
        ));
        let mut duplicate_clips = base_project();
        let mut a = VideoClip::new("a.png", 0, 2);
        a.name = Some("C".to_owned());
        let mut b = VideoClip::new("b.png", 2, 2);
        b.name = Some("C".to_owned());
        duplicate_clips.tracks = vec![VideoTrack::new("T", vec![a, b])];
        assert!(matches!(
            duplicate_clips.validate(),
            Err(VideoError::DuplicateClipName { .. })
        ));

        project.grade = Some(ColorGradeSettings {
            saturation: 5.0,
            ..ColorGradeSettings::default()
        });
        assert!(matches!(project.validate(), Err(VideoError::ColorGrade(_))));
        project.grade = None;
        project.validate().unwrap();
    }

    #[test]
    fn validate_accepts_overlapping_clips_and_limits() {
        let mut project = base_project();
        project.duration_frames = 10;
        let mut first = VideoClip::new("a.png", 0, 5);
        first.name = Some("A".to_owned());
        let mut second = VideoClip::new("b.png", 3, 5);
        second.name = Some("B".to_owned());
        project.tracks = vec![VideoTrack::new("T", vec![first, second])];
        project.validate().unwrap();

        project.tracks[0].clips =
            vec![VideoClip::new("a.png", 0, 1); MAX_VIDEO_CLIPS_PER_TRACK + 1];
        assert!(matches!(
            project.validate(),
            Err(VideoError::LimitExceeded { .. })
        ));
        project.tracks = vec![VideoTrack::new("T", vec![]); MAX_VIDEO_TRACKS + 1];
        assert!(matches!(
            project.validate(),
            Err(VideoError::LimitExceeded { .. })
        ));
        project.tracks.truncate(MAX_VIDEO_TRACKS);
        assert!(matches!(
            project.validate(),
            Err(VideoError::DuplicateTrackName(_))
        ));
        for (index, track) in project.tracks.iter_mut().enumerate() {
            track.name = format!("T{index}");
        }
        project.validate().unwrap();
    }

    #[test]
    fn render_background_only_and_frame_bounds() -> Result<(), Box<dyn std::error::Error>> {
        let mut project = base_project();
        project.width = 2;
        project.height = 2;
        project.duration_frames = 1;
        project.background = [7, 8, 9, 10];
        let store = VideoMediaStore::new();
        let tex = project.render_frame(0, &store)?;
        assert_eq!((tex.width, tex.height), (2, 2));
        assert_eq!(
            tex.rgba8,
            vec![7, 8, 9, 10, 7, 8, 9, 10, 7, 8, 9, 10, 7, 8, 9, 10]
        );
        assert!(matches!(
            project.render_frame(1, &store),
            Err(VideoError::FrameOutOfRange {
                frame: 1,
                duration: 1
            })
        ));
        Ok(())
    }

    #[test]
    fn render_clip_identity_opacity_and_determinism() -> Result<(), Box<dyn std::error::Error>> {
        let mut project = base_project();
        project.width = 2;
        project.height = 2;
        project.duration_frames = 2;
        project.background = [100, 110, 120, 255];
        let source = solid_texture(2, 2, [10, 20, 30, 255])?;
        let store = store_with("clip.png", source)?;
        project.tracks = vec![VideoTrack::new("T", vec![VideoClip::new("clip.png", 0, 2)])];
        let first = project.render_frame(0, &store)?;
        let second = project.render_frame(0, &store)?;
        assert_eq!(first, second);
        assert_eq!(pixel(&first, 0, 0), [10, 20, 30, 255]);
        assert_eq!(pixel(&first, 1, 1), [10, 20, 30, 255]);

        project.tracks[0].clips[0].opacity = 0.5;
        let half = project.render_frame(0, &store)?;
        assert_eq!(pixel(&half, 0, 0), [55, 65, 75, 255]);

        project.tracks[0].clips[0].opacity = 1.0;
        project.tracks[0].opacity = 0.5;
        let track_half = project.render_frame(0, &store)?;
        assert_eq!(pixel(&track_half, 0, 0), [55, 65, 75, 255]);

        project.tracks[0].muted = true;
        let muted = project.render_frame(0, &store)?;
        assert_eq!(pixel(&muted, 0, 0), [100, 110, 120, 255]);
        Ok(())
    }

    #[test]
    fn render_transform_offset_scale_and_clipping() -> Result<(), Box<dyn std::error::Error>> {
        let mut project = base_project();
        project.width = 4;
        project.height = 4;
        project.duration_frames = 1;
        project.background = [0, 0, 0, 255];
        let source = TextureAsset::new(
            2,
            2,
            vec![
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
            ],
        )?;
        let store = store_with("grid.png", source)?;
        let mut clip = VideoClip::new("grid.png", 0, 1);
        clip.transform = VideoTransform {
            offset_x: 1,
            offset_y: 1,
            scale: 1.0,
        };
        project.tracks = vec![VideoTrack::new("T", vec![clip.clone()])];
        let shifted = project.render_frame(0, &store)?;
        assert_eq!(pixel(&shifted, 0, 0), [0, 0, 0, 255]);
        assert_eq!(pixel(&shifted, 1, 1), [255, 0, 0, 255]);
        assert_eq!(pixel(&shifted, 2, 2), [255, 255, 255, 255]);
        assert_eq!(pixel(&shifted, 3, 3), [0, 0, 0, 255]);

        clip.transform = VideoTransform {
            offset_x: 0,
            offset_y: 0,
            scale: 2.0,
        };
        project.tracks = vec![VideoTrack::new("T", vec![clip.clone()])];
        let scaled = project.render_frame(0, &store)?;
        assert_eq!(pixel(&scaled, 0, 0), [255, 0, 0, 255]);
        assert_eq!(pixel(&scaled, 1, 1), [255, 0, 0, 255]);
        assert_eq!(pixel(&scaled, 2, 2), [255, 255, 255, 255]);
        assert_eq!(pixel(&scaled, 3, 3), [255, 255, 255, 255]);

        clip.transform = VideoTransform {
            offset_x: -1,
            offset_y: -1,
            scale: 1.0,
        };
        project.tracks = vec![VideoTrack::new("T", vec![clip])];
        let clipped = project.render_frame(0, &store)?;
        assert_eq!(pixel(&clipped, 0, 0), [255, 255, 255, 255]);
        assert_eq!(pixel(&clipped, 1, 1), [0, 0, 0, 255]);

        let mut tiny = VideoClip::new("grid.png", 0, 1);
        tiny.transform = VideoTransform {
            offset_x: 0,
            offset_y: 0,
            scale: 0.5,
        };
        project.tracks = vec![VideoTrack::new("T", vec![tiny])];
        let downscaled = project.render_frame(0, &store)?;
        assert_eq!(pixel(&downscaled, 0, 0), [255, 0, 0, 255]);
        assert_eq!(pixel(&downscaled, 1, 0), [0, 0, 0, 255]);
        Ok(())
    }

    #[test]
    fn render_track_order_and_alpha_fades() -> Result<(), Box<dyn std::error::Error>> {
        let mut project = base_project();
        project.width = 1;
        project.height = 1;
        project.duration_frames = 4;
        project.background = [0, 0, 0, 0];
        let mut store = VideoMediaStore::new();
        store.insert("red.png", solid_frames(4, 1, 1, [255, 0, 0, 255])?)?;
        store.insert("blue.png", solid_frames(4, 1, 1, [0, 0, 255, 255])?)?;
        let red = VideoTrack::new("Red", vec![VideoClip::new("red.png", 0, 4)]);
        let blue = VideoTrack::new("Blue", vec![VideoClip::new("blue.png", 0, 4)]);
        project.tracks = vec![red.clone(), blue.clone()];
        assert_eq!(
            pixel(&project.render_frame(0, &store)?, 0, 0),
            [0, 0, 255, 255]
        );
        project.tracks[1].muted = true;
        assert_eq!(
            pixel(&project.render_frame(0, &store)?, 0, 0),
            [255, 0, 0, 255]
        );

        let mut clip = VideoClip::new("red.png", 0, 4);
        clip.fade_in_frames = 2;
        clip.fade_out_frames = 2;
        project.tracks = vec![VideoTrack::new("Fade", vec![clip])];
        let expected_alpha = [128, 255, 255, 128];
        for (frame, alpha) in expected_alpha.iter().enumerate() {
            let tex = project.render_frame(frame as u32, &store)?;
            assert_eq!(pixel(&tex, 0, 0), [255, 0, 0, *alpha]);
        }
        Ok(())
    }

    #[test]
    fn render_crossfade_blends_with_previous_clip_and_background(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut project = base_project();
        project.width = 1;
        project.height = 1;
        project.duration_frames = 4;
        project.background = [0, 0, 0, 255];
        let mut store = VideoMediaStore::new();
        store.insert("red.png", solid_frames(4, 1, 1, [255, 0, 0, 255])?)?;
        store.insert("blue.png", solid_frames(4, 1, 1, [0, 0, 255, 255])?)?;
        let first = VideoTrack::new("A", vec![VideoClip::new("red.png", 0, 4)]);
        let mut incoming = VideoClip::new("blue.png", 2, 2);
        incoming.transition_in = VideoTransition::CrossFade { frames: 2 };
        let second = VideoTrack::new("B", vec![incoming]);
        project.tracks = vec![first, second];
        assert_eq!(
            pixel(&project.render_frame(0, &store)?, 0, 0),
            [255, 0, 0, 255]
        );
        assert_eq!(
            pixel(&project.render_frame(1, &store)?, 0, 0),
            [255, 0, 0, 255]
        );
        assert_eq!(
            pixel(&project.render_frame(2, &store)?, 0, 0),
            [170, 0, 85, 255]
        );
        assert_eq!(
            pixel(&project.render_frame(3, &store)?, 0, 0),
            [85, 0, 170, 255]
        );

        let mut solo = VideoClip::new("blue.png", 0, 1);
        solo.transition_in = VideoTransition::CrossFade { frames: 1 };
        project.background = [255, 0, 0, 255];
        project.tracks = vec![VideoTrack::new("Solo", vec![solo])];
        let blended = project.render_frame(0, &store)?;
        assert_eq!(pixel(&blended, 0, 0), [127, 0, 128, 255]);
        Ok(())
    }

    #[test]
    fn render_errors_for_missing_media_and_frames() -> Result<(), Box<dyn std::error::Error>> {
        let mut project = base_project();
        project.width = 1;
        project.height = 1;
        project.duration_frames = 4;
        project.tracks = vec![VideoTrack::new("T", vec![VideoClip::new("clip.png", 0, 2)])];
        let empty = VideoMediaStore::new();
        assert!(matches!(
            project.render_frame(0, &empty),
            Err(VideoError::MissingMedia(ref key)) if key == "clip.png"
        ));
        let store = store_with("clip.png", solid_texture(1, 1, [1, 2, 3, 255])?)?;
        project.tracks[0].clips[0].source_start_frame = 0;
        project.tracks[0].clips[0].duration_frames = 2;
        assert!(matches!(
            project.render_frame(1, &store),
            Err(VideoError::MissingFrame {
                frame: 1,
                frames: 1,
                ..
            })
        ));
        project.tracks[0].clips[0].source_start_frame = MAX_VIDEO_MEDIA_FRAMES as u32;
        project.tracks[0].clips[0].duration_frames = 1;
        project.tracks[0].clips[0].start_frame = 0;
        assert!(matches!(
            project.render_frame(0, &store),
            Err(VideoError::InvalidClip { .. })
        ));
        project.tracks[0].clips[0].source_start_frame = 0;
        project.tracks[0].muted = true;
        project.render_frame(0, &empty)?;
        project.tracks[0].muted = false;
        project.tracks[0].opacity = 0.0;
        project.render_frame(0, &empty)?;
        project.tracks[0].opacity = 1.0;
        project.fps = 0;
        assert!(matches!(
            project.render_frame(0, &store),
            Err(VideoError::InvalidFps(0))
        ));
        Ok(())
    }

    #[test]
    fn media_validation_and_store_limits() -> Result<(), Box<dyn std::error::Error>> {
        assert!(matches!(
            VideoMedia::new(Vec::new()),
            Err(VideoError::InvalidMedia { .. })
        ));
        let mut bad = solid_texture(2, 2, [0; 4])?;
        bad.rgba8.pop();
        assert!(matches!(
            VideoMedia::single(bad),
            Err(VideoError::InvalidMedia { .. })
        ));
        let mut store = VideoMediaStore::new();
        assert!(matches!(
            store.insert("/bad", VideoMedia::single(solid_texture(1, 1, [0; 4])?)?),
            Err(VideoError::InvalidMediaKey { .. })
        ));
        store.insert("ok.png", VideoMedia::single(solid_texture(1, 1, [0; 4])?)?)?;
        assert_eq!(store.len(), 1);
        assert!(store.contains_key("ok.png"));
        assert_eq!(store.keys().collect::<Vec<_>>(), vec!["ok.png"]);
        assert!(store.remove("ok.png").is_some());
        assert!(store.is_empty());
        for index in 0..MAX_VIDEO_MEDIA_ENTRIES {
            store.insert(
                format!("m{index}.png"),
                VideoMedia::single(solid_texture(1, 1, [0; 4])?)?,
            )?;
        }
        assert!(matches!(
            store.insert(
                "extra.png",
                VideoMedia::single(solid_texture(1, 1, [0; 4])?)?
            ),
            Err(VideoError::LimitExceeded { .. })
        ));
        Ok(())
    }

    #[test]
    fn render_grade_applied_and_no_grade_is_byte_identical(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut project = base_project();
        project.width = 2;
        project.height = 1;
        project.duration_frames = 1;
        project.background = [0, 0, 0, 255];
        let source = solid_texture(2, 1, [200, 40, 40, 255])?;
        let store = store_with("clip.png", source)?;
        project.tracks = vec![VideoTrack::new("T", vec![VideoClip::new("clip.png", 0, 1)])];
        let plain = project.render_frame(0, &store)?;
        assert_eq!(pixel(&plain, 0, 0), [200, 40, 40, 255]);

        let grade = ColorGradeSettings {
            tone_map: ToneMapOperator::None,
            gamma: 1.0,
            saturation: 0.0,
            ..ColorGradeSettings::default()
        };
        project.grade = Some(grade);
        let graded = project.render_frame(0, &store)?;
        let expected = grade.apply_to_image_asset(&plain)?;
        assert_eq!(graded, expected);
        let gray = pixel(&graded, 0, 0);
        assert_eq!(gray[0], gray[1]);
        assert_eq!(gray[1], gray[2]);
        assert_eq!(gray[3], 255);
        Ok(())
    }

    #[test]
    fn encode_and_export_png_round_trip_and_cleanup() -> Result<(), Box<dyn std::error::Error>> {
        let mut project = base_project();
        project.width = 2;
        project.height = 2;
        project.duration_frames = 1;
        project.background = [1, 2, 3, 255];
        let store = VideoMediaStore::new();
        let bytes = project.encode_frame_png(0, &store)?;
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        let decoded = image::decode_png(&bytes)?;
        assert_eq!(decoded, project.render_frame(0, &store)?);

        let directory = TempDir::new("export")?;
        let target = directory.path.join("frame_0.png");
        project.export_frame_png(0, &store, &target)?;
        assert_eq!(fs::read(&target)?, bytes);
        let entries: Vec<String> = fs::read_dir(&directory.path)?
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["frame_0.png".to_owned()]);

        assert!(matches!(
            project.export_frame_png(1, &store, &target),
            Err(VideoError::FrameOutOfRange { .. })
        ));
        let missing_parent = directory.path.join("missing").join("frame.png");
        assert!(matches!(
            project.export_frame_png(0, &store, &missing_parent),
            Err(VideoError::ExportIo { .. })
        ));
        assert!(matches!(
            project.export_frame_png(0, &store, Path::new("")),
            Err(VideoError::InvalidExportPath { .. })
        ));
        assert_eq!(super::encode_frame_png(&project, 0, &store)?, bytes);
        assert_eq!(
            super::render_frame(&project, 0, &store)?,
            project.render_frame(0, &store)?
        );
        super::export_frame_png(&project, 0, &store, &target)?;
        Ok(())
    }

    #[test]
    fn ogon_round_trip_full_and_minimal_is_canonical() -> Result<(), Box<dyn std::error::Error>> {
        let project = full_project()?;
        let text = project.to_ogon_string()?;
        let text_again = project.to_ogon_string()?;
        assert_eq!(text, text_again);
        assert!(text.contains("#!ogon version 1.0"));
        assert!(text.contains("#!format \"3tone.video.project\""));
        assert!(text.contains("#!schema \"1\""));
        assert!(text.contains("@VideoProject project"));
        let parsed = VideoProject::from_ogon_string(&text)?;
        assert_eq!(parsed, project);
        assert_eq!(parsed.to_ogon_string()?, text);
        let document = project.to_ogon_document()?;
        assert_eq!(VideoProject::from_ogon_document(&document)?, project);

        let minimal = base_project();
        let minimal_text = minimal.to_ogon_string()?;
        assert_eq!(VideoProject::from_ogon_string(&minimal_text)?, minimal);
        assert!(minimal_text.contains("grade=null"));
        Ok(())
    }

    #[test]
    fn ogon_rejects_json_empty_oversize_and_metadata_mismatch(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let project = base_project();
        assert!(matches!(
            VideoProject::from_ogon_string("{\"name\":\"x\"}"),
            Err(VideoError::JsonNotAllowed)
        ));
        assert!(matches!(
            VideoProject::from_ogon_string("[1, 2, 3]"),
            Err(VideoError::JsonNotAllowed)
        ));
        assert!(matches!(
            VideoProject::from_ogon_string("   "),
            Err(VideoError::Serialization(_))
        ));
        let huge = " ".repeat(MAX_VIDEO_OGON_BYTES + 1);
        assert!(matches!(
            VideoProject::from_ogon_string(&huge),
            Err(VideoError::OgonTooLarge { .. })
        ));
        assert!(matches!(
            VideoProject::from_ogon_string("@VideoProject project ("),
            Err(VideoError::Ogon(_))
        ));

        let text = project.to_ogon_string()?;
        let bad_format = text.replace("3tone.video.project", "3tone.video.other");
        assert!(matches!(
            VideoProject::from_ogon_string(&bad_format),
            Err(VideoError::UnsupportedFormat(_))
        ));
        let bad_schema = text.replace("#!schema \"1\"", "#!schema \"2\"");
        assert!(matches!(
            VideoProject::from_ogon_string(&bad_schema),
            Err(VideoError::UnsupportedSchema(_))
        ));
        let missing_schema = text.replace("#!schema \"1\"\n", "");
        assert!(matches!(
            VideoProject::from_ogon_string(&missing_schema),
            Err(VideoError::Serialization(_))
        ));
        let with_author = text.replace("#!schema \"1\"", "#!schema \"1\"\n#!author \"someone\"");
        assert!(matches!(
            VideoProject::from_ogon_string(&with_author),
            Err(VideoError::Serialization(_))
        ));
        let with_description =
            text.replace("#!schema \"1\"", "#!schema \"1\"\n#!description \"text\"");
        assert!(matches!(
            VideoProject::from_ogon_string(&with_description),
            Err(VideoError::Serialization(_))
        ));
        let with_unknown_meta = text.replace("#!schema \"1\"", "#!schema \"1\"\n#!extra \"x\"");
        assert!(matches!(
            VideoProject::from_ogon_string(&with_unknown_meta),
            Err(VideoError::Serialization(_))
        ));
        Ok(())
    }

    #[test]
    fn ogon_rejects_unknown_missing_duplicate_and_broken_fields(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let project = full_project()?;
        let text = project.to_ogon_string()?;
        let unknown_field = text.replace("fps=60", "fps=60, extra=1");
        assert!(VideoProject::from_ogon_string(&unknown_field).is_err());
        let missing_field = text.replace(", fps=60", "");
        assert!(VideoProject::from_ogon_string(&missing_field).is_err());
        let wrong_type = text.replace("fps=60", "fps=\"60\"");
        assert!(VideoProject::from_ogon_string(&wrong_type).is_err());
        let bad_tone_map = text.replace("tone_map=\"filmic\"", "tone_map=\"wat\"");
        assert!(VideoProject::from_ogon_string(&bad_tone_map).is_err());
        let bad_transition = text.replace("kind=\"crossfade\"", "kind=\"wipe\"");
        assert!(VideoProject::from_ogon_string(&bad_transition).is_err());
        let bad_cut_frames = text.replace("frames=0, kind=\"cut\"", "frames=2, kind=\"cut\"");
        assert!(VideoProject::from_ogon_string(&bad_cut_frames).is_err());
        let bad_number = text.replace("fps=60", "fps=999");
        assert!(matches!(
            VideoProject::from_ogon_string(&bad_number),
            Err(VideoError::InvalidFps(999))
        ));
        let bad_nan = text.replace("opacity=0.75", "opacity=NaN");
        assert!(VideoProject::from_ogon_string(&bad_nan).is_err());
        let extra_in_transform = text.replace("offset_x=-12", "offset_x=-12, extra=1");
        assert!(VideoProject::from_ogon_string(&extra_in_transform).is_err());
        let duplicate = "#!ogon version 1.0\n#!format \"3tone.video.project\"\n#!schema \"1\"\n@VideoProject project (name=\"a\", name=\"b\")\n";
        assert!(VideoProject::from_ogon_string(duplicate).is_err());
        Ok(())
    }

    #[test]
    fn ogon_document_mutations_reject_shapes_limits_and_bad_values(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let project = full_project()?;
        let document = project.to_ogon_document()?;

        let mut wrong_type = document.clone();
        if let Some(node) = wrong_type.graph.nodes.first_mut() {
            node.attributes.insert(
                "background".to_owned(),
                OgonValue::Array(vec![OgonValue::Int(1)]),
            );
        }
        assert!(matches!(
            VideoProject::from_ogon_document(&wrong_type),
            Err(VideoError::Serialization(_))
        ));

        let mut nan_grade = document.clone();
        if let Some(node) = nan_grade.graph.nodes.first_mut() {
            if let Some(OgonValue::Object(grade)) = node.attributes.get_mut("grade") {
                grade.insert("gamma".to_owned(), OgonValue::Float(f64::NAN));
            }
        }
        assert!(matches!(
            VideoProject::from_ogon_document(&nan_grade),
            Err(VideoError::Serialization(_))
        ));

        let mut bad_grade_range = document.clone();
        if let Some(node) = bad_grade_range.graph.nodes.first_mut() {
            if let Some(OgonValue::Object(grade)) = node.attributes.get_mut("grade") {
                grade.insert("saturation".to_owned(), OgonValue::Float(9.0));
            }
        }
        assert!(matches!(
            VideoProject::from_ogon_document(&bad_grade_range),
            Err(VideoError::ColorGrade(_))
        ));

        let mut extra_node = document.clone();
        assert!(extra_node
            .graph
            .add_node(OgonNode::new("Other", "other"))
            .is_ok());
        assert!(matches!(
            VideoProject::from_ogon_document(&extra_node),
            Err(VideoError::Serialization(_))
        ));

        let mut too_many_tracks = document.clone();
        if let Some(node) = too_many_tracks.graph.nodes.first_mut() {
            let mut track = BTreeMap::new();
            track.insert("name".to_owned(), OgonValue::String("T".to_owned()));
            track.insert("muted".to_owned(), OgonValue::Bool(false));
            track.insert("opacity".to_owned(), OgonValue::Float(1.0));
            track.insert("clips".to_owned(), OgonValue::Array(Vec::new()));
            node.attributes.insert(
                "tracks".to_owned(),
                OgonValue::Array(vec![OgonValue::Object(track); MAX_VIDEO_TRACKS + 1]),
            );
        }
        assert!(matches!(
            VideoProject::from_ogon_document(&too_many_tracks),
            Err(VideoError::LimitExceeded { .. })
        ));

        let mut overflow_frame = document;
        if let Some(node) = overflow_frame.graph.nodes.first_mut() {
            node.attributes
                .insert("width".to_owned(), OgonValue::Int(i64::MAX));
        }
        assert!(matches!(
            VideoProject::from_ogon_document(&overflow_frame),
            Err(VideoError::Serialization(_))
        ));
        Ok(())
    }

    #[test]
    fn error_display_and_sources_are_typed() {
        let error = VideoError::MissingMedia("a.png".to_owned());
        assert!(error.to_string().contains("a.png"));
        assert!(error.source().is_none());
        let image_error = VideoError::Image(ImageError::InvalidFormat);
        assert!(image_error.source().is_some());
        let color_error = VideoError::ColorGrade(ColorGradeError::JsonNotAllowed);
        assert!(color_error.source().is_some());
    }
}
