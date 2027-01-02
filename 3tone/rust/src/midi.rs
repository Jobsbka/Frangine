//! Zero-dependency Standard MIDI File (`SMF`) parser, tempo map, timeline, and
//! deterministic sequencer core.
//!
//! Supported input: SMF format 0 (single track) and format 1 (multiple tracks
//! sharing one tempo map). Format 2 and SMPTE time divisions are rejected with
//! typed errors ([`MidiError::UnsupportedFormat`] and
//! [`MidiError::UnsupportedDivision`]).
//!
//! The parser is strict about chunk boundaries, `VLQ` bounds, data bytes, and
//! meta-event payloads. Limits are expressed by `MAX_*` constants and reported
//! as [`MidiError::LimitExceeded`]. All public APIs are deterministic; timeline
//! preparation should happen outside real-time audio callbacks.

use crate::audio::{AudioBuffer, AudioError, AudioSpec};
use crate::audio_asset::{AudioAsset, AudioAssetError};
use crate::ogon::{OgonDocument, OgonError, OgonMetadata, OgonNode, OgonValue};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::path::Path;

/// Maximum accepted SMF byte length.
pub const MAX_MIDI_FILE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum number of tracks accepted in one file.
pub const MAX_TRACKS: usize = 256;
/// Maximum number of events accepted in one track.
pub const MAX_EVENTS_PER_TRACK: usize = 262_144;
/// Maximum number of events accepted across all tracks of one file.
pub const MAX_TOTAL_EVENTS: usize = 1_000_000;
/// Maximum payload length in bytes for one meta or `SysEx` event.
pub const MAX_EVENT_DATA_BYTES: usize = 1_048_576;
/// Maximum number of events returned by a single sequencer call.
pub const MAX_SEQUENCER_EVENTS_PER_CALL: usize = 65_536;
/// Default MIDI tempo: 500000 microseconds per quarter note (120 BPM).
pub const DEFAULT_TEMPO_MICROS_PER_QUARTER: u32 = 500_000;
/// Center value of a 14-bit pitch bend message.
pub const PITCH_BEND_CENTER: u16 = 0x2000;
/// Maximum value of a 14-bit pitch bend message.
pub const PITCH_BEND_MAX: u16 = 0x3FFF;

/// Typed errors produced by SMF parsing, tempo conversion, and sequencing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MidiError {
    /// Header magic, length, or track count is invalid.
    InvalidHeader,
    /// Track chunk magic/length is invalid or the track has no end-of-track event.
    InvalidChunk,
    /// Input ended before the required bytes were available.
    UnexpectedEof,
    /// Variable-length quantity is malformed (more than four bytes or truncated).
    InvalidVlq,
    /// Status byte is unknown, missing, or invalid in SMF.
    InvalidStatus,
    /// Format 2 or another unsupported format number.
    UnsupportedFormat,
    /// SMPTE time division is not supported.
    UnsupportedDivision,
    /// A configured size/count/event limit was exceeded.
    LimitExceeded,
    /// Meta event has an invalid length or value.
    InvalidMeta,
    /// Event data byte is out of range or a value is otherwise invalid.
    InvalidData,
    /// Time argument or resulting time is non-finite or out of range.
    InvalidTime,
}

impl fmt::Display for MidiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHeader => f.write_str("ошибка MIDI: некорректный заголовок SMF"),
            Self::InvalidChunk => f.write_str("ошибка MIDI: некорректный блок трека"),
            Self::UnexpectedEof => f.write_str("ошибка MIDI: неожиданный конец файла"),
            Self::InvalidVlq => f.write_str("ошибка MIDI: некорректное значение VLQ"),
            Self::InvalidStatus => f.write_str("ошибка MIDI: некорректный статус события"),
            Self::UnsupportedFormat => f.write_str("ошибка MIDI: неподдерживаемый формат SMF"),
            Self::UnsupportedDivision => {
                f.write_str("ошибка MIDI: неподдерживаемое деление времени")
            }
            Self::LimitExceeded => f.write_str("ошибка MIDI: превышен допустимый лимит"),
            Self::InvalidMeta => f.write_str("ошибка MIDI: некорректное мета-событие"),
            Self::InvalidData => f.write_str("ошибка MIDI: некорректные данные события"),
            Self::InvalidTime => f.write_str("ошибка MIDI: некорректное время"),
        }
    }
}

impl std::error::Error for MidiError {}

/// Supported SMF container formats.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MidiFormat {
    /// Format 0: exactly one track.
    Format0,
    /// Format 1: one or more tracks sharing a tempo map.
    Format1,
}

/// Parsed Standard MIDI File.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MidiFile {
    /// Container format (format 0 or format 1).
    pub format: MidiFormat,
    /// Ticks per quarter note (bit 15 is clear, value is nonzero).
    pub division: u16,
    /// Tracks in file order.
    pub tracks: Vec<MidiTrack>,
}

/// One parsed track with delta-timed events.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MidiTrack {
    /// Events in file order. Deltas are relative to the previous event.
    pub events: Vec<MidiEvent>,
    /// First track-name meta event (type 0x03), if present.
    pub name: Option<String>,
}

/// One delta-timed MIDI event.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MidiEvent {
    /// Ticks since the previous event of the same track.
    pub delta_ticks: u32,
    /// Event payload.
    pub kind: MidiEventKind,
}

/// Kind of a parsed MIDI event.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MidiEventKind {
    /// Channel voice message.
    Channel(MidiMessage),
    /// Meta event (`0xFF`).
    Meta(MidiMeta),
    /// `SysEx` payload bytes (status byte `0xF0` or escape `0xF7` is not included).
    SysEx {
        /// Raw payload bytes after the status byte and length field.
        data: Vec<u8>,
    },
}

/// Typed channel voice message.
///
/// Note-on messages with velocity 0 are normalized by the parser into
/// [`MidiMessage::NoteOff`] with velocity 0.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MidiMessage {
    /// Note off (`0x8n`).
    NoteOff {
        /// MIDI channel (0..=15).
        channel: u8,
        /// MIDI key number (0..=127).
        key: u8,
        /// Release velocity (0..=127).
        velocity: u8,
    },
    /// Note on (`0x9n`); velocity is always in 1..=127 after parsing.
    NoteOn {
        /// MIDI channel (0..=15).
        channel: u8,
        /// MIDI key number (0..=127).
        key: u8,
        /// Attack velocity (1..=127).
        velocity: u8,
    },
    /// Polyphonic key pressure (`0xAn`).
    PolyPressure {
        /// MIDI channel (0..=15).
        channel: u8,
        /// MIDI key number (0..=127).
        key: u8,
        /// Pressure value (0..=127).
        pressure: u8,
    },
    /// Control change (`0xBn`).
    ControlChange {
        /// MIDI channel (0..=15).
        channel: u8,
        /// Controller number (0..=127).
        controller: u8,
        /// Controller value (0..=127).
        value: u8,
    },
    /// Program change (`0xCn`).
    ProgramChange {
        /// MIDI channel (0..=15).
        channel: u8,
        /// Program number (0..=127).
        program: u8,
    },
    /// Channel pressure (`0xDn`).
    ChannelPressure {
        /// MIDI channel (0..=15).
        channel: u8,
        /// Pressure value (0..=127).
        pressure: u8,
    },
    /// Pitch bend (`0xEn`) with a raw 14-bit value centered at 8192 (`0x2000`).
    PitchBend {
        /// MIDI channel (0..=15).
        channel: u8,
        /// Raw 14-bit value (0..=16383).
        value: u16,
    },
}

impl MidiMessage {
    /// Return the MIDI channel (0..=15) of this channel message.
    #[must_use]
    pub const fn channel(self) -> u8 {
        match self {
            Self::NoteOff { channel, .. }
            | Self::NoteOn { channel, .. }
            | Self::PolyPressure { channel, .. }
            | Self::ControlChange { channel, .. }
            | Self::ProgramChange { channel, .. }
            | Self::ChannelPressure { channel, .. }
            | Self::PitchBend { channel, .. } => channel,
        }
    }
}

/// Text meta-event categories (`0x01`, `0x02`, `0x04`..=`0x09`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MetaTextKind {
    /// General text (`0x01`).
    Text,
    /// Copyright notice (`0x02`).
    Copyright,
    /// Instrument name (`0x04`).
    InstrumentName,
    /// Lyric (`0x05`).
    Lyric,
    /// Marker (`0x06`).
    Marker,
    /// Cue point (`0x07`).
    CuePoint,
    /// Program name (`0x08`).
    ProgramName,
    /// Device name (`0x09`).
    DeviceName,
}

impl MetaTextKind {
    fn from_meta_type(meta_type: u8) -> Option<Self> {
        match meta_type {
            0x01 => Some(Self::Text),
            0x02 => Some(Self::Copyright),
            0x04 => Some(Self::InstrumentName),
            0x05 => Some(Self::Lyric),
            0x06 => Some(Self::Marker),
            0x07 => Some(Self::CuePoint),
            0x08 => Some(Self::ProgramName),
            0x09 => Some(Self::DeviceName),
            _ => None,
        }
    }
}

/// Typed meta event payload.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MidiMeta {
    /// Set tempo (`0x51`): microseconds per quarter note (nonzero).
    Tempo {
        /// Microseconds per quarter note.
        microseconds_per_quarter: u32,
    },
    /// Time signature (`0x58`).
    TimeSignature {
        /// Numerator (nonzero).
        numerator: u8,
        /// Power-of-two exponent of the denominator (0 means whole note, 2 means quarter).
        denominator_pow2: u8,
        /// MIDI clocks per metronome click.
        clocks_per_click: u8,
        /// Notated 32nd notes per MIDI quarter note.
        thirty_seconds_per_quarter: u8,
    },
    /// Key signature (`0x59`).
    KeySignature {
        /// Number of sharps (positive) or flats (negative), in -7..=7.
        sharps_flats: i8,
        /// `true` for minor, `false` for major.
        minor: bool,
    },
    /// Track name (`0x03`).
    TrackName(String),
    /// Text-like meta event decoded as UTF-8 with lossy replacement.
    Text {
        /// Text event category.
        kind: MetaTextKind,
        /// Decoded text.
        text: String,
    },
    /// End of track (`0x2F`); always the last event of a parsed track.
    EndOfTrack,
    /// Unknown meta event preserved with its raw payload.
    Unknown {
        /// Raw meta type byte.
        meta_type: u8,
        /// Raw payload bytes.
        data: Vec<u8>,
    },
}

/// A note pair produced from note-on/note-off messages.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NoteEvent {
    /// Track index in the source file.
    pub track: usize,
    /// MIDI channel (0..=15).
    pub channel: u8,
    /// MIDI key number (0..=127).
    pub key: u8,
    /// Note-on velocity (1..=127).
    pub velocity: u8,
    /// Absolute start tick.
    pub start_tick: u64,
    /// Duration in ticks (may be zero).
    pub duration_ticks: u64,
}

/// One tempo-map entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TempoEvent {
    /// Absolute tick where this tempo starts.
    pub tick: u64,
    /// Microseconds per quarter note (nonzero).
    pub microseconds_per_quarter: u32,
}

/// Deterministic piecewise-linear tempo map from ticks to seconds.
#[derive(Clone, Debug)]
pub struct TempoMap {
    division: u32,
    events: Vec<TempoEvent>,
    start_seconds: Vec<f64>,
}

impl TempoMap {
    /// Build a tempo map from explicit events.
    ///
    /// Events are stably sorted by tick; multiple events at the same tick keep
    /// the last one in input order. A default 500000 microseconds-per-quarter
    /// entry is inserted at tick 0 when no explicit event covers tick 0.
    pub fn from_events(division: u32, events: &[TempoEvent]) -> Result<Self, MidiError> {
        if division == 0 || division > 0x7FFF {
            return Err(MidiError::InvalidData);
        }
        for event in events {
            if event.microseconds_per_quarter == 0 {
                return Err(MidiError::InvalidMeta);
            }
        }
        let mut normalized = events.to_vec();
        normalized.sort_by_key(|event| event.tick);
        let mut collapsed: Vec<TempoEvent> = Vec::with_capacity(normalized.len() + 1);
        for event in normalized {
            match collapsed.last_mut() {
                Some(last) if last.tick == event.tick => {
                    last.microseconds_per_quarter = event.microseconds_per_quarter;
                }
                _ => collapsed.push(event),
            }
        }
        let has_zero_segment = matches!(collapsed.first(), Some(event) if event.tick == 0);
        if !has_zero_segment {
            collapsed.insert(
                0,
                TempoEvent {
                    tick: 0,
                    microseconds_per_quarter: DEFAULT_TEMPO_MICROS_PER_QUARTER,
                },
            );
        }
        let mut start_seconds = Vec::with_capacity(collapsed.len());
        let mut seconds = 0.0_f64;
        start_seconds.push(0.0_f64);
        for index in 1..collapsed.len() {
            let previous = collapsed[index - 1];
            let current = collapsed[index];
            let delta_ticks = current.tick - previous.tick;
            let delta_seconds = (delta_ticks as f64) * f64::from(previous.microseconds_per_quarter)
                / (f64::from(division) * 1_000_000.0);
            if !delta_seconds.is_finite() || delta_seconds < 0.0 {
                return Err(MidiError::LimitExceeded);
            }
            seconds += delta_seconds;
            if !seconds.is_finite() {
                return Err(MidiError::LimitExceeded);
            }
            start_seconds.push(seconds);
        }
        Ok(Self {
            division,
            events: collapsed,
            start_seconds,
        })
    }

    /// Return the normalized tempo segments, always starting at tick 0.
    #[must_use]
    pub fn events(&self) -> &[TempoEvent] {
        &self.events
    }

    /// Return ticks per quarter note for this tempo map.
    #[must_use]
    pub fn division(&self) -> u32 {
        self.division
    }

    /// Convert an absolute tick to seconds using the piecewise tempo map.
    pub fn ticks_to_seconds(&self, tick: u64) -> Result<f64, MidiError> {
        let index = self.segment_index(tick);
        let segment = self.events[index];
        let delta_ticks = tick - segment.tick;
        let delta_seconds = (delta_ticks as f64) * f64::from(segment.microseconds_per_quarter)
            / (f64::from(self.division) * 1_000_000.0);
        let seconds = self.start_seconds[index] + delta_seconds;
        if !seconds.is_finite() || seconds < 0.0 {
            return Err(MidiError::LimitExceeded);
        }
        Ok(seconds)
    }

    fn segment_index(&self, tick: u64) -> usize {
        let mut lo = 0_usize;
        let mut hi = self.events.len();
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if self.events[mid].tick <= tick {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

impl MidiFile {
    /// Parse an SMF byte slice into the typed model.
    pub fn parse(bytes: &[u8]) -> Result<Self, MidiError> {
        if bytes.len() > MAX_MIDI_FILE_BYTES {
            return Err(MidiError::LimitExceeded);
        }
        let mut reader = Reader::new(bytes);
        let magic = reader.read_bytes(4)?;
        if magic != b"MThd" {
            return Err(MidiError::InvalidHeader);
        }
        let header_len = reader.read_u32_be()? as usize;
        if header_len < 6 {
            return Err(MidiError::InvalidHeader);
        }
        if header_len > reader.remaining() {
            return Err(MidiError::UnexpectedEof);
        }
        let header = reader.read_bytes(header_len)?;
        let format_raw = u16::from_be_bytes([header[0], header[1]]);
        let track_count = u16::from_be_bytes([header[2], header[3]]);
        let division_raw = u16::from_be_bytes([header[4], header[5]]);
        let format = match format_raw {
            0 => MidiFormat::Format0,
            1 => MidiFormat::Format1,
            _ => return Err(MidiError::UnsupportedFormat),
        };
        if format == MidiFormat::Format0 && track_count != 1 {
            return Err(MidiError::InvalidHeader);
        }
        if track_count == 0 {
            return Err(MidiError::InvalidHeader);
        }
        if usize::from(track_count) > MAX_TRACKS {
            return Err(MidiError::LimitExceeded);
        }
        if division_raw & 0x8000 != 0 {
            return Err(MidiError::UnsupportedDivision);
        }
        if division_raw == 0 {
            return Err(MidiError::InvalidData);
        }
        let mut tracks = Vec::with_capacity(usize::from(track_count));
        let mut total_events = 0_usize;
        for _ in 0..track_count {
            let track_magic = reader.read_bytes(4)?;
            if track_magic != b"MTrk" {
                return Err(MidiError::InvalidChunk);
            }
            let track_len = reader.read_u32_be()? as usize;
            if track_len > reader.remaining() {
                return Err(MidiError::InvalidChunk);
            }
            let chunk = reader.read_bytes(track_len)?;
            let track = parse_track(chunk, &mut total_events)?;
            tracks.push(track);
        }
        Ok(Self {
            format,
            division: division_raw,
            tracks,
        })
    }

    /// Build the deterministic tempo map from all tempo meta events.
    ///
    /// Tempo events are gathered in track order and stable-sorted by absolute
    /// tick, so at equal ticks the later track/event wins.
    pub fn tempo_map(&self) -> Result<TempoMap, MidiError> {
        let mut tempo_events = Vec::new();
        for track in &self.tracks {
            let mut tick = 0_u64;
            for event in &track.events {
                tick = tick
                    .checked_add(u64::from(event.delta_ticks))
                    .ok_or(MidiError::LimitExceeded)?;
                if let MidiEventKind::Meta(MidiMeta::Tempo {
                    microseconds_per_quarter,
                }) = &event.kind
                {
                    tempo_events.push(TempoEvent {
                        tick,
                        microseconds_per_quarter: *microseconds_per_quarter,
                    });
                }
            }
        }
        TempoMap::from_events(u32::from(self.division), &tempo_events)
    }

    /// Convert an absolute tick to seconds using this file's tempo map.
    pub fn ticks_to_seconds(&self, tick: u64) -> Result<f64, MidiError> {
        self.tempo_map()?.ticks_to_seconds(tick)
    }

    /// Return the duration in seconds of the longest track (including its
    /// end-of-track delta).
    pub fn duration_seconds(&self) -> Result<f64, MidiError> {
        let mut max_tick = 0_u64;
        for track in &self.tracks {
            let ticks = track.total_ticks()?;
            if ticks > max_tick {
                max_tick = ticks;
            }
        }
        self.ticks_to_seconds(max_tick)
    }

    /// Convert note-on/note-off pairs into deterministic note events.
    ///
    /// Contract: overlapping note-ons with the same `(channel, key)` are closed
    /// in FIFO order; unmatched note-offs are ignored; notes still open at the
    /// end of a track are closed at the track's total tick (sum of deltas).
    /// The result is sorted by `(start_tick, track, channel, key, duration,
    /// velocity)`.
    pub fn to_note_events(&self) -> Result<Vec<NoteEvent>, MidiError> {
        let mut notes = Vec::new();
        for (track_index, track) in self.tracks.iter().enumerate() {
            let mut tick = 0_u64;
            let mut open: BTreeMap<(u8, u8), VecDeque<OpenNote>> = BTreeMap::new();
            for event in &track.events {
                tick = tick
                    .checked_add(u64::from(event.delta_ticks))
                    .ok_or(MidiError::LimitExceeded)?;
                let message = match &event.kind {
                    MidiEventKind::Channel(message) => *message,
                    _ => continue,
                };
                match message {
                    MidiMessage::NoteOn {
                        channel,
                        key,
                        velocity,
                    } if velocity > 0 => {
                        open.entry((channel, key)).or_default().push_back(OpenNote {
                            start_tick: tick,
                            velocity,
                        });
                    }
                    MidiMessage::NoteOff { channel, key, .. }
                    | MidiMessage::NoteOn {
                        channel,
                        key,
                        velocity: 0,
                    } => {
                        if let Some(queue) = open.get_mut(&(channel, key)) {
                            if let Some(note) = queue.pop_front() {
                                notes.push(NoteEvent {
                                    track: track_index,
                                    channel,
                                    key,
                                    velocity: note.velocity,
                                    start_tick: note.start_tick,
                                    duration_ticks: tick - note.start_tick,
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }
            let end_tick = tick;
            for ((channel, key), queue) in open {
                for note in queue {
                    notes.push(NoteEvent {
                        track: track_index,
                        channel,
                        key,
                        velocity: note.velocity,
                        start_tick: note.start_tick,
                        duration_ticks: end_tick - note.start_tick,
                    });
                }
            }
        }
        notes.sort_by(|left, right| {
            (
                left.start_tick,
                left.track,
                left.channel,
                left.key,
                left.duration_ticks,
                left.velocity,
            )
                .cmp(&(
                    right.start_tick,
                    right.track,
                    right.channel,
                    right.key,
                    right.duration_ticks,
                    right.velocity,
                ))
        });
        Ok(notes)
    }
}

impl MidiTrack {
    /// Return the total tick span of this track (sum of all event deltas,
    /// including the end-of-track delta).
    pub fn total_ticks(&self) -> Result<u64, MidiError> {
        let mut total = 0_u64;
        for event in &self.events {
            total = total
                .checked_add(u64::from(event.delta_ticks))
                .ok_or(MidiError::LimitExceeded)?;
        }
        Ok(total)
    }
}

#[derive(Clone, Copy)]
struct OpenNote {
    start_tick: u64,
    velocity: u8,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    fn peek_u8(&self) -> Result<u8, MidiError> {
        self.data
            .get(self.pos)
            .copied()
            .ok_or(MidiError::UnexpectedEof)
    }

    fn read_u8(&mut self) -> Result<u8, MidiError> {
        let byte = self.peek_u8()?;
        self.pos += 1;
        Ok(byte)
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], MidiError> {
        if len > self.remaining() {
            return Err(MidiError::UnexpectedEof);
        }
        let end = self.pos + len;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(MidiError::UnexpectedEof)?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u32_be(&mut self) -> Result<u32, MidiError> {
        let bytes = self.read_bytes(4)?;
        Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_vlq(&mut self) -> Result<u32, MidiError> {
        let mut value = 0_u32;
        for index in 0..4 {
            let byte = self.read_u8()?;
            value = (value << 7) | u32::from(byte & 0x7F);
            if byte & 0x80 == 0 {
                return Ok(value);
            }
            if index == 3 {
                return Err(MidiError::InvalidVlq);
            }
        }
        Err(MidiError::InvalidVlq)
    }
}

fn parse_track(data: &[u8], total_events: &mut usize) -> Result<MidiTrack, MidiError> {
    let mut reader = Reader::new(data);
    let mut events = Vec::new();
    let mut name: Option<String> = None;
    let mut running_status: Option<u8> = None;
    let mut absolute_tick = 0_u64;
    loop {
        if reader.remaining() == 0 {
            return Err(MidiError::InvalidChunk);
        }
        let delta = reader.read_vlq()?;
        absolute_tick = absolute_tick
            .checked_add(u64::from(delta))
            .ok_or(MidiError::LimitExceeded)?;
        if reader.remaining() == 0 {
            return Err(MidiError::UnexpectedEof);
        }
        let first = reader.peek_u8()?;
        let status = if first < 0x80 {
            match running_status {
                Some(status) => status,
                None => return Err(MidiError::InvalidStatus),
            }
        } else {
            reader.read_u8()?
        };
        let kind = if (0x80..=0xEF).contains(&status) {
            running_status = Some(status);
            MidiEventKind::Channel(read_channel_message(&mut reader, status)?)
        } else if status == 0xFF {
            running_status = None;
            let meta = read_meta_event(&mut reader)?;
            if name.is_none() {
                if let MidiMeta::TrackName(text) = &meta {
                    name = Some(text.clone());
                }
            }
            MidiEventKind::Meta(meta)
        } else if status == 0xF0 || status == 0xF7 {
            running_status = None;
            let payload_len = read_bounded_length(&mut reader)?;
            let payload = reader.read_bytes(payload_len)?.to_vec();
            MidiEventKind::SysEx { data: payload }
        } else {
            return Err(MidiError::InvalidStatus);
        };
        let is_eot = matches!(kind, MidiEventKind::Meta(MidiMeta::EndOfTrack));
        if events.len() >= MAX_EVENTS_PER_TRACK || *total_events >= MAX_TOTAL_EVENTS {
            return Err(MidiError::LimitExceeded);
        }
        events.push(MidiEvent {
            delta_ticks: delta,
            kind,
        });
        *total_events += 1;
        if is_eot {
            break;
        }
    }
    Ok(MidiTrack { events, name })
}

fn read_bounded_length(reader: &mut Reader<'_>) -> Result<usize, MidiError> {
    let raw = reader.read_vlq()?;
    let length = raw as usize;
    if length > MAX_EVENT_DATA_BYTES {
        return Err(MidiError::LimitExceeded);
    }
    Ok(length)
}

fn read_data_byte(reader: &mut Reader<'_>) -> Result<u8, MidiError> {
    let byte = reader.read_u8()?;
    if byte >= 0x80 {
        return Err(MidiError::InvalidData);
    }
    Ok(byte)
}

fn read_channel_message(reader: &mut Reader<'_>, status: u8) -> Result<MidiMessage, MidiError> {
    let channel = status & 0x0F;
    let message = match status & 0xF0 {
        0x80 => {
            let key = read_data_byte(reader)?;
            let velocity = read_data_byte(reader)?;
            MidiMessage::NoteOff {
                channel,
                key,
                velocity,
            }
        }
        0x90 => {
            let key = read_data_byte(reader)?;
            let velocity = read_data_byte(reader)?;
            if velocity == 0 {
                MidiMessage::NoteOff {
                    channel,
                    key,
                    velocity: 0,
                }
            } else {
                MidiMessage::NoteOn {
                    channel,
                    key,
                    velocity,
                }
            }
        }
        0xA0 => {
            let key = read_data_byte(reader)?;
            let pressure = read_data_byte(reader)?;
            MidiMessage::PolyPressure {
                channel,
                key,
                pressure,
            }
        }
        0xB0 => {
            let controller = read_data_byte(reader)?;
            let value = read_data_byte(reader)?;
            MidiMessage::ControlChange {
                channel,
                controller,
                value,
            }
        }
        0xC0 => {
            let program = read_data_byte(reader)?;
            MidiMessage::ProgramChange { channel, program }
        }
        0xD0 => {
            let pressure = read_data_byte(reader)?;
            MidiMessage::ChannelPressure { channel, pressure }
        }
        0xE0 => {
            let lsb = read_data_byte(reader)?;
            let msb = read_data_byte(reader)?;
            let value = u16::from(lsb) | (u16::from(msb) << 7);
            MidiMessage::PitchBend { channel, value }
        }
        _ => return Err(MidiError::InvalidStatus),
    };
    Ok(message)
}

fn decode_text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn read_meta_event(reader: &mut Reader<'_>) -> Result<MidiMeta, MidiError> {
    let meta_type = reader.read_u8()?;
    let payload_len = read_bounded_length(reader)?;
    let payload = reader.read_bytes(payload_len)?;
    let meta = match meta_type {
        0x2F => {
            if payload_len != 0 {
                return Err(MidiError::InvalidMeta);
            }
            MidiMeta::EndOfTrack
        }
        0x51 => {
            if payload_len != 3 {
                return Err(MidiError::InvalidMeta);
            }
            let micros = (u32::from(payload[0]) << 16)
                | (u32::from(payload[1]) << 8)
                | u32::from(payload[2]);
            if micros == 0 {
                return Err(MidiError::InvalidMeta);
            }
            MidiMeta::Tempo {
                microseconds_per_quarter: micros,
            }
        }
        0x58 => {
            if payload_len != 4 {
                return Err(MidiError::InvalidMeta);
            }
            let numerator = payload[0];
            let denominator_pow2 = payload[1];
            if numerator == 0 || denominator_pow2 > 15 {
                return Err(MidiError::InvalidMeta);
            }
            MidiMeta::TimeSignature {
                numerator,
                denominator_pow2,
                clocks_per_click: payload[2],
                thirty_seconds_per_quarter: payload[3],
            }
        }
        0x59 => {
            if payload_len != 2 {
                return Err(MidiError::InvalidMeta);
            }
            let sharps_flats = payload[0] as i8;
            let minor_raw = payload[1];
            if !(-7..=7).contains(&sharps_flats) || minor_raw > 1 {
                return Err(MidiError::InvalidMeta);
            }
            MidiMeta::KeySignature {
                sharps_flats,
                minor: minor_raw == 1,
            }
        }
        0x03 => MidiMeta::TrackName(decode_text(payload)),
        other => match MetaTextKind::from_meta_type(other) {
            Some(kind) => MidiMeta::Text {
                kind,
                text: decode_text(payload),
            },
            None => MidiMeta::Unknown {
                meta_type,
                data: payload.to_vec(),
            },
        },
    };
    Ok(meta)
}

/// One chronological event with absolute tick and precomputed time in seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct TimelineEvent {
    /// Absolute tick in the source file.
    pub tick: u64,
    /// Time in seconds computed through the tempo map.
    pub time_seconds: f64,
    /// Track index in the source file.
    pub track_index: usize,
    /// Event index inside the track.
    pub event_index: usize,
    /// Event payload.
    pub kind: MidiEventKind,
}

/// Deterministic chronological view of all events of a MIDI file.
#[derive(Clone, Debug)]
pub struct MidiTimeline {
    tempo_map: TempoMap,
    events: Vec<TimelineEvent>,
    duration_seconds: f64,
}

impl MidiTimeline {
    /// Build a sorted timeline from a parsed MIDI file.
    ///
    /// Events are sorted by `(tick, track_index, event_index)`.
    pub fn from_file(file: &MidiFile) -> Result<Self, MidiError> {
        let tempo_map = file.tempo_map()?;
        let mut events = Vec::new();
        let mut max_tick = 0_u64;
        for (track_index, track) in file.tracks.iter().enumerate() {
            let mut tick = 0_u64;
            for (event_index, event) in track.events.iter().enumerate() {
                tick = tick
                    .checked_add(u64::from(event.delta_ticks))
                    .ok_or(MidiError::LimitExceeded)?;
                let time_seconds = tempo_map.ticks_to_seconds(tick)?;
                events.push(TimelineEvent {
                    tick,
                    time_seconds,
                    track_index,
                    event_index,
                    kind: event.kind.clone(),
                });
            }
            if tick > max_tick {
                max_tick = tick;
            }
        }
        events.sort_by(|left, right| {
            (left.tick, left.track_index, left.event_index).cmp(&(
                right.tick,
                right.track_index,
                right.event_index,
            ))
        });
        let duration_seconds = tempo_map.ticks_to_seconds(max_tick)?;
        Ok(Self {
            tempo_map,
            events,
            duration_seconds,
        })
    }

    /// Return the tempo map used for absolute times.
    #[must_use]
    pub fn tempo_map(&self) -> &TempoMap {
        &self.tempo_map
    }

    /// Return all events sorted by `(tick, track_index, event_index)`.
    #[must_use]
    pub fn events(&self) -> &[TimelineEvent] {
        &self.events
    }

    /// Return the timeline duration in seconds (longest track including its
    /// end-of-track delta).
    #[must_use]
    pub fn duration_seconds(&self) -> f64 {
        self.duration_seconds
    }

    /// Return all events in the half-open interval `[start_seconds, end_seconds)`.
    pub fn events_between(
        &self,
        start_seconds: f64,
        end_seconds: f64,
    ) -> Result<Vec<TimelineEvent>, MidiError> {
        if !start_seconds.is_finite()
            || !end_seconds.is_finite()
            || start_seconds < 0.0
            || end_seconds < start_seconds
        {
            return Err(MidiError::InvalidTime);
        }
        let mut result = Vec::new();
        let start_index = lower_bound_time(&self.events, start_seconds);
        for event in &self.events[start_index..] {
            if event.time_seconds >= end_seconds {
                break;
            }
            result.push(event.clone());
        }
        Ok(result)
    }
}

/// Deterministic stateful sequencer over a [`MidiTimeline`].
///
/// Advancing from `p` to `p + dt` emits events with time in the half-open
/// interval `[p, p + dt)`. Events exactly on the target boundary are emitted by
/// the next call. With an active loop `[loop_start, loop_end)`, playback wraps
/// at `loop_end`, events at `loop_end` are excluded, and events at `loop_start`
/// are played at the start of every cycle.
#[derive(Clone, Debug)]
pub struct MidiSequencer {
    timeline: MidiTimeline,
    position_seconds: f64,
    cursor: usize,
    loop_range: Option<(f64, f64)>,
}

impl MidiSequencer {
    /// Build a sequencer directly from a parsed MIDI file.
    pub fn from_file(file: &MidiFile) -> Result<Self, MidiError> {
        Ok(Self::from_timeline(MidiTimeline::from_file(file)?))
    }

    /// Build a sequencer from an already prepared timeline.
    #[must_use]
    pub fn from_timeline(timeline: MidiTimeline) -> Self {
        Self {
            timeline,
            position_seconds: 0.0,
            cursor: 0,
            loop_range: None,
        }
    }

    /// Return the underlying timeline.
    #[must_use]
    pub fn timeline(&self) -> &MidiTimeline {
        &self.timeline
    }

    /// Return the current playback position in seconds.
    #[must_use]
    pub fn position_seconds(&self) -> f64 {
        self.position_seconds
    }

    /// Return the active loop range, if any.
    #[must_use]
    pub fn loop_range(&self) -> Option<(f64, f64)> {
        self.loop_range
    }

    /// Reset playback position and event cursor to the beginning, keeping the
    /// active loop range.
    pub fn reset(&mut self) {
        self.position_seconds = 0.0;
        self.cursor = 0;
    }

    /// Seek to an absolute time in seconds. Events before the new position are
    /// skipped; events exactly at the new position are emitted next.
    pub fn seek_seconds(&mut self, seconds: f64) -> Result<(), MidiError> {
        if !seconds.is_finite() || seconds < 0.0 {
            return Err(MidiError::InvalidTime);
        }
        self.position_seconds = seconds;
        self.cursor = lower_bound_time(&self.timeline.events, seconds);
        Ok(())
    }

    /// Set and enable the loop range `[start_seconds, end_seconds)`.
    pub fn set_loop(&mut self, start_seconds: f64, end_seconds: f64) -> Result<(), MidiError> {
        if !start_seconds.is_finite()
            || !end_seconds.is_finite()
            || start_seconds < 0.0
            || end_seconds <= start_seconds
        {
            return Err(MidiError::InvalidTime);
        }
        self.loop_range = Some((start_seconds, end_seconds));
        Ok(())
    }

    /// Disable looping; the current position is preserved.
    pub fn clear_loop(&mut self) {
        self.loop_range = None;
    }

    /// Emit events from the current position up to the absolute horizon
    /// `until_seconds` in the current unwrapped pass.
    ///
    /// Equivalent to advancing by `until_seconds - position_seconds`; with an
    /// active loop the position may wrap, but the emitted interval starts at
    /// the current position.
    pub fn next_events(&mut self, until_seconds: f64) -> Result<Vec<TimelineEvent>, MidiError> {
        if !until_seconds.is_finite() || until_seconds < self.position_seconds {
            return Err(MidiError::InvalidTime);
        }
        let delta_seconds = until_seconds - self.position_seconds;
        self.advance_seconds(delta_seconds)
    }

    /// Advance playback by `delta_seconds` and return all crossed events in
    /// chronological order.
    ///
    /// The returned vector is limited to [`MAX_SEQUENCER_EVENTS_PER_CALL`]. On
    /// any error the sequencer state is left unchanged.
    pub fn advance_seconds(&mut self, delta_seconds: f64) -> Result<Vec<TimelineEvent>, MidiError> {
        if !delta_seconds.is_finite() || delta_seconds < 0.0 {
            return Err(MidiError::InvalidTime);
        }
        let (events, position, cursor) = advance_time(
            &self.timeline.events,
            self.loop_range,
            self.position_seconds,
            self.cursor,
            delta_seconds,
        )?;
        self.position_seconds = position;
        self.cursor = cursor;
        Ok(events)
    }
}

fn advance_time(
    events: &[TimelineEvent],
    loop_range: Option<(f64, f64)>,
    position: f64,
    cursor: usize,
    delta_seconds: f64,
) -> Result<(Vec<TimelineEvent>, f64, usize), MidiError> {
    if let Some((loop_start, loop_end)) = loop_range {
        let loop_len = loop_end - loop_start;
        let mut position = position;
        let mut cursor = cursor;
        if position >= loop_end {
            let offset = (position - loop_start) % loop_len;
            position = loop_start + offset;
            if position >= loop_end {
                position = loop_start;
            }
            cursor = lower_bound_time(events, position);
        }
        let end_absolute = position + delta_seconds;
        if !end_absolute.is_finite() {
            return Err(MidiError::InvalidTime);
        }
        return advance_loop(events, loop_start, loop_end, position, cursor, end_absolute);
    }
    let end_absolute = position + delta_seconds;
    if !end_absolute.is_finite() {
        return Err(MidiError::InvalidTime);
    }
    let mut out = Vec::new();
    let mut cursor = cursor;
    emit_time_range(events, &mut cursor, position, end_absolute, &mut out)?;
    Ok((out, end_absolute, cursor))
}

fn advance_loop(
    events: &[TimelineEvent],
    loop_start: f64,
    loop_end: f64,
    position: f64,
    cursor: usize,
    end_absolute: f64,
) -> Result<(Vec<TimelineEvent>, f64, usize), MidiError> {
    let loop_len = loop_end - loop_start;
    let mut out = Vec::new();
    let mut position = position;
    let mut cursor = cursor;
    if position < loop_start {
        let bound = end_absolute.min(loop_start);
        emit_time_range(events, &mut cursor, position, bound, &mut out)?;
        position = bound;
        if end_absolute <= loop_start {
            return Ok((out, position, cursor));
        }
    }
    if end_absolute < loop_end {
        emit_time_range(events, &mut cursor, position, end_absolute, &mut out)?;
        return Ok((out, end_absolute, cursor));
    }
    emit_time_range(events, &mut cursor, position, loop_end, &mut out)?;
    let over = end_absolute - loop_end;
    let cycle_start_index = lower_bound_time(events, loop_start);
    let cycle_end_index = lower_bound_time(events, loop_end);
    let cycle_count = cycle_end_index - cycle_start_index;
    if over >= loop_len && cycle_count > 0 {
        let cycles_float = (over / loop_len).floor();
        if !cycles_float.is_finite()
            || cycles_float < 0.0
            || cycles_float > MAX_SEQUENCER_EVENTS_PER_CALL as f64
        {
            return Err(MidiError::LimitExceeded);
        }
        let cycles = cycles_float as u64;
        let add = (cycle_count as u64)
            .checked_mul(cycles)
            .ok_or(MidiError::LimitExceeded)?;
        let total = (out.len() as u64)
            .checked_add(add)
            .ok_or(MidiError::LimitExceeded)?;
        if total > MAX_SEQUENCER_EVENTS_PER_CALL as u64 {
            return Err(MidiError::LimitExceeded);
        }
        for _ in 0..cycles {
            for event in &events[cycle_start_index..cycle_end_index] {
                out.push(event.clone());
            }
        }
        let mut remainder = over - cycles_float * loop_len;
        if remainder < 0.0 {
            remainder = 0.0;
        }
        if remainder >= loop_len {
            remainder = 0.0;
        }
        return finish_loop_tail(
            events,
            loop_start,
            loop_end,
            cycle_start_index,
            remainder,
            out,
        );
    }
    let remainder = if over >= loop_len {
        over % loop_len
    } else {
        over
    };
    finish_loop_tail(
        events,
        loop_start,
        loop_end,
        cycle_start_index,
        remainder,
        out,
    )
}

fn finish_loop_tail(
    events: &[TimelineEvent],
    loop_start: f64,
    loop_end: f64,
    cycle_start_index: usize,
    remainder: f64,
    mut out: Vec<TimelineEvent>,
) -> Result<(Vec<TimelineEvent>, f64, usize), MidiError> {
    let target = loop_start + remainder;
    if target > loop_start && target < loop_end {
        let mut cursor = cycle_start_index;
        emit_time_range(events, &mut cursor, loop_start, target, &mut out)?;
        Ok((out, target, cursor))
    } else {
        Ok((out, loop_start, cycle_start_index))
    }
}

fn emit_time_range(
    events: &[TimelineEvent],
    cursor: &mut usize,
    from_seconds: f64,
    to_seconds: f64,
    out: &mut Vec<TimelineEvent>,
) -> Result<(), MidiError> {
    if to_seconds <= from_seconds {
        return Ok(());
    }
    while *cursor < events.len() {
        let event = &events[*cursor];
        if event.time_seconds < from_seconds {
            *cursor += 1;
            continue;
        }
        if event.time_seconds >= to_seconds {
            break;
        }
        if out.len() >= MAX_SEQUENCER_EVENTS_PER_CALL {
            return Err(MidiError::LimitExceeded);
        }
        out.push(event.clone());
        *cursor += 1;
    }
    Ok(())
}

fn lower_bound_time(events: &[TimelineEvent], seconds: f64) -> usize {
    let mut lo = 0_usize;
    let mut hi = events.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if events[mid].time_seconds < seconds {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Minimum sample rate accepted by the offline MIDI synthesizer (Hz).
pub const MIN_SYNTH_SAMPLE_RATE: u32 = 8_000;
/// Maximum sample rate accepted by the offline MIDI synthesizer (Hz).
pub const MAX_SYNTH_SAMPLE_RATE: u32 = 96_000;
/// Maximum channel count accepted by the offline MIDI synthesizer (1 = mono, 2 = stereo).
pub const MAX_SYNTH_CHANNELS: u16 = 2;
/// Maximum master gain accepted by the offline MIDI synthesizer.
pub const MAX_SYNTH_MASTER_GAIN: f64 = 4.0;
/// Maximum duration of one ADSR stage (attack, decay, or release) in seconds.
pub const MAX_ENVELOPE_SECONDS: f64 = 10.0;
/// Maximum absolute pitch bend range in semitones.
pub const MAX_PITCH_BEND_RANGE_SEMITONES: f64 = 24.0;
/// Maximum number of sequential loop passes accepted by the offline renderer.
pub const MAX_RENDER_LOOP_COUNT: u32 = 64;
/// Maximum number of simultaneous synthesizer voices.
pub const MAX_SYNTH_VOICES: usize = 256;
/// Maximum number of rendered notes across all loop passes.
pub const MAX_RENDER_NOTES: usize = 500_000;
/// Absolute render duration ceiling in seconds.
pub const MAX_RENDER_DURATION_SECONDS: f64 = 600.0;
/// Absolute render sample ceiling (interleaved `f32` samples).
pub const MAX_RENDER_SAMPLES: usize = 96_000_000;

/// Oscillator waveform used by the offline MIDI synthesizer.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SynthWaveform {
    /// Unit-amplitude sine wave (default).
    #[default]
    Sine,
    /// Zero-mean triangle wave.
    Triangle,
    /// Zero-mean rising sawtooth wave.
    Saw,
    /// Zero-mean symmetric square wave.
    Square,
}

/// Voice timbre and ADSR envelope parameters for offline MIDI rendering.
///
/// All waveforms are zero-mean over one period. The envelope is applied with
/// linear segments: attack from 0 to 1, decay from 1 to `sustain_level`,
/// sustain until note-off, then release from the current level to 0 over
/// `release_seconds`. The first sample of every voice is exactly zero because
/// the envelope starts at zero at note-on time.
///
/// `program_change` messages are ignored by the renderer (all channels use
/// `waveform`). Pitch bend range is expressed in semitones and clamped to
/// `[-pitch_bend_range_semitones, +pitch_bend_range_semitones]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SynthOptions {
    /// Oscillator waveform shared by all channels.
    pub waveform: SynthWaveform,
    /// Attack time in seconds (`0..=MAX_ENVELOPE_SECONDS`).
    pub attack_seconds: f64,
    /// Decay time in seconds (`0..=MAX_ENVELOPE_SECONDS`).
    pub decay_seconds: f64,
    /// Sustain level in `0..=1`.
    pub sustain_level: f64,
    /// Release time in seconds (`0..=MAX_ENVELOPE_SECONDS`).
    pub release_seconds: f64,
    /// Pitch bend range in semitones (`0..=MAX_PITCH_BEND_RANGE_SEMITONES`).
    pub pitch_bend_range_semitones: f64,
}

impl Default for SynthOptions {
    fn default() -> Self {
        Self {
            waveform: SynthWaveform::Sine,
            attack_seconds: 0.005,
            decay_seconds: 0.05,
            sustain_level: 0.8,
            release_seconds: 0.05,
            pitch_bend_range_semitones: 2.0,
        }
    }
}

/// Options for [`render_midi_to_pcm`].
///
/// `max_samples` limits the total number of interleaved `f32` samples in the
/// produced [`PcmRender`]. `loop_count` is the total number of sequential
/// passes (`1` renders the song once). `start_offset_seconds` prepends that
/// amount of silence before the first pass. Every pass resets channel state
/// (pitch bend, volume, pan) to defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MidiRenderOptions {
    /// Output sample rate in hertz (`8000..=96000`).
    pub sample_rate: u32,
    /// Output channels: `1` (mono mix) or `2` (stereo constant-power pan).
    pub channels: u16,
    /// Master gain applied before soft clipping (`0..=4`).
    pub master_gain: f64,
    /// Maximum rendered duration in seconds (`> 0` and `<= 600`).
    pub max_duration_seconds: f64,
    /// Maximum number of interleaved `f32` output samples (`> 0`).
    pub max_samples: usize,
    /// Number of sequential passes (`1..=MAX_RENDER_LOOP_COUNT`).
    pub loop_count: u32,
    /// Silent lead-in before the first pass, in seconds.
    pub start_offset_seconds: f64,
    /// Voice timbre and envelope options.
    pub synth: SynthOptions,
}

impl Default for MidiRenderOptions {
    fn default() -> Self {
        Self {
            sample_rate: 44_100,
            channels: 2,
            master_gain: 1.0,
            max_duration_seconds: 120.0,
            max_samples: 12_000_000,
            loop_count: 1,
            start_offset_seconds: 0.0,
            synth: SynthOptions::default(),
        }
    }
}

/// Errors produced by offline MIDI rendering and WAV export.
#[derive(Debug)]
pub enum MidiAudioError {
    /// Underlying MIDI parsing/timeline error.
    Midi(MidiError),
    /// Underlying audio buffer error.
    Audio(AudioError),
    /// Underlying WAV audio asset error.
    AudioAsset(AudioAssetError),
    /// Sample rate is outside `8000..=96000`.
    InvalidSampleRate,
    /// Channel count is not `1` or `2`.
    InvalidChannels,
    /// Master gain is NaN, infinite, negative, or above 4.
    InvalidGain,
    /// Envelope parameters are NaN, infinite, or out of range.
    InvalidEnvelope,
    /// Pitch bend range is NaN, infinite, negative, or above 24 semitones.
    InvalidPitchBendRange,
    /// Loop count is zero or above `MAX_RENDER_LOOP_COUNT`.
    InvalidLoop,
    /// Start offset is NaN, infinite, negative, or above the absolute ceiling.
    InvalidOffset,
    /// A duration/sample limit option is invalid.
    InvalidLimit,
    /// The requested render exceeds duration, sample, note, or voice limits.
    LimitExceeded,
    /// A synthesized sample was not finite (defensive invariant check).
    NonFiniteOutput,
}

impl fmt::Display for MidiAudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Midi(error) => write!(f, "ошибка аудио MIDI: {error}"),
            Self::Audio(error) => write!(f, "ошибка аудио MIDI: {error}"),
            Self::AudioAsset(error) => write!(f, "ошибка аудио MIDI: {error}"),
            Self::InvalidSampleRate => {
                f.write_str("ошибка аудио MIDI: некорректная частота дискретизации")
            }
            Self::InvalidChannels => {
                f.write_str("ошибка аудио MIDI: число каналов должно быть 1 или 2")
            }
            Self::InvalidGain => f.write_str("ошибка аудио MIDI: некорректное усиление мастера"),
            Self::InvalidEnvelope => {
                f.write_str("ошибка аудио MIDI: некорректные параметры огибающей ADSR")
            }
            Self::InvalidPitchBendRange => {
                f.write_str("ошибка аудио MIDI: некорректный диапазон pitch bend")
            }
            Self::InvalidLoop => f.write_str("ошибка аудио MIDI: некорректное число повторов"),
            Self::InvalidOffset => {
                f.write_str("ошибка аудио MIDI: некорректное начальное смещение")
            }
            Self::InvalidLimit => f.write_str("ошибка аудио MIDI: некорректный лимит рендера"),
            Self::LimitExceeded => {
                f.write_str("ошибка аудио MIDI: превышен допустимый лимит рендера")
            }
            Self::NonFiniteOutput => {
                f.write_str("ошибка аудио MIDI: результат синтеза не является конечным числом")
            }
        }
    }
}

impl std::error::Error for MidiAudioError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Midi(error) => Some(error),
            Self::Audio(error) => Some(error),
            Self::AudioAsset(error) => Some(error),
            _ => None,
        }
    }
}

impl From<MidiError> for MidiAudioError {
    fn from(value: MidiError) -> Self {
        Self::Midi(value)
    }
}

impl From<AudioError> for MidiAudioError {
    fn from(value: AudioError) -> Self {
        Self::Audio(value)
    }
}

impl From<AudioAssetError> for MidiAudioError {
    fn from(value: AudioAssetError) -> Self {
        Self::AudioAsset(value)
    }
}

/// Deterministic interleaved PCM render produced by [`render_midi_to_pcm`].
#[derive(Clone, Debug, PartialEq)]
pub struct PcmRender {
    /// Output sample rate in hertz.
    pub sample_rate: u32,
    /// Number of interleaved channels (1 or 2).
    pub channels: u16,
    /// Interleaved `f32` samples in `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
    /// Rendered duration in seconds (`sample_count / (sample_rate * channels)`).
    pub duration_seconds: f64,
    /// Maximum absolute output sample after soft clipping.
    pub max_peak: f32,
    /// Number of notes rendered, including all loop passes.
    pub note_count: usize,
}

impl PcmRender {
    /// Return the number of interleaved frames (`samples.len() / channels`).
    #[must_use]
    pub fn frame_count(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / usize::from(self.channels)
        }
    }

    /// Convert the render into an [`AudioAsset`] backed by an [`AudioBuffer`].
    ///
    /// The buffer uses `block_size = 512` and IEEE float32 samples. Samples
    /// must be divisible by the channel count and all samples must be finite.
    pub fn to_audio_asset(&self) -> Result<AudioAsset, MidiAudioError> {
        if self.channels == 0 || self.channels > MAX_SYNTH_CHANNELS {
            return Err(MidiAudioError::InvalidChannels);
        }
        let channels = usize::from(self.channels);
        if self.samples.len() % channels != 0 {
            return Err(MidiAudioError::InvalidChannels);
        }
        let frames = self.samples.len() / channels;
        let spec = AudioSpec {
            sample_rate: self.sample_rate,
            channels: self.channels,
            block_size: 512,
        }
        .validate()?;
        let mut buffer = AudioBuffer::new(spec, frames)?;
        buffer.samples_mut().copy_from_slice(&self.samples);
        buffer.validate_finite()?;
        Ok(AudioAsset::new(buffer))
    }

    /// Encode the render as a 32-bit IEEE float RIFF/WAVE byte vector.
    ///
    /// The output round-trips through [`AudioAsset::decode_wav`].
    pub fn to_wav_bytes(&self) -> Result<Vec<u8>, MidiAudioError> {
        let asset = self.to_audio_asset()?;
        Ok(asset.encode_wav()?)
    }

    /// Write the render as a WAV file using [`AudioAsset::save_wav`].
    pub fn write_wav(&self, path: impl AsRef<Path>) -> Result<(), MidiAudioError> {
        let asset = self.to_audio_asset()?;
        asset.save_wav(path)?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct ChannelState {
    volume: f64,
    pitch_factor: f64,
    pan_left: f64,
    pan_right: f64,
}

const CENTER_PAN_GAIN: f64 = std::f64::consts::FRAC_1_SQRT_2;

impl ChannelState {
    const fn new() -> Self {
        Self {
            volume: 1.0,
            pitch_factor: 1.0,
            pan_left: CENTER_PAN_GAIN,
            pan_right: CENTER_PAN_GAIN,
        }
    }
}

#[derive(Clone, Copy)]
struct RenderNote {
    start_frame: usize,
    gate_seconds: f64,
    span_frames: usize,
    base_freq: f64,
    velocity_gain: f64,
    channel: u8,
}

#[derive(Clone, Copy)]
enum ControlKind {
    Reset,
    Volume(u8),
    Pan(u8),
    PitchBend(u16),
}

#[derive(Clone, Copy)]
struct ControlEvent {
    frame: usize,
    channel: u8,
    kind: ControlKind,
}

struct Voice {
    channel: u8,
    phase: f64,
    start_frame: usize,
    gate_seconds: f64,
    span_frames: usize,
    release_level: f64,
    base_freq: f64,
    velocity_gain: f64,
}

fn validate_render_options(options: &MidiRenderOptions) -> Result<(), MidiAudioError> {
    if !(MIN_SYNTH_SAMPLE_RATE..=MAX_SYNTH_SAMPLE_RATE).contains(&options.sample_rate) {
        return Err(MidiAudioError::InvalidSampleRate);
    }
    if options.channels == 0 || options.channels > MAX_SYNTH_CHANNELS {
        return Err(MidiAudioError::InvalidChannels);
    }
    if !options.master_gain.is_finite()
        || options.master_gain < 0.0
        || options.master_gain > MAX_SYNTH_MASTER_GAIN
    {
        return Err(MidiAudioError::InvalidGain);
    }
    let synth = &options.synth;
    let envelope_stage_valid =
        |seconds: f64| seconds.is_finite() && (0.0..=MAX_ENVELOPE_SECONDS).contains(&seconds);
    if !envelope_stage_valid(synth.attack_seconds)
        || !envelope_stage_valid(synth.decay_seconds)
        || !envelope_stage_valid(synth.release_seconds)
        || !synth.sustain_level.is_finite()
        || !(0.0..=1.0).contains(&synth.sustain_level)
    {
        return Err(MidiAudioError::InvalidEnvelope);
    }
    if !synth.pitch_bend_range_semitones.is_finite()
        || synth.pitch_bend_range_semitones < 0.0
        || synth.pitch_bend_range_semitones > MAX_PITCH_BEND_RANGE_SEMITONES
    {
        return Err(MidiAudioError::InvalidPitchBendRange);
    }
    if options.loop_count == 0 || options.loop_count > MAX_RENDER_LOOP_COUNT {
        return Err(MidiAudioError::InvalidLoop);
    }
    if !options.start_offset_seconds.is_finite()
        || options.start_offset_seconds < 0.0
        || options.start_offset_seconds > MAX_RENDER_DURATION_SECONDS
    {
        return Err(MidiAudioError::InvalidOffset);
    }
    if !options.max_duration_seconds.is_finite()
        || options.max_duration_seconds <= 0.0
        || options.max_duration_seconds > MAX_RENDER_DURATION_SECONDS
    {
        return Err(MidiAudioError::InvalidLimit);
    }
    if options.max_samples == 0 || options.max_samples > MAX_RENDER_SAMPLES {
        return Err(MidiAudioError::InvalidLimit);
    }
    Ok(())
}

fn seconds_to_frame(seconds: f64, sample_rate: u32) -> Result<usize, MidiAudioError> {
    let frames = (seconds * f64::from(sample_rate)).round();
    if !frames.is_finite() || frames < 0.0 || frames > usize::MAX as f64 {
        return Err(MidiAudioError::LimitExceeded);
    }
    Ok(frames as usize)
}

fn waveform_sample(waveform: SynthWaveform, phase: f64) -> f64 {
    match waveform {
        SynthWaveform::Sine => (std::f64::consts::TAU * phase).sin(),
        SynthWaveform::Triangle => {
            if phase < 0.25 {
                4.0 * phase
            } else if phase < 0.75 {
                2.0 - 4.0 * phase
            } else {
                4.0 * phase - 4.0
            }
        }
        SynthWaveform::Saw => 2.0 * phase - 1.0,
        SynthWaveform::Square => {
            if phase < 0.5 {
                1.0
            } else {
                -1.0
            }
        }
    }
}

fn gate_envelope_level(elapsed: f64, synth: &SynthOptions) -> f64 {
    if elapsed <= 0.0 {
        return 0.0;
    }
    let attack = synth.attack_seconds;
    let decay = synth.decay_seconds;
    let sustain = synth.sustain_level;
    let level = if attack > 0.0 && elapsed < attack {
        elapsed / attack
    } else if decay > 0.0 && elapsed < attack + decay {
        let decay_pos = (elapsed - attack) / decay;
        1.0 - (1.0 - sustain) * decay_pos
    } else {
        sustain
    };
    level.clamp(0.0, 1.0)
}

fn apply_control(
    states: &mut [ChannelState; 16],
    event: ControlEvent,
    pitch_bend_range_semitones: f64,
) {
    match event.kind {
        ControlKind::Reset => {
            for state in states.iter_mut() {
                *state = ChannelState::new();
            }
        }
        ControlKind::Volume(value) => {
            let state = &mut states[usize::from(event.channel & 0x0F)];
            state.volume = f64::from(value) / 127.0;
        }
        ControlKind::Pan(value) => {
            let state = &mut states[usize::from(event.channel & 0x0F)];
            let pan = ((f64::from(value) - 64.0) / 63.0).clamp(-1.0, 1.0);
            let angle = (pan + 1.0) * (std::f64::consts::PI / 4.0);
            state.pan_left = angle.cos();
            state.pan_right = angle.sin();
        }
        ControlKind::PitchBend(value) => {
            let state = &mut states[usize::from(event.channel & 0x0F)];
            let raw = f64::from(value);
            let center = f64::from(PITCH_BEND_CENTER);
            let normalized = if raw >= center {
                (raw - center) / f64::from(PITCH_BEND_MAX - PITCH_BEND_CENTER)
            } else {
                (raw - center) / center
            }
            .clamp(-1.0, 1.0);
            state.pitch_factor = 2.0_f64.powf(normalized * pitch_bend_range_semitones / 12.0);
        }
    }
}

#[derive(Clone, Copy)]
struct BaseNote {
    start_seconds: f64,
    gate_seconds: f64,
    base_freq: f64,
    velocity_gain: f64,
    channel: u8,
}

fn build_base_notes(
    file: &MidiFile,
    tempo_map: &TempoMap,
) -> Result<(Vec<BaseNote>, f64, bool), MidiAudioError> {
    let raw_notes = file.to_note_events()?;
    let mut base_notes = Vec::with_capacity(raw_notes.len());
    let mut max_note_end = 0.0_f64;
    let mut has_sounding_notes = false;
    for note in raw_notes {
        let start_seconds = tempo_map.ticks_to_seconds(note.start_tick)?;
        let end_tick = note
            .start_tick
            .checked_add(note.duration_ticks)
            .ok_or(MidiAudioError::LimitExceeded)?;
        let end_seconds = tempo_map.ticks_to_seconds(end_tick)?;
        if !start_seconds.is_finite()
            || !end_seconds.is_finite()
            || start_seconds < 0.0
            || end_seconds < start_seconds
        {
            return Err(MidiAudioError::LimitExceeded);
        }
        let gate_seconds = end_seconds - start_seconds;
        let key = note.key.min(127);
        let velocity = note.velocity.min(127);
        let base_freq = 440.0 * 2.0_f64.powf((f64::from(key) - 69.0) / 12.0);
        let velocity_gain = f64::from(velocity) / 127.0;
        let channel = note.channel.min(15);
        if !base_freq.is_finite() || !velocity_gain.is_finite() {
            return Err(MidiAudioError::NonFiniteOutput);
        }
        if gate_seconds > 0.0 {
            has_sounding_notes = true;
            let note_end = start_seconds + gate_seconds;
            if !note_end.is_finite() || note_end < 0.0 {
                return Err(MidiAudioError::LimitExceeded);
            }
            if note_end > max_note_end {
                max_note_end = note_end;
            }
        }
        base_notes.push(BaseNote {
            start_seconds,
            gate_seconds,
            base_freq,
            velocity_gain,
            channel,
        });
    }
    Ok((base_notes, max_note_end, has_sounding_notes))
}

fn collect_pass_controls(
    timeline: &MidiTimeline,
    pass_start: f64,
    pass_frame: usize,
    sample_rate: u32,
    controls: &mut Vec<ControlEvent>,
) -> Result<(), MidiAudioError> {
    controls.push(ControlEvent {
        frame: pass_frame,
        channel: 0,
        kind: ControlKind::Reset,
    });
    for event in timeline.events() {
        let MidiEventKind::Channel(message) = &event.kind else {
            continue;
        };
        let (channel, kind) = match *message {
            MidiMessage::PitchBend { channel, value } => {
                (channel & 0x0F, ControlKind::PitchBend(value))
            }
            MidiMessage::ControlChange {
                channel,
                controller: 7,
                value,
            } => (channel & 0x0F, ControlKind::Volume(value)),
            MidiMessage::ControlChange {
                channel,
                controller: 10,
                value,
            } => (channel & 0x0F, ControlKind::Pan(value)),
            _ => continue,
        };
        let event_time = pass_start + event.time_seconds;
        if !event_time.is_finite() {
            return Err(MidiAudioError::LimitExceeded);
        }
        let frame = seconds_to_frame(event_time, sample_rate)?;
        controls.push(ControlEvent {
            frame,
            channel,
            kind,
        });
    }
    Ok(())
}

fn build_render_schedule(
    timeline: &MidiTimeline,
    base_notes: &[BaseNote],
    options: &MidiRenderOptions,
    pass_duration: f64,
) -> Result<(Vec<RenderNote>, Vec<ControlEvent>), MidiAudioError> {
    let synth = options.synth;
    let sample_rate = options.sample_rate;
    let loop_count = options.loop_count;
    let total_notes = base_notes
        .len()
        .checked_mul(loop_count as usize)
        .ok_or(MidiAudioError::LimitExceeded)?;
    if total_notes > MAX_RENDER_NOTES {
        return Err(MidiAudioError::LimitExceeded);
    }
    let mut notes: Vec<RenderNote> = Vec::with_capacity(total_notes);
    let mut controls: Vec<ControlEvent> = Vec::new();
    let mut pass_start = options.start_offset_seconds;
    for _ in 0..loop_count {
        let pass_frame = seconds_to_frame(pass_start, sample_rate)?;
        collect_pass_controls(timeline, pass_start, pass_frame, sample_rate, &mut controls)?;
        for base in base_notes {
            let start_time = pass_start + base.start_seconds;
            if !start_time.is_finite() {
                return Err(MidiAudioError::LimitExceeded);
            }
            let start_frame = seconds_to_frame(start_time, sample_rate)?;
            let total_span = base.gate_seconds + synth.release_seconds;
            let span_float = (total_span * f64::from(sample_rate)).ceil();
            if !span_float.is_finite() || span_float < 0.0 || span_float > usize::MAX as f64 {
                return Err(MidiAudioError::LimitExceeded);
            }
            notes.push(RenderNote {
                start_frame,
                gate_seconds: base.gate_seconds,
                span_frames: span_float as usize,
                base_freq: base.base_freq,
                velocity_gain: base.velocity_gain,
                channel: base.channel,
            });
        }
        pass_start += pass_duration;
        if !pass_start.is_finite() {
            return Err(MidiAudioError::LimitExceeded);
        }
    }
    Ok((notes, controls))
}

fn validate_voice_limit(notes: &[RenderNote], frames: usize) -> Result<(), MidiAudioError> {
    let mut sweep: Vec<(usize, i8)> = Vec::with_capacity(notes.len().saturating_mul(2));
    for note in notes {
        if note.gate_seconds <= 0.0 || note.span_frames == 0 || note.start_frame >= frames {
            continue;
        }
        let end_frame = note
            .start_frame
            .checked_add(note.span_frames)
            .ok_or(MidiAudioError::LimitExceeded)?;
        sweep.push((note.start_frame, 1));
        sweep.push((end_frame, -1));
    }
    sweep.sort_by(|left, right| left.0.cmp(&right.0).then(left.1.cmp(&right.1)));
    let mut active = 0_i32;
    for (_, delta) in sweep {
        active += i32::from(delta);
        if active > MAX_SYNTH_VOICES as i32 {
            return Err(MidiAudioError::LimitExceeded);
        }
    }
    Ok(())
}

fn apply_due_controls(
    frame: usize,
    control_index: &mut usize,
    controls: &[ControlEvent],
    states: &mut [ChannelState; 16],
    synth: &SynthOptions,
) {
    while *control_index < controls.len() && controls[*control_index].frame <= frame {
        apply_control(
            states,
            controls[*control_index],
            synth.pitch_bend_range_semitones,
        );
        *control_index += 1;
    }
}

fn spawn_due_notes(
    frame: usize,
    note_index: &mut usize,
    notes: &[RenderNote],
    voices: &mut Vec<Voice>,
    synth: &SynthOptions,
) -> Result<(), MidiAudioError> {
    while *note_index < notes.len() && notes[*note_index].start_frame <= frame {
        let note = notes[*note_index];
        *note_index += 1;
        if note.gate_seconds <= 0.0 || note.span_frames == 0 {
            continue;
        }
        if voices.len() >= MAX_SYNTH_VOICES {
            return Err(MidiAudioError::LimitExceeded);
        }
        voices.push(Voice {
            channel: note.channel,
            phase: 0.0,
            start_frame: note.start_frame,
            gate_seconds: note.gate_seconds,
            span_frames: note.span_frames,
            release_level: gate_envelope_level(note.gate_seconds, synth),
            base_freq: note.base_freq,
            velocity_gain: note.velocity_gain,
        });
    }
    Ok(())
}

fn mix_voices(
    frame: usize,
    voices: &mut Vec<Voice>,
    channel_states: &[ChannelState; 16],
    synth: &SynthOptions,
    inv_sample_rate: f64,
    max_frequency: f64,
    stereo: bool,
) -> (f64, f64) {
    let mut mono_sum = 0.0_f64;
    let mut left = 0.0_f64;
    let mut right = 0.0_f64;
    let mut voice_index = 0_usize;
    while voice_index < voices.len() {
        let mut done = false;
        {
            let voice = &mut voices[voice_index];
            let local_frame = frame - voice.start_frame;
            if local_frame >= voice.span_frames {
                done = true;
            } else {
                let elapsed = local_frame as f64 * inv_sample_rate;
                let gate = voice.gate_seconds;
                let envelope = if elapsed < gate {
                    gate_envelope_level(elapsed, synth)
                } else {
                    let release_pos = elapsed - gate;
                    if synth.release_seconds > 0.0 && release_pos < synth.release_seconds {
                        voice.release_level * (1.0 - release_pos / synth.release_seconds)
                    } else {
                        0.0
                    }
                };
                let state = channel_states[usize::from(voice.channel & 0x0F)];
                let frequency = (voice.base_freq * state.pitch_factor).min(max_frequency);
                let wave = waveform_sample(synth.waveform, voice.phase);
                voice.phase += frequency * inv_sample_rate;
                voice.phase -= voice.phase.floor();
                if !voice.phase.is_finite() {
                    voice.phase = 0.0;
                }
                let sample = wave * envelope.max(0.0) * voice.velocity_gain * state.volume;
                if stereo {
                    left += sample * state.pan_left;
                    right += sample * state.pan_right;
                } else {
                    mono_sum += sample;
                }
            }
        }
        if done {
            voices.swap_remove(voice_index);
        } else {
            voice_index += 1;
        }
    }
    if stereo {
        (left, right)
    } else {
        (mono_sum, 0.0)
    }
}

fn render_samples(
    frames: usize,
    notes: &[RenderNote],
    controls: &[ControlEvent],
    options: &MidiRenderOptions,
) -> Result<(Vec<f32>, f64), MidiAudioError> {
    let channels_usize = usize::from(options.channels);
    let total_samples = frames
        .checked_mul(channels_usize)
        .ok_or(MidiAudioError::LimitExceeded)?;
    let mut samples = vec![0.0_f32; total_samples];
    let synth = options.synth;
    let stereo = options.channels == 2;
    let inv_sample_rate = 1.0 / f64::from(options.sample_rate);
    let max_frequency = f64::from(options.sample_rate) * 0.49;
    let mut channel_states = [ChannelState::new(); 16];
    let mut voices: Vec<Voice> = Vec::with_capacity(MAX_SYNTH_VOICES);
    let mut control_index = 0_usize;
    let mut note_index = 0_usize;
    let mut max_peak = 0.0_f64;
    for frame in 0..frames {
        apply_due_controls(
            frame,
            &mut control_index,
            controls,
            &mut channel_states,
            &synth,
        );
        spawn_due_notes(frame, &mut note_index, notes, &mut voices, &synth)?;
        let (first, second) = mix_voices(
            frame,
            &mut voices,
            &channel_states,
            &synth,
            inv_sample_rate,
            max_frequency,
            stereo,
        );
        let (out_left, out_right) = if stereo {
            (
                (first * options.master_gain).tanh(),
                (second * options.master_gain).tanh(),
            )
        } else {
            ((first * options.master_gain).tanh(), 0.0_f64)
        };
        if !out_left.is_finite() || !out_right.is_finite() {
            return Err(MidiAudioError::NonFiniteOutput);
        }
        let sample_index = frame * channels_usize;
        let left_f32 = out_left as f32;
        let right_f32 = out_right as f32;
        if !left_f32.is_finite() || !right_f32.is_finite() {
            return Err(MidiAudioError::NonFiniteOutput);
        }
        samples[sample_index] = left_f32;
        if stereo {
            samples[sample_index + 1] = right_f32;
        }
        let peak = out_left
            .abs()
            .max(if stereo { out_right.abs() } else { 0.0 });
        if peak > max_peak {
            max_peak = peak;
        }
    }
    Ok((samples, max_peak))
}

/// Render a parsed MIDI file into deterministic interleaved PCM.
///
/// The synthesizer is polyphonic and uses the existing [`MidiTimeline`],
/// [`TempoMap`], and [`MidiFile::to_note_events`] note-pair model. Supported
/// channel messages:
/// - `NoteOn`/`NoteOff` produce voices (velocity is mapped linearly to
///   amplitude `velocity / 127`; key number maps to `440 * 2^((key - 69)/12)` Hz).
/// - `PitchBend` shifts all voices on that channel by the normalized 14-bit
///   value times `synth.pitch_bend_range_semitones` (clamped to `[-1, 1]`).
/// - `ControlChange` 7 scales channel volume linearly (`value / 127`).
/// - `ControlChange` 10 pans the channel for stereo (`64` is center,
///   constant-power pan law); pan is ignored for mono output.
/// - `ProgramChange`, pressure messages, other controllers, and `SysEx` are
///   ignored.
///
/// Each voice mixes into the sum without per-voice normalization; the sum is
/// multiplied by `master_gain` and soft-clipped with `tanh` into `[-1, 1]`.
/// Oscillator frequencies are clamped to `0.49 * sample_rate` to stay below
/// Nyquist. The first sample of every note is exactly zero (the envelope starts
/// at zero). A file with no sounding notes renders valid silence whose length
/// follows the timeline (or zero frames when the timeline is empty). The
/// rendered length is `start_offset_seconds + loop_count * pass_duration`,
/// where `pass_duration` is the timeline duration extended by the release tail
/// of the last sounding note when it ends after the timeline.
///
/// All limits are checked before allocating the output buffer. Exceeding
/// `max_duration_seconds`, `max_samples`, [`MAX_SYNTH_VOICES`],
/// [`MAX_RENDER_NOTES`], or the absolute sample ceiling returns
/// [`MidiAudioError::LimitExceeded`].
pub fn render_midi_to_pcm(
    file: &MidiFile,
    options: &MidiRenderOptions,
) -> Result<PcmRender, MidiAudioError> {
    validate_render_options(options)?;
    let timeline = MidiTimeline::from_file(file)?;
    let tempo_map = timeline.tempo_map();
    let (base_notes, max_note_end, has_sounding_notes) = build_base_notes(file, tempo_map)?;
    let mut pass_duration = timeline.duration_seconds();
    if !pass_duration.is_finite() || pass_duration < 0.0 {
        return Err(MidiAudioError::LimitExceeded);
    }
    if has_sounding_notes {
        let last_note_end = max_note_end + options.synth.release_seconds;
        if !last_note_end.is_finite() || last_note_end < 0.0 {
            return Err(MidiAudioError::LimitExceeded);
        }
        if last_note_end > pass_duration {
            pass_duration = last_note_end;
        }
    }
    let total_duration =
        options.start_offset_seconds + pass_duration * f64::from(options.loop_count);
    if !total_duration.is_finite()
        || total_duration < 0.0
        || total_duration > options.max_duration_seconds
        || total_duration > MAX_RENDER_DURATION_SECONDS
    {
        return Err(MidiAudioError::LimitExceeded);
    }
    let frames_float = (total_duration * f64::from(options.sample_rate)).ceil();
    if !frames_float.is_finite() || frames_float < 0.0 || frames_float > usize::MAX as f64 {
        return Err(MidiAudioError::LimitExceeded);
    }
    let frames = frames_float as usize;
    let total_samples = frames
        .checked_mul(usize::from(options.channels))
        .ok_or(MidiAudioError::LimitExceeded)?;
    if frames > crate::audio::MAX_BUFFER_FRAMES
        || total_samples > crate::audio::MAX_BUFFER_SAMPLES
        || total_samples > options.max_samples
    {
        return Err(MidiAudioError::LimitExceeded);
    }
    let (mut notes, mut controls) =
        build_render_schedule(&timeline, &base_notes, options, pass_duration)?;
    let total_notes = notes.len();
    validate_voice_limit(&notes, frames)?;
    notes.sort_by_key(|note| note.start_frame);
    controls.sort_by_key(|event| event.frame);
    let (samples, max_peak) = render_samples(frames, &notes, &controls, options)?;
    let duration_seconds = if frames == 0 {
        0.0
    } else {
        frames as f64 / f64::from(options.sample_rate)
    };
    Ok(PcmRender {
        sample_rate: options.sample_rate,
        channels: options.channels,
        samples,
        duration_seconds,
        max_peak: max_peak as f32,
        note_count: total_notes,
    })
}

// ---------------------------------------------------------------------------
// DAW project core (T-320h)
// ---------------------------------------------------------------------------

/// Maximum number of DAW tracks in one project.
pub const MAX_DAW_TRACKS: usize = 64;
/// Maximum number of clips on one DAW track.
pub const MAX_DAW_CLIPS_PER_TRACK: usize = 1024;
/// Maximum number of source events in one clip (before repeat expansion).
pub const MAX_DAW_EVENTS_PER_CLIP: usize = 65_536;
/// Maximum number of project tempo changes after the initial tempo.
pub const MAX_DAW_TEMPO_CHANGES: usize = 4096;
/// Maximum repeat count of one clip.
pub const MAX_DAW_CLIP_REPEAT: u32 = 64;
/// Maximum absolute timeline tick accepted by the DAW model.
///
/// The value equals the largest 4-byte SMF variable-length quantity, so every
/// delta between consecutive events fits into an SMF track.
pub const MAX_DAW_TICK: u64 = 0x0FFF_FFFF;
/// Maximum UTF-8 byte length of a project, track, or clip name.
pub const MAX_DAW_NAME_BYTES: usize = 128;
/// Maximum linear gain of one DAW track.
pub const MAX_DAW_TRACK_GAIN: f64 = 4.0;
/// Maximum linear gain of the DAW master bus.
pub const MAX_DAW_MASTER_GAIN: f64 = 4.0;
/// Minimum BPM representable by a 24-bit SMF tempo meta event.
pub const MIN_DAW_BPM: f64 = 60_000_000.0 / 16_777_215.0;
/// Maximum BPM representable by a 24-bit SMF tempo meta event.
pub const MAX_DAW_BPM: f64 = 60_000_000.0;
/// OGON format identifier for [`DawProject`].
pub const DAW_PROJECT_OGON_FORMAT: &str = "3tone.audio.daw_project";
/// OGON schema version for [`DawProject`].
pub const DAW_PROJECT_OGON_SCHEMA: &str = "1";
/// Maximum UTF-8 byte length of an OGON DAW project source or output.
pub const MAX_DAW_OGON_BYTES: usize = 1024 * 1024;

/// Typed errors produced by the DAW project model, arrangement, mixer, and
/// OGON codec.
#[derive(Debug)]
pub enum DawError {
    /// Underlying MIDI parsing/timeline error.
    Midi(MidiError),
    /// Underlying offline synthesis/WAV error.
    Audio(MidiAudioError),
    /// Underlying OGON parsing/serialization error.
    Ogon(OgonError),
    /// Project has no tracks.
    EmptyProject,
    /// A project/track/clip name is empty, too long, or contains control characters.
    InvalidName {
        /// Field path of the offending name.
        context: String,
        /// Russian reason.
        reason: &'static str,
    },
    /// Time division is zero or has the SMPTE bit set.
    InvalidDivision(u16),
    /// Initial tempo or tempo change BPM is non-finite or outside the SMF range.
    InvalidBpm(f64),
    /// Track or master gain is non-finite or outside `0..=4`.
    InvalidGain(f64),
    /// Track pan is non-finite or outside `-1..=1`.
    InvalidPan(f64),
    /// MIDI channel is outside `0..=15`.
    InvalidChannel(u8),
    /// Two tracks share the same name.
    DuplicateTrackName(String),
    /// Two clips on one track share the same name.
    DuplicateClipName {
        /// Zero-based track index.
        track: usize,
        /// Duplicated clip name.
        name: String,
    },
    /// A configured collection size or flattened event count limit was exceeded.
    LimitExceeded {
        /// Russian description of the counter.
        kind: &'static str,
        /// Configured limit.
        limit: usize,
        /// Actual or lower-bound count.
        found: usize,
    },
    /// Checked tick arithmetic overflowed or left the valid timeline range.
    TickOverflow,
    /// A tempo change has an invalid tick or ordering.
    InvalidTempoChange {
        /// Zero-based tempo-change index.
        index: usize,
        /// Russian reason.
        reason: &'static str,
    },
    /// A clip has invalid placement, length, repeat, offset, or event contents.
    InvalidClip {
        /// Zero-based track index.
        track: usize,
        /// Zero-based clip index.
        clip: usize,
        /// Russian reason.
        reason: &'static str,
    },
    /// A MIDI event stored in a clip is invalid.
    InvalidEvent {
        /// Zero-based track index.
        track: usize,
        /// Zero-based clip index.
        clip: usize,
        /// Zero-based event index.
        event: usize,
        /// Russian reason.
        reason: &'static str,
    },
    /// Effective master gain (`project.master_gain * options.master_gain`) exceeds
    /// [`MAX_SYNTH_MASTER_GAIN`] or is not finite.
    MasterGainOverflow(f64),
    /// OGON schema version is not supported.
    UnsupportedSchema(String),
    /// JSON input was passed to an OGON-only DAW entry point.
    JsonNotAllowed,
    /// Serialized OGON source exceeds [`MAX_DAW_OGON_BYTES`].
    OgonTooLarge {
        /// Actual or configured size in bytes.
        size: usize,
        /// Configured limit in bytes.
        limit: usize,
    },
    /// Strict OGON document shape/type/value error.
    Serialization(String),
}

impl fmt::Display for DawError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Midi(error) => write!(f, "ошибка DAW: MIDI: {error}"),
            Self::Audio(error) => write!(f, "ошибка DAW: аудио: {error}"),
            Self::Ogon(error) => write!(f, "ошибка DAW: OGON: {error}"),
            Self::EmptyProject => f.write_str("ошибка DAW: проект не содержит треков"),
            Self::InvalidName { context, reason } => {
                write!(f, "ошибка DAW: некорректное имя {context}: {reason}")
            }
            Self::InvalidDivision(division) => {
                write!(f, "ошибка DAW: некорректное деление времени {division}")
            }
            Self::InvalidBpm(bpm) => write!(f, "ошибка DAW: некорректный темп {bpm} BPM"),
            Self::InvalidGain(gain) => write!(f, "ошибка DAW: некорректное усиление {gain}"),
            Self::InvalidPan(pan) => write!(f, "ошибка DAW: некорректная панорама {pan}"),
            Self::InvalidChannel(channel) => {
                write!(f, "ошибка DAW: некорректный MIDI-канал {channel}")
            }
            Self::DuplicateTrackName(name) => {
                write!(f, "ошибка DAW: повторяющееся имя трека «{name}»")
            }
            Self::DuplicateClipName { track, name } => {
                write!(
                    f,
                    "ошибка DAW: повторяющееся имя клипа «{name}» на треке {track}"
                )
            }
            Self::LimitExceeded { kind, limit, found } => {
                write!(f, "ошибка DAW: превышен лимит ({kind}: {found} > {limit})")
            }
            Self::TickOverflow => {
                f.write_str("ошибка DAW: переполнение или выход тиков за диапазон")
            }
            Self::InvalidTempoChange { index, reason } => {
                write!(
                    f,
                    "ошибка DAW: некорректное темповое изменение {index}: {reason}"
                )
            }
            Self::InvalidClip {
                track,
                clip,
                reason,
            } => {
                write!(
                    f,
                    "ошибка DAW: некорректный клип {clip} трека {track}: {reason}"
                )
            }
            Self::InvalidEvent {
                track,
                clip,
                event,
                reason,
            } => write!(
                f,
                "ошибка DAW: некорректное событие {event} клипа {clip} трека {track}: {reason}"
            ),
            Self::MasterGainOverflow(gain) => {
                write!(
                    f,
                    "ошибка DAW: суммарное усиление мастера вне диапазона: {gain}"
                )
            }
            Self::UnsupportedSchema(schema) => {
                write!(f, "ошибка DAW: неподдерживаемая схема OGON «{schema}»")
            }
            Self::JsonNotAllowed => f.write_str("ошибка DAW: JSON не поддерживается, нужен OGON"),
            Self::OgonTooLarge { size, limit } => write!(
                f,
                "ошибка DAW: OGON слишком большой: {size} байт (лимит {limit})"
            ),
            Self::Serialization(message) => write!(f, "ошибка DAW: {message}"),
        }
    }
}

impl std::error::Error for DawError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Midi(error) => Some(error),
            Self::Audio(error) => Some(error),
            Self::Ogon(error) => Some(error),
            _ => None,
        }
    }
}

impl From<MidiError> for DawError {
    fn from(value: MidiError) -> Self {
        Self::Midi(value)
    }
}

impl From<MidiAudioError> for DawError {
    fn from(value: MidiAudioError) -> Self {
        Self::Audio(value)
    }
}

impl From<OgonError> for DawError {
    fn from(value: OgonError) -> Self {
        Self::Ogon(value)
    }
}

/// Tempo change at an absolute tick, expressed in beats per minute.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DawTempoChange {
    /// Absolute project tick (`> 0`, strictly ascending across changes).
    pub tick: u64,
    /// Tempo in BPM (`MIN_DAW_BPM..=MAX_DAW_BPM`).
    pub bpm: f64,
}

/// One clip on a DAW track.
///
/// `events` are delta-timed MIDI events (`delta_ticks` relative to the previous
/// event in this clip). The clip plays the source window
/// `[offset_ticks, offset_ticks + length_ticks]`; events before `offset_ticks`
/// are skipped, events beyond the window are rejected by validation. End-of-track
/// meta events are ignored during arrangement flattening. Each of the `repeat`
/// passes is placed at `start_tick + pass * length_ticks`, preserving event
/// order inside and between clips at equal ticks.
#[derive(Clone, Debug, PartialEq)]
pub struct DawClip {
    /// Optional display name (when present, non-empty and unique on the track).
    pub name: Option<String>,
    /// Timeline position of the first pass in ticks.
    pub start_tick: u64,
    /// Number of consecutive passes (`1..=MAX_DAW_CLIP_REPEAT`).
    pub repeat: u32,
    /// Length of one pass / loop period in ticks (`> 0`).
    pub length_ticks: u64,
    /// Source offset inside the clip in ticks (`< length_ticks`).
    pub offset_ticks: u64,
    /// Delta-timed clip events.
    pub events: Vec<MidiEvent>,
}

/// One DAW mixer/arrangement track.
#[derive(Clone, Debug, PartialEq)]
pub struct DawTrack {
    /// Non-empty, project-unique track name.
    pub name: String,
    /// MIDI channel (`0..=15`) used for track-level CC7/CC10 export.
    pub channel: u8,
    /// Linear mixer gain (`0..=4`).
    pub gain: f64,
    /// Stereo mixer pan (`-1..=1`, constant-power law).
    pub pan: f64,
    /// Muted tracks are omitted from arrangement export and rendering.
    pub muted: bool,
    /// If any track is soloed, only non-muted soloed tracks are audible.
    pub solo: bool,
    /// Clips in deterministic track order.
    pub clips: Vec<DawClip>,
}

/// Deterministic DAW project / arrangement model.
///
/// Arrangement semantics:
/// * The project timeline length is the maximum `clip.start_tick + repeat *
///   length_ticks` over all clips (including muted tracks), extended by the
///   last tempo-change tick when it lies beyond the last clip.
/// * Audibility: a track is audible when it is not muted and either no track is
///   soloed or this track is soloed.
/// * [`DawProject::to_midi_file`] emits SMF format 1: a dedicated tempo track
///   (`TrackName` "Tempo Map", tempo meta events, EOT at project end) followed
///   by one track per audible DAW track. Track name meta, CC7
///   (`min(gain, 1) * 127`), and CC10 (constant-power pan mapped to `0..=127`)
///   are emitted at tick 0 before clip events; clip events can override them.
///   Muted/non-soloed tracks are omitted. Because SMF CC7 cannot represent
///   gain above 1.0, gains `> 1` are clamped in SMF export; exact gain up to 4
///   is applied by [`DawProject::render_to_pcm`].
/// * [`DawProject::render_to_pcm`] synthesizes each audible DAW track with the
///   existing offline MIDI synthesizer (independent channel state per track,
///   so tracks sharing a MIDI channel do not interfere), then mixes tracks with
///   their exact linear gain and constant-power pan, applies the effective
///   master gain (`project.master_gain * options.master_gain`) once, and
///   soft-clips the final sum with `tanh` into `[-1, 1]`.
/// * An empty project (zero tracks) is rejected with [`DawError::EmptyProject`].
#[derive(Clone, Debug, PartialEq)]
pub struct DawProject {
    /// Non-empty project name.
    pub name: String,
    /// Ticks per quarter note (`1..=0x7FFF`).
    pub division: u16,
    /// Initial tempo at tick 0 in BPM.
    pub initial_bpm: f64,
    /// Tempo changes after tick 0.
    pub tempo_changes: Vec<DawTempoChange>,
    /// Tracks in deterministic arrangement order.
    pub tracks: Vec<DawTrack>,
    /// Linear master bus gain (`0..=4`).
    pub master_gain: f64,
}

fn validate_daw_name(name: &str, context: &str) -> Result<(), DawError> {
    if name.trim().is_empty() {
        return Err(DawError::InvalidName {
            context: context.to_owned(),
            reason: "имя не должно быть пустым",
        });
    }
    if name.len() > MAX_DAW_NAME_BYTES {
        return Err(DawError::InvalidName {
            context: context.to_owned(),
            reason: "имя превышает лимит длины",
        });
    }
    if name.chars().any(char::is_control) {
        return Err(DawError::InvalidName {
            context: context.to_owned(),
            reason: "имя содержит управляющие символы",
        });
    }
    Ok(())
}

fn bpm_to_micros(bpm: f64) -> Result<u32, DawError> {
    if !(MIN_DAW_BPM..=MAX_DAW_BPM).contains(&bpm) {
        return Err(DawError::InvalidBpm(bpm));
    }
    let micros = (60_000_000.0 / bpm).round();
    if !(1.0..=16_777_215.0).contains(&micros) {
        return Err(DawError::InvalidBpm(bpm));
    }
    Ok(micros as u32)
}

fn micros_to_bpm(micros: u32) -> Result<f64, DawError> {
    if micros == 0 {
        return Err(DawError::InvalidBpm(0.0));
    }
    let bpm = 60_000_000.0 / f64::from(micros);
    if !(MIN_DAW_BPM..=MAX_DAW_BPM).contains(&bpm) {
        return Err(DawError::InvalidBpm(bpm));
    }
    Ok(bpm)
}

fn is_known_meta_type(meta_type: u8) -> bool {
    matches!(
        meta_type,
        0x2F | 0x51 | 0x58 | 0x59 | 0x03 | 0x01 | 0x02 | 0x04..=0x09
    )
}

fn daw_channel_message_error(message: MidiMessage) -> Option<&'static str> {
    match message {
        MidiMessage::NoteOff {
            channel,
            key,
            velocity,
        } => {
            if channel > 15 {
                return Some("MIDI-канал вне диапазона 0..=15");
            }
            if key > 127 || velocity > 127 {
                return Some("key/velocity вне диапазона 0..=127");
            }
        }
        MidiMessage::NoteOn {
            channel,
            key,
            velocity,
        } => {
            if channel > 15 {
                return Some("MIDI-канал вне диапазона 0..=15");
            }
            if key > 127 {
                return Some("key вне диапазона 0..=127");
            }
            if velocity == 0 || velocity > 127 {
                return Some("velocity NoteOn должна быть в диапазоне 1..=127");
            }
        }
        MidiMessage::PolyPressure {
            channel,
            key,
            pressure,
        } => {
            if channel > 15 {
                return Some("MIDI-канал вне диапазона 0..=15");
            }
            if key > 127 || pressure > 127 {
                return Some("key/pressure вне диапазона 0..=127");
            }
        }
        MidiMessage::ControlChange {
            channel,
            controller,
            value,
        } => {
            if channel > 15 {
                return Some("MIDI-канал вне диапазона 0..=15");
            }
            if controller > 127 || value > 127 {
                return Some("controller/value вне диапазона 0..=127");
            }
        }
        MidiMessage::ProgramChange { channel, program } => {
            if channel > 15 {
                return Some("MIDI-канал вне диапазона 0..=15");
            }
            if program > 127 {
                return Some("program вне диапазона 0..=127");
            }
        }
        MidiMessage::ChannelPressure { channel, pressure } => {
            if channel > 15 {
                return Some("MIDI-канал вне диапазона 0..=15");
            }
            if pressure > 127 {
                return Some("pressure вне диапазона 0..=127");
            }
        }
        MidiMessage::PitchBend { channel, value } => {
            if channel > 15 {
                return Some("MIDI-канал вне диапазона 0..=15");
            }
            if value > PITCH_BEND_MAX {
                return Some("pitch bend вне диапазона 0..=16383");
            }
        }
    }
    None
}

fn daw_meta_event_error(meta: &MidiMeta) -> Option<&'static str> {
    match meta {
        MidiMeta::Tempo { .. } => {
            Some("темповые события в клипе запрещены; используйте tempo_changes проекта")
        }
        MidiMeta::TimeSignature {
            numerator,
            denominator_pow2,
            ..
        } => {
            if *numerator == 0 || *denominator_pow2 > 15 {
                Some("некорректный размер такта")
            } else {
                None
            }
        }
        MidiMeta::KeySignature { sharps_flats, .. } => {
            if *sharps_flats < -7 || *sharps_flats > 7 {
                Some("тональность вне диапазона -7..=7")
            } else {
                None
            }
        }
        MidiMeta::TrackName(text) => {
            if text.len() > MAX_EVENT_DATA_BYTES {
                Some("длина имени трека превышает лимит")
            } else {
                None
            }
        }
        MidiMeta::Text { text, .. } => {
            if text.len() > MAX_EVENT_DATA_BYTES {
                Some("длина текста превышает лимит")
            } else {
                None
            }
        }
        MidiMeta::EndOfTrack => None,
        MidiMeta::Unknown { meta_type, data } => {
            if is_known_meta_type(*meta_type) {
                Some("Unknown содержит известный тип мета-события")
            } else if data.len() > MAX_EVENT_DATA_BYTES {
                Some("длина данных мета-события превышает лимит")
            } else {
                None
            }
        }
    }
}

fn validate_daw_event(
    event: &MidiEvent,
    track: usize,
    clip: usize,
    event_index: usize,
) -> Result<(), DawError> {
    let error = |reason: &'static str| DawError::InvalidEvent {
        track,
        clip,
        event: event_index,
        reason,
    };
    match &event.kind {
        MidiEventKind::Channel(message) => {
            if let Some(reason) = daw_channel_message_error(*message) {
                return Err(error(reason));
            }
        }
        MidiEventKind::Meta(meta) => {
            if let Some(reason) = daw_meta_event_error(meta) {
                return Err(error(reason));
            }
        }
        MidiEventKind::SysEx { data } => {
            if data.len() > MAX_EVENT_DATA_BYTES {
                return Err(error("длина SysEx превышает лимит"));
            }
        }
    }
    Ok(())
}

fn validate_daw_track_header<'a>(
    track: &'a DawTrack,
    track_index: usize,
    track_names: &mut BTreeSet<&'a str>,
) -> Result<(), DawError> {
    validate_daw_name(&track.name, &format!("tracks[{track_index}].name"))?;
    if !track_names.insert(track.name.as_str()) {
        return Err(DawError::DuplicateTrackName(track.name.clone()));
    }
    if track.channel > 15 {
        return Err(DawError::InvalidChannel(track.channel));
    }
    if !track.gain.is_finite() || track.gain < 0.0 || track.gain > MAX_DAW_TRACK_GAIN {
        return Err(DawError::InvalidGain(track.gain));
    }
    if !track.pan.is_finite() || !(-1.0..=1.0).contains(&track.pan) {
        return Err(DawError::InvalidPan(track.pan));
    }
    if track.clips.len() > MAX_DAW_CLIPS_PER_TRACK {
        return Err(DawError::LimitExceeded {
            kind: "число клипов на треке",
            limit: MAX_DAW_CLIPS_PER_TRACK,
            found: track.clips.len(),
        });
    }
    Ok(())
}

fn validate_daw_clip_placement<'a>(
    clip: &'a DawClip,
    track_index: usize,
    clip_index: usize,
    clip_names: &mut BTreeSet<&'a str>,
) -> Result<(u64, u64), DawError> {
    if let Some(name) = clip.name.as_deref() {
        validate_daw_name(
            name,
            &format!("tracks[{track_index}].clips[{clip_index}].name"),
        )?;
        if !clip_names.insert(name) {
            return Err(DawError::DuplicateClipName {
                track: track_index,
                name: name.to_owned(),
            });
        }
    }
    if clip.repeat == 0 || clip.repeat > MAX_DAW_CLIP_REPEAT {
        return Err(DawError::InvalidClip {
            track: track_index,
            clip: clip_index,
            reason: "repeat вне диапазона 1..=MAX_DAW_CLIP_REPEAT",
        });
    }
    if clip.length_ticks == 0 || clip.length_ticks > MAX_DAW_TICK {
        return Err(DawError::InvalidClip {
            track: track_index,
            clip: clip_index,
            reason: "length_ticks вне диапазона 1..=MAX_DAW_TICK",
        });
    }
    if clip.offset_ticks >= clip.length_ticks {
        return Err(DawError::InvalidClip {
            track: track_index,
            clip: clip_index,
            reason: "offset_ticks должен быть меньше length_ticks",
        });
    }
    if clip.start_tick > MAX_DAW_TICK {
        return Err(DawError::InvalidClip {
            track: track_index,
            clip: clip_index,
            reason: "start_tick вне диапазона",
        });
    }
    let window_end = clip
        .offset_ticks
        .checked_add(clip.length_ticks)
        .ok_or(DawError::TickOverflow)?;
    if window_end > MAX_DAW_TICK {
        return Err(DawError::TickOverflow);
    }
    let repeat_ticks = u64::from(clip.repeat)
        .checked_mul(clip.length_ticks)
        .ok_or(DawError::TickOverflow)?;
    let clip_end = clip
        .start_tick
        .checked_add(repeat_ticks)
        .ok_or(DawError::TickOverflow)?;
    if clip_end > MAX_DAW_TICK {
        return Err(DawError::TickOverflow);
    }
    Ok((window_end, clip_end))
}

fn validate_daw_clip_events(
    clip: &DawClip,
    track_index: usize,
    clip_index: usize,
    window_end: u64,
) -> Result<usize, DawError> {
    if clip.events.len() > MAX_DAW_EVENTS_PER_CLIP {
        return Err(DawError::LimitExceeded {
            kind: "события клипа",
            limit: MAX_DAW_EVENTS_PER_CLIP,
            found: clip.events.len(),
        });
    }
    let mut abs_tick = 0_u64;
    let mut included = 0_usize;
    for (event_index, event) in clip.events.iter().enumerate() {
        validate_daw_event(event, track_index, clip_index, event_index)?;
        abs_tick = abs_tick
            .checked_add(u64::from(event.delta_ticks))
            .ok_or(DawError::TickOverflow)?;
        if abs_tick > window_end {
            return Err(DawError::InvalidClip {
                track: track_index,
                clip: clip_index,
                reason: "событие выходит за пределы окна клипа",
            });
        }
        if abs_tick >= clip.offset_ticks
            && !matches!(event.kind, MidiEventKind::Meta(MidiMeta::EndOfTrack))
        {
            included = included.checked_add(1).ok_or(DawError::TickOverflow)?;
        }
    }
    Ok(included)
}

impl DawProject {
    /// Validate all project invariants, ranges, names, event contents, and
    /// flattened event-count limits.
    ///
    /// This method is transactional and side-effect free. It rejects an empty
    /// project, invalid division/BPM/gain/pan/channel values, duplicate or
    /// malformed names, clip tick overflow, events outside the clip window,
    /// tempo meta events inside clips, invalid MIDI message ranges, and
    /// arrangements whose repeat expansion would exceed SMF event limits.
    pub fn validate(&self) -> Result<(), DawError> {
        validate_daw_name(&self.name, "project.name")?;
        if self.division == 0 || self.division & 0x8000 != 0 {
            return Err(DawError::InvalidDivision(self.division));
        }
        bpm_to_micros(self.initial_bpm)?;
        if !(0.0..=MAX_DAW_MASTER_GAIN).contains(&self.master_gain) {
            return Err(DawError::InvalidGain(self.master_gain));
        }
        if self.tracks.is_empty() {
            return Err(DawError::EmptyProject);
        }
        if self.tracks.len() > MAX_DAW_TRACKS {
            return Err(DawError::LimitExceeded {
                kind: "число треков",
                limit: MAX_DAW_TRACKS,
                found: self.tracks.len(),
            });
        }
        if self.tempo_changes.len() > MAX_DAW_TEMPO_CHANGES {
            return Err(DawError::LimitExceeded {
                kind: "число изменений темпа",
                limit: MAX_DAW_TEMPO_CHANGES,
                found: self.tempo_changes.len(),
            });
        }
        let mut total_ticks = 0_u64;
        let per_track_expanded = self.validate_tracks(&mut total_ticks)?;
        self.validate_tempo_changes(&mut total_ticks)?;
        self.validate_event_totals(&per_track_expanded)?;
        if total_ticks > MAX_DAW_TICK {
            return Err(DawError::TickOverflow);
        }
        Ok(())
    }

    fn validate_tracks(&self, total_ticks: &mut u64) -> Result<Vec<usize>, DawError> {
        let mut per_track_expanded = Vec::with_capacity(self.tracks.len());
        let mut track_names: BTreeSet<&str> = BTreeSet::new();
        for (track_index, track) in self.tracks.iter().enumerate() {
            validate_daw_track_header(track, track_index, &mut track_names)?;
            let mut clip_names: BTreeSet<&str> = BTreeSet::new();
            let mut track_expanded = 0_usize;
            for (clip_index, clip) in track.clips.iter().enumerate() {
                let (window_end, clip_end) =
                    validate_daw_clip_placement(clip, track_index, clip_index, &mut clip_names)?;
                if clip_end > *total_ticks {
                    *total_ticks = clip_end;
                }
                let included = validate_daw_clip_events(clip, track_index, clip_index, window_end)?;
                let expanded = included
                    .checked_mul(clip.repeat as usize)
                    .ok_or(DawError::TickOverflow)?;
                let with_overhead = expanded.checked_add(4).ok_or(DawError::TickOverflow)?;
                if with_overhead > MAX_EVENTS_PER_TRACK {
                    return Err(DawError::LimitExceeded {
                        kind: "события трека после repeat",
                        limit: MAX_EVENTS_PER_TRACK,
                        found: with_overhead,
                    });
                }
                track_expanded = track_expanded
                    .checked_add(expanded)
                    .ok_or(DawError::TickOverflow)?;
                if track_expanded
                    .checked_add(4)
                    .ok_or(DawError::TickOverflow)?
                    > MAX_EVENTS_PER_TRACK
                {
                    return Err(DawError::LimitExceeded {
                        kind: "события трека после repeat",
                        limit: MAX_EVENTS_PER_TRACK,
                        found: track_expanded.saturating_add(4),
                    });
                }
            }
            per_track_expanded.push(track_expanded);
        }
        Ok(per_track_expanded)
    }

    fn validate_tempo_changes(&self, total_ticks: &mut u64) -> Result<(), DawError> {
        for (index, change) in self.tempo_changes.iter().enumerate() {
            if change.tick == 0 || change.tick > MAX_DAW_TICK {
                return Err(DawError::InvalidTempoChange {
                    index,
                    reason: "tick должен быть в диапазоне 1..=MAX_DAW_TICK",
                });
            }
            if index > 0 && change.tick <= self.tempo_changes[index - 1].tick {
                return Err(DawError::InvalidTempoChange {
                    index,
                    reason: "тики изменений темпа должны строго возрастать",
                });
            }
            bpm_to_micros(change.bpm)?;
            if change.tick > *total_ticks {
                *total_ticks = change.tick;
            }
        }
        Ok(())
    }

    fn validate_event_totals(&self, per_track_expanded: &[usize]) -> Result<(), DawError> {
        let tempo_track_events = self
            .tempo_changes
            .len()
            .checked_add(3)
            .ok_or(DawError::TickOverflow)?;
        if tempo_track_events > MAX_EVENTS_PER_TRACK {
            return Err(DawError::LimitExceeded {
                kind: "события темпового трека",
                limit: MAX_EVENTS_PER_TRACK,
                found: tempo_track_events,
            });
        }
        let mut total_events = tempo_track_events;
        for expanded in per_track_expanded {
            total_events = total_events
                .checked_add(expanded.checked_add(4).ok_or(DawError::TickOverflow)?)
                .ok_or(DawError::TickOverflow)?;
            if total_events > MAX_TOTAL_EVENTS {
                return Err(DawError::LimitExceeded {
                    kind: "суммарные события проекта",
                    limit: MAX_TOTAL_EVENTS,
                    found: total_events,
                });
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Deterministic SMF writer (additive, used by DAW export tests)
// ---------------------------------------------------------------------------

fn push_vlq(out: &mut Vec<u8>, value: u32) -> Result<(), MidiError> {
    if value > MAX_DAW_TICK as u32 {
        return Err(MidiError::LimitExceeded);
    }
    let mut buffer = [0_u8; 4];
    buffer[3] = (value & 0x7F) as u8;
    let mut remaining = value >> 7;
    let mut index = 3_usize;
    while remaining > 0 {
        index -= 1;
        buffer[index] = ((remaining & 0x7F) as u8) | 0x80;
        remaining >>= 7;
    }
    out.extend_from_slice(&buffer[index..]);
    Ok(())
}

fn push_bounded_payload(out: &mut Vec<u8>, payload: &[u8]) -> Result<(), MidiError> {
    if payload.len() > MAX_EVENT_DATA_BYTES {
        return Err(MidiError::LimitExceeded);
    }
    let length = u32::try_from(payload.len()).map_err(|_| MidiError::LimitExceeded)?;
    push_vlq(out, length)?;
    out.extend_from_slice(payload);
    Ok(())
}

fn encode_channel_message_to_smf(message: MidiMessage, out: &mut Vec<u8>) -> Result<(), MidiError> {
    match message {
        MidiMessage::NoteOff {
            channel,
            key,
            velocity,
        } => {
            if channel > 15 || key > 127 || velocity > 127 {
                return Err(MidiError::InvalidData);
            }
            out.extend_from_slice(&[0x80 | channel, key, velocity]);
        }
        MidiMessage::NoteOn {
            channel,
            key,
            velocity,
        } => {
            if channel > 15 || key > 127 || velocity == 0 || velocity > 127 {
                return Err(MidiError::InvalidData);
            }
            out.extend_from_slice(&[0x90 | channel, key, velocity]);
        }
        MidiMessage::PolyPressure {
            channel,
            key,
            pressure,
        } => {
            if channel > 15 || key > 127 || pressure > 127 {
                return Err(MidiError::InvalidData);
            }
            out.extend_from_slice(&[0xA0 | channel, key, pressure]);
        }
        MidiMessage::ControlChange {
            channel,
            controller,
            value,
        } => {
            if channel > 15 || controller > 127 || value > 127 {
                return Err(MidiError::InvalidData);
            }
            out.extend_from_slice(&[0xB0 | channel, controller, value]);
        }
        MidiMessage::ProgramChange { channel, program } => {
            if channel > 15 || program > 127 {
                return Err(MidiError::InvalidData);
            }
            out.extend_from_slice(&[0xC0 | channel, program]);
        }
        MidiMessage::ChannelPressure { channel, pressure } => {
            if channel > 15 || pressure > 127 {
                return Err(MidiError::InvalidData);
            }
            out.extend_from_slice(&[0xD0 | channel, pressure]);
        }
        MidiMessage::PitchBend { channel, value } => {
            if channel > 15 || value > PITCH_BEND_MAX {
                return Err(MidiError::InvalidData);
            }
            let lsb = (value & 0x7F) as u8;
            let msb = ((value >> 7) & 0x7F) as u8;
            out.extend_from_slice(&[0xE0 | channel, lsb, msb]);
        }
    }
    Ok(())
}

fn encode_meta_to_smf(meta: &MidiMeta, out: &mut Vec<u8>) -> Result<(), MidiError> {
    match meta {
        MidiMeta::Tempo {
            microseconds_per_quarter,
        } => {
            if *microseconds_per_quarter == 0 || *microseconds_per_quarter > 16_777_215 {
                return Err(MidiError::InvalidMeta);
            }
            out.extend_from_slice(&[
                0x51,
                0x03,
                ((*microseconds_per_quarter >> 16) & 0xFF) as u8,
                ((*microseconds_per_quarter >> 8) & 0xFF) as u8,
                (*microseconds_per_quarter & 0xFF) as u8,
            ]);
        }
        MidiMeta::TimeSignature {
            numerator,
            denominator_pow2,
            clocks_per_click,
            thirty_seconds_per_quarter,
        } => {
            if *numerator == 0 || *denominator_pow2 > 15 {
                return Err(MidiError::InvalidMeta);
            }
            out.extend_from_slice(&[
                0x58,
                0x04,
                *numerator,
                *denominator_pow2,
                *clocks_per_click,
                *thirty_seconds_per_quarter,
            ]);
        }
        MidiMeta::KeySignature {
            sharps_flats,
            minor,
        } => {
            if !(-7..=7).contains(sharps_flats) {
                return Err(MidiError::InvalidMeta);
            }
            out.extend_from_slice(&[0x59, 0x02, *sharps_flats as u8, u8::from(*minor)]);
        }
        MidiMeta::TrackName(text) => {
            out.push(0x03);
            push_bounded_payload(out, text.as_bytes())?;
        }
        MidiMeta::Text { kind, text } => {
            let meta_type = match kind {
                MetaTextKind::Text => 0x01,
                MetaTextKind::Copyright => 0x02,
                MetaTextKind::InstrumentName => 0x04,
                MetaTextKind::Lyric => 0x05,
                MetaTextKind::Marker => 0x06,
                MetaTextKind::CuePoint => 0x07,
                MetaTextKind::ProgramName => 0x08,
                MetaTextKind::DeviceName => 0x09,
            };
            out.push(meta_type);
            push_bounded_payload(out, text.as_bytes())?;
        }
        MidiMeta::EndOfTrack => out.extend_from_slice(&[0x2F, 0x00]),
        MidiMeta::Unknown { meta_type, data } => {
            if is_known_meta_type(*meta_type) {
                return Err(MidiError::InvalidMeta);
            }
            out.push(*meta_type);
            push_bounded_payload(out, data)?;
        }
    }
    Ok(())
}

fn encode_midi_event_to_smf(event: &MidiEvent, out: &mut Vec<u8>) -> Result<(), MidiError> {
    push_vlq(out, event.delta_ticks)?;
    match &event.kind {
        MidiEventKind::Channel(message) => encode_channel_message_to_smf(*message, out)?,
        MidiEventKind::Meta(meta) => {
            out.push(0xFF);
            encode_meta_to_smf(meta, out)?;
        }
        MidiEventKind::SysEx { data } => {
            out.push(0xF0);
            push_bounded_payload(out, data)?;
        }
    }
    Ok(())
}

impl MidiFile {
    /// Encode this model as a canonical deterministic Standard MIDI File byte
    /// vector (format 0 or 1, full status bytes, no running status).
    ///
    /// The writer validates format/track-count/division rules, per-track and
    /// total event limits, payload lengths, channel-message ranges, and requires
    /// every track to end with exactly one final `EndOfTrack` event (as produced
    /// by [`MidiFile::parse`]). Output byte size is bounded by
    /// [`MAX_MIDI_FILE_BYTES`].
    pub fn to_smf_bytes(&self) -> Result<Vec<u8>, MidiError> {
        if self.division & 0x8000 != 0 {
            return Err(MidiError::UnsupportedDivision);
        }
        if self.division == 0 {
            return Err(MidiError::InvalidData);
        }
        if self.tracks.is_empty() || self.tracks.len() > MAX_TRACKS {
            return Err(MidiError::LimitExceeded);
        }
        if self.format == MidiFormat::Format0 && self.tracks.len() != 1 {
            return Err(MidiError::InvalidHeader);
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"MThd");
        out.extend_from_slice(&6_u32.to_be_bytes());
        let format_raw: u16 = match self.format {
            MidiFormat::Format0 => 0,
            MidiFormat::Format1 => 1,
        };
        out.extend_from_slice(&format_raw.to_be_bytes());
        let track_count = u16::try_from(self.tracks.len()).map_err(|_| MidiError::LimitExceeded)?;
        out.extend_from_slice(&track_count.to_be_bytes());
        out.extend_from_slice(&self.division.to_be_bytes());

        let mut total_events = 0_usize;
        for track in &self.tracks {
            if track.events.is_empty() || track.events.len() > MAX_EVENTS_PER_TRACK {
                return Err(MidiError::LimitExceeded);
            }
            total_events = total_events
                .checked_add(track.events.len())
                .ok_or(MidiError::LimitExceeded)?;
            if total_events > MAX_TOTAL_EVENTS {
                return Err(MidiError::LimitExceeded);
            }
            for (index, event) in track.events.iter().enumerate() {
                let is_eot = matches!(event.kind, MidiEventKind::Meta(MidiMeta::EndOfTrack));
                let is_last = index + 1 == track.events.len();
                if is_eot != is_last {
                    return Err(MidiError::InvalidChunk);
                }
            }
            let mut body = Vec::new();
            for event in &track.events {
                encode_midi_event_to_smf(event, &mut body)?;
                if body.len() > MAX_MIDI_FILE_BYTES {
                    return Err(MidiError::LimitExceeded);
                }
            }
            if out.len().saturating_add(8).saturating_add(body.len()) > MAX_MIDI_FILE_BYTES {
                return Err(MidiError::LimitExceeded);
            }
            out.extend_from_slice(b"MTrk");
            let body_len = u32::try_from(body.len()).map_err(|_| MidiError::LimitExceeded)?;
            out.extend_from_slice(&body_len.to_be_bytes());
            out.extend_from_slice(&body);
        }
        Ok(out)
    }
}

#[derive(Clone)]
struct FlatDawEvent {
    tick: u64,
    order: u64,
    kind: MidiEventKind,
}

struct FlatDawTrack {
    name: String,
    channel: u8,
    gain: f64,
    pan: f64,
    audible: bool,
    events: Vec<FlatDawEvent>,
}

struct FlatDawProject {
    division: u16,
    tempo_events: Vec<TempoEvent>,
    total_ticks: u64,
    tracks: Vec<FlatDawTrack>,
}

struct AbsDawEvent {
    tick: u64,
    order: u64,
    kind: MidiEventKind,
}

fn daw_gain_to_cc7(gain: f64) -> u8 {
    (gain.clamp(0.0, 1.0) * 127.0).round().clamp(0.0, 127.0) as u8
}

fn daw_pan_to_cc10(pan: f64) -> u8 {
    (((pan.clamp(-1.0, 1.0) + 1.0) * 0.5 * 127.0).round()) as u8
}

fn abs_events_to_midi_track(
    mut events: Vec<AbsDawEvent>,
    end_tick: u64,
    name: Option<String>,
) -> Result<MidiTrack, DawError> {
    events.sort_by_key(|event| (event.tick, event.order));
    let mut output = Vec::with_capacity(events.len().saturating_add(1));
    let mut last_tick = 0_u64;
    for event in events {
        let delta = event
            .tick
            .checked_sub(last_tick)
            .ok_or(DawError::TickOverflow)?;
        let delta_ticks = u32::try_from(delta).map_err(|_| DawError::TickOverflow)?;
        output.push(MidiEvent {
            delta_ticks,
            kind: event.kind,
        });
        last_tick = event.tick;
    }
    let eot_delta = end_tick
        .checked_sub(last_tick)
        .ok_or(DawError::TickOverflow)?;
    let eot_ticks = u32::try_from(eot_delta).map_err(|_| DawError::TickOverflow)?;
    output.push(MidiEvent {
        delta_ticks: eot_ticks,
        kind: MidiEventKind::Meta(MidiMeta::EndOfTrack),
    });
    if output.len() > MAX_EVENTS_PER_TRACK {
        return Err(DawError::LimitExceeded {
            kind: "события MIDI-трека",
            limit: MAX_EVENTS_PER_TRACK,
            found: output.len(),
        });
    }
    Ok(MidiTrack {
        events: output,
        name,
    })
}

fn build_daw_tempo_track(flat: &FlatDawProject) -> Result<MidiTrack, DawError> {
    let mut events = Vec::with_capacity(flat.tempo_events.len().saturating_add(1));
    events.push(AbsDawEvent {
        tick: 0,
        order: 0,
        kind: MidiEventKind::Meta(MidiMeta::TrackName("Tempo Map".to_owned())),
    });
    for (index, tempo) in flat.tempo_events.iter().enumerate() {
        events.push(AbsDawEvent {
            tick: tempo.tick,
            order: 1_u64
                .checked_add(index as u64)
                .ok_or(DawError::TickOverflow)?,
            kind: MidiEventKind::Meta(MidiMeta::Tempo {
                microseconds_per_quarter: tempo.microseconds_per_quarter,
            }),
        });
    }
    abs_events_to_midi_track(events, flat.total_ticks, Some("Tempo Map".to_owned()))
}

fn build_daw_flat_midi_track(
    flat: &FlatDawProject,
    track: &FlatDawTrack,
    include_mixer_controls: bool,
) -> Result<MidiTrack, DawError> {
    let mut events = Vec::with_capacity(track.events.len().saturating_add(4));
    events.push(AbsDawEvent {
        tick: 0,
        order: 0,
        kind: MidiEventKind::Meta(MidiMeta::TrackName(track.name.clone())),
    });
    let order_base = if include_mixer_controls {
        events.push(AbsDawEvent {
            tick: 0,
            order: 1,
            kind: MidiEventKind::Channel(MidiMessage::ControlChange {
                channel: track.channel,
                controller: 7,
                value: daw_gain_to_cc7(track.gain),
            }),
        });
        events.push(AbsDawEvent {
            tick: 0,
            order: 2,
            kind: MidiEventKind::Channel(MidiMessage::ControlChange {
                channel: track.channel,
                controller: 10,
                value: daw_pan_to_cc10(track.pan),
            }),
        });
        3_u64
    } else {
        1_u64
    };
    for event in &track.events {
        events.push(AbsDawEvent {
            tick: event.tick,
            order: order_base
                .checked_add(event.order)
                .ok_or(DawError::TickOverflow)?,
            kind: event.kind.clone(),
        });
    }
    abs_events_to_midi_track(events, flat.total_ticks, Some(track.name.clone()))
}

impl DawProject {
    fn flatten_validated(&self) -> Result<FlatDawProject, DawError> {
        let mut tempo_events = Vec::with_capacity(self.tempo_changes.len().saturating_add(1));
        tempo_events.push(TempoEvent {
            tick: 0,
            microseconds_per_quarter: bpm_to_micros(self.initial_bpm)?,
        });
        for change in &self.tempo_changes {
            tempo_events.push(TempoEvent {
                tick: change.tick,
                microseconds_per_quarter: bpm_to_micros(change.bpm)?,
            });
        }
        let mut total_ticks = 0_u64;
        let any_solo = self.tracks.iter().any(|track| track.solo);
        let mut flat_tracks = Vec::with_capacity(self.tracks.len());
        for track in &self.tracks {
            let mut events: Vec<FlatDawEvent> = Vec::new();
            let mut order = 0_u64;
            for clip in &track.clips {
                let repeat_ticks = u64::from(clip.repeat)
                    .checked_mul(clip.length_ticks)
                    .ok_or(DawError::TickOverflow)?;
                let clip_end = clip
                    .start_tick
                    .checked_add(repeat_ticks)
                    .ok_or(DawError::TickOverflow)?;
                if clip_end > total_ticks {
                    total_ticks = clip_end;
                }
                let mut included: Vec<(u64, usize)> = Vec::new();
                let mut abs_tick = 0_u64;
                for (event_index, event) in clip.events.iter().enumerate() {
                    abs_tick = abs_tick
                        .checked_add(u64::from(event.delta_ticks))
                        .ok_or(DawError::TickOverflow)?;
                    if abs_tick < clip.offset_ticks {
                        continue;
                    }
                    if matches!(event.kind, MidiEventKind::Meta(MidiMeta::EndOfTrack)) {
                        continue;
                    }
                    included.push((abs_tick - clip.offset_ticks, event_index));
                }
                for pass in 0..clip.repeat {
                    let pass_offset = u64::from(pass)
                        .checked_mul(clip.length_ticks)
                        .ok_or(DawError::TickOverflow)?;
                    let base_tick = clip
                        .start_tick
                        .checked_add(pass_offset)
                        .ok_or(DawError::TickOverflow)?;
                    for &(relative_tick, event_index) in &included {
                        let tick = base_tick
                            .checked_add(relative_tick)
                            .ok_or(DawError::TickOverflow)?;
                        order = order.checked_add(1).ok_or(DawError::TickOverflow)?;
                        let event = clip.events.get(event_index).ok_or(DawError::TickOverflow)?;
                        events.push(FlatDawEvent {
                            tick,
                            order,
                            kind: event.kind.clone(),
                        });
                    }
                }
            }
            events.sort_by_key(|event| (event.tick, event.order));
            let audible = !track.muted && (!any_solo || track.solo);
            flat_tracks.push(FlatDawTrack {
                name: track.name.clone(),
                channel: track.channel,
                gain: track.gain,
                pan: track.pan,
                audible,
                events,
            });
        }
        if let Some(last_tempo) = tempo_events.last() {
            if last_tempo.tick > total_ticks {
                total_ticks = last_tempo.tick;
            }
        }
        if total_ticks > MAX_DAW_TICK {
            return Err(DawError::TickOverflow);
        }
        Ok(FlatDawProject {
            division: self.division,
            tempo_events,
            total_ticks,
            tracks: flat_tracks,
        })
    }

    /// Flatten the arrangement into a deterministic SMF format-1 [`MidiFile`].
    ///
    /// Track 0 is the tempo track (`TrackName` "Tempo Map", tempo meta events,
    /// EOT at project end). Every audible track follows in project order, with
    /// `TrackName`, initial CC7 (`min(gain, 1) * 127`), initial CC10
    /// (constant-power pan in `0..=127`), and its flattened clip events sorted
    /// by `(absolute_tick, clip_index, pass_index, event_index)`.
    ///
    /// Events at equal ticks keep deterministic order; `EndOfTrack` meta events
    /// inside clips are not copied; each output track ends with exactly one EOT.
    /// Muted tracks and, when any track is soloed, non-soloed tracks are
    /// omitted. The result is validated by [`MidiFile::to_smf_bytes`] when
    /// serialized.
    pub fn to_midi_file(&self) -> Result<MidiFile, DawError> {
        self.validate()?;
        let flat = self.flatten_validated()?;
        let tempo_track = build_daw_tempo_track(&flat)?;
        let mut tracks = Vec::with_capacity(flat.tracks.len().saturating_add(1));
        tracks.push(tempo_track);
        for track in &flat.tracks {
            if !track.audible {
                continue;
            }
            tracks.push(build_daw_flat_midi_track(&flat, track, true)?);
        }
        if tracks.len() > MAX_TRACKS {
            return Err(DawError::LimitExceeded {
                kind: "число MIDI-треков",
                limit: MAX_TRACKS,
                found: tracks.len(),
            });
        }
        let file = MidiFile {
            format: MidiFormat::Format1,
            division: flat.division,
            tracks,
        };
        // Force flattening/tempo-map validation up front so callers receive a
        // typed error before serializing bytes.
        let _ = file.tempo_map()?;
        Ok(file)
    }

    /// Render the DAW arrangement into deterministic interleaved PCM.
    ///
    /// Each audible track is synthesized independently with the existing
    /// offline MIDI synthesizer (its own 16-channel state; clip CC7/CC10 and
    /// pitch bend work as in [`render_midi_to_pcm`]), then mixed with exact
    /// linear `track.gain` and constant-power `track.pan` (stereo only),
    /// multiplied once by `project.master_gain * options.master_gain`, and
    /// soft-clipped with `tanh`. Muted tracks are skipped; if any track is
    /// soloed, non-soloed tracks are skipped. A project whose audible tracks
    /// are silent renders silence whose length follows the project timeline
    /// and the release tail of audible notes.
    ///
    /// All render limits (`max_duration_seconds`, `max_samples`, MIDI buffer
    /// ceilings, [`MAX_SYNTH_VOICES`] globally across tracks,
    /// [`MAX_RENDER_NOTES`]) are checked before allocating the output buffer.
    pub fn render_to_pcm(&self, options: &MidiRenderOptions) -> Result<PcmRender, DawError> {
        self.validate()?;
        validate_render_options(options)?;
        let effective_master = self.master_gain * options.master_gain;
        if !(0.0..=MAX_SYNTH_MASTER_GAIN).contains(&effective_master) {
            return Err(DawError::MasterGainOverflow(effective_master));
        }
        let flat = self.flatten_validated()?;
        let tempo_track = build_daw_tempo_track(&flat)?;
        let tempo_map = TempoMap::from_events(u32::from(flat.division), &flat.tempo_events)?;
        let timeline_end = tempo_map.ticks_to_seconds(flat.total_ticks)?;
        let mut inputs: Vec<DawTrackRenderInput> = Vec::new();
        for track in &flat.tracks {
            if track.audible {
                inputs.push(build_daw_render_input(&flat, &tempo_track, track)?);
            }
        }
        let (frames, pass_duration) = compute_daw_render_frames(options, timeline_end, &inputs)?;

        let base_note_sum = inputs.iter().try_fold(0_usize, |acc, input| {
            acc.checked_add(input.base_notes.len())
                .ok_or(MidiAudioError::LimitExceeded)
        })?;
        let total_notes = base_note_sum
            .checked_mul(options.loop_count as usize)
            .ok_or(MidiAudioError::LimitExceeded)?;
        if total_notes > MAX_RENDER_NOTES {
            return Err(MidiAudioError::LimitExceeded.into());
        }

        let mut scheduled: Vec<DawScheduledTrack> = Vec::with_capacity(inputs.len());
        for input in inputs {
            let (mut notes, mut controls) =
                build_render_schedule(&input.timeline, &input.base_notes, options, pass_duration)?;
            notes.sort_by_key(|note| note.start_frame);
            controls.sort_by_key(|event| event.frame);
            scheduled.push(DawScheduledTrack {
                notes,
                controls,
                gain: input.gain,
                pan_left: input.pan_left,
                pan_right: input.pan_right,
            });
        }
        validate_daw_voice_limit(&scheduled, frames)?;
        let (samples, max_peak) =
            render_daw_samples(frames, &scheduled, options, effective_master)?;
        let duration_seconds = if frames == 0 {
            0.0
        } else {
            frames as f64 / f64::from(options.sample_rate)
        };
        Ok(PcmRender {
            sample_rate: options.sample_rate,
            channels: options.channels,
            samples,
            duration_seconds,
            max_peak: max_peak as f32,
            note_count: total_notes,
        })
    }

    /// Render the project and write it as a WAV file through the existing
    /// [`PcmRender::write_wav`] / [`AudioAsset::save_wav`] path.
    ///
    /// Rendering errors and all size/sample limits are returned as typed
    /// [`DawError`] values; the file is written only after a complete render.
    pub fn write_wav(
        &self,
        path: impl AsRef<Path>,
        options: &MidiRenderOptions,
    ) -> Result<(), DawError> {
        let render = self.render_to_pcm(options)?;
        render.write_wav(path).map_err(DawError::Audio)
    }
}

fn build_daw_render_input(
    flat: &FlatDawProject,
    tempo_track: &MidiTrack,
    track: &FlatDawTrack,
) -> Result<DawTrackRenderInput, DawError> {
    let track_midi = build_daw_flat_midi_track(flat, track, false)?;
    let file = MidiFile {
        format: MidiFormat::Format1,
        division: flat.division,
        tracks: vec![tempo_track.clone(), track_midi],
    };
    let timeline = MidiTimeline::from_file(&file)?;
    let (base_notes, max_note_end, has_sounding) = build_base_notes(&file, timeline.tempo_map())?;
    let (pan_left, pan_right) = if track.pan <= -1.0 {
        (1.0, 0.0)
    } else if track.pan >= 1.0 {
        (0.0, 1.0)
    } else {
        let angle = (track.pan + 1.0) * std::f64::consts::FRAC_PI_4;
        (angle.cos(), angle.sin())
    };
    Ok(DawTrackRenderInput {
        gain: track.gain,
        pan_left,
        pan_right,
        timeline,
        base_notes,
        max_note_end,
        has_sounding,
    })
}

fn compute_daw_render_frames(
    options: &MidiRenderOptions,
    timeline_end: f64,
    inputs: &[DawTrackRenderInput],
) -> Result<(usize, f64), DawError> {
    let mut pass_duration = timeline_end;
    if !pass_duration.is_finite() || pass_duration < 0.0 {
        return Err(MidiAudioError::LimitExceeded.into());
    }
    for input in inputs {
        if input.has_sounding {
            let last_note_end = input.max_note_end + options.synth.release_seconds;
            if !last_note_end.is_finite() || last_note_end < 0.0 {
                return Err(MidiAudioError::LimitExceeded.into());
            }
            if last_note_end > pass_duration {
                pass_duration = last_note_end;
            }
        }
    }
    let total_duration =
        options.start_offset_seconds + pass_duration * f64::from(options.loop_count);
    if !total_duration.is_finite()
        || total_duration < 0.0
        || total_duration > options.max_duration_seconds
        || total_duration > MAX_RENDER_DURATION_SECONDS
    {
        return Err(MidiAudioError::LimitExceeded.into());
    }
    let frames_float = (total_duration * f64::from(options.sample_rate)).ceil();
    if !frames_float.is_finite() || frames_float < 0.0 || frames_float > usize::MAX as f64 {
        return Err(MidiAudioError::LimitExceeded.into());
    }
    let frames = frames_float as usize;
    let total_samples = frames
        .checked_mul(usize::from(options.channels))
        .ok_or(MidiAudioError::LimitExceeded)?;
    if frames > crate::audio::MAX_BUFFER_FRAMES
        || total_samples > crate::audio::MAX_BUFFER_SAMPLES
        || total_samples > options.max_samples
    {
        return Err(MidiAudioError::LimitExceeded.into());
    }
    Ok((frames, pass_duration))
}

struct DawTrackRenderInput {
    gain: f64,
    pan_left: f64,
    pan_right: f64,
    timeline: MidiTimeline,
    base_notes: Vec<BaseNote>,
    max_note_end: f64,
    has_sounding: bool,
}

struct DawScheduledTrack {
    notes: Vec<RenderNote>,
    controls: Vec<ControlEvent>,
    gain: f64,
    pan_left: f64,
    pan_right: f64,
}

struct DawTrackVoiceState {
    channel_states: [ChannelState; 16],
    voices: Vec<Voice>,
    control_index: usize,
    note_index: usize,
}

fn validate_daw_voice_limit(
    schedules: &[DawScheduledTrack],
    frames: usize,
) -> Result<(), MidiAudioError> {
    let total_notes = schedules
        .iter()
        .try_fold(0_usize, |acc, track| acc.checked_add(track.notes.len()))
        .ok_or(MidiAudioError::LimitExceeded)?;
    let capacity = total_notes
        .checked_mul(2)
        .ok_or(MidiAudioError::LimitExceeded)?;
    let mut sweep: Vec<(usize, i8)> = Vec::with_capacity(capacity);
    for track in schedules {
        for note in &track.notes {
            if note.gate_seconds <= 0.0 || note.span_frames == 0 || note.start_frame >= frames {
                continue;
            }
            let end_frame = note
                .start_frame
                .checked_add(note.span_frames)
                .ok_or(MidiAudioError::LimitExceeded)?;
            sweep.push((note.start_frame, 1));
            sweep.push((end_frame, -1));
        }
    }
    sweep.sort_by(|left, right| left.0.cmp(&right.0).then(left.1.cmp(&right.1)));
    let mut active = 0_i32;
    for (_, delta) in sweep {
        active += i32::from(delta);
        if active > MAX_SYNTH_VOICES as i32 {
            return Err(MidiAudioError::LimitExceeded);
        }
    }
    Ok(())
}

fn render_daw_samples(
    frames: usize,
    schedules: &[DawScheduledTrack],
    options: &MidiRenderOptions,
    effective_master: f64,
) -> Result<(Vec<f32>, f64), MidiAudioError> {
    let channels_usize = usize::from(options.channels);
    let total_samples = frames
        .checked_mul(channels_usize)
        .ok_or(MidiAudioError::LimitExceeded)?;
    let mut samples = vec![0.0_f32; total_samples];
    let synth = options.synth;
    let stereo = options.channels == 2;
    let inv_sample_rate = 1.0 / f64::from(options.sample_rate);
    let max_frequency = f64::from(options.sample_rate) * 0.49;
    let mut states: Vec<DawTrackVoiceState> = schedules
        .iter()
        .map(|_| DawTrackVoiceState {
            channel_states: [ChannelState::new(); 16],
            voices: Vec::with_capacity(MAX_SYNTH_VOICES),
            control_index: 0,
            note_index: 0,
        })
        .collect();
    let mut max_peak = 0.0_f64;
    for frame in 0..frames {
        let mut mono_sum = 0.0_f64;
        let mut left_sum = 0.0_f64;
        let mut right_sum = 0.0_f64;
        for (schedule, state) in schedules.iter().zip(states.iter_mut()) {
            apply_due_controls(
                frame,
                &mut state.control_index,
                &schedule.controls,
                &mut state.channel_states,
                &synth,
            );
            spawn_due_notes(
                frame,
                &mut state.note_index,
                &schedule.notes,
                &mut state.voices,
                &synth,
            )?;
            let (first, second) = mix_voices(
                frame,
                &mut state.voices,
                &state.channel_states,
                &synth,
                inv_sample_rate,
                max_frequency,
                stereo,
            );
            if stereo {
                left_sum += first * schedule.gain * schedule.pan_left;
                right_sum += second * schedule.gain * schedule.pan_right;
            } else {
                mono_sum += first * schedule.gain;
            }
        }
        let (out_left, out_right) = if stereo {
            (
                (left_sum * effective_master).tanh(),
                (right_sum * effective_master).tanh(),
            )
        } else {
            ((mono_sum * effective_master).tanh(), 0.0_f64)
        };
        if !out_left.is_finite() || !out_right.is_finite() {
            return Err(MidiAudioError::NonFiniteOutput);
        }
        let sample_index = frame * channels_usize;
        let left_f32 = out_left as f32;
        let right_f32 = out_right as f32;
        if !left_f32.is_finite() || !right_f32.is_finite() {
            return Err(MidiAudioError::NonFiniteOutput);
        }
        samples[sample_index] = left_f32;
        if stereo {
            samples[sample_index + 1] = right_f32;
        }
        let peak = out_left
            .abs()
            .max(if stereo { out_right.abs() } else { 0.0 });
        if peak > max_peak {
            max_peak = peak;
        }
    }
    Ok((samples, max_peak))
}

fn sanitize_import_name(raw: Option<&str>, fallback: &str) -> String {
    let cleaned: String = raw
        .unwrap_or("")
        .chars()
        .filter(|ch| !ch.is_control())
        .collect::<String>()
        .trim()
        .to_owned();
    let mut base = if cleaned.is_empty() {
        fallback.to_owned()
    } else {
        cleaned
    };
    if base.len() > MAX_DAW_NAME_BYTES {
        let mut end = MAX_DAW_NAME_BYTES;
        while end > 0 && !base.is_char_boundary(end) {
            end -= 1;
        }
        base.truncate(end);
        base = base.trim().to_owned();
        if base.is_empty() {
            fallback.clone_into(&mut base);
        }
    }
    base
}

fn unique_daw_name(base: String, used: &mut BTreeSet<String>) -> String {
    if !used.contains(&base) {
        used.insert(base.clone());
        return base;
    }
    let mut suffix = 2_u32;
    loop {
        let suffix_text = format!(" {suffix}");
        let mut truncated = base.clone();
        if truncated.len().saturating_add(suffix_text.len()) > MAX_DAW_NAME_BYTES {
            let mut end = MAX_DAW_NAME_BYTES.saturating_sub(suffix_text.len());
            while end > 0 && !truncated.is_char_boundary(end) {
                end -= 1;
            }
            truncated.truncate(end);
        }
        let candidate = format!("{}{}", truncated.trim_end(), suffix_text);
        if !used.contains(&candidate) {
            used.insert(candidate.clone());
            return candidate;
        }
        suffix = suffix.saturating_add(1);
    }
}

fn validate_import_file(file: &MidiFile) -> Result<(), DawError> {
    if file.division & 0x8000 != 0 {
        return Err(DawError::Midi(MidiError::UnsupportedDivision));
    }
    if file.division == 0 {
        return Err(DawError::Midi(MidiError::InvalidData));
    }
    if file.tracks.is_empty() || file.tracks.len() > MAX_TRACKS {
        return Err(DawError::Midi(MidiError::LimitExceeded));
    }
    if file.format == MidiFormat::Format0 && file.tracks.len() != 1 {
        return Err(DawError::Midi(MidiError::InvalidHeader));
    }
    let mut total_events = 0_usize;
    for track in &file.tracks {
        if track.events.len() > MAX_EVENTS_PER_TRACK {
            return Err(DawError::Midi(MidiError::LimitExceeded));
        }
        total_events = total_events
            .checked_add(track.events.len())
            .ok_or(MidiError::LimitExceeded)?;
        if total_events > MAX_TOTAL_EVENTS {
            return Err(DawError::Midi(MidiError::LimitExceeded));
        }
    }
    Ok(())
}

struct ImportedTrackEvents {
    total_ticks: u64,
    events: Vec<MidiEvent>,
    source_name: Option<String>,
    first_channel: Option<u8>,
}

fn collect_import_track_events(
    track: &MidiTrack,
    track_index: usize,
) -> Result<ImportedTrackEvents, DawError> {
    let total_ticks = track.total_ticks()?;
    if total_ticks > MAX_DAW_TICK {
        return Err(DawError::TickOverflow);
    }
    let mut clip_events: Vec<MidiEvent> = Vec::new();
    let mut pending_delta = 0_u64;
    let mut abs_tick = 0_u64;
    let mut source_name: Option<String> = None;
    let mut first_channel: Option<u8> = None;
    for (event_index, event) in track.events.iter().enumerate() {
        abs_tick = abs_tick
            .checked_add(u64::from(event.delta_ticks))
            .ok_or(DawError::TickOverflow)?;
        match &event.kind {
            MidiEventKind::Meta(MidiMeta::Tempo {
                microseconds_per_quarter,
            }) => {
                if *microseconds_per_quarter == 0 || *microseconds_per_quarter > 16_777_215 {
                    return Err(DawError::Midi(MidiError::InvalidMeta));
                }
                pending_delta = pending_delta
                    .checked_add(u64::from(event.delta_ticks))
                    .ok_or(DawError::TickOverflow)?;
                continue;
            }
            MidiEventKind::Meta(MidiMeta::EndOfTrack) => {
                pending_delta = pending_delta
                    .checked_add(u64::from(event.delta_ticks))
                    .ok_or(DawError::TickOverflow)?;
                continue;
            }
            MidiEventKind::Meta(MidiMeta::TrackName(text)) => {
                if source_name.is_none() && !text.trim().is_empty() {
                    source_name = Some(text.clone());
                }
                pending_delta = pending_delta
                    .checked_add(u64::from(event.delta_ticks))
                    .ok_or(DawError::TickOverflow)?;
                continue;
            }
            _ => {}
        }
        validate_daw_event(event, track_index, 0, event_index)?;
        if let MidiEventKind::Channel(message) = &event.kind {
            if first_channel.is_none() {
                first_channel = Some(message.channel().min(15));
            }
        }
        let combined_delta = pending_delta
            .checked_add(u64::from(event.delta_ticks))
            .ok_or(DawError::TickOverflow)?;
        let delta_ticks = u32::try_from(combined_delta).map_err(|_| DawError::TickOverflow)?;
        clip_events.push(MidiEvent {
            delta_ticks,
            kind: event.kind.clone(),
        });
        pending_delta = 0;
    }
    Ok(ImportedTrackEvents {
        total_ticks,
        events: clip_events,
        source_name,
        first_channel,
    })
}

fn convert_imported_track(
    format: MidiFormat,
    track: &MidiTrack,
    track_index: usize,
    track_number: usize,
    used_names: &mut BTreeSet<String>,
) -> Result<Option<DawTrack>, DawError> {
    let imported = collect_import_track_events(track, track_index)?;
    if imported.events.is_empty() && format != MidiFormat::Format0 {
        return Ok(None);
    }
    let raw_name = imported.source_name.as_deref().or(track.name.as_deref());
    let fallback = format!("Track {track_number}");
    let base_name = sanitize_import_name(raw_name, &fallback);
    let track_name = unique_daw_name(base_name, used_names);
    let clips = if imported.events.is_empty() {
        Vec::new()
    } else {
        vec![DawClip {
            name: None,
            start_tick: 0,
            repeat: 1,
            length_ticks: imported.total_ticks.max(1),
            offset_ticks: 0,
            events: imported.events,
        }]
    };
    Ok(Some(DawTrack {
        name: track_name,
        channel: imported.first_channel.unwrap_or(0),
        gain: 1.0,
        pan: 0.0,
        muted: false,
        solo: false,
        clips,
    }))
}

/// Import a parsed [`MidiFile`] into a DAW project.
///
/// Format 0 produces one DAW track; format 1 produces one DAW track per
/// non-empty source track (conductor tracks containing only tempo/name/EOT
/// events are skipped when other tracks exist). All tempo meta events are
/// collected into `initial_bpm`/`tempo_changes` via [`MidiFile::tempo_map`].
/// Tempo, track-name, and EOT meta events are removed from clips; the timing of
/// remaining delta-timed events is preserved. Each source track becomes one
/// clip at tick 0 with `length_ticks = max(track.total_ticks, 1)`, `repeat = 1`,
/// `offset_ticks = 0`; default mixer values are `gain = 1`, `pan = 0`,
/// `muted = false`, `solo = false`. Track names are sanitized, limited to
/// [`MAX_DAW_NAME_BYTES`], and made unique deterministically.
pub fn import_midi_file(file: &MidiFile, name: Option<&str>) -> Result<DawProject, DawError> {
    validate_import_file(file)?;
    let project_name = match name {
        Some(value) => {
            validate_daw_name(value, "project.name")?;
            value.to_owned()
        }
        None => "Imported MIDI".to_owned(),
    };
    let tempo_map = file.tempo_map()?;
    let tempo_slice = tempo_map.events();
    let initial_event = tempo_slice
        .first()
        .ok_or(DawError::Midi(MidiError::InvalidMeta))?;
    if initial_event.tick != 0 {
        return Err(DawError::Midi(MidiError::InvalidMeta));
    }
    let initial_bpm = micros_to_bpm(initial_event.microseconds_per_quarter)?;
    let mut tempo_changes = Vec::new();
    for tempo in tempo_slice.iter().skip(1) {
        if tempo.tick > MAX_DAW_TICK {
            return Err(DawError::TickOverflow);
        }
        tempo_changes.push(DawTempoChange {
            tick: tempo.tick,
            bpm: micros_to_bpm(tempo.microseconds_per_quarter)?,
        });
    }

    let mut used_names: BTreeSet<String> = BTreeSet::new();
    let mut daw_tracks: Vec<DawTrack> = Vec::new();
    for (track_index, track) in file.tracks.iter().enumerate() {
        let track_number = daw_tracks.len() + 1;
        if let Some(daw_track) = convert_imported_track(
            file.format,
            track,
            track_index,
            track_number,
            &mut used_names,
        )? {
            daw_tracks.push(daw_track);
        }
    }
    if daw_tracks.is_empty() {
        let fallback = "Track 1".to_owned();
        let first_track_name = file.tracks.first().and_then(|track| track.name.as_deref());
        let base_name = sanitize_import_name(first_track_name, &fallback);
        let track_name = unique_daw_name(base_name, &mut used_names);
        daw_tracks.push(DawTrack {
            name: track_name,
            channel: 0,
            gain: 1.0,
            pan: 0.0,
            muted: false,
            solo: false,
            clips: Vec::new(),
        });
    }
    let project = DawProject {
        name: project_name,
        division: file.division,
        initial_bpm,
        tempo_changes,
        tracks: daw_tracks,
        master_gain: 1.0,
    };
    project.validate()?;
    Ok(project)
}

fn daw_ogon_error(message: impl Into<String>) -> DawError {
    DawError::Serialization(message.into())
}

fn daw_ogon_expect_fields(
    attributes: &BTreeMap<String, OgonValue>,
    fields: &[&str],
    context: &str,
) -> Result<(), DawError> {
    for key in attributes.keys() {
        if !fields.contains(&key.as_str()) {
            return Err(daw_ogon_error(format!("{context}: неизвестное поле {key}")));
        }
    }
    for name in fields {
        if !attributes.contains_key(*name) {
            return Err(daw_ogon_error(format!(
                "{context}: отсутствует поле {name}"
            )));
        }
    }
    Ok(())
}

fn daw_ogon_u64(value: &OgonValue, context: &str) -> Result<u64, DawError> {
    match value {
        OgonValue::Int(number) if *number >= 0 => Ok(*number as u64),
        _ => Err(daw_ogon_error(format!(
            "{context}: ожидалось неотрицательное целое"
        ))),
    }
}

fn daw_ogon_i64(value: &OgonValue, context: &str) -> Result<i64, DawError> {
    match value {
        OgonValue::Int(number) => Ok(*number),
        _ => Err(daw_ogon_error(format!("{context}: ожидалось целое"))),
    }
}

fn daw_ogon_f64(value: &OgonValue, context: &str) -> Result<f64, DawError> {
    let number = match value {
        OgonValue::Float(number) => *number,
        OgonValue::Int(number) => *number as f64,
        _ => return Err(daw_ogon_error(format!("{context}: ожидалось число"))),
    };
    if !number.is_finite() {
        return Err(daw_ogon_error(format!(
            "{context}: недопустимое неконечное число"
        )));
    }
    Ok(number)
}

fn daw_ogon_bool(value: &OgonValue, context: &str) -> Result<bool, DawError> {
    match value {
        OgonValue::Bool(flag) => Ok(*flag),
        _ => Err(daw_ogon_error(format!("{context}: ожидался bool"))),
    }
}

fn daw_ogon_string<'a>(value: &'a OgonValue, context: &str) -> Result<&'a str, DawError> {
    match value {
        OgonValue::String(text) => Ok(text),
        _ => Err(daw_ogon_error(format!("{context}: ожидалась строка"))),
    }
}

fn daw_ogon_object<'a>(
    value: &'a OgonValue,
    context: &str,
) -> Result<&'a BTreeMap<String, OgonValue>, DawError> {
    match value {
        OgonValue::Object(entries) => Ok(entries),
        _ => Err(daw_ogon_error(format!("{context}: ожидался объект"))),
    }
}

fn daw_ogon_array<'a>(value: &'a OgonValue, context: &str) -> Result<&'a [OgonValue], DawError> {
    match value {
        OgonValue::Array(values) => Ok(values.as_slice()),
        _ => Err(daw_ogon_error(format!("{context}: ожидался массив"))),
    }
}

fn daw_ogon_base64(value: &OgonValue, context: &str) -> Result<Vec<u8>, DawError> {
    match value {
        OgonValue::Base64(bytes) => Ok(bytes.clone()),
        _ => Err(daw_ogon_error(format!(
            "{context}: ожидались двоичные данные BASE64"
        ))),
    }
}

fn daw_ogon_field<'a>(
    object: &'a BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<&'a OgonValue, DawError> {
    object
        .get(key)
        .ok_or_else(|| daw_ogon_error(format!("{context}: отсутствует поле {key}")))
}

fn daw_ogon_u64_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<u64, DawError> {
    daw_ogon_u64(
        daw_ogon_field(object, key, context)?,
        &format!("{context}.{key}"),
    )
}

fn daw_ogon_i64_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<i64, DawError> {
    daw_ogon_i64(
        daw_ogon_field(object, key, context)?,
        &format!("{context}.{key}"),
    )
}

fn daw_ogon_f64_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<f64, DawError> {
    daw_ogon_f64(
        daw_ogon_field(object, key, context)?,
        &format!("{context}.{key}"),
    )
}

fn daw_ogon_bool_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<bool, DawError> {
    daw_ogon_bool(
        daw_ogon_field(object, key, context)?,
        &format!("{context}.{key}"),
    )
}

fn daw_ogon_string_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<String, DawError> {
    Ok(daw_ogon_string(
        daw_ogon_field(object, key, context)?,
        &format!("{context}.{key}"),
    )?
    .to_owned())
}

fn daw_ogon_optional_string_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<Option<String>, DawError> {
    match daw_ogon_field(object, key, context)? {
        OgonValue::Null => Ok(None),
        OgonValue::String(text) => Ok(Some(text.clone())),
        _ => Err(daw_ogon_error(format!(
            "{context}.{key}: ожидалась строка или null"
        ))),
    }
}

fn daw_ogon_u8(value: &OgonValue, context: &str) -> Result<u8, DawError> {
    let raw = daw_ogon_u64(value, context)?;
    u8::try_from(raw).map_err(|_| daw_ogon_error(format!("{context}: значение вне диапазона u8")))
}

fn daw_ogon_u16(value: &OgonValue, context: &str) -> Result<u16, DawError> {
    let raw = daw_ogon_u64(value, context)?;
    u16::try_from(raw).map_err(|_| daw_ogon_error(format!("{context}: значение вне диапазона u16")))
}

fn daw_ogon_u32(value: &OgonValue, context: &str) -> Result<u32, DawError> {
    let raw = daw_ogon_u64(value, context)?;
    u32::try_from(raw).map_err(|_| daw_ogon_error(format!("{context}: значение вне диапазона u32")))
}

fn daw_ogon_u8_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<u8, DawError> {
    daw_ogon_u8(
        daw_ogon_field(object, key, context)?,
        &format!("{context}.{key}"),
    )
}

fn daw_ogon_u16_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<u16, DawError> {
    daw_ogon_u16(
        daw_ogon_field(object, key, context)?,
        &format!("{context}.{key}"),
    )
}

fn daw_ogon_u32_field(
    object: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<u32, DawError> {
    daw_ogon_u32(
        daw_ogon_field(object, key, context)?,
        &format!("{context}.{key}"),
    )
}

fn daw_text_kind_name(kind: MetaTextKind) -> &'static str {
    match kind {
        MetaTextKind::Text => "text",
        MetaTextKind::Copyright => "copyright",
        MetaTextKind::InstrumentName => "instrument_name",
        MetaTextKind::Lyric => "lyric",
        MetaTextKind::Marker => "marker",
        MetaTextKind::CuePoint => "cue_point",
        MetaTextKind::ProgramName => "program_name",
        MetaTextKind::DeviceName => "device_name",
    }
}

fn daw_text_kind_from_name(name: &str) -> Option<MetaTextKind> {
    match name {
        "text" => Some(MetaTextKind::Text),
        "copyright" => Some(MetaTextKind::Copyright),
        "instrument_name" => Some(MetaTextKind::InstrumentName),
        "lyric" => Some(MetaTextKind::Lyric),
        "marker" => Some(MetaTextKind::Marker),
        "cue_point" => Some(MetaTextKind::CuePoint),
        "program_name" => Some(MetaTextKind::ProgramName),
        "device_name" => Some(MetaTextKind::DeviceName),
        _ => None,
    }
}

fn daw_int_value(value: u64) -> Result<OgonValue, DawError> {
    let converted = i64::try_from(value)
        .map_err(|_| daw_ogon_error("целое значение вне диапазона OGON int"))?;
    Ok(OgonValue::Int(converted))
}

fn daw_channel_message_to_ogon(message: MidiMessage, object: &mut BTreeMap<String, OgonValue>) {
    match message {
        MidiMessage::NoteOff {
            channel,
            key,
            velocity,
        } => {
            object.insert("kind".to_owned(), OgonValue::String("note_off".to_owned()));
            object.insert("channel".to_owned(), OgonValue::Int(i64::from(channel)));
            object.insert("key".to_owned(), OgonValue::Int(i64::from(key)));
            object.insert("velocity".to_owned(), OgonValue::Int(i64::from(velocity)));
        }
        MidiMessage::NoteOn {
            channel,
            key,
            velocity,
        } => {
            object.insert("kind".to_owned(), OgonValue::String("note_on".to_owned()));
            object.insert("channel".to_owned(), OgonValue::Int(i64::from(channel)));
            object.insert("key".to_owned(), OgonValue::Int(i64::from(key)));
            object.insert("velocity".to_owned(), OgonValue::Int(i64::from(velocity)));
        }
        MidiMessage::PolyPressure {
            channel,
            key,
            pressure,
        } => {
            object.insert(
                "kind".to_owned(),
                OgonValue::String("poly_pressure".to_owned()),
            );
            object.insert("channel".to_owned(), OgonValue::Int(i64::from(channel)));
            object.insert("key".to_owned(), OgonValue::Int(i64::from(key)));
            object.insert("pressure".to_owned(), OgonValue::Int(i64::from(pressure)));
        }
        MidiMessage::ControlChange {
            channel,
            controller,
            value,
        } => {
            object.insert(
                "kind".to_owned(),
                OgonValue::String("control_change".to_owned()),
            );
            object.insert("channel".to_owned(), OgonValue::Int(i64::from(channel)));
            object.insert(
                "controller".to_owned(),
                OgonValue::Int(i64::from(controller)),
            );
            object.insert("value".to_owned(), OgonValue::Int(i64::from(value)));
        }
        MidiMessage::ProgramChange { channel, program } => {
            object.insert(
                "kind".to_owned(),
                OgonValue::String("program_change".to_owned()),
            );
            object.insert("channel".to_owned(), OgonValue::Int(i64::from(channel)));
            object.insert("program".to_owned(), OgonValue::Int(i64::from(program)));
        }
        MidiMessage::ChannelPressure { channel, pressure } => {
            object.insert(
                "kind".to_owned(),
                OgonValue::String("channel_pressure".to_owned()),
            );
            object.insert("channel".to_owned(), OgonValue::Int(i64::from(channel)));
            object.insert("pressure".to_owned(), OgonValue::Int(i64::from(pressure)));
        }
        MidiMessage::PitchBend { channel, value } => {
            object.insert(
                "kind".to_owned(),
                OgonValue::String("pitch_bend".to_owned()),
            );
            object.insert("channel".to_owned(), OgonValue::Int(i64::from(channel)));
            object.insert("value".to_owned(), OgonValue::Int(i64::from(value)));
        }
    }
}

fn daw_meta_to_ogon(meta: &MidiMeta, object: &mut BTreeMap<String, OgonValue>) {
    match meta {
        MidiMeta::Tempo {
            microseconds_per_quarter,
        } => {
            object.insert("kind".to_owned(), OgonValue::String("tempo".to_owned()));
            object.insert(
                "microseconds_per_quarter".to_owned(),
                OgonValue::Int(i64::from(*microseconds_per_quarter)),
            );
        }
        MidiMeta::TimeSignature {
            numerator,
            denominator_pow2,
            clocks_per_click,
            thirty_seconds_per_quarter,
        } => {
            object.insert(
                "kind".to_owned(),
                OgonValue::String("time_signature".to_owned()),
            );
            object.insert(
                "numerator".to_owned(),
                OgonValue::Int(i64::from(*numerator)),
            );
            object.insert(
                "denominator_pow2".to_owned(),
                OgonValue::Int(i64::from(*denominator_pow2)),
            );
            object.insert(
                "clocks_per_click".to_owned(),
                OgonValue::Int(i64::from(*clocks_per_click)),
            );
            object.insert(
                "thirty_seconds_per_quarter".to_owned(),
                OgonValue::Int(i64::from(*thirty_seconds_per_quarter)),
            );
        }
        MidiMeta::KeySignature {
            sharps_flats,
            minor,
        } => {
            object.insert(
                "kind".to_owned(),
                OgonValue::String("key_signature".to_owned()),
            );
            object.insert(
                "sharps_flats".to_owned(),
                OgonValue::Int(i64::from(*sharps_flats)),
            );
            object.insert("minor".to_owned(), OgonValue::Bool(*minor));
        }
        MidiMeta::TrackName(text) => {
            object.insert(
                "kind".to_owned(),
                OgonValue::String("track_name".to_owned()),
            );
            object.insert("text".to_owned(), OgonValue::String(text.clone()));
        }
        MidiMeta::Text { kind, text } => {
            object.insert("kind".to_owned(), OgonValue::String("text".to_owned()));
            object.insert(
                "text_kind".to_owned(),
                OgonValue::String(daw_text_kind_name(*kind).to_owned()),
            );
            object.insert("text".to_owned(), OgonValue::String(text.clone()));
        }
        MidiMeta::EndOfTrack => {
            object.insert(
                "kind".to_owned(),
                OgonValue::String("end_of_track".to_owned()),
            );
        }
        MidiMeta::Unknown { meta_type, data } => {
            object.insert(
                "kind".to_owned(),
                OgonValue::String("unknown_meta".to_owned()),
            );
            object.insert(
                "meta_type".to_owned(),
                OgonValue::Int(i64::from(*meta_type)),
            );
            object.insert("data".to_owned(), OgonValue::Base64(data.clone()));
        }
    }
}

fn daw_event_to_ogon(event: &MidiEvent) -> Result<OgonValue, DawError> {
    let mut object = BTreeMap::new();
    object.insert(
        "delta".to_owned(),
        daw_int_value(u64::from(event.delta_ticks))?,
    );
    match &event.kind {
        MidiEventKind::Channel(message) => daw_channel_message_to_ogon(*message, &mut object),
        MidiEventKind::Meta(meta) => daw_meta_to_ogon(meta, &mut object),
        MidiEventKind::SysEx { data } => {
            object.insert("kind".to_owned(), OgonValue::String("sysex".to_owned()));
            object.insert("data".to_owned(), OgonValue::Base64(data.clone()));
        }
    }
    Ok(OgonValue::Object(object))
}

fn daw_channel_event_from_ogon(
    kind: &str,
    object: &BTreeMap<String, OgonValue>,
    context: &str,
) -> Result<Option<MidiEventKind>, DawError> {
    let message = match kind {
        "note_off" => {
            daw_ogon_expect_fields(
                object,
                &["delta", "kind", "channel", "key", "velocity"],
                context,
            )?;
            MidiMessage::NoteOff {
                channel: daw_ogon_u8_field(object, "channel", context)?,
                key: daw_ogon_u8_field(object, "key", context)?,
                velocity: daw_ogon_u8_field(object, "velocity", context)?,
            }
        }
        "note_on" => {
            daw_ogon_expect_fields(
                object,
                &["delta", "kind", "channel", "key", "velocity"],
                context,
            )?;
            MidiMessage::NoteOn {
                channel: daw_ogon_u8_field(object, "channel", context)?,
                key: daw_ogon_u8_field(object, "key", context)?,
                velocity: daw_ogon_u8_field(object, "velocity", context)?,
            }
        }
        "poly_pressure" => {
            daw_ogon_expect_fields(
                object,
                &["delta", "kind", "channel", "key", "pressure"],
                context,
            )?;
            MidiMessage::PolyPressure {
                channel: daw_ogon_u8_field(object, "channel", context)?,
                key: daw_ogon_u8_field(object, "key", context)?,
                pressure: daw_ogon_u8_field(object, "pressure", context)?,
            }
        }
        "control_change" => {
            daw_ogon_expect_fields(
                object,
                &["delta", "kind", "channel", "controller", "value"],
                context,
            )?;
            MidiMessage::ControlChange {
                channel: daw_ogon_u8_field(object, "channel", context)?,
                controller: daw_ogon_u8_field(object, "controller", context)?,
                value: daw_ogon_u8_field(object, "value", context)?,
            }
        }
        "program_change" => {
            daw_ogon_expect_fields(object, &["delta", "kind", "channel", "program"], context)?;
            MidiMessage::ProgramChange {
                channel: daw_ogon_u8_field(object, "channel", context)?,
                program: daw_ogon_u8_field(object, "program", context)?,
            }
        }
        "channel_pressure" => {
            daw_ogon_expect_fields(object, &["delta", "kind", "channel", "pressure"], context)?;
            MidiMessage::ChannelPressure {
                channel: daw_ogon_u8_field(object, "channel", context)?,
                pressure: daw_ogon_u8_field(object, "pressure", context)?,
            }
        }
        "pitch_bend" => {
            daw_ogon_expect_fields(object, &["delta", "kind", "channel", "value"], context)?;
            MidiMessage::PitchBend {
                channel: daw_ogon_u8_field(object, "channel", context)?,
                value: daw_ogon_u16_field(object, "value", context)?,
            }
        }
        _ => return Ok(None),
    };
    Ok(Some(MidiEventKind::Channel(message)))
}

fn daw_meta_event_from_ogon(
    kind: &str,
    object: &BTreeMap<String, OgonValue>,
    context: &str,
) -> Result<Option<MidiEventKind>, DawError> {
    let meta = match kind {
        "tempo" => {
            daw_ogon_expect_fields(
                object,
                &["delta", "kind", "microseconds_per_quarter"],
                context,
            )?;
            MidiMeta::Tempo {
                microseconds_per_quarter: daw_ogon_u32_field(
                    object,
                    "microseconds_per_quarter",
                    context,
                )?,
            }
        }
        "time_signature" => {
            daw_ogon_expect_fields(
                object,
                &[
                    "delta",
                    "kind",
                    "numerator",
                    "denominator_pow2",
                    "clocks_per_click",
                    "thirty_seconds_per_quarter",
                ],
                context,
            )?;
            MidiMeta::TimeSignature {
                numerator: daw_ogon_u8_field(object, "numerator", context)?,
                denominator_pow2: daw_ogon_u8_field(object, "denominator_pow2", context)?,
                clocks_per_click: daw_ogon_u8_field(object, "clocks_per_click", context)?,
                thirty_seconds_per_quarter: daw_ogon_u8_field(
                    object,
                    "thirty_seconds_per_quarter",
                    context,
                )?,
            }
        }
        "key_signature" => {
            daw_ogon_expect_fields(object, &["delta", "kind", "sharps_flats", "minor"], context)?;
            let sharps = daw_ogon_i64_field(object, "sharps_flats", context)?;
            let sharps_flats = i8::try_from(sharps).map_err(|_| {
                daw_ogon_error(format!("{context}.sharps_flats: значение вне диапазона i8"))
            })?;
            MidiMeta::KeySignature {
                sharps_flats,
                minor: daw_ogon_bool_field(object, "minor", context)?,
            }
        }
        "track_name" => {
            daw_ogon_expect_fields(object, &["delta", "kind", "text"], context)?;
            MidiMeta::TrackName(daw_ogon_string_field(object, "text", context)?)
        }
        "text" => {
            daw_ogon_expect_fields(object, &["delta", "kind", "text_kind", "text"], context)?;
            let text_kind_name = daw_ogon_string_field(object, "text_kind", context)?;
            let text_kind = daw_text_kind_from_name(&text_kind_name).ok_or_else(|| {
                daw_ogon_error(format!(
                    "{context}.text_kind: неизвестный вид текста {text_kind_name}"
                ))
            })?;
            MidiMeta::Text {
                kind: text_kind,
                text: daw_ogon_string_field(object, "text", context)?,
            }
        }
        "end_of_track" => {
            daw_ogon_expect_fields(object, &["delta", "kind"], context)?;
            MidiMeta::EndOfTrack
        }
        "unknown_meta" => {
            daw_ogon_expect_fields(object, &["delta", "kind", "meta_type", "data"], context)?;
            let meta_type = daw_ogon_u8_field(object, "meta_type", context)?;
            let data = daw_ogon_base64(
                daw_ogon_field(object, "data", context)?,
                &format!("{context}.data"),
            )?;
            MidiMeta::Unknown { meta_type, data }
        }
        _ => return Ok(None),
    };
    Ok(Some(MidiEventKind::Meta(meta)))
}

fn daw_event_from_ogon(value: &OgonValue, context: &str) -> Result<MidiEvent, DawError> {
    let object = daw_ogon_object(value, context)?;
    let kind = daw_ogon_string(
        daw_ogon_field(object, "kind", context)?,
        &format!("{context}.kind"),
    )?;
    let delta = daw_ogon_u32_field(object, "delta", context)?;
    let event_kind = if let Some(channel) = daw_channel_event_from_ogon(kind, object, context)? {
        channel
    } else if let Some(meta) = daw_meta_event_from_ogon(kind, object, context)? {
        meta
    } else if kind == "sysex" {
        daw_ogon_expect_fields(object, &["delta", "kind", "data"], context)?;
        let data = daw_ogon_base64(
            daw_ogon_field(object, "data", context)?,
            &format!("{context}.data"),
        )?;
        MidiEventKind::SysEx { data }
    } else {
        return Err(daw_ogon_error(format!(
            "{context}.kind: неизвестный вид события {kind}"
        )));
    };
    Ok(MidiEvent {
        delta_ticks: delta,
        kind: event_kind,
    })
}

fn daw_clip_to_ogon(clip: &DawClip) -> Result<OgonValue, DawError> {
    let mut object = BTreeMap::new();
    object.insert(
        "name".to_owned(),
        match &clip.name {
            Some(name) => OgonValue::String(name.clone()),
            None => OgonValue::Null,
        },
    );
    object.insert("start_tick".to_owned(), daw_int_value(clip.start_tick)?);
    object.insert("repeat".to_owned(), OgonValue::Int(i64::from(clip.repeat)));
    object.insert("length_ticks".to_owned(), daw_int_value(clip.length_ticks)?);
    object.insert("offset_ticks".to_owned(), daw_int_value(clip.offset_ticks)?);
    let mut events = Vec::with_capacity(clip.events.len());
    for event in &clip.events {
        events.push(daw_event_to_ogon(event)?);
    }
    object.insert("events".to_owned(), OgonValue::Array(events));
    Ok(OgonValue::Object(object))
}

fn daw_track_to_ogon(track: &DawTrack) -> Result<OgonValue, DawError> {
    let mut object = BTreeMap::new();
    object.insert("name".to_owned(), OgonValue::String(track.name.clone()));
    object.insert(
        "channel".to_owned(),
        OgonValue::Int(i64::from(track.channel)),
    );
    object.insert("gain".to_owned(), OgonValue::Float(track.gain));
    object.insert("pan".to_owned(), OgonValue::Float(track.pan));
    object.insert("muted".to_owned(), OgonValue::Bool(track.muted));
    object.insert("solo".to_owned(), OgonValue::Bool(track.solo));
    let mut clips = Vec::with_capacity(track.clips.len());
    for clip in &track.clips {
        clips.push(daw_clip_to_ogon(clip)?);
    }
    object.insert("clips".to_owned(), OgonValue::Array(clips));
    Ok(OgonValue::Object(object))
}

fn daw_validate_ogon_metadata(metadata: &OgonMetadata) -> Result<(), DawError> {
    match metadata.version.as_deref() {
        Some("1.0") => {}
        Some(other) => {
            return Err(daw_ogon_error(format!(
                "версия OGON должна быть \"1.0\", получено {other:?}"
            )))
        }
        None => {
            return Err(daw_ogon_error(
                "в метаданных OGON отсутствует #!ogon version 1.0",
            ))
        }
    }
    let format = metadata
        .custom
        .get("format")
        .ok_or_else(|| daw_ogon_error("в метаданных OGON отсутствует #!format"))?;
    if format != DAW_PROJECT_OGON_FORMAT {
        return Err(daw_ogon_error(format!(
            "формат OGON должен быть {DAW_PROJECT_OGON_FORMAT:?}, получено {format:?}"
        )));
    }
    let schema = metadata
        .custom
        .get("schema")
        .ok_or_else(|| daw_ogon_error("в метаданных OGON отсутствует #!schema"))?;
    if schema != DAW_PROJECT_OGON_SCHEMA {
        return Err(DawError::UnsupportedSchema(schema.clone()));
    }
    for key in metadata.custom.keys() {
        if key != "format" && key != "schema" {
            return Err(daw_ogon_error(format!(
                "метаданные OGON содержат неподдерживаемое поле #!{key}"
            )));
        }
    }
    if metadata.author.is_some() {
        return Err(daw_ogon_error(
            "метаданные OGON не должны содержать #!author",
        ));
    }
    if metadata.description.is_some() {
        return Err(daw_ogon_error(
            "метаданные OGON не должны содержать #!description",
        ));
    }
    Ok(())
}

fn daw_tempo_changes_from_ogon(
    attributes: &BTreeMap<String, OgonValue>,
) -> Result<Vec<DawTempoChange>, DawError> {
    let tempo_values = daw_ogon_array(
        daw_ogon_field(attributes, "tempo_changes", "project")?,
        "project.tempo_changes",
    )?;
    if tempo_values.len() > MAX_DAW_TEMPO_CHANGES {
        return Err(DawError::LimitExceeded {
            kind: "число изменений темпа",
            limit: MAX_DAW_TEMPO_CHANGES,
            found: tempo_values.len(),
        });
    }
    let mut tempo_changes = Vec::with_capacity(tempo_values.len());
    for (index, value) in tempo_values.iter().enumerate() {
        let context = format!("project.tempo_changes[{index}]");
        let object = daw_ogon_object(value, &context)?;
        daw_ogon_expect_fields(object, &["tick", "bpm"], &context)?;
        tempo_changes.push(DawTempoChange {
            tick: daw_ogon_u64_field(object, "tick", &context)?,
            bpm: daw_ogon_f64_field(object, "bpm", &context)?,
        });
    }
    Ok(tempo_changes)
}

fn daw_clip_from_ogon(
    clip_value: &OgonValue,
    clip_index: usize,
    track_context: &str,
) -> Result<DawClip, DawError> {
    let clip_context = format!("{track_context}.clips[{clip_index}]");
    let clip_object = daw_ogon_object(clip_value, &clip_context)?;
    daw_ogon_expect_fields(
        clip_object,
        &[
            "name",
            "start_tick",
            "repeat",
            "length_ticks",
            "offset_ticks",
            "events",
        ],
        &clip_context,
    )?;
    let clip_name = daw_ogon_optional_string_field(clip_object, "name", &clip_context)?;
    let start_tick = daw_ogon_u64_field(clip_object, "start_tick", &clip_context)?;
    let repeat = daw_ogon_u32_field(clip_object, "repeat", &clip_context)?;
    let length_ticks = daw_ogon_u64_field(clip_object, "length_ticks", &clip_context)?;
    let offset_ticks = daw_ogon_u64_field(clip_object, "offset_ticks", &clip_context)?;
    let event_values = daw_ogon_array(
        daw_ogon_field(clip_object, "events", &clip_context)?,
        &format!("{clip_context}.events"),
    )?;
    if event_values.len() > MAX_DAW_EVENTS_PER_CLIP {
        return Err(DawError::LimitExceeded {
            kind: "события клипа",
            limit: MAX_DAW_EVENTS_PER_CLIP,
            found: event_values.len(),
        });
    }
    let mut events = Vec::with_capacity(event_values.len());
    for (event_index, event_value) in event_values.iter().enumerate() {
        events.push(daw_event_from_ogon(
            event_value,
            &format!("{clip_context}.events[{event_index}]"),
        )?);
    }
    Ok(DawClip {
        name: clip_name,
        start_tick,
        repeat,
        length_ticks,
        offset_ticks,
        events,
    })
}

fn daw_track_from_ogon(track_value: &OgonValue, track_index: usize) -> Result<DawTrack, DawError> {
    let track_context = format!("project.tracks[{track_index}]");
    let track_object = daw_ogon_object(track_value, &track_context)?;
    daw_ogon_expect_fields(
        track_object,
        &["name", "channel", "gain", "pan", "muted", "solo", "clips"],
        &track_context,
    )?;
    let track_name = daw_ogon_string_field(track_object, "name", &track_context)?;
    let channel = daw_ogon_u8_field(track_object, "channel", &track_context)?;
    let gain = daw_ogon_f64_field(track_object, "gain", &track_context)?;
    let pan = daw_ogon_f64_field(track_object, "pan", &track_context)?;
    let muted = daw_ogon_bool_field(track_object, "muted", &track_context)?;
    let solo = daw_ogon_bool_field(track_object, "solo", &track_context)?;
    let clip_values = daw_ogon_array(
        daw_ogon_field(track_object, "clips", &track_context)?,
        &format!("{track_context}.clips"),
    )?;
    if clip_values.len() > MAX_DAW_CLIPS_PER_TRACK {
        return Err(DawError::LimitExceeded {
            kind: "число клипов на треке",
            limit: MAX_DAW_CLIPS_PER_TRACK,
            found: clip_values.len(),
        });
    }
    let mut clips = Vec::with_capacity(clip_values.len());
    for (clip_index, clip_value) in clip_values.iter().enumerate() {
        clips.push(daw_clip_from_ogon(clip_value, clip_index, &track_context)?);
    }
    Ok(DawTrack {
        name: track_name,
        channel,
        gain,
        pan,
        muted,
        solo,
        clips,
    })
}

impl DawProject {
    /// Serialize the project to a canonical deterministic schema-1 OGON
    /// [`OgonDocument`].
    ///
    /// The document has `#!ogon version 1.0`,
    /// `#!format "3tone.audio.daw_project"`, `#!schema "1"`, and exactly one
    /// `@DawProject project` node containing all project, tempo, track, clip,
    /// and event fields. The project is validated before serialization.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, DawError> {
        self.validate()?;
        let mut custom = BTreeMap::new();
        custom.insert("format".to_owned(), DAW_PROJECT_OGON_FORMAT.to_owned());
        custom.insert("schema".to_owned(), DAW_PROJECT_OGON_SCHEMA.to_owned());
        let metadata = OgonMetadata {
            version: Some("1.0".to_owned()),
            author: None,
            description: None,
            custom,
        };
        let mut node = OgonNode::new("DawProject", "project");
        node.attributes
            .insert("name".to_owned(), OgonValue::String(self.name.clone()));
        node.attributes.insert(
            "division".to_owned(),
            OgonValue::Int(i64::from(self.division)),
        );
        node.attributes
            .insert("initial_bpm".to_owned(), OgonValue::Float(self.initial_bpm));
        node.attributes
            .insert("master_gain".to_owned(), OgonValue::Float(self.master_gain));
        let mut tempo_changes = Vec::with_capacity(self.tempo_changes.len());
        for change in &self.tempo_changes {
            let mut object = BTreeMap::new();
            object.insert("tick".to_owned(), daw_int_value(change.tick)?);
            object.insert("bpm".to_owned(), OgonValue::Float(change.bpm));
            tempo_changes.push(OgonValue::Object(object));
        }
        node.attributes
            .insert("tempo_changes".to_owned(), OgonValue::Array(tempo_changes));
        let mut tracks = Vec::with_capacity(self.tracks.len());
        for track in &self.tracks {
            tracks.push(daw_track_to_ogon(track)?);
        }
        node.attributes
            .insert("tracks".to_owned(), OgonValue::Array(tracks));
        let mut document = OgonDocument::new();
        document.metadata = metadata;
        document.graph.add_node(node).map_err(DawError::Ogon)?;
        Ok(document)
    }

    /// Parse a strict schema-1 OGON [`OgonDocument`] into a validated
    /// [`DawProject`].
    ///
    /// The document must contain exactly one `@DawProject project` node with
    /// the exact known fields, no extra graph content, valid metadata, known
    /// event kinds, finite numbers, in-range integers, and within all DAW
    /// limits. Unknown/missing/duplicate fields, wrong types, NaN/Infinity,
    /// and limit violations are rejected with typed errors without returning a
    /// partial project.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, DawError> {
        daw_validate_ogon_metadata(&document.metadata)?;
        if !document.schemas.is_empty() {
            return Err(daw_ogon_error(
                "OGON документ DAW не должен содержать схемы",
            ));
        }
        if !document.graph.edges.is_empty() {
            return Err(daw_ogon_error(
                "OGON документ DAW не должен содержать рёбра",
            ));
        }
        if !document.graph.data_blocks.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(daw_ogon_error(
                "OGON документ DAW не должен содержать data/table/template блоки",
            ));
        }
        if document.graph.nodes.len() != 1 {
            return Err(daw_ogon_error(
                "OGON документ DAW должен содержать ровно один узел",
            ));
        }
        let node = document
            .graph
            .node_by_id("project")
            .ok_or_else(|| daw_ogon_error("OGON узел DAW 'project' отсутствует"))?;
        if node.type_name != "DawProject" {
            return Err(daw_ogon_error(format!(
                "тип узла DAW должен быть 'DawProject', получено {:?}",
                node.type_name
            )));
        }
        if !node.tags.is_empty() {
            return Err(daw_ogon_error("узел DAW OGON не должен содержать теги"));
        }
        daw_ogon_expect_fields(
            &node.attributes,
            &[
                "name",
                "division",
                "initial_bpm",
                "master_gain",
                "tempo_changes",
                "tracks",
            ],
            "project",
        )?;
        let name = daw_ogon_string_field(&node.attributes, "name", "project")?;
        let division_raw = daw_ogon_u64_field(&node.attributes, "division", "project")?;
        let division = u16::try_from(division_raw)
            .map_err(|_| daw_ogon_error("project.division: значение вне диапазона u16"))?;
        let initial_bpm = daw_ogon_f64_field(&node.attributes, "initial_bpm", "project")?;
        let master_gain = daw_ogon_f64_field(&node.attributes, "master_gain", "project")?;

        let tempo_changes = daw_tempo_changes_from_ogon(&node.attributes)?;
        let track_values = daw_ogon_array(
            daw_ogon_field(&node.attributes, "tracks", "project")?,
            "project.tracks",
        )?;
        if track_values.len() > MAX_DAW_TRACKS {
            return Err(DawError::LimitExceeded {
                kind: "число треков",
                limit: MAX_DAW_TRACKS,
                found: track_values.len(),
            });
        }
        let mut tracks = Vec::with_capacity(track_values.len());
        for (track_index, track_value) in track_values.iter().enumerate() {
            tracks.push(daw_track_from_ogon(track_value, track_index)?);
        }
        let project = DawProject {
            name,
            division,
            initial_bpm,
            tempo_changes,
            tracks,
            master_gain,
        };
        project.validate()?;
        Ok(project)
    }

    /// Serialize the project to a canonical deterministic schema-1 OGON string.
    ///
    /// Output size is checked against [`MAX_DAW_OGON_BYTES`]. Invalid project
    /// state is rejected before serialization.
    pub fn to_ogon_string(&self) -> Result<String, DawError> {
        let document = self.to_ogon_document()?;
        let text = document.to_ogon().map_err(DawError::Ogon)?;
        if text.len() > MAX_DAW_OGON_BYTES {
            return Err(DawError::OgonTooLarge {
                size: text.len(),
                limit: MAX_DAW_OGON_BYTES,
            });
        }
        Ok(text)
    }

    /// Parse a strict schema-1 OGON string into a validated [`DawProject`].
    ///
    /// JSON input, empty input, oversized input, malformed OGON, unknown/extra
    /// fields, duplicates, broken types, NaN/Infinity, numeric overflow, and
    /// limit violations are rejected with typed errors.
    pub fn from_ogon_string(text: &str) -> Result<Self, DawError> {
        if text.len() > MAX_DAW_OGON_BYTES {
            return Err(DawError::OgonTooLarge {
                size: text.len(),
                limit: MAX_DAW_OGON_BYTES,
            });
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(daw_ogon_error("OGON документ DAW пуст"));
        }
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            return Err(DawError::JsonNotAllowed);
        }
        let document = OgonDocument::parse(text).map_err(DawError::Ogon)?;
        Self::from_ogon_document(&document)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_vlq(mut value: u32) -> Vec<u8> {
        let mut bytes = vec![(value & 0x7F) as u8];
        value >>= 7;
        while value > 0 {
            bytes.push(((value & 0x7F) as u8) | 0x80);
            value >>= 7;
        }
        bytes.reverse();
        bytes
    }

    fn push_event(body: &mut Vec<u8>, delta: u32, data: &[u8]) {
        body.extend_from_slice(&encode_vlq(delta));
        body.extend_from_slice(data);
    }

    fn push_eot(body: &mut Vec<u8>, delta: u32) {
        push_event(body, delta, &[0xFF, 0x2F, 0x00]);
    }

    fn track_chunk(body: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"MTrk");
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(body);
        out
    }

    fn smf(format: u16, division: u16, tracks: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"MThd");
        out.extend_from_slice(&6_u32.to_be_bytes());
        out.extend_from_slice(&format.to_be_bytes());
        out.extend_from_slice(&(tracks.len() as u16).to_be_bytes());
        out.extend_from_slice(&division.to_be_bytes());
        for track in tracks {
            out.extend_from_slice(track);
        }
        out
    }

    fn single_track_file(division: u16, body: &[u8]) -> Vec<u8> {
        smf(0, division, &[track_chunk(body)])
    }

    fn push_meta(body: &mut Vec<u8>, delta: u32, meta_type: u8, payload: &[u8]) {
        body.extend_from_slice(&encode_vlq(delta));
        body.push(0xFF);
        body.push(meta_type);
        body.extend_from_slice(&encode_vlq(payload.len() as u32));
        body.extend_from_slice(payload);
    }

    fn simple_timeline() -> Result<MidiSequencer, MidiError> {
        let mut body = Vec::new();
        push_event(&mut body, 0, &[0xC0, 0x01]);
        push_event(&mut body, 500, &[0xC0, 0x02]);
        push_event(&mut body, 500, &[0xC0, 0x03]);
        push_event(&mut body, 500, &[0xC0, 0x04]);
        push_event(&mut body, 500, &[0xC0, 0x05]);
        push_eot(&mut body, 500);
        let bytes = single_track_file(1000, &body);
        let file = MidiFile::parse(&bytes)?;
        MidiSequencer::from_file(&file)
    }

    #[test]
    fn midi_error_display_is_russian() {
        let variants = [
            MidiError::InvalidHeader,
            MidiError::InvalidChunk,
            MidiError::UnexpectedEof,
            MidiError::InvalidVlq,
            MidiError::InvalidStatus,
            MidiError::UnsupportedFormat,
            MidiError::UnsupportedDivision,
            MidiError::LimitExceeded,
            MidiError::InvalidMeta,
            MidiError::InvalidData,
            MidiError::InvalidTime,
        ];
        for variant in variants {
            let text = variant.to_string();
            assert!(text.starts_with("ошибка MIDI:"));
            assert!(text
                .chars()
                .any(|ch| ('\u{0400}'..='\u{04FF}').contains(&ch)));
        }
    }

    #[test]
    fn vlq_decodes_one_to_four_bytes_and_large_deltas() -> Result<(), MidiError> {
        assert_eq!(encode_vlq(0x00), vec![0x00]);
        assert_eq!(encode_vlq(0x7F), vec![0x7F]);
        assert_eq!(encode_vlq(0x80), vec![0x81, 0x00]);
        assert_eq!(encode_vlq(0x4000), vec![0x81, 0x80, 0x00]);
        assert_eq!(encode_vlq(0x0FFF_FFFF), vec![0xFF, 0xFF, 0xFF, 0x7F]);
        let deltas = [0x00_u32, 0x7F, 0x80, 0x4000, 0x0FFF_FFFF];
        let mut body = Vec::new();
        for delta in deltas {
            push_event(&mut body, delta, &[0xC0, 0x05]);
        }
        push_eot(&mut body, 1);
        let file = MidiFile::parse(&single_track_file(480, &body))?;
        assert_eq!(file.tracks.len(), 1);
        let event_deltas: Vec<u32> = file.tracks[0]
            .events
            .iter()
            .map(|event| event.delta_ticks)
            .collect();
        assert_eq!(event_deltas, vec![0, 0x7F, 0x80, 0x4000, 0x0FFF_FFFF, 1]);
        assert_eq!(
            file.tracks[0].events[0].kind,
            MidiEventKind::Channel(MidiMessage::ProgramChange {
                channel: 0,
                program: 5
            })
        );
        Ok(())
    }

    #[test]
    fn large_delta_accumulates_beyond_u32_without_overflow() -> Result<(), MidiError> {
        let mut body = Vec::new();
        for _ in 0..20 {
            push_event(&mut body, 0x0FFF_FFFF, &[0xC0, 0x05]);
        }
        push_eot(&mut body, 0x0FFF_FFFF);
        let file = MidiFile::parse(&single_track_file(480, &body))?;
        let timeline = MidiTimeline::from_file(&file)?;
        let last = timeline.events().last().ok_or(MidiError::InvalidChunk)?;
        assert!(last.tick > u64::from(u32::MAX));
        assert_eq!(last.tick, 21 * u64::from(0x0FFF_FFFF_u32));
        assert!(last.time_seconds.is_finite());
        assert!(timeline.duration_seconds() > 0.0);
        let huge = file.ticks_to_seconds(u64::MAX)?;
        assert!(huge.is_finite());
        assert!(huge > last.time_seconds);
        Ok(())
    }

    fn channel_message_body() -> Vec<u8> {
        let mut body = Vec::new();
        push_event(&mut body, 0, &[0x80, 60, 64]);
        push_event(&mut body, 0, &[0x90, 60, 100]);
        push_event(&mut body, 10, &[62, 100]);
        push_event(&mut body, 0, &[60, 0]);
        push_event(&mut body, 0, &[0xA1, 60, 50]);
        push_event(&mut body, 0, &[0xB2, 7, 127]);
        push_event(&mut body, 0, &[0xC3, 10]);
        push_event(&mut body, 0, &[0xD4, 90]);
        push_event(&mut body, 0, &[0xE5, 0x00, 0x40]);
        push_event(&mut body, 0, &[0xE5, 0x7F, 0x7F]);
        push_event(&mut body, 0, &[0xE6, 0x00, 0x00]);
        push_eot(&mut body, 5);
        body
    }

    #[test]
    fn parse_format0_running_status_and_note_messages() -> Result<(), MidiError> {
        let body = channel_message_body();
        let file = MidiFile::parse(&single_track_file(480, &body))?;
        assert_eq!(file.format, MidiFormat::Format0);
        assert_eq!(file.division, 480);
        let events = &file.tracks[0].events;
        assert_eq!(events.len(), 12);
        assert_eq!(
            events[0].kind,
            MidiEventKind::Channel(MidiMessage::NoteOff {
                channel: 0,
                key: 60,
                velocity: 64
            })
        );
        assert_eq!(
            events[1].kind,
            MidiEventKind::Channel(MidiMessage::NoteOn {
                channel: 0,
                key: 60,
                velocity: 100
            })
        );
        assert_eq!(events[2].delta_ticks, 10);
        assert_eq!(
            events[2].kind,
            MidiEventKind::Channel(MidiMessage::NoteOn {
                channel: 0,
                key: 62,
                velocity: 100
            })
        );
        assert_eq!(
            events[3].kind,
            MidiEventKind::Channel(MidiMessage::NoteOff {
                channel: 0,
                key: 60,
                velocity: 0
            })
        );
        assert_eq!(events[11].delta_ticks, 5);
        assert_eq!(events[11].kind, MidiEventKind::Meta(MidiMeta::EndOfTrack));
        Ok(())
    }

    #[test]
    fn parse_format0_other_channel_messages() -> Result<(), MidiError> {
        let body = channel_message_body();
        let file = MidiFile::parse(&single_track_file(480, &body))?;
        let events = &file.tracks[0].events;
        assert_eq!(
            events[4].kind,
            MidiEventKind::Channel(MidiMessage::PolyPressure {
                channel: 1,
                key: 60,
                pressure: 50
            })
        );
        assert_eq!(
            events[5].kind,
            MidiEventKind::Channel(MidiMessage::ControlChange {
                channel: 2,
                controller: 7,
                value: 127
            })
        );
        assert_eq!(
            events[6].kind,
            MidiEventKind::Channel(MidiMessage::ProgramChange {
                channel: 3,
                program: 10
            })
        );
        assert_eq!(
            events[7].kind,
            MidiEventKind::Channel(MidiMessage::ChannelPressure {
                channel: 4,
                pressure: 90
            })
        );
        assert_eq!(
            events[8].kind,
            MidiEventKind::Channel(MidiMessage::PitchBend {
                channel: 5,
                value: PITCH_BEND_CENTER
            })
        );
        assert_eq!(
            events[9].kind,
            MidiEventKind::Channel(MidiMessage::PitchBend {
                channel: 5,
                value: PITCH_BEND_MAX
            })
        );
        assert_eq!(
            events[10].kind,
            MidiEventKind::Channel(MidiMessage::PitchBend {
                channel: 6,
                value: 0
            })
        );
        let mut channels = Vec::new();
        for event in events {
            if let MidiEventKind::Channel(message) = &event.kind {
                channels.push(message.channel());
            }
        }
        assert_eq!(channels, vec![0, 0, 0, 0, 1, 2, 3, 4, 5, 5, 6]);
        Ok(())
    }

    #[test]
    fn running_status_is_cancelled_by_meta_and_sysex() {
        let mut meta_body = Vec::new();
        push_event(&mut meta_body, 0, &[0x90, 60, 100]);
        push_meta(&mut meta_body, 0, 0x01, b"A");
        push_event(&mut meta_body, 0, &[60, 64]);
        let meta_bytes = single_track_file(480, &meta_body);
        assert_eq!(
            MidiFile::parse(&meta_bytes).err(),
            Some(MidiError::InvalidStatus)
        );

        let mut sysex_body = Vec::new();
        push_event(&mut sysex_body, 0, &[0x90, 60, 100]);
        push_event(&mut sysex_body, 0, &[0xF0, 0x01, 0x7F]);
        push_event(&mut sysex_body, 0, &[60, 64]);
        let sysex_bytes = single_track_file(480, &sysex_body);
        assert_eq!(
            MidiFile::parse(&sysex_bytes).err(),
            Some(MidiError::InvalidStatus)
        );
    }

    #[test]
    fn parse_meta_events_text_and_track_name() -> Result<(), MidiError> {
        let mut body = Vec::new();
        push_meta(&mut body, 0, 0x03, "Фортепиано".as_bytes());
        push_meta(&mut body, 0, 0x51, &[0x07, 0xA1, 0x20]);
        push_meta(&mut body, 0, 0x58, &[4, 2, 24, 8]);
        push_meta(&mut body, 0, 0x59, &[0xFE, 0x01]);
        push_meta(&mut body, 0, 0x01, b"hello");
        push_meta(&mut body, 0, 0x02, b"(c)");
        push_meta(&mut body, 0, 0x04, b"Piano");
        push_meta(&mut body, 0, 0x05, b"la");
        push_meta(&mut body, 0, 0x06, b"verse");
        push_meta(&mut body, 0, 0x07, b"cue");
        push_meta(&mut body, 0, 0x08, b"prog");
        push_meta(&mut body, 0, 0x09, b"dev");
        push_meta(&mut body, 0, 0x7E, &[1, 2, 3]);
        push_meta(&mut body, 0, 0x03, b"Second");
        push_eot(&mut body, 0);
        let file = MidiFile::parse(&single_track_file(480, &body))?;
        let track = &file.tracks[0];
        assert_eq!(track.name.as_deref(), Some("Фортепиано"));
        let kinds: Vec<&MidiEventKind> = track.events.iter().map(|e| &e.kind).collect();
        assert_eq!(
            *kinds[1],
            MidiEventKind::Meta(MidiMeta::Tempo {
                microseconds_per_quarter: 500_000
            })
        );
        assert_eq!(
            *kinds[2],
            MidiEventKind::Meta(MidiMeta::TimeSignature {
                numerator: 4,
                denominator_pow2: 2,
                clocks_per_click: 24,
                thirty_seconds_per_quarter: 8
            })
        );
        assert_eq!(
            *kinds[3],
            MidiEventKind::Meta(MidiMeta::KeySignature {
                sharps_flats: -2,
                minor: true
            })
        );
        assert_eq!(
            *kinds[4],
            MidiEventKind::Meta(MidiMeta::Text {
                kind: MetaTextKind::Text,
                text: "hello".to_string()
            })
        );
        assert_eq!(
            *kinds[5],
            MidiEventKind::Meta(MidiMeta::Text {
                kind: MetaTextKind::Copyright,
                text: "(c)".to_string()
            })
        );
        let expected_kinds = [
            (6, MetaTextKind::InstrumentName, "Piano"),
            (7, MetaTextKind::Lyric, "la"),
            (8, MetaTextKind::Marker, "verse"),
            (9, MetaTextKind::CuePoint, "cue"),
            (10, MetaTextKind::ProgramName, "prog"),
            (11, MetaTextKind::DeviceName, "dev"),
        ];
        for (index, kind, text) in expected_kinds {
            assert_eq!(
                *kinds[index],
                MidiEventKind::Meta(MidiMeta::Text {
                    kind,
                    text: text.to_string()
                })
            );
        }
        assert_eq!(
            *kinds[12],
            MidiEventKind::Meta(MidiMeta::Unknown {
                meta_type: 0x7E,
                data: vec![1, 2, 3]
            })
        );
        assert_eq!(
            *kinds[13],
            MidiEventKind::Meta(MidiMeta::TrackName("Second".to_string()))
        );
        assert_eq!(*kinds[14], MidiEventKind::Meta(MidiMeta::EndOfTrack));
        Ok(())
    }

    #[test]
    fn invalid_utf8_text_is_decoded_lossily() -> Result<(), MidiError> {
        let mut body = Vec::new();
        push_meta(&mut body, 0, 0x01, &[0xFF, 0x41]);
        push_eot(&mut body, 0);
        let file = MidiFile::parse(&single_track_file(480, &body))?;
        let MidiEventKind::Meta(MidiMeta::Text { kind, text }) = &file.tracks[0].events[0].kind
        else {
            return Err(MidiError::InvalidData);
        };
        assert_eq!(*kind, MetaTextKind::Text);
        assert_eq!(text, "\u{FFFD}A");
        Ok(())
    }

    #[test]
    fn parse_sysex_payloads() -> Result<(), MidiError> {
        let mut body = Vec::new();
        push_event(&mut body, 0, &[0xF0, 0x03, 0x01, 0x02, 0xF7]);
        push_event(&mut body, 5, &[0xF7, 0x02, 0x03, 0x04]);
        push_eot(&mut body, 0);
        let file = MidiFile::parse(&single_track_file(480, &body))?;
        assert_eq!(
            file.tracks[0].events[0].kind,
            MidiEventKind::SysEx {
                data: vec![0x01, 0x02, 0xF7]
            }
        );
        assert_eq!(
            file.tracks[0].events[1].kind,
            MidiEventKind::SysEx {
                data: vec![0x03, 0x04]
            }
        );
        assert_eq!(file.tracks[0].events[1].delta_ticks, 5);
        Ok(())
    }

    #[test]
    fn format1_tempo_map_and_note_pairs() -> Result<(), MidiError> {
        let mut track0 = Vec::new();
        push_meta(&mut track0, 0, 0x51, &[0x07, 0xA1, 0x20]);
        push_event(&mut track0, 0, &[0x90, 60, 100]);
        push_meta(&mut track0, 480, 0x51, &[0x03, 0xD0, 0x90]);
        push_event(&mut track0, 480, &[0x80, 60, 0]);
        push_eot(&mut track0, 0);
        let mut track1 = Vec::new();
        push_event(&mut track1, 0, &[0xC1, 5]);
        push_event(&mut track1, 0, &[0xB1, 7, 100]);
        push_eot(&mut track1, 0);
        let bytes = smf(1, 480, &[track_chunk(&track0), track_chunk(&track1)]);
        let file = MidiFile::parse(&bytes)?;
        assert_eq!(file.format, MidiFormat::Format1);
        assert_eq!(file.tracks.len(), 2);
        let map = file.tempo_map()?;
        assert_eq!(map.division(), 480);
        assert_eq!(
            map.events(),
            &[
                TempoEvent {
                    tick: 0,
                    microseconds_per_quarter: 500_000
                },
                TempoEvent {
                    tick: 480,
                    microseconds_per_quarter: 250_000
                }
            ]
        );
        assert!(map.ticks_to_seconds(0)? == 0.0);
        assert!(map.ticks_to_seconds(480)? == 0.5);
        assert!(map.ticks_to_seconds(960)? == 0.75);
        assert!(map.ticks_to_seconds(1440)? == 1.0);
        assert!(file.ticks_to_seconds(1440)? == 1.0);
        let notes = file.to_note_events()?;
        assert_eq!(
            notes,
            vec![NoteEvent {
                track: 0,
                channel: 0,
                key: 60,
                velocity: 100,
                start_tick: 0,
                duration_ticks: 960
            }]
        );
        assert!(file.duration_seconds()? == 0.75);
        Ok(())
    }

    #[test]
    fn tempo_at_equal_tick_uses_last_track_and_validation() -> Result<(), MidiError> {
        let mut track0 = Vec::new();
        push_meta(&mut track0, 0, 0x51, &[0x07, 0xA1, 0x20]);
        push_eot(&mut track0, 0);
        let mut track1 = Vec::new();
        push_meta(&mut track1, 0, 0x51, &[0x03, 0xD0, 0x90]);
        push_eot(&mut track1, 0);
        let bytes = smf(1, 480, &[track_chunk(&track0), track_chunk(&track1)]);
        let file = MidiFile::parse(&bytes)?;
        let map = file.tempo_map()?;
        assert_eq!(
            map.events(),
            &[TempoEvent {
                tick: 0,
                microseconds_per_quarter: 250_000
            }]
        );
        assert!(map.ticks_to_seconds(480)? == 0.25);

        let empty = TempoMap::from_events(480, &[])?;
        assert_eq!(
            empty.events(),
            &[TempoEvent {
                tick: 0,
                microseconds_per_quarter: DEFAULT_TEMPO_MICROS_PER_QUARTER
            }]
        );
        assert!(empty.ticks_to_seconds(480)? == 0.5);

        let deferred = TempoMap::from_events(
            480,
            &[TempoEvent {
                tick: 960,
                microseconds_per_quarter: 250_000,
            }],
        )?;
        assert_eq!(deferred.events().len(), 2);
        assert!(deferred.events()[1].tick == 960);
        assert!(deferred.ticks_to_seconds(480)? == 0.5);
        assert!(deferred.ticks_to_seconds(960)? == 1.0);
        assert!(deferred.ticks_to_seconds(1440)? == 1.25);

        assert_eq!(
            TempoMap::from_events(0, &[]).err(),
            Some(MidiError::InvalidData)
        );
        assert_eq!(
            TempoMap::from_events(0x8000, &[]).err(),
            Some(MidiError::InvalidData)
        );
        assert_eq!(
            TempoMap::from_events(
                480,
                &[TempoEvent {
                    tick: 0,
                    microseconds_per_quarter: 0
                }]
            )
            .err(),
            Some(MidiError::InvalidMeta)
        );
        let manual = MidiFile {
            format: MidiFormat::Format0,
            division: 0,
            tracks: Vec::new(),
        };
        assert_eq!(manual.tempo_map().err(), Some(MidiError::InvalidData));
        Ok(())
    }

    #[test]
    fn note_pairs_fifo_nested_unclosed_and_unmatched() -> Result<(), MidiError> {
        let mut track0 = Vec::new();
        push_event(&mut track0, 0, &[0x90, 60, 80]);
        push_event(&mut track0, 10, &[0x90, 60, 100]);
        push_event(&mut track0, 10, &[0x80, 60, 0]);
        push_event(&mut track0, 10, &[0x80, 60, 0]);
        push_event(&mut track0, 10, &[0x80, 61, 0]);
        push_event(&mut track0, 10, &[0x91, 62, 64]);
        push_event(&mut track0, 0, &[0x92, 63, 70]);
        push_event(&mut track0, 0, &[0x82, 63, 0]);
        push_eot(&mut track0, 100);
        let mut track1 = Vec::new();
        push_event(&mut track1, 50, &[0x90, 60, 50]);
        push_event(&mut track1, 20, &[0x80, 60, 0]);
        push_eot(&mut track1, 0);
        let bytes = smf(1, 480, &[track_chunk(&track0), track_chunk(&track1)]);
        let file = MidiFile::parse(&bytes)?;
        let notes = file.to_note_events()?;
        assert_eq!(
            notes,
            vec![
                NoteEvent {
                    track: 0,
                    channel: 0,
                    key: 60,
                    velocity: 80,
                    start_tick: 0,
                    duration_ticks: 20
                },
                NoteEvent {
                    track: 0,
                    channel: 0,
                    key: 60,
                    velocity: 100,
                    start_tick: 10,
                    duration_ticks: 20
                },
                NoteEvent {
                    track: 0,
                    channel: 1,
                    key: 62,
                    velocity: 64,
                    start_tick: 50,
                    duration_ticks: 100
                },
                NoteEvent {
                    track: 0,
                    channel: 2,
                    key: 63,
                    velocity: 70,
                    start_tick: 50,
                    duration_ticks: 0
                },
                NoteEvent {
                    track: 1,
                    channel: 0,
                    key: 60,
                    velocity: 50,
                    start_tick: 50,
                    duration_ticks: 20
                },
            ]
        );
        Ok(())
    }

    #[test]
    fn invalid_meta_events_are_rejected() {
        let cases: Vec<(u8, Vec<u8>)> = vec![
            (0x2F, vec![0x00]),
            (0x51, vec![0x01, 0x02]),
            (0x51, vec![0x00, 0x00, 0x00]),
            (0x58, vec![4, 2, 24]),
            (0x58, vec![0, 2, 24, 8]),
            (0x58, vec![4, 16, 24, 8]),
            (0x59, vec![0x00]),
            (0x59, vec![0x08, 0x00]),
            (0x59, vec![0xF8, 0x00]),
            (0x59, vec![0x00, 0x02]),
        ];
        for (meta_type, payload) in cases {
            let mut body = Vec::new();
            push_meta(&mut body, 0, meta_type, &payload);
            let bytes = single_track_file(480, &body);
            assert_eq!(
                MidiFile::parse(&bytes).err(),
                Some(MidiError::InvalidMeta),
                "meta_type={meta_type:#04X} payload={payload:?}"
            );
        }
    }

    #[test]
    fn header_format_and_division_errors() {
        assert_eq!(MidiFile::parse(&[]).err(), Some(MidiError::UnexpectedEof));
        assert_eq!(
            MidiFile::parse(b"MTh").err(),
            Some(MidiError::UnexpectedEof)
        );
        assert_eq!(
            MidiFile::parse(b"XXXX\x00\x00\x00\x06\x00\x00\x00\x01\x01\xE0").err(),
            Some(MidiError::InvalidHeader)
        );
        let mut short_header = b"MThd".to_vec();
        short_header.extend_from_slice(&4_u32.to_be_bytes());
        short_header.extend_from_slice(&[0, 0, 0, 1]);
        assert_eq!(
            MidiFile::parse(&short_header).err(),
            Some(MidiError::InvalidHeader)
        );
        let mut truncated_header = b"MThd".to_vec();
        truncated_header.extend_from_slice(&6_u32.to_be_bytes());
        truncated_header.extend_from_slice(&[0, 0, 0, 1]);
        assert_eq!(
            MidiFile::parse(&truncated_header).err(),
            Some(MidiError::UnexpectedEof)
        );
        let format2 = smf(2, 480, &[track_chunk(&[0xFF, 0x2F, 0x00])]);
        assert_eq!(
            MidiFile::parse(&format2).err(),
            Some(MidiError::UnsupportedFormat)
        );
        let format3 = smf(3, 480, &[track_chunk(&[0xFF, 0x2F, 0x00])]);
        assert_eq!(
            MidiFile::parse(&format3).err(),
            Some(MidiError::UnsupportedFormat)
        );
        let smpte = smf(0, 0xE728, &[track_chunk(&[0xFF, 0x2F, 0x00])]);
        assert_eq!(
            MidiFile::parse(&smpte).err(),
            Some(MidiError::UnsupportedDivision)
        );
        let zero_division = smf(0, 0, &[track_chunk(&[0xFF, 0x2F, 0x00])]);
        assert_eq!(
            MidiFile::parse(&zero_division).err(),
            Some(MidiError::InvalidData)
        );
        let no_tracks = smf(1, 480, &[]);
        assert_eq!(
            MidiFile::parse(&no_tracks).err(),
            Some(MidiError::InvalidHeader)
        );
        let mut format0_two_tracks = smf(
            0,
            480,
            &[
                track_chunk(&[0xFF, 0x2F, 0x00]),
                track_chunk(&[0xFF, 0x2F, 0x00]),
            ],
        );
        // Force declared ntrks=2 while keeping format 0.
        format0_two_tracks[10] = 0;
        format0_two_tracks[11] = 2;
        assert_eq!(
            MidiFile::parse(&format0_two_tracks).err(),
            Some(MidiError::InvalidHeader)
        );
        let mut too_many_tracks = smf(1, 480, &[]);
        let count = (MAX_TRACKS as u16) + 1;
        too_many_tracks[10] = (count >> 8) as u8;
        too_many_tracks[11] = (count & 0xFF) as u8;
        assert_eq!(
            MidiFile::parse(&too_many_tracks).err(),
            Some(MidiError::LimitExceeded)
        );
    }

    #[test]
    fn chunk_and_event_errors() {
        let mut bad_magic = smf(0, 480, &[]);
        bad_magic[11] = 1;
        bad_magic.extend_from_slice(b"MTrx");
        bad_magic.extend_from_slice(&3_u32.to_be_bytes());
        bad_magic.extend_from_slice(&[0xFF, 0x2F, 0x00]);
        assert_eq!(
            MidiFile::parse(&bad_magic).err(),
            Some(MidiError::InvalidChunk)
        );

        let mut long_chunk = smf(0, 480, &[]);
        long_chunk[11] = 1;
        long_chunk.extend_from_slice(b"MTrk");
        long_chunk.extend_from_slice(&10_u32.to_be_bytes());
        long_chunk.extend_from_slice(&[0xFF, 0x2F, 0x00]);
        assert_eq!(
            MidiFile::parse(&long_chunk).err(),
            Some(MidiError::InvalidChunk)
        );

        let mut no_eot = Vec::new();
        push_event(&mut no_eot, 0, &[0xC0, 0x01]);
        assert_eq!(
            MidiFile::parse(&single_track_file(480, &no_eot)).err(),
            Some(MidiError::InvalidChunk)
        );

        let truncated_event = single_track_file(480, &[0x00, 0x90, 0x3C]);
        assert_eq!(
            MidiFile::parse(&truncated_event).err(),
            Some(MidiError::UnexpectedEof)
        );

        let bad_data_byte = single_track_file(480, &[0x00, 0x90, 0x80]);
        assert_eq!(
            MidiFile::parse(&bad_data_byte).err(),
            Some(MidiError::InvalidData)
        );

        let missing_status = single_track_file(480, &[0x00, 0x3C, 0x40]);
        assert_eq!(
            MidiFile::parse(&missing_status).err(),
            Some(MidiError::InvalidStatus)
        );

        let unknown_status = single_track_file(480, &[0x00, 0xF1, 0x00]);
        assert_eq!(
            MidiFile::parse(&unknown_status).err(),
            Some(MidiError::InvalidStatus)
        );

        let vlq_five_bytes = single_track_file(480, &[0x80, 0x80, 0x80, 0x80, 0x00, 0xC0, 0x01]);
        assert_eq!(
            MidiFile::parse(&vlq_five_bytes).err(),
            Some(MidiError::InvalidVlq)
        );

        let vlq_eof = single_track_file(480, &[0x80]);
        assert_eq!(
            MidiFile::parse(&vlq_eof).err(),
            Some(MidiError::UnexpectedEof)
        );

        let mut meta_truncated = Vec::new();
        meta_truncated.extend_from_slice(&[0x00, 0xFF, 0x01, 0x05, b'a', b'b']);
        assert_eq!(
            MidiFile::parse(&single_track_file(480, &meta_truncated)).err(),
            Some(MidiError::UnexpectedEof)
        );

        let mut meta_too_long = Vec::new();
        meta_too_long.extend_from_slice(&[0x00, 0xFF, 0x01]);
        meta_too_long.extend_from_slice(&encode_vlq((MAX_EVENT_DATA_BYTES as u32) + 1));
        assert_eq!(
            MidiFile::parse(&single_track_file(480, &meta_too_long)).err(),
            Some(MidiError::LimitExceeded)
        );

        let mut sysex_too_long = Vec::new();
        sysex_too_long.extend_from_slice(&[0x00, 0xF0]);
        sysex_too_long.extend_from_slice(&encode_vlq((MAX_EVENT_DATA_BYTES as u32) + 1));
        assert_eq!(
            MidiFile::parse(&single_track_file(480, &sysex_too_long)).err(),
            Some(MidiError::LimitExceeded)
        );

        let oversized = vec![0_u8; MAX_MIDI_FILE_BYTES + 1];
        assert_eq!(
            MidiFile::parse(&oversized).err(),
            Some(MidiError::LimitExceeded)
        );
    }

    #[test]
    fn event_limit_per_track_is_enforced() {
        let mut body = Vec::with_capacity(MAX_EVENTS_PER_TRACK * 3 + 8);
        body.extend_from_slice(&[0x00, 0x90, 0x3C, 0x40]);
        for _ in 1..=MAX_EVENTS_PER_TRACK {
            body.extend_from_slice(&[0x00, 0x3C, 0x40]);
        }
        push_eot(&mut body, 0);
        let bytes = single_track_file(480, &body);
        assert_eq!(
            MidiFile::parse(&bytes).err(),
            Some(MidiError::LimitExceeded)
        );
    }

    #[test]
    fn timeline_orders_events_and_filters_intervals() -> Result<(), MidiError> {
        let mut track0 = Vec::new();
        push_event(&mut track0, 0, &[0xC0, 1]);
        push_event(&mut track0, 2000, &[0xC0, 2]);
        push_eot(&mut track0, 0);
        let mut track1 = Vec::new();
        push_event(&mut track1, 0, &[0xC1, 3]);
        push_event(&mut track1, 1000, &[0xC1, 4]);
        push_eot(&mut track1, 1000);
        let bytes = smf(1, 1000, &[track_chunk(&track0), track_chunk(&track1)]);
        let file = MidiFile::parse(&bytes)?;
        let timeline = MidiTimeline::from_file(&file)?;
        let order: Vec<(u64, usize, usize)> = timeline
            .events()
            .iter()
            .map(|event| (event.tick, event.track_index, event.event_index))
            .collect();
        assert_eq!(
            order,
            vec![
                (0, 0, 0),
                (0, 1, 0),
                (1000, 1, 1),
                (2000, 0, 1),
                (2000, 0, 2),
                (2000, 1, 2),
            ]
        );
        assert!(timeline.duration_seconds() == 1.0);
        let first = timeline.events_between(0.0, 0.5)?;
        assert_eq!(first.len(), 2);
        assert!(first[0].time_seconds == 0.0);
        let middle = timeline.events_between(0.25, 0.75)?;
        assert_eq!(middle.len(), 1);
        assert!(middle[0].time_seconds == 0.5);
        let second = timeline.events_between(0.5, 1.0)?;
        assert_eq!(second.len(), 1);
        assert!(second[0].time_seconds == 0.5);
        assert!(timeline.events_between(0.5, 0.5)?.is_empty());
        let final_events = timeline.events_between(1.0, 2.0)?;
        assert_eq!(final_events.len(), 3);
        assert!(final_events.iter().all(|event| event.time_seconds == 1.0));
        assert_eq!(
            timeline.events_between(-0.1, 1.0).err(),
            Some(MidiError::InvalidTime)
        );
        assert_eq!(
            timeline.events_between(1.0, 0.5).err(),
            Some(MidiError::InvalidTime)
        );
        assert_eq!(
            timeline.events_between(f64::NAN, 1.0).err(),
            Some(MidiError::InvalidTime)
        );
        assert_eq!(
            timeline.events_between(0.0, f64::INFINITY).err(),
            Some(MidiError::InvalidTime)
        );
        Ok(())
    }

    #[test]
    fn sequencer_advance_seek_reset_and_next_events() -> Result<(), MidiError> {
        let mut sequencer = simple_timeline()?;
        assert!(sequencer.advance_seconds(0.0)?.is_empty());
        assert!(sequencer.position_seconds() == 0.0);
        let first = sequencer.advance_seconds(0.25)?;
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].time_seconds, 0.0);
        assert!(sequencer.position_seconds() == 0.25);
        let second = sequencer.advance_seconds(0.25)?;
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].time_seconds, 0.25);
        assert!(sequencer.position_seconds() == 0.5);
        let third = sequencer.next_events(1.0)?;
        assert_eq!(third.len(), 2);
        assert_eq!(third[0].time_seconds, 0.5);
        assert_eq!(third[1].time_seconds, 0.75);
        assert!(sequencer.position_seconds() == 1.0);
        assert!(sequencer.next_events(1.0)?.is_empty());

        let before = sequencer.position_seconds();
        assert_eq!(
            sequencer.next_events(0.5).err(),
            Some(MidiError::InvalidTime)
        );
        assert_eq!(
            sequencer.advance_seconds(-0.1).err(),
            Some(MidiError::InvalidTime)
        );
        assert_eq!(
            sequencer.advance_seconds(f64::NAN).err(),
            Some(MidiError::InvalidTime)
        );
        assert!(sequencer.position_seconds() == before);

        sequencer.seek_seconds(0.25)?;
        assert!(sequencer.advance_seconds(0.0)?.is_empty());
        let after_seek = sequencer.advance_seconds(0.25)?;
        assert_eq!(after_seek.len(), 1);
        assert_eq!(after_seek[0].time_seconds, 0.25);
        assert_eq!(
            sequencer.seek_seconds(-1.0).err(),
            Some(MidiError::InvalidTime)
        );
        assert_eq!(
            sequencer.seek_seconds(f64::NAN).err(),
            Some(MidiError::InvalidTime)
        );
        assert!(sequencer.position_seconds() == 0.5);

        sequencer.reset();
        assert!(sequencer.position_seconds() == 0.0);
        let all = sequencer.advance_seconds(2.0)?;
        let times: Vec<f64> = all.iter().map(|event| event.time_seconds).collect();
        assert_eq!(times, vec![0.0, 0.25, 0.5, 0.75, 1.0, 1.25]);
        Ok(())
    }

    #[test]
    fn sequencer_loop_wraps_and_validates_range() -> Result<(), MidiError> {
        let mut sequencer = simple_timeline()?;
        assert_eq!(
            sequencer.set_loop(0.5, 0.5).err(),
            Some(MidiError::InvalidTime)
        );
        assert_eq!(
            sequencer.set_loop(0.6, 0.5).err(),
            Some(MidiError::InvalidTime)
        );
        assert_eq!(
            sequencer.set_loop(-0.1, 0.5).err(),
            Some(MidiError::InvalidTime)
        );
        assert_eq!(
            sequencer.set_loop(0.0, f64::INFINITY).err(),
            Some(MidiError::InvalidTime)
        );
        assert!(sequencer.loop_range().is_none());
        sequencer.set_loop(0.25, 0.75)?;
        assert_eq!(sequencer.loop_range(), Some((0.25, 0.75)));
        sequencer.seek_seconds(0.25)?;
        let wrapped = sequencer.advance_seconds(0.5)?;
        assert_eq!(wrapped.len(), 2);
        assert_eq!(wrapped[0].time_seconds, 0.25);
        assert_eq!(wrapped[1].time_seconds, 0.5);
        assert!(sequencer.position_seconds() == 0.25);

        let cycle = sequencer.advance_seconds(0.25)?;
        assert_eq!(cycle.len(), 1);
        assert_eq!(cycle[0].time_seconds, 0.25);
        assert!(sequencer.position_seconds() == 0.5);

        let multi = sequencer.advance_seconds(1.25)?;
        let multi_times: Vec<f64> = multi.iter().map(|event| event.time_seconds).collect();
        assert_eq!(multi_times, vec![0.5, 0.25, 0.5, 0.25, 0.5]);
        assert!(sequencer.position_seconds() == 0.25);

        sequencer.clear_loop();
        assert!(sequencer.loop_range().is_none());
        sequencer.seek_seconds(0.0)?;
        let all = sequencer.advance_seconds(2.0)?;
        assert_eq!(all.len(), 6);
        assert_eq!(all[5].time_seconds, 1.25);

        sequencer.seek_seconds(1.25)?;
        sequencer.set_loop(0.0, 0.5)?;
        let wrap_zero = sequencer.advance_seconds(0.0)?;
        assert!(wrap_zero.is_empty());
        assert!(sequencer.position_seconds() == 0.25);
        let half = sequencer.advance_seconds(0.25)?;
        assert_eq!(half.len(), 1);
        assert_eq!(half[0].time_seconds, 0.25);
        assert!(sequencer.position_seconds() == 0.0);

        sequencer.set_loop(0.1, 0.2)?;
        sequencer.seek_seconds(0.1)?;
        let empty_cycle = sequencer.advance_seconds(10.0)?;
        assert!(empty_cycle.is_empty());
        let position = sequencer.position_seconds();
        assert!((0.1..0.2).contains(&position));

        sequencer.set_loop(0.0, 0.001)?;
        sequencer.seek_seconds(0.0)?;
        assert_eq!(
            sequencer.advance_seconds(100.0).err(),
            Some(MidiError::LimitExceeded)
        );
        assert!(sequencer.position_seconds() == 0.0);
        assert_eq!(sequencer.advance_seconds(0.0005)?.len(), 1);
        Ok(())
    }

    fn render_single_note_file(
        division: u16,
        ticks: u32,
        key: u8,
        velocity: u8,
    ) -> Result<MidiFile, MidiError> {
        let mut body = Vec::new();
        push_event(&mut body, 0, &[0x90, key, velocity]);
        push_event(&mut body, ticks, &[0x80, key, 0]);
        push_eot(&mut body, 0);
        MidiFile::parse(&single_track_file(division, &body))
    }

    fn mono_render_options() -> MidiRenderOptions {
        MidiRenderOptions {
            sample_rate: 44_100,
            channels: 1,
            master_gain: 1.0,
            max_duration_seconds: 30.0,
            max_samples: 4_000_000,
            synth: SynthOptions {
                attack_seconds: 0.01,
                decay_seconds: 0.05,
                sustain_level: 0.8,
                release_seconds: 0.02,
                ..SynthOptions::default()
            },
            ..MidiRenderOptions::default()
        }
    }

    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum: f64 = samples
            .iter()
            .map(|sample| f64::from(*sample) * f64::from(*sample))
            .sum();
        (sum / samples.len() as f64).sqrt() as f32
    }

    fn estimate_frequency(
        samples: &[f32],
        sample_rate: u32,
        start_seconds: f64,
        end_seconds: f64,
    ) -> f64 {
        let start = (start_seconds * f64::from(sample_rate)) as usize;
        let end = ((end_seconds * f64::from(sample_rate)) as usize).min(samples.len());
        if start >= end || end - start < 2 {
            return 0.0;
        }
        let mut crossings = 0_usize;
        let mut previous = samples[start];
        for sample in &samples[start + 1..end] {
            if previous <= 0.0 && *sample > 0.0 {
                crossings += 1;
            }
            previous = *sample;
        }
        let window = (end - start) as f64 / f64::from(sample_rate);
        if window > 0.0 {
            crossings as f64 / window
        } else {
            0.0
        }
    }

    fn tempo_bytes(micros_per_quarter: u32) -> [u8; 3] {
        [
            ((micros_per_quarter >> 16) & 0xFF) as u8,
            ((micros_per_quarter >> 8) & 0xFF) as u8,
            (micros_per_quarter & 0xFF) as u8,
        ]
    }

    fn audio_error_tag(error: &MidiAudioError) -> &'static str {
        match error {
            MidiAudioError::Midi(_) => "midi",
            MidiAudioError::Audio(_) => "audio",
            MidiAudioError::AudioAsset(_) => "asset",
            MidiAudioError::InvalidSampleRate => "sample_rate",
            MidiAudioError::InvalidChannels => "channels",
            MidiAudioError::InvalidGain => "gain",
            MidiAudioError::InvalidEnvelope => "envelope",
            MidiAudioError::InvalidPitchBendRange => "pitch_bend_range",
            MidiAudioError::InvalidLoop => "loop",
            MidiAudioError::InvalidOffset => "offset",
            MidiAudioError::InvalidLimit => "limit_option",
            MidiAudioError::LimitExceeded => "limit",
            MidiAudioError::NonFiniteOutput => "non_finite",
        }
    }

    #[test]
    fn midi_audio_error_display_is_russian_and_converts_midi_error() {
        let variants = [
            MidiAudioError::Midi(MidiError::InvalidData),
            MidiAudioError::Audio(AudioError::InvalidSampleRate),
            MidiAudioError::AudioAsset(AudioAssetError::InvalidFormat),
            MidiAudioError::InvalidSampleRate,
            MidiAudioError::InvalidChannels,
            MidiAudioError::InvalidGain,
            MidiAudioError::InvalidEnvelope,
            MidiAudioError::InvalidPitchBendRange,
            MidiAudioError::InvalidLoop,
            MidiAudioError::InvalidOffset,
            MidiAudioError::InvalidLimit,
            MidiAudioError::LimitExceeded,
            MidiAudioError::NonFiniteOutput,
        ];
        for variant in variants {
            let text = variant.to_string();
            assert!(text.starts_with("ошибка аудио MIDI:"));
            assert!(text
                .chars()
                .any(|ch| ('\u{0400}'..='\u{04FF}').contains(&ch)));
        }
        let converted: MidiAudioError = MidiError::InvalidTime.into();
        assert!(matches!(
            converted,
            MidiAudioError::Midi(MidiError::InvalidTime)
        ));
    }

    #[test]
    fn render_a4_produces_440hz_and_release_tail() -> Result<(), MidiAudioError> {
        let file = render_single_note_file(480, 480, 69, 100)?;
        let options = mono_render_options();
        let render = render_midi_to_pcm(&file, &options)?;
        assert_eq!(render.sample_rate, 44_100);
        assert_eq!(render.channels, 1);
        assert_eq!(render.note_count, 1);
        assert_eq!(render.frame_count(), render.samples.len());
        assert!((render.duration_seconds - 0.52).abs() < 0.002);
        assert!(render.max_peak > 0.2 && render.max_peak <= 1.0);
        assert!(render.samples.iter().all(|sample| sample.is_finite()));
        assert_eq!(render.samples[0], 0.0);
        let frequency = estimate_frequency(&render.samples, render.sample_rate, 0.08, 0.45);
        assert!(
            (frequency - 440.0).abs() < 5.0,
            "expected 440 Hz, got {frequency}"
        );
        let last_sample_abs = render.samples.last().map_or(1.0, |sample| sample.abs());
        assert!(last_sample_abs < 0.005, "last sample {last_sample_abs}");
        Ok(())
    }

    #[test]
    fn render_chord_sums_polyphonic_energy() -> Result<(), MidiAudioError> {
        let single = render_single_note_file(480, 480, 69, 100)?;
        let mut body = Vec::new();
        push_event(&mut body, 0, &[0x90, 69, 100]);
        push_event(&mut body, 0, &[0x90, 73, 100]);
        push_event(&mut body, 480, &[0x80, 69, 0]);
        push_event(&mut body, 0, &[0x80, 73, 0]);
        push_eot(&mut body, 0);
        let chord = MidiFile::parse(&single_track_file(480, &body))?;
        let mut options = mono_render_options();
        options.master_gain = 0.4;
        let single_render = render_midi_to_pcm(&single, &options)?;
        let chord_render = render_midi_to_pcm(&chord, &options)?;
        assert_eq!(single_render.note_count, 1);
        assert_eq!(chord_render.note_count, 2);
        assert_eq!(chord_render.frame_count(), single_render.frame_count());
        let single_rms = rms(&single_render.samples);
        let chord_rms = rms(&chord_render.samples);
        assert!(single_rms > 0.01);
        assert!(
            chord_rms > single_rms * 1.2,
            "chord_rms={chord_rms} single_rms={single_rms}"
        );
        assert!(chord_render.max_peak <= 1.0);
        Ok(())
    }

    #[test]
    fn velocity_scales_amplitude() -> Result<(), MidiAudioError> {
        let loud = render_single_note_file(480, 480, 69, 127)?;
        let quiet = render_single_note_file(480, 480, 69, 64)?;
        let mut options = mono_render_options();
        options.master_gain = 0.25;
        let loud_render = render_midi_to_pcm(&loud, &options)?;
        let quiet_render = render_midi_to_pcm(&quiet, &options)?;
        let loud_rms = rms(&loud_render.samples);
        let quiet_rms = rms(&quiet_render.samples);
        assert!(loud_rms > 0.05);
        assert!(quiet_render.max_peak < loud_render.max_peak);
        let ratio = quiet_rms / loud_rms;
        assert!(
            (0.3..0.7).contains(&ratio),
            "velocity ratio should be near 64/127, got {ratio}"
        );
        Ok(())
    }

    fn pitch_bend_file(value: u16) -> Result<MidiFile, MidiError> {
        let lsb = (value & 0x7F) as u8;
        let msb = ((value >> 7) & 0x7F) as u8;
        let mut body = Vec::new();
        push_event(&mut body, 0, &[0xE0, lsb, msb]);
        push_event(&mut body, 0, &[0x90, 69, 100]);
        push_event(&mut body, 480, &[0x80, 69, 0]);
        push_eot(&mut body, 0);
        MidiFile::parse(&single_track_file(480, &body))
    }

    #[test]
    fn pitch_bend_changes_frequency_with_clamped_range() -> Result<(), MidiAudioError> {
        let up_file = pitch_bend_file(PITCH_BEND_MAX)?;
        let down_file = pitch_bend_file(0)?;
        let options = mono_render_options();
        let up = render_midi_to_pcm(&up_file, &options)?;
        let down = render_midi_to_pcm(&down_file, &options)?;
        let up_freq = estimate_frequency(&up.samples, up.sample_rate, 0.08, 0.45);
        let down_freq = estimate_frequency(&down.samples, down.sample_rate, 0.08, 0.45);
        let expected_up = 440.0 * 2.0_f64.powf(2.0 / 12.0);
        let expected_down = 440.0 * 2.0_f64.powf(-2.0 / 12.0);
        assert!(
            (up_freq - expected_up).abs() < 6.0,
            "up_freq={up_freq} expected={expected_up}"
        );
        assert!(
            (down_freq - expected_down).abs() < 6.0,
            "down_freq={down_freq} expected={expected_down}"
        );
        let mut zero_range = options;
        zero_range.synth.pitch_bend_range_semitones = 0.0;
        let unbent = render_midi_to_pcm(&up_file, &zero_range)?;
        let unbent_freq = estimate_frequency(&unbent.samples, unbent.sample_rate, 0.08, 0.45);
        assert!(
            (unbent_freq - 440.0).abs() < 5.0,
            "unbent_freq={unbent_freq}"
        );
        Ok(())
    }

    #[test]
    fn tempo_change_scales_duration() -> Result<(), MidiAudioError> {
        let mut slow_body = Vec::new();
        push_meta(&mut slow_body, 0, 0x51, &tempo_bytes(500_000));
        push_event(&mut slow_body, 0, &[0x90, 69, 100]);
        push_event(&mut slow_body, 480, &[0x80, 69, 0]);
        push_eot(&mut slow_body, 0);
        let slow_file = MidiFile::parse(&single_track_file(480, &slow_body))?;

        let mut fast_body = Vec::new();
        push_meta(&mut fast_body, 0, 0x51, &tempo_bytes(250_000));
        push_event(&mut fast_body, 0, &[0x90, 69, 100]);
        push_event(&mut fast_body, 480, &[0x80, 69, 0]);
        push_eot(&mut fast_body, 0);
        let fast_file = MidiFile::parse(&single_track_file(480, &fast_body))?;

        let mut options = mono_render_options();
        options.synth.release_seconds = 0.01;
        let slow = render_midi_to_pcm(&slow_file, &options)?;
        let fast = render_midi_to_pcm(&fast_file, &options)?;
        assert!((slow.duration_seconds - 0.51).abs() < 0.002);
        assert!((fast.duration_seconds - 0.26).abs() < 0.002);
        assert!(fast.duration_seconds < slow.duration_seconds * 0.6);

        let mut mixed_body = Vec::new();
        push_meta(&mut mixed_body, 0, 0x51, &tempo_bytes(500_000));
        push_event(&mut mixed_body, 0, &[0x90, 69, 100]);
        push_meta(&mut mixed_body, 480, 0x51, &tempo_bytes(250_000));
        push_event(&mut mixed_body, 480, &[0x80, 69, 0]);
        push_eot(&mut mixed_body, 0);
        let mixed_file = MidiFile::parse(&single_track_file(480, &mixed_body))?;
        let mixed = render_midi_to_pcm(&mixed_file, &options)?;
        assert!((mixed.duration_seconds - 0.76).abs() < 0.003);
        Ok(())
    }

    #[test]
    fn loop_count_and_start_offset_repeat_passes() -> Result<(), MidiAudioError> {
        let file = render_single_note_file(1000, 100, 69, 127)?;
        let mut options = mono_render_options();
        options.sample_rate = 10_000;
        options.max_duration_seconds = 1.0;
        options.max_samples = 100_000;
        options.loop_count = 2;
        options.start_offset_seconds = 0.02;
        options.synth.release_seconds = 0.0;
        let render = render_midi_to_pcm(&file, &options)?;
        assert_eq!(render.note_count, 2);
        assert_eq!(render.frame_count(), 1200);
        assert!((render.duration_seconds - 0.12).abs() < 1e-9);
        assert!(render.samples[..200].iter().all(|sample| *sample == 0.0));
        let first_pass = &render.samples[200..700];
        let second_pass = &render.samples[700..1200];
        assert!(rms(first_pass) > 0.05);
        assert_eq!(first_pass, second_pass);
        Ok(())
    }

    #[test]
    fn mono_stereo_pan_and_channel_volume() -> Result<(), MidiAudioError> {
        let mut body = Vec::new();
        push_event(&mut body, 0, &[0xB0, 10, 0]);
        push_event(&mut body, 0, &[0x90, 69, 100]);
        push_event(&mut body, 480, &[0x80, 69, 0]);
        push_eot(&mut body, 0);
        let left_file = MidiFile::parse(&single_track_file(480, &body))?;
        let mut stereo = mono_render_options();
        stereo.channels = 2;
        let left_render = render_midi_to_pcm(&left_file, &stereo)?;
        assert_eq!(left_render.frame_count() * 2, left_render.samples.len());
        let left: Vec<f32> = left_render.samples.iter().step_by(2).copied().collect();
        let right: Vec<f32> = left_render
            .samples
            .iter()
            .skip(1)
            .step_by(2)
            .copied()
            .collect();
        assert!(rms(&left) > 0.05);
        assert!(rms(&right) < 1e-6);

        let center_file = render_single_note_file(480, 480, 69, 100)?;
        let center = render_midi_to_pcm(&center_file, &stereo)?;
        for pair in center.samples.chunks_exact(2) {
            assert_eq!(pair[0], pair[1]);
        }

        let mono = render_midi_to_pcm(&center_file, &mono_render_options())?;
        assert_eq!(mono.channels, 1);
        assert_eq!(mono.samples.len(), mono.frame_count());
        assert!(rms(&mono.samples) > 0.05);

        let mut mute_body = Vec::new();
        push_event(&mut mute_body, 0, &[0xB0, 7, 0]);
        push_event(&mut mute_body, 0, &[0x90, 69, 100]);
        push_event(&mut mute_body, 480, &[0x80, 69, 0]);
        push_eot(&mut mute_body, 0);
        let mute_file = MidiFile::parse(&single_track_file(480, &mute_body))?;
        let muted = render_midi_to_pcm(&mute_file, &stereo)?;
        assert_eq!(muted.max_peak, 0.0);
        assert!(muted.samples.iter().all(|sample| *sample == 0.0));
        Ok(())
    }

    #[test]
    fn adsr_and_waveforms_are_click_free_finite_and_dc_free() -> Result<(), MidiAudioError> {
        let file = render_single_note_file(480, 480, 69, 127)?;
        for waveform in [
            SynthWaveform::Sine,
            SynthWaveform::Triangle,
            SynthWaveform::Saw,
            SynthWaveform::Square,
        ] {
            let mut options = mono_render_options();
            options.master_gain = 0.5;
            options.synth.waveform = waveform;
            options.synth.attack_seconds = 0.02;
            options.synth.decay_seconds = 0.05;
            options.synth.sustain_level = 0.5;
            options.synth.release_seconds = 0.05;
            let render = render_midi_to_pcm(&file, &options)?;
            assert!(render.samples.iter().all(|sample| sample.is_finite()));
            assert!(render.max_peak > 0.1 && render.max_peak <= 1.0);
            assert_eq!(render.samples[0], 0.0);
            let last_abs = render.samples.last().map_or(1.0, |sample| sample.abs());
            assert!(last_abs < 0.005, "waveform={waveform:?} last={last_abs}");
            let start = (0.09 * f64::from(render.sample_rate)) as usize;
            let end = (0.45 * f64::from(render.sample_rate)) as usize;
            let mean = render.samples[start..end]
                .iter()
                .map(|sample| f64::from(*sample))
                .sum::<f64>()
                / (end - start) as f64;
            assert!(mean.abs() < 0.01, "waveform={waveform:?} mean={mean}");
            let sustain_rms = rms(&render.samples[start..end]);
            let tail_len = (0.01 * f64::from(render.sample_rate)) as usize;
            let tail = &render.samples[render.samples.len() - tail_len..];
            assert!(rms(tail) < sustain_rms * 0.6);
        }
        Ok(())
    }

    #[test]
    fn silence_empty_file_and_timeline_only() -> Result<(), MidiAudioError> {
        let mut empty_body = Vec::new();
        push_eot(&mut empty_body, 0);
        let empty_file = MidiFile::parse(&single_track_file(480, &empty_body))?;
        let options = mono_render_options();
        let empty = render_midi_to_pcm(&empty_file, &options)?;
        assert_eq!(empty.note_count, 0);
        assert_eq!(empty.frame_count(), 0);
        assert!(empty.samples.is_empty());
        assert_eq!(empty.max_peak, 0.0);
        assert_eq!(empty.duration_seconds, 0.0);

        let mut timeline_body = Vec::new();
        push_eot(&mut timeline_body, 480);
        let timeline_file = MidiFile::parse(&single_track_file(480, &timeline_body))?;
        let silence = render_midi_to_pcm(&timeline_file, &options)?;
        assert_eq!(silence.note_count, 0);
        assert_eq!(silence.frame_count(), 22_050);
        assert!(silence.samples.iter().all(|sample| *sample == 0.0));
        assert_eq!(silence.max_peak, 0.0);
        Ok(())
    }

    fn mutated_options(
        base: MidiRenderOptions,
        mutate: impl FnOnce(&mut MidiRenderOptions),
    ) -> MidiRenderOptions {
        let mut options = base;
        mutate(&mut options);
        options
    }

    #[test]
    fn invalid_render_options_return_typed_errors() -> Result<(), MidiAudioError> {
        let mut empty_body = Vec::new();
        push_eot(&mut empty_body, 0);
        let empty_file = MidiFile::parse(&single_track_file(480, &empty_body))?;
        let base = mono_render_options();
        let cases: Vec<(MidiRenderOptions, &str)> = vec![
            (
                mutated_options(base, |o| o.sample_rate = 7_999),
                "sample_rate",
            ),
            (
                mutated_options(base, |o| o.sample_rate = 96_001),
                "sample_rate",
            ),
            (mutated_options(base, |o| o.channels = 0), "channels"),
            (mutated_options(base, |o| o.channels = 3), "channels"),
            (mutated_options(base, |o| o.master_gain = f64::NAN), "gain"),
            (
                mutated_options(base, |o| o.master_gain = f64::INFINITY),
                "gain",
            ),
            (mutated_options(base, |o| o.master_gain = -0.1), "gain"),
            (mutated_options(base, |o| o.master_gain = 4.1), "gain"),
            (
                mutated_options(base, |o| o.synth.attack_seconds = f64::NAN),
                "envelope",
            ),
            (
                mutated_options(base, |o| o.synth.attack_seconds = -0.01),
                "envelope",
            ),
            (
                mutated_options(base, |o| o.synth.decay_seconds = f64::INFINITY),
                "envelope",
            ),
            (
                mutated_options(base, |o| {
                    o.synth.release_seconds = MAX_ENVELOPE_SECONDS + 0.1;
                }),
                "envelope",
            ),
            (
                mutated_options(base, |o| o.synth.sustain_level = 1.1),
                "envelope",
            ),
            (
                mutated_options(base, |o| o.synth.pitch_bend_range_semitones = f64::NAN),
                "pitch_bend_range",
            ),
            (
                mutated_options(base, |o| o.synth.pitch_bend_range_semitones = -1.0),
                "pitch_bend_range",
            ),
            (
                mutated_options(base, |o| {
                    o.synth.pitch_bend_range_semitones = MAX_PITCH_BEND_RANGE_SEMITONES + 0.1;
                }),
                "pitch_bend_range",
            ),
            (mutated_options(base, |o| o.loop_count = 0), "loop"),
            (
                mutated_options(base, |o| o.loop_count = MAX_RENDER_LOOP_COUNT + 1),
                "loop",
            ),
        ];
        for (options, expected_tag) in cases {
            let outcome = render_midi_to_pcm(&empty_file, &options);
            let Err(error) = outcome else {
                return Err(MidiAudioError::InvalidLimit);
            };
            assert_eq!(audio_error_tag(&error), expected_tag);
        }
        Ok(())
    }

    #[test]
    fn invalid_offset_and_limit_options_return_typed_errors() -> Result<(), MidiAudioError> {
        let mut empty_body = Vec::new();
        push_eot(&mut empty_body, 0);
        let empty_file = MidiFile::parse(&single_track_file(480, &empty_body))?;
        let base = mono_render_options();
        let cases: Vec<(MidiRenderOptions, &str)> = vec![
            (
                mutated_options(base, |o| o.start_offset_seconds = f64::NAN),
                "offset",
            ),
            (
                mutated_options(base, |o| o.start_offset_seconds = -0.1),
                "offset",
            ),
            (
                mutated_options(base, |o| o.start_offset_seconds = f64::INFINITY),
                "offset",
            ),
            (
                mutated_options(base, |o| o.max_duration_seconds = 0.0),
                "limit_option",
            ),
            (
                mutated_options(base, |o| o.max_duration_seconds = f64::NAN),
                "limit_option",
            ),
            (
                mutated_options(base, |o| {
                    o.max_duration_seconds = MAX_RENDER_DURATION_SECONDS + 1.0;
                }),
                "limit_option",
            ),
            (mutated_options(base, |o| o.max_samples = 0), "limit_option"),
            (
                mutated_options(base, |o| o.max_samples = MAX_RENDER_SAMPLES + 1),
                "limit_option",
            ),
        ];
        for (options, expected_tag) in cases {
            let outcome = render_midi_to_pcm(&empty_file, &options);
            let Err(error) = outcome else {
                return Err(MidiAudioError::InvalidLimit);
            };
            assert_eq!(audio_error_tag(&error), expected_tag);
        }
        Ok(())
    }

    #[test]
    fn render_limits_and_midi_error_propagation() -> Result<(), MidiAudioError> {
        let long_file = render_single_note_file(480, 9_600, 69, 100)?;
        let mut options = mono_render_options();
        options.max_duration_seconds = 1.0;
        let Err(duration_error) = render_midi_to_pcm(&long_file, &options) else {
            return Err(MidiAudioError::LimitExceeded);
        };
        assert_eq!(audio_error_tag(&duration_error), "limit");

        let short_file = render_single_note_file(480, 480, 69, 100)?;
        let mut options = mono_render_options();
        options.max_samples = 100;
        let Err(samples_error) = render_midi_to_pcm(&short_file, &options) else {
            return Err(MidiAudioError::LimitExceeded);
        };
        assert_eq!(audio_error_tag(&samples_error), "limit");

        let mut crowded_body = Vec::new();
        for _ in 0..=MAX_SYNTH_VOICES {
            push_event(&mut crowded_body, 0, &[0x90, 60, 100]);
        }
        for index in 0..=MAX_SYNTH_VOICES {
            let delta = if index == 0 { 480 } else { 0 };
            push_event(&mut crowded_body, delta, &[0x80, 60, 0]);
        }
        push_eot(&mut crowded_body, 0);
        let crowded_file = MidiFile::parse(&single_track_file(480, &crowded_body))?;
        let Err(voices_error) = render_midi_to_pcm(&crowded_file, &mono_render_options()) else {
            return Err(MidiAudioError::LimitExceeded);
        };
        assert_eq!(audio_error_tag(&voices_error), "limit");

        let broken = MidiFile {
            format: MidiFormat::Format0,
            division: 0,
            tracks: Vec::new(),
        };
        let Err(midi_error) = render_midi_to_pcm(&broken, &mono_render_options()) else {
            return Err(MidiAudioError::InvalidLimit);
        };
        assert!(matches!(
            midi_error,
            MidiAudioError::Midi(MidiError::InvalidData)
        ));
        Ok(())
    }

    #[test]
    fn render_is_deterministic_and_round_trips_through_wav() -> Result<(), MidiAudioError> {
        let mut body = Vec::new();
        push_event(&mut body, 0, &[0xB0, 10, 32]);
        push_event(&mut body, 0, &[0x90, 69, 110]);
        push_event(&mut body, 0, &[0x91, 73, 90]);
        push_event(&mut body, 480, &[0x80, 69, 0]);
        push_event(&mut body, 0, &[0x81, 73, 0]);
        push_eot(&mut body, 0);
        let file = MidiFile::parse(&single_track_file(480, &body))?;
        let mut options = mono_render_options();
        options.channels = 2;
        let first = render_midi_to_pcm(&file, &options)?;
        let second = render_midi_to_pcm(&file, &options)?;
        assert_eq!(first, second);
        assert_eq!(first.samples.len(), second.samples.len());
        for (left, right) in first.samples.iter().zip(second.samples.iter()) {
            assert_eq!(left.to_bits(), right.to_bits());
        }

        let bytes = first.to_wav_bytes()?;
        assert!(bytes.len() > 44);
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        let decoded = AudioAsset::decode_wav(&bytes)?;
        assert_eq!(decoded.buffer().spec().sample_rate, first.sample_rate);
        assert_eq!(decoded.buffer().spec().channels, first.channels);
        assert_eq!(decoded.buffer().frames(), first.frame_count());
        assert_eq!(decoded.buffer().samples(), first.samples.as_slice());
        decoded.validate_samples()?;

        let path =
            std::env::temp_dir().join(format!("threetone_midi_t320b_{}.wav", std::process::id()));
        first.write_wav(&path)?;
        let loaded = AudioAsset::load_wav(&path);
        let _ = std::fs::remove_file(&path);
        let loaded = loaded?;
        assert_eq!(loaded.buffer().samples(), first.samples.as_slice());
        Ok(())
    }

    // -----------------------------------------------------------------------
    // DAW project core tests (T-320h)
    // -----------------------------------------------------------------------

    fn daw_note_events(key: u8, velocity: u8, note_ticks: u32) -> Vec<MidiEvent> {
        vec![
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Channel(MidiMessage::NoteOn {
                    channel: 0,
                    key,
                    velocity,
                }),
            },
            MidiEvent {
                delta_ticks: note_ticks,
                kind: MidiEventKind::Channel(MidiMessage::NoteOff {
                    channel: 0,
                    key,
                    velocity: 0,
                }),
            },
        ]
    }

    fn daw_clip(
        start_tick: u64,
        repeat: u32,
        length_ticks: u64,
        offset_ticks: u64,
        key: u8,
        velocity: u8,
        note_ticks: u32,
    ) -> DawClip {
        DawClip {
            name: None,
            start_tick,
            repeat,
            length_ticks,
            offset_ticks,
            events: daw_note_events(key, velocity, note_ticks),
        }
    }

    fn daw_track(name: &str, channel: u8, clips: Vec<DawClip>) -> DawTrack {
        DawTrack {
            name: name.to_owned(),
            channel,
            gain: 1.0,
            pan: 0.0,
            muted: false,
            solo: false,
            clips,
        }
    }

    fn daw_simple_project(key: u8, velocity: u8) -> DawProject {
        DawProject {
            name: "Demo".to_owned(),
            division: 480,
            initial_bpm: 120.0,
            tempo_changes: Vec::new(),
            tracks: vec![daw_track(
                "Lead",
                0,
                vec![daw_clip(0, 1, 480, 0, key, velocity, 480)],
            )],
            master_gain: 1.0,
        }
    }

    #[allow(clippy::too_many_lines)] // Large deterministic test scenario preserves ordered setup/rejection checks.
    fn daw_full_project() -> DawProject {
        let mut events = vec![
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Channel(MidiMessage::NoteOn {
                    channel: 1,
                    key: 60,
                    velocity: 100,
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Channel(MidiMessage::PolyPressure {
                    channel: 1,
                    key: 60,
                    pressure: 42,
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Channel(MidiMessage::ControlChange {
                    channel: 1,
                    controller: 7,
                    value: 100,
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Channel(MidiMessage::ProgramChange {
                    channel: 1,
                    program: 12,
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Channel(MidiMessage::ChannelPressure {
                    channel: 1,
                    pressure: 33,
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Channel(MidiMessage::PitchBend {
                    channel: 1,
                    value: PITCH_BEND_CENTER + 100,
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Meta(MidiMeta::TimeSignature {
                    numerator: 4,
                    denominator_pow2: 2,
                    clocks_per_click: 24,
                    thirty_seconds_per_quarter: 8,
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Meta(MidiMeta::KeySignature {
                    sharps_flats: -2,
                    minor: true,
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Meta(MidiMeta::TrackName("Clip name meta".to_owned())),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Meta(MidiMeta::Text {
                    kind: MetaTextKind::Marker,
                    text: "Кириллица".to_owned(),
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Meta(MidiMeta::Unknown {
                    meta_type: 0x7E,
                    data: vec![1, 2, 3, 4],
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::SysEx {
                    data: vec![0x7D, 0x01, 0x02],
                },
            },
            MidiEvent {
                delta_ticks: 480,
                kind: MidiEventKind::Channel(MidiMessage::NoteOff {
                    channel: 1,
                    key: 60,
                    velocity: 0,
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Meta(MidiMeta::EndOfTrack),
            },
        ];
        // Keep a second event kind reachable through a second clip.
        events.push(MidiEvent {
            delta_ticks: 0,
            kind: MidiEventKind::Channel(MidiMessage::NoteOff {
                channel: 1,
                key: 61,
                velocity: 3,
            }),
        });
        let mut clip_a = DawClip {
            name: Some("Main Clip".to_owned()),
            start_tick: 0,
            repeat: 2,
            length_ticks: 480,
            offset_ticks: 0,
            events: events[..13].to_vec(),
        };
        clip_a.events.push(events[14].clone());
        let clip_b = DawClip {
            name: Some("Offset Clip".to_owned()),
            start_tick: 240,
            repeat: 2,
            length_ticks: 480,
            offset_ticks: 120,
            events: vec![
                MidiEvent {
                    delta_ticks: 0,
                    kind: MidiEventKind::Channel(MidiMessage::NoteOn {
                        channel: 2,
                        key: 70,
                        velocity: 10,
                    }),
                },
                MidiEvent {
                    delta_ticks: 120,
                    kind: MidiEventKind::Channel(MidiMessage::NoteOn {
                        channel: 2,
                        key: 72,
                        velocity: 90,
                    }),
                },
                MidiEvent {
                    delta_ticks: 240,
                    kind: MidiEventKind::Channel(MidiMessage::NoteOff {
                        channel: 2,
                        key: 72,
                        velocity: 0,
                    }),
                },
                MidiEvent {
                    delta_ticks: 120,
                    kind: MidiEventKind::Meta(MidiMeta::EndOfTrack),
                },
            ],
        };
        let mut piano = daw_track("Piano", 1, vec![clip_a, clip_b]);
        piano.gain = 0.75;
        piano.pan = -0.5;
        let mut drums = daw_track(
            "Drums",
            9,
            vec![DawClip {
                name: None,
                start_tick: 0,
                repeat: 1,
                length_ticks: 960,
                offset_ticks: 0,
                events: daw_note_events(36, 120, 240),
            }],
        );
        drums.gain = 1.5;
        drums.pan = 0.25;
        drums.muted = true;
        let mut synth = daw_track("Synth", 2, vec![daw_clip(0, 1, 960, 0, 69, 80, 480)]);
        synth.solo = true;
        DawProject {
            name: "Full Project".to_owned(),
            division: 480,
            initial_bpm: 123.5,
            tempo_changes: vec![
                DawTempoChange {
                    tick: 480,
                    bpm: 140.25,
                },
                DawTempoChange {
                    tick: 1440,
                    bpm: 90.0,
                },
            ],
            tracks: vec![piano, drums, synth],
            master_gain: 0.8,
        }
    }

    fn absolute_events(track: &MidiTrack) -> Vec<(u64, MidiEventKind)> {
        let mut result = Vec::new();
        let mut tick = 0_u64;
        for event in &track.events {
            tick += u64::from(event.delta_ticks);
            result.push((tick, event.kind.clone()));
        }
        result
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Large deterministic test scenario preserves ordered setup/rejection checks.
    fn daw_validation_rejects_invalid_projects() {
        let base = daw_simple_project(69, 100);
        assert!(base.validate().is_ok());

        let mut bad = base.clone();
        bad.name = "   ".to_owned();
        assert!(matches!(bad.validate(), Err(DawError::InvalidName { .. })));
        bad = base.clone();
        bad.name = "x".repeat(MAX_DAW_NAME_BYTES + 1);
        assert!(matches!(bad.validate(), Err(DawError::InvalidName { .. })));
        bad = base.clone();
        bad.name = "bad\nname".to_owned();
        assert!(matches!(bad.validate(), Err(DawError::InvalidName { .. })));

        for division in [0_u16, 0x8000] {
            let mut project = base.clone();
            project.division = division;
            assert!(matches!(
                project.validate(),
                Err(DawError::InvalidDivision(_))
            ));
        }
        for bpm in [0.0, -10.0, f64::NAN, f64::INFINITY] {
            let mut project = base.clone();
            project.initial_bpm = bpm;
            assert!(matches!(project.validate(), Err(DawError::InvalidBpm(_))));
        }
        for gain in [-0.1, 4.1, f64::NAN, f64::INFINITY] {
            let mut project = base.clone();
            project.master_gain = gain;
            assert!(matches!(project.validate(), Err(DawError::InvalidGain(_))));
            project = base.clone();
            project.tracks[0].gain = gain;
            assert!(matches!(project.validate(), Err(DawError::InvalidGain(_))));
        }
        for pan in [-1.01, 1.01, f64::NAN, f64::INFINITY] {
            let mut project = base.clone();
            project.tracks[0].pan = pan;
            assert!(matches!(project.validate(), Err(DawError::InvalidPan(_))));
        }
        let mut project = base.clone();
        project.tracks[0].channel = 16;
        assert!(matches!(
            project.validate(),
            Err(DawError::InvalidChannel(16))
        ));
        project = base.clone();
        project.tracks.clear();
        assert!(matches!(project.validate(), Err(DawError::EmptyProject)));

        project = base.clone();
        for index in 1..=MAX_DAW_TRACKS {
            project.tracks.push(daw_track(
                &format!("Track {index}"),
                (index % 16) as u8,
                Vec::new(),
            ));
        }
        assert!(matches!(
            project.validate(),
            Err(DawError::LimitExceeded { .. })
        ));

        project = base.clone();
        project.tracks.push(daw_track("Lead", 1, Vec::new()));
        assert!(matches!(
            project.validate(),
            Err(DawError::DuplicateTrackName(_))
        ));

        project = base.clone();
        let mut duplicate_clip = project.tracks[0].clips[0].clone();
        duplicate_clip.name = Some("Duplicate".to_owned());
        project.tracks[0].clips.push(duplicate_clip);
        project.tracks[0].clips[0].name = Some("Duplicate".to_owned());
        assert!(matches!(
            project.validate(),
            Err(DawError::DuplicateClipName { .. })
        ));

        project = base.clone();
        project.tracks[0].clips[0].repeat = 0;
        assert!(matches!(
            project.validate(),
            Err(DawError::InvalidClip { .. })
        ));
        project = base.clone();
        project.tracks[0].clips[0].repeat = MAX_DAW_CLIP_REPEAT + 1;
        assert!(matches!(
            project.validate(),
            Err(DawError::InvalidClip { .. })
        ));
        project = base.clone();
        project.tracks[0].clips[0].length_ticks = 0;
        assert!(matches!(
            project.validate(),
            Err(DawError::InvalidClip { .. })
        ));
        project = base.clone();
        project.tracks[0].clips[0].offset_ticks = 480;
        assert!(matches!(
            project.validate(),
            Err(DawError::InvalidClip { .. })
        ));
        project = base.clone();
        project.tracks[0].clips[0].start_tick = MAX_DAW_TICK;
        project.tracks[0].clips[0].length_ticks = 480;
        project.tracks[0].clips[0].repeat = 2;
        project.tracks[0].clips[0].offset_ticks = 0;
        assert!(matches!(project.validate(), Err(DawError::TickOverflow)));

        project = base.clone();
        project.tempo_changes = vec![DawTempoChange {
            tick: 0,
            bpm: 120.0,
        }];
        assert!(matches!(
            project.validate(),
            Err(DawError::InvalidTempoChange { .. })
        ));
        project = base.clone();
        project.tempo_changes = vec![
            DawTempoChange {
                tick: 200,
                bpm: 120.0,
            },
            DawTempoChange {
                tick: 200,
                bpm: 130.0,
            },
        ];
        assert!(matches!(
            project.validate(),
            Err(DawError::InvalidTempoChange { .. })
        ));
        project = base.clone();
        project.tempo_changes = vec![DawTempoChange {
            tick: 100,
            bpm: f64::NAN,
        }];
        assert!(matches!(project.validate(), Err(DawError::InvalidBpm(_))));
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Large deterministic test scenario preserves ordered setup/rejection checks.
    fn daw_validation_rejects_invalid_clip_events_and_limits() {
        let base = daw_simple_project(69, 100);
        let bad_events = [
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Channel(MidiMessage::NoteOn {
                    channel: 0,
                    key: 60,
                    velocity: 0,
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Channel(MidiMessage::NoteOn {
                    channel: 0,
                    key: 60,
                    velocity: 128,
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Channel(MidiMessage::NoteOff {
                    channel: 16,
                    key: 60,
                    velocity: 0,
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Channel(MidiMessage::NoteOff {
                    channel: 0,
                    key: 128,
                    velocity: 0,
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Channel(MidiMessage::ControlChange {
                    channel: 0,
                    controller: 7,
                    value: 128,
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Channel(MidiMessage::PitchBend {
                    channel: 0,
                    value: PITCH_BEND_MAX + 1,
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Meta(MidiMeta::Tempo {
                    microseconds_per_quarter: 500_000,
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Meta(MidiMeta::Unknown {
                    meta_type: 0x51,
                    data: Vec::new(),
                }),
            },
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Meta(MidiMeta::TimeSignature {
                    numerator: 0,
                    denominator_pow2: 2,
                    clocks_per_click: 24,
                    thirty_seconds_per_quarter: 8,
                }),
            },
        ];
        for event in bad_events {
            let mut project = base.clone();
            project.tracks[0].clips[0].events = vec![event];
            match project.validate() {
                Err(DawError::InvalidEvent { .. }) => {}
                other => panic!("expected InvalidEvent, got {other:?}"),
            }
        }

        let mut project = base.clone();
        project.tracks[0].clips[0].start_tick = 400;
        project.tracks[0].clips[0].length_ticks = 480;
        project.tracks[0].clips[0].events = vec![MidiEvent {
            delta_ticks: 481,
            kind: MidiEventKind::Channel(MidiMessage::NoteOn {
                channel: 0,
                key: 60,
                velocity: 100,
            }),
        }];
        assert!(matches!(
            project.validate(),
            Err(DawError::InvalidClip { .. })
        ));

        // Repeat expansion exceeding the per-track SMF event limit.
        let mut project = base.clone();
        let mut events = Vec::new();
        for _ in 0..4100 {
            events.push(MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Channel(MidiMessage::NoteOn {
                    channel: 0,
                    key: 60,
                    velocity: 100,
                }),
            });
        }
        project.tracks[0].clips[0] = DawClip {
            name: None,
            start_tick: 0,
            repeat: MAX_DAW_CLIP_REPEAT,
            length_ticks: 480,
            offset_ticks: 0,
            events,
        };
        project.tracks[0].clips[0].events.truncate(4100);
        assert!(matches!(
            project.validate(),
            Err(DawError::LimitExceeded { .. })
        ));
    }

    #[test]
    fn daw_ogon_round_trip_is_canonical_and_complete() -> Result<(), Box<dyn std::error::Error>> {
        let project = daw_full_project();
        project.validate()?;
        let text = project.to_ogon_string()?;
        let text_again = project.to_ogon_string()?;
        assert_eq!(text, text_again);
        assert!(text.contains("#!ogon version 1.0"));
        assert!(text.contains("#!format \"3tone.audio.daw_project\""));
        assert!(text.contains("#!schema \"1\""));
        assert!(text.contains("@DawProject project"));
        let parsed = DawProject::from_ogon_string(&text)?;
        assert_eq!(parsed, project);
        let parsed_text = parsed.to_ogon_string()?;
        assert_eq!(parsed_text, text);
        let document = project.to_ogon_document()?;
        let from_document = DawProject::from_ogon_document(&document)?;
        assert_eq!(from_document, project);
        Ok(())
    }

    #[test]
    fn daw_ogon_round_trip_minimal_and_empty_clip() -> Result<(), Box<dyn std::error::Error>> {
        let mut project = daw_simple_project(60, 1);
        project.tracks[0].clips[0] = DawClip {
            name: Some("Empty".to_owned()),
            start_tick: 0,
            repeat: 1,
            length_ticks: 480,
            offset_ticks: 0,
            events: Vec::new(),
        };
        let text = project.to_ogon_string()?;
        let parsed = DawProject::from_ogon_string(&text)?;
        assert_eq!(parsed, project);
        if let Some(clip) = parsed.tracks[0].clips.first() {
            assert!(clip.events.is_empty());
        }
        Ok(())
    }

    #[test]
    fn daw_ogon_rejects_json_oversize_and_malformed() {
        let project = daw_simple_project(60, 100);
        assert!(matches!(
            DawProject::from_ogon_string("{\"name\":\"x\"}"),
            Err(DawError::JsonNotAllowed)
        ));
        assert!(matches!(
            DawProject::from_ogon_string("[1, 2, 3]"),
            Err(DawError::JsonNotAllowed)
        ));
        assert!(matches!(
            DawProject::from_ogon_string("   "),
            Err(DawError::Serialization(_))
        ));
        let huge = " ".repeat(MAX_DAW_OGON_BYTES + 1);
        assert!(matches!(
            DawProject::from_ogon_string(&huge),
            Err(DawError::OgonTooLarge { .. })
        ));
        assert!(matches!(
            DawProject::from_ogon_string("@DawProject project ("),
            Err(DawError::Ogon(_))
        ));

        let text = match project.to_ogon_string() {
            Ok(value) => value,
            Err(error) => panic!("serialize: {error}"),
        };
        let bad_format = text.replace("3tone.audio.daw_project", "3tone.audio.other_project");
        assert!(matches!(
            DawProject::from_ogon_string(&bad_format),
            Err(DawError::Serialization(_))
        ));
        let bad_schema = text.replace("#!schema \"1\"", "#!schema \"2\"");
        assert!(matches!(
            DawProject::from_ogon_string(&bad_schema),
            Err(DawError::UnsupportedSchema(_))
        ));
        let missing_schema = text.replace("#!schema \"1\"\n", "");
        assert!(matches!(
            DawProject::from_ogon_string(&missing_schema),
            Err(DawError::Serialization(_))
        ));
        let with_author = text.replace("#!schema \"1\"", "#!schema \"1\"\n#!author \"someone\"");
        assert!(matches!(
            DawProject::from_ogon_string(&with_author),
            Err(DawError::Serialization(_))
        ));
        let with_unknown_meta = text.replace("#!schema \"1\"", "#!schema \"1\"\n#!extra \"x\"");
        assert!(matches!(
            DawProject::from_ogon_string(&with_unknown_meta),
            Err(DawError::Serialization(_))
        ));

        let duplicate = "#!ogon version 1.0\n#!format \"3tone.audio.daw_project\"\n#!schema \"1\"\n@DawProject project (name=\"a\", name=\"b\")\n";
        assert!(DawProject::from_ogon_string(duplicate).is_err());
        let json_inside = text.replacen(
            "@DawProject project",
            "@DawProject project (name={\"x\":1}",
            1,
        );
        assert!(DawProject::from_ogon_string(&json_inside).is_err());
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Large deterministic test scenario preserves ordered setup/rejection checks.
    fn daw_ogon_document_validation_rejects_bad_shapes() {
        let project = daw_simple_project(60, 100);
        let document = match project.to_ogon_document() {
            Ok(value) => value,
            Err(error) => panic!("document: {error}"),
        };

        let mut unknown = document.clone();
        if let Some(node) = unknown.graph.nodes.first_mut() {
            node.attributes
                .insert("extra".to_owned(), OgonValue::Int(1));
        }
        assert!(matches!(
            DawProject::from_ogon_document(&unknown),
            Err(DawError::Serialization(_))
        ));

        let mut missing = document.clone();
        if let Some(node) = missing.graph.nodes.first_mut() {
            node.attributes.remove("division");
        }
        assert!(matches!(
            DawProject::from_ogon_document(&missing),
            Err(DawError::Serialization(_))
        ));

        let mut wrong_type = document.clone();
        if let Some(node) = wrong_type.graph.nodes.first_mut() {
            node.attributes
                .insert("division".to_owned(), OgonValue::String("480".to_owned()));
        }
        assert!(matches!(
            DawProject::from_ogon_document(&wrong_type),
            Err(DawError::Serialization(_))
        ));

        let mut nan_bpm = document.clone();
        if let Some(node) = nan_bpm.graph.nodes.first_mut() {
            node.attributes
                .insert("initial_bpm".to_owned(), OgonValue::Float(f64::NAN));
        }
        assert!(matches!(
            DawProject::from_ogon_document(&nan_bpm),
            Err(DawError::Serialization(_))
        ));

        let mut overflow_division = document.clone();
        if let Some(node) = overflow_division.graph.nodes.first_mut() {
            node.attributes
                .insert("division".to_owned(), OgonValue::Int(70_000));
        }
        assert!(matches!(
            DawProject::from_ogon_document(&overflow_division),
            Err(DawError::Serialization(_))
        ));

        let mut extra_node = document.clone();
        let added = extra_node.graph.add_node(OgonNode::new("Other", "other"));
        assert!(added.is_ok());
        assert!(matches!(
            DawProject::from_ogon_document(&extra_node),
            Err(DawError::Serialization(_))
        ));

        let mut empty_tracks = document.clone();
        if let Some(node) = empty_tracks.graph.nodes.first_mut() {
            node.attributes
                .insert("tracks".to_owned(), OgonValue::Array(Vec::new()));
        }
        assert!(matches!(
            DawProject::from_ogon_document(&empty_tracks),
            Err(DawError::EmptyProject)
        ));

        let mut too_many_tracks = document.clone();
        if let Some(node) = too_many_tracks.graph.nodes.first_mut() {
            let tracks = (0..=MAX_DAW_TRACKS)
                .map(|index| {
                    let mut track = BTreeMap::new();
                    track.insert("name".to_owned(), OgonValue::String(format!("T{index}")));
                    track.insert("channel".to_owned(), OgonValue::Int(0));
                    track.insert("gain".to_owned(), OgonValue::Float(1.0));
                    track.insert("pan".to_owned(), OgonValue::Float(0.0));
                    track.insert("muted".to_owned(), OgonValue::Bool(false));
                    track.insert("solo".to_owned(), OgonValue::Bool(false));
                    track.insert("clips".to_owned(), OgonValue::Array(Vec::new()));
                    OgonValue::Object(track)
                })
                .collect();
            node.attributes
                .insert("tracks".to_owned(), OgonValue::Array(tracks));
        }
        assert!(matches!(
            DawProject::from_ogon_document(&too_many_tracks),
            Err(DawError::LimitExceeded { .. })
        ));

        let mut tempo_in_clip = document;
        if let Some(node) = tempo_in_clip.graph.nodes.first_mut() {
            if let Some(OgonValue::Array(tracks)) = node.attributes.get_mut("tracks") {
                if let Some(OgonValue::Object(track)) = tracks.first_mut() {
                    if let Some(OgonValue::Array(clips)) = track.get_mut("clips") {
                        if let Some(OgonValue::Object(clip)) = clips.first_mut() {
                            if let Some(OgonValue::Array(events)) = clip.get_mut("events") {
                                let mut event = BTreeMap::new();
                                event.insert("delta".to_owned(), OgonValue::Int(0));
                                event.insert(
                                    "kind".to_owned(),
                                    OgonValue::String("tempo".to_owned()),
                                );
                                event.insert(
                                    "microseconds_per_quarter".to_owned(),
                                    OgonValue::Int(500_000),
                                );
                                events.push(OgonValue::Object(event));
                            }
                        }
                    }
                }
            }
        }
        assert!(matches!(
            DawProject::from_ogon_document(&tempo_in_clip),
            Err(DawError::InvalidEvent { .. })
        ));
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Large deterministic test scenario preserves ordered setup/rejection checks.
    fn daw_to_midi_file_flattens_repeat_offset_and_order() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut project = DawProject {
            name: "Arrangement".to_owned(),
            division: 480,
            initial_bpm: 120.0,
            tempo_changes: vec![DawTempoChange {
                tick: 480,
                bpm: 60.0,
            }],
            tracks: vec![daw_track(
                "Lead",
                2,
                vec![
                    DawClip {
                        name: Some("Repeated".to_owned()),
                        start_tick: 120,
                        repeat: 2,
                        length_ticks: 240,
                        offset_ticks: 60,
                        events: vec![
                            MidiEvent {
                                delta_ticks: 0,
                                kind: MidiEventKind::Channel(MidiMessage::NoteOn {
                                    channel: 2,
                                    key: 50,
                                    velocity: 40,
                                }),
                            },
                            MidiEvent {
                                delta_ticks: 60,
                                kind: MidiEventKind::Channel(MidiMessage::NoteOn {
                                    channel: 2,
                                    key: 62,
                                    velocity: 90,
                                }),
                            },
                            MidiEvent {
                                delta_ticks: 120,
                                kind: MidiEventKind::Channel(MidiMessage::NoteOff {
                                    channel: 2,
                                    key: 62,
                                    velocity: 0,
                                }),
                            },
                        ],
                    },
                    DawClip {
                        name: None,
                        start_tick: 0,
                        repeat: 1,
                        length_ticks: 120,
                        offset_ticks: 0,
                        events: vec![
                            MidiEvent {
                                delta_ticks: 0,
                                kind: MidiEventKind::Channel(MidiMessage::NoteOn {
                                    channel: 2,
                                    key: 64,
                                    velocity: 80,
                                }),
                            },
                            MidiEvent {
                                delta_ticks: 120,
                                kind: MidiEventKind::Channel(MidiMessage::NoteOff {
                                    channel: 2,
                                    key: 64,
                                    velocity: 0,
                                }),
                            },
                        ],
                    },
                ],
            )],
            master_gain: 1.0,
        };
        project.tracks[0].gain = 0.5;
        project.tracks[0].pan = -1.0;
        project.validate()?;
        let file = project.to_midi_file()?;
        assert_eq!(file.format, MidiFormat::Format1);
        assert_eq!(file.division, 480);
        assert_eq!(file.tracks.len(), 2);
        assert_eq!(file.tracks[0].name.as_deref(), Some("Tempo Map"));
        let tempo_abs = absolute_events(&file.tracks[0]);
        assert_eq!(tempo_abs.len(), 4);
        assert_eq!(tempo_abs.last().map(|(tick, _)| *tick), Some(600));
        assert!(matches!(
            tempo_abs[1].1,
            MidiEventKind::Meta(MidiMeta::Tempo {
                microseconds_per_quarter: 500_000
            })
        ));
        assert!(matches!(
            tempo_abs[2].1,
            MidiEventKind::Meta(MidiMeta::Tempo {
                microseconds_per_quarter: 1_000_000
            })
        ));

        assert_eq!(file.tracks[1].name.as_deref(), Some("Lead"));
        let events = absolute_events(&file.tracks[1]);
        assert_eq!(events.last().map(|(tick, _)| *tick), Some(600));
        let cc7 = events.iter().find_map(|(_, kind)| match kind {
            MidiEventKind::Channel(MidiMessage::ControlChange {
                channel: 2,
                controller: 7,
                value,
            }) => Some(*value),
            _ => None,
        });
        let cc10 = events.iter().find_map(|(_, kind)| match kind {
            MidiEventKind::Channel(MidiMessage::ControlChange {
                channel: 2,
                controller: 10,
                value,
            }) => Some(*value),
            _ => None,
        });
        assert_eq!(cc7, Some(64));
        assert_eq!(cc10, Some(0));

        // Event order at tick 120: clip 0 (Repeated) pass 0 NoteOn before
        // clip 1 NoteOff, because clips are flattened in track clip order.
        let at_120: Vec<MidiMessage> = events
            .iter()
            .filter(|(tick, _)| *tick == 120)
            .filter_map(|(_, kind)| match kind {
                MidiEventKind::Channel(message) => Some(*message),
                _ => None,
            })
            .collect();
        assert_eq!(
            at_120,
            vec![
                MidiMessage::NoteOn {
                    channel: 2,
                    key: 62,
                    velocity: 90
                },
                MidiMessage::NoteOff {
                    channel: 2,
                    key: 64,
                    velocity: 0
                }
            ]
        );
        // Offset skipped the absolute-0 key-50 event; pass 1 repeats at +240.
        let notes: Vec<(u64, u8, u8)> = events
            .iter()
            .filter_map(|(tick, kind)| match kind {
                MidiEventKind::Channel(MidiMessage::NoteOn { key, velocity, .. }) => {
                    Some((*tick, *key, *velocity))
                }
                _ => None,
            })
            .collect();
        assert_eq!(notes, vec![(0, 64, 80), (120, 62, 90), (360, 62, 90)]);

        let bytes_first = file.to_smf_bytes()?;
        let bytes_second = project.to_midi_file()?.to_smf_bytes()?;
        assert_eq!(bytes_first, bytes_second);
        let parsed = MidiFile::parse(&bytes_first)?;
        assert_eq!(parsed, file);
        assert_eq!(parsed.to_smf_bytes()?, bytes_first);
        Ok(())
    }

    #[test]
    fn daw_to_midi_file_applies_mute_solo_and_gain_clamp() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut project = daw_simple_project(69, 100);
        let mut second = daw_track("Second", 1, vec![daw_clip(0, 1, 480, 0, 72, 90, 480)]);
        second.gain = 3.0;
        second.pan = 1.0;
        let third = daw_track("Third", 2, vec![daw_clip(0, 1, 480, 0, 76, 80, 480)]);
        project.tracks.push(second);
        project.tracks.push(third);
        let file = project.to_midi_file()?;
        assert_eq!(file.tracks.len(), 4);
        let second_events = absolute_events(&file.tracks[2]);
        assert!(second_events.iter().any(|(_, kind)| matches!(
            kind,
            MidiEventKind::Channel(MidiMessage::ControlChange {
                controller: 7,
                value: 127,
                ..
            })
        )));
        assert!(second_events.iter().any(|(_, kind)| matches!(
            kind,
            MidiEventKind::Channel(MidiMessage::ControlChange {
                controller: 10,
                value: 127,
                ..
            })
        )));

        project.tracks[1].muted = true;
        let muted = project.to_midi_file()?;
        assert_eq!(muted.tracks.len(), 3);
        assert_eq!(muted.tracks[1].name.as_deref(), Some("Lead"));
        assert_eq!(muted.tracks[2].name.as_deref(), Some("Third"));

        project.tracks[1].muted = false;
        project.tracks[2].solo = true;
        let solo = project.to_midi_file()?;
        assert_eq!(solo.tracks.len(), 2);
        assert_eq!(solo.tracks[1].name.as_deref(), Some("Third"));

        project.tracks[2].muted = true;
        project.tracks[0].muted = true;
        project.tracks[1].muted = true;
        let all_muted = project.to_midi_file()?;
        assert_eq!(all_muted.tracks.len(), 1);
        assert_eq!(all_muted.tracks[0].name.as_deref(), Some("Tempo Map"));
        assert!(all_muted.to_smf_bytes()?.len() > 14);
        Ok(())
    }

    #[test]
    fn daw_smf_writer_rejects_invalid_models() {
        let file = match daw_simple_project(69, 100).to_midi_file() {
            Ok(value) => value,
            Err(error) => panic!("midi: {error}"),
        };
        assert!(file.to_smf_bytes().is_ok());

        let mut bad = file.clone();
        bad.format = MidiFormat::Format0;
        assert_eq!(bad.to_smf_bytes(), Err(MidiError::InvalidHeader));

        bad = file.clone();
        bad.division = 0;
        assert_eq!(bad.to_smf_bytes(), Err(MidiError::InvalidData));
        bad = file.clone();
        bad.division = 0x8000;
        assert_eq!(bad.to_smf_bytes(), Err(MidiError::UnsupportedDivision));

        bad = file.clone();
        if let Some(track) = bad.tracks.first_mut() {
            track.events.pop();
        }
        assert_eq!(bad.to_smf_bytes(), Err(MidiError::InvalidChunk));

        bad = file.clone();
        if let Some(track) = bad.tracks.get_mut(1) {
            track.events.insert(
                0,
                MidiEvent {
                    delta_ticks: 0,
                    kind: MidiEventKind::Channel(MidiMessage::NoteOn {
                        channel: 0,
                        key: 60,
                        velocity: 0,
                    }),
                },
            );
        }
        assert_eq!(bad.to_smf_bytes(), Err(MidiError::InvalidData));

        bad = file.clone();
        if let Some(track) = bad.tracks.get_mut(1) {
            track.events.insert(
                0,
                MidiEvent {
                    delta_ticks: 0,
                    kind: MidiEventKind::Meta(MidiMeta::Unknown {
                        meta_type: 0x51,
                        data: vec![0, 0, 1],
                    }),
                },
            );
        }
        assert_eq!(bad.to_smf_bytes(), Err(MidiError::InvalidMeta));

        bad = file.clone();
        if let Some(track) = bad.tracks.get_mut(1) {
            track.events[0].delta_ticks = MAX_DAW_TICK as u32 + 1;
        }
        assert_eq!(bad.to_smf_bytes(), Err(MidiError::LimitExceeded));
    }

    #[test]
    fn daw_render_produces_finite_tone_and_is_deterministic(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let project = daw_simple_project(69, 100);
        let options = mono_render_options();
        let render = project.render_to_pcm(&options)?;
        assert_eq!(render.sample_rate, 44_100);
        assert_eq!(render.channels, 1);
        assert_eq!(render.note_count, 1);
        assert!(render.duration_seconds > 0.5);
        assert!(render.max_peak > 0.01 && render.max_peak <= 1.0);
        assert!(render.samples.iter().all(|sample| sample.is_finite()));
        let energy = rms(&render.samples);
        assert!(energy > 0.01);
        let frequency = estimate_frequency(&render.samples, 44_100, 0.05, 0.4);
        assert!((frequency - 440.0).abs() < 15.0, "frequency={frequency}");

        let again = project.render_to_pcm(&options)?;
        assert_eq!(render.samples.len(), again.samples.len());
        for (left, right) in render.samples.iter().zip(again.samples.iter()) {
            assert_eq!(left.to_bits(), right.to_bits());
        }
        Ok(())
    }

    #[test]
    fn daw_render_gain_mute_and_solo_semantics() -> Result<(), Box<dyn std::error::Error>> {
        let options = mono_render_options();
        let mut quiet = daw_simple_project(69, 100);
        quiet.tracks[0].gain = 0.25;
        let loud = daw_simple_project(69, 100);
        let quiet_render = quiet.render_to_pcm(&options)?;
        let loud_render = loud.render_to_pcm(&options)?;
        assert!(rms(&quiet_render.samples) > 0.0);
        assert!(rms(&quiet_render.samples) < rms(&loud_render.samples));

        let mut zero = quiet.clone();
        zero.tracks[0].gain = 0.0;
        let zero_render = zero.render_to_pcm(&options)?;
        assert_eq!(zero_render.max_peak, 0.0);
        assert!(zero_render.samples.iter().all(|sample| *sample == 0.0));

        let mut overdriven = loud.clone();
        overdriven.tracks[0].gain = 4.0;
        let overdriven_render = overdriven.render_to_pcm(&options)?;
        assert!(overdriven_render
            .samples
            .iter()
            .all(|sample| sample.is_finite()));
        assert!(overdriven_render.max_peak <= 1.0);

        let mut two = daw_simple_project(69, 100);
        let mut second = daw_track("Second", 1, vec![daw_clip(0, 1, 480, 0, 76, 90, 480)]);
        second.solo = false;
        two.tracks.push(second);
        let mut muted_first = two.clone();
        muted_first.tracks[0].muted = true;
        let mut solo_second = two.clone();
        solo_second.tracks[1].solo = true;
        let muted_render = muted_first.render_to_pcm(&options)?;
        let solo_render = solo_second.render_to_pcm(&options)?;
        assert_eq!(muted_render.samples, solo_render.samples);
        assert_eq!(muted_render.note_count, 1);

        let mut all_muted = two;
        all_muted.tracks[0].muted = true;
        all_muted.tracks[1].muted = true;
        let silent = all_muted.render_to_pcm(&options)?;
        assert_eq!(silent.note_count, 0);
        assert!((silent.duration_seconds - 0.5).abs() < 0.002);
        assert!(silent.samples.iter().all(|sample| *sample == 0.0));
        Ok(())
    }

    #[test]
    fn daw_render_track_pan_uses_constant_power_stereo() -> Result<(), Box<dyn std::error::Error>> {
        let mut options = mono_render_options();
        options.channels = 2;
        let mut left_project = daw_simple_project(69, 100);
        left_project.tracks[0].pan = -1.0;
        let mut right_project = left_project.clone();
        right_project.tracks[0].pan = 1.0;
        let left_render = left_project.render_to_pcm(&options)?;
        let right_render = right_project.render_to_pcm(&options)?;
        let left_rms = rms(&left_render.samples);
        let right_rms = rms(&right_render.samples);
        let left_left: Vec<f32> = left_render.samples.iter().step_by(2).copied().collect();
        let left_right: Vec<f32> = left_render
            .samples
            .iter()
            .skip(1)
            .step_by(2)
            .copied()
            .collect();
        let right_left: Vec<f32> = right_render.samples.iter().step_by(2).copied().collect();
        let right_right: Vec<f32> = right_render
            .samples
            .iter()
            .skip(1)
            .step_by(2)
            .copied()
            .collect();
        assert!(rms(&left_left) > rms(&left_right));
        assert_eq!(rms(&left_right), 0.0);
        assert!(rms(&right_right) > rms(&right_left));
        assert_eq!(rms(&right_left), 0.0);
        assert!(left_rms > 0.01 && right_rms > 0.01);
        Ok(())
    }

    #[test]
    fn daw_render_loop_options_and_limits_return_typed_errors(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let project = daw_simple_project(69, 100);
        let mut looped = mono_render_options();
        looped.loop_count = 2;
        let render = project.render_to_pcm(&looped)?;
        assert_eq!(render.note_count, 2);
        let single = project.render_to_pcm(&mono_render_options())?;
        assert!(render.duration_seconds > single.duration_seconds * 1.8);

        let mut too_few_samples = mono_render_options();
        too_few_samples.max_samples = 100;
        assert!(matches!(
            project.render_to_pcm(&too_few_samples),
            Err(DawError::Audio(MidiAudioError::LimitExceeded))
        ));
        let mut too_short = mono_render_options();
        too_short.max_duration_seconds = 0.1;
        assert!(matches!(
            project.render_to_pcm(&too_short),
            Err(DawError::Audio(MidiAudioError::LimitExceeded))
        ));
        let mut bad_rate = mono_render_options();
        bad_rate.sample_rate = 1;
        assert!(matches!(
            project.render_to_pcm(&bad_rate),
            Err(DawError::Audio(MidiAudioError::InvalidSampleRate))
        ));
        let mut loud_project = project.clone();
        loud_project.master_gain = 4.0;
        let mut loud_options = mono_render_options();
        loud_options.master_gain = 2.0;
        assert!(matches!(
            loud_project.render_to_pcm(&loud_options),
            Err(DawError::MasterGainOverflow(_))
        ));
        Ok(())
    }

    #[test]
    fn daw_write_wav_round_trips_and_cleans_up() -> Result<(), Box<dyn std::error::Error>> {
        let project = daw_simple_project(69, 100);
        let options = mono_render_options();
        let render = project.render_to_pcm(&options)?;
        let path =
            std::env::temp_dir().join(format!("threetone_midi_t320h_{}.wav", std::process::id()));
        project.write_wav(&path, &options)?;
        let loaded = AudioAsset::load_wav(&path);
        let _ = std::fs::remove_file(&path);
        let loaded = loaded?;
        assert_eq!(loaded.buffer().spec().sample_rate, render.sample_rate);
        assert_eq!(loaded.buffer().spec().channels, render.channels);
        assert_eq!(loaded.buffer().samples(), render.samples.as_slice());
        Ok(())
    }

    #[test]
    fn daw_import_format0_round_trips_notes_tempo_and_timing(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut body = Vec::new();
        push_meta(&mut body, 0, 0x03, b"Piano");
        push_meta(&mut body, 0, 0x51, &tempo_bytes(400_000));
        push_event(&mut body, 0, &[0xC0, 5]);
        push_event(&mut body, 0, &[0x90, 60, 100]);
        push_event(&mut body, 480, &[0x80, 60, 0]);
        push_event(&mut body, 0, &[0x90, 64, 90]);
        push_event(&mut body, 240, &[0x80, 64, 0]);
        push_meta(&mut body, 0, 0x2F, &[]);
        let file = MidiFile::parse(&single_track_file(480, &body))?;
        let project = import_midi_file(&file, Some("Imported Song"))?;
        assert_eq!(project.name, "Imported Song");
        assert_eq!(project.division, 480);
        assert!((project.initial_bpm - 150.0).abs() < 0.0001);
        assert!(project.tempo_changes.is_empty());
        assert_eq!(project.tracks.len(), 1);
        assert_eq!(project.tracks[0].name, "Piano");
        assert_eq!(project.tracks[0].channel, 0);
        assert_eq!(project.tracks[0].clips.len(), 1);
        assert_eq!(project.tracks[0].clips[0].length_ticks, 720);

        let exported = project.to_midi_file()?;
        let original_notes: Vec<(u8, u8, u8, u64, u64)> = file
            .to_note_events()?
            .into_iter()
            .map(|note| {
                (
                    note.channel,
                    note.key,
                    note.velocity,
                    note.start_tick,
                    note.duration_ticks,
                )
            })
            .collect();
        let exported_notes: Vec<(u8, u8, u8, u64, u64)> = exported
            .to_note_events()?
            .into_iter()
            .map(|note| {
                (
                    note.channel,
                    note.key,
                    note.velocity,
                    note.start_tick,
                    note.duration_ticks,
                )
            })
            .collect();
        assert_eq!(exported_notes, original_notes);
        assert!((exported.ticks_to_seconds(720)? - 0.6).abs() < 0.0001);
        Ok(())
    }

    #[test]
    fn daw_import_format1_splits_tracks_and_collects_tempo_changes(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut conductor = Vec::new();
        push_meta(&mut conductor, 0, 0x03, b"Conductor");
        push_meta(&mut conductor, 0, 0x51, &tempo_bytes(500_000));
        push_meta(&mut conductor, 480, 0x51, &tempo_bytes(250_000));
        push_meta(&mut conductor, 480, 0x2F, &[]);
        let mut keys = Vec::new();
        push_meta(&mut keys, 0, 0x03, b"Keys");
        push_event(&mut keys, 0, &[0x90, 60, 100]);
        push_event(&mut keys, 480, &[0x80, 60, 0]);
        push_meta(&mut keys, 0, 0x2F, &[]);
        let mut bass = Vec::new();
        push_meta(&mut bass, 0, 0x03, b"Bass");
        push_event(&mut bass, 240, &[0x91, 36, 110]);
        push_event(&mut bass, 240, &[0x81, 36, 0]);
        push_meta(&mut bass, 0, 0x2F, &[]);
        let bytes = smf(
            1,
            480,
            &[
                track_chunk(&conductor),
                track_chunk(&keys),
                track_chunk(&bass),
            ],
        );
        let file = MidiFile::parse(&bytes)?;
        let project = import_midi_file(&file, None)?;
        assert_eq!(project.name, "Imported MIDI");
        assert!((project.initial_bpm - 120.0).abs() < 0.0001);
        assert_eq!(project.tempo_changes.len(), 1);
        assert_eq!(project.tempo_changes[0].tick, 480);
        assert!((project.tempo_changes[0].bpm - 240.0).abs() < 0.0001);
        assert_eq!(project.tracks.len(), 2);
        assert_eq!(project.tracks[0].name, "Keys");
        assert_eq!(project.tracks[0].channel, 0);
        assert_eq!(project.tracks[1].name, "Bass");
        assert_eq!(project.tracks[1].channel, 1);

        let exported = project.to_midi_file()?;
        assert_eq!(exported.format, MidiFormat::Format1);
        assert_eq!(exported.tracks.len(), 3);
        let mut original_notes: Vec<(u8, u8, u8, u64, u64)> = file
            .to_note_events()?
            .into_iter()
            .map(|note| {
                (
                    note.channel,
                    note.key,
                    note.velocity,
                    note.start_tick,
                    note.duration_ticks,
                )
            })
            .collect();
        let mut exported_notes: Vec<(u8, u8, u8, u64, u64)> = exported
            .to_note_events()?
            .into_iter()
            .map(|note| {
                (
                    note.channel,
                    note.key,
                    note.velocity,
                    note.start_tick,
                    note.duration_ticks,
                )
            })
            .collect();
        original_notes.sort_unstable();
        exported_notes.sort_unstable();
        assert_eq!(exported_notes, original_notes);
        Ok(())
    }

    #[test]
    fn daw_import_sanitizes_duplicate_names_and_handles_empty_file(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let long_name = "Очень длинное имя трека ".repeat(20);
        let mut track_a = Vec::new();
        push_meta(&mut track_a, 0, 0x03, long_name.as_bytes());
        push_event(&mut track_a, 0, &[0x90, 60, 100]);
        push_event(&mut track_a, 480, &[0x80, 60, 0]);
        push_meta(&mut track_a, 0, 0x2F, &[]);
        let mut track_b = Vec::new();
        push_meta(&mut track_b, 0, 0x03, long_name.as_bytes());
        push_event(&mut track_b, 0, &[0x91, 64, 90]);
        push_event(&mut track_b, 480, &[0x81, 64, 0]);
        push_meta(&mut track_b, 0, 0x2F, &[]);
        let bytes = smf(1, 480, &[track_chunk(&track_a), track_chunk(&track_b)]);
        let file = MidiFile::parse(&bytes)?;
        let project = import_midi_file(&file, Some("Names"))?;
        assert_eq!(project.tracks.len(), 2);
        assert!(project.tracks[0].name.len() <= MAX_DAW_NAME_BYTES);
        assert!(project.tracks[1].name.len() <= MAX_DAW_NAME_BYTES);
        assert_ne!(project.tracks[0].name, project.tracks[1].name);

        let mut empty = Vec::new();
        push_meta(&mut empty, 0, 0x2F, &[]);
        let bytes = single_track_file(480, &empty);
        let file = MidiFile::parse(&bytes)?;
        let project = import_midi_file(&file, None)?;
        assert_eq!(project.tracks.len(), 1);
        assert!(project.tracks[0].clips.is_empty());
        let exported = project.to_midi_file()?;
        assert_eq!(exported.format, MidiFormat::Format1);
        assert!(exported.to_smf_bytes()?.len() > 14);
        Ok(())
    }

    #[test]
    fn daw_import_rejects_invalid_inputs() {
        let mut invalid_division = daw_simple_project(60, 100);
        invalid_division.division = 0;
        let file = MidiFile {
            format: MidiFormat::Format0,
            division: 480,
            tracks: vec![MidiTrack {
                name: None,
                events: vec![MidiEvent {
                    delta_ticks: 0,
                    kind: MidiEventKind::Meta(MidiMeta::EndOfTrack),
                }],
            }],
        };
        assert!(import_midi_file(&file, Some("")).is_err());
        let mut bad_div_file = file.clone();
        bad_div_file.division = 0;
        assert!(matches!(
            import_midi_file(&bad_div_file, None),
            Err(DawError::Midi(MidiError::InvalidData))
        ));
        let mut bad_format = file.clone();
        bad_format.format = MidiFormat::Format0;
        bad_format.tracks.push(MidiTrack {
            name: None,
            events: vec![MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Meta(MidiMeta::EndOfTrack),
            }],
        });
        assert!(matches!(
            import_midi_file(&bad_format, None),
            Err(DawError::Midi(MidiError::InvalidHeader))
        ));
        let mut bad_event = file.clone();
        bad_event.tracks[0].events.insert(
            0,
            MidiEvent {
                delta_ticks: 0,
                kind: MidiEventKind::Channel(MidiMessage::NoteOn {
                    channel: 0,
                    key: 60,
                    velocity: 0,
                }),
            },
        );
        assert!(matches!(
            import_midi_file(&bad_event, None),
            Err(DawError::InvalidEvent { .. })
        ));
        let _ = invalid_division;
    }

    #[test]
    fn daw_error_display_is_russian() {
        let errors = [
            DawError::EmptyProject,
            DawError::InvalidDivision(0),
            DawError::InvalidBpm(f64::NAN),
            DawError::InvalidGain(9.0),
            DawError::InvalidPan(2.0),
            DawError::InvalidChannel(16),
            DawError::DuplicateTrackName("Lead".to_owned()),
            DawError::LimitExceeded {
                kind: "треки",
                limit: 1,
                found: 2,
            },
            DawError::TickOverflow,
            DawError::MasterGainOverflow(8.0),
            DawError::UnsupportedSchema("2".to_owned()),
            DawError::JsonNotAllowed,
            DawError::OgonTooLarge { size: 2, limit: 1 },
            DawError::Serialization("тест".to_owned()),
        ];
        for error in errors {
            let text = error.to_string();
            assert!(text.starts_with("ошибка DAW:"), "text={text}");
            assert!(text
                .chars()
                .any(|ch| ('\u{0400}'..='\u{04FF}').contains(&ch)));
        }
    }
}
