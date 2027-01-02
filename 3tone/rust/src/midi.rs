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
use std::collections::{BTreeMap, VecDeque};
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
}
