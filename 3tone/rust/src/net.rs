//! Transport-independent network layer for 2-player host-authoritative co-op (NET-001).
//!
//! The module is split into four layers that stay independent of any real socket:
//!
//! 1. **Wire protocol** — a fixed 14-byte big-endian header (`3NET` magic, protocol
//!    version, message type, flags, sequence, ack, payload length) plus deterministic,
//!    strictly validated payloads for every message. No serde, no hidden allocations on
//!    decode beyond bounded strings and at most two player states. Unknown versions,
//!    unknown types, unknown flags/enums, truncated or padded packets, non-finite floats
//!    and over-limit strings are rejected with typed [`NetError`] values.
//! 2. **Transport contract** — [`NetTransport`] is a non-blocking datagram endpoint
//!    (`send_datagram`/`recv_datagram`/`poll`). Real UDP lives in
//!    [`crate::platform_net::UdpSocket`]; [`InMemoryNetwork`] is a deterministic
//!    in-process network with unicast, limited-broadcast and packet injection for tests.
//! 3. **Sessions** — [`HostSession`] owns the authoritative 60 Hz fixed-step simulation
//!    (positions, velocity, jump, arena bounds for Knight and Kitten), accepts exactly one
//!    guest, sends 30 Hz snapshots with the last processed guest input sequence, handles
//!    discovery, ping/pong RTT and timeouts. [`GuestSession`] discovers a host via
//!    broadcast probe/offer or connects directly, performs the version-checked handshake
//!    and sends sequenced inputs. All time values (`now_ms`, `delta_seconds`) are
//!    supplied by the caller: the library never reads a clock, so tests are deterministic.
//! 4. **Identity** — the host issues a session id and guest token in `Welcome`; the IP
//!    address is transport metadata, not a persistent player identity (NET-001 baseline for
//!    the ZenID-style session identity described in `docs/FLAGSHIP_KNIGHTS_KITTENS.md`).
//!
//! Only 2 players are supported by design: slot `0` is the host (Knight), slot `1` is the
//! guest (Kitten). Additional join attempts receive an `Error { SessionFull }` without
//! disturbing the connected guest.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::net::{Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex};

// ---------------------------------------------------------------------------
// Protocol constants
// ---------------------------------------------------------------------------

/// Default UDP port for host binding and LAN discovery.
pub const DEFAULT_PORT: u16 = 34_567;
/// Current wire protocol version.
pub const PROTOCOL_VERSION: u16 = 1;
/// Four-byte packet magic (`3NET`).
pub const PROTOCOL_MAGIC: [u8; 4] = *b"3NET";
/// Fixed header length: magic(4) + version(2) + type(1) + flags(1) + seq(2) + ack(2) + len(2).
pub const HEADER_SIZE: usize = 14;
/// Maximum encoded payload size (keeps packets inside a conservative LAN MTU).
pub const MAX_PAYLOAD_SIZE: usize = 1200;
/// Maximum encoded packet size (`HEADER_SIZE + MAX_PAYLOAD_SIZE`).
pub const MAX_PACKET_SIZE: usize = HEADER_SIZE + MAX_PAYLOAD_SIZE;
/// Largest IPv4 UDP payload accepted by the transport layer (65 507 bytes).
pub const MAX_DATAGRAM_SIZE: usize = 65_507;
/// Maximum UTF-8 byte length of any protocol string (player/host names, error text).
pub const MAX_STRING_BYTES: usize = 64;
/// Strict two-player limit.
pub const MAX_PLAYERS: u8 = 2;
/// Slot owned by the host.
pub const HOST_SLOT: u8 = 0;
/// Slot assigned to the single guest.
pub const GUEST_SLOT: u8 = 1;
/// Authoritative simulation frequency (fixed step).
pub const TICK_HZ: u32 = 60;
/// Fixed simulation step in seconds.
pub const TICK_SECONDS: f64 = 1.0 / 60.0;
/// Default snapshot cadence in ticks: 2 ticks = 30 Hz (valid range 20..=30 Hz).
pub const DEFAULT_SNAPSHOT_INTERVAL_TICKS: u32 = 2;
/// Default silence timeout after which a peer becomes `Disconnected`.
pub const DEFAULT_TIMEOUT_MS: u64 = 3_000;
/// Default ping interval.
pub const DEFAULT_PING_INTERVAL_MS: u64 = 500;
/// Default LAN probe interval while discovering.
pub const DEFAULT_DISCOVERY_INTERVAL_MS: u64 = 500;
/// Maximum number of queued guest input packets on the host.
pub const MAX_INPUT_QUEUE: usize = 16;
/// Maximum datagrams processed per `poll_network` call (flood protection).
pub const MAX_DATAGRAMS_PER_POLL: usize = 32;
/// Maximum accepted frame delta for `advance` (excess time is dropped).
pub const MAX_FRAME_DELTA: f64 = 0.25;
/// Maximum fixed simulation ticks per `advance` call.
pub const MAX_SUBSTEPS: u32 = 8;
/// Default host-issued session identifier ("3KNK").
pub const DEFAULT_SESSION_ID: u32 = 0x334B_4E4B;
/// Default host-issued guest token.
pub const DEFAULT_GUEST_TOKEN: u32 = 0x00C0_FFEE;
/// Default client nonce ("GUE").
pub const DEFAULT_CLIENT_NONCE: u32 = 0x0047_5545;
/// Maximum queue length of an in-memory endpoint.
pub const IN_MEMORY_QUEUE_CAPACITY: usize = 256;
/// Half extent of the square arena on the X and Z axes (meters).
pub const ARENA_HALF_EXTENT: f32 = 8.0;
/// Downward acceleration for both characters (m/s^2).
pub const GRAVITY: f32 = 16.0;
/// Knight (host) horizontal speed in m/s.
pub const KNIGHT_SPEED: f32 = 4.5;
/// Knight jump impulse in m/s.
pub const KNIGHT_JUMP_SPEED: f32 = 6.0;
/// Knight collision radius in meters.
pub const KNIGHT_RADIUS: f32 = 0.4;
/// Kitten (guest) horizontal speed in m/s.
pub const KITTEN_SPEED: f32 = 5.5;
/// Kitten jump impulse in m/s.
pub const KITTEN_JUMP_SPEED: f32 = 6.8;
/// Kitten collision radius in meters.
pub const KITTEN_RADIUS: f32 = 0.25;

/// Header flag: packet belongs to the reliable/ordered logical channel hint.
pub const FLAG_RELIABLE: u8 = 0x01;
/// Header flag: packet is a limited-broadcast probe/announcement.
pub const FLAG_BROADCAST: u8 = 0x02;
/// All header flag bits understood by protocol version 1.
pub const KNOWN_FLAGS: u8 = FLAG_RELIABLE | FLAG_BROADCAST;

/// Input button bit: jump.
pub const BUTTON_JUMP: u8 = 0x01;
/// All input button bits understood by protocol version 1.
pub const KNOWN_BUTTONS: u8 = BUTTON_JUMP;

/// Wire message type codes.
pub const MSG_DISCOVER: u8 = 0x01;
pub const MSG_OFFER: u8 = 0x02;
pub const MSG_JOIN_REQUEST: u8 = 0x03;
pub const MSG_WELCOME: u8 = 0x04;
pub const MSG_INPUT: u8 = 0x05;
pub const MSG_SNAPSHOT: u8 = 0x06;
pub const MSG_PING: u8 = 0x07;
pub const MSG_PONG: u8 = 0x08;
pub const MSG_DISCONNECT: u8 = 0x09;
pub const MSG_ERROR: u8 = 0x0A;

/// Limited-broadcast IPv4 address used by LAN discovery probes.
pub const BROADCAST_PROBE_IPV4: Ipv4Addr = Ipv4Addr::BROADCAST;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Typed network error shared by the protocol, transports, platform sockets and sessions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NetError {
    /// The target platform or address family has no implementation for this operation.
    Unsupported(&'static str),
    /// Operating-system socket error (`operation`, raw OS/Winsock code).
    Os { operation: &'static str, code: i32 },
    /// Address is syntactically or semantically invalid for this operation.
    InvalidAddress(String),
    /// Caller passed an invalid argument (empty buffer, bad size, ...).
    InvalidArgument(&'static str),
    /// Datagram exceeds the UDP/transport payload limit.
    DatagramTooLarge { len: usize, max: usize },
    /// Receive buffer was smaller than the incoming datagram (datagram discarded).
    DatagramTruncated { capacity: usize },
    /// Packet does not start with `3NET`.
    InvalidMagic([u8; 4]),
    /// Protocol version in the header is not [`PROTOCOL_VERSION`].
    UnsupportedVersion { found: u16, expected: u16 },
    /// Header message type is unknown.
    UnknownMessageType(u8),
    /// Header contains flag bits not defined for this protocol version.
    InvalidFlags(u8),
    /// Buffer is shorter than the header/payload lengths require.
    Truncated { expected: usize, actual: usize },
    /// Buffer is longer than the declared header/payload length.
    TrailingBytes { extra: usize },
    /// Declared payload length exceeds [`MAX_PAYLOAD_SIZE`].
    PayloadTooLarge { len: usize, max: usize },
    /// Message body failed semantic validation.
    InvalidMessage {
        message_type: u8,
        reason: &'static str,
    },
    /// Player slot is outside `0..=1`.
    InvalidSlot(u8),
    /// Enum-like byte field has an unknown value.
    InvalidEnum { what: &'static str, value: u8 },
    /// Float field is `NaN` or infinite.
    NonFiniteFloat,
    /// UTF-8 string exceeds [`MAX_STRING_BYTES`].
    StringTooLong { len: usize, max: usize },
    /// String is empty, invalid UTF-8, or contains control characters.
    InvalidString,
    /// Session configuration is invalid.
    InvalidConfig(&'static str),
    /// `advance` received a non-finite or negative delta.
    InvalidDelta,
    /// A bounded queue reached capacity.
    QueueFull { what: &'static str, capacity: usize },
}

impl fmt::Display for NetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(reason) => {
                write!(f, "сеть недоступна на этой платформе: {reason}")
            }
            Self::Os { operation, code } => {
                write!(f, "ошибка сокета ({operation}), код {code}")
            }
            Self::InvalidAddress(message) => {
                write!(f, "некорректный сетевой адрес: {message}")
            }
            Self::InvalidArgument(what) => write!(f, "некорректный аргумент: {what}"),
            Self::DatagramTooLarge { len, max } => {
                write!(f, "датаграмма {len} байт превышает предел {max} байт")
            }
            Self::DatagramTruncated { capacity } => {
                write!(f, "датаграмма не поместилась в буфер {capacity} байт")
            }
            Self::InvalidMagic(_) => f.write_str("неверная сигнатура пакета (ожидалось 3NET)"),
            Self::UnsupportedVersion { found, expected } => {
                write!(
                    f,
                    "неподдерживаемая версия протокола {found} (ожидается {expected})"
                )
            }
            Self::UnknownMessageType(kind) => {
                write!(f, "неизвестный тип сообщения 0x{kind:02X}")
            }
            Self::InvalidFlags(flags) => {
                write!(f, "недопустимые флаги пакета 0x{flags:02X}")
            }
            Self::Truncated { expected, actual } => {
                write!(
                    f,
                    "пакет усечён: ожидалось {expected} байт, получено {actual}"
                )
            }
            Self::TrailingBytes { extra } => {
                write!(f, "лишние {extra} байт в пакете")
            }
            Self::PayloadTooLarge { len, max } => {
                write!(f, "полезная нагрузка {len} байт превышает лимит {max} байт")
            }
            Self::InvalidMessage {
                message_type,
                reason,
            } => {
                write!(f, "некорректное сообщение 0x{message_type:02X}: {reason}")
            }
            Self::InvalidSlot(slot) => {
                write!(f, "недопустимый слот игрока {slot} (допустимы 0 и 1)")
            }
            Self::InvalidEnum { what, value } => {
                write!(f, "недопустимое значение {what}: {value}")
            }
            Self::NonFiniteFloat => f.write_str("нечисловое значение с плавающей точкой (NaN/Inf)"),
            Self::StringTooLong { len, max } => {
                write!(f, "строка {len} байт превышает лимит {max} байт")
            }
            Self::InvalidString => {
                f.write_str("некорректная строка UTF-8 (пустая или с управляющими символами)")
            }
            Self::InvalidConfig(what) => {
                write!(f, "некорректная конфигурация сессии: {what}")
            }
            Self::InvalidDelta => {
                f.write_str("некорректный шаг времени: требуется конечное неотрицательное число")
            }
            Self::QueueFull { what, capacity } => {
                write!(f, "очередь {what} переполнена (лимит {capacity})")
            }
        }
    }
}

impl std::error::Error for NetError {}

// ---------------------------------------------------------------------------
// Protocol data types
// ---------------------------------------------------------------------------

/// Why a session ended or a join was refused.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DisconnectReason {
    Normal,
    Timeout,
    Kicked,
    VersionMismatch,
    SessionFull,
    ProtocolError,
    Shutdown,
}

impl DisconnectReason {
    const fn code(self) -> u8 {
        match self {
            Self::Normal => 0,
            Self::Timeout => 1,
            Self::Kicked => 2,
            Self::VersionMismatch => 3,
            Self::SessionFull => 4,
            Self::ProtocolError => 5,
            Self::Shutdown => 6,
        }
    }

    fn from_code(code: u8) -> Result<Self, NetError> {
        match code {
            0 => Ok(Self::Normal),
            1 => Ok(Self::Timeout),
            2 => Ok(Self::Kicked),
            3 => Ok(Self::VersionMismatch),
            4 => Ok(Self::SessionFull),
            5 => Ok(Self::ProtocolError),
            6 => Ok(Self::Shutdown),
            value => Err(NetError::InvalidEnum {
                what: "причина отключения",
                value,
            }),
        }
    }
}

/// Machine-readable rejection/error code carried by `Error` messages.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ErrorCode {
    SessionFull,
    VersionMismatch,
    BadToken,
    Unsupported,
    Timeout,
    Protocol,
}

impl ErrorCode {
    const fn code(self) -> u8 {
        match self {
            Self::SessionFull => 1,
            Self::VersionMismatch => 2,
            Self::BadToken => 3,
            Self::Unsupported => 4,
            Self::Timeout => 5,
            Self::Protocol => 6,
        }
    }

    fn from_code(code: u8) -> Result<Self, NetError> {
        match code {
            1 => Ok(Self::SessionFull),
            2 => Ok(Self::VersionMismatch),
            3 => Ok(Self::BadToken),
            4 => Ok(Self::Unsupported),
            5 => Ok(Self::Timeout),
            6 => Ok(Self::Protocol),
            value => Err(NetError::InvalidEnum {
                what: "код ошибки",
                value,
            }),
        }
    }
}

/// Host announcement returned in response to a `Discover` probe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionInfo {
    pub session_id: u32,
    pub host_port: u16,
    pub max_players: u8,
    pub players: u8,
    pub host_name: String,
}

/// Host acceptance returned in response to a valid `JoinRequest`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WelcomeInfo {
    pub slot: u8,
    pub session_id: u32,
    pub token: u32,
    pub host_tick: u32,
    pub host_name: String,
}

/// Validated movement/jump input. Fields are private so an invalid axis value can never
/// enter the session; construct through [`MoveInput::new`] or [`MoveInput::NEUTRAL`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoveInput {
    move_x: f32,
    move_z: f32,
    jump: bool,
}

impl MoveInput {
    /// Neutral input: no movement, no jump.
    pub const NEUTRAL: Self = Self {
        move_x: 0.0,
        move_z: 0.0,
        jump: false,
    };

    /// Validate and create input. Axes must be finite and within `[-1, 1]`.
    pub fn new(move_x: f32, move_z: f32, jump: bool) -> Result<Self, NetError> {
        validate_axis(move_x)?;
        validate_axis(move_z)?;
        Ok(Self {
            move_x,
            move_z,
            jump,
        })
    }

    #[must_use]
    pub const fn move_x(self) -> f32 {
        self.move_x
    }

    #[must_use]
    pub const fn move_z(self) -> f32 {
        self.move_z
    }

    #[must_use]
    pub const fn jump(self) -> bool {
        self.jump
    }
}

fn validate_axis(value: f32) -> Result<(), NetError> {
    if !value.is_finite() {
        return Err(NetError::NonFiniteFloat);
    }
    if !(-1.0..=1.0).contains(&value) {
        return Err(NetError::InvalidArgument(
            "ось движения вне диапазона -1..=1",
        ));
    }
    Ok(())
}

/// Guest input message payload. `sequence` mirrors the header sequence field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayerInput {
    pub sequence: u16,
    pub slot: u8,
    pub token: u32,
    pub input: MoveInput,
}

/// Replicated state of one character.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayerState {
    pub slot: u8,
    /// World position in meters (`[x, y, z]`, `y` up, floor at `y = 0`).
    pub position: [f32; 3],
    pub velocity_y: f32,
    pub yaw: f32,
    pub grounded: bool,
}

/// Authoritative world snapshot. `last_input_seq` mirrors the header ack field.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    pub tick: u32,
    pub last_input_seq: u16,
    pub players: Vec<PlayerState>,
}

/// Every protocol message for version 1.
#[derive(Clone, Debug, PartialEq)]
pub enum NetMessage {
    Discover { probe_id: u32 },
    Offer(SessionInfo),
    JoinRequest { client_nonce: u32, name: String },
    Welcome(WelcomeInfo),
    Input(PlayerInput),
    Snapshot(Snapshot),
    Ping { nonce: u32 },
    Pong { nonce: u32 },
    Disconnect { reason: DisconnectReason },
    Error { code: ErrorCode, message: String },
}

impl NetMessage {
    #[must_use]
    pub const fn type_code(&self) -> u8 {
        match self {
            Self::Discover { .. } => MSG_DISCOVER,
            Self::Offer(_) => MSG_OFFER,
            Self::JoinRequest { .. } => MSG_JOIN_REQUEST,
            Self::Welcome(_) => MSG_WELCOME,
            Self::Input(_) => MSG_INPUT,
            Self::Snapshot(_) => MSG_SNAPSHOT,
            Self::Ping { .. } => MSG_PING,
            Self::Pong { .. } => MSG_PONG,
            Self::Disconnect { .. } => MSG_DISCONNECT,
            Self::Error { .. } => MSG_ERROR,
        }
    }
}

/// Wire packet: transport hint flags plus one message. Header sequence/ack and payload
/// length are derived from the message, so encoding is canonical and deterministic.
#[derive(Clone, Debug, PartialEq)]
pub struct Packet {
    pub flags: u8,
    pub message: NetMessage,
}

impl Packet {
    /// Encode into a canonical big-endian packet. Rejects invalid/over-limit data.
    pub fn encode(&self) -> Result<Vec<u8>, NetError> {
        if self.flags & !KNOWN_FLAGS != 0 {
            return Err(NetError::InvalidFlags(self.flags));
        }
        let mut body = Encoder::new();
        let (sequence, ack) = encode_message(&self.message, &mut body)?;
        let payload = body.into_inner();
        if payload.len() > MAX_PAYLOAD_SIZE {
            return Err(NetError::PayloadTooLarge {
                len: payload.len(),
                max: MAX_PAYLOAD_SIZE,
            });
        }
        let payload_len = u16::try_from(payload.len()).map_err(|_| NetError::PayloadTooLarge {
            len: payload.len(),
            max: MAX_PAYLOAD_SIZE,
        })?;
        let mut out = Vec::with_capacity(HEADER_SIZE + payload.len());
        out.extend_from_slice(&PROTOCOL_MAGIC);
        out.extend_from_slice(&PROTOCOL_VERSION.to_be_bytes());
        out.push(self.message.type_code());
        out.push(self.flags);
        out.extend_from_slice(&sequence.to_be_bytes());
        out.extend_from_slice(&ack.to_be_bytes());
        out.extend_from_slice(&payload_len.to_be_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Decode a packet, rejecting malformed headers, unknown versions/types/flags,
    /// wrong lengths and invalid payload fields.
    pub fn decode(bytes: &[u8]) -> Result<Self, NetError> {
        if bytes.len() < HEADER_SIZE {
            return Err(NetError::Truncated {
                expected: HEADER_SIZE,
                actual: bytes.len(),
            });
        }
        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != PROTOCOL_MAGIC {
            return Err(NetError::InvalidMagic(magic));
        }
        let version = u16::from_be_bytes([bytes[4], bytes[5]]);
        if version != PROTOCOL_VERSION {
            return Err(NetError::UnsupportedVersion {
                found: version,
                expected: PROTOCOL_VERSION,
            });
        }
        let message_type = bytes[6];
        let flags = bytes[7];
        if flags & !KNOWN_FLAGS != 0 {
            return Err(NetError::InvalidFlags(flags));
        }
        let sequence = u16::from_be_bytes([bytes[8], bytes[9]]);
        let ack = u16::from_be_bytes([bytes[10], bytes[11]]);
        let payload_len = usize::from(u16::from_be_bytes([bytes[12], bytes[13]]));
        if payload_len > MAX_PAYLOAD_SIZE {
            return Err(NetError::PayloadTooLarge {
                len: payload_len,
                max: MAX_PAYLOAD_SIZE,
            });
        }
        let expected = HEADER_SIZE + payload_len;
        if bytes.len() < expected {
            return Err(NetError::Truncated {
                expected,
                actual: bytes.len(),
            });
        }
        if bytes.len() > expected {
            return Err(NetError::TrailingBytes {
                extra: bytes.len() - expected,
            });
        }
        let mut cursor = Decoder::new(&bytes[HEADER_SIZE..expected], message_type);
        let message = decode_message(message_type, sequence, ack, &mut cursor)?;
        cursor.finish()?;
        Ok(Self { flags, message })
    }
}

// ---------------------------------------------------------------------------
// Protocol encoding/decoding helpers
// ---------------------------------------------------------------------------

fn validate_name(name: &str) -> Result<(), NetError> {
    let mut encoder = Encoder::new();
    write_string(&mut encoder, name)
}

struct Encoder {
    bytes: Vec<u8>,
}

impl Encoder {
    fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    fn into_inner(self) -> Vec<u8> {
        self.bytes
    }

    fn push_u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    fn push_u16(&mut self, value: u16) {
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    fn push_u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    fn push_f32(&mut self, value: f32) -> Result<(), NetError> {
        if !value.is_finite() {
            return Err(NetError::NonFiniteFloat);
        }
        self.bytes.extend_from_slice(&value.to_be_bytes());
        Ok(())
    }

    fn push_string(&mut self, value: &str) -> Result<(), NetError> {
        let bytes = value.as_bytes();
        if bytes.len() > MAX_STRING_BYTES {
            return Err(NetError::StringTooLong {
                len: bytes.len(),
                max: MAX_STRING_BYTES,
            });
        }
        if bytes.is_empty() || value.chars().any(char::is_control) {
            return Err(NetError::InvalidString);
        }
        let len = u16::try_from(bytes.len()).map_err(|_| NetError::StringTooLong {
            len: bytes.len(),
            max: MAX_STRING_BYTES,
        })?;
        self.push_u16(len);
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }
}

fn write_string(encoder: &mut Encoder, value: &str) -> Result<(), NetError> {
    encoder.push_string(value)
}

struct Decoder<'a> {
    data: &'a [u8],
    offset: usize,
    message_type: u8,
}

impl<'a> Decoder<'a> {
    fn new(data: &'a [u8], message_type: u8) -> Self {
        Self {
            data,
            offset: 0,
            message_type,
        }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], NetError> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or(NetError::InvalidMessage {
                message_type: self.message_type,
                reason: "переполнение смещения полезной нагрузки",
            })?;
        if end > self.data.len() {
            return Err(NetError::InvalidMessage {
                message_type: self.message_type,
                reason: "усечённая полезная нагрузка",
            });
        }
        let slice = &self.data[self.offset..end];
        self.offset = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, NetError> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, NetError> {
        let bytes = self.take(2)?;
        Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, NetError> {
        let bytes = self.take(4)?;
        Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, NetError> {
        let bytes = self.take(4)?;
        let value = f32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if !value.is_finite() {
            return Err(NetError::NonFiniteFloat);
        }
        Ok(value)
    }

    fn read_string(&mut self) -> Result<String, NetError> {
        let len = usize::from(self.read_u16()?);
        if len > MAX_STRING_BYTES {
            return Err(NetError::StringTooLong {
                len,
                max: MAX_STRING_BYTES,
            });
        }
        let bytes = self.take(len)?;
        let text = std::str::from_utf8(bytes).map_err(|_| NetError::InvalidString)?;
        if text.is_empty() || text.chars().any(char::is_control) {
            return Err(NetError::InvalidString);
        }
        Ok(text.to_owned())
    }

    fn finish(&self) -> Result<(), NetError> {
        if self.offset != self.data.len() {
            return Err(NetError::InvalidMessage {
                message_type: self.message_type,
                reason: "лишние байты в полезной нагрузке",
            });
        }
        Ok(())
    }
}

fn invalid(message_type: u8, reason: &'static str) -> NetError {
    NetError::InvalidMessage {
        message_type,
        reason,
    }
}

fn ensure_zero_sequence(message_type: u8, sequence: u16, ack: u16) -> Result<(), NetError> {
    if sequence != 0 || ack != 0 {
        return Err(invalid(
            message_type,
            "sequence/ack должны быть нулевыми для этого сообщения",
        ));
    }
    Ok(())
}

fn encode_message(message: &NetMessage, body: &mut Encoder) -> Result<(u16, u16), NetError> {
    match message {
        NetMessage::Discover { probe_id } => {
            body.push_u32(*probe_id);
            Ok((0, 0))
        }
        NetMessage::Offer(info) => {
            encode_offer(info, body)?;
            Ok((0, 0))
        }
        NetMessage::JoinRequest { client_nonce, name } => {
            encode_join_request(*client_nonce, name, body)?;
            Ok((0, 0))
        }
        NetMessage::Welcome(info) => {
            encode_welcome(info, body)?;
            Ok((0, 0))
        }
        NetMessage::Input(input) => encode_input(input, body),
        NetMessage::Snapshot(snapshot) => encode_snapshot(snapshot, body),
        NetMessage::Ping { nonce } | NetMessage::Pong { nonce } => {
            body.push_u32(*nonce);
            Ok((0, 0))
        }
        NetMessage::Disconnect { reason } => {
            body.push_u8(reason.code());
            Ok((0, 0))
        }
        NetMessage::Error { code, message } => {
            body.push_u8(code.code());
            body.push_string(message)?;
            Ok((0, 0))
        }
    }
}

fn encode_offer(info: &SessionInfo, body: &mut Encoder) -> Result<(), NetError> {
    let message_type = MSG_OFFER;
    if info.session_id == 0 {
        return Err(invalid(message_type, "нулевой идентификатор сессии"));
    }
    if info.host_port == 0 {
        return Err(invalid(message_type, "нулевой порт хоста"));
    }
    if info.max_players != MAX_PLAYERS {
        return Err(invalid(message_type, "max_players должен быть равен 2"));
    }
    if info.players == 0 || info.players > info.max_players {
        return Err(invalid(message_type, "недопустимое число игроков"));
    }
    body.push_u32(info.session_id);
    body.push_u16(info.host_port);
    body.push_u8(info.max_players);
    body.push_u8(info.players);
    body.push_string(&info.host_name)
}

fn encode_join_request(client_nonce: u32, name: &str, body: &mut Encoder) -> Result<(), NetError> {
    if client_nonce == 0 {
        return Err(invalid(MSG_JOIN_REQUEST, "нулевой client_nonce"));
    }
    body.push_u32(client_nonce);
    body.push_string(name)
}

fn encode_welcome(info: &WelcomeInfo, body: &mut Encoder) -> Result<(), NetError> {
    let message_type = MSG_WELCOME;
    if info.slot != GUEST_SLOT {
        return Err(NetError::InvalidSlot(info.slot));
    }
    if info.session_id == 0 {
        return Err(invalid(message_type, "нулевой идентификатор сессии"));
    }
    if info.token == 0 {
        return Err(invalid(message_type, "нулевой токен гостя"));
    }
    body.push_u8(info.slot);
    body.push_u32(info.session_id);
    body.push_u32(info.token);
    body.push_u32(info.host_tick);
    body.push_string(&info.host_name)
}

fn encode_input(input: &PlayerInput, body: &mut Encoder) -> Result<(u16, u16), NetError> {
    let message_type = MSG_INPUT;
    if input.slot != GUEST_SLOT {
        return Err(NetError::InvalidSlot(input.slot));
    }
    if input.token == 0 {
        return Err(invalid(message_type, "нулевой токен гостя"));
    }
    body.push_u8(input.slot);
    body.push_u32(input.token);
    body.push_f32(input.input.move_x())?;
    body.push_f32(input.input.move_z())?;
    let buttons = if input.input.jump() { BUTTON_JUMP } else { 0 };
    body.push_u8(buttons);
    Ok((input.sequence, 0))
}

fn encode_snapshot(snapshot: &Snapshot, body: &mut Encoder) -> Result<(u16, u16), NetError> {
    let message_type = MSG_SNAPSHOT;
    let count = snapshot.players.len();
    if count == 0 || count > usize::from(MAX_PLAYERS) {
        return Err(invalid(message_type, "недопустимое число игроков"));
    }
    for (index, player) in snapshot.players.iter().enumerate() {
        let expected_slot = HOST_SLOT + index as u8;
        if player.slot != expected_slot {
            if player.slot >= MAX_PLAYERS {
                return Err(NetError::InvalidSlot(player.slot));
            }
            return Err(invalid(message_type, "слоты должны идти строго 0, 1"));
        }
    }
    body.push_u32(snapshot.tick);
    body.push_u8(count as u8);
    for player in &snapshot.players {
        body.push_u8(player.slot);
        for coordinate in player.position {
            body.push_f32(coordinate)?;
        }
        body.push_f32(player.velocity_y)?;
        body.push_f32(player.yaw)?;
        body.push_u8(u8::from(player.grounded));
    }
    let sequence = (snapshot.tick & 0xFFFF) as u16;
    Ok((sequence, snapshot.last_input_seq))
}

fn decode_message(
    message_type: u8,
    sequence: u16,
    ack: u16,
    cursor: &mut Decoder<'_>,
) -> Result<NetMessage, NetError> {
    match message_type {
        MSG_DISCOVER => {
            ensure_zero_sequence(message_type, sequence, ack)?;
            Ok(NetMessage::Discover {
                probe_id: cursor.read_u32()?,
            })
        }
        MSG_OFFER => {
            ensure_zero_sequence(message_type, sequence, ack)?;
            decode_offer(cursor)
        }
        MSG_JOIN_REQUEST => {
            ensure_zero_sequence(message_type, sequence, ack)?;
            decode_join_request(cursor)
        }
        MSG_WELCOME => {
            ensure_zero_sequence(message_type, sequence, ack)?;
            decode_welcome(cursor)
        }
        MSG_INPUT => decode_input(sequence, ack, cursor),
        MSG_SNAPSHOT => decode_snapshot(sequence, ack, cursor),
        MSG_PING => {
            ensure_zero_sequence(message_type, sequence, ack)?;
            Ok(NetMessage::Ping {
                nonce: cursor.read_u32()?,
            })
        }
        MSG_PONG => {
            ensure_zero_sequence(message_type, sequence, ack)?;
            Ok(NetMessage::Pong {
                nonce: cursor.read_u32()?,
            })
        }
        MSG_DISCONNECT => {
            ensure_zero_sequence(message_type, sequence, ack)?;
            let reason = DisconnectReason::from_code(cursor.read_u8()?)?;
            Ok(NetMessage::Disconnect { reason })
        }
        MSG_ERROR => {
            ensure_zero_sequence(message_type, sequence, ack)?;
            let code = ErrorCode::from_code(cursor.read_u8()?)?;
            let message = cursor.read_string()?;
            Ok(NetMessage::Error { code, message })
        }
        other => Err(NetError::UnknownMessageType(other)),
    }
}

fn decode_offer(cursor: &mut Decoder<'_>) -> Result<NetMessage, NetError> {
    let message_type = MSG_OFFER;
    let session_id = cursor.read_u32()?;
    let host_port = cursor.read_u16()?;
    let max_players = cursor.read_u8()?;
    let players = cursor.read_u8()?;
    let host_name = cursor.read_string()?;
    if session_id == 0 {
        return Err(invalid(message_type, "нулевой идентификатор сессии"));
    }
    if host_port == 0 {
        return Err(invalid(message_type, "нулевой порт хоста"));
    }
    if max_players != MAX_PLAYERS {
        return Err(invalid(message_type, "max_players должен быть равен 2"));
    }
    if players == 0 || players > max_players {
        return Err(invalid(message_type, "недопустимое число игроков"));
    }
    Ok(NetMessage::Offer(SessionInfo {
        session_id,
        host_port,
        max_players,
        players,
        host_name,
    }))
}

fn decode_join_request(cursor: &mut Decoder<'_>) -> Result<NetMessage, NetError> {
    let client_nonce = cursor.read_u32()?;
    let name = cursor.read_string()?;
    if client_nonce == 0 {
        return Err(invalid(MSG_JOIN_REQUEST, "нулевой client_nonce"));
    }
    Ok(NetMessage::JoinRequest { client_nonce, name })
}

fn decode_welcome(cursor: &mut Decoder<'_>) -> Result<NetMessage, NetError> {
    let message_type = MSG_WELCOME;
    let slot = cursor.read_u8()?;
    if slot != GUEST_SLOT {
        return Err(NetError::InvalidSlot(slot));
    }
    let session_id = cursor.read_u32()?;
    let token = cursor.read_u32()?;
    let host_tick = cursor.read_u32()?;
    let host_name = cursor.read_string()?;
    if session_id == 0 {
        return Err(invalid(message_type, "нулевой идентификатор сессии"));
    }
    if token == 0 {
        return Err(invalid(message_type, "нулевой токен гостя"));
    }
    Ok(NetMessage::Welcome(WelcomeInfo {
        slot,
        session_id,
        token,
        host_tick,
        host_name,
    }))
}

fn decode_input(sequence: u16, ack: u16, cursor: &mut Decoder<'_>) -> Result<NetMessage, NetError> {
    let message_type = MSG_INPUT;
    if ack != 0 {
        return Err(invalid(message_type, "ack ввода должен быть нулевым"));
    }
    let slot = cursor.read_u8()?;
    if slot != GUEST_SLOT {
        return Err(NetError::InvalidSlot(slot));
    }
    let token = cursor.read_u32()?;
    if token == 0 {
        return Err(invalid(message_type, "нулевой токен гостя"));
    }
    let move_x = cursor.read_f32()?;
    let move_z = cursor.read_f32()?;
    let buttons = cursor.read_u8()?;
    if buttons & !KNOWN_BUTTONS != 0 {
        return Err(invalid(message_type, "неизвестные биты кнопок"));
    }
    let input =
        MoveInput::new(move_x, move_z, buttons & BUTTON_JUMP != 0).map_err(
            |error| match error {
                NetError::NonFiniteFloat => NetError::NonFiniteFloat,
                _ => invalid(message_type, "ось движения вне диапазона -1..=1"),
            },
        )?;
    Ok(NetMessage::Input(PlayerInput {
        sequence,
        slot,
        token,
        input,
    }))
}

fn decode_snapshot(
    sequence: u16,
    ack: u16,
    cursor: &mut Decoder<'_>,
) -> Result<NetMessage, NetError> {
    let message_type = MSG_SNAPSHOT;
    let tick = cursor.read_u32()?;
    if sequence != (tick & 0xFFFF) as u16 {
        return Err(invalid(
            message_type,
            "sequence снапшота не совпадает с тиком",
        ));
    }
    let count = usize::from(cursor.read_u8()?);
    if count == 0 || count > usize::from(MAX_PLAYERS) {
        return Err(invalid(message_type, "недопустимое число игроков"));
    }
    let mut players = Vec::with_capacity(count);
    for index in 0..count {
        let slot = cursor.read_u8()?;
        if slot >= MAX_PLAYERS {
            return Err(NetError::InvalidSlot(slot));
        }
        if slot != HOST_SLOT + index as u8 {
            return Err(invalid(message_type, "слоты должны идти строго 0, 1"));
        }
        let x = cursor.read_f32()?;
        let y = cursor.read_f32()?;
        let z = cursor.read_f32()?;
        let velocity_y = cursor.read_f32()?;
        let yaw = cursor.read_f32()?;
        let flags = cursor.read_u8()?;
        if flags & !0x01 != 0 {
            return Err(invalid(message_type, "неизвестные флаги игрока"));
        }
        players.push(PlayerState {
            slot,
            position: [x, y, z],
            velocity_y,
            yaw,
            grounded: flags & 0x01 != 0,
        });
    }
    Ok(NetMessage::Snapshot(Snapshot {
        tick,
        last_input_seq: ack,
        players,
    }))
}

// ---------------------------------------------------------------------------
// Transport contract and in-memory network
// ---------------------------------------------------------------------------

/// Non-blocking datagram endpoint. Implementations must never block inside
/// `recv_datagram`; they return `Ok(None)` when no datagram is queued.
pub trait NetTransport: Send {
    /// Local bound address (port may be ephemeral and must be discoverable).
    fn local_addr(&self) -> Result<SocketAddr, NetError>;

    /// Send one datagram to `destination`. Broadcast destinations require the transport
    /// to have been configured for broadcast.
    fn send_datagram(&mut self, destination: SocketAddr, data: &[u8]) -> Result<(), NetError>;

    /// Try to receive one datagram into `buffer`. Returns `Ok(Some((len, source)))` or
    /// `Ok(None)` when empty.
    fn recv_datagram(&mut self, buffer: &mut [u8])
        -> Result<Option<(usize, SocketAddr)>, NetError>;

    /// Optional non-blocking housekeeping hook; the default implementation does nothing.
    fn poll(&mut self) -> Result<(), NetError> {
        Ok(())
    }
}

struct HubState {
    next_port: u16,
    queues: BTreeMap<SocketAddr, VecDeque<(SocketAddr, Vec<u8>)>>,
}

/// Deterministic in-process network used by tests and future loopback simulators.
#[derive(Clone)]
pub struct InMemoryNetwork {
    state: Arc<Mutex<HubState>>,
}

impl Default for InMemoryNetwork {
    fn default() -> Self {
        Self::new()
    }
}

fn lock_error() -> NetError {
    NetError::InvalidArgument("внутренняя блокировка in-memory сети отравлена")
}

fn is_broadcast_destination(ip: Ipv4Addr) -> bool {
    ip.is_broadcast() || ip.octets()[3] == 255
}

impl InMemoryNetwork {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(HubState {
                next_port: 40_000,
                queues: BTreeMap::new(),
            })),
        }
    }

    /// Create an endpoint on `127.0.0.1:port`. Port `0` allocates a free ephemeral port.
    pub fn endpoint(&self, port: u16) -> Result<InMemoryTransport, NetError> {
        let mut state = self.state.lock().map_err(|_| lock_error())?;
        let port = if port == 0 {
            let mut chosen = None;
            for _ in 40_000..=60_000 {
                let candidate = state.next_port;
                state.next_port = if candidate >= 60_000 {
                    40_000
                } else {
                    candidate + 1
                };
                let addr = SocketAddr::from(([127, 0, 0, 1], candidate));
                if !state.queues.contains_key(&addr) {
                    chosen = Some(candidate);
                    break;
                }
            }
            chosen.ok_or(NetError::QueueFull {
                what: "свободные порты in-memory сети",
                capacity: 20_001,
            })?
        } else {
            port
        };
        let addr = SocketAddr::from(([127, 0, 0, 1], port));
        if state.queues.contains_key(&addr) {
            return Err(NetError::InvalidAddress(format!(
                "адрес {addr} уже занят в in-memory сети"
            )));
        }
        state.queues.insert(addr, VecDeque::new());
        Ok(InMemoryTransport {
            state: Arc::clone(&self.state),
            addr,
        })
    }

    /// Inject a datagram as if it came from `source` (which need not be an active
    /// endpoint). Delivery to a missing destination succeeds silently like UDP.
    pub fn inject(
        &self,
        source: SocketAddr,
        destination: SocketAddr,
        payload: Vec<u8>,
    ) -> Result<(), NetError> {
        if payload.len() > MAX_DATAGRAM_SIZE {
            return Err(NetError::DatagramTooLarge {
                len: payload.len(),
                max: MAX_DATAGRAM_SIZE,
            });
        }
        let mut state = self.state.lock().map_err(|_| lock_error())?;
        let Some(queue) = state.queues.get_mut(&destination) else {
            return Ok(());
        };
        if queue.len() >= IN_MEMORY_QUEUE_CAPACITY {
            return Err(NetError::QueueFull {
                what: "in-memory сети",
                capacity: IN_MEMORY_QUEUE_CAPACITY,
            });
        }
        queue.push_back((source, payload));
        Ok(())
    }
}

/// One endpoint of an [`InMemoryNetwork`]. Dropping it releases its port.
pub struct InMemoryTransport {
    state: Arc<Mutex<HubState>>,
    addr: SocketAddr,
}

impl Drop for InMemoryTransport {
    fn drop(&mut self) {
        if let Ok(mut state) = self.state.lock() {
            state.queues.remove(&self.addr);
        }
    }
}

impl NetTransport for InMemoryTransport {
    fn local_addr(&self) -> Result<SocketAddr, NetError> {
        Ok(self.addr)
    }

    fn send_datagram(&mut self, destination: SocketAddr, data: &[u8]) -> Result<(), NetError> {
        if data.len() > MAX_DATAGRAM_SIZE {
            return Err(NetError::DatagramTooLarge {
                len: data.len(),
                max: MAX_DATAGRAM_SIZE,
            });
        }
        let SocketAddr::V4(dest) = destination else {
            return Err(NetError::Unsupported("IPv6 UDP в in-memory сети"));
        };
        if dest.port() == 0 {
            return Err(NetError::InvalidAddress(
                "порт назначения не может быть 0".into(),
            ));
        }
        let mut state = self.state.lock().map_err(|_| lock_error())?;
        let targets: Vec<SocketAddr> = if is_broadcast_destination(*dest.ip()) {
            state
                .queues
                .keys()
                .filter(|addr| addr.port() == dest.port() && **addr != self.addr)
                .copied()
                .collect()
        } else if state.queues.contains_key(&destination) && destination != self.addr {
            vec![destination]
        } else {
            Vec::new()
        };
        for target in &targets {
            if let Some(queue) = state.queues.get(target) {
                if queue.len() >= IN_MEMORY_QUEUE_CAPACITY {
                    return Err(NetError::QueueFull {
                        what: "in-memory сети",
                        capacity: IN_MEMORY_QUEUE_CAPACITY,
                    });
                }
            }
        }
        for target in targets {
            if let Some(queue) = state.queues.get_mut(&target) {
                queue.push_back((self.addr, data.to_vec()));
            }
        }
        Ok(())
    }

    fn recv_datagram(
        &mut self,
        buffer: &mut [u8],
    ) -> Result<Option<(usize, SocketAddr)>, NetError> {
        if buffer.is_empty() {
            return Err(NetError::InvalidArgument("пустой буфер приёма"));
        }
        let mut state = self.state.lock().map_err(|_| lock_error())?;
        let Some(queue) = state.queues.get_mut(&self.addr) else {
            return Ok(None);
        };
        let Some((source, payload)) = queue.pop_front() else {
            return Ok(None);
        };
        let len = payload.len().min(buffer.len());
        buffer[..len].copy_from_slice(&payload[..len]);
        Ok(Some((len, source)))
    }
}

// ---------------------------------------------------------------------------
// Session types and helpers
// ---------------------------------------------------------------------------

/// Per-session traffic counters, useful for HUD/logs and deterministic assertions.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SessionStats {
    pub packets_sent: u64,
    pub packets_received: u64,
    pub packets_dropped: u64,
    pub bytes_sent: u64,
    pub bytes_received: u64,
    pub snapshots_sent: u64,
    pub snapshots_received: u64,
    pub stale_snapshots: u64,
    pub inputs_sent: u64,
    pub inputs_processed: u64,
    pub inputs_dropped: u64,
}

/// Session events returned by host/guest poll/advance calls.
#[derive(Clone, Debug, PartialEq)]
pub enum NetEvent {
    /// Guest discovered a host via LAN broadcast probe/offer.
    HostDiscovered {
        address: SocketAddr,
        info: SessionInfo,
    },
    /// Guest handshake completed.
    Joined {
        slot: u8,
        session_id: u32,
        host_name: String,
    },
    /// Guest join/connection was refused with a typed error code.
    Rejected { code: ErrorCode, message: String },
    /// Host accepted a guest.
    GuestJoined { address: SocketAddr, name: String },
    /// Host lost its guest (disconnect, timeout or shutdown).
    GuestDisconnected { reason: DisconnectReason },
    /// Guest lost its host (disconnect or timeout).
    Disconnected { reason: DisconnectReason },
    /// Fresh snapshot received by the guest (stale/duplicate ticks are discarded).
    Snapshot(Snapshot),
}

/// Public view of the currently connected guest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GuestInfo {
    pub address: SocketAddr,
    pub name: String,
}

/// Host configuration. Invalid values are rejected by [`HostSession::new`].
#[derive(Clone, Debug, PartialEq)]
pub struct HostConfig {
    pub host_name: String,
    pub session_id: u32,
    pub guest_token: u32,
    pub timeout_ms: u64,
    pub ping_interval_ms: u64,
    /// Snapshot cadence in ticks: 2 ticks = 30 Hz, 3 ticks = 20 Hz.
    pub snapshot_interval_ticks: u32,
}

impl Default for HostConfig {
    fn default() -> Self {
        Self {
            host_name: "Хозяин".into(),
            session_id: DEFAULT_SESSION_ID,
            guest_token: DEFAULT_GUEST_TOKEN,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            ping_interval_ms: DEFAULT_PING_INTERVAL_MS,
            snapshot_interval_ticks: DEFAULT_SNAPSHOT_INTERVAL_TICKS,
        }
    }
}

impl HostConfig {
    pub fn validate(&self) -> Result<(), NetError> {
        validate_name(&self.host_name).map_err(|_| {
            NetError::InvalidConfig("имя хоста: 1..=64 байт UTF-8 без управляющих символов")
        })?;
        if self.session_id == 0 {
            return Err(NetError::InvalidConfig(
                "идентификатор сессии не может быть 0",
            ));
        }
        if self.guest_token == 0 {
            return Err(NetError::InvalidConfig("токен гостя не может быть 0"));
        }
        if self.timeout_ms == 0 {
            return Err(NetError::InvalidConfig("таймаут должен быть больше 0 мс"));
        }
        if self.ping_interval_ms == 0 {
            return Err(NetError::InvalidConfig(
                "интервал ping должен быть больше 0 мс",
            ));
        }
        if !(2..=3).contains(&self.snapshot_interval_ticks) {
            return Err(NetError::InvalidConfig(
                "интервал снапшотов должен быть 2 или 3 тика (30 или 20 Гц)",
            ));
        }
        Ok(())
    }
}

/// Guest configuration. Invalid values are rejected by the constructors.
#[derive(Clone, Debug, PartialEq)]
pub struct GuestConfig {
    pub guest_name: String,
    pub timeout_ms: u64,
    pub ping_interval_ms: u64,
    pub discovery_interval_ms: u64,
    pub client_nonce: u32,
}

impl Default for GuestConfig {
    fn default() -> Self {
        Self {
            guest_name: "Котёнок".into(),
            timeout_ms: DEFAULT_TIMEOUT_MS,
            ping_interval_ms: DEFAULT_PING_INTERVAL_MS,
            discovery_interval_ms: DEFAULT_DISCOVERY_INTERVAL_MS,
            client_nonce: DEFAULT_CLIENT_NONCE,
        }
    }
}

impl GuestConfig {
    pub fn validate(&self) -> Result<(), NetError> {
        validate_name(&self.guest_name).map_err(|_| {
            NetError::InvalidConfig("имя гостя: 1..=64 байт UTF-8 без управляющих символов")
        })?;
        if self.timeout_ms == 0 {
            return Err(NetError::InvalidConfig("таймаут должен быть больше 0 мс"));
        }
        if self.ping_interval_ms == 0 {
            return Err(NetError::InvalidConfig(
                "интервал ping должен быть больше 0 мс",
            ));
        }
        if self.discovery_interval_ms == 0 {
            return Err(NetError::InvalidConfig(
                "интервал поиска хоста должен быть больше 0 мс",
            ));
        }
        if self.client_nonce == 0 {
            return Err(NetError::InvalidConfig("client_nonce не может быть 0"));
        }
        Ok(())
    }
}

fn spawn_player(slot: u8) -> PlayerState {
    let x = if slot == HOST_SLOT { -1.5 } else { 1.5 };
    PlayerState {
        slot,
        position: [x, 0.0, 0.0],
        velocity_y: 0.0,
        yaw: 0.0,
        grounded: true,
    }
}

fn default_players() -> [PlayerState; 2] {
    [spawn_player(HOST_SLOT), spawn_player(GUEST_SLOT)]
}

/// Wrap-aware "candidate is newer than reference" for 16-bit sequences/ticks.
fn sequence_is_newer(candidate: u16, reference: u16) -> bool {
    let difference = candidate.wrapping_sub(reference);
    difference != 0 && difference < 0x8000
}

/// Wrap-aware "candidate is newer than reference" for 32-bit snapshot ticks.
fn tick_is_newer(candidate: u32, reference: u32) -> bool {
    let difference = candidate.wrapping_sub(reference);
    difference != 0 && difference < 0x8000_0000
}

fn validate_remote_addr(address: SocketAddr) -> Result<(), NetError> {
    match address {
        SocketAddr::V4(v4) => {
            if v4.port() == 0 {
                return Err(NetError::InvalidAddress(
                    "порт удалённого узла не может быть 0".into(),
                ));
            }
            if v4.ip().is_unspecified() {
                return Err(NetError::InvalidAddress(
                    "адрес удалённого узла не может быть 0.0.0.0".into(),
                ));
            }
            Ok(())
        }
        SocketAddr::V6(_) => Err(NetError::Unsupported("IPv6 UDP")),
    }
}

/// Deterministic fixed-step character simulation used by the authoritative host and by
/// client-side prediction (NET-002).
///
/// The step uses [`TICK_SECONDS`] as the internal time base, matching
/// [`HostSession`]. `previous_jump` must persist between ticks for the same player so
/// jump-edge detection remains deterministic.
pub fn simulate_player_step(player: &mut PlayerState, input: MoveInput, previous_jump: &mut bool) {
    simulate_player(player, input, previous_jump);
}

fn simulate_player(player: &mut PlayerState, input: MoveInput, previous_jump: &mut bool) {
    let (speed, jump_speed, radius) = if player.slot == HOST_SLOT {
        (KNIGHT_SPEED, KNIGHT_JUMP_SPEED, KNIGHT_RADIUS)
    } else {
        (KITTEN_SPEED, KITTEN_JUMP_SPEED, KITTEN_RADIUS)
    };
    let mut move_x = input.move_x();
    let mut move_z = input.move_z();
    let length_squared = move_x * move_x + move_z * move_z;
    if length_squared > 1.0 {
        let length = length_squared.sqrt();
        if length > 0.0 {
            move_x /= length;
            move_z /= length;
        }
    }
    let dt = TICK_SECONDS as f32;
    let limit = ARENA_HALF_EXTENT - radius;
    player.position[0] = (player.position[0] + move_x * speed * dt).clamp(-limit, limit);
    player.position[2] = (player.position[2] + move_z * speed * dt).clamp(-limit, limit);
    if move_x != 0.0 || move_z != 0.0 {
        player.yaw = move_x.atan2(move_z);
    }
    let jump_pressed = input.jump() && !*previous_jump;
    *previous_jump = input.jump();
    if jump_pressed && player.grounded {
        player.velocity_y = jump_speed;
        player.grounded = false;
    }
    if player.grounded {
        player.position[1] = 0.0;
        player.velocity_y = 0.0;
    } else {
        player.velocity_y -= GRAVITY * dt;
        player.position[1] += player.velocity_y * dt;
        if player.position[1] <= 0.0 {
            player.position[1] = 0.0;
            player.velocity_y = 0.0;
            player.grounded = true;
        }
    }
}

// ---------------------------------------------------------------------------
// Host session
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HostStatus {
    /// Listening for discovery probes and join requests.
    Listening,
    /// Exactly one guest is connected.
    Connected,
    /// Host was explicitly closed.
    Closed,
}

struct GuestConnection {
    address: SocketAddr,
    name: String,
    token: u32,
}

/// Authoritative host session: one local Knight (slot 0) and at most one remote Kitten
/// (slot 1). Runs a fixed 60 Hz simulation driven by externally supplied time.
pub struct HostSession<T: NetTransport> {
    transport: T,
    local_addr: SocketAddr,
    config: HostConfig,
    status: HostStatus,
    guest: Option<GuestConnection>,
    players: [PlayerState; 2],
    previous_jump: [bool; 2],
    host_input: MoveInput,
    guest_input: MoveInput,
    guest_queue: VecDeque<PlayerInput>,
    remote_last_received_seq: Option<u16>,
    last_processed_input_seq: u16,
    tick: u32,
    pending_ping: Option<(u32, u64)>,
    next_ping_nonce: u32,
    last_ping_ms: Option<u64>,
    last_activity_ms: Option<u64>,
    rtt_ms: Option<u32>,
    accumulator: f64,
    stats: SessionStats,
}

impl<T: NetTransport> HostSession<T> {
    pub fn new(transport: T, config: HostConfig) -> Result<Self, NetError> {
        config.validate()?;
        let local_addr = transport.local_addr()?;
        Ok(Self {
            transport,
            local_addr,
            config,
            status: HostStatus::Listening,
            guest: None,
            players: default_players(),
            previous_jump: [false; 2],
            host_input: MoveInput::NEUTRAL,
            guest_input: MoveInput::NEUTRAL,
            guest_queue: VecDeque::new(),
            remote_last_received_seq: None,
            last_processed_input_seq: 0,
            tick: 0,
            pending_ping: None,
            next_ping_nonce: 1,
            last_ping_ms: None,
            last_activity_ms: None,
            rtt_ms: None,
            accumulator: 0.0,
            stats: SessionStats::default(),
        })
    }

    #[must_use]
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    #[must_use]
    pub fn status(&self) -> HostStatus {
        self.status
    }

    #[must_use]
    pub fn config(&self) -> &HostConfig {
        &self.config
    }

    #[must_use]
    pub fn guest(&self) -> Option<GuestInfo> {
        self.guest.as_ref().map(|guest| GuestInfo {
            address: guest.address,
            name: guest.name.clone(),
        })
    }

    #[must_use]
    pub fn players(&self) -> &[PlayerState] {
        &self.players
    }

    #[must_use]
    pub fn player(&self, slot: u8) -> Option<&PlayerState> {
        self.players.get(usize::from(slot))
    }

    #[must_use]
    pub fn tick(&self) -> u32 {
        self.tick
    }

    #[must_use]
    pub fn last_processed_input_seq(&self) -> u16 {
        self.last_processed_input_seq
    }

    #[must_use]
    pub fn rtt_ms(&self) -> Option<u32> {
        self.rtt_ms
    }

    #[must_use]
    pub fn stats(&self) -> SessionStats {
        self.stats
    }

    /// Set the local host (Knight) input applied on every subsequent tick.
    pub fn set_host_input(&mut self, input: MoveInput) {
        self.host_input = input;
    }

    fn send_packet(
        &mut self,
        address: SocketAddr,
        flags: u8,
        message: NetMessage,
    ) -> Result<(), NetError> {
        let bytes = Packet { flags, message }.encode()?;
        self.transport.send_datagram(address, &bytes)?;
        self.stats.packets_sent += 1;
        self.stats.bytes_sent += bytes.len() as u64;
        Ok(())
    }

    fn welcome_message(&self) -> NetMessage {
        NetMessage::Welcome(WelcomeInfo {
            slot: GUEST_SLOT,
            session_id: self.config.session_id,
            token: self.config.guest_token,
            host_tick: self.tick,
            host_name: self.config.host_name.clone(),
        })
    }

    fn reset_guest_state(&mut self) {
        self.players[usize::from(GUEST_SLOT)] = spawn_player(GUEST_SLOT);
        self.previous_jump[usize::from(GUEST_SLOT)] = false;
        self.guest_input = MoveInput::NEUTRAL;
        self.guest_queue.clear();
        self.remote_last_received_seq = None;
        self.last_processed_input_seq = 0;
        self.pending_ping = None;
        self.last_ping_ms = None;
        self.rtt_ms = None;
    }

    /// Drop the current guest, optionally notifying it, and return to `Listening`.
    /// Notification is sent before local state changes so a send error leaves the
    /// session consistent.
    fn drop_guest(
        &mut self,
        reason: DisconnectReason,
        notify: bool,
        events: &mut Vec<NetEvent>,
    ) -> Result<(), NetError> {
        if let Some(guest) = self.guest.as_ref() {
            let address = guest.address;
            if notify {
                self.send_packet(address, 0, NetMessage::Disconnect { reason })?;
            }
        }
        self.guest = None;
        self.status = HostStatus::Listening;
        self.reset_guest_state();
        events.push(NetEvent::GuestDisconnected { reason });
        Ok(())
    }

    fn is_connected_peer(&self, source: SocketAddr) -> bool {
        self.status == HostStatus::Connected
            && self
                .guest
                .as_ref()
                .is_some_and(|guest| guest.address == source)
    }

    fn handle_discover(&mut self, source: SocketAddr) -> Result<(), NetError> {
        if self.status == HostStatus::Closed {
            return Ok(());
        }
        let players = if self.status == HostStatus::Connected {
            2
        } else {
            1
        };
        let info = SessionInfo {
            session_id: self.config.session_id,
            host_port: self.local_addr.port(),
            max_players: MAX_PLAYERS,
            players,
            host_name: self.config.host_name.clone(),
        };
        self.send_packet(source, 0, NetMessage::Offer(info))
    }

    fn handle_join_request(
        &mut self,
        source: SocketAddr,
        name: String,
        now_ms: u64,
        events: &mut Vec<NetEvent>,
    ) -> Result<(), NetError> {
        if self.status == HostStatus::Closed {
            return Ok(());
        }
        if let Some(guest) = self.guest.as_ref() {
            if guest.address == source {
                let welcome = self.welcome_message();
                return self.send_packet(source, 0, welcome);
            }
            return self.send_packet(
                source,
                0,
                NetMessage::Error {
                    code: ErrorCode::SessionFull,
                    message: "сессия заполнена: максимум 2 игрока".into(),
                },
            );
        }
        let welcome = self.welcome_message();
        self.send_packet(source, 0, welcome)?;
        self.reset_guest_state();
        self.guest = Some(GuestConnection {
            address: source,
            name: name.clone(),
            token: self.config.guest_token,
        });
        self.status = HostStatus::Connected;
        self.last_activity_ms = Some(now_ms);
        // First ping is scheduled one interval after the handshake.
        self.last_ping_ms = Some(now_ms);
        events.push(NetEvent::GuestJoined {
            address: source,
            name,
        });
        Ok(())
    }

    fn handle_input(&mut self, source: SocketAddr, input: PlayerInput, now_ms: u64) {
        let valid_peer = self
            .guest
            .as_ref()
            .is_some_and(|guest| guest.address == source && guest.token == input.token);
        if self.status != HostStatus::Connected || !valid_peer || input.slot != GUEST_SLOT {
            self.stats.packets_dropped += 1;
            self.stats.inputs_dropped += 1;
            return;
        }
        self.last_activity_ms = Some(now_ms);
        if let Some(last) = self.remote_last_received_seq {
            if !sequence_is_newer(input.sequence, last) {
                self.stats.inputs_dropped += 1;
                return;
            }
        }
        if self.guest_queue.len() >= MAX_INPUT_QUEUE {
            self.guest_queue.pop_front();
            self.stats.inputs_dropped += 1;
        }
        self.remote_last_received_seq = Some(input.sequence);
        self.guest_queue.push_back(input);
    }

    fn handle_ping(&mut self, source: SocketAddr, nonce: u32, now_ms: u64) -> Result<(), NetError> {
        if !self.is_connected_peer(source) {
            return Ok(());
        }
        self.last_activity_ms = Some(now_ms);
        self.send_packet(source, 0, NetMessage::Pong { nonce })
    }

    fn handle_pong(&mut self, source: SocketAddr, nonce: u32, now_ms: u64) {
        if !self.is_connected_peer(source) {
            return;
        }
        self.last_activity_ms = Some(now_ms);
        if let Some((pending_nonce, sent_ms)) = self.pending_ping {
            if pending_nonce == nonce && now_ms >= sent_ms {
                self.rtt_ms = Some(u32::try_from(now_ms - sent_ms).unwrap_or(u32::MAX));
                self.pending_ping = None;
            }
        }
    }

    fn handle_packet(
        &mut self,
        packet: Packet,
        source: SocketAddr,
        now_ms: u64,
        events: &mut Vec<NetEvent>,
    ) -> Result<(), NetError> {
        match packet.message {
            NetMessage::Discover { .. } => self.handle_discover(source),
            NetMessage::JoinRequest { name, .. } => {
                self.handle_join_request(source, name, now_ms, events)
            }
            NetMessage::Input(input) => {
                self.handle_input(source, input, now_ms);
                Ok(())
            }
            NetMessage::Ping { nonce } => self.handle_ping(source, nonce, now_ms),
            NetMessage::Pong { nonce } => {
                self.handle_pong(source, nonce, now_ms);
                Ok(())
            }
            NetMessage::Disconnect { reason } => {
                if self.is_connected_peer(source) {
                    self.drop_guest(reason, false, events)?;
                }
                Ok(())
            }
            _ => {
                self.stats.packets_dropped += 1;
                Ok(())
            }
        }
    }

    fn maybe_schedule_ping(
        &mut self,
        now_ms: u64,
        events: &mut Vec<NetEvent>,
    ) -> Result<(), NetError> {
        let _ = events;
        if self.status != HostStatus::Connected {
            return Ok(());
        }
        let Some(address) = self.guest.as_ref().map(|guest| guest.address) else {
            return Ok(());
        };
        let due = match self.last_ping_ms {
            None => true,
            Some(last) => now_ms.saturating_sub(last) >= self.config.ping_interval_ms,
        };
        if !due {
            return Ok(());
        }
        let nonce = self.next_ping_nonce;
        self.next_ping_nonce = self.next_ping_nonce.wrapping_add(1).max(1);
        self.send_packet(address, 0, NetMessage::Ping { nonce })?;
        self.pending_ping = Some((nonce, now_ms));
        self.last_ping_ms = Some(now_ms);
        Ok(())
    }

    /// Drain incoming datagrams, apply timeouts/ping scheduling using `now_ms`, and
    /// return session events. Processes at most [`MAX_DATAGRAMS_PER_POLL`] datagrams.
    pub fn poll_network(&mut self, now_ms: u64) -> Result<Vec<NetEvent>, NetError> {
        let mut events = Vec::new();
        if self.status == HostStatus::Closed {
            return Ok(events);
        }
        if self.last_activity_ms.is_none() {
            self.last_activity_ms = Some(now_ms);
        }
        let mut buffer = [0_u8; MAX_PACKET_SIZE + 1];
        for _ in 0..MAX_DATAGRAMS_PER_POLL {
            let received = match self.transport.recv_datagram(&mut buffer) {
                Ok(Some(value)) => value,
                Ok(None) => break,
                Err(NetError::DatagramTooLarge { .. } | NetError::DatagramTruncated { .. }) => {
                    self.stats.packets_dropped += 1;
                    continue;
                }
                Err(error) => return Err(error),
            };
            let (len, source) = received;
            self.stats.packets_received += 1;
            self.stats.bytes_received += len as u64;
            let bytes = &buffer[..len.min(buffer.len())];
            match Packet::decode(bytes) {
                Ok(packet) => {
                    self.handle_packet(packet, source, now_ms, &mut events)?;
                }
                Err(NetError::UnsupportedVersion { .. }) => {
                    self.stats.packets_dropped += 1;
                    if self.status != HostStatus::Closed {
                        self.send_packet(
                            source,
                            0,
                            NetMessage::Error {
                                code: ErrorCode::VersionMismatch,
                                message: "неподдерживаемая версия протокола".into(),
                            },
                        )?;
                    }
                }
                Err(_) => {
                    self.stats.packets_dropped += 1;
                }
            }
        }
        if self.status == HostStatus::Connected {
            let timed_out = match (self.guest.as_ref(), self.last_activity_ms) {
                (Some(_), Some(last)) => now_ms.saturating_sub(last) >= self.config.timeout_ms,
                _ => false,
            };
            if timed_out {
                self.drop_guest(DisconnectReason::Timeout, true, &mut events)?;
            }
        }
        self.maybe_schedule_ping(now_ms, &mut events)?;
        Ok(events)
    }

    /// Run one fixed simulation tick (1/60 s): apply local input and at most one queued
    /// guest input (the latest applied input is reused while the queue is empty), step
    /// gravity/jump/arena bounds, and send a snapshot on the configured cadence.
    pub fn step_tick(&mut self) -> Result<(), NetError> {
        if self.status == HostStatus::Closed {
            return Ok(());
        }
        self.tick = self.tick.wrapping_add(1);
        let host_slot = usize::from(HOST_SLOT);
        let host_input = self.host_input;
        {
            let player = &mut self.players[host_slot];
            let previous_jump = &mut self.previous_jump[host_slot];
            simulate_player(player, host_input, previous_jump);
        }
        if self.status != HostStatus::Connected || self.guest.is_none() {
            return Ok(());
        }
        let guest_slot = usize::from(GUEST_SLOT);
        if let Some(input) = self.guest_queue.pop_front() {
            self.guest_input = input.input;
            self.last_processed_input_seq = input.sequence;
            self.stats.inputs_processed += 1;
        }
        let guest_input = self.guest_input;
        {
            let player = &mut self.players[guest_slot];
            let previous_jump = &mut self.previous_jump[guest_slot];
            simulate_player(player, guest_input, previous_jump);
        }
        if self.tick % self.config.snapshot_interval_ticks == 0 {
            let Some(address) = self.guest.as_ref().map(|guest| guest.address) else {
                return Ok(());
            };
            let snapshot = Snapshot {
                tick: self.tick,
                last_input_seq: self.last_processed_input_seq,
                players: vec![self.players[0], self.players[1]],
            };
            self.send_packet(address, 0, NetMessage::Snapshot(snapshot))?;
            self.stats.snapshots_sent += 1;
        }
        Ok(())
    }

    /// Poll the network and advance the simulation by `delta_seconds` using a fixed
    /// 60 Hz accumulator (clamped to [`MAX_FRAME_DELTA`], at most [`MAX_SUBSTEPS`]).
    pub fn advance(&mut self, delta_seconds: f64, now_ms: u64) -> Result<Vec<NetEvent>, NetError> {
        if !delta_seconds.is_finite() || delta_seconds < 0.0 {
            return Err(NetError::InvalidDelta);
        }
        let mut events = self.poll_network(now_ms)?;
        self.accumulator += delta_seconds.min(MAX_FRAME_DELTA);
        let mut steps = 0_u32;
        while self.accumulator + 1.0e-9 >= TICK_SECONDS && steps < MAX_SUBSTEPS {
            self.accumulator -= TICK_SECONDS;
            if self.accumulator < 0.0 {
                self.accumulator = 0.0;
            }
            self.step_tick()?;
            steps += 1;
        }
        if steps >= MAX_SUBSTEPS {
            self.accumulator = 0.0;
        }
        Ok(std::mem::take(&mut events))
    }

    /// Close the host: notify a connected guest (best effort is reported as an error
    /// while local state still closes) and stop accepting/simulating.
    pub fn close(&mut self, reason: DisconnectReason) -> Result<(), NetError> {
        let notify = if let Some(guest) = self.guest.take() {
            self.status = HostStatus::Closed;
            self.send_packet(guest.address, 0, NetMessage::Disconnect { reason })
        } else {
            self.status = HostStatus::Closed;
            Ok(())
        };
        self.reset_guest_state();
        notify
    }
}

// ---------------------------------------------------------------------------
// Guest session
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GuestStatus {
    /// Sending LAN probes and waiting for an `Offer`.
    Discovering,
    /// `JoinRequest` sent, waiting for `Welcome`/`Error`/`Disconnect`.
    Joining,
    /// Handshake complete; inputs flow to the host and snapshots return.
    Connected,
    /// Terminal state after rejection, timeout, close or protocol failure.
    Disconnected,
}

/// Guest session: discovers or connects to a host, performs the version-checked
/// handshake and exchanges sequenced inputs for authoritative snapshots.
pub struct GuestSession<T: NetTransport> {
    transport: T,
    local_addr: SocketAddr,
    config: GuestConfig,
    status: GuestStatus,
    host_addr: Option<SocketAddr>,
    discovery_port: u16,
    session_info: Option<SessionInfo>,
    session_id: Option<u32>,
    token: Option<u32>,
    slot: Option<u8>,
    host_name: Option<String>,
    local_input: MoveInput,
    send_sequence: u16,
    last_snapshot_tick: Option<u32>,
    latest_snapshot: Option<Snapshot>,
    pending_ping: Option<(u32, u64)>,
    next_ping_nonce: u32,
    last_ping_ms: Option<u64>,
    rtt_ms: Option<u32>,
    last_activity_ms: Option<u64>,
    last_probe_ms: Option<u64>,
    accumulator: f64,
    stats: SessionStats,
}

impl<T: NetTransport> GuestSession<T> {
    /// Direct connection to `host_addr`; sends `JoinRequest` immediately.
    pub fn connect_direct(
        transport: T,
        host_addr: SocketAddr,
        config: GuestConfig,
    ) -> Result<Self, NetError> {
        config.validate()?;
        validate_remote_addr(host_addr)?;
        let local_addr = transport.local_addr()?;
        let mut session = Self::new_internal(
            transport,
            local_addr,
            config,
            GuestStatus::Joining,
            Some(host_addr),
            host_addr.port(),
        );
        let join = NetMessage::JoinRequest {
            client_nonce: session.config.client_nonce,
            name: session.config.guest_name.clone(),
        };
        session.send_packet(host_addr, 0, join)?;
        Ok(session)
    }

    /// LAN discovery mode: broadcasts a `Discover` probe on `port` and also probes
    /// loopback so host and guest can be verified on one machine.
    pub fn discover_lan(transport: T, port: u16, config: GuestConfig) -> Result<Self, NetError> {
        config.validate()?;
        if port == 0 {
            return Err(NetError::InvalidAddress(
                "порт обнаружения не может быть 0".into(),
            ));
        }
        let local_addr = transport.local_addr()?;
        let mut session = Self::new_internal(
            transport,
            local_addr,
            config,
            GuestStatus::Discovering,
            None,
            port,
        );
        session.send_discovery_probes()?;
        Ok(session)
    }

    fn new_internal(
        transport: T,
        local_addr: SocketAddr,
        config: GuestConfig,
        status: GuestStatus,
        host_addr: Option<SocketAddr>,
        discovery_port: u16,
    ) -> Self {
        Self {
            transport,
            local_addr,
            config,
            status,
            host_addr,
            discovery_port,
            session_info: None,
            session_id: None,
            token: None,
            slot: None,
            host_name: None,
            local_input: MoveInput::NEUTRAL,
            send_sequence: 0,
            last_snapshot_tick: None,
            latest_snapshot: None,
            pending_ping: None,
            next_ping_nonce: 1,
            last_ping_ms: None,
            rtt_ms: None,
            last_activity_ms: None,
            last_probe_ms: None,
            accumulator: 0.0,
            stats: SessionStats::default(),
        }
    }

    #[must_use]
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    #[must_use]
    pub fn status(&self) -> GuestStatus {
        self.status
    }

    #[must_use]
    pub fn config(&self) -> &GuestConfig {
        &self.config
    }

    #[must_use]
    pub fn host_addr(&self) -> Option<SocketAddr> {
        self.host_addr
    }

    #[must_use]
    pub fn session_info(&self) -> Option<&SessionInfo> {
        self.session_info.as_ref()
    }

    #[must_use]
    pub fn slot(&self) -> Option<u8> {
        self.slot
    }

    #[must_use]
    pub fn session_id(&self) -> Option<u32> {
        self.session_id
    }

    #[must_use]
    pub fn latest_snapshot(&self) -> Option<&Snapshot> {
        self.latest_snapshot.as_ref()
    }

    #[must_use]
    pub fn last_snapshot_tick(&self) -> Option<u32> {
        self.last_snapshot_tick
    }

    #[must_use]
    pub fn send_sequence(&self) -> u16 {
        self.send_sequence
    }

    #[must_use]
    pub fn rtt_ms(&self) -> Option<u32> {
        self.rtt_ms
    }

    #[must_use]
    pub fn stats(&self) -> SessionStats {
        self.stats
    }

    /// Set the local guest (Kitten) input sent on every subsequent tick.
    pub fn set_local_input(&mut self, input: MoveInput) {
        self.local_input = input;
    }

    fn send_packet(
        &mut self,
        address: SocketAddr,
        flags: u8,
        message: NetMessage,
    ) -> Result<(), NetError> {
        let bytes = Packet { flags, message }.encode()?;
        self.transport.send_datagram(address, &bytes)?;
        self.stats.packets_sent += 1;
        self.stats.bytes_sent += bytes.len() as u64;
        Ok(())
    }

    fn send_discovery_probes(&mut self) -> Result<(), NetError> {
        let probe = NetMessage::Discover {
            probe_id: self.config.client_nonce,
        };
        let broadcast = SocketAddr::from((BROADCAST_PROBE_IPV4, self.discovery_port));
        let loopback = SocketAddr::from(([127, 0, 0, 1], self.discovery_port));
        let broadcast_result = self.send_packet(broadcast, FLAG_BROADCAST, probe.clone());
        let loopback_result = self.send_packet(loopback, 0, probe);
        match (broadcast_result, loopback_result) {
            (Ok(()), _) | (Err(_), Ok(())) => Ok(()),
            (Err(error), Err(_)) => Err(error),
        }
    }

    fn send_join_request(&mut self, address: SocketAddr) -> Result<(), NetError> {
        let join = NetMessage::JoinRequest {
            client_nonce: self.config.client_nonce,
            name: self.config.guest_name.clone(),
        };
        self.send_packet(address, 0, join)
    }

    fn disconnect_locally(&mut self, reason: DisconnectReason, events: &mut Vec<NetEvent>) {
        self.status = GuestStatus::Disconnected;
        self.pending_ping = None;
        self.last_ping_ms = None;
        events.push(NetEvent::Disconnected { reason });
    }

    fn handle_discovering(
        &mut self,
        message: NetMessage,
        source: SocketAddr,
        now_ms: u64,
        events: &mut Vec<NetEvent>,
    ) -> Result<(), NetError> {
        let NetMessage::Offer(info) = message else {
            return Ok(());
        };
        if info.host_port != source.port() {
            self.stats.packets_dropped += 1;
            return Ok(());
        }
        // Send JoinRequest before committing state so a send failure keeps discovery
        // retryable.
        self.send_join_request(source)?;
        self.host_addr = Some(source);
        self.session_info = Some(info.clone());
        self.status = GuestStatus::Joining;
        self.last_activity_ms = Some(now_ms);
        events.push(NetEvent::HostDiscovered {
            address: source,
            info,
        });
        Ok(())
    }

    fn handle_joining(
        &mut self,
        message: NetMessage,
        now_ms: u64,
        events: &mut Vec<NetEvent>,
    ) -> Result<(), NetError> {
        match message {
            NetMessage::Welcome(info) => {
                self.status = GuestStatus::Connected;
                self.slot = Some(info.slot);
                self.session_id = Some(info.session_id);
                self.token = Some(info.token);
                self.host_name = Some(info.host_name.clone());
                self.last_activity_ms = Some(now_ms);
                // First ping is scheduled one interval after the handshake.
                self.last_ping_ms = Some(now_ms);
                self.pending_ping = None;
                self.rtt_ms = None;
                self.send_sequence = 0;
                self.last_snapshot_tick = None;
                self.latest_snapshot = None;
                events.push(NetEvent::Joined {
                    slot: info.slot,
                    session_id: info.session_id,
                    host_name: info.host_name,
                });
                Ok(())
            }
            NetMessage::Error { code, message } => {
                self.status = GuestStatus::Disconnected;
                self.pending_ping = None;
                events.push(NetEvent::Rejected { code, message });
                Ok(())
            }
            NetMessage::Disconnect { reason } => {
                self.disconnect_locally(reason, events);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn handle_connected(
        &mut self,
        message: NetMessage,
        source: SocketAddr,
        now_ms: u64,
        events: &mut Vec<NetEvent>,
    ) -> Result<(), NetError> {
        match message {
            NetMessage::Snapshot(snapshot) => {
                self.last_activity_ms = Some(now_ms);
                if let Some(last_tick) = self.last_snapshot_tick {
                    if !tick_is_newer(snapshot.tick, last_tick) {
                        self.stats.stale_snapshots += 1;
                        return Ok(());
                    }
                }
                self.last_snapshot_tick = Some(snapshot.tick);
                self.stats.snapshots_received += 1;
                self.latest_snapshot = Some(snapshot.clone());
                events.push(NetEvent::Snapshot(snapshot));
                Ok(())
            }
            NetMessage::Ping { nonce } => {
                self.last_activity_ms = Some(now_ms);
                self.send_packet(source, 0, NetMessage::Pong { nonce })
            }
            NetMessage::Pong { nonce } => {
                self.last_activity_ms = Some(now_ms);
                if let Some((pending_nonce, sent_ms)) = self.pending_ping {
                    if pending_nonce == nonce && now_ms >= sent_ms {
                        self.rtt_ms = Some(u32::try_from(now_ms - sent_ms).unwrap_or(u32::MAX));
                        self.pending_ping = None;
                    }
                }
                Ok(())
            }
            NetMessage::Welcome(_) => {
                // Duplicate welcome after a retransmitted JoinRequest: keep the
                // established connection and refresh liveness.
                self.last_activity_ms = Some(now_ms);
                Ok(())
            }
            NetMessage::Disconnect { reason } => {
                self.disconnect_locally(reason, events);
                Ok(())
            }
            NetMessage::Error { code, message } => {
                self.status = GuestStatus::Disconnected;
                self.pending_ping = None;
                events.push(NetEvent::Rejected { code, message });
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn handle_packet(
        &mut self,
        packet: Packet,
        source: SocketAddr,
        now_ms: u64,
        events: &mut Vec<NetEvent>,
    ) -> Result<(), NetError> {
        match self.status {
            GuestStatus::Discovering => {
                self.handle_discovering(packet.message, source, now_ms, events)
            }
            GuestStatus::Joining => {
                if self.host_addr != Some(source) {
                    return Ok(());
                }
                self.handle_joining(packet.message, now_ms, events)
            }
            GuestStatus::Connected => {
                if self.host_addr != Some(source) {
                    return Ok(());
                }
                self.handle_connected(packet.message, source, now_ms, events)
            }
            GuestStatus::Disconnected => Ok(()),
        }
    }

    fn maybe_schedule_ping(&mut self, now_ms: u64) -> Result<(), NetError> {
        if self.status != GuestStatus::Connected {
            return Ok(());
        }
        let Some(address) = self.host_addr else {
            return Ok(());
        };
        let due = match self.last_ping_ms {
            None => true,
            Some(last) => now_ms.saturating_sub(last) >= self.config.ping_interval_ms,
        };
        if !due {
            return Ok(());
        }
        let nonce = self.next_ping_nonce;
        self.next_ping_nonce = self.next_ping_nonce.wrapping_add(1).max(1);
        self.send_packet(address, 0, NetMessage::Ping { nonce })?;
        self.pending_ping = Some((nonce, now_ms));
        self.last_ping_ms = Some(now_ms);
        Ok(())
    }

    /// Drain incoming datagrams, handle discovery/timeout/ping using `now_ms`, and return
    /// session events. Processes at most [`MAX_DATAGRAMS_PER_POLL`] datagrams.
    pub fn poll_network(&mut self, now_ms: u64) -> Result<Vec<NetEvent>, NetError> {
        let mut events = Vec::new();
        if self.status == GuestStatus::Disconnected {
            return Ok(events);
        }
        if self.status != GuestStatus::Discovering && self.last_activity_ms.is_none() {
            self.last_activity_ms = Some(now_ms);
        }
        if self.status == GuestStatus::Discovering && self.last_probe_ms.is_none() {
            self.last_probe_ms = Some(now_ms);
        }
        let mut buffer = [0_u8; MAX_PACKET_SIZE + 1];
        for _ in 0..MAX_DATAGRAMS_PER_POLL {
            let received = match self.transport.recv_datagram(&mut buffer) {
                Ok(Some(value)) => value,
                Ok(None) => break,
                Err(NetError::DatagramTooLarge { .. } | NetError::DatagramTruncated { .. }) => {
                    self.stats.packets_dropped += 1;
                    continue;
                }
                Err(error) => return Err(error),
            };
            let (len, source) = received;
            self.stats.packets_received += 1;
            self.stats.bytes_received += len as u64;
            let bytes = &buffer[..len.min(buffer.len())];
            match Packet::decode(bytes) {
                Ok(packet) => {
                    self.handle_packet(packet, source, now_ms, &mut events)?;
                }
                Err(NetError::UnsupportedVersion { .. }) => {
                    self.stats.packets_dropped += 1;
                    let from_host =
                        self.status == GuestStatus::Joining && self.host_addr == Some(source);
                    if from_host {
                        self.disconnect_locally(DisconnectReason::VersionMismatch, &mut events);
                    }
                }
                Err(_) => {
                    self.stats.packets_dropped += 1;
                }
            }
        }
        if self.status == GuestStatus::Discovering {
            let due = match self.last_probe_ms {
                None => true,
                Some(last) => now_ms.saturating_sub(last) >= self.config.discovery_interval_ms,
            };
            if due {
                self.send_discovery_probes()?;
                self.last_probe_ms = Some(now_ms);
            }
        }
        if matches!(self.status, GuestStatus::Joining | GuestStatus::Connected) {
            let timed_out = match self.last_activity_ms {
                Some(last) => now_ms.saturating_sub(last) >= self.config.timeout_ms,
                None => false,
            };
            if timed_out {
                self.disconnect_locally(DisconnectReason::Timeout, &mut events);
            }
        }
        self.maybe_schedule_ping(now_ms)?;
        Ok(events)
    }

    /// Send one sequenced `Input` message for the current local input when connected.
    /// Each call advances the input sequence by one (wrapping).
    pub fn step_tick(&mut self) -> Result<(), NetError> {
        if self.status != GuestStatus::Connected {
            return Ok(());
        }
        let (Some(address), Some(token)) = (self.host_addr, self.token) else {
            return Ok(());
        };
        self.send_sequence = self.send_sequence.wrapping_add(1);
        let message = NetMessage::Input(PlayerInput {
            sequence: self.send_sequence,
            slot: GUEST_SLOT,
            token,
            input: self.local_input,
        });
        self.send_packet(address, 0, message)?;
        self.stats.inputs_sent += 1;
        Ok(())
    }

    /// Poll the network and advance the 60 Hz input-send accumulator by `delta_seconds`.
    pub fn advance(&mut self, delta_seconds: f64, now_ms: u64) -> Result<Vec<NetEvent>, NetError> {
        if !delta_seconds.is_finite() || delta_seconds < 0.0 {
            return Err(NetError::InvalidDelta);
        }
        let events = self.poll_network(now_ms)?;
        self.accumulator += delta_seconds.min(MAX_FRAME_DELTA);
        let mut steps = 0_u32;
        while self.accumulator + 1.0e-9 >= TICK_SECONDS && steps < MAX_SUBSTEPS {
            self.accumulator -= TICK_SECONDS;
            if self.accumulator < 0.0 {
                self.accumulator = 0.0;
            }
            self.step_tick()?;
            steps += 1;
        }
        if steps >= MAX_SUBSTEPS {
            self.accumulator = 0.0;
        }
        Ok(events)
    }

    /// Send `Disconnect` when connected/joining and move to `Disconnected`.
    pub fn close(&mut self, reason: DisconnectReason) -> Result<(), NetError> {
        let was_active = matches!(self.status, GuestStatus::Joining | GuestStatus::Connected);
        self.status = GuestStatus::Disconnected;
        self.pending_ping = None;
        self.last_ping_ms = None;
        if !was_active {
            return Ok(());
        }
        let Some(address) = self.host_addr else {
            return Ok(());
        };
        self.send_packet(address, 0, NetMessage::Disconnect { reason })
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn host_info() -> SessionInfo {
        SessionInfo {
            session_id: DEFAULT_SESSION_ID,
            host_port: DEFAULT_PORT,
            max_players: MAX_PLAYERS,
            players: 1,
            host_name: "Хозяин".into(),
        }
    }

    fn welcome_info() -> WelcomeInfo {
        WelcomeInfo {
            slot: GUEST_SLOT,
            session_id: DEFAULT_SESSION_ID,
            token: DEFAULT_GUEST_TOKEN,
            host_tick: 42,
            host_name: "Хозяин".into(),
        }
    }

    fn sample_input() -> MoveInput {
        MoveInput::new(0.5, -0.25, true).expect("валидный ввод")
    }

    fn sample_snapshot_two_players() -> Snapshot {
        Snapshot {
            tick: 0x0001_0002,
            last_input_seq: 77,
            players: vec![
                PlayerState {
                    slot: 0,
                    position: [-1.5, 0.0, 0.0],
                    velocity_y: 0.0,
                    yaw: 0.0,
                    grounded: true,
                },
                PlayerState {
                    slot: 1,
                    position: [1.5, 0.75, -2.25],
                    velocity_y: 1.125,
                    yaw: -0.5,
                    grounded: false,
                },
            ],
        }
    }

    fn sample_messages() -> Vec<NetMessage> {
        vec![
            NetMessage::Discover {
                probe_id: 0xDEAD_BEEF,
            },
            NetMessage::Offer(host_info()),
            NetMessage::JoinRequest {
                client_nonce: DEFAULT_CLIENT_NONCE,
                name: "Котёнок".into(),
            },
            NetMessage::Welcome(welcome_info()),
            NetMessage::Input(PlayerInput {
                sequence: 1234,
                slot: GUEST_SLOT,
                token: DEFAULT_GUEST_TOKEN,
                input: sample_input(),
            }),
            NetMessage::Snapshot(sample_snapshot_two_players()),
            NetMessage::Snapshot(Snapshot {
                tick: 0,
                last_input_seq: 0,
                players: vec![PlayerState {
                    slot: 0,
                    position: [0.0, 0.0, 0.0],
                    velocity_y: 0.0,
                    yaw: 0.0,
                    grounded: true,
                }],
            }),
            NetMessage::Ping { nonce: 9 },
            NetMessage::Pong { nonce: 9 },
            NetMessage::Disconnect {
                reason: DisconnectReason::Timeout,
            },
            NetMessage::Error {
                code: ErrorCode::SessionFull,
                message: "сессия заполнена: максимум 2 игрока".into(),
            },
        ]
    }

    fn decoded(bytes: &[u8]) -> Packet {
        Packet::decode(bytes).expect("пакет должен декодироваться")
    }

    fn raw_packet(message_type: u8, flags: u8, sequence: u16, ack: u16, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&PROTOCOL_MAGIC);
        out.extend_from_slice(&PROTOCOL_VERSION.to_be_bytes());
        out.push(message_type);
        out.push(flags);
        out.extend_from_slice(&sequence.to_be_bytes());
        out.extend_from_slice(&ack.to_be_bytes());
        out.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        out.extend_from_slice(payload);
        out
    }

    // ----- Protocol tests -----

    #[test]
    fn protocol_round_trips_every_message_deterministically() {
        for message in sample_messages() {
            let packet = Packet { flags: 0, message };
            let first = packet.encode().expect("кодирование");
            let second = packet.encode().expect("повторное кодирование");
            assert_eq!(first, second, "кодирование должно быть детерминированным");
            assert_eq!(&first[..4], b"3NET");
            assert_eq!(u16::from_be_bytes([first[4], first[5]]), PROTOCOL_VERSION);
            assert_eq!(
                usize::from(u16::from_be_bytes([first[12], first[13]])),
                first.len() - HEADER_SIZE
            );
            let restored = decoded(&first);
            assert_eq!(restored, packet);
            assert_eq!(restored.encode().expect("перекодирование"), first);
        }
    }

    #[test]
    fn protocol_header_fields_are_big_endian_and_derived() {
        let packet = Packet {
            flags: FLAG_RELIABLE,
            message: NetMessage::Input(PlayerInput {
                sequence: 0x1234,
                slot: GUEST_SLOT,
                token: DEFAULT_GUEST_TOKEN,
                input: sample_input(),
            }),
        };
        let bytes = packet.encode().expect("кодирование");
        assert_eq!(&bytes[0..4], b"3NET");
        assert_eq!(&bytes[4..6], &[0, 1]);
        assert_eq!(bytes[6], MSG_INPUT);
        assert_eq!(bytes[7], FLAG_RELIABLE);
        assert_eq!(&bytes[8..10], &[0x12, 0x34]);
        assert_eq!(&bytes[10..12], &[0, 0]);
        assert_eq!(&bytes[12..14], &[0, 14]);
        assert_eq!(bytes.len(), HEADER_SIZE + 14);

        let snapshot = Packet {
            flags: 0,
            message: NetMessage::Snapshot(sample_snapshot_two_players()),
        };
        let bytes = snapshot.encode().expect("кодирование снапшота");
        assert_eq!(u16::from_be_bytes([bytes[8], bytes[9]]), 0x0002);
        assert_eq!(u16::from_be_bytes([bytes[10], bytes[11]]), 77);
        let restored = decoded(&bytes);
        assert_eq!(restored, snapshot);
    }

    #[test]
    fn protocol_rejects_bad_magic_version_and_type() {
        let valid = Packet {
            flags: 0,
            message: NetMessage::Ping { nonce: 1 },
        }
        .encode()
        .expect("кодирование");

        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            Packet::decode(&bad_magic),
            Err(NetError::InvalidMagic(*b"XNET"))
        );

        let mut bad_version = valid.clone();
        bad_version[4..6].copy_from_slice(&2_u16.to_be_bytes());
        assert_eq!(
            Packet::decode(&bad_version),
            Err(NetError::UnsupportedVersion {
                found: 2,
                expected: PROTOCOL_VERSION
            })
        );

        let mut bad_type = valid.clone();
        bad_type[6] = 0x7F;
        assert_eq!(
            Packet::decode(&bad_type),
            Err(NetError::UnknownMessageType(0x7F))
        );

        let mut bad_flags = valid;
        bad_flags[7] = 0x80;
        assert_eq!(
            Packet::decode(&bad_flags),
            Err(NetError::InvalidFlags(0x80))
        );
    }

    #[test]
    fn protocol_rejects_truncation_padding_and_oversized_payloads() {
        let valid = Packet {
            flags: 0,
            message: NetMessage::Ping { nonce: 7 },
        }
        .encode()
        .expect("кодирование");

        assert_eq!(
            Packet::decode(&valid[..HEADER_SIZE - 1]),
            Err(NetError::Truncated {
                expected: HEADER_SIZE,
                actual: HEADER_SIZE - 1
            })
        );
        assert_eq!(
            Packet::decode(&[]),
            Err(NetError::Truncated {
                expected: HEADER_SIZE,
                actual: 0
            })
        );

        let short = &valid[..valid.len() - 1];
        assert_eq!(
            Packet::decode(short),
            Err(NetError::Truncated {
                expected: valid.len(),
                actual: valid.len() - 1
            })
        );

        let mut padded = valid.clone();
        padded.push(0);
        assert_eq!(
            Packet::decode(&padded),
            Err(NetError::TrailingBytes { extra: 1 })
        );

        // Declared payload larger than the protocol limit is rejected before reading.
        let mut declared_huge = valid.clone();
        declared_huge[12..14].copy_from_slice(&(MAX_PAYLOAD_SIZE as u16 + 1).to_be_bytes());
        assert_eq!(
            Packet::decode(&declared_huge),
            Err(NetError::PayloadTooLarge {
                len: MAX_PAYLOAD_SIZE + 1,
                max: MAX_PAYLOAD_SIZE
            })
        );

        // Payload length that fits the header limit but exceeds the actual buffer.
        let mut declared_long = valid.clone();
        declared_long[12..14].copy_from_slice(&(MAX_PAYLOAD_SIZE as u16).to_be_bytes());
        assert_eq!(
            Packet::decode(&declared_long),
            Err(NetError::Truncated {
                expected: HEADER_SIZE + MAX_PAYLOAD_SIZE,
                actual: valid.len()
            })
        );

        // Enormously long buffer with valid declared length but garbage body is rejected.
        let mut body = vec![0_u8; MAX_PAYLOAD_SIZE];
        body[..4].copy_from_slice(&0_u32.to_be_bytes());
        let oversized_ok_header = raw_packet(MSG_PING, 0, 0, 0, &body);
        assert_eq!(
            Packet::decode(&oversized_ok_header),
            Err(NetError::InvalidMessage {
                message_type: MSG_PING,
                reason: "лишние байты в полезной нагрузке"
            })
        );
    }

    #[test]
    fn protocol_rejects_payload_trailing_bytes_and_inner_truncation() {
        // Ping payload is exactly 4 bytes; 5 bytes -> trailing payload error.
        let trailing = raw_packet(MSG_PING, 0, 0, 0, &[0, 0, 0, 1, 0]);
        assert!(matches!(
            Packet::decode(&trailing),
            Err(NetError::InvalidMessage {
                message_type: MSG_PING,
                reason: "лишние байты в полезной нагрузке"
            })
        ));
        // Ping payload only 3 bytes -> inner truncated error, never a panic.
        let truncated = raw_packet(MSG_PING, 0, 0, 0, &[0, 0, 0]);
        assert!(matches!(
            Packet::decode(&truncated),
            Err(NetError::InvalidMessage {
                message_type: MSG_PING,
                reason: "усечённая полезная нагрузка"
            })
        ));
        // Empty payload for Discover (needs 4 bytes).
        let empty = raw_packet(MSG_DISCOVER, 0, 0, 0, &[]);
        assert!(matches!(
            Packet::decode(&empty),
            Err(NetError::InvalidMessage {
                message_type: MSG_DISCOVER,
                ..
            })
        ));
    }

    #[test]
    fn protocol_rejects_sequence_and_ack_mismatches() {
        let input = Packet {
            flags: 0,
            message: NetMessage::Input(PlayerInput {
                sequence: 5,
                slot: GUEST_SLOT,
                token: DEFAULT_GUEST_TOKEN,
                input: MoveInput::NEUTRAL,
            }),
        }
        .encode()
        .expect("кодирование");
        let mut with_ack = input.clone();
        with_ack[10..12].copy_from_slice(&1_u16.to_be_bytes());
        assert!(matches!(
            Packet::decode(&with_ack),
            Err(NetError::InvalidMessage { .. })
        ));

        let ping = Packet {
            flags: 0,
            message: NetMessage::Ping { nonce: 1 },
        }
        .encode()
        .expect("кодирование");
        for offset in [8_usize, 10] {
            let mut mutated = ping.clone();
            mutated[offset + 1] = 1;
            assert!(matches!(
                Packet::decode(&mutated),
                Err(NetError::InvalidMessage { .. })
            ));
        }

        let snapshot = Packet {
            flags: 0,
            message: NetMessage::Snapshot(sample_snapshot_two_players()),
        }
        .encode()
        .expect("кодирование");
        let mut bad_seq = snapshot.clone();
        bad_seq[9] ^= 0x01;
        assert!(matches!(
            Packet::decode(&bad_seq),
            Err(NetError::InvalidMessage { .. })
        ));
        // Header ack is the canonical carrier of last_input_seq: changing it yields a
        // valid packet with the new last_input_seq (round-trip stays canonical).
        let mut new_ack = snapshot;
        new_ack[11] = 99;
        let decoded_ack = decoded(&new_ack);
        match &decoded_ack.message {
            NetMessage::Snapshot(snapshot) => assert_eq!(snapshot.last_input_seq, 99),
            _ => panic!("ожидался Snapshot"),
        }
        assert_eq!(decoded_ack.encode().expect("перекодирование"), new_ack);
    }

    #[test]
    fn protocol_rejects_invalid_enum_bytes() {
        let bad_disconnect = raw_packet(MSG_DISCONNECT, 0, 0, 0, &[7]);
        assert_eq!(
            Packet::decode(&bad_disconnect),
            Err(NetError::InvalidEnum {
                what: "причина отключения",
                value: 7
            })
        );
        let bad_error = raw_packet(MSG_ERROR, 0, 0, 0, &[0, 1, b'x']);
        assert_eq!(
            Packet::decode(&bad_error),
            Err(NetError::InvalidEnum {
                what: "код ошибки",
                value: 0
            })
        );
        // Error code valid but string length zero -> invalid string.
        let bad_message = raw_packet(MSG_ERROR, 0, 0, 0, &[2, 0, 0]);
        assert_eq!(Packet::decode(&bad_message), Err(NetError::InvalidString));
    }

    fn zero_player(slot: u8) -> PlayerState {
        PlayerState {
            slot,
            position: [0.0; 3],
            velocity_y: 0.0,
            yaw: 0.0,
            grounded: true,
        }
    }

    #[test]
    fn protocol_rejects_invalid_slots_and_buttons() {
        let bad_input_slot = Packet {
            flags: 0,
            message: NetMessage::Input(PlayerInput {
                sequence: 1,
                slot: HOST_SLOT,
                token: DEFAULT_GUEST_TOKEN,
                input: MoveInput::NEUTRAL,
            }),
        };
        assert_eq!(
            bad_input_slot.encode(),
            Err(NetError::InvalidSlot(HOST_SLOT))
        );

        let bad_welcome = Packet {
            flags: 0,
            message: NetMessage::Welcome(WelcomeInfo {
                slot: 0,
                ..welcome_info()
            }),
        };
        assert_eq!(bad_welcome.encode(), Err(NetError::InvalidSlot(0)));

        let mut bad_buttons = raw_packet(
            MSG_INPUT,
            0,
            1,
            0,
            &[
                GUEST_SLOT, 0, 0, 0, 1, // token = 1
                0, 0, 0, 0, // move_x
                0, 0, 0, 0,    // move_z
                0x80, // unknown button bit
            ],
        );
        assert!(matches!(
            Packet::decode(&bad_buttons),
            Err(NetError::InvalidMessage {
                message_type: MSG_INPUT,
                reason: "неизвестные биты кнопок"
            })
        ));
        bad_buttons[14 + 13] = 0x01;
        assert!(Packet::decode(&bad_buttons).is_ok());
    }

    #[test]
    fn protocol_rejects_invalid_player_orders_and_counts() {
        let duplicate_slots = Packet {
            flags: 0,
            message: NetMessage::Snapshot(Snapshot {
                tick: 1,
                last_input_seq: 0,
                players: vec![zero_player(0), zero_player(0)],
            }),
        };
        assert!(matches!(
            duplicate_slots.encode(),
            Err(NetError::InvalidMessage {
                message_type: MSG_SNAPSHOT,
                ..
            })
        ));

        let slot_two = Packet {
            flags: 0,
            message: NetMessage::Snapshot(Snapshot {
                tick: 1,
                last_input_seq: 0,
                players: vec![zero_player(0), zero_player(2)],
            }),
        };
        assert_eq!(slot_two.encode(), Err(NetError::InvalidSlot(2)));

        let three_players = Packet {
            flags: 0,
            message: NetMessage::Snapshot(Snapshot {
                tick: 1,
                last_input_seq: 0,
                players: vec![zero_player(0); 3],
            }),
        };
        assert!(matches!(
            three_players.encode(),
            Err(NetError::InvalidMessage { .. })
        ));

        let zero_players = Packet {
            flags: 0,
            message: NetMessage::Snapshot(Snapshot {
                tick: 1,
                last_input_seq: 0,
                players: Vec::new(),
            }),
        };
        assert!(matches!(
            zero_players.encode(),
            Err(NetError::InvalidMessage { .. })
        ));

        // Raw snapshot with slot order [1] or [1, 0] is rejected on decode.
        let mut payload = Vec::new();
        payload.extend_from_slice(&1_u32.to_be_bytes());
        payload.push(1);
        payload.push(GUEST_SLOT);
        for _ in 0..4 {
            payload.extend_from_slice(&0_f32.to_be_bytes());
        }
        payload.push(1);
        let bad_first_slot = raw_packet(MSG_SNAPSHOT, 0, 1, 0, &payload);
        assert!(matches!(
            Packet::decode(&bad_first_slot),
            Err(NetError::InvalidMessage { .. })
        ));

        // Raw snapshot with count 3 is rejected before allocating/reading players.
        let mut count3 = Vec::new();
        count3.extend_from_slice(&1_u32.to_be_bytes());
        count3.push(3);
        let bad_count = raw_packet(MSG_SNAPSHOT, 0, 1, 0, &count3);
        assert!(matches!(
            Packet::decode(&bad_count),
            Err(NetError::InvalidMessage {
                message_type: MSG_SNAPSHOT,
                reason: "недопустимое число игроков"
            })
        ));
    }

    #[test]
    fn protocol_rejects_non_finite_floats_and_out_of_range_axes() {
        let mut positions = sample_snapshot_two_players();
        positions.players[1].position[1] = f32::NAN;
        assert_eq!(
            Packet {
                flags: 0,
                message: NetMessage::Snapshot(positions),
            }
            .encode(),
            Err(NetError::NonFiniteFloat)
        );

        let mut velocity = sample_snapshot_two_players();
        velocity.players[0].velocity_y = f32::INFINITY;
        assert_eq!(
            Packet {
                flags: 0,
                message: NetMessage::Snapshot(velocity),
            }
            .encode(),
            Err(NetError::NonFiniteFloat)
        );

        let mut yaw = sample_snapshot_two_players();
        yaw.players[0].yaw = f32::NEG_INFINITY;
        assert_eq!(
            Packet {
                flags: 0,
                message: NetMessage::Snapshot(yaw),
            }
            .encode(),
            Err(NetError::NonFiniteFloat)
        );

        assert_eq!(
            MoveInput::new(f32::NAN, 0.0, false),
            Err(NetError::NonFiniteFloat)
        );
        assert_eq!(
            MoveInput::new(0.0, f32::INFINITY, false),
            Err(NetError::NonFiniteFloat)
        );
        assert!(matches!(
            MoveInput::new(1.5, 0.0, false),
            Err(NetError::InvalidArgument(_))
        ));
        assert!(matches!(
            MoveInput::new(0.0, -2.0, false),
            Err(NetError::InvalidArgument(_))
        ));

        // Raw input payload with NaN axis bytes fails decode.
        let payload = [
            GUEST_SLOT,
            0,
            0,
            0,
            1,
            f32::NAN.to_be_bytes()[0],
            f32::NAN.to_be_bytes()[1],
            f32::NAN.to_be_bytes()[2],
            f32::NAN.to_be_bytes()[3],
            0,
            0,
            0,
            0,
            0,
        ];
        let raw = raw_packet(MSG_INPUT, 0, 1, 0, &payload);
        assert_eq!(Packet::decode(&raw), Err(NetError::NonFiniteFloat));

        // Raw input with move_x = 2.0 fails range validation on decode.
        let mut range = payload;
        range[5..9].copy_from_slice(&2.0_f32.to_be_bytes());
        let raw_range = raw_packet(MSG_INPUT, 0, 1, 0, &range);
        assert!(matches!(
            Packet::decode(&raw_range),
            Err(NetError::InvalidMessage {
                message_type: MSG_INPUT,
                ..
            })
        ));
    }

    #[test]
    fn protocol_enforces_string_and_name_limits() {
        let max_name = "я".repeat(32); // 64 UTF-8 bytes
        assert_eq!(max_name.len(), MAX_STRING_BYTES);
        let ok = Packet {
            flags: 0,
            message: NetMessage::JoinRequest {
                client_nonce: 1,
                name: max_name.clone(),
            },
        };
        let bytes = ok.encode().expect("64 байта допустимы");
        assert_eq!(decoded(&bytes), ok);

        let long_name = "я".repeat(33); // 66 bytes
        let too_long = Packet {
            flags: 0,
            message: NetMessage::JoinRequest {
                client_nonce: 1,
                name: long_name,
            },
        };
        assert_eq!(
            too_long.encode(),
            Err(NetError::StringTooLong {
                len: 66,
                max: MAX_STRING_BYTES
            })
        );

        let empty = Packet {
            flags: 0,
            message: NetMessage::JoinRequest {
                client_nonce: 1,
                name: String::new(),
            },
        };
        assert_eq!(empty.encode(), Err(NetError::InvalidString));

        let control = Packet {
            flags: 0,
            message: NetMessage::JoinRequest {
                client_nonce: 1,
                name: "Кот\nЁж".into(),
            },
        };
        assert_eq!(control.encode(), Err(NetError::InvalidString));

        // Raw name with length prefix above the limit is rejected without reading data.
        let mut payload = Vec::new();
        payload.extend_from_slice(&1_u32.to_be_bytes());
        payload.extend_from_slice(&(MAX_STRING_BYTES as u16 + 1).to_be_bytes());
        let raw_long = raw_packet(MSG_JOIN_REQUEST, 0, 0, 0, &payload);
        assert_eq!(
            Packet::decode(&raw_long),
            Err(NetError::StringTooLong {
                len: MAX_STRING_BYTES + 1,
                max: MAX_STRING_BYTES
            })
        );

        // Invalid UTF-8 string bytes.
        let mut invalid_utf8 = Vec::new();
        invalid_utf8.extend_from_slice(&1_u32.to_be_bytes());
        invalid_utf8.extend_from_slice(&2_u16.to_be_bytes());
        invalid_utf8.extend_from_slice(&[0xFF, 0xFE]);
        let raw_utf8 = raw_packet(MSG_JOIN_REQUEST, 0, 0, 0, &invalid_utf8);
        assert_eq!(Packet::decode(&raw_utf8), Err(NetError::InvalidString));

        // Empty string in raw payload.
        let mut empty_payload = Vec::new();
        empty_payload.extend_from_slice(&1_u32.to_be_bytes());
        empty_payload.extend_from_slice(&0_u16.to_be_bytes());
        let raw_empty = raw_packet(MSG_JOIN_REQUEST, 0, 0, 0, &empty_payload);
        assert_eq!(Packet::decode(&raw_empty), Err(NetError::InvalidString));
    }

    #[test]
    fn protocol_rejects_zero_ids_and_tokens() {
        assert!(matches!(
            Packet {
                flags: 0,
                message: NetMessage::JoinRequest {
                    client_nonce: 0,
                    name: "Гость".into(),
                },
            }
            .encode(),
            Err(NetError::InvalidMessage { .. })
        ));
        assert!(matches!(
            Packet {
                flags: 0,
                message: NetMessage::Input(PlayerInput {
                    sequence: 1,
                    slot: GUEST_SLOT,
                    token: 0,
                    input: MoveInput::NEUTRAL,
                }),
            }
            .encode(),
            Err(NetError::InvalidMessage { .. })
        ));
        assert!(matches!(
            Packet {
                flags: 0,
                message: NetMessage::Welcome(WelcomeInfo {
                    token: 0,
                    ..welcome_info()
                }),
            }
            .encode(),
            Err(NetError::InvalidMessage { .. })
        ));
        assert!(matches!(
            Packet {
                flags: 0,
                message: NetMessage::Offer(SessionInfo {
                    session_id: 0,
                    ..host_info()
                }),
            }
            .encode(),
            Err(NetError::InvalidMessage { .. })
        ));
        assert!(matches!(
            Packet {
                flags: 0,
                message: NetMessage::Offer(SessionInfo {
                    max_players: 3,
                    ..host_info()
                }),
            }
            .encode(),
            Err(NetError::InvalidMessage { .. })
        ));
    }

    #[test]
    fn protocol_decode_never_panics_on_arbitrary_bytes_and_preserves_canonical_form() {
        // Mutate every single byte of representative packets: either rejected, or accepted
        // and byte-identical after decode -> encode.
        let mut representative = vec![
            Packet {
                flags: 0,
                message: NetMessage::Discover { probe_id: 1 },
            }
            .encode()
            .expect("encode"),
            Packet {
                flags: 0,
                message: NetMessage::Offer(host_info()),
            }
            .encode()
            .expect("encode"),
            Packet {
                flags: 0,
                message: NetMessage::JoinRequest {
                    client_nonce: 3,
                    name: "Гость".into(),
                },
            }
            .encode()
            .expect("encode"),
            Packet {
                flags: 0,
                message: NetMessage::Welcome(welcome_info()),
            }
            .encode()
            .expect("encode"),
            Packet {
                flags: 0,
                message: NetMessage::Input(PlayerInput {
                    sequence: 2,
                    slot: GUEST_SLOT,
                    token: DEFAULT_GUEST_TOKEN,
                    input: sample_input(),
                }),
            }
            .encode()
            .expect("encode"),
            Packet {
                flags: 0,
                message: NetMessage::Snapshot(sample_snapshot_two_players()),
            }
            .encode()
            .expect("encode"),
            Packet {
                flags: 0,
                message: NetMessage::Disconnect {
                    reason: DisconnectReason::Shutdown,
                },
            }
            .encode()
            .expect("encode"),
            Packet {
                flags: 0,
                message: NetMessage::Ping { nonce: 55 },
            }
            .encode()
            .expect("encode"),
        ];
        for packet in representative.drain(..) {
            for index in 0..packet.len() {
                for mask in [0x01_u8, 0x80, 0xFF] {
                    let mut mutated = packet.clone();
                    mutated[index] ^= mask;
                    if let Ok(decoded_packet) = Packet::decode(&mutated) {
                        assert_eq!(
                            decoded_packet.encode().expect("перекодирование"),
                            mutated,
                            "канонический round-trip нарушен для байта {index}"
                        );
                    }
                }
            }
        }
        // Exhaustive short garbage prefixes and pseudo-random byte patterns.
        for len in 0..=HEADER_SIZE + 8 {
            let mut bytes = vec![0_u8; len];
            for (index, byte) in bytes.iter_mut().enumerate() {
                *byte = (index as u8).wrapping_mul(37).wrapping_add(len as u8);
            }
            let _ = Packet::decode(&bytes);
            bytes.fill(0xFF);
            let _ = Packet::decode(&bytes);
        }
    }

    #[test]
    fn helper_sequence_and_tick_wrap_handling() {
        assert!(sequence_is_newer(2, 1));
        assert!(!sequence_is_newer(1, 1));
        assert!(!sequence_is_newer(1, 2));
        assert!(sequence_is_newer(0, 65535));
        assert!(sequence_is_newer(2, 65534));
        assert!(!sequence_is_newer(65535, 0));
        assert!(tick_is_newer(1, 0));
        assert!(!tick_is_newer(0, 0));
        assert!(!tick_is_newer(5, 6));
        assert!(tick_is_newer(0, u32::MAX));
        assert!(tick_is_newer(10, u32::MAX - 5));
        assert!(!tick_is_newer(u32::MAX, 0));
    }

    #[test]
    fn host_config_validation_rejects_invalid_values() {
        assert!(HostConfig::default().validate().is_ok());

        let bad_host = HostConfig {
            host_name: String::new(),
            ..HostConfig::default()
        };
        assert!(matches!(
            bad_host.validate(),
            Err(NetError::InvalidConfig(_))
        ));

        let long_host = HostConfig {
            host_name: "а".repeat(33),
            ..HostConfig::default()
        };
        assert!(matches!(
            long_host.validate(),
            Err(NetError::InvalidConfig(_))
        ));

        let control_host = HostConfig {
            host_name: "Хост\t".into(),
            ..HostConfig::default()
        };
        assert!(matches!(
            control_host.validate(),
            Err(NetError::InvalidConfig(_))
        ));

        assert!(matches!(
            HostConfig {
                session_id: 0,
                ..HostConfig::default()
            }
            .validate(),
            Err(NetError::InvalidConfig(_))
        ));
        assert!(matches!(
            HostConfig {
                guest_token: 0,
                ..HostConfig::default()
            }
            .validate(),
            Err(NetError::InvalidConfig(_))
        ));
        assert!(matches!(
            HostConfig {
                timeout_ms: 0,
                ..HostConfig::default()
            }
            .validate(),
            Err(NetError::InvalidConfig(_))
        ));
        assert!(matches!(
            HostConfig {
                ping_interval_ms: 0,
                ..HostConfig::default()
            }
            .validate(),
            Err(NetError::InvalidConfig(_))
        ));
        assert!(matches!(
            HostConfig {
                snapshot_interval_ticks: 1,
                ..HostConfig::default()
            }
            .validate(),
            Err(NetError::InvalidConfig(_))
        ));
        assert!(matches!(
            HostConfig {
                snapshot_interval_ticks: 4,
                ..HostConfig::default()
            }
            .validate(),
            Err(NetError::InvalidConfig(_))
        ));
        assert!(HostConfig {
            snapshot_interval_ticks: 3,
            ..HostConfig::default()
        }
        .validate()
        .is_ok());
    }

    #[test]
    fn guest_config_validation_rejects_invalid_values() {
        assert!(GuestConfig::default().validate().is_ok());

        assert!(matches!(
            GuestConfig {
                guest_name: String::new(),
                ..GuestConfig::default()
            }
            .validate(),
            Err(NetError::InvalidConfig(_))
        ));
        assert!(matches!(
            GuestConfig {
                timeout_ms: 0,
                ..GuestConfig::default()
            }
            .validate(),
            Err(NetError::InvalidConfig(_))
        ));
        assert!(matches!(
            GuestConfig {
                ping_interval_ms: 0,
                ..GuestConfig::default()
            }
            .validate(),
            Err(NetError::InvalidConfig(_))
        ));
        assert!(matches!(
            GuestConfig {
                discovery_interval_ms: 0,
                ..GuestConfig::default()
            }
            .validate(),
            Err(NetError::InvalidConfig(_))
        ));
        assert!(matches!(
            GuestConfig {
                client_nonce: 0,
                ..GuestConfig::default()
            }
            .validate(),
            Err(NetError::InvalidConfig(_))
        ));
    }

    #[test]
    fn encode_errors_are_displayed_in_russian() {
        let samples = [
            NetError::Unsupported("тест"),
            NetError::Os {
                operation: "bind",
                code: 10048,
            },
            NetError::InvalidAddress("x".into()),
            NetError::InvalidArgument("x"),
            NetError::DatagramTooLarge { len: 10, max: 5 },
            NetError::DatagramTruncated { capacity: 4 },
            NetError::InvalidMagic(*b"XXXX"),
            NetError::UnsupportedVersion {
                found: 2,
                expected: 1,
            },
            NetError::UnknownMessageType(99),
            NetError::InvalidFlags(0x80),
            NetError::Truncated {
                expected: 14,
                actual: 2,
            },
            NetError::TrailingBytes { extra: 1 },
            NetError::PayloadTooLarge {
                len: 2000,
                max: 1200,
            },
            NetError::InvalidMessage {
                message_type: 5,
                reason: "x",
            },
            NetError::InvalidSlot(2),
            NetError::InvalidEnum {
                what: "x",
                value: 9,
            },
            NetError::NonFiniteFloat,
            NetError::StringTooLong { len: 70, max: 64 },
            NetError::InvalidString,
            NetError::InvalidConfig("x"),
            NetError::InvalidDelta,
            NetError::QueueFull {
                what: "x",
                capacity: 1,
            },
        ];
        for error in samples {
            let text = error.to_string();
            assert!(!text.is_empty());
            assert!(
                text.chars()
                    .any(|ch| ch.is_ascii() || ('\u{0400}'..='\u{04FF}').contains(&ch)),
                "сообщение должно быть читаемым: {text}"
            );
            let _: &dyn std::error::Error = &error;
        }
    }

    // ----- In-memory session helpers -----

    const T0: u64 = 1_000;

    fn connect_direct_rig(
        net: &InMemoryNetwork,
    ) -> (
        HostSession<InMemoryTransport>,
        GuestSession<InMemoryTransport>,
        SocketAddr,
        SocketAddr,
    ) {
        let host_transport = net.endpoint(DEFAULT_PORT).expect("host endpoint");
        let mut host =
            HostSession::new(host_transport, HostConfig::default()).expect("host session");
        let host_addr = host.local_addr();
        let guest_transport = net.endpoint(0).expect("guest endpoint");
        let mut guest =
            GuestSession::connect_direct(guest_transport, host_addr, GuestConfig::default())
                .expect("guest session");
        let guest_addr = guest.local_addr();
        assert_eq!(guest.status(), GuestStatus::Joining);
        let host_events = host.poll_network(T0).expect("host poll");
        assert_eq!(host.status(), HostStatus::Connected);
        assert_eq!(
            host_events,
            vec![NetEvent::GuestJoined {
                address: guest_addr,
                name: "Котёнок".into()
            }]
        );
        let guest_events = guest.poll_network(T0).expect("guest poll");
        assert_eq!(guest.status(), GuestStatus::Connected);
        assert_eq!(
            guest_events,
            vec![NetEvent::Joined {
                slot: GUEST_SLOT,
                session_id: DEFAULT_SESSION_ID,
                host_name: "Хозяин".into()
            }]
        );
        (host, guest, host_addr, guest_addr)
    }

    fn round(
        host: &mut HostSession<InMemoryTransport>,
        guest: &mut GuestSession<InMemoryTransport>,
        now_ms: u64,
    ) -> (Vec<NetEvent>, Vec<NetEvent>) {
        let mut host_events = host.poll_network(now_ms).expect("host poll");
        let mut guest_events = guest.poll_network(now_ms).expect("guest poll");
        guest.step_tick().expect("guest input");
        host_events.extend(host.poll_network(now_ms).expect("host poll input"));
        host.step_tick().expect("host tick");
        guest_events.extend(guest.poll_network(now_ms).expect("guest poll snapshot"));
        host_events.extend(host.poll_network(now_ms).expect("host poll final"));
        (host_events, guest_events)
    }

    fn make_input_packet(sequence: u16, token: u32, input: MoveInput) -> Vec<u8> {
        Packet {
            flags: 0,
            message: NetMessage::Input(PlayerInput {
                sequence,
                slot: GUEST_SLOT,
                token,
                input,
            }),
        }
        .encode()
        .expect("кодирование ввода")
    }

    fn make_snapshot_packet(tick: u32, last_input_seq: u16) -> Vec<u8> {
        Packet {
            flags: 0,
            message: NetMessage::Snapshot(Snapshot {
                tick,
                last_input_seq,
                players: vec![spawn_player(HOST_SLOT), spawn_player(GUEST_SLOT)],
            }),
        }
        .encode()
        .expect("кодирование снапшота")
    }

    // ----- In-memory transport tests -----

    #[test]
    fn in_memory_transport_unicast_broadcast_inject_and_close() {
        let net = InMemoryNetwork::new();
        let mut a = net.endpoint(34_567).expect("a");
        let mut b = net.endpoint(0).expect("b");
        let mut c = net.endpoint(0).expect("c");
        let a_addr = a.local_addr().expect("addr a");
        let b_addr = b.local_addr().expect("addr b");
        let c_addr = c.local_addr().expect("addr c");
        assert_eq!(a_addr.port(), 34_567);
        assert_ne!(b_addr.port(), c_addr.port());
        assert!(matches!(
            net.endpoint(34_567),
            Err(NetError::InvalidAddress(_))
        ));

        // Unicast delivery.
        a.send_datagram(b_addr, b"hello").expect("send");
        let mut buffer = [0_u8; 16];
        assert_eq!(
            b.recv_datagram(&mut buffer).expect("recv"),
            Some((5, a_addr))
        );
        assert_eq!(&buffer[..5], b"hello");
        assert_eq!(b.recv_datagram(&mut buffer).expect("empty"), None);

        // Broadcast to 255.255.255.255:port reaches every other endpoint on that port.
        let mut same_port = net.endpoint(34_568).expect("same port");
        let same_port_addr = same_port.local_addr().expect("addr");
        let broadcast = SocketAddr::from((BROADCAST_PROBE_IPV4, 34_567));
        let mut other = net.endpoint(34_569).expect("other");
        // Broadcast on port 34567 reaches a (port 34567) but not b/c/other.
        b.send_datagram(broadcast, b"probe").expect("broadcast");
        assert_eq!(
            a.recv_datagram(&mut buffer).expect("a recv"),
            Some((5, b_addr))
        );
        assert_eq!(b.recv_datagram(&mut buffer).expect("b recv"), None);
        assert_eq!(c.recv_datagram(&mut buffer).expect("c recv"), None);
        assert_eq!(other.recv_datagram(&mut buffer).expect("other recv"), None);
        // Directed broadcast x.x.x.255 also broadcasts on the port.
        same_port
            .send_datagram(broadcast, b"probe2")
            .expect("broadcast2");
        assert_eq!(
            a.recv_datagram(&mut buffer).expect("a recv2"),
            Some((6, same_port_addr))
        );

        // Injection uses the supplied source address.
        net.inject(c_addr, b_addr, b"injected".to_vec())
            .expect("inject");
        assert_eq!(
            b.recv_datagram(&mut buffer).expect("b injected"),
            Some((8, c_addr))
        );

        // Silence/limits are typed, not panics.
        assert!(matches!(
            b.send_datagram(SocketAddr::from(([127, 0, 0, 1], 0)), b"x"),
            Err(NetError::InvalidAddress(_))
        ));
        assert!(matches!(
            b.recv_datagram(&mut []),
            Err(NetError::InvalidArgument(_))
        ));
        let huge = vec![0_u8; MAX_DATAGRAM_SIZE + 1];
        assert!(matches!(
            b.send_datagram(a_addr, &huge),
            Err(NetError::DatagramTooLarge { .. })
        ));

        // Dropping an endpoint frees its port and discards queued datagrams.
        let b_port = b_addr.port();
        drop(b);
        let reborn = net.endpoint(b_port).expect("port freed after drop");
        assert_eq!(reborn.local_addr().expect("addr"), b_addr);
    }

    #[test]
    fn in_memory_queue_limit_is_enforced() {
        let net = InMemoryNetwork::new();
        let mut a = net.endpoint(0).expect("a");
        let b = net.endpoint(0).expect("b");
        let b_addr = b.local_addr().expect("b addr");
        // Fill the receiver queue directly through injection to avoid 256 send calls.
        let source = a.local_addr().expect("a addr");
        for _ in 0..IN_MEMORY_QUEUE_CAPACITY {
            net.inject(source, b_addr, vec![0]).expect("inject");
        }
        assert!(matches!(
            net.inject(source, b_addr, vec![0]),
            Err(NetError::QueueFull { .. })
        ));
        assert!(matches!(
            a.send_datagram(b_addr, b"x"),
            Err(NetError::QueueFull { .. })
        ));
    }

    // ----- Handshake tests -----

    #[test]
    fn direct_handshake_connects_single_guest_and_assigns_slot_one() {
        let net = InMemoryNetwork::new();
        let (host, guest, host_addr, guest_addr) = connect_direct_rig(&net);
        assert_eq!(host.status(), HostStatus::Connected);
        assert_eq!(guest.status(), GuestStatus::Connected);
        assert_eq!(guest.slot(), Some(GUEST_SLOT));
        assert_eq!(guest.session_id(), Some(DEFAULT_SESSION_ID));
        assert_eq!(guest.host_addr(), Some(host_addr));
        assert_eq!(
            host.guest(),
            Some(GuestInfo {
                address: guest_addr,
                name: "Котёнок".into()
            })
        );
        // No further events without traffic.
        let mut host = host;
        assert!(host.poll_network(T0 + 10).expect("poll").is_empty());
    }

    #[test]
    fn lan_discovery_probe_offer_then_join() {
        let net = InMemoryNetwork::new();
        let host_transport = net.endpoint(DEFAULT_PORT).expect("host endpoint");
        let mut host =
            HostSession::new(host_transport, HostConfig::default()).expect("host session");
        let guest_transport = net.endpoint(0).expect("guest endpoint");
        let mut guest =
            GuestSession::discover_lan(guest_transport, DEFAULT_PORT, GuestConfig::default())
                .expect("guest discovery");
        assert_eq!(guest.status(), GuestStatus::Discovering);
        assert_eq!(guest.host_addr(), None);

        // Host receives broadcast + loopback probes and answers with Offers.
        let host_events = host.poll_network(T0).expect("host poll");
        assert!(host_events.is_empty());
        assert_eq!(host.status(), HostStatus::Listening);

        // Guest processes the first Offer, emits HostDiscovered and sends JoinRequest.
        let guest_events = guest.poll_network(T0).expect("guest poll");
        assert_eq!(guest.status(), GuestStatus::Joining);
        assert_eq!(guest.host_addr(), Some(host.local_addr()));
        let discovered: Vec<&NetEvent> = guest_events
            .iter()
            .filter(|event| matches!(event, NetEvent::HostDiscovered { .. }))
            .collect();
        assert_eq!(discovered.len(), 1);
        match discovered[0] {
            NetEvent::HostDiscovered { address, info } => {
                assert_eq!(*address, host.local_addr());
                assert_eq!(info.session_id, DEFAULT_SESSION_ID);
                assert_eq!(info.host_port, DEFAULT_PORT);
                assert_eq!(info.max_players, MAX_PLAYERS);
                assert_eq!(info.players, 1);
                assert_eq!(info.host_name, "Хозяин");
            }
            _ => unreachable!(),
        }
        assert_eq!(
            guest.session_info().map(|info| info.host_port),
            Some(DEFAULT_PORT)
        );

        // Host accepts and returns Welcome; guest completes handshake.
        let host_events = host.poll_network(T0 + 10).expect("host poll join");
        assert!(host_events
            .iter()
            .any(|event| matches!(event, NetEvent::GuestJoined { .. })));
        assert_eq!(host.status(), HostStatus::Connected);
        let guest_events = guest.poll_network(T0 + 20).expect("guest poll welcome");
        assert!(guest_events.iter().any(|event| matches!(
            event,
            NetEvent::Joined {
                slot: GUEST_SLOT,
                ..
            }
        )));
        assert_eq!(guest.status(), GuestStatus::Connected);
    }

    #[test]
    fn discovery_keeps_probing_until_host_appears() {
        let net = InMemoryNetwork::new();
        let guest_transport = net.endpoint(0).expect("guest endpoint");
        let mut guest =
            GuestSession::discover_lan(guest_transport, DEFAULT_PORT, GuestConfig::default())
                .expect("guest discovery");
        // No host yet: polling must stay in Discovering and not time out.
        let events = guest.poll_network(T0).expect("poll without host");
        assert!(events.is_empty());
        assert_eq!(guest.status(), GuestStatus::Discovering);
        let events = guest
            .poll_network(T0 + DEFAULT_TIMEOUT_MS * 2)
            .expect("poll long silence");
        assert!(events.is_empty());
        assert_eq!(guest.status(), GuestStatus::Discovering);

        // Host appears later; the next periodic probe (interval 500 ms) finds it.
        let host_transport = net.endpoint(DEFAULT_PORT).expect("host endpoint");
        let mut host =
            HostSession::new(host_transport, HostConfig::default()).expect("host session");
        guest
            .poll_network(T0 + DEFAULT_TIMEOUT_MS * 2 + DEFAULT_DISCOVERY_INTERVAL_MS)
            .expect("probe");
        host.poll_network(T0 + 7_000).expect("host offer");
        let events = guest.poll_network(T0 + 7_001).expect("guest offer");
        assert!(events
            .iter()
            .any(|event| matches!(event, NetEvent::HostDiscovered { .. })));
        assert_eq!(guest.status(), GuestStatus::Joining);
    }

    #[test]
    fn second_guest_is_rejected_without_disturbing_first() {
        let net = InMemoryNetwork::new();
        let (mut host, mut guest, host_addr, _) = connect_direct_rig(&net);

        let second_transport = net.endpoint(0).expect("second endpoint");
        let mut second =
            GuestSession::connect_direct(second_transport, host_addr, GuestConfig::default())
                .expect("second guest");
        let second_addr = second.local_addr();
        // Host answers with Error(SessionFull) instead of Welcome.
        let host_events = host.poll_network(T0 + 100).expect("host poll second");
        assert!(host_events.is_empty());
        assert_eq!(host.status(), HostStatus::Connected);
        let second_events = second.poll_network(T0 + 110).expect("second poll");
        assert_eq!(second.status(), GuestStatus::Disconnected);
        match second_events.as_slice() {
            [NetEvent::Rejected { code, message }] => {
                assert_eq!(*code, ErrorCode::SessionFull);
                assert!(message.contains("сессия заполнена"));
            }
            other => panic!("ожидался Rejected SessionFull, получено {other:?}"),
        }

        // The first guest keeps working normally (two ticks -> one snapshot).
        guest.set_local_input(MoveInput::new(1.0, 0.0, false).expect("input"));
        round(&mut host, &mut guest, T0 + 200);
        let (_, guest_events) = round(&mut host, &mut guest, T0 + 216);
        assert!(guest_events
            .iter()
            .any(|event| matches!(event, NetEvent::Snapshot(_))));
        assert_eq!(
            host.guest().map(|info| info.address),
            Some(guest.local_addr())
        );
        assert_eq!(second.status(), GuestStatus::Disconnected);
        // Host still receives no more packets from the rejected endpoint.
        let events = host.poll_network(T0 + 300).expect("poll");
        assert!(events.is_empty());
        let _ = second_addr;
    }

    #[test]
    fn discovery_offer_reports_full_session() {
        let net = InMemoryNetwork::new();
        let (mut host, _guest, host_addr, _) = connect_direct_rig(&net);
        let probe_transport = net.endpoint(0).expect("probe endpoint");
        let mut probe = probe_transport;
        // While connected, Offer advertises 2/2 players.
        let probe_packet = Packet {
            flags: FLAG_BROADCAST,
            message: NetMessage::Discover { probe_id: 1 },
        }
        .encode()
        .expect("encode");
        probe
            .send_datagram(host_addr, &probe_packet)
            .expect("send probe");
        host.poll_network(T0 + 50).expect("host poll");
        let mut buffer = [0_u8; MAX_PACKET_SIZE];
        let (len, source) = probe
            .recv_datagram(&mut buffer)
            .expect("recv offer")
            .expect("offer present");
        assert_eq!(source, host_addr);
        match Packet::decode(&buffer[..len])
            .expect("decode offer")
            .message
        {
            NetMessage::Offer(info) => {
                assert_eq!(info.players, 2);
                assert_eq!(info.max_players, MAX_PLAYERS);
                assert_eq!(info.host_port, host_addr.port());
            }
            other => panic!("ожидался Offer, получено {other:?}"),
        }
    }

    #[test]
    fn handshake_rejects_wrong_protocol_version_with_reply() {
        let net = InMemoryNetwork::new();
        let host_transport = net.endpoint(DEFAULT_PORT).expect("host endpoint");
        let mut host =
            HostSession::new(host_transport, HostConfig::default()).expect("host session");
        let host_addr = host.local_addr();
        let mut raw_transport = net.endpoint(0).expect("raw endpoint");

        let join = Packet {
            flags: 0,
            message: NetMessage::JoinRequest {
                client_nonce: 5,
                name: "Чужой".into(),
            },
        }
        .encode()
        .expect("encode");
        let mut wrong_version = join;
        wrong_version[4..6].copy_from_slice(&2_u16.to_be_bytes());
        raw_transport
            .send_datagram(host_addr, &wrong_version)
            .expect("send bad version");
        let events = host.poll_network(T0).expect("host poll");
        assert!(events.is_empty());
        assert_eq!(host.status(), HostStatus::Listening);

        let mut buffer = [0_u8; MAX_PACKET_SIZE];
        let (len, source) = raw_transport
            .recv_datagram(&mut buffer)
            .expect("recv")
            .expect("error reply");
        assert_eq!(source, host_addr);
        match Packet::decode(&buffer[..len])
            .expect("decode reply")
            .message
        {
            NetMessage::Error { code, message } => {
                assert_eq!(code, ErrorCode::VersionMismatch);
                assert!(message.contains("версия"));
            }
            other => panic!("ожидался Error VersionMismatch, получено {other:?}"),
        }
        assert_eq!(host.status(), HostStatus::Listening);
    }

    #[test]
    fn guest_rejects_welcome_with_wrong_protocol_version() {
        let net = InMemoryNetwork::new();
        let host_transport = net.endpoint(DEFAULT_PORT).expect("host endpoint");
        let host = HostSession::new(host_transport, HostConfig::default()).expect("host");
        let host_addr = host.local_addr();
        let guest_transport = net.endpoint(0).expect("guest endpoint");
        let mut guest =
            GuestSession::connect_direct(guest_transport, host_addr, GuestConfig::default())
                .expect("guest");
        let guest_addr = guest.local_addr();
        let mut welcome = Packet {
            flags: 0,
            message: NetMessage::Welcome(welcome_info()),
        }
        .encode()
        .expect("encode");
        welcome[4..6].copy_from_slice(&9_u16.to_be_bytes());
        net.inject(host_addr, guest_addr, welcome).expect("inject");
        let events = guest.poll_network(T0 + 5).expect("guest poll");
        assert_eq!(guest.status(), GuestStatus::Disconnected);
        assert_eq!(
            events,
            vec![NetEvent::Disconnected {
                reason: DisconnectReason::VersionMismatch
            }]
        );
    }

    // ----- Simulation / snapshots tests -----

    #[test]
    fn host_authoritative_movement_jump_and_arena_bounds() {
        let net = InMemoryNetwork::new();
        let (mut host, mut guest, _, _) = connect_direct_rig(&net);
        guest.set_local_input(MoveInput::new(1.0, 0.0, true).expect("input"));
        host.set_host_input(MoveInput::new(0.0, -1.0, false).expect("input"));

        // Ten ticks: guest x advances by KITTEN_SPEED * 10/60, host z by -KNIGHT_SPEED * 10/60.
        let mut now = T0;
        for index in 0..10_u64 {
            now += 16;
            let (_, guest_events) = round(&mut host, &mut guest, now);
            if index == 9 {
                // Snapshot cadence 2 ticks: the 10th tick is even -> delivered.
                assert!(guest_events
                    .iter()
                    .any(|event| matches!(event, NetEvent::Snapshot(_))));
            }
        }
        let kitten = *host.player(GUEST_SLOT).expect("kitten");
        let knight = *host.player(HOST_SLOT).expect("knight");
        let expected_x = 1.5 + KITTEN_SPEED * (10.0 / 60.0);
        assert!(
            (kitten.position[0] - expected_x).abs() < 1.0e-4,
            "x = {}",
            kitten.position[0]
        );
        assert!(kitten.position[1] > 0.0, "котёнок должен быть в прыжке");
        assert!(!kitten.grounded);
        let expected_z = -(KNIGHT_SPEED * (10.0 / 60.0));
        assert!((knight.position[2] - expected_z).abs() < 1.0e-4);
        assert_eq!(host.last_processed_input_seq(), 10);

        // Jump arc lands back on the floor.
        guest.set_local_input(MoveInput::NEUTRAL);
        let mut landed = false;
        for _ in 0..120_u64 {
            now += 16;
            round(&mut host, &mut guest, now);
            let kitten = host.player(GUEST_SLOT).expect("kitten");
            if kitten.grounded && kitten.position[1] == 0.0 {
                landed = true;
                break;
            }
        }
        assert!(landed, "котёнок должен приземлиться");

        // Hold right long enough to hit the arena bound.
        guest.set_local_input(MoveInput::new(1.0, 0.0, false).expect("input"));
        for _ in 0..600_u64 {
            now += 16;
            round(&mut host, &mut guest, now);
        }
        let kitten = host.player(GUEST_SLOT).expect("kitten");
        assert!(
            (kitten.position[0] - (ARENA_HALF_EXTENT - KITTEN_RADIUS)).abs() < 1.0e-4,
            "x = {}, статус гостя {:?}, последний seq {}",
            kitten.position[0],
            guest.status(),
            host.last_processed_input_seq()
        );
        // Diagonal input must not exceed unit axis speed.
        guest.set_local_input(MoveInput::new(1.0, -1.0, false).expect("input"));
        let before = host.player(GUEST_SLOT).expect("kitten").position;
        for _ in 0..10_u64 {
            now += 16;
            round(&mut host, &mut guest, now);
        }
        let after = host.player(GUEST_SLOT).expect("kitten").position;
        let moved_z = (after[2] - before[2]).abs();
        let moved_x = (after[0] - before[0]).abs();
        let max_step = KITTEN_SPEED * (10.0 / 60.0);
        assert!(moved_x <= max_step + 1.0e-4);
        assert!(moved_z <= max_step + 1.0e-4);
    }

    #[test]
    fn snapshots_arrive_at_thirty_hertz_and_replicate_both_players() {
        let net = InMemoryNetwork::new();
        let (mut host, mut guest, _, _) = connect_direct_rig(&net);
        host.set_host_input(MoveInput::new(0.0, 1.0, false).expect("input"));
        guest.set_local_input(MoveInput::new(0.0, -1.0, false).expect("input"));
        let mut snapshots = Vec::new();
        for index in 0..60_u64 {
            let (_, guest_events) = round(&mut host, &mut guest, T0 + 16 * (index + 1));
            for event in guest_events {
                if let NetEvent::Snapshot(snapshot) = event {
                    snapshots.push(snapshot);
                }
            }
        }
        // 60 ticks at 2-tick cadence = 30 snapshots.
        assert_eq!(snapshots.len(), 30);
        assert_eq!(host.stats().snapshots_sent, 30);
        assert_eq!(guest.stats().snapshots_received, 30);
        for (index, snapshot) in snapshots.iter().enumerate() {
            assert_eq!(snapshot.tick, 2 * (index as u32 + 1));
            assert_eq!(snapshot.players.len(), 2);
            assert_eq!(snapshot.players[0].slot, HOST_SLOT);
            assert_eq!(snapshot.players[1].slot, GUEST_SLOT);
            assert!(snapshot.last_input_seq <= 60);
        }
        let last = snapshots.last().expect("snapshots");
        assert_eq!(last.last_input_seq, 60);
        assert_eq!(guest.latest_snapshot(), Some(last));
        assert_eq!(host.player(HOST_SLOT), Some(&last.players[0]));
        assert_eq!(host.player(GUEST_SLOT), Some(&last.players[1]));
        assert!(last.players[0].position[2] > 0.0);
        assert!(last.players[1].position[2] < 0.0);
    }

    #[test]
    fn simulation_is_deterministic_across_identical_runs() {
        fn run() -> Vec<Vec<u8>> {
            let net = InMemoryNetwork::new();
            let (mut host, mut guest, _, _) = connect_direct_rig(&net);
            let mut frames = Vec::new();
            for index in 0..90_u64 {
                let phase = index % 30;
                host.set_host_input(
                    MoveInput::new(if phase < 15 { 1.0 } else { -0.5 }, 0.25, phase == 5)
                        .expect("input"),
                );
                guest.set_local_input(
                    MoveInput::new(-0.75, if phase < 10 { 1.0 } else { 0.0 }, phase == 12)
                        .expect("input"),
                );
                let (_, guest_events) = round(&mut host, &mut guest, T0 + 16 * (index + 1));
                for event in guest_events {
                    if let NetEvent::Snapshot(snapshot) = event {
                        let bytes = Packet {
                            flags: 0,
                            message: NetMessage::Snapshot(snapshot),
                        }
                        .encode()
                        .expect("encode snapshot");
                        frames.push(bytes);
                    }
                }
            }
            frames
        }
        let first = run();
        let second = run();
        assert!(!first.is_empty());
        assert_eq!(
            first, second,
            "повторный прогон должен дать идентичные снапшоты"
        );
    }

    #[test]
    fn step_tick_advance_uses_fixed_step_accumulator() {
        let net = InMemoryNetwork::new();
        let (mut host, mut guest, _, _) = connect_direct_rig(&net);
        // advance(0.25) clamps and runs at most MAX_SUBSTEPS=8 ticks.
        host.advance(0.25, T0 + 10).expect("host advance");
        assert_eq!(host.tick(), MAX_SUBSTEPS);
        // Two exact fixed steps produce two ticks.
        let before = host.tick();
        host.advance(TICK_SECONDS, T0 + 20).expect("advance one");
        host.advance(TICK_SECONDS, T0 + 30).expect("advance two");
        assert_eq!(host.tick(), before + 2);
        // Guest accumulator sends one input per tick; invalid deltas fail typed.
        guest.advance(0.05, T0 + 40).expect("guest advance");
        assert_eq!(guest.send_sequence(), 3);
        assert_eq!(host.advance(f64::NAN, T0 + 50), Err(NetError::InvalidDelta));
        assert_eq!(host.advance(-0.1, T0 + 50), Err(NetError::InvalidDelta));
        assert_eq!(
            guest.advance(f64::INFINITY, T0 + 50),
            Err(NetError::InvalidDelta)
        );
    }

    // ----- Ordering / stale / limits tests -----

    #[test]
    fn host_filters_duplicate_old_and_wrong_token_inputs() {
        let net = InMemoryNetwork::new();
        let (mut host, _guest, host_addr, guest_addr) = connect_direct_rig(&net);
        let input = MoveInput::new(1.0, 0.0, false).expect("input");

        // Wrong token: dropped, not processed.
        net.inject(guest_addr, host_addr, make_input_packet(1, 999, input))
            .expect("inject");
        host.poll_network(T0 + 10).expect("poll");
        assert_eq!(host.stats().inputs_dropped, 1);
        host.step_tick().expect("tick");
        assert_eq!(host.last_processed_input_seq(), 0);

        // Sequence 5 accepted, duplicate 5 dropped, older 4 dropped, newer 6 accepted.
        for sequence in [5_u16, 5, 4, 6] {
            net.inject(
                guest_addr,
                host_addr,
                make_input_packet(sequence, DEFAULT_GUEST_TOKEN, input),
            )
            .expect("inject");
            host.poll_network(T0 + 20).expect("poll");
        }
        assert_eq!(host.stats().inputs_dropped, 3);
        host.step_tick().expect("tick 1");
        assert_eq!(host.last_processed_input_seq(), 5);
        host.step_tick().expect("tick 2");
        assert_eq!(host.last_processed_input_seq(), 6);
        assert_eq!(host.stats().inputs_processed, 2);

        // Input from a foreign source address is ignored even with the right token.
        let stranger = SocketAddr::from(([127, 0, 0, 1], 49_999));
        net.inject(
            stranger,
            host_addr,
            make_input_packet(7, DEFAULT_GUEST_TOKEN, input),
        )
        .expect("inject");
        host.poll_network(T0 + 30).expect("poll");
        host.step_tick().expect("tick 3");
        assert_eq!(host.last_processed_input_seq(), 6);
    }

    #[test]
    fn host_input_queue_is_bounded_and_keeps_newest() {
        let net = InMemoryNetwork::new();
        let (mut host, _guest, host_addr, guest_addr) = connect_direct_rig(&net);
        let input = MoveInput::new(1.0, 0.0, false).expect("input");
        for sequence in 1..=20_u16 {
            net.inject(
                guest_addr,
                host_addr,
                make_input_packet(sequence, DEFAULT_GUEST_TOKEN, input),
            )
            .expect("inject");
        }
        host.poll_network(T0 + 10).expect("poll");
        assert_eq!(host.stats().inputs_dropped, 4);
        for _ in 0..MAX_INPUT_QUEUE {
            host.step_tick().expect("tick");
        }
        // Sequence 1..=4 were evicted; the newest 16 (5..=20) were processed.
        assert_eq!(host.last_processed_input_seq(), 20);
        assert_eq!(host.stats().inputs_processed, MAX_INPUT_QUEUE as u64);
    }

    #[test]
    fn poll_processes_at_most_max_datagrams_per_call() {
        let net = InMemoryNetwork::new();
        let host_transport = net.endpoint(DEFAULT_PORT).expect("host endpoint");
        let mut host = HostSession::new(host_transport, HostConfig::default()).expect("host");
        let host_addr = host.local_addr();
        let source = SocketAddr::from(([127, 0, 0, 1], 49_000));
        for _ in 0..40 {
            net.inject(source, host_addr, vec![0]).expect("inject");
        }
        host.poll_network(T0).expect("first poll");
        assert_eq!(host.stats().packets_received, MAX_DATAGRAMS_PER_POLL as u64);
        assert_eq!(host.stats().packets_dropped, MAX_DATAGRAMS_PER_POLL as u64);
        host.poll_network(T0 + 1).expect("second poll");
        assert_eq!(host.stats().packets_received, 40);
        assert_eq!(host.stats().packets_dropped, 40);
    }

    #[test]
    fn guest_discards_stale_and_duplicate_snapshots() {
        let net = InMemoryNetwork::new();
        let (mut host, mut guest, host_addr, guest_addr) = connect_direct_rig(&net);
        let now = T0 + 10;

        // Fresh tick 10 accepted.
        net.inject(host_addr, guest_addr, make_snapshot_packet(10, 1))
            .expect("inject");
        let events = guest.poll_network(now).expect("poll");
        assert_eq!(events.len(), 1);
        assert!(matches!(&events[0], NetEvent::Snapshot(snapshot) if snapshot.tick == 10));
        assert_eq!(
            guest.latest_snapshot().map(|snapshot| snapshot.tick),
            Some(10)
        );

        // Older tick 9, duplicate tick 10 and tick 0 after wrap-guard are all discarded.
        for tick in [9_u32, 10, 0] {
            net.inject(host_addr, guest_addr, make_snapshot_packet(tick, 1))
                .expect("inject");
            let events = guest.poll_network(now + 1).expect("poll");
            assert!(events.is_empty(), "тик {tick} должен быть отброшен");
            assert_eq!(
                guest.latest_snapshot().map(|snapshot| snapshot.tick),
                Some(10)
            );
        }
        assert_eq!(guest.stats().stale_snapshots, 3);
        assert_eq!(guest.stats().snapshots_received, 1);

        // Fresh tick 11 accepted.
        net.inject(host_addr, guest_addr, make_snapshot_packet(11, 2))
            .expect("inject");
        let events = guest.poll_network(now + 2).expect("poll");
        assert!(matches!(&events[0], NetEvent::Snapshot(snapshot) if snapshot.tick == 11));
        assert_eq!(guest.last_snapshot_tick(), Some(11));

        // Snapshot from a foreign address is ignored.
        let stranger = SocketAddr::from(([127, 0, 0, 1], 49_999));
        net.inject(stranger, guest_addr, make_snapshot_packet(12, 3))
            .expect("inject");
        assert!(guest.poll_network(now + 3).expect("poll").is_empty());
        assert_eq!(
            guest.latest_snapshot().map(|snapshot| snapshot.tick),
            Some(11)
        );
        let _ = &mut host;
    }

    // ----- Timeout, disconnect and RTT tests -----

    #[test]
    fn silence_beyond_timeout_disconnects_guest_and_host() {
        let net = InMemoryNetwork::new();
        let (mut host, mut guest, _, _) = connect_direct_rig(&net);
        // Guest alone times out after DEFAULT_TIMEOUT_MS without host packets.
        let events = guest
            .poll_network(T0 + DEFAULT_TIMEOUT_MS)
            .expect("guest timeout");
        assert_eq!(guest.status(), GuestStatus::Disconnected);
        assert_eq!(
            events,
            vec![NetEvent::Disconnected {
                reason: DisconnectReason::Timeout
            }]
        );
        // Host times out the silent guest too, returning to Listening.
        let events = host
            .poll_network(T0 + DEFAULT_TIMEOUT_MS)
            .expect("host timeout");
        assert_eq!(host.status(), HostStatus::Listening);
        assert_eq!(host.guest(), None);
        assert!(events.iter().any(|event| matches!(
            event,
            NetEvent::GuestDisconnected {
                reason: DisconnectReason::Timeout
            }
        )));
        // A fresh guest can join the listening host again.
        let transport = net.endpoint(0).expect("new guest");
        let mut second =
            GuestSession::connect_direct(transport, host.local_addr(), GuestConfig::default())
                .expect("second guest");
        let _ = host.poll_network(T0 + 4_000).expect("host poll");
        let events = second.poll_network(T0 + 4_000).expect("second poll");
        assert!(matches!(events[0], NetEvent::Joined { .. }));
        assert_eq!(second.status(), GuestStatus::Connected);
        assert_eq!(host.status(), HostStatus::Connected);
    }

    #[test]
    fn join_timeout_disconnects_direct_guest_when_host_silent() {
        let net = InMemoryNetwork::new();
        let host_transport = net.endpoint(DEFAULT_PORT).expect("host endpoint");
        let host = HostSession::new(host_transport, HostConfig::default()).expect("host");
        let guest_transport = net.endpoint(0).expect("guest endpoint");
        let mut guest = GuestSession::connect_direct(
            guest_transport,
            host.local_addr(),
            GuestConfig::default(),
        )
        .expect("guest");
        assert_eq!(guest.status(), GuestStatus::Joining);
        // First poll establishes the join deadline; the host never answers.
        assert!(guest.poll_network(T0).expect("first poll").is_empty());
        assert_eq!(guest.status(), GuestStatus::Joining);
        let events = guest.poll_network(T0 + DEFAULT_TIMEOUT_MS).expect("poll");
        assert_eq!(guest.status(), GuestStatus::Disconnected);
        assert_eq!(
            events,
            vec![NetEvent::Disconnected {
                reason: DisconnectReason::Timeout
            }]
        );
        drop(host);
    }

    #[test]
    fn explicit_disconnect_from_either_side_is_reported() {
        // Guest leaves gracefully.
        let net = InMemoryNetwork::new();
        let (mut host, mut guest, _, _) = connect_direct_rig(&net);
        guest.close(DisconnectReason::Normal).expect("guest close");
        assert_eq!(guest.status(), GuestStatus::Disconnected);
        let events = host.poll_network(T0 + 50).expect("host poll");
        assert!(events.iter().any(|event| matches!(
            event,
            NetEvent::GuestDisconnected {
                reason: DisconnectReason::Normal
            }
        )));
        assert_eq!(host.status(), HostStatus::Listening);
        // Inputs after close are ignored and sending stops.
        let sent_before = guest.stats().inputs_sent;
        guest.step_tick().expect("step after close");
        assert_eq!(guest.stats().inputs_sent, sent_before);

        // Host closes gracefully.
        let net = InMemoryNetwork::new();
        let (mut host, mut guest, _, _) = connect_direct_rig(&net);
        host.close(DisconnectReason::Shutdown).expect("host close");
        assert_eq!(host.status(), HostStatus::Closed);
        // Closed host ignores probes/joins and does not simulate.
        let tick_before = host.tick();
        host.step_tick().expect("tick while closed");
        assert_eq!(host.tick(), tick_before);
        let events = guest.poll_network(T0 + 50).expect("guest poll");
        assert_eq!(guest.status(), GuestStatus::Disconnected);
        assert_eq!(
            events,
            vec![NetEvent::Disconnected {
                reason: DisconnectReason::Shutdown
            }]
        );
        let events = host.poll_network(T0 + 60).expect("closed host poll");
        assert!(events.is_empty());
    }

    #[test]
    fn ping_pong_measures_round_trip_time_both_directions() {
        let net = InMemoryNetwork::new();
        let (mut host, mut guest, _, _) = connect_direct_rig(&net);
        let host_config = host.config().clone();
        let guest_config = guest.config().clone();
        assert_eq!(host_config.ping_interval_ms, DEFAULT_PING_INTERVAL_MS);
        assert_eq!(guest_config.ping_interval_ms, DEFAULT_PING_INTERVAL_MS);

        // First ping is scheduled one interval after the handshake (T0 + 500).
        let host_t1 = T0 + host_config.ping_interval_ms;
        let guest_t1 = T0 + guest_config.ping_interval_ms;
        let packets_before = host.stats().packets_sent;
        let events = host.poll_network(host_t1 - 1).expect("not due yet");
        assert!(events.is_empty());
        assert_eq!(host.stats().packets_sent, packets_before);
        assert_eq!(host.rtt_ms(), None);

        // Host sends Ping at T0+500; guest answers at T0+520; host receives at T0+550.
        host.poll_network(host_t1).expect("host ping");
        assert_eq!(host.stats().packets_sent, packets_before + 1);
        assert_eq!(host.rtt_ms(), None);
        let events = guest.poll_network(host_t1 + 20).expect("guest pong+ping");
        assert!(events.is_empty());
        assert_eq!(host.rtt_ms(), None);
        host.poll_network(host_t1 + 50).expect("host receives pong");
        assert_eq!(host.rtt_ms(), Some(50));
        guest
            .poll_network(host_t1 + 70)
            .expect("guest receives pong");
        assert_eq!(guest.rtt_ms(), Some(50));

        // Next ping waits for another full interval. Check the guest before the host
        // sends its next ping (otherwise the guest would answer with a Pong).
        let guest_packets = guest.stats().packets_sent;
        guest
            .poll_network(guest_t1 + guest_config.ping_interval_ms - 1)
            .expect("guest not due");
        assert_eq!(guest.stats().packets_sent, guest_packets);
        let packets_after = host.stats().packets_sent;
        host.poll_network(host_t1 + host_config.ping_interval_ms - 1)
            .expect("host not due");
        assert_eq!(host.stats().packets_sent, packets_after);
        host.poll_network(host_t1 + host_config.ping_interval_ms)
            .expect("host due");
        assert!(host.stats().packets_sent > packets_after);
    }

    #[test]
    fn ping_keeps_connection_alive_beyond_timeout() {
        let net = InMemoryNetwork::new();
        let (mut host, mut guest, _, _) = connect_direct_rig(&net);
        // Advance in 500 ms steps well past timeout: pings/snapshots keep both alive.
        for step in 1..=20_u64 {
            let now = T0 + step * 500;
            host.poll_network(now).expect("host poll");
            guest.poll_network(now).expect("guest poll");
            guest.step_tick().expect("guest input");
            host.poll_network(now).expect("host poll input");
            for _ in 0..30 {
                host.step_tick().expect("host tick");
            }
            guest.poll_network(now).expect("guest poll");
        }
        assert_eq!(host.status(), HostStatus::Connected);
        assert_eq!(guest.status(), GuestStatus::Connected);
        // RTT was measured by both endpoints.
        assert!(host.rtt_ms().is_some() || guest.rtt_ms().is_some());
    }

    // ----- Broadcast / malformed traffic robustness -----

    #[test]
    fn host_ignores_garbage_and_wrong_direction_messages() {
        let net = InMemoryNetwork::new();
        let (mut host, mut guest, host_addr, guest_addr) = connect_direct_rig(&net);
        // Garbage from an arbitrary endpoint must not break the session.
        let attacker = SocketAddr::from(([127, 0, 0, 1], 49_500));
        for payload in [vec![], vec![1, 2, 3], vec![0xFF; 100], b"3NET".to_vec()] {
            net.inject(attacker, host_addr, payload).expect("inject");
        }
        host.poll_network(T0 + 10).expect("host poll");
        assert_eq!(host.status(), HostStatus::Connected);
        assert!(host.stats().packets_dropped >= 4);

        // A valid Snapshot sent to the host is ignored, not echoed or applied.
        net.inject(guest_addr, host_addr, make_snapshot_packet(5, 0))
            .expect("inject snapshot to host");
        host.poll_network(T0 + 20).expect("host poll snapshot");
        assert_eq!(host.status(), HostStatus::Connected);

        // Huge datagram (buffer overflow path) is dropped cleanly.
        net.inject(attacker, host_addr, vec![0xAA; MAX_PACKET_SIZE + 50])
            .expect("inject huge");
        host.poll_network(T0 + 30).expect("host poll huge");
        assert_eq!(host.status(), HostStatus::Connected);

        // Session still works: guest input is processed and a snapshot arrives.
        guest.set_local_input(MoveInput::new(1.0, 0.0, false).expect("input"));
        round(&mut host, &mut guest, T0 + 40);
        let (_, guest_events) = round(&mut host, &mut guest, T0 + 56);
        assert!(guest_events
            .iter()
            .any(|event| matches!(event, NetEvent::Snapshot(_))));
    }

    #[test]
    fn guest_ignores_packets_from_foreign_sources() {
        let net = InMemoryNetwork::new();
        let (mut host, mut guest, host_addr, guest_addr) = connect_direct_rig(&net);
        let now = T0 + 10;
        // Snapshot/Welcome/Error from a foreign address must not change state.
        let stranger = SocketAddr::from(([127, 0, 0, 1], 49_700));
        net.inject(stranger, guest_addr, make_snapshot_packet(99, 0))
            .expect("inject snapshot");
        net.inject(
            stranger,
            guest_addr,
            Packet {
                flags: 0,
                message: NetMessage::Disconnect {
                    reason: DisconnectReason::Kicked,
                },
            }
            .encode()
            .expect("encode"),
        )
        .expect("inject disconnect");
        let events = guest.poll_network(now).expect("guest poll");
        assert!(events.is_empty());
        assert_eq!(guest.status(), GuestStatus::Connected);
        assert_eq!(guest.latest_snapshot(), None);

        // A spoofed Ping from a foreign address does not refresh liveness or get a Pong.
        net.inject(
            stranger,
            guest_addr,
            Packet {
                flags: 0,
                message: NetMessage::Ping { nonce: 1 },
            }
            .encode()
            .expect("encode"),
        )
        .expect("inject ping");
        guest.poll_network(T0 + 20).expect("guest poll ping");
        // Timeout still fires based on real host activity.
        let events = guest
            .poll_network(T0 + DEFAULT_TIMEOUT_MS)
            .expect("guest timeout");
        assert_eq!(guest.status(), GuestStatus::Disconnected);
        assert!(matches!(
            events.as_slice(),
            [NetEvent::Disconnected {
                reason: DisconnectReason::Timeout
            }]
        ));
        // Host side unaffected by the guest's local timeout until its own timer.
        let _ = &mut host;
        let _ = host_addr;
    }

    #[test]
    fn guest_input_send_requires_connection() {
        let net = InMemoryNetwork::new();
        let host_transport = net.endpoint(DEFAULT_PORT).expect("host endpoint");
        let host = HostSession::new(host_transport, HostConfig::default()).expect("host");
        let guest_transport = net.endpoint(0).expect("guest endpoint");
        let mut guest = GuestSession::connect_direct(
            guest_transport,
            host.local_addr(),
            GuestConfig::default(),
        )
        .expect("guest");
        assert_eq!(guest.send_sequence(), 0);
        guest.step_tick().expect("step while joining");
        assert_eq!(guest.send_sequence(), 0);
        assert_eq!(guest.stats().inputs_sent, 0);
        // Invalid remote address is rejected.
        let transport = net.endpoint(0).expect("endpoint");
        assert!(matches!(
            GuestSession::connect_direct(
                transport,
                SocketAddr::from(([0, 0, 0, 0], DEFAULT_PORT)),
                GuestConfig::default()
            ),
            Err(NetError::InvalidAddress(_))
        ));
        let transport = net.endpoint(0).expect("endpoint");
        assert!(matches!(
            GuestSession::connect_direct(
                transport,
                SocketAddr::from(([127, 0, 0, 1], 0)),
                GuestConfig::default()
            ),
            Err(NetError::InvalidAddress(_))
        ));
        let transport = net.endpoint(0).expect("endpoint");
        assert!(matches!(
            GuestSession::discover_lan(transport, 0, GuestConfig::default()),
            Err(NetError::InvalidAddress(_))
        ));
        drop(host);
    }
}
