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
/// Input button bit: Kitten resonance pulse (LAN demo action). Wired as a rising-edge
/// event on the host; adding a new bit is backward-compatible for v1 peers.
pub const BUTTON_RESONANCE: u8 = 0x02;
/// All input button bits understood by protocol version 1.
pub const KNOWN_BUTTONS: u8 = BUTTON_JUMP | BUTTON_RESONANCE;

/// Wire message type codes.
pub const MSG_DISCOVER: u8 = 0x01;
/// Wire message type code: host offer carrying `SessionInfo`.
pub const MSG_OFFER: u8 = 0x02;
/// Wire message type code: guest join request.
pub const MSG_JOIN_REQUEST: u8 = 0x03;
/// Wire message type code: host welcome carrying `WelcomeInfo`.
pub const MSG_WELCOME: u8 = 0x04;
/// Wire message type code: guest input frame.
pub const MSG_INPUT: u8 = 0x05;
/// Wire message type code: authoritative movement snapshot.
pub const MSG_SNAPSHOT: u8 = 0x06;
/// Wire message type code: round-trip latency probe.
pub const MSG_PING: u8 = 0x07;
/// Wire message type code: round-trip latency reply.
pub const MSG_PONG: u8 = 0x08;
/// Wire message type code: session disconnect with a reason.
pub const MSG_DISCONNECT: u8 = 0x09;
/// Wire message type code: protocol or session error.
pub const MSG_ERROR: u8 = 0x0A;
/// Host-authoritative world/mechanism/animation state snapshot.
pub const MSG_WORLD_SNAPSHOT: u8 = 0x0B;
/// Cooperative action request/result (ready/commit/attach).
pub const MSG_COOP_ACTION: u8 = 0x0C;
/// Reliable world events batch.
pub const MSG_WORLD_EVENTS: u8 = 0x0D;
/// Event receipt/acknowledgement.
pub const MSG_EVENT_ACK: u8 = 0x0E;
/// Resync/desync recovery request.
pub const MSG_RESYNC_REQUEST: u8 = 0x0F;
/// Resync response carrying authoritative world state and last event seq.
pub const MSG_RESYNC_RESPONSE: u8 = 0x10;

/// Maximum mechanisms carried in a world snapshot.
pub const MAX_MECHANISMS: usize = 32;
/// Maximum cooperative actions tracked by host state.
pub const MAX_COOP_ACTIONS: usize = 16;
/// Maximum world events in one batch / retained ring.
pub const MAX_WORLD_EVENTS: usize = 32;
/// Maximum animation states carried in a world snapshot.
pub const MAX_ANIMATION_STATES: usize = 8;
/// Lobby state update message.
pub const MSG_LOBBY_STATE: u8 = 0x11;
/// Lobby ready/role selection message.
pub const MSG_LOBBY_UPDATE: u8 = 0x12;
/// Match start message.
pub const MSG_MATCH_START: u8 = 0x13;
/// Invite/reconnect token length bound.
pub const MAX_INVITE_CODE_BYTES: usize = 32;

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
    Os {
        /// Socket operation that failed.
        operation: &'static str,
        /// Raw OS or Winsock error code.
        code: i32,
    },
    /// Address is syntactically or semantically invalid for this operation.
    InvalidAddress(String),
    /// Caller passed an invalid argument (empty buffer, bad size, ...).
    InvalidArgument(&'static str),
    /// Datagram exceeds the UDP/transport payload limit.
    DatagramTooLarge {
        /// Actual datagram length in bytes.
        len: usize,
        /// Maximum permitted datagram length in bytes.
        max: usize,
    },
    /// Receive buffer was smaller than the incoming datagram (datagram discarded).
    DatagramTruncated {
        /// Size of the receive buffer in bytes.
        capacity: usize,
    },
    /// Packet does not start with `3NET`.
    InvalidMagic([u8; 4]),
    /// Protocol version in the header is not [`PROTOCOL_VERSION`].
    UnsupportedVersion {
        /// Version found in the packet header.
        found: u16,
        /// Version supported by this build.
        expected: u16,
    },
    /// Header message type is unknown.
    UnknownMessageType(u8),
    /// Header contains flag bits not defined for this protocol version.
    InvalidFlags(u8),
    /// Buffer is shorter than the header/payload lengths require.
    Truncated {
        /// Required byte count.
        expected: usize,
        /// Available byte count.
        actual: usize,
    },
    /// Buffer is longer than the declared header/payload length.
    TrailingBytes {
        /// Number of unexpected trailing bytes.
        extra: usize,
    },
    /// Declared payload length exceeds [`MAX_PAYLOAD_SIZE`].
    PayloadTooLarge {
        /// Declared or actual payload length in bytes.
        len: usize,
        /// Maximum permitted payload length in bytes.
        max: usize,
    },
    /// Message body failed semantic validation.
    InvalidMessage {
        /// Message type code that failed validation.
        message_type: u8,
        /// Static description of the validation failure.
        reason: &'static str,
    },
    /// Player slot is outside `0..=1`.
    InvalidSlot(u8),
    /// Enum-like byte field has an unknown value.
    InvalidEnum {
        /// Name of the enum field.
        what: &'static str,
        /// Unknown raw byte value.
        value: u8,
    },
    /// Float field is `NaN` or infinite.
    NonFiniteFloat,
    /// UTF-8 string exceeds [`MAX_STRING_BYTES`].
    StringTooLong {
        /// Actual encoded length in bytes.
        len: usize,
        /// Maximum permitted encoded length in bytes.
        max: usize,
    },
    /// String is empty, invalid UTF-8, or contains control characters.
    InvalidString,
    /// Session configuration is invalid.
    InvalidConfig(&'static str),
    /// `advance` received a non-finite or negative delta.
    InvalidDelta,
    /// A bounded queue reached capacity.
    QueueFull {
        /// Name of the bounded resource.
        what: &'static str,
        /// Configured maximum capacity.
        capacity: usize,
    },
    /// Operation is not valid in the current session state.
    InvalidState(&'static str),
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
            Self::InvalidState(reason) => {
                write!(f, "недопустимое состояние сессии: {reason}")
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
    /// Clean disconnect initiated by either side.
    Normal,
    /// Peer timed out without traffic.
    Timeout,
    /// Peer was kicked by the host.
    Kicked,
    /// Protocol version mismatch during handshake.
    VersionMismatch,
    /// Session has no free player slot.
    SessionFull,
    /// Malformed or invalid protocol data.
    ProtocolError,
    /// Session is shutting down.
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
    /// No free player slots remain.
    SessionFull,
    /// Protocol version mismatch.
    VersionMismatch,
    /// Join token does not match the session.
    BadToken,
    /// Requested feature is unsupported.
    Unsupported,
    /// Session timed out.
    Timeout,
    /// Protocol violation detected.
    Protocol,
    /// Malformed packet received.
    InvalidPacket,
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
            Self::InvalidPacket => 7,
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
            7 => Ok(Self::InvalidPacket),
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
    /// Session identifier used to correlate discovery and joins.
    pub session_id: u32,
    /// UDP port on which the host listens.
    pub host_port: u16,
    /// Maximum supported player count.
    pub max_players: u8,
    /// Current connected player count.
    pub players: u8,
    /// Host display name.
    pub host_name: String,
}

/// Host acceptance returned in response to a valid `JoinRequest`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WelcomeInfo {
    /// Assigned player slot.
    pub slot: u8,
    /// Session identifier.
    pub session_id: u32,
    /// Reconnect/join token for the assigned slot.
    pub token: u32,
    /// Host simulation tick at handshake time.
    pub host_tick: u32,
    /// Host display name.
    pub host_name: String,
}

/// Validated movement/jump input. Fields are private so an invalid axis value can never
/// enter the session; construct through [`MoveInput::new`] or [`MoveInput::NEUTRAL`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoveInput {
    move_x: f32,
    move_z: f32,
    jump: bool,
    resonance: bool,
}

impl MoveInput {
    /// Neutral input: no movement, no jump, no resonance.
    pub const NEUTRAL: Self = Self {
        move_x: 0.0,
        move_z: 0.0,
        jump: false,
        resonance: false,
    };

    /// Validate and create input. Axes must be finite and within `[-1, 1]`.
    pub fn new(move_x: f32, move_z: f32, jump: bool) -> Result<Self, NetError> {
        Self::with_resonance(move_x, move_z, jump, false)
    }

    /// Validate and create input with an explicit resonance action bit.
    /// Axes must be finite and within `[-1, 1]`.
    pub fn with_resonance(
        move_x: f32,
        move_z: f32,
        jump: bool,
        resonance: bool,
    ) -> Result<Self, NetError> {
        validate_axis(move_x)?;
        validate_axis(move_z)?;
        Ok(Self {
            move_x,
            move_z,
            jump,
            resonance,
        })
    }

    #[must_use]
    /// Return the raw horizontal movement input on X.
    pub const fn move_x(self) -> f32 {
        self.move_x
    }

    #[must_use]
    /// Return the raw horizontal movement input on Z.
    pub const fn move_z(self) -> f32 {
        self.move_z
    }

    #[must_use]
    /// Whether jump is requested.
    pub const fn jump(self) -> bool {
        self.jump
    }

    /// Whether the resonance action button is held (Kitten pulse trigger).
    #[must_use]
    pub const fn resonance(self) -> bool {
        self.resonance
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
    /// Input sequence number mirrored in the packet header.
    pub sequence: u16,
    /// Player slot that produced the input.
    pub slot: u8,
    /// Session token of the player.
    pub token: u32,
    /// Validated movement input payload.
    pub input: MoveInput,
}

/// Replicated state of one character.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayerState {
    /// Player slot index.
    pub slot: u8,
    /// World position in meters (`[x, y, z]`, `y` up, floor at `y = 0`).
    pub position: [f32; 3],
    /// Vertical velocity in metres per second.
    pub velocity_y: f32,
    /// Yaw angle in radians.
    pub yaw: f32,
    /// Whether the player is grounded.
    pub grounded: bool,
}

/// Authoritative world snapshot. `last_input_seq` mirrors the header ack field.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    /// Simulation tick of the snapshot.
    pub tick: u32,
    /// Last processed guest input sequence number.
    pub last_input_seq: u16,
    /// Per-slot player states.
    pub players: Vec<PlayerState>,
}

/// Kind of a replicated world mechanism.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MechanismKind {
    /// Toggle lever mechanism.
    Lever,
    /// Opening or closing gate mechanism.
    Gate,
    /// Portal activation mechanism.
    Portal,
    /// Latch mechanism.
    Latch,
    /// Rune activation mechanism.
    Rune,
}

impl MechanismKind {
    fn code(self) -> u8 {
        match self {
            Self::Lever => 1,
            Self::Gate => 2,
            Self::Portal => 3,
            Self::Latch => 4,
            Self::Rune => 5,
        }
    }

    fn from_code(code: u8) -> Result<Self, NetError> {
        match code {
            1 => Ok(Self::Lever),
            2 => Ok(Self::Gate),
            3 => Ok(Self::Portal),
            4 => Ok(Self::Latch),
            5 => Ok(Self::Rune),
            _ => Err(NetError::InvalidMessage {
                message_type: MSG_WORLD_SNAPSHOT,
                reason: "неизвестный тип механизма",
            }),
        }
    }
}

/// Replicated mechanism state. `value` is a compact scalar (0/1 for switches,
/// phase/index for runes/portals); `target` is an optional linked mechanism id.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MechanismState {
    /// Unique mechanism identifier (nonzero).
    pub id: u16,
    /// Mechanism kind.
    pub kind: MechanismKind,
    /// Whether the mechanism is active.
    pub active: bool,
    /// Compact mechanism scalar value.
    pub value: u16,
    /// Optional linked mechanism identifier.
    pub target: u16,
    /// Remaining cooldown in ticks.
    pub cooldown_ticks: u16,
}

impl MechanismState {
    fn validate(&self, message_type: u8) -> Result<(), NetError> {
        if self.id == 0 {
            return Err(NetError::InvalidMessage {
                message_type,
                reason: "id механизма не может быть 0",
            });
        }
        if self.value > 4096 {
            return Err(NetError::InvalidMessage {
                message_type,
                reason: "value механизма вне лимита",
            });
        }
        if self.cooldown_ticks > 6000 {
            return Err(NetError::InvalidMessage {
                message_type,
                reason: "cooldown_ticks вне лимита",
            });
        }
        Ok(())
    }
}

/// Replicated animation/controller state marker (deterministic, compact).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AnimationNetState {
    /// Entity slot that owns the animation.
    pub entity_slot: u8,
    /// Animation clip identifier.
    pub clip_id: u16,
    /// Current animation frame index.
    pub frame: u16,
    /// Whether the animation is playing.
    pub playing: bool,
}

impl AnimationNetState {
    fn validate(self, message_type: u8) -> Result<(), NetError> {
        if self.entity_slot >= MAX_PLAYERS {
            return Err(NetError::InvalidSlot(self.entity_slot));
        }
        if self.clip_id > 4096 || self.frame > 10_000 {
            return Err(NetError::InvalidMessage {
                message_type,
                reason: "animation state вне лимита",
            });
        }
        Ok(())
    }
}

/// Host-authoritative world state replicated to clients.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorldState {
    /// World simulation tick.
    pub tick: u32,
    /// Monotonic world revision counter.
    pub revision: u32,
    /// Bounded list of mechanism states.
    pub mechanisms: Vec<MechanismState>,
    /// Bounded list of animation states.
    pub animations: Vec<AnimationNetState>,
}

impl WorldState {
    #[must_use]
    /// Create an empty world state at tick zero.
    pub fn empty() -> Self {
        Self {
            tick: 0,
            revision: 0,
            mechanisms: Vec::new(),
            animations: Vec::new(),
        }
    }

    fn validate(&self, message_type: u8) -> Result<(), NetError> {
        if self.mechanisms.len() > MAX_MECHANISMS {
            return Err(NetError::InvalidMessage {
                message_type,
                reason: "слишком много механизмов",
            });
        }
        if self.animations.len() > MAX_ANIMATION_STATES {
            return Err(NetError::InvalidMessage {
                message_type,
                reason: "слишком много animation states",
            });
        }
        for mechanism in &self.mechanisms {
            mechanism.validate(message_type)?;
        }
        for index in 1..self.mechanisms.len() {
            if self.mechanisms[index - 1].id >= self.mechanisms[index].id {
                return Err(NetError::InvalidMessage {
                    message_type,
                    reason: "mechanisms должны быть отсортированы по id без дублей",
                });
            }
        }
        for animation in &self.animations {
            animation.validate(message_type)?;
        }
        Ok(())
    }

    /// Deterministic compact hash for desync detection.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        fn mix(hash: &mut u64, bytes: &[u8]) {
            for byte in bytes {
                *hash ^= u64::from(*byte);
                *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        mix(&mut hash, &self.tick.to_be_bytes());
        mix(&mut hash, &self.revision.to_be_bytes());
        mix(&mut hash, &(self.mechanisms.len() as u16).to_be_bytes());
        for m in &self.mechanisms {
            mix(&mut hash, &m.id.to_be_bytes());
            mix(&mut hash, &[m.kind.code(), u8::from(m.active)]);
            mix(&mut hash, &m.value.to_be_bytes());
            mix(&mut hash, &m.target.to_be_bytes());
            mix(&mut hash, &m.cooldown_ticks.to_be_bytes());
        }
        mix(&mut hash, &(self.animations.len() as u16).to_be_bytes());
        for a in &self.animations {
            mix(&mut hash, &[a.entity_slot, u8::from(a.playing)]);
            mix(&mut hash, &a.clip_id.to_be_bytes());
            mix(&mut hash, &a.frame.to_be_bytes());
        }
        hash
    }
}

/// Cooperative action kind.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CoopActionKind {
    /// Request cooperative action readiness.
    Ready,
    /// Commit the cooperative action.
    Commit,
    /// Attach players to the cooperative action.
    Attach,
    /// Detach players from the cooperative action.
    Detach,
}

impl CoopActionKind {
    fn code(self) -> u8 {
        match self {
            Self::Ready => 1,
            Self::Commit => 2,
            Self::Attach => 3,
            Self::Detach => 4,
        }
    }

    fn from_code(code: u8) -> Result<Self, NetError> {
        match code {
            1 => Ok(Self::Ready),
            2 => Ok(Self::Commit),
            3 => Ok(Self::Attach),
            4 => Ok(Self::Detach),
            _ => Err(NetError::InvalidMessage {
                message_type: MSG_COOP_ACTION,
                reason: "неизвестный тип coop action",
            }),
        }
    }
}

/// Cooperative action phase.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CoopActionPhase {
    /// Action is pending host validation.
    Pending,
    /// Action is ready to commit.
    Ready,
    /// Action was committed and executed.
    Committed,
    /// Action was rejected.
    Rejected,
}

impl CoopActionPhase {
    fn code(self) -> u8 {
        match self {
            Self::Pending => 1,
            Self::Ready => 2,
            Self::Committed => 3,
            Self::Rejected => 4,
        }
    }

    fn from_code(code: u8) -> Result<Self, NetError> {
        match code {
            1 => Ok(Self::Pending),
            2 => Ok(Self::Ready),
            3 => Ok(Self::Committed),
            4 => Ok(Self::Rejected),
            _ => Err(NetError::InvalidMessage {
                message_type: MSG_COOP_ACTION,
                reason: "неизвестная фаза coop action",
            }),
        }
    }
}

/// Cooperative action replicated/negotiated by host.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CoopAction {
    /// Unique action identifier (nonzero).
    pub action_id: u32,
    /// Slot of the player performing the action.
    pub actor_slot: u8,
    /// Target mechanism or object identifier (nonzero).
    pub target_id: u16,
    /// Cooperative action kind.
    pub kind: CoopActionKind,
    /// Current action phase.
    pub phase: CoopActionPhase,
}

impl CoopAction {
    fn validate(&self, message_type: u8) -> Result<(), NetError> {
        if self.action_id == 0 {
            return Err(NetError::InvalidMessage {
                message_type,
                reason: "action_id не может быть 0",
            });
        }
        if self.actor_slot >= MAX_PLAYERS {
            return Err(NetError::InvalidSlot(self.actor_slot));
        }
        if self.target_id == 0 {
            return Err(NetError::InvalidMessage {
                message_type,
                reason: "target_id не может быть 0",
            });
        }
        Ok(())
    }
}

/// Kind of world event.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorldEventKind {
    /// A mechanism state changed.
    MechanismChanged,
    /// A cooperative action phase changed.
    CoopPhaseChanged,
    /// A player attached to a cooperative action.
    PlayerAttached,
    /// A player detached from a cooperative action.
    PlayerDetached,
    /// A desync was detected.
    DesyncDetected,
}

impl WorldEventKind {
    fn code(self) -> u8 {
        match self {
            Self::MechanismChanged => 1,
            Self::CoopPhaseChanged => 2,
            Self::PlayerAttached => 3,
            Self::PlayerDetached => 4,
            Self::DesyncDetected => 5,
        }
    }

    fn from_code(code: u8) -> Result<Self, NetError> {
        match code {
            1 => Ok(Self::MechanismChanged),
            2 => Ok(Self::CoopPhaseChanged),
            3 => Ok(Self::PlayerAttached),
            4 => Ok(Self::PlayerDetached),
            5 => Ok(Self::DesyncDetected),
            _ => Err(NetError::InvalidMessage {
                message_type: MSG_WORLD_EVENTS,
                reason: "неизвестный тип world event",
            }),
        }
    }
}

/// Reliable world event with sequence for ack/retry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorldEvent {
    /// Monotonic event sequence number (nonzero).
    pub seq: u32,
    /// Event kind.
    pub kind: WorldEventKind,
    /// Subject mechanism or object identifier.
    pub subject_id: u16,
    /// Event payload scalar.
    pub value: u16,
    /// Slot of the player that caused the event.
    pub actor_slot: u8,
}

impl WorldEvent {
    fn validate(&self, message_type: u8) -> Result<(), NetError> {
        if self.seq == 0 {
            return Err(NetError::InvalidMessage {
                message_type,
                reason: "event seq не может быть 0",
            });
        }
        if self.actor_slot >= MAX_PLAYERS {
            return Err(NetError::InvalidSlot(self.actor_slot));
        }
        Ok(())
    }
}

/// Event acknowledgement.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EventAck {
    /// Highest world event sequence processed by the peer.
    pub last_event_seq: u32,
}

/// Desync report from client.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DesyncReport {
    /// Tick at which the desync was observed.
    pub tick: u32,
    /// Expected state hash.
    pub expected_hash: u64,
    /// Actual state hash computed locally.
    pub actual_hash: u64,
}

/// Player role in the two-player asymmetric co-op.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlayerRole {
    /// Knight role (host-side sword fighter).
    Knight,
    /// Kitten role (guest-side companion).
    Kitten,
    /// Spectator role without player control.
    Spectator,
}

impl PlayerRole {
    fn code(self) -> u8 {
        match self {
            Self::Knight => 1,
            Self::Kitten => 2,
            Self::Spectator => 3,
        }
    }

    fn from_code(code: u8) -> Result<Self, NetError> {
        match code {
            1 => Ok(Self::Knight),
            2 => Ok(Self::Kitten),
            3 => Ok(Self::Spectator),
            _ => Err(NetError::InvalidMessage {
                message_type: MSG_LOBBY_STATE,
                reason: "неизвестная роль игрока",
            }),
        }
    }
}

/// Lobby slot state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LobbySlot {
    /// Slot index.
    pub slot: u8,
    /// Whether the slot contains a player.
    pub occupied: bool,
    /// Whether the slot is ready to start.
    pub ready: bool,
    /// Selected player role.
    pub role: PlayerRole,
    /// Player display name.
    pub name: String,
}

impl LobbySlot {
    fn validate(&self, message_type: u8) -> Result<(), NetError> {
        if self.slot >= MAX_PLAYERS {
            return Err(NetError::InvalidSlot(self.slot));
        }
        validate_name(&self.name)?;
        if !self.occupied && self.ready {
            return Err(NetError::InvalidMessage {
                message_type,
                reason: "пустой слот не может быть ready",
            });
        }
        Ok(())
    }
}

/// Lobby/session state replicated by host.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LobbyState {
    /// Session identifier (nonzero).
    pub session_id: u32,
    /// Invite or reconnect code.
    pub invite_code: String,
    /// Whether the match has started.
    pub started: bool,
    /// Player slots ordered by slot index.
    pub slots: Vec<LobbySlot>,
}

impl LobbyState {
    fn validate(&self, message_type: u8) -> Result<(), NetError> {
        if self.session_id == 0 {
            return Err(NetError::InvalidMessage {
                message_type,
                reason: "session_id не может быть 0",
            });
        }
        validate_invite_code(&self.invite_code, message_type)?;
        if self.slots.len() != usize::from(MAX_PLAYERS) {
            return Err(NetError::InvalidMessage {
                message_type,
                reason: "ожидается ровно 2 слота",
            });
        }
        for (index, slot) in self.slots.iter().enumerate() {
            slot.validate(message_type)?;
            if slot.slot as usize != index {
                return Err(NetError::InvalidMessage {
                    message_type,
                    reason: "слоты должны идти по порядку 0,1",
                });
            }
        }
        Ok(())
    }
}

fn validate_invite_code(code: &str, message_type: u8) -> Result<(), NetError> {
    let bytes = code.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_INVITE_CODE_BYTES {
        return Err(NetError::InvalidMessage {
            message_type,
            reason: "некорректная длина invite code",
        });
    }
    if !code
        .chars()
        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '-')
    {
        return Err(NetError::InvalidMessage {
            message_type,
            reason: "invite code должен быть ASCII [A-Z0-9-]",
        });
    }
    Ok(())
}

/// Every protocol message for version 1 (extended with backward-compatible
/// world/coop/event/resync messages).
#[derive(Clone, Debug, PartialEq)]
pub enum NetMessage {
    /// LAN discovery probe from a guest.
    Discover {
        /// Nonce identifying the probe.
        probe_id: u32,
    },
    /// Host announcement answering a discovery probe.
    Offer(SessionInfo),
    /// Guest request to join a session.
    JoinRequest {
        /// Random nonce chosen by the joining guest.
        client_nonce: u32,
        /// Guest display name.
        name: String,
    },
    /// Host acceptance with assigned slot and token.
    Welcome(WelcomeInfo),
    /// Guest input frame.
    Input(PlayerInput),
    /// Authoritative movement snapshot.
    Snapshot(Snapshot),
    /// Round-trip latency probe.
    Ping {
        /// Probe nonce echoed in the reply.
        nonce: u32,
    },
    /// Round-trip latency reply.
    Pong {
        /// Nonce echoed from the probe.
        nonce: u32,
    },
    /// Session disconnect notification.
    Disconnect {
        /// Reason for the disconnect.
        reason: DisconnectReason,
    },
    /// Protocol or session error.
    Error {
        /// Machine-readable error code.
        code: ErrorCode,
        /// Human-readable error description.
        message: String,
    },
    /// Authoritative world, mechanism, and animation state.
    WorldSnapshot(WorldState),
    /// Cooperative action request or phase update.
    CoopAction(CoopAction),
    /// Batch of reliable world events.
    WorldEvents {
        /// World events in transmission order.
        events: Vec<WorldEvent>,
    },
    /// Acknowledgement of received world events.
    EventAck(EventAck),
    /// Request for a full authoritative resync.
    ResyncRequest {
        /// Last world event sequence processed by the guest.
        last_event_seq: u32,
        /// Optional desync report attached to the request.
        report: Option<DesyncReport>,
    },
    /// Authoritative world state resync response.
    ResyncResponse {
        /// Full authoritative world state.
        world: WorldState,
        /// Last event sequence covered by the response.
        last_event_seq: u32,
    },
    /// Replicated lobby state.
    LobbyState(LobbyState),
    /// Guest lobby ready/role update.
    LobbyUpdate {
        /// Player slot sending the update.
        slot: u8,
        /// Session token validating the update.
        token: u32,
        /// Whether the player is ready.
        ready: bool,
        /// Selected player role.
        role: PlayerRole,
    },
    /// Match start notification.
    MatchStart {
        /// Session identifier starting the match.
        session_id: u32,
    },
}

impl NetMessage {
    #[must_use]
    /// Return the wire message type code for this message.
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
            Self::WorldSnapshot(_) => MSG_WORLD_SNAPSHOT,
            Self::CoopAction(_) => MSG_COOP_ACTION,
            Self::WorldEvents { .. } => MSG_WORLD_EVENTS,
            Self::EventAck(_) => MSG_EVENT_ACK,
            Self::ResyncRequest { .. } => MSG_RESYNC_REQUEST,
            Self::ResyncResponse { .. } => MSG_RESYNC_RESPONSE,
            Self::LobbyState(_) => MSG_LOBBY_STATE,
            Self::LobbyUpdate { .. } => MSG_LOBBY_UPDATE,
            Self::MatchStart { .. } => MSG_MATCH_START,
        }
    }
}

/// Wire packet: transport hint flags plus one message. Header sequence/ack and payload
/// length are derived from the message, so encoding is canonical and deterministic.
#[derive(Clone, Debug, PartialEq)]
pub struct Packet {
    /// Transport hint flags from `FLAG_RELIABLE` and `FLAG_BROADCAST`.
    pub flags: u8,
    /// Message body carried by the packet.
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

    fn push_u64(&mut self, value: u64) {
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

    fn read_u64(&mut self) -> Result<u64, NetError> {
        let bytes = self.take(8)?;
        Ok(u64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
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
        NetMessage::WorldSnapshot(world) => {
            encode_world_state(world, MSG_WORLD_SNAPSHOT, body)?;
            Ok((0, 0))
        }
        NetMessage::CoopAction(action) => {
            encode_coop_action(action, body)?;
            Ok((0, 0))
        }
        NetMessage::WorldEvents { events } => {
            encode_world_events(events, body)?;
            Ok((0, 0))
        }
        NetMessage::EventAck(ack) => {
            body.push_u32(ack.last_event_seq);
            Ok((0, 0))
        }
        NetMessage::ResyncRequest {
            last_event_seq,
            report,
        } => {
            encode_resync_request(*last_event_seq, report.as_ref(), body)?;
            Ok((0, 0))
        }
        NetMessage::ResyncResponse {
            world,
            last_event_seq,
        } => {
            encode_world_state(world, MSG_RESYNC_RESPONSE, body)?;
            body.push_u32(*last_event_seq);
            Ok((0, 0))
        }
        NetMessage::LobbyState(state) => {
            encode_lobby_state(state, body)?;
            Ok((0, 0))
        }
        NetMessage::LobbyUpdate {
            slot,
            token,
            ready,
            role,
        } => {
            if *slot >= MAX_PLAYERS {
                return Err(NetError::InvalidSlot(*slot));
            }
            body.push_u8(*slot);
            body.push_u32(*token);
            body.push_u8(u8::from(*ready));
            body.push_u8(role.code());
            Ok((0, 0))
        }
        NetMessage::MatchStart { session_id } => {
            if *session_id == 0 {
                return Err(NetError::InvalidMessage {
                    message_type: MSG_MATCH_START,
                    reason: "session_id не может быть 0",
                });
            }
            body.push_u32(*session_id);
            Ok((0, 0))
        }
    }
}

fn encode_resync_request(
    last_event_seq: u32,
    report: Option<&DesyncReport>,
    body: &mut Encoder,
) -> Result<(), NetError> {
    body.push_u32(last_event_seq);
    match report {
        Some(report) => {
            body.push_u8(1);
            body.push_u32(report.tick);
            body.push_u64(report.expected_hash);
            body.push_u64(report.actual_hash);
        }
        None => {
            body.push_u8(0);
        }
    }
    Ok(())
}

fn encode_world_state(
    world: &WorldState,
    message_type: u8,
    body: &mut Encoder,
) -> Result<(), NetError> {
    world.validate(message_type)?;
    if world.mechanisms.len() > MAX_MECHANISMS {
        return Err(NetError::InvalidMessage {
            message_type,
            reason: "слишком много механизмов",
        });
    }
    if world.animations.len() > MAX_ANIMATION_STATES {
        return Err(NetError::InvalidMessage {
            message_type,
            reason: "слишком много animation states",
        });
    }
    body.push_u32(world.tick);
    body.push_u32(world.revision);
    body.push_u8(
        u8::try_from(world.mechanisms.len()).map_err(|_| NetError::InvalidMessage {
            message_type,
            reason: "mechanisms count overflow",
        })?,
    );
    for mechanism in &world.mechanisms {
        body.push_u16(mechanism.id);
        body.push_u8(mechanism.kind.code());
        body.push_u8(u8::from(mechanism.active));
        body.push_u16(mechanism.value);
        body.push_u16(mechanism.target);
        body.push_u16(mechanism.cooldown_ticks);
    }
    body.push_u8(
        u8::try_from(world.animations.len()).map_err(|_| NetError::InvalidMessage {
            message_type,
            reason: "animations count overflow",
        })?,
    );
    for animation in &world.animations {
        body.push_u8(animation.entity_slot);
        body.push_u16(animation.clip_id);
        body.push_u16(animation.frame);
        body.push_u8(u8::from(animation.playing));
    }
    Ok(())
}

fn decode_world_state(cursor: &mut Decoder<'_>, message_type: u8) -> Result<WorldState, NetError> {
    let tick = cursor.read_u32()?;
    let revision = cursor.read_u32()?;
    let mechanism_count = usize::from(cursor.read_u8()?);
    if mechanism_count > MAX_MECHANISMS {
        return Err(NetError::InvalidMessage {
            message_type,
            reason: "слишком много механизмов",
        });
    }
    let mut mechanisms = Vec::with_capacity(mechanism_count);
    for _ in 0..mechanism_count {
        let mechanism = MechanismState {
            id: cursor.read_u16()?,
            kind: MechanismKind::from_code(cursor.read_u8()?).map_err(|_| {
                NetError::InvalidMessage {
                    message_type,
                    reason: "неизвестный тип механизма",
                }
            })?,
            active: cursor.read_u8()? != 0,
            value: cursor.read_u16()?,
            target: cursor.read_u16()?,
            cooldown_ticks: cursor.read_u16()?,
        };
        mechanism.validate(message_type)?;
        mechanisms.push(mechanism);
    }
    let animation_count = usize::from(cursor.read_u8()?);
    if animation_count > MAX_ANIMATION_STATES {
        return Err(NetError::InvalidMessage {
            message_type,
            reason: "слишком много animation states",
        });
    }
    let mut animations = Vec::with_capacity(animation_count);
    for _ in 0..animation_count {
        let animation = AnimationNetState {
            entity_slot: cursor.read_u8()?,
            clip_id: cursor.read_u16()?,
            frame: cursor.read_u16()?,
            playing: cursor.read_u8()? != 0,
        };
        animation.validate(message_type)?;
        animations.push(animation);
    }
    let world = WorldState {
        tick,
        revision,
        mechanisms,
        animations,
    };
    world.validate(message_type)?;
    Ok(world)
}

fn encode_coop_action(action: &CoopAction, body: &mut Encoder) -> Result<(), NetError> {
    action.validate(MSG_COOP_ACTION)?;
    body.push_u32(action.action_id);
    body.push_u8(action.actor_slot);
    body.push_u16(action.target_id);
    body.push_u8(action.kind.code());
    body.push_u8(action.phase.code());
    Ok(())
}

fn decode_coop_action(cursor: &mut Decoder<'_>) -> Result<CoopAction, NetError> {
    let action = CoopAction {
        action_id: cursor.read_u32()?,
        actor_slot: cursor.read_u8()?,
        target_id: cursor.read_u16()?,
        kind: CoopActionKind::from_code(cursor.read_u8()?)?,
        phase: CoopActionPhase::from_code(cursor.read_u8()?)?,
    };
    action.validate(MSG_COOP_ACTION)?;
    Ok(action)
}

fn encode_world_events(events: &[WorldEvent], body: &mut Encoder) -> Result<(), NetError> {
    if events.len() > MAX_WORLD_EVENTS {
        return Err(NetError::InvalidMessage {
            message_type: MSG_WORLD_EVENTS,
            reason: "слишком много world events",
        });
    }
    body.push_u8(
        u8::try_from(events.len()).map_err(|_| NetError::InvalidMessage {
            message_type: MSG_WORLD_EVENTS,
            reason: "events count overflow",
        })?,
    );
    for event in events {
        event.validate(MSG_WORLD_EVENTS)?;
        body.push_u32(event.seq);
        body.push_u8(event.kind.code());
        body.push_u16(event.subject_id);
        body.push_u16(event.value);
        body.push_u8(event.actor_slot);
    }
    Ok(())
}

fn decode_world_events(cursor: &mut Decoder<'_>) -> Result<Vec<WorldEvent>, NetError> {
    let count = usize::from(cursor.read_u8()?);
    if count > MAX_WORLD_EVENTS {
        return Err(NetError::InvalidMessage {
            message_type: MSG_WORLD_EVENTS,
            reason: "слишком много world events",
        });
    }
    let mut events = Vec::with_capacity(count);
    let mut prev_seq = 0_u32;
    for index in 0..count {
        let event = WorldEvent {
            seq: cursor.read_u32()?,
            kind: WorldEventKind::from_code(cursor.read_u8()?)?,
            subject_id: cursor.read_u16()?,
            value: cursor.read_u16()?,
            actor_slot: cursor.read_u8()?,
        };
        event.validate(MSG_WORLD_EVENTS)?;
        if index > 0 && event.seq <= prev_seq {
            return Err(NetError::InvalidMessage {
                message_type: MSG_WORLD_EVENTS,
                reason: "event seq должен строго возрастать",
            });
        }
        prev_seq = event.seq;
        events.push(event);
    }
    Ok(events)
}

fn encode_lobby_state(state: &LobbyState, body: &mut Encoder) -> Result<(), NetError> {
    state.validate(MSG_LOBBY_STATE)?;
    body.push_u32(state.session_id);
    body.push_string(&state.invite_code)?;
    body.push_u8(u8::from(state.started));
    body.push_u8(
        u8::try_from(state.slots.len()).map_err(|_| NetError::InvalidMessage {
            message_type: MSG_LOBBY_STATE,
            reason: "slots count overflow",
        })?,
    );
    for slot in &state.slots {
        slot.validate(MSG_LOBBY_STATE)?;
        body.push_u8(slot.slot);
        body.push_u8(u8::from(slot.occupied));
        body.push_u8(u8::from(slot.ready));
        body.push_u8(slot.role.code());
        body.push_string(&slot.name)?;
    }
    Ok(())
}

fn decode_lobby_state(cursor: &mut Decoder<'_>) -> Result<LobbyState, NetError> {
    let session_id = cursor.read_u32()?;
    let invite_code = cursor.read_string()?;
    validate_invite_code(&invite_code, MSG_LOBBY_STATE)?;
    let started = cursor.read_u8()? != 0;
    let count = usize::from(cursor.read_u8()?);
    if count != usize::from(MAX_PLAYERS) {
        return Err(NetError::InvalidMessage {
            message_type: MSG_LOBBY_STATE,
            reason: "ожидается ровно 2 слота",
        });
    }
    let mut slots = Vec::with_capacity(count);
    for _ in 0..count {
        let slot = LobbySlot {
            slot: cursor.read_u8()?,
            occupied: cursor.read_u8()? != 0,
            ready: cursor.read_u8()? != 0,
            role: PlayerRole::from_code(cursor.read_u8()?)?,
            name: cursor.read_string()?,
        };
        slot.validate(MSG_LOBBY_STATE)?;
        slots.push(slot);
    }
    let state = LobbyState {
        session_id,
        invite_code,
        started,
        slots,
    };
    state.validate(MSG_LOBBY_STATE)?;
    Ok(state)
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
    let mut buttons = 0_u8;
    if input.input.jump() {
        buttons |= BUTTON_JUMP;
    }
    if input.input.resonance() {
        buttons |= BUTTON_RESONANCE;
    }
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
        MSG_WORLD_SNAPSHOT => {
            ensure_zero_sequence(message_type, sequence, ack)?;
            Ok(NetMessage::WorldSnapshot(decode_world_state(
                cursor,
                MSG_WORLD_SNAPSHOT,
            )?))
        }
        MSG_COOP_ACTION => {
            ensure_zero_sequence(message_type, sequence, ack)?;
            Ok(NetMessage::CoopAction(decode_coop_action(cursor)?))
        }
        MSG_WORLD_EVENTS => {
            ensure_zero_sequence(message_type, sequence, ack)?;
            let events = decode_world_events(cursor)?;
            Ok(NetMessage::WorldEvents { events })
        }
        MSG_EVENT_ACK => {
            ensure_zero_sequence(message_type, sequence, ack)?;
            Ok(NetMessage::EventAck(EventAck {
                last_event_seq: cursor.read_u32()?,
            }))
        }
        MSG_RESYNC_REQUEST => {
            ensure_zero_sequence(message_type, sequence, ack)?;
            decode_resync_request(cursor)
        }
        MSG_RESYNC_RESPONSE => {
            ensure_zero_sequence(message_type, sequence, ack)?;
            let world = decode_world_state(cursor, MSG_RESYNC_RESPONSE)?;
            let last_event_seq = cursor.read_u32()?;
            Ok(NetMessage::ResyncResponse {
                world,
                last_event_seq,
            })
        }
        MSG_LOBBY_STATE => {
            ensure_zero_sequence(message_type, sequence, ack)?;
            Ok(NetMessage::LobbyState(decode_lobby_state(cursor)?))
        }
        MSG_LOBBY_UPDATE => {
            ensure_zero_sequence(message_type, sequence, ack)?;
            decode_lobby_update(cursor)
        }
        MSG_MATCH_START => {
            ensure_zero_sequence(message_type, sequence, ack)?;
            decode_match_start(cursor)
        }
        other => Err(NetError::UnknownMessageType(other)),
    }
}

fn decode_resync_request(cursor: &mut Decoder<'_>) -> Result<NetMessage, NetError> {
    let message_type = MSG_RESYNC_REQUEST;
    let last_event_seq = cursor.read_u32()?;
    let has_report = cursor.read_u8()?;
    let report = match has_report {
        0 => None,
        1 => Some(DesyncReport {
            tick: cursor.read_u32()?,
            expected_hash: cursor.read_u64()?,
            actual_hash: cursor.read_u64()?,
        }),
        _ => {
            return Err(NetError::InvalidMessage {
                message_type,
                reason: "некорректный флаг desync report",
            })
        }
    };
    Ok(NetMessage::ResyncRequest {
        last_event_seq,
        report,
    })
}

fn decode_lobby_update(cursor: &mut Decoder<'_>) -> Result<NetMessage, NetError> {
    let message_type = MSG_LOBBY_UPDATE;
    let slot = cursor.read_u8()?;
    if slot >= MAX_PLAYERS {
        return Err(NetError::InvalidSlot(slot));
    }
    let token = cursor.read_u32()?;
    let ready = cursor.read_u8()? != 0;
    let role = PlayerRole::from_code(cursor.read_u8()?).map_err(|_| NetError::InvalidMessage {
        message_type,
        reason: "неизвестная роль игрока",
    })?;
    Ok(NetMessage::LobbyUpdate {
        slot,
        token,
        ready,
        role,
    })
}

fn decode_match_start(cursor: &mut Decoder<'_>) -> Result<NetMessage, NetError> {
    let message_type = MSG_MATCH_START;
    let session_id = cursor.read_u32()?;
    if session_id == 0 {
        return Err(NetError::InvalidMessage {
            message_type,
            reason: "session_id не может быть 0",
        });
    }
    Ok(NetMessage::MatchStart { session_id })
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
    let input = MoveInput::with_resonance(
        move_x,
        move_z,
        buttons & BUTTON_JUMP != 0,
        buttons & BUTTON_RESONANCE != 0,
    )
    .map_err(|error| match error {
        NetError::NonFiniteFloat => NetError::NonFiniteFloat,
        _ => invalid(message_type, "ось движения вне диапазона -1..=1"),
    })?;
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
    /// Create an empty in-memory network hub for deterministic tests.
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
    /// Datagrams successfully sent.
    pub packets_sent: u64,
    /// Datagrams received and processed.
    pub packets_received: u64,
    /// Datagrams dropped or rejected.
    pub packets_dropped: u64,
    /// Total bytes sent.
    pub bytes_sent: u64,
    /// Total bytes received.
    pub bytes_received: u64,
    /// Snapshots sent by the host.
    pub snapshots_sent: u64,
    /// Snapshots received by the guest.
    pub snapshots_received: u64,
    /// Stale or duplicate snapshots discarded.
    pub stale_snapshots: u64,
    /// Input frames sent by the guest.
    pub inputs_sent: u64,
    /// Input frames processed by the host.
    pub inputs_processed: u64,
    /// Input frames dropped as stale or invalid.
    pub inputs_dropped: u64,
}

/// Session events returned by host/guest poll/advance calls.
#[derive(Clone, Debug, PartialEq)]
pub enum NetEvent {
    /// Guest discovered a host via LAN broadcast probe/offer.
    HostDiscovered {
        /// Host socket address.
        address: SocketAddr,
        /// Host session information.
        info: SessionInfo,
    },
    /// Guest handshake completed.
    Joined {
        /// Assigned player slot.
        slot: u8,
        /// Session identifier.
        session_id: u32,
        /// Host display name.
        host_name: String,
    },
    /// Guest join/connection was refused with a typed error code.
    Rejected {
        /// Machine-readable rejection code.
        code: ErrorCode,
        /// Human-readable rejection message.
        message: String,
    },
    /// Host accepted a guest.
    GuestJoined {
        /// Guest socket address.
        address: SocketAddr,
        /// Guest display name.
        name: String,
    },
    /// Host lost its guest (disconnect, timeout or shutdown).
    GuestDisconnected {
        /// Reason the guest disconnected.
        reason: DisconnectReason,
    },
    /// Guest lost its host (disconnect or timeout).
    Disconnected {
        /// Reason the host connection ended.
        reason: DisconnectReason,
    },
    /// Fresh snapshot received by the guest (stale/duplicate ticks are discarded).
    Snapshot(Snapshot),
    /// Protocol/session error reported locally.
    Error {
        /// Machine-readable error code.
        code: ErrorCode,
        /// Human-readable error description.
        message: String,
    },
}

/// Public view of the currently connected guest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GuestInfo {
    /// Guest socket address.
    pub address: SocketAddr,
    /// Guest display name.
    pub name: String,
}

/// Host configuration. Invalid values are rejected by [`HostSession::new`].
#[derive(Clone, Debug, PartialEq)]
pub struct HostConfig {
    /// Host display name.
    pub host_name: String,
    /// Session identifier (nonzero).
    pub session_id: u32,
    /// Expected guest token (nonzero).
    pub guest_token: u32,
    /// Peer inactivity timeout in milliseconds.
    pub timeout_ms: u64,
    /// Keepalive ping interval in milliseconds.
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
    /// Validate names, identifiers, intervals and timeouts.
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
    /// Guest display name.
    pub guest_name: String,
    /// Host inactivity timeout in milliseconds.
    pub timeout_ms: u64,
    /// Keepalive ping interval in milliseconds.
    pub ping_interval_ms: u64,
    /// Discovery probe interval in milliseconds.
    pub discovery_interval_ms: u64,
    /// Random nonce sent in join requests.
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
    /// Validate name, intervals and nonce.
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

/// Axis-aligned world collider for deterministic XZ movement constraints.
/// Y range is used to ignore colliders above the player step (simple 2.5D blocking).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldCollider {
    /// Minimum X bound of the collider.
    pub min_x: f32,
    /// Maximum X bound of the collider.
    pub max_x: f32,
    /// Minimum Z bound of the collider.
    pub min_z: f32,
    /// Maximum Z bound of the collider.
    pub max_z: f32,
    /// Lower Y bound of the blocking volume.
    pub min_y: f32,
    /// Upper Y bound of the blocking volume.
    pub max_y: f32,
    /// Whether the collider blocks the Knight.
    pub blocks_knight: bool,
    /// Whether the collider blocks the Kitten.
    pub blocks_kitten: bool,
    /// When false the collider is ignored.
    pub enabled: bool,
}

impl WorldCollider {
    #[must_use]
    #[allow(clippy::too_many_arguments)] // Public bounds constructor kept API-compatible.
    /// Create an enabled collider from XZ and Y bounds and role masks.
    pub const fn new(
        min_x: f32,
        max_x: f32,
        min_z: f32,
        max_z: f32,
        min_y: f32,
        max_y: f32,
        blocks_knight: bool,
        blocks_kitten: bool,
    ) -> Self {
        Self {
            min_x,
            max_x,
            min_z,
            max_z,
            min_y,
            max_y,
            blocks_knight,
            blocks_kitten,
            enabled: true,
        }
    }

    fn blocks_slot(&self, slot: u8) -> bool {
        self.enabled
            && if slot == HOST_SLOT {
                self.blocks_knight
            } else {
                self.blocks_kitten
            }
    }
}

fn collider_blocks(collider: &WorldCollider, slot: u8, y: f32) -> bool {
    if !collider.blocks_slot(slot) {
        return false;
    }
    // Ignore colliders fully above or below the player's body volume.
    let player_min_y = y;
    let player_max_y = y + if slot == HOST_SLOT { 2.0 } else { 0.7 };
    !(player_max_y <= collider.min_y || player_min_y >= collider.max_y)
}

fn resolve_axis(
    pos: &mut [f32; 3],
    radius: f32,
    slot: u8,
    axis: usize,
    colliders: &[WorldCollider],
) {
    let min_key = if axis == 0 { 0 } else { 2 };
    for collider in colliders {
        if !collider_blocks(collider, slot, pos[1]) {
            continue;
        }
        let min_a = if min_key == 0 {
            collider.min_x
        } else {
            collider.min_z
        };
        let max_a = if min_key == 0 {
            collider.max_x
        } else {
            collider.max_z
        };
        let (other_axis, other_min, other_max) = if axis == 0 {
            (2usize, collider.min_z, collider.max_z)
        } else {
            (0usize, collider.min_x, collider.max_x)
        };
        if pos[other_axis] <= other_min - radius || pos[other_axis] >= other_max + radius {
            continue;
        }
        let min_bound = min_a - radius;
        let max_bound = max_a + radius;
        if pos[axis] > min_bound && pos[axis] < max_bound {
            let left = (pos[axis] - min_bound).abs();
            let right = (max_bound - pos[axis]).abs();
            if left < right {
                pos[axis] = min_bound;
            } else {
                pos[axis] = max_bound;
            }
        }
    }
}

fn apply_world_colliders(player: &mut PlayerState, radius: f32, colliders: &[WorldCollider]) {
    if colliders.is_empty() {
        return;
    }
    // Resolve X then Z (deterministic order) to get wall sliding.
    resolve_axis(&mut player.position, radius, player.slot, 0, colliders);
    resolve_axis(&mut player.position, radius, player.slot, 2, colliders);
    // Second pass handles corner cases created by the first pass.
    resolve_axis(&mut player.position, radius, player.slot, 0, colliders);
    resolve_axis(&mut player.position, radius, player.slot, 2, colliders);
}

/// Ground/terrain query for deterministic movement. Returns `(ground_height, walkable)`.
pub type GroundQuery = fn(f32, f32, f32) -> (f32, bool);

fn sample_ground(query: Option<GroundQuery>, x: f32, z: f32, radius: f32) -> (f32, bool) {
    match query {
        Some(q) => {
            let (h, walkable) = q(x, z, radius);
            let h = if h.is_finite() { h } else { 0.0 };
            (h, walkable)
        }
        None => (0.0, true),
    }
}

/// Deterministic fixed-step character simulation used by the authoritative host and by
/// client-side prediction (NET-002).
///
/// The step uses [`TICK_SECONDS`] as the internal time base, matching
/// [`HostSession`]. `previous_jump` must persist between ticks for the same player so
/// jump-edge detection remains deterministic.
pub fn simulate_player_step(player: &mut PlayerState, input: MoveInput, previous_jump: &mut bool) {
    simulate_player(player, input, previous_jump, &[], None);
}

/// Same as [`simulate_player_step`] but applies additional deterministic world colliders.
pub fn simulate_player_step_with_colliders(
    player: &mut PlayerState,
    input: MoveInput,
    previous_jump: &mut bool,
    colliders: &[WorldCollider],
) {
    simulate_player(player, input, previous_jump, colliders, None);
}

/// Same as [`simulate_player_step_with_colliders`] but also samples terrain ground height/walkability.
pub fn simulate_player_step_with_world(
    player: &mut PlayerState,
    input: MoveInput,
    previous_jump: &mut bool,
    colliders: &[WorldCollider],
    ground: Option<GroundQuery>,
) {
    simulate_player(player, input, previous_jump, colliders, ground);
}

fn simulate_player(
    player: &mut PlayerState,
    input: MoveInput,
    previous_jump: &mut bool,
    colliders: &[WorldCollider],
    ground: Option<GroundQuery>,
) {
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
    // Safety clamp: keep the legacy arena bound (`ARENA_HALF_EXTENT - radius`) only for
    // collider-free legacy sessions. When world colliders or terrain queries are provided,
    // the arena boundary is extended (`ARENA_HALF_EXTENT + 24.0 - radius`) to accommodate
    // multi-room locations and expanded courtyards (e.g. T-123/T-193 native scenes), relying
    // on physical colliders and terrain walkability masks to prevent escaping the valid mesh.
    let base_limit = ARENA_HALF_EXTENT - radius;
    let limit = if colliders.is_empty() {
        base_limit
    } else {
        ARENA_HALF_EXTENT + 24.0 - radius
    };
    let old_x = player.position[0];
    let old_z = player.position[2];
    player.position[0] = (player.position[0] + move_x * speed * dt).clamp(-limit, limit);
    player.position[2] = (player.position[2] + move_z * speed * dt).clamp(-limit, limit);
    apply_world_colliders(player, radius, colliders);
    // Keep safety clamp after collider resolution (colliders may be misconfigured).
    player.position[0] = player.position[0].clamp(-limit, limit);
    player.position[2] = player.position[2].clamp(-limit, limit);

    // Terrain/walkability: if destination is not walkable (steep/outside rules), block move.
    let (probe_ground_y, walkable) =
        sample_ground(ground, player.position[0], player.position[2], radius);
    if !walkable {
        player.position[0] = old_x;
        player.position[2] = old_z;
    }
    let support_y = if walkable {
        probe_ground_y
    } else {
        sample_ground(ground, player.position[0], player.position[2], radius).0
    };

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
        // Follow real terrain support (raised/uneven terrain) while grounded.
        let drop = player.position[1] - support_y;
        if drop > 0.6 {
            player.grounded = false;
        } else {
            player.position[1] = support_y;
            player.velocity_y = 0.0;
        }
    }
    if !player.grounded {
        player.velocity_y -= GRAVITY * dt;
        player.position[1] += player.velocity_y * dt;
        if player.position[1] <= support_y {
            player.position[1] = support_y;
            player.velocity_y = 0.0;
            player.grounded = true;
        }
    }
}

// ---------------------------------------------------------------------------
// Host session
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Lifecycle state of a host session.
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
    guest_resonance_prev: bool,
    guest_resonance_pending: bool,
    tick: u32,
    pending_ping: Option<(u32, u64)>,
    next_ping_nonce: u32,
    last_ping_ms: Option<u64>,
    last_activity_ms: Option<u64>,
    rtt_ms: Option<u32>,
    accumulator: f64,
    stats: SessionStats,
    world_colliders: Vec<WorldCollider>,
    ground_query: Option<GroundQuery>,
    world_state: WorldState,
    coop_actions: Vec<CoopAction>,
    world_events: Vec<WorldEvent>,
    next_event_seq: u32,
    last_acked_event_seq: u32,
    lobby_state: LobbyState,
    started: bool,
}

impl<T: NetTransport> HostSession<T> {
    /// Create a host session from a transport and validated configuration.
    pub fn new(transport: T, config: HostConfig) -> Result<Self, NetError> {
        config.validate()?;
        let local_addr = transport.local_addr()?;
        let session_id = config.session_id;
        let host_name = config.host_name.clone();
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
            guest_resonance_prev: false,
            guest_resonance_pending: false,
            tick: 0,
            pending_ping: None,
            next_ping_nonce: 1,
            last_ping_ms: None,
            last_activity_ms: None,
            rtt_ms: None,
            accumulator: 0.0,
            stats: SessionStats::default(),
            world_colliders: Vec::new(),
            ground_query: None,
            world_state: WorldState::empty(),
            coop_actions: Vec::new(),
            world_events: Vec::new(),
            next_event_seq: 1,
            last_acked_event_seq: 0,
            lobby_state: LobbyState {
                session_id,
                invite_code: format!("KK-{:04X}", (session_id & 0xFFFF) as u16),
                started: false,
                slots: vec![
                    LobbySlot {
                        slot: HOST_SLOT,
                        occupied: true,
                        ready: false,
                        role: PlayerRole::Knight,
                        name: host_name,
                    },
                    LobbySlot {
                        slot: GUEST_SLOT,
                        occupied: false,
                        ready: false,
                        role: PlayerRole::Kitten,
                        name: "open".to_owned(),
                    },
                ],
            },
            started: false,
        })
    }

    #[must_use]
    /// Return the local socket address bound by the transport.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    #[must_use]
    /// Return the current host lifecycle status.
    pub fn status(&self) -> HostStatus {
        self.status
    }

    #[must_use]
    /// Return the active host configuration.
    pub fn config(&self) -> &HostConfig {
        &self.config
    }

    #[must_use]
    /// Return public information about the connected guest, if any.
    pub fn guest(&self) -> Option<GuestInfo> {
        self.guest.as_ref().map(|guest| GuestInfo {
            address: guest.address,
            name: guest.name.clone(),
        })
    }

    #[must_use]
    /// Return both player states indexed by slot.
    pub fn players(&self) -> &[PlayerState] {
        &self.players
    }

    #[must_use]
    /// Return the state of a player slot.
    pub fn player(&self, slot: u8) -> Option<&PlayerState> {
        self.players.get(usize::from(slot))
    }

    #[must_use]
    /// Return the current simulation tick.
    pub fn tick(&self) -> u32 {
        self.tick
    }

    #[must_use]
    /// Return the last processed guest input sequence number.
    pub fn last_processed_input_seq(&self) -> u16 {
        self.last_processed_input_seq
    }

    #[must_use]
    /// Return the latest round-trip time in milliseconds.
    pub fn rtt_ms(&self) -> Option<u32> {
        self.rtt_ms
    }

    /// Returns `true` once for each rising edge of the guest resonance button.
    /// The flag is cleared when taken and is reset when the guest disconnects/changes.
    pub fn take_guest_resonance(&mut self) -> bool {
        let pending = self.guest_resonance_pending;
        self.guest_resonance_pending = false;
        pending
    }

    #[must_use]
    /// Return a snapshot of session traffic counters.
    pub fn stats(&self) -> SessionStats {
        self.stats
    }

    /// Set the local host (Knight) input applied on every subsequent tick.
    pub fn set_host_input(&mut self, input: MoveInput) {
        self.host_input = input;
    }

    /// Replace world collision geometry used by the authoritative simulation.
    /// Colliders are applied deterministically in list order.
    pub fn set_world_colliders(&mut self, colliders: Vec<WorldCollider>) {
        self.world_colliders = colliders;
    }

    /// Set deterministic terrain ground query (height/walkability) for host simulation.
    pub fn set_ground_query(&mut self, query: Option<GroundQuery>) {
        self.ground_query = query;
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
        self.guest_resonance_prev = false;
        self.guest_resonance_pending = false;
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
        if let Some(slot) = self
            .lobby_state
            .slots
            .iter_mut()
            .find(|s| s.slot == GUEST_SLOT)
        {
            slot.occupied = false;
            slot.ready = false;
            slot.name.clear();
            slot.name.push_str("open");
        }
        self.started = false;
        self.lobby_state.started = false;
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
        if let Some(slot) = self
            .lobby_state
            .slots
            .iter_mut()
            .find(|s| s.slot == GUEST_SLOT)
        {
            slot.occupied = true;
            slot.ready = false;
            slot.name.clone_from(&name);
            if slot.role == PlayerRole::Spectator {
                slot.role = PlayerRole::Kitten;
            }
        }
        self.status = HostStatus::Connected;
        self.last_activity_ms = Some(now_ms);
        // First ping is scheduled one interval after the handshake.
        self.last_ping_ms = Some(now_ms);
        let lobby = self.lobby_state.clone();
        self.send_packet(source, 0, NetMessage::LobbyState(lobby))?;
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
            NetMessage::CoopAction(action) => {
                if !self.is_connected_peer(source) {
                    self.stats.packets_dropped += 1;
                    return Ok(());
                }
                if let Ok(result) = self.submit_coop_action(action) {
                    let addr = source;
                    self.send_packet(addr, FLAG_RELIABLE, NetMessage::CoopAction(result))?;
                    self.send_world_events()?;
                } else {
                    self.stats.packets_dropped += 1;
                    self.send_packet(
                        source,
                        0,
                        NetMessage::Error {
                            code: ErrorCode::InvalidPacket,
                            message: "некорректное coop action".into(),
                        },
                    )?;
                }
                Ok(())
            }
            NetMessage::EventAck(ack) => {
                if self.is_connected_peer(source) {
                    if ack.last_event_seq >= self.last_acked_event_seq {
                        self.last_acked_event_seq = ack.last_event_seq;
                    }
                } else {
                    self.stats.packets_dropped += 1;
                }
                Ok(())
            }
            NetMessage::ResyncRequest {
                last_event_seq,
                report,
            } => self.handle_resync_request(source, last_event_seq, report, events),
            NetMessage::LobbyUpdate {
                slot,
                token,
                ready,
                role,
            } => {
                if !self.is_connected_peer(source) {
                    self.stats.packets_dropped += 1;
                    return Ok(());
                }
                if slot != GUEST_SLOT || token != self.config.guest_token {
                    self.stats.packets_dropped += 1;
                    return Ok(());
                }
                if !self.started {
                    if let Some(entry) = self.lobby_state.slots.iter_mut().find(|s| s.slot == slot)
                    {
                        entry.ready = ready;
                        entry.role = role;
                    }
                }
                let lobby = self.lobby_state.clone();
                self.send_packet(source, 0, NetMessage::LobbyState(lobby))?;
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
            simulate_player(
                player,
                host_input,
                previous_jump,
                &self.world_colliders,
                self.ground_query,
            );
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
        let resonance_now = guest_input.resonance();
        if resonance_now && !self.guest_resonance_prev {
            self.guest_resonance_pending = true;
        }
        self.guest_resonance_prev = resonance_now;
        {
            let player = &mut self.players[guest_slot];
            let previous_jump = &mut self.previous_jump[guest_slot];
            simulate_player(
                player,
                guest_input,
                previous_jump,
                &self.world_colliders,
                self.ground_query,
            );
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

    /// Current lobby/session state.
    #[must_use]
    pub fn lobby_state(&self) -> &LobbyState {
        &self.lobby_state
    }

    /// Whether match has been started by host.
    #[must_use]
    pub fn is_started(&self) -> bool {
        self.started
    }

    /// Set role for a slot before start.
    pub fn set_slot_role(&mut self, slot: u8, role: PlayerRole) -> Result<(), NetError> {
        if self.started {
            return Err(NetError::InvalidState("match already started"));
        }
        let Some(entry) = self.lobby_state.slots.iter_mut().find(|s| s.slot == slot) else {
            return Err(NetError::InvalidSlot(slot));
        };
        entry.role = role;
        Ok(())
    }

    /// Set ready flag for a slot.
    pub fn set_slot_ready(&mut self, slot: u8, ready: bool) -> Result<(), NetError> {
        let Some(entry) = self.lobby_state.slots.iter_mut().find(|s| s.slot == slot) else {
            return Err(NetError::InvalidSlot(slot));
        };
        if !entry.occupied {
            return Err(NetError::InvalidState("slot is not occupied"));
        }
        entry.ready = ready;
        Ok(())
    }

    /// Start match when both occupied slots are ready.
    pub fn start_match(&mut self) -> Result<(), NetError> {
        if self.started {
            return Ok(());
        }
        let all_ready = self.lobby_state.slots.iter().all(|s| s.occupied && s.ready);
        if !all_ready {
            return Err(NetError::InvalidState("both players must be ready"));
        }
        self.started = true;
        self.lobby_state.started = true;
        if let Some(address) = self.guest.as_ref().map(|g| g.address) {
            self.send_packet(
                address,
                FLAG_RELIABLE,
                NetMessage::MatchStart {
                    session_id: self.config.session_id,
                },
            )?;
        }
        let lobby = self.lobby_state.clone();
        if let Some(address) = self.guest.as_ref().map(|g| g.address) {
            self.send_packet(address, 0, NetMessage::LobbyState(lobby))?;
        }
        Ok(())
    }

    /// Current authoritative world state.
    #[must_use]
    pub fn world_state(&self) -> &WorldState {
        &self.world_state
    }

    /// Replace world state after host-side validation. Revision must increase.
    pub fn set_world_state(&mut self, mut world: WorldState) -> Result<(), NetError> {
        world.validate(MSG_WORLD_SNAPSHOT)?;
        if world.revision < self.world_state.revision {
            return Err(NetError::InvalidMessage {
                message_type: MSG_WORLD_SNAPSHOT,
                reason: "revision мира не может откатываться назад",
            });
        }
        world.tick = self.tick;
        self.world_state = world;
        Ok(())
    }

    /// Apply a mechanism mutation (lever/gate/portal/latch/rune) and emit an event.
    pub fn apply_mechanism(&mut self, mechanism: MechanismState) -> Result<WorldEvent, NetError> {
        mechanism.validate(MSG_WORLD_SNAPSHOT)?;
        if self
            .world_state
            .mechanisms
            .iter()
            .any(|item| item.id == mechanism.id)
        {
            return Err(NetError::InvalidMessage {
                message_type: MSG_WORLD_SNAPSHOT,
                reason: "дублирование id механизма запрещено при добавлении",
            });
        }
        if self.world_state.mechanisms.len() >= MAX_MECHANISMS {
            return Err(NetError::InvalidMessage {
                message_type: MSG_WORLD_SNAPSHOT,
                reason: "слишком много механизмов",
            });
        }
        self.world_state.mechanisms.push(mechanism);
        self.world_state.mechanisms.sort_by_key(|item| item.id);
        for index in 1..self.world_state.mechanisms.len() {
            if self.world_state.mechanisms[index - 1].id == self.world_state.mechanisms[index].id {
                return Err(NetError::InvalidMessage {
                    message_type: MSG_WORLD_SNAPSHOT,
                    reason: "обнаружены дубликаты id механизмов",
                });
            }
        }
        self.world_state.revision = self.world_state.revision.saturating_add(1);
        self.world_state.tick = self.tick;
        let event = self.push_world_event(
            WorldEventKind::MechanismChanged,
            mechanism.id,
            mechanism.value,
            HOST_SLOT,
        )?;
        Ok(event)
    }

    /// Update or add a mechanism mutation (lever/gate/portal/latch/rune) and emit an event.
    pub fn upsert_mechanism(&mut self, mechanism: MechanismState) -> Result<WorldEvent, NetError> {
        mechanism.validate(MSG_WORLD_SNAPSHOT)?;
        if let Some(existing) = self
            .world_state
            .mechanisms
            .iter_mut()
            .find(|item| item.id == mechanism.id)
        {
            *existing = mechanism;
        } else {
            if self.world_state.mechanisms.len() >= MAX_MECHANISMS {
                return Err(NetError::InvalidMessage {
                    message_type: MSG_WORLD_SNAPSHOT,
                    reason: "слишком много механизмов",
                });
            }
            self.world_state.mechanisms.push(mechanism);
            self.world_state.mechanisms.sort_by_key(|item| item.id);
        }
        self.world_state.revision = self.world_state.revision.saturating_add(1);
        self.world_state.tick = self.tick;
        let event = self.push_world_event(
            WorldEventKind::MechanismChanged,
            mechanism.id,
            mechanism.value,
            HOST_SLOT,
        )?;
        Ok(event)
    }

    /// Submit/advance a cooperative action (ready/commit/attach/detach).
    pub fn submit_coop_action(&mut self, mut action: CoopAction) -> Result<CoopAction, NetError> {
        action.validate(MSG_COOP_ACTION)?;
        if let Some(existing) = self
            .coop_actions
            .iter()
            .find(|item| item.action_id == action.action_id)
        {
            // Idempotent retry: same action id with same payload returns the
            // previously resolved phase without mutating it.
            if existing.actor_slot == action.actor_slot
                && existing.target_id == action.target_id
                && existing.kind == action.kind
            {
                return Ok(*existing);
            }
            return Err(NetError::InvalidMessage {
                message_type: MSG_COOP_ACTION,
                reason: "конфликт coop action по action_id",
            });
        }
        if self.coop_actions.len() >= MAX_COOP_ACTIONS {
            return Err(NetError::InvalidMessage {
                message_type: MSG_COOP_ACTION,
                reason: "слишком много coop actions",
            });
        }
        // Simple host-authoritative rules: Ready -> Ready, Commit requires prior Ready,
        // Attach/Detach commit immediately.
        match action.kind {
            CoopActionKind::Ready => action.phase = CoopActionPhase::Ready,
            CoopActionKind::Commit => {
                let ready = self.coop_actions.iter().any(|item| {
                    item.target_id == action.target_id && item.phase == CoopActionPhase::Ready
                });
                action.phase = if ready {
                    CoopActionPhase::Committed
                } else {
                    CoopActionPhase::Rejected
                };
            }
            CoopActionKind::Attach | CoopActionKind::Detach => {
                action.phase = CoopActionPhase::Committed;
            }
        }
        self.coop_actions.push(action);
        let (kind, value) = match action.kind {
            CoopActionKind::Attach => (WorldEventKind::PlayerAttached, 1),
            CoopActionKind::Detach => (WorldEventKind::PlayerDetached, 0),
            _ => (
                WorldEventKind::CoopPhaseChanged,
                u16::from(action.phase.code()),
            ),
        };
        let _ = self.push_world_event(kind, action.target_id, value, action.actor_slot)?;
        Ok(action)
    }

    fn push_world_event(
        &mut self,
        kind: WorldEventKind,
        subject_id: u16,
        value: u16,
        actor_slot: u8,
    ) -> Result<WorldEvent, NetError> {
        let seq = self.next_event_seq;
        self.next_event_seq = self.next_event_seq.saturating_add(1);
        let event = WorldEvent {
            seq,
            kind,
            subject_id,
            value,
            actor_slot,
        };
        event.validate(MSG_WORLD_EVENTS)?;
        if self.world_events.len() >= MAX_WORLD_EVENTS {
            let _ = self.world_events.remove(0);
        }
        self.world_events.push(event);
        Ok(event)
    }

    /// Build a world snapshot message for replication.
    #[must_use]
    pub fn world_snapshot(&self) -> WorldState {
        let mut world = self.world_state.clone();
        world.tick = self.tick;
        world
    }

    /// Pending world events newer than `last_acked`.
    #[must_use]
    pub fn world_events_since(&self, last_acked: u32) -> Vec<WorldEvent> {
        self.world_events
            .iter()
            .copied()
            .filter(|event| event.seq > last_acked)
            .collect()
    }

    /// Send current world snapshot to connected guest.
    pub fn send_world_snapshot(&mut self) -> Result<(), NetError> {
        let Some(address) = self.guest.as_ref().map(|guest| guest.address) else {
            return Ok(());
        };
        let world = self.world_snapshot();
        self.send_packet(address, 0, NetMessage::WorldSnapshot(world))
    }

    /// Send pending reliable world events to connected guest.
    pub fn send_world_events(&mut self) -> Result<(), NetError> {
        let Some(address) = self.guest.as_ref().map(|guest| guest.address) else {
            return Ok(());
        };
        let events = self.world_events_since(self.last_acked_event_seq);
        if events.is_empty() {
            return Ok(());
        }
        let capped = if events.len() > MAX_WORLD_EVENTS {
            events[events.len() - MAX_WORLD_EVENTS..].to_vec()
        } else {
            events
        };
        self.send_packet(
            address,
            FLAG_RELIABLE,
            NetMessage::WorldEvents { events: capped },
        )
    }

    /// Handle client desync/resync request.
    fn handle_resync_request(
        &mut self,
        source: SocketAddr,
        last_event_seq: u32,
        report: Option<DesyncReport>,
        events: &mut Vec<NetEvent>,
    ) -> Result<(), NetError> {
        if !self.is_connected_peer(source) {
            self.stats.packets_dropped += 1;
            return Ok(());
        }
        if let Some(report) = report {
            let _ = self.push_world_event(
                WorldEventKind::DesyncDetected,
                report.tick as u16,
                0,
                GUEST_SLOT,
            )?;
            events.push(NetEvent::Error {
                code: ErrorCode::InvalidPacket,
                message: format!(
                    "desync tick={} expected={:016x} actual={:016x}",
                    report.tick, report.expected_hash, report.actual_hash
                ),
            });
        }
        let world = self.world_snapshot();
        self.send_packet(
            source,
            0,
            NetMessage::ResyncResponse {
                world,
                last_event_seq: last_event_seq.max(self.last_acked_event_seq),
            },
        )?;
        self.send_world_events()?;
        Ok(())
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
/// Lifecycle state of a guest session.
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
    sent_inputs: Vec<(u16, MoveInput)>,
    world_state: WorldState,
    last_event_seq: u32,
    pending_world_events: Vec<WorldEvent>,
    last_desync_report: Option<DesyncReport>,
    lobby_state: Option<LobbyState>,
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
            sent_inputs: Vec::new(),
            world_state: WorldState::empty(),
            last_event_seq: 0,
            pending_world_events: Vec::new(),
            last_desync_report: None,
            lobby_state: None,
        }
    }

    #[must_use]
    /// Return the local socket address bound by the transport.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    #[must_use]
    /// Return the current guest lifecycle status.
    pub fn status(&self) -> GuestStatus {
        self.status
    }

    #[must_use]
    /// Return the active guest configuration.
    pub fn config(&self) -> &GuestConfig {
        &self.config
    }

    /// Drain input records sent during recent ticks (seq, input), in send order.
    pub fn drain_sent_inputs(&mut self) -> Vec<(u16, MoveInput)> {
        std::mem::take(&mut self.sent_inputs)
    }

    /// Latest replicated lobby state.
    #[must_use]
    pub fn lobby_state(&self) -> Option<&LobbyState> {
        self.lobby_state.as_ref()
    }

    /// Send lobby ready/role update to host.
    pub fn send_lobby_update(&mut self, ready: bool, role: PlayerRole) -> Result<(), NetError> {
        let Some(address) = self.host_addr else {
            return Err(NetError::InvalidState("нет адреса хоста"));
        };
        if self.status != GuestStatus::Connected {
            return Err(NetError::InvalidState("гость не подключён"));
        }
        let slot = self.slot.unwrap_or(GUEST_SLOT);
        let token = self.token.unwrap_or(0);
        self.send_packet(
            address,
            FLAG_RELIABLE,
            NetMessage::LobbyUpdate {
                slot,
                token,
                ready,
                role,
            },
        )
    }

    /// Latest replicated world state.
    #[must_use]
    pub fn world_state(&self) -> &WorldState {
        &self.world_state
    }

    /// Drain newly applied world events.
    pub fn drain_world_events(&mut self) -> Vec<WorldEvent> {
        std::mem::take(&mut self.pending_world_events)
    }

    /// Last desync report emitted by client-side gap detection.
    #[must_use]
    pub fn last_desync_report(&self) -> Option<DesyncReport> {
        self.last_desync_report
    }

    /// Send a cooperative action to the host.
    pub fn send_coop_action(&mut self, action: CoopAction) -> Result<(), NetError> {
        action.validate(MSG_COOP_ACTION)?;
        let Some(address) = self.host_addr else {
            return Err(NetError::InvalidState("нет адреса хоста"));
        };
        if self.status != GuestStatus::Connected {
            return Err(NetError::InvalidState("гость не подключён"));
        }
        self.send_packet(address, FLAG_RELIABLE, NetMessage::CoopAction(action))
    }

    /// Request authoritative resync from host.
    pub fn request_resync(&mut self, report: Option<DesyncReport>) -> Result<(), NetError> {
        let Some(address) = self.host_addr else {
            return Err(NetError::InvalidState("нет адреса хоста"));
        };
        if self.status != GuestStatus::Connected {
            return Err(NetError::InvalidState("гость не подключён"));
        }
        self.send_packet(
            address,
            FLAG_RELIABLE,
            NetMessage::ResyncRequest {
                last_event_seq: self.last_event_seq,
                report,
            },
        )
    }

    /// Report local desync (hash mismatch) to host and request resync.
    pub fn report_desync(&mut self, expected_hash: u64) -> Result<(), NetError> {
        let report = DesyncReport {
            tick: self
                .latest_snapshot
                .as_ref()
                .map_or(self.world_state.tick, |s| s.tick),
            expected_hash,
            actual_hash: self.world_state.state_hash(),
        };
        self.last_desync_report = Some(report);
        self.request_resync(Some(report))
    }

    /// Latest authoritative snapshot received from host, if any.
    #[must_use]
    pub fn latest_snapshot(&self) -> Option<&Snapshot> {
        self.latest_snapshot.as_ref()
    }

    #[must_use]
    /// Return the connected host address, if known.
    pub fn host_addr(&self) -> Option<SocketAddr> {
        self.host_addr
    }

    #[must_use]
    /// Return session information advertised by the host.
    pub fn session_info(&self) -> Option<&SessionInfo> {
        self.session_info.as_ref()
    }

    #[must_use]
    /// Return the assigned player slot, if connected.
    pub fn slot(&self) -> Option<u8> {
        self.slot
    }

    #[must_use]
    /// Return the connected session identifier.
    pub fn session_id(&self) -> Option<u32> {
        self.session_id
    }

    #[must_use]
    /// Return the last accepted snapshot tick.
    pub fn last_snapshot_tick(&self) -> Option<u32> {
        self.last_snapshot_tick
    }

    #[must_use]
    /// Return the next input sequence number to send.
    pub fn send_sequence(&self) -> u16 {
        self.send_sequence
    }

    #[must_use]
    /// Return the latest round-trip time in milliseconds.
    pub fn rtt_ms(&self) -> Option<u32> {
        self.rtt_ms
    }

    #[must_use]
    /// Return a snapshot of session traffic counters.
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

    fn handle_world_events(
        &mut self,
        world_events: Vec<WorldEvent>,
        source: SocketAddr,
    ) -> Result<(), NetError> {
        for event in world_events {
            event.validate(MSG_WORLD_EVENTS)?;
            if event.seq <= self.last_event_seq {
                continue; // duplicate/replay
            }
            if event.seq > self.last_event_seq.saturating_add(1) {
                // gap detected: request resync but still apply forward progress conservatively
                let report = DesyncReport {
                    tick: self.world_state.tick,
                    expected_hash: 0,
                    actual_hash: self.world_state.state_hash(),
                };
                self.last_desync_report = Some(report);
                self.send_packet(
                    source,
                    0,
                    NetMessage::ResyncRequest {
                        last_event_seq: self.last_event_seq,
                        report: Some(report),
                    },
                )?;
            }
            self.last_event_seq = event.seq;
            if self.pending_world_events.len() >= MAX_WORLD_EVENTS {
                let _ = self.pending_world_events.remove(0);
            }
            self.pending_world_events.push(event);
        }
        self.send_packet(
            source,
            0,
            NetMessage::EventAck(EventAck {
                last_event_seq: self.last_event_seq,
            }),
        )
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
            NetMessage::WorldSnapshot(world) => {
                self.last_activity_ms = Some(now_ms);
                world.validate(MSG_WORLD_SNAPSHOT)?;
                self.world_state = world;
                Ok(())
            }
            NetMessage::WorldEvents {
                events: world_events,
            } => {
                self.last_activity_ms = Some(now_ms);
                self.handle_world_events(world_events, source)
            }
            NetMessage::CoopAction(action) => {
                self.last_activity_ms = Some(now_ms);
                action.validate(MSG_COOP_ACTION)?;
                events.push(NetEvent::Error {
                    code: ErrorCode::InvalidPacket,
                    message: format!("coop action {} phase {:?}", action.action_id, action.phase),
                });
                Ok(())
            }
            NetMessage::ResyncResponse {
                world,
                last_event_seq,
            } => {
                self.last_activity_ms = Some(now_ms);
                world.validate(MSG_RESYNC_RESPONSE)?;
                self.world_state = world;
                if last_event_seq >= self.last_event_seq {
                    self.last_event_seq = last_event_seq;
                }
                self.pending_world_events.clear();
                Ok(())
            }
            NetMessage::LobbyState(state) => {
                self.last_activity_ms = Some(now_ms);
                state.validate(MSG_LOBBY_STATE)?;
                self.lobby_state = Some(state);
                Ok(())
            }
            NetMessage::MatchStart { session_id } => {
                self.last_activity_ms = Some(now_ms);
                if let Some(expected) = self.session_id {
                    if expected != session_id {
                        return Ok(());
                    }
                }
                if let Some(lobby) = self.lobby_state.as_mut() {
                    lobby.started = true;
                }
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
        self.sent_inputs
            .push((self.send_sequence, self.local_input));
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
        bad_buttons[14 + 13] = BUTTON_RESONANCE;
        assert!(Packet::decode(&bad_buttons).is_ok());
        bad_buttons[14 + 13] = BUTTON_JUMP | BUTTON_RESONANCE;
        assert!(Packet::decode(&bad_buttons).is_ok());
        bad_buttons[14 + 13] = 0x04;
        assert!(matches!(
            Packet::decode(&bad_buttons),
            Err(NetError::InvalidMessage {
                message_type: MSG_INPUT,
                reason: "неизвестные биты кнопок"
            })
        ));
    }

    #[test]
    fn simulate_player_step_uses_terrain_ground_height_and_walkability() {
        fn raised_ground(x: f32, _z: f32, _radius: f32) -> (f32, bool) {
            if x > 2.0 {
                (0.5, true)
            } else {
                (0.0, true)
            }
        }
        fn steep_ground(_x: f32, _z: f32, _radius: f32) -> (f32, bool) {
            (0.0, false)
        }
        let mut player = spawn_player(GUEST_SLOT);
        player.position = [1.8, 0.0, 0.0];
        player.grounded = true;
        let mut prev = false;
        let input = MoveInput::new(1.0, 0.0, false).expect("input");
        for _ in 0..180 {
            simulate_player_step_with_world(
                &mut player,
                input,
                &mut prev,
                &[],
                Some(raised_ground),
            );
        }
        assert!(
            player.position[0] > 2.2,
            "should move onto raised terrain, x={}",
            player.position[0]
        );
        assert!(
            (player.position[1] - 0.5).abs() < 0.1,
            "should follow raised ground support, y={}",
            player.position[1]
        );
        assert!(player.grounded);

        let mut blocked = spawn_player(GUEST_SLOT);
        let start_x = blocked.position[0];
        let mut prev2 = false;
        for _ in 0..60 {
            simulate_player_step_with_world(
                &mut blocked,
                input,
                &mut prev2,
                &[],
                Some(steep_ground),
            );
        }
        assert!(
            (blocked.position[0] - start_x).abs() < 0.001,
            "unwalkable slope must block horizontal movement"
        );
    }

    #[test]
    fn resonance_button_roundtrips_and_take_guest_resonance_is_rising_edge() {
        let net = InMemoryNetwork::default();
        let (mut host, mut guest, _host_addr, _guest_addr) = connect_direct_rig(&net);
        assert!(!host.take_guest_resonance());

        guest.set_local_input(MoveInput::with_resonance(0.0, 0.0, false, true).expect("input"));
        let _ = round(&mut host, &mut guest, T0 + 20);
        assert!(host.take_guest_resonance());
        assert!(!host.take_guest_resonance(), "second take must be empty");

        // Held resonance should not retrigger.
        guest.set_local_input(MoveInput::with_resonance(0.0, 0.0, false, true).expect("input"));
        let _ = round(&mut host, &mut guest, T0 + 40);
        assert!(!host.take_guest_resonance());

        // Release then press again => rising edge.
        guest.set_local_input(MoveInput::with_resonance(0.0, 0.0, false, false).expect("input"));
        let _ = round(&mut host, &mut guest, T0 + 60);
        assert!(!host.take_guest_resonance());
        guest.set_local_input(MoveInput::with_resonance(0.0, 0.0, false, true).expect("input"));
        let _ = round(&mut host, &mut guest, T0 + 80);
        assert!(host.take_guest_resonance());

        // Disconnecting guest resets pending/edge state.
        guest.set_local_input(MoveInput::with_resonance(0.0, 0.0, false, true).expect("input"));
        guest.close(DisconnectReason::Normal).expect("close");
        let _ = host.poll_network(T0 + 100).expect("poll");
        assert!(!host.take_guest_resonance());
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

    #[test]
    fn world_snapshot_roundtrip_and_limits() {
        let world = WorldState {
            tick: 7,
            revision: 3,
            mechanisms: vec![
                MechanismState {
                    id: 1,
                    kind: MechanismKind::Lever,
                    active: true,
                    value: 1,
                    target: 2,
                    cooldown_ticks: 0,
                },
                MechanismState {
                    id: 2,
                    kind: MechanismKind::Gate,
                    active: false,
                    value: 0,
                    target: 0,
                    cooldown_ticks: 10,
                },
                MechanismState {
                    id: 3,
                    kind: MechanismKind::Portal,
                    active: true,
                    value: 2,
                    target: 4,
                    cooldown_ticks: 0,
                },
                MechanismState {
                    id: 4,
                    kind: MechanismKind::Latch,
                    active: true,
                    value: 1,
                    target: 0,
                    cooldown_ticks: 0,
                },
                MechanismState {
                    id: 5,
                    kind: MechanismKind::Rune,
                    active: false,
                    value: 7,
                    target: 3,
                    cooldown_ticks: 5,
                },
            ],
            animations: vec![
                AnimationNetState {
                    entity_slot: 0,
                    clip_id: 10,
                    frame: 12,
                    playing: true,
                },
                AnimationNetState {
                    entity_slot: 1,
                    clip_id: 20,
                    frame: 3,
                    playing: false,
                },
            ],
        };
        let packet = Packet {
            flags: 0,
            message: NetMessage::WorldSnapshot(world.clone()),
        };
        let bytes = packet.encode().expect("encode world snapshot");
        let decoded = Packet::decode(&bytes).expect("decode world snapshot");
        assert_eq!(decoded.message, NetMessage::WorldSnapshot(world));

        let mut bad = WorldState::empty();
        bad.mechanisms = (0..=MAX_MECHANISMS)
            .map(|i| MechanismState {
                id: i as u16 + 1,
                kind: MechanismKind::Lever,
                active: false,
                value: 0,
                target: 0,
                cooldown_ticks: 0,
            })
            .collect();
        let err = Packet {
            flags: 0,
            message: NetMessage::WorldSnapshot(bad),
        }
        .encode();
        assert!(err.is_err());
    }

    #[test]
    fn coop_action_event_ack_and_resync_flow() {
        let net = InMemoryNetwork::new();
        let mut host = HostSession::new(net.endpoint(1).expect("host ep"), HostConfig::default())
            .expect("host");
        // simulate connected guest by direct internal setup through handshake path
        let mut guest = GuestSession::connect_direct(
            net.endpoint(2).expect("guest ep"),
            SocketAddr::from(([127, 0, 0, 1], 1)),
            GuestConfig {
                guest_name: "guest".into(),
                ..GuestConfig::default()
            },
        )
        .expect("guest");
        let _ = host.poll_network(0).expect("host poll");
        let _ = guest.poll_network(0).expect("guest poll");
        let _ = host.poll_network(1).expect("host poll2");
        let _ = guest.poll_network(1).expect("guest poll2");

        let mechanism = MechanismState {
            id: 10,
            kind: MechanismKind::Lever,
            active: true,
            value: 1,
            target: 20,
            cooldown_ticks: 0,
        };
        let event = host.apply_mechanism(mechanism).expect("apply mechanism");
        assert_eq!(event.kind, WorldEventKind::MechanismChanged);
        host.send_world_snapshot().expect("send world");
        host.send_world_events().expect("send events");
        let _ = guest.poll_network(2).expect("guest recv");
        assert_eq!(guest.world_state().mechanisms.len(), 1);
        let drained = guest.drain_world_events();
        assert!(!drained.is_empty());
        let _ = host.poll_network(3).expect("host recv ack");

        let action = CoopAction {
            action_id: 42,
            actor_slot: GUEST_SLOT,
            target_id: 10,
            kind: CoopActionKind::Ready,
            phase: CoopActionPhase::Pending,
        };
        guest.send_coop_action(action).expect("send action");
        let _ = host.poll_network(4).expect("host recv action");
        let _ = guest.poll_network(4).expect("guest recv action result");

        // duplicate/retry same action id+payload is idempotent
        let again = host.submit_coop_action(action).expect("idempotent");
        assert_eq!(again.action_id, 42);
        assert_eq!(again.phase, CoopActionPhase::Ready);

        // desync report/resync
        guest.report_desync(0xdead_beef).expect("report desync");
        let _ = host.poll_network(5).expect("host recv resync");
        let _ = guest.poll_network(5).expect("guest recv resync response");
        assert!(guest.last_desync_report().is_some());
    }

    #[test]
    fn coop_action_commit_requires_ready_and_rejects_conflict() {
        let net = InMemoryNetwork::new();
        let mut host =
            HostSession::new(net.endpoint(10).expect("host"), HostConfig::default()).expect("host");
        let commit = CoopAction {
            action_id: 1,
            actor_slot: GUEST_SLOT,
            target_id: 99,
            kind: CoopActionKind::Commit,
            phase: CoopActionPhase::Pending,
        };
        let rejected = host.submit_coop_action(commit).expect("commit processed");
        assert_eq!(rejected.phase, CoopActionPhase::Rejected);

        let ready = CoopAction {
            action_id: 2,
            actor_slot: HOST_SLOT,
            target_id: 99,
            kind: CoopActionKind::Ready,
            phase: CoopActionPhase::Pending,
        };
        let ready = host.submit_coop_action(ready).expect("ready");
        assert_eq!(ready.phase, CoopActionPhase::Ready);
        let commit2 = CoopAction {
            action_id: 3,
            actor_slot: GUEST_SLOT,
            target_id: 99,
            kind: CoopActionKind::Commit,
            phase: CoopActionPhase::Pending,
        };
        let committed = host.submit_coop_action(commit2).expect("commit");
        assert_eq!(committed.phase, CoopActionPhase::Committed);

        let conflict = CoopAction {
            action_id: 2,
            actor_slot: GUEST_SLOT,
            target_id: 99,
            kind: CoopActionKind::Ready,
            phase: CoopActionPhase::Pending,
        };
        let err = host.submit_coop_action(conflict);
        assert!(err.is_err());
    }

    #[test]
    fn world_event_decode_rejects_non_monotonic_seq_and_invalid_kind() {
        let events = [
            WorldEvent {
                seq: 2,
                kind: WorldEventKind::MechanismChanged,
                subject_id: 1,
                value: 1,
                actor_slot: 0,
            },
            WorldEvent {
                seq: 1,
                kind: WorldEventKind::MechanismChanged,
                subject_id: 1,
                value: 2,
                actor_slot: 0,
            },
        ];
        let mut body = Encoder::new();
        // manual bad payload: count 2, then seq2, kind1, subject 1, value 1, actor 0, seq1...
        body.push_u8(2);
        body.push_u32(events[0].seq);
        body.push_u8(events[0].kind.code());
        body.push_u16(events[0].subject_id);
        body.push_u16(events[0].value);
        body.push_u8(events[0].actor_slot);
        body.push_u32(events[1].seq);
        body.push_u8(events[1].kind.code());
        body.push_u16(events[1].subject_id);
        body.push_u16(events[1].value);
        body.push_u8(events[1].actor_slot);
        let bytes = body.into_inner();
        let mut cursor = Decoder::new(&bytes, MSG_WORLD_EVENTS);
        let err = decode_world_events(&mut cursor);
        assert!(err.is_err());

        let packet = Packet {
            flags: 0,
            message: NetMessage::WorldEvents {
                events: vec![WorldEvent {
                    seq: 1,
                    kind: WorldEventKind::DesyncDetected,
                    subject_id: 0,
                    value: 0,
                    actor_slot: 2,
                }],
            },
        };
        // actor_slot > MAX_PLAYERS is invalid
        assert!(packet.encode().is_err());
    }

    #[test]
    fn apply_mechanism_rejects_duplicate_id_with_typed_error() {
        let net = InMemoryNetwork::new();
        let mut host =
            HostSession::new(net.endpoint(30).expect("host"), HostConfig::default()).expect("host");
        let m1 = MechanismState {
            id: 5,
            kind: MechanismKind::Lever,
            active: true,
            value: 1,
            target: 0,
            cooldown_ticks: 0,
        };
        host.apply_mechanism(m1).expect("first apply ok");
        let m2 = MechanismState {
            id: 5,
            kind: MechanismKind::Gate,
            active: false,
            value: 0,
            target: 0,
            cooldown_ticks: 0,
        };
        let err = host.apply_mechanism(m2);
        assert!(err.is_err());
        match err {
            Err(NetError::InvalidMessage { reason, .. }) => {
                assert!(reason.contains("дублирование"));
            }
            _ => panic!("ожидалась ошибка дублирования id механизма"),
        }
    }
}
