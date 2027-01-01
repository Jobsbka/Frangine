//! Transport-agnostic host-authoritative collaboration session engine (SESSION-001).
//!
//! This module provides a deterministic, local-first collaboration core over
//! [`crate::net::NetTransport`]. It is independent from the game networking
//! sessions in [`crate::net`]: it replicates an arbitrary document through a
//! user-supplied `CollabDocument` reducer instead of game movement state.
//!
//! # Model
//!
//! - The host is authoritative. Clients send edits with a base `Revision`;
//!   the host accepts an edit only when the sender role allows editing and the
//!   base revision matches the current host revision.
//! - Accepted edits are applied to the host document, the revision is
//!   incremented, and a commit is broadcast to peers.
//! - Rejected edits never mutate the host document or revision. Reducer errors
//!   are reported as document-rejected errors inside a reject event.
//! - Late joiners receive a welcome message containing the current snapshot and
//!   peer list. Clients can also request resync. Snapshots up to
//!   [`crate::collab::MAX_INLINE_SNAPSHOT_BYTES`] travel inline in a single
//!   packet; larger snapshots (up to [`crate::collab::MAX_SNAPSHOT_BYTES`]) use
//!   a chunked transfer (`SnapshotBegin`/`SnapshotChunk`/`SnapshotEnd`) with
//!   NACK-driven missing chunk retransmission and bounded transfer state.
//! - The host also supports local edits
//!   ([`crate::collab::CollabHost::apply_local_edit`]) and full authoritative
//!   document replacement ([`crate::collab::CollabHost::replace_document`])
//!   that rejects no-op/oversized snapshots, releases leases and resynchronizes
//!   all peers.
//!
//! # Transport and determinism
//!
//! The engine uses only `NetTransport` datagrams. It does not read system
//! clocks; callers pass `now_ms` into `CollabHost::poll` /
//! `CollabClient::poll`. Peer iteration is deterministic (`BTreeMap` by
//! `PeerId`). Packet encoding is a strict little-endian binary format with
//! fixed magic/version and explicit size limits; every packet stays within the
//! UDP datagram size limit.

use std::collections::BTreeMap;
use std::fmt;
use std::net::SocketAddr;

use crate::net::{NetError, NetTransport};

/// Wire magic for collaboration packets (`3CLB`).
pub const COLLAB_MAGIC: [u8; 4] = *b"3CLB";
/// Wire protocol version.
///
/// Version 3 added chunked snapshot transfers (`SnapshotBegin`/`SnapshotChunk`/
/// `SnapshotEnd`/`SnapshotNack`) and optional inline snapshots in `Welcome`.
/// Version 4 adds the optional host-issued session token to `Hello`.
/// Older versions are rejected with [`CollabError::UnsupportedVersion`].
pub const COLLAB_VERSION: u16 = 4;
/// Fixed packet header size: `magic(4) + version(2) + kind(1) + flags(1) + payload_len(4)`.
pub const COLLAB_HEADER_SIZE: usize = 12;
/// Maximum payload bytes in a packet (keeps datagrams inside the UDP limit).
pub const MAX_COLLAB_PAYLOAD_BYTES: usize = crate::net::MAX_DATAGRAM_SIZE - COLLAB_HEADER_SIZE;
/// Maximum encoded packet bytes (matches the UDP datagram limit).
pub const MAX_COLLAB_PACKET_BYTES: usize = COLLAB_HEADER_SIZE + MAX_COLLAB_PAYLOAD_BYTES;
/// Maximum peer name length in UTF-8 bytes.
pub const MAX_PEER_NAME_BYTES: usize = 64;
/// Maximum workspace identifier length in UTF-8 bytes.
pub const MAX_WORKSPACE_BYTES: usize = 128;
/// Maximum selection entries in presence.
pub const MAX_SELECTION_ITEMS: usize = 64;
/// Maximum bytes per selection entry.
pub const MAX_SELECTION_ITEM_BYTES: usize = 128;
/// Maximum operation payload bytes (interactive edits).
pub const MAX_OP_BYTES: usize = 16 * 1024;
/// Maximum snapshot payload bytes (documents up to 4 MiB, matching location snapshots).
pub const MAX_SNAPSHOT_BYTES: usize = 4 * 1024 * 1024;
/// Maximum snapshot size sent inline in a single packet fast-path.
///
/// Larger snapshots are always transferred with the chunked protocol.
pub const MAX_INLINE_SNAPSHOT_BYTES: usize = 48 * 1024;
/// Default chunk payload size for chunked snapshot transfers (UDP-safe).
pub const DEFAULT_SNAPSHOT_CHUNK_SIZE: u16 = 8 * 1024;
/// Minimum accepted chunk payload size in `SnapshotBegin`.
pub const MIN_SNAPSHOT_CHUNK_SIZE: usize = 64;
/// Maximum accepted chunk payload size in `SnapshotBegin`/`SnapshotChunk`.
pub const MAX_SNAPSHOT_CHUNK_SIZE: usize = 16 * 1024;
/// Maximum number of missing chunk indices in one `SnapshotNack`.
pub const MAX_NACK_INDICES: usize = 4096;
/// Maximum simultaneous incoming chunked transfers tracked by a client.
pub const MAX_INCOMING_TRANSFERS: usize = 4;
/// Interval in milliseconds between repeated `SnapshotNack` retries.
pub const SNAPSHOT_NACK_INTERVAL_MS: u64 = 250;
/// Maximum NACK retries per snapshot transfer (client) / resends (host).
pub const MAX_SNAPSHOT_NACK_ATTEMPTS: u32 = 20;
/// Transfer timeout in milliseconds after which state is discarded.
pub const SNAPSHOT_TRANSFER_TIMEOUT_MS: u64 = 15_000;
/// Maximum peers including the host.
pub const MAX_PEERS: usize = 16;
/// Default peer timeout in milliseconds.
pub const DEFAULT_TIMEOUT_MS: u64 = 5_000;
/// Default heartbeat interval in milliseconds.
pub const DEFAULT_HEARTBEAT_INTERVAL_MS: u64 = 1_000;
/// Maximum datagrams processed per poll call.
pub const MAX_DATAGRAMS_PER_POLL: usize = 64;
/// Maximum lease key length in UTF-8 bytes.
pub const MAX_LEASE_KEY_BYTES: usize = 128;
/// Maximum simultaneous active leases tracked by the host.
pub const MAX_LEASES: usize = 64;
/// Maximum preview payload bytes.
pub const MAX_PREVIEW_BYTES: usize = 4096;
/// Minimum accepted lease TTL in milliseconds.
pub const MIN_LEASE_TTL_MS: u64 = 1;
/// Maximum accepted lease TTL in milliseconds.
pub const MAX_LEASE_TTL_MS: u64 = 60_000;
/// Default lease TTL used by cooperative UI helpers.
pub const DEFAULT_LEASE_TTL_MS: u64 = 2_000;
/// Maximum previews accepted for one lease per second of authoritative time.
pub const MAX_PREVIEWS_PER_SECOND: u32 = 120;
/// Length of a host-issued session token in bytes.
pub const SESSION_TOKEN_BYTES: usize = 16;
/// Length of the lowercase hex representation of a session token.
pub const SESSION_TOKEN_HEX_LEN: usize = SESSION_TOKEN_BYTES * 2;
/// Maximum accepted invite string size in bytes (`host:port#token`).
pub const MAX_INVITE_BYTES: usize = 64;
/// Default sustained incoming message rate per peer (messages per second).
pub const DEFAULT_MAX_MSGS_PER_SEC: u32 = 512;
/// Default incoming message burst per peer (token bucket capacity).
pub const DEFAULT_MAX_MSG_BURST: u32 = 256;
/// Upper bound for the configurable per-peer message rate.
pub const MAX_RATE_LIMIT_MSGS_PER_SEC: u32 = 100_000;
/// Upper bound for the configurable per-peer token bucket capacity.
pub const MAX_RATE_LIMIT_BURST: u32 = 10_000;
/// Maximum number of per-source rate-limit buckets retained by an endpoint.
pub const MAX_RATE_BUCKETS: usize = 64;
/// Idle time after which an unused rate-limit bucket may be evicted.
pub const RATE_BUCKET_IDLE_MS: u64 = 10_000;
/// Default maximum number of simultaneously held leases per guest peer.
pub const DEFAULT_MAX_LEASES_PER_PEER: usize = 16;

/// Stable peer identifier. `1` is reserved for the host.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct PeerId(pub u32);

impl PeerId {
    /// Host peer identifier.
    pub const HOST: Self = Self(1);

    /// Returns the raw numeric identifier.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Returns `true` for the reserved host identifier.
    #[must_use]
    pub const fn is_host(self) -> bool {
        self.0 == Self::HOST.0
    }
}

impl fmt::Display for PeerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "peer#{}", self.0)
    }
}

/// Typed error for session token hex decoding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TokenError {
    /// Hex string length does not match [`SESSION_TOKEN_HEX_LEN`].
    InvalidLength {
        /// Observed byte length.
        found: usize,
        /// Required byte length.
        expected: usize,
    },
    /// A non-hex character was found at `index`.
    InvalidChar {
        /// Byte offset of the offending character.
        index: usize,
    },
}

impl fmt::Display for TokenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLength { found, expected } => write!(
                f,
                "некорректная длина токена сессии: {found} символов (ожидается {expected})"
            ),
            Self::InvalidChar { index } => {
                write!(f, "некорректный hex-символ токена сессии в позиции {index}")
            }
        }
    }
}

impl std::error::Error for TokenError {}

/// Host-issued 16-byte session token (hex in CLI/invite, raw on the wire).
///
/// A token is an optional shared secret for a LAN session. When a host
/// configures a token, every `Hello` must present the exact same token or the
/// host answers with a typed [`RejectCode::InvalidToken`] reject and never
/// allocates a peer id. When no token is configured the session behaves as
/// before (backward-compatible).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SessionToken([u8; SESSION_TOKEN_BYTES]);

impl SessionToken {
    /// Creates a token from raw bytes.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; SESSION_TOKEN_BYTES]) -> Self {
        Self(bytes)
    }

    /// Returns the raw token bytes.
    #[must_use]
    pub const fn bytes(self) -> [u8; SESSION_TOKEN_BYTES] {
        self.0
    }

    /// Deterministically derives a token from a configuration seed.
    ///
    /// The same seed always produces the same token (`SplitMix64` mixing); the
    /// derivation is a configuration convenience and is not a CSPRNG.
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        fn splitmix64(state: u64) -> u64 {
            let mut value = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            value ^ (value >> 31)
        }
        let first = splitmix64(seed ^ 0x51A5_5EED_D1CE_0001);
        let second = splitmix64(seed.wrapping_add(0xD1B5_4A32_D192_ED03));
        let mut bytes = [0_u8; SESSION_TOKEN_BYTES];
        bytes[..8].copy_from_slice(&first.to_le_bytes());
        bytes[8..].copy_from_slice(&second.to_le_bytes());
        if bytes.iter().all(|&byte| byte == 0) {
            bytes[0] = 1;
        }
        Self(bytes)
    }

    /// Parses a [`SESSION_TOKEN_HEX_LEN`]-character hex string.
    ///
    /// Both lowercase and uppercase ASCII hex digits are accepted.
    ///
    /// # Errors
    ///
    /// Returns [`TokenError`] for a wrong length or a non-hex character.
    pub fn from_hex(text: &str) -> Result<Self, TokenError> {
        fn hex_digit(byte: u8, index: usize) -> Result<u8, TokenError> {
            match byte {
                b'0'..=b'9' => Ok(byte - b'0'),
                b'a'..=b'f' => Ok(byte - b'a' + 10),
                b'A'..=b'F' => Ok(byte - b'A' + 10),
                _ => Err(TokenError::InvalidChar { index }),
            }
        }
        let raw = text.as_bytes();
        if raw.len() != SESSION_TOKEN_HEX_LEN {
            return Err(TokenError::InvalidLength {
                found: raw.len(),
                expected: SESSION_TOKEN_HEX_LEN,
            });
        }
        let mut bytes = [0_u8; SESSION_TOKEN_BYTES];
        for (index, slot) in bytes.iter_mut().enumerate() {
            let offset = index * 2;
            let high = hex_digit(raw[offset], offset)?;
            let low = hex_digit(raw[offset + 1], offset + 1)?;
            *slot = (high << 4) | low;
        }
        Ok(Self(bytes))
    }

    /// Formats the token as lowercase hex ([`SESSION_TOKEN_HEX_LEN`] chars).
    #[must_use]
    pub fn to_hex(self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(SESSION_TOKEN_HEX_LEN);
        for byte in self.0 {
            let high = usize::from(byte >> 4);
            let low = usize::from(byte & 0x0F);
            out.push(char::from(HEX[high]));
            out.push(char::from(HEX[low]));
        }
        out
    }

    /// Constant-time comparison used by token verification.
    #[must_use]
    pub fn constant_time_eq(self, other: Self) -> bool {
        let mut diff = 0_u8;
        for (left, right) in self.0.iter().zip(other.0.iter()) {
            diff |= left ^ right;
        }
        diff == 0
    }
}

impl fmt::Display for SessionToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl std::str::FromStr for SessionToken {
    type Err = TokenError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        Self::from_hex(text)
    }
}

/// Typed error for invite string parsing/validation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InviteError {
    /// Invite string is empty.
    Empty,
    /// Invite string exceeds [`MAX_INVITE_BYTES`].
    TooLong {
        /// Actual length in bytes.
        len: usize,
        /// Maximum accepted length in bytes.
        max: usize,
    },
    /// Invite string is malformed (missing `#`, whitespace or control bytes).
    InvalidFormat,
    /// Host address is not a valid IPv4 `ip:port` endpoint.
    InvalidAddress,
    /// Host port is zero.
    InvalidPort(u16),
    /// Host address is unspecified (`0.0.0.0`) or not unicast.
    UnusableAddress,
    /// IPv6 host addresses are not supported by the LAN invite format.
    UnsupportedAddress,
    /// Token part is not a valid hex session token.
    InvalidToken(TokenError),
}

impl fmt::Display for InviteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("строка приглашения пуста"),
            Self::TooLong { len, max } => {
                write!(f, "приглашение {len} байт превышает лимит {max}")
            }
            Self::InvalidFormat => {
                f.write_str("некорректный формат приглашения: ожидается host:port#token")
            }
            Self::InvalidAddress => f.write_str("некорректный адрес хоста в приглашении"),
            Self::InvalidPort(_) => f.write_str("порт хоста в приглашении не может быть 0"),
            Self::UnusableAddress => {
                f.write_str("адрес хоста в приглашении должен быть конкретным unicast IPv4")
            }
            Self::UnsupportedAddress => {
                f.write_str("приглашение поддерживает только IPv4-адрес хоста")
            }
            Self::InvalidToken(error) => write!(f, "некорректный токен в приглашении: {error}"),
        }
    }
}

impl std::error::Error for InviteError {}

impl From<TokenError> for InviteError {
    fn from(error: TokenError) -> Self {
        Self::InvalidToken(error)
    }
}

/// Validated LAN session invite in the canonical `host:port#token` format.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SessionInvite {
    /// Host IPv4 endpoint (`ip:port`).
    pub addr: SocketAddr,
    /// Session token required by the host.
    pub token: SessionToken,
}

impl SessionInvite {
    /// Creates a validated invite.
    ///
    /// # Errors
    ///
    /// Returns [`InviteError`] for IPv6, zero port, unspecified/broadcast/
    /// multicast addresses.
    pub fn new(addr: SocketAddr, token: SessionToken) -> Result<Self, InviteError> {
        match addr {
            SocketAddr::V4(v4) => {
                if v4.port() == 0 {
                    return Err(InviteError::InvalidPort(0));
                }
                let ip = *v4.ip();
                if ip.is_unspecified() {
                    return Err(InviteError::UnusableAddress);
                }
                if ip.is_broadcast() || ip.is_multicast() {
                    return Err(InviteError::UnusableAddress);
                }
                Ok(Self { addr, token })
            }
            SocketAddr::V6(_) => Err(InviteError::UnsupportedAddress),
        }
    }

    /// Parses a strict `host:port#token` invite string.
    ///
    /// # Errors
    ///
    /// Returns [`InviteError`] for empty/oversized input, whitespace or
    /// control characters, a missing separator, an invalid/non-unicast IPv4
    /// address, port 0, or an invalid token.
    pub fn parse(text: &str) -> Result<Self, InviteError> {
        if text.is_empty() {
            return Err(InviteError::Empty);
        }
        if text.len() > MAX_INVITE_BYTES {
            return Err(InviteError::TooLong {
                len: text.len(),
                max: MAX_INVITE_BYTES,
            });
        }
        if text.chars().any(|ch| ch.is_control() || ch.is_whitespace()) {
            return Err(InviteError::InvalidFormat);
        }
        let Some((addr_part, token_part)) = text.split_once('#') else {
            return Err(InviteError::InvalidFormat);
        };
        if token_part.contains('#') {
            return Err(InviteError::InvalidFormat);
        }
        let addr: SocketAddr = addr_part.parse().map_err(|_| InviteError::InvalidAddress)?;
        let token = SessionToken::from_hex(token_part)?;
        Self::new(addr, token)
    }

    /// Formats the canonical `host:port#token` invite string.
    #[must_use]
    pub fn format_string(&self) -> String {
        format!("{}#{}", self.addr, self.token.to_hex())
    }
}

impl fmt::Display for SessionInvite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}#{}", self.addr, self.token.to_hex())
    }
}

/// Monotonic authoritative document revision.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Default)]
pub struct Revision(pub u64);

impl Revision {
    /// Initial revision before any committed edit.
    pub const ZERO: Self = Self(0);

    /// Returns the raw numeric revision.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns the next revision or an overflow error.
    pub fn next(self) -> Result<Self, CollabError> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or(CollabError::RevisionOverflow)
    }
}

impl fmt::Display for Revision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "rev{}", self.0)
    }
}

/// Role assigned to a peer.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum PeerRole {
    /// Session owner; authoritative.
    Host,
    /// May submit edits and presence.
    Editor,
    /// May observe and send presence, but edits are rejected.
    Viewer,
}

impl PeerRole {
    fn code(self) -> u8 {
        match self {
            Self::Host => 1,
            Self::Editor => 2,
            Self::Viewer => 3,
        }
    }

    fn from_code(code: u8) -> Result<Self, CollabError> {
        match code {
            1 => Ok(Self::Host),
            2 => Ok(Self::Editor),
            3 => Ok(Self::Viewer),
            _ => Err(CollabError::InvalidPacket(format!(
                "неизвестная роль peer: {code}"
            ))),
        }
    }

    /// Returns `true` when the role may submit document edits.
    #[must_use]
    pub const fn can_edit(self) -> bool {
        matches!(self, Self::Host | Self::Editor)
    }
}

impl fmt::Display for PeerRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Host => "host",
            Self::Editor => "editor",
            Self::Viewer => "viewer",
        };
        f.write_str(name)
    }
}

/// Presence information broadcast by a peer.
#[derive(Clone, Debug, Eq, PartialEq, Default)]
pub struct PeerPresence {
    /// Logical workspace/document location selected by the peer.
    pub workspace: String,
    /// Selected object identifiers.
    pub selection: Vec<String>,
}

impl PeerPresence {
    /// Validates presence limits.
    pub fn validate(&self) -> Result<(), CollabError> {
        validate_text("workspace", &self.workspace, MAX_WORKSPACE_BYTES)?;
        if self.selection.len() > MAX_SELECTION_ITEMS {
            return Err(CollabError::LimitExceeded(format!(
                "selection содержит {} элементов, лимит {MAX_SELECTION_ITEMS}",
                self.selection.len()
            )));
        }
        for item in &self.selection {
            validate_text("selection item", item, MAX_SELECTION_ITEM_BYTES)?;
        }
        Ok(())
    }
}

/// Cooperative object lease request (`client -> host`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LeaseRequest {
    /// Lease key, for example a location object identifier.
    pub key: String,
    /// Requested lease duration in milliseconds.
    pub ttl_ms: u64,
}

/// Grant or renewal of a lease (`host -> all peers`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LeaseGranted {
    /// Lease key.
    pub key: String,
    /// Current lease holder.
    pub holder: PeerId,
    /// Granted lease duration in milliseconds.
    pub ttl_ms: u64,
}

/// Denial of a lease request or foreign release (`host -> requester`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LeaseDenied {
    /// Lease key.
    pub key: String,
    /// Current active holder blocking the request.
    pub holder: PeerId,
}

/// Release or expiry of a lease (`owner -> host`, `host -> all peers`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LeaseRelease {
    /// Lease key.
    pub key: String,
}

/// Opaque non-revisioned live preview (`owner -> host -> other peers`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Preview {
    /// Lease key that authorizes the preview.
    pub key: String,
    /// Monotonic per-lease sequence number supplied by the holder.
    pub seq: u32,
    /// Opaque preview payload, limited by [`MAX_PREVIEW_BYTES`].
    pub payload: Vec<u8>,
}

/// Public information about an active lease.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LeaseInfo {
    /// Lease key.
    pub key: String,
    /// Peer currently holding the lease.
    pub holder: PeerId,
    /// Authoritative expiration timestamp in milliseconds.
    pub expires_at_ms: u64,
    /// Remaining lease duration at the time of the query.
    pub remaining_ms: u64,
}

/// Result of a host-local lease operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LeaseOutcome {
    /// Lease was granted or refreshed for the host.
    Granted(LeaseInfo),
    /// Lease is held by another peer.
    Denied {
        /// Current active holder.
        holder: PeerId,
    },
}

/// Public information about a peer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PeerInfo {
    /// Stable peer identifier.
    pub id: PeerId,
    /// Display name.
    pub name: String,
    /// Assigned role.
    pub role: PeerRole,
    /// Last known presence.
    pub presence: PeerPresence,
    /// Whether the peer is currently connected.
    pub connected: bool,
}

/// Document contract used by the collaboration engine.
///
/// Implementations must be deterministic. [`CollabDocument::apply`] must not
/// mutate state when it returns an error. [`CollabDocument::validate_op`] must
/// be pure: it must not mutate document state and is called by the host before
/// speculative apply.
pub trait CollabDocument: Sized {
    /// Applies an operation to the document.
    fn apply(&mut self, op: &[u8]) -> Result<(), String>;
    /// Validates an operation for the given peer role before speculative apply.
    ///
    /// The default accepts all operations for backward compatibility. Host calls
    /// this for every incoming `Edit` before [`Self::apply`]; an error rejects
    /// the edit without mutating revision or document state.
    fn validate_op(&self, op: &[u8], role: PeerRole) -> Result<(), String> {
        let _ = (op, role);
        Ok(())
    }
    /// Returns a full snapshot of the document.
    fn snapshot(&self) -> Vec<u8>;
    /// Restores a document from a full snapshot.
    fn from_snapshot(bytes: &[u8]) -> Result<Self, String>;
}

/// Typed collaboration error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CollabError {
    /// Transport-layer error.
    Transport(String),
    /// Packet is malformed or violates protocol rules.
    InvalidPacket(String),
    /// Unsupported protocol version.
    UnsupportedVersion {
        /// Version found in packet.
        found: u16,
        /// Supported version.
        expected: u16,
    },
    /// Peer is not known to the session.
    UnknownPeer(PeerId),
    /// Peer role does not allow the requested action.
    PermissionDenied {
        /// Peer that attempted the action.
        peer: PeerId,
        /// Assigned role.
        role: PeerRole,
        /// Action name.
        action: &'static str,
    },
    /// Edit base revision does not match current authoritative revision.
    StaleRevision {
        /// Revision expected by the host.
        expected: Revision,
        /// Revision supplied by the client.
        got: Revision,
    },
    /// Document reducer rejected an operation.
    DocumentRejected(String),
    /// A configured limit was exceeded.
    LimitExceeded(String),
    /// Session is not connected/ready for the operation.
    NotConnected,
    /// Peer/session timed out.
    Timeout(PeerId),
    /// A bounded queue or buffer would overflow.
    QueueFull(String),
    /// Revision counter overflow.
    RevisionOverflow,
    /// Hello did not present the host-required session token.
    TokenRejected,
    /// Internal invariant violation guarded by checked state transitions.
    InvalidState(String),
}

impl fmt::Display for CollabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Transport(message) => write!(f, "ошибка транспорта коллаборации: {message}"),
            Self::InvalidPacket(message) => {
                write!(f, "некорректный пакет коллаборации: {message}")
            }
            Self::UnsupportedVersion { found, expected } => write!(
                f,
                "неподдерживаемая версия протокола коллаборации {found} (ожидается {expected})"
            ),
            Self::UnknownPeer(peer) => write!(f, "неизвестный peer {peer}"),
            Self::PermissionDenied { peer, role, action } => write!(
                f,
                "peer {peer} с ролью {role} не имеет права на действие: {action}"
            ),
            Self::StaleRevision { expected, got } => {
                write!(
                    f,
                    "устаревшая ревизия: ожидалась {expected}, получена {got}"
                )
            }
            Self::DocumentRejected(message) => {
                write!(f, "документ отклонил операцию: {message}")
            }
            Self::LimitExceeded(message) => write!(f, "превышен лимит коллаборации: {message}"),
            Self::NotConnected => f.write_str("сессия коллаборации не подключена"),
            Self::Timeout(peer) => write!(f, "таймаут peer {peer}"),
            Self::QueueFull(message) => {
                write!(f, "очередь коллаборации переполнена: {message}")
            }
            Self::RevisionOverflow => f.write_str("переполнение ревизии документа"),
            Self::TokenRejected => f.write_str("некорректный или отсутствующий токен сессии"),
            Self::InvalidState(message) => {
                write!(f, "некорректное состояние коллаборации: {message}")
            }
        }
    }
}

impl std::error::Error for CollabError {}

impl From<NetError> for CollabError {
    fn from(value: NetError) -> Self {
        Self::Transport(value.to_string())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MessageKind {
    Hello,
    Welcome,
    Presence,
    Edit,
    Commit,
    Reject,
    ResyncRequest,
    Snapshot,
    Leave,
    Heartbeat,
    LeaseRequest,
    LeaseGranted,
    LeaseDenied,
    LeaseRelease,
    Preview,
    SnapshotBegin,
    SnapshotChunk,
    SnapshotEnd,
    SnapshotNack,
}

impl MessageKind {
    const fn code(self) -> u8 {
        match self {
            Self::Hello => 1,
            Self::Welcome => 2,
            Self::Presence => 3,
            Self::Edit => 4,
            Self::Commit => 5,
            Self::Reject => 6,
            Self::ResyncRequest => 7,
            Self::Snapshot => 8,
            Self::Leave => 9,
            Self::Heartbeat => 10,
            Self::LeaseRequest => 11,
            Self::LeaseGranted => 12,
            Self::LeaseDenied => 13,
            Self::LeaseRelease => 14,
            Self::Preview => 15,
            Self::SnapshotBegin => 16,
            Self::SnapshotChunk => 17,
            Self::SnapshotEnd => 18,
            Self::SnapshotNack => 19,
        }
    }

    fn from_code(code: u8) -> Result<Self, CollabError> {
        match code {
            1 => Ok(Self::Hello),
            2 => Ok(Self::Welcome),
            3 => Ok(Self::Presence),
            4 => Ok(Self::Edit),
            5 => Ok(Self::Commit),
            6 => Ok(Self::Reject),
            7 => Ok(Self::ResyncRequest),
            8 => Ok(Self::Snapshot),
            9 => Ok(Self::Leave),
            10 => Ok(Self::Heartbeat),
            11 => Ok(Self::LeaseRequest),
            12 => Ok(Self::LeaseGranted),
            13 => Ok(Self::LeaseDenied),
            14 => Ok(Self::LeaseRelease),
            15 => Ok(Self::Preview),
            16 => Ok(Self::SnapshotBegin),
            17 => Ok(Self::SnapshotChunk),
            18 => Ok(Self::SnapshotEnd),
            19 => Ok(Self::SnapshotNack),
            _ => Err(CollabError::InvalidPacket(format!(
                "неизвестный тип сообщения: {code}"
            ))),
        }
    }
}

/// Purpose carried by a chunked snapshot transfer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SnapshotPurpose {
    /// Resync / replacement snapshot delivered to an already known client.
    Snapshot,
    /// Initial or reconnect Welcome snapshot with peer metadata.
    Welcome,
}

impl SnapshotPurpose {
    const fn code(self) -> u8 {
        match self {
            Self::Snapshot => 1,
            Self::Welcome => 2,
        }
    }

    fn from_code(code: u8) -> Result<Self, CollabError> {
        match code {
            1 => Ok(Self::Snapshot),
            2 => Ok(Self::Welcome),
            _ => Err(CollabError::InvalidPacket(format!(
                "неизвестное назначение snapshot-передачи: {code}"
            ))),
        }
    }
}

/// Machine-readable reason for a rejected edit or request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RejectCode {
    /// Sender role does not allow the action.
    PermissionDenied,
    /// Base revision does not match the host revision.
    StaleRevision,
    /// Document reducer rejected the operation.
    DocumentRejected,
    /// Request was malformed or invalid in context.
    InvalidRequest,
    /// A configured limit was exceeded.
    LimitExceeded,
    /// Sender peer is unknown.
    UnknownPeer,
    /// Hello did not present the host-required session token.
    InvalidToken,
}

impl RejectCode {
    const fn code(self) -> u8 {
        match self {
            Self::PermissionDenied => 1,
            Self::StaleRevision => 2,
            Self::DocumentRejected => 3,
            Self::InvalidRequest => 4,
            Self::LimitExceeded => 5,
            Self::UnknownPeer => 6,
            Self::InvalidToken => 7,
        }
    }

    fn from_code(code: u8) -> Result<Self, CollabError> {
        match code {
            1 => Ok(Self::PermissionDenied),
            2 => Ok(Self::StaleRevision),
            3 => Ok(Self::DocumentRejected),
            4 => Ok(Self::InvalidRequest),
            5 => Ok(Self::LimitExceeded),
            6 => Ok(Self::UnknownPeer),
            7 => Ok(Self::InvalidToken),
            _ => Err(CollabError::InvalidPacket(format!(
                "неизвестный код отказа: {code}"
            ))),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct WirePeerInfo {
    id: PeerId,
    role: PeerRole,
    name: String,
    presence: PeerPresence,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum CollabMessage {
    Hello {
        name: String,
        requested_role: PeerRole,
        token: Option<SessionToken>,
    },
    Welcome {
        peer_id: PeerId,
        role: PeerRole,
        revision: Revision,
        snapshot: Option<Vec<u8>>,
        peers: Vec<WirePeerInfo>,
    },
    Presence {
        peer_id: PeerId,
        presence: PeerPresence,
    },
    Edit {
        peer_id: PeerId,
        base_revision: Revision,
        op: Vec<u8>,
    },
    Commit {
        revision: Revision,
        author: PeerId,
        op: Vec<u8>,
    },
    Reject {
        code: RejectCode,
        message: String,
        current_revision: Revision,
        snapshot: Option<Vec<u8>>,
    },
    ResyncRequest {
        peer_id: PeerId,
    },
    Snapshot {
        revision: Revision,
        snapshot: Vec<u8>,
    },
    Leave {
        peer_id: PeerId,
    },
    Heartbeat {
        peer_id: PeerId,
    },
    LeaseRequest(LeaseRequest),
    LeaseGranted(LeaseGranted),
    LeaseDenied(LeaseDenied),
    LeaseRelease(LeaseRelease),
    Preview(Preview),
    SnapshotBegin {
        transfer_id: u32,
        revision: Revision,
        total_len: u32,
        chunk_size: u16,
        chunk_count: u16,
        purpose: SnapshotPurpose,
    },
    SnapshotChunk {
        transfer_id: u32,
        index: u16,
        data: Vec<u8>,
    },
    SnapshotEnd {
        transfer_id: u32,
    },
    SnapshotNack {
        transfer_id: u32,
        missing: Vec<u16>,
    },
}

impl CollabMessage {
    fn kind(&self) -> MessageKind {
        match self {
            Self::Hello { .. } => MessageKind::Hello,
            Self::Welcome { .. } => MessageKind::Welcome,
            Self::Presence { .. } => MessageKind::Presence,
            Self::Edit { .. } => MessageKind::Edit,
            Self::Commit { .. } => MessageKind::Commit,
            Self::Reject { .. } => MessageKind::Reject,
            Self::ResyncRequest { .. } => MessageKind::ResyncRequest,
            Self::Snapshot { .. } => MessageKind::Snapshot,
            Self::Leave { .. } => MessageKind::Leave,
            Self::Heartbeat { .. } => MessageKind::Heartbeat,
            Self::LeaseRequest(_) => MessageKind::LeaseRequest,
            Self::LeaseGranted(_) => MessageKind::LeaseGranted,
            Self::LeaseDenied(_) => MessageKind::LeaseDenied,
            Self::LeaseRelease(_) => MessageKind::LeaseRelease,
            Self::Preview(_) => MessageKind::Preview,
            Self::SnapshotBegin { .. } => MessageKind::SnapshotBegin,
            Self::SnapshotChunk { .. } => MessageKind::SnapshotChunk,
            Self::SnapshotEnd { .. } => MessageKind::SnapshotEnd,
            Self::SnapshotNack { .. } => MessageKind::SnapshotNack,
        }
    }
}

struct Encoder {
    buf: Vec<u8>,
}

impl Encoder {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn push_u8(&mut self, value: u8) {
        self.buf.push(value);
    }

    fn push_u16(&mut self, value: u16) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    fn push_u32(&mut self, value: u32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    fn push_u64(&mut self, value: u64) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    fn push_fixed(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    fn push_bytes_u16(&mut self, bytes: &[u8], field: &str, max: usize) -> Result<(), CollabError> {
        if bytes.len() > max {
            return Err(CollabError::LimitExceeded(format!(
                "{field}: размер {} байт превышает лимит {max}",
                bytes.len()
            )));
        }
        let len = u16::try_from(bytes.len()).map_err(|_| {
            CollabError::LimitExceeded(format!("{field}: длина не помещается в u16"))
        })?;
        self.push_u16(len);
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    fn push_bytes_u32(&mut self, bytes: &[u8], field: &str, max: usize) -> Result<(), CollabError> {
        if bytes.len() > max {
            return Err(CollabError::LimitExceeded(format!(
                "{field}: размер {} байт превышает лимит {max}",
                bytes.len()
            )));
        }
        let len = u32::try_from(bytes.len()).map_err(|_| {
            CollabError::LimitExceeded(format!("{field}: длина не помещается в u32"))
        })?;
        self.push_u32(len);
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    fn push_string_u16(&mut self, value: &str, field: &str, max: usize) -> Result<(), CollabError> {
        validate_text(field, value, max)?;
        self.push_bytes_u16(value.as_bytes(), field, max)
    }

    fn into_packet(self, kind: MessageKind) -> Result<Vec<u8>, CollabError> {
        let payload_len = self.buf.len();
        if payload_len > MAX_COLLAB_PAYLOAD_BYTES {
            return Err(CollabError::LimitExceeded(format!(
                "payload {payload_len} bytes exceeds limit {MAX_COLLAB_PAYLOAD_BYTES}"
            )));
        }
        let payload_len_u32 = u32::try_from(payload_len)
            .map_err(|_| CollabError::LimitExceeded("payload длина не помещается в u32".into()))?;
        let mut out = Vec::with_capacity(COLLAB_HEADER_SIZE + payload_len);
        out.extend_from_slice(&COLLAB_MAGIC);
        out.extend_from_slice(&COLLAB_VERSION.to_le_bytes());
        out.push(kind.code());
        out.push(0);
        out.extend_from_slice(&payload_len_u32.to_le_bytes());
        out.extend_from_slice(&self.buf);
        Ok(out)
    }
}

struct Decoder<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_exact(&mut self, n: usize, field: &str) -> Result<&'a [u8], CollabError> {
        if self.remaining() < n {
            return Err(CollabError::InvalidPacket(format!(
                "неожиданный конец пакета при чтении {field}"
            )));
        }
        let start = self.pos;
        self.pos += n;
        Ok(&self.buf[start..start + n])
    }

    fn read_u8(&mut self, field: &str) -> Result<u8, CollabError> {
        let bytes = self.read_exact(1, field)?;
        Ok(bytes[0])
    }

    fn read_u16(&mut self, field: &str) -> Result<u16, CollabError> {
        let bytes = self.read_exact(2, field)?;
        let mut arr = [0_u8; 2];
        arr.copy_from_slice(bytes);
        Ok(u16::from_le_bytes(arr))
    }

    fn read_u32(&mut self, field: &str) -> Result<u32, CollabError> {
        let bytes = self.read_exact(4, field)?;
        let mut arr = [0_u8; 4];
        arr.copy_from_slice(bytes);
        Ok(u32::from_le_bytes(arr))
    }

    fn read_u64(&mut self, field: &str) -> Result<u64, CollabError> {
        let bytes = self.read_exact(8, field)?;
        let mut arr = [0_u8; 8];
        arr.copy_from_slice(bytes);
        Ok(u64::from_le_bytes(arr))
    }

    fn read_bytes_u16(&mut self, field: &str, max: usize) -> Result<Vec<u8>, CollabError> {
        let len = usize::from(self.read_u16(field)?);
        if len > max {
            return Err(CollabError::LimitExceeded(format!(
                "{field}: размер {len} байт превышает лимит {max}"
            )));
        }
        let bytes = self.read_exact(len, field)?;
        Ok(bytes.to_vec())
    }

    fn read_bytes_u32(&mut self, field: &str, max: usize) -> Result<Vec<u8>, CollabError> {
        let len_u32 = self.read_u32(field)?;
        let len = usize::try_from(len_u32).map_err(|_| {
            CollabError::InvalidPacket(format!("{field}: длина не помещается в usize"))
        })?;
        if len > max {
            return Err(CollabError::LimitExceeded(format!(
                "{field}: размер {len} байт превышает лимит {max}"
            )));
        }
        let bytes = self.read_exact(len, field)?;
        Ok(bytes.to_vec())
    }

    fn read_string_u16(&mut self, field: &str, max: usize) -> Result<String, CollabError> {
        let bytes = self.read_bytes_u16(field, max)?;
        let text = String::from_utf8(bytes)
            .map_err(|_| CollabError::InvalidPacket(format!("{field}: некорректный UTF-8")))?;
        validate_text(field, &text, max)?;
        Ok(text)
    }

    fn finish(&self) -> Result<(), CollabError> {
        if self.pos != self.buf.len() {
            return Err(CollabError::InvalidPacket(format!(
                "лишние байты в payload: {}",
                self.remaining()
            )));
        }
        Ok(())
    }
}

fn validate_text(field: &str, value: &str, max_bytes: usize) -> Result<(), CollabError> {
    let len = value.len();
    if len > max_bytes {
        return Err(CollabError::LimitExceeded(format!(
            "{field}: размер {len} байт превышает лимит {max_bytes}"
        )));
    }
    if value.chars().any(|ch| ch == '\0') {
        return Err(CollabError::InvalidPacket(format!(
            "{field}: содержит NUL-байт/символ"
        )));
    }
    Ok(())
}

fn validate_lease_key(key: &str) -> Result<(), CollabError> {
    validate_text("lease key", key, MAX_LEASE_KEY_BYTES)?;
    if key.is_empty() {
        return Err(CollabError::InvalidPacket(
            "lease key не может быть пустым".into(),
        ));
    }
    Ok(())
}

fn validate_lease_ttl(ttl_ms: u64) -> Result<(), CollabError> {
    if !(MIN_LEASE_TTL_MS..=MAX_LEASE_TTL_MS).contains(&ttl_ms) {
        return Err(CollabError::LimitExceeded(format!(
            "lease ttl {ttl_ms} мс вне диапазона {MIN_LEASE_TTL_MS}..={MAX_LEASE_TTL_MS}"
        )));
    }
    Ok(())
}

fn validate_lease_holder(holder: PeerId) -> Result<(), CollabError> {
    if holder.0 == 0 {
        return Err(CollabError::InvalidPacket(
            "lease holder не может быть 0".into(),
        ));
    }
    Ok(())
}

fn validate_preview_payload(payload: &[u8]) -> Result<(), CollabError> {
    if payload.len() > MAX_PREVIEW_BYTES {
        return Err(CollabError::LimitExceeded(format!(
            "preview payload {} байт превышает лимит {MAX_PREVIEW_BYTES}",
            payload.len()
        )));
    }
    Ok(())
}

fn validate_inline_snapshot(bytes: &[u8], field: &str) -> Result<(), CollabError> {
    if bytes.len() > MAX_INLINE_SNAPSHOT_BYTES {
        return Err(CollabError::LimitExceeded(format!(
            "{field}: снапшот {} байт превышает inline-лимит {MAX_INLINE_SNAPSHOT_BYTES}",
            bytes.len()
        )));
    }
    Ok(())
}

fn validate_transfer_id(transfer_id: u32) -> Result<(), CollabError> {
    if transfer_id == 0 {
        return Err(CollabError::InvalidPacket(
            "transfer_id не может быть 0".into(),
        ));
    }
    Ok(())
}

fn validate_transfer_params(
    total_len: u32,
    chunk_size: u16,
    chunk_count: u16,
) -> Result<(usize, usize), CollabError> {
    let total = usize::try_from(total_len)
        .map_err(|_| CollabError::InvalidPacket("total_len не помещается в usize".into()))?;
    if total == 0 || total > MAX_SNAPSHOT_BYTES {
        return Err(CollabError::LimitExceeded(format!(
            "snapshot transfer: total_len {total} вне диапазона 1..={MAX_SNAPSHOT_BYTES}"
        )));
    }
    let chunk = usize::from(chunk_size);
    if !(MIN_SNAPSHOT_CHUNK_SIZE..=MAX_SNAPSHOT_CHUNK_SIZE).contains(&chunk) {
        return Err(CollabError::LimitExceeded(format!(
            "snapshot transfer: chunk_size {chunk} вне диапазона {MIN_SNAPSHOT_CHUNK_SIZE}..={MAX_SNAPSHOT_CHUNK_SIZE}"
        )));
    }
    let numerator = total.checked_add(chunk - 1).ok_or_else(|| {
        CollabError::LimitExceeded("snapshot transfer: переполнение chunk_count".into())
    })?;
    let expected = numerator / chunk;
    let expected_u16 = u16::try_from(expected).map_err(|_| {
        CollabError::LimitExceeded(format!(
            "snapshot transfer: chunk_count {expected} не помещается в u16"
        ))
    })?;
    if expected_u16 == 0 || expected_u16 != chunk_count {
        return Err(CollabError::InvalidPacket(format!(
            "snapshot transfer: chunk_count {chunk_count} не соответствует total_len/chunk_size ({expected_u16})"
        )));
    }
    Ok((total, chunk))
}

fn chunk_expected_len(total_len: usize, chunk_size: usize, index: usize) -> Option<usize> {
    let start = index.checked_mul(chunk_size)?;
    if start >= total_len {
        return None;
    }
    let remaining = total_len.checked_sub(start)?;
    Some(remaining.min(chunk_size))
}

fn validate_nack_indices(missing: &[u16]) -> Result<(), CollabError> {
    if missing.is_empty() {
        return Err(CollabError::InvalidPacket(
            "SnapshotNack: список missing не может быть пустым".into(),
        ));
    }
    if missing.len() > MAX_NACK_INDICES {
        return Err(CollabError::LimitExceeded(format!(
            "SnapshotNack: {} индексов превышает лимит {MAX_NACK_INDICES}",
            missing.len()
        )));
    }
    let mut previous: Option<u16> = None;
    for &index in missing {
        if let Some(last) = previous {
            if index <= last {
                return Err(CollabError::InvalidPacket(
                    "SnapshotNack: индексы missing должны строго возрастать".into(),
                ));
            }
        }
        previous = Some(index);
    }
    Ok(())
}

fn encode_presence(presence: &PeerPresence, enc: &mut Encoder) -> Result<(), CollabError> {
    presence.validate()?;
    enc.push_string_u16(&presence.workspace, "workspace", MAX_WORKSPACE_BYTES)?;
    let count = u16::try_from(presence.selection.len()).map_err(|_| {
        CollabError::LimitExceeded("selection: количество не помещается в u16".into())
    })?;
    enc.push_u16(count);
    for item in &presence.selection {
        enc.push_string_u16(item, "selection item", MAX_SELECTION_ITEM_BYTES)?;
    }
    Ok(())
}

fn decode_presence(dec: &mut Decoder<'_>) -> Result<PeerPresence, CollabError> {
    let workspace = dec.read_string_u16("workspace", MAX_WORKSPACE_BYTES)?;
    let count = usize::from(dec.read_u16("selection count")?);
    if count > MAX_SELECTION_ITEMS {
        return Err(CollabError::LimitExceeded(format!(
            "selection содержит {count} элементов, лимит {MAX_SELECTION_ITEMS}"
        )));
    }
    let mut selection = Vec::with_capacity(count);
    for _ in 0..count {
        selection.push(dec.read_string_u16("selection item", MAX_SELECTION_ITEM_BYTES)?);
    }
    let presence = PeerPresence {
        workspace,
        selection,
    };
    presence.validate()?;
    Ok(presence)
}

fn encode_peer_info(info: &WirePeerInfo, enc: &mut Encoder) -> Result<(), CollabError> {
    enc.push_u32(info.id.get());
    enc.push_u8(info.role.code());
    enc.push_string_u16(&info.name, "peer name", MAX_PEER_NAME_BYTES)?;
    encode_presence(&info.presence, enc)?;
    Ok(())
}

fn decode_peer_info(dec: &mut Decoder<'_>) -> Result<WirePeerInfo, CollabError> {
    let id = PeerId(dec.read_u32("peer id")?);
    if id.0 == 0 {
        return Err(CollabError::InvalidPacket("peer id не может быть 0".into()));
    }
    let role = PeerRole::from_code(dec.read_u8("peer role")?)?;
    let name = dec.read_string_u16("peer name", MAX_PEER_NAME_BYTES)?;
    let presence = decode_presence(dec)?;
    Ok(WirePeerInfo {
        id,
        role,
        name,
        presence,
    })
}

fn encode_message(message: &CollabMessage) -> Result<Vec<u8>, CollabError> {
    let mut enc = Encoder::new();
    match message {
        CollabMessage::Hello {
            name,
            requested_role,
            token,
        } => {
            if matches!(requested_role, PeerRole::Host) {
                return Err(CollabError::InvalidPacket(
                    "клиент не может запрашивать роль host".into(),
                ));
            }
            enc.push_string_u16(name, "name", MAX_PEER_NAME_BYTES)?;
            enc.push_u8(requested_role.code());
            match token {
                Some(token) => {
                    enc.push_u8(1);
                    enc.push_fixed(&token.bytes());
                }
                None => enc.push_u8(0),
            }
        }
        CollabMessage::Welcome { .. } => encode_welcome_message(message, &mut enc)?,
        CollabMessage::Presence { peer_id, presence } => {
            enc.push_u32(peer_id.get());
            encode_presence(presence, &mut enc)?;
        }
        CollabMessage::Edit {
            peer_id,
            base_revision,
            op,
        } => {
            enc.push_u32(peer_id.get());
            enc.push_u64(base_revision.get());
            enc.push_bytes_u32(op, "op", MAX_OP_BYTES)?;
        }
        CollabMessage::Commit {
            revision,
            author,
            op,
        } => {
            enc.push_u64(revision.get());
            enc.push_u32(author.get());
            enc.push_bytes_u32(op, "op", MAX_OP_BYTES)?;
        }
        CollabMessage::Reject {
            code,
            message,
            current_revision,
            snapshot,
        } => {
            enc.push_u8(code.code());
            enc.push_u64(current_revision.get());
            enc.push_string_u16(message, "reject message", 256)?;
            match snapshot {
                Some(bytes) => {
                    validate_inline_snapshot(bytes, "snapshot")?;
                    enc.push_u8(1);
                    enc.push_bytes_u32(bytes, "snapshot", MAX_INLINE_SNAPSHOT_BYTES)?;
                }
                None => {
                    enc.push_u8(0);
                }
            }
        }
        CollabMessage::ResyncRequest { peer_id }
        | CollabMessage::Leave { peer_id }
        | CollabMessage::Heartbeat { peer_id } => {
            enc.push_u32(peer_id.get());
        }
        CollabMessage::Snapshot { revision, snapshot } => {
            validate_inline_snapshot(snapshot, "snapshot")?;
            enc.push_u64(revision.get());
            enc.push_bytes_u32(snapshot, "snapshot", MAX_INLINE_SNAPSHOT_BYTES)?;
        }
        CollabMessage::LeaseRequest(_)
        | CollabMessage::LeaseGranted(_)
        | CollabMessage::LeaseDenied(_)
        | CollabMessage::LeaseRelease(_)
        | CollabMessage::Preview(_) => encode_lease_message(message, &mut enc)?,
        CollabMessage::SnapshotBegin { .. }
        | CollabMessage::SnapshotChunk { .. }
        | CollabMessage::SnapshotEnd { .. }
        | CollabMessage::SnapshotNack { .. } => encode_snapshot_message(message, &mut enc)?,
    }
    enc.into_packet(message.kind())
}

fn encode_welcome_message(message: &CollabMessage, enc: &mut Encoder) -> Result<(), CollabError> {
    let CollabMessage::Welcome {
        peer_id,
        role,
        revision,
        snapshot,
        peers,
    } = message
    else {
        return Err(CollabError::InvalidState(
            "encode_welcome_message вызван для не-Welcome сообщения".into(),
        ));
    };
    if peer_id.0 == 0 {
        return Err(CollabError::InvalidPacket("peer id не может быть 0".into()));
    }
    enc.push_u32(peer_id.get());
    enc.push_u8(role.code());
    enc.push_u64(revision.get());
    match snapshot {
        Some(bytes) => {
            validate_inline_snapshot(bytes, "snapshot")?;
            enc.push_u8(1);
            enc.push_bytes_u32(bytes, "snapshot", MAX_INLINE_SNAPSHOT_BYTES)?;
        }
        None => enc.push_u8(0),
    }
    if peers.len() > MAX_PEERS {
        return Err(CollabError::LimitExceeded(format!(
            "peers: {} превышает лимит {MAX_PEERS}",
            peers.len()
        )));
    }
    let count = u16::try_from(peers.len())
        .map_err(|_| CollabError::LimitExceeded("peers: количество не помещается в u16".into()))?;
    enc.push_u16(count);
    for peer in peers {
        encode_peer_info(peer, enc)?;
    }
    Ok(())
}

fn encode_snapshot_message(message: &CollabMessage, enc: &mut Encoder) -> Result<(), CollabError> {
    match message {
        CollabMessage::SnapshotBegin {
            transfer_id,
            revision,
            total_len,
            chunk_size,
            chunk_count,
            purpose,
        } => {
            validate_transfer_id(*transfer_id)?;
            validate_transfer_params(*total_len, *chunk_size, *chunk_count)?;
            enc.push_u32(*transfer_id);
            enc.push_u64(revision.get());
            enc.push_u32(*total_len);
            enc.push_u16(*chunk_size);
            enc.push_u16(*chunk_count);
            enc.push_u8(purpose.code());
        }
        CollabMessage::SnapshotChunk {
            transfer_id,
            index,
            data,
        } => {
            validate_transfer_id(*transfer_id)?;
            if data.is_empty() || data.len() > MAX_SNAPSHOT_CHUNK_SIZE {
                return Err(CollabError::LimitExceeded(format!(
                    "SnapshotChunk: размер данных {} вне диапазона 1..={MAX_SNAPSHOT_CHUNK_SIZE}",
                    data.len()
                )));
            }
            enc.push_u32(*transfer_id);
            enc.push_u16(*index);
            enc.push_bytes_u32(data, "snapshot chunk", MAX_SNAPSHOT_CHUNK_SIZE)?;
        }
        CollabMessage::SnapshotEnd { transfer_id } => {
            validate_transfer_id(*transfer_id)?;
            enc.push_u32(*transfer_id);
        }
        CollabMessage::SnapshotNack {
            transfer_id,
            missing,
        } => {
            validate_transfer_id(*transfer_id)?;
            validate_nack_indices(missing)?;
            enc.push_u32(*transfer_id);
            let count = u16::try_from(missing.len()).map_err(|_| {
                CollabError::LimitExceeded("SnapshotNack: количество не помещается в u16".into())
            })?;
            enc.push_u16(count);
            for &index in missing {
                enc.push_u16(index);
            }
        }
        _ => {
            return Err(CollabError::InvalidState(
                "encode_snapshot_message вызван для не-snapshot сообщения".into(),
            ))
        }
    }
    Ok(())
}

fn encode_lease_message(message: &CollabMessage, enc: &mut Encoder) -> Result<(), CollabError> {
    match message {
        CollabMessage::LeaseRequest(request) => {
            validate_lease_key(&request.key)?;
            validate_lease_ttl(request.ttl_ms)?;
            enc.push_string_u16(&request.key, "lease key", MAX_LEASE_KEY_BYTES)?;
            enc.push_u64(request.ttl_ms);
        }
        CollabMessage::LeaseGranted(granted) => {
            validate_lease_key(&granted.key)?;
            validate_lease_holder(granted.holder)?;
            validate_lease_ttl(granted.ttl_ms)?;
            enc.push_string_u16(&granted.key, "lease key", MAX_LEASE_KEY_BYTES)?;
            enc.push_u32(granted.holder.get());
            enc.push_u64(granted.ttl_ms);
        }
        CollabMessage::LeaseDenied(denied) => {
            validate_lease_key(&denied.key)?;
            validate_lease_holder(denied.holder)?;
            enc.push_string_u16(&denied.key, "lease key", MAX_LEASE_KEY_BYTES)?;
            enc.push_u32(denied.holder.get());
        }
        CollabMessage::LeaseRelease(release) => {
            validate_lease_key(&release.key)?;
            enc.push_string_u16(&release.key, "lease key", MAX_LEASE_KEY_BYTES)?;
        }
        CollabMessage::Preview(preview) => {
            validate_lease_key(&preview.key)?;
            validate_preview_payload(&preview.payload)?;
            enc.push_string_u16(&preview.key, "lease key", MAX_LEASE_KEY_BYTES)?;
            enc.push_u32(preview.seq);
            enc.push_bytes_u32(&preview.payload, "preview payload", MAX_PREVIEW_BYTES)?;
        }
        _ => {
            return Err(CollabError::InvalidState(
                "encode_lease_message вызван для не-lease сообщения".into(),
            ))
        }
    }
    Ok(())
}

fn decode_message(bytes: &[u8]) -> Result<CollabMessage, CollabError> {
    if bytes.len() < COLLAB_HEADER_SIZE {
        return Err(CollabError::InvalidPacket(format!(
            "packet too short: {} bytes",
            bytes.len()
        )));
    }
    if bytes.len() > MAX_COLLAB_PACKET_BYTES {
        return Err(CollabError::LimitExceeded(format!(
            "packet {} bytes exceeds limit {MAX_COLLAB_PACKET_BYTES}",
            bytes.len()
        )));
    }
    let mut header = Decoder::new(&bytes[..COLLAB_HEADER_SIZE]);
    let magic = header.read_exact(4, "magic")?;
    if magic != COLLAB_MAGIC {
        return Err(CollabError::InvalidPacket("invalid magic signature".into()));
    }
    let version = header.read_u16("version")?;
    if version != COLLAB_VERSION {
        return Err(CollabError::UnsupportedVersion {
            found: version,
            expected: COLLAB_VERSION,
        });
    }
    let kind = MessageKind::from_code(header.read_u8("kind")?)?;
    let _flags = header.read_u8("flags")?;
    let payload_len = usize::try_from(header.read_u32("payload_len")?)
        .map_err(|_| CollabError::InvalidPacket("payload_len does not fit into usize".into()))?;
    header.finish()?;
    if payload_len > MAX_COLLAB_PAYLOAD_BYTES {
        return Err(CollabError::LimitExceeded(format!(
            "payload {payload_len} bytes exceeds limit {MAX_COLLAB_PAYLOAD_BYTES}"
        )));
    }
    let expected = COLLAB_HEADER_SIZE
        .checked_add(payload_len)
        .ok_or_else(|| CollabError::InvalidPacket("packet length overflow".into()))?;
    if bytes.len() != expected {
        return Err(CollabError::InvalidPacket(format!(
            "packet length mismatch: header={payload_len}, actual={}",
            bytes.len().saturating_sub(COLLAB_HEADER_SIZE)
        )));
    }
    let mut dec = Decoder::new(&bytes[COLLAB_HEADER_SIZE..expected]);
    let message = decode_payload(kind, &mut dec)?;
    dec.finish()?;
    Ok(message)
}

fn decode_payload(kind: MessageKind, dec: &mut Decoder<'_>) -> Result<CollabMessage, CollabError> {
    match kind {
        MessageKind::Hello => {
            let name = dec.read_string_u16("name", MAX_PEER_NAME_BYTES)?;
            let requested_role = PeerRole::from_code(dec.read_u8("requested_role")?)?;
            if matches!(requested_role, PeerRole::Host) {
                return Err(CollabError::InvalidPacket(
                    "host role is not allowed in Hello".into(),
                ));
            }
            let token = match dec.read_u8("has_token")? {
                0 => None,
                1 => {
                    let raw = dec.read_exact(SESSION_TOKEN_BYTES, "session token")?;
                    let mut bytes = [0_u8; SESSION_TOKEN_BYTES];
                    bytes.copy_from_slice(raw);
                    Some(SessionToken::from_bytes(bytes))
                }
                _ => {
                    return Err(CollabError::InvalidPacket(
                        "Hello: has_token должен быть 0 или 1".into(),
                    ))
                }
            };
            Ok(CollabMessage::Hello {
                name,
                requested_role,
                token,
            })
        }
        MessageKind::Welcome => decode_welcome_payload(dec),
        MessageKind::Presence => {
            let peer_id = PeerId(dec.read_u32("peer id")?);
            let presence = decode_presence(dec)?;
            Ok(CollabMessage::Presence { peer_id, presence })
        }
        MessageKind::Edit => Ok(CollabMessage::Edit {
            peer_id: PeerId(dec.read_u32("peer id")?),
            base_revision: Revision(dec.read_u64("base_revision")?),
            op: dec.read_bytes_u32("op", MAX_OP_BYTES)?,
        }),
        MessageKind::Commit => Ok(CollabMessage::Commit {
            revision: Revision(dec.read_u64("revision")?),
            author: PeerId(dec.read_u32("author")?),
            op: dec.read_bytes_u32("op", MAX_OP_BYTES)?,
        }),
        MessageKind::Reject => decode_reject_payload(dec),
        MessageKind::ResyncRequest => Ok(CollabMessage::ResyncRequest {
            peer_id: PeerId(dec.read_u32("peer id")?),
        }),
        MessageKind::Snapshot => {
            let revision = Revision(dec.read_u64("revision")?);
            let snapshot = dec.read_bytes_u32("snapshot", MAX_INLINE_SNAPSHOT_BYTES)?;
            validate_inline_snapshot(&snapshot, "snapshot")?;
            Ok(CollabMessage::Snapshot { revision, snapshot })
        }
        MessageKind::Leave => Ok(CollabMessage::Leave {
            peer_id: PeerId(dec.read_u32("peer id")?),
        }),
        MessageKind::Heartbeat => Ok(CollabMessage::Heartbeat {
            peer_id: PeerId(dec.read_u32("peer id")?),
        }),
        MessageKind::LeaseRequest
        | MessageKind::LeaseGranted
        | MessageKind::LeaseDenied
        | MessageKind::LeaseRelease
        | MessageKind::Preview => decode_lease_payload(kind, dec),
        MessageKind::SnapshotBegin
        | MessageKind::SnapshotChunk
        | MessageKind::SnapshotEnd
        | MessageKind::SnapshotNack => decode_snapshot_payload(kind, dec),
    }
}

fn decode_welcome_payload(dec: &mut Decoder<'_>) -> Result<CollabMessage, CollabError> {
    let peer_id = PeerId(dec.read_u32("peer id")?);
    if peer_id.0 == 0 {
        return Err(CollabError::InvalidPacket("peer id must not be 0".into()));
    }
    let role = PeerRole::from_code(dec.read_u8("role")?)?;
    let revision = Revision(dec.read_u64("revision")?);
    let has_snapshot = dec.read_u8("has_snapshot")?;
    let snapshot = match has_snapshot {
        0 => None,
        1 => {
            let bytes = dec.read_bytes_u32("snapshot", MAX_INLINE_SNAPSHOT_BYTES)?;
            validate_inline_snapshot(&bytes, "snapshot")?;
            Some(bytes)
        }
        _ => {
            return Err(CollabError::InvalidPacket(
                "Welcome: has_snapshot должен быть 0 или 1".into(),
            ))
        }
    };
    let count = usize::from(dec.read_u16("peer count")?);
    if count > MAX_PEERS {
        return Err(CollabError::LimitExceeded(format!(
            "peer count {count} exceeds limit {MAX_PEERS}"
        )));
    }
    let mut peers = Vec::with_capacity(count);
    for _ in 0..count {
        peers.push(decode_peer_info(dec)?);
    }
    Ok(CollabMessage::Welcome {
        peer_id,
        role,
        revision,
        snapshot,
        peers,
    })
}

fn decode_reject_payload(dec: &mut Decoder<'_>) -> Result<CollabMessage, CollabError> {
    let code = RejectCode::from_code(dec.read_u8("reject code")?)?;
    let current_revision = Revision(dec.read_u64("current_revision")?);
    let message = dec.read_string_u16("reject message", 256)?;
    let has_snapshot = dec.read_u8("has_snapshot")?;
    let snapshot = match has_snapshot {
        0 => None,
        1 => {
            let bytes = dec.read_bytes_u32("snapshot", MAX_INLINE_SNAPSHOT_BYTES)?;
            validate_inline_snapshot(&bytes, "snapshot")?;
            Some(bytes)
        }
        _ => {
            return Err(CollabError::InvalidPacket(
                "has_snapshot must be 0 or 1".into(),
            ))
        }
    };
    Ok(CollabMessage::Reject {
        code,
        message,
        current_revision,
        snapshot,
    })
}

fn decode_snapshot_payload(
    kind: MessageKind,
    dec: &mut Decoder<'_>,
) -> Result<CollabMessage, CollabError> {
    match kind {
        MessageKind::SnapshotBegin => {
            let transfer_id = dec.read_u32("transfer_id")?;
            validate_transfer_id(transfer_id)?;
            let revision = Revision(dec.read_u64("revision")?);
            let total_len = dec.read_u32("total_len")?;
            let chunk_size = dec.read_u16("chunk_size")?;
            let chunk_count = dec.read_u16("chunk_count")?;
            let purpose = SnapshotPurpose::from_code(dec.read_u8("purpose")?)?;
            validate_transfer_params(total_len, chunk_size, chunk_count)?;
            Ok(CollabMessage::SnapshotBegin {
                transfer_id,
                revision,
                total_len,
                chunk_size,
                chunk_count,
                purpose,
            })
        }
        MessageKind::SnapshotChunk => {
            let transfer_id = dec.read_u32("transfer_id")?;
            validate_transfer_id(transfer_id)?;
            let index = dec.read_u16("index")?;
            let data = dec.read_bytes_u32("snapshot chunk", MAX_SNAPSHOT_CHUNK_SIZE)?;
            if data.is_empty() {
                return Err(CollabError::InvalidPacket(
                    "SnapshotChunk: пустые данные чанка".into(),
                ));
            }
            Ok(CollabMessage::SnapshotChunk {
                transfer_id,
                index,
                data,
            })
        }
        MessageKind::SnapshotEnd => {
            let transfer_id = dec.read_u32("transfer_id")?;
            validate_transfer_id(transfer_id)?;
            Ok(CollabMessage::SnapshotEnd { transfer_id })
        }
        MessageKind::SnapshotNack => {
            let transfer_id = dec.read_u32("transfer_id")?;
            validate_transfer_id(transfer_id)?;
            let count = usize::from(dec.read_u16("missing count")?);
            if count == 0 {
                return Err(CollabError::InvalidPacket(
                    "SnapshotNack: список missing не может быть пустым".into(),
                ));
            }
            if count > MAX_NACK_INDICES {
                return Err(CollabError::LimitExceeded(format!(
                    "SnapshotNack: {count} индексов превышает лимит {MAX_NACK_INDICES}"
                )));
            }
            let mut missing = Vec::with_capacity(count);
            for _ in 0..count {
                missing.push(dec.read_u16("missing index")?);
            }
            validate_nack_indices(&missing)?;
            Ok(CollabMessage::SnapshotNack {
                transfer_id,
                missing,
            })
        }
        _ => Err(CollabError::InvalidState(
            "decode_snapshot_payload вызван для не-snapshot сообщения".into(),
        )),
    }
}

fn decode_lease_payload(
    kind: MessageKind,
    dec: &mut Decoder<'_>,
) -> Result<CollabMessage, CollabError> {
    match kind {
        MessageKind::LeaseRequest => {
            let key = dec.read_string_u16("lease key", MAX_LEASE_KEY_BYTES)?;
            validate_lease_key(&key)?;
            let ttl_ms = dec.read_u64("lease ttl")?;
            validate_lease_ttl(ttl_ms)?;
            Ok(CollabMessage::LeaseRequest(LeaseRequest { key, ttl_ms }))
        }
        MessageKind::LeaseGranted => {
            let key = dec.read_string_u16("lease key", MAX_LEASE_KEY_BYTES)?;
            validate_lease_key(&key)?;
            let holder = PeerId(dec.read_u32("lease holder")?);
            validate_lease_holder(holder)?;
            let ttl_ms = dec.read_u64("lease ttl")?;
            validate_lease_ttl(ttl_ms)?;
            Ok(CollabMessage::LeaseGranted(LeaseGranted {
                key,
                holder,
                ttl_ms,
            }))
        }
        MessageKind::LeaseDenied => {
            let key = dec.read_string_u16("lease key", MAX_LEASE_KEY_BYTES)?;
            validate_lease_key(&key)?;
            let holder = PeerId(dec.read_u32("lease holder")?);
            validate_lease_holder(holder)?;
            Ok(CollabMessage::LeaseDenied(LeaseDenied { key, holder }))
        }
        MessageKind::LeaseRelease => {
            let key = dec.read_string_u16("lease key", MAX_LEASE_KEY_BYTES)?;
            validate_lease_key(&key)?;
            Ok(CollabMessage::LeaseRelease(LeaseRelease { key }))
        }
        MessageKind::Preview => {
            let key = dec.read_string_u16("lease key", MAX_LEASE_KEY_BYTES)?;
            validate_lease_key(&key)?;
            let seq = dec.read_u32("preview seq")?;
            let payload = dec.read_bytes_u32("preview payload", MAX_PREVIEW_BYTES)?;
            validate_preview_payload(&payload)?;
            Ok(CollabMessage::Preview(Preview { key, seq, payload }))
        }
        _ => Err(CollabError::InvalidState(
            "decode_lease_payload вызван для не-lease сообщения".into(),
        )),
    }
}

/// Session statistics for observability and deterministic tests.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CollabStats {
    /// Datagrams sent.
    pub packets_sent: u64,
    /// Datagrams received.
    pub packets_received: u64,
    /// Datagrams/packets dropped due to validation/limits.
    pub packets_dropped: u64,
    /// Edits accepted and committed by the host.
    pub commits_accepted: u64,
    /// Edits rejected by the host.
    pub commits_rejected: u64,
    /// Presence updates accepted.
    pub presence_updates: u64,
    /// Resync/snapshot responses sent.
    pub resyncs_sent: u64,
    /// Peers timed out.
    pub peers_timed_out: u64,
    /// Chunk packets sent (including retransmissions on NACK).
    pub snapshot_chunks_sent: u64,
    /// Valid snapshot chunks accepted into incoming transfers.
    pub snapshot_chunks_received: u64,
    /// Chunked snapshot transfers started.
    pub snapshot_transfers_started: u64,
    /// Chunked snapshot transfers validated and applied.
    pub snapshot_transfers_completed: u64,
    /// Chunked snapshot transfers aborted or rejected.
    pub snapshot_transfers_failed: u64,
}

/// Security/robustness audit counters for an endpoint.
///
/// Counters are monotonic and saturated; they are exposed to the owner/UI and
/// tests for observability of LAN threat-model events. They never trigger
/// panics or allocations in the hot receive path.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CollabAudit {
    /// Malformed/oversized/transport-invalid packets or invalid requests.
    pub dropped_invalid: u64,
    /// Incoming packets dropped by the per-peer token bucket.
    pub dropped_rate_limited: u64,
    /// Packets from unknown peers or with a mismatched source address.
    pub dropped_unknown_peer: u64,
    /// Hello messages rejected because the session token was wrong/missing.
    pub rejected_token: u64,
    /// Well-formed requests rejected by semantic validation/permissions.
    pub rejected_requests: u64,
    /// New source addresses dropped because the rate-bucket table was full.
    pub rate_bucket_overflows: u64,
}

#[derive(Clone, Copy, Debug)]
struct TokenBucket {
    tokens_milli: u64,
    last_refill_ms: u64,
}

impl TokenBucket {
    fn new(now_ms: u64, burst: u32) -> Self {
        Self {
            tokens_milli: u64::from(burst).saturating_mul(1_000),
            last_refill_ms: now_ms,
        }
    }

    fn refill(&mut self, now_ms: u64, rate_per_sec: u32, burst: u32) {
        if now_ms < self.last_refill_ms {
            self.last_refill_ms = now_ms;
            return;
        }
        let elapsed = now_ms.saturating_sub(self.last_refill_ms);
        let capacity = u64::from(burst).saturating_mul(1_000);
        let added = elapsed.saturating_mul(u64::from(rate_per_sec));
        self.tokens_milli = self.tokens_milli.saturating_add(added).min(capacity);
        self.last_refill_ms = now_ms;
    }

    fn try_consume(&mut self, now_ms: u64, rate_per_sec: u32, burst: u32) -> bool {
        self.refill(now_ms, rate_per_sec, burst);
        if self.tokens_milli >= 1_000 {
            self.tokens_milli -= 1_000;
            true
        } else {
            false
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RateDecision {
    Allowed,
    RateLimited,
    BucketLimit,
}

/// Bounded deterministic per-source token bucket limiter.
struct RateLimiter {
    rate_per_sec: u32,
    burst: u32,
    buckets: BTreeMap<SocketAddr, TokenBucket>,
}

impl RateLimiter {
    fn new(rate_per_sec: u32, burst: u32) -> Self {
        Self {
            rate_per_sec,
            burst,
            buckets: BTreeMap::new(),
        }
    }

    fn allow(&mut self, source: SocketAddr, now_ms: u64) -> RateDecision {
        if let Some(bucket) = self.buckets.get_mut(&source) {
            return if bucket.try_consume(now_ms, self.rate_per_sec, self.burst) {
                RateDecision::Allowed
            } else {
                RateDecision::RateLimited
            };
        }
        if self.buckets.len() >= MAX_RATE_BUCKETS {
            self.buckets.retain(|_, bucket| {
                now_ms.saturating_sub(bucket.last_refill_ms) <= RATE_BUCKET_IDLE_MS
            });
        }
        if self.buckets.len() >= MAX_RATE_BUCKETS {
            return RateDecision::BucketLimit;
        }
        let mut bucket = TokenBucket::new(now_ms, self.burst);
        let allowed = bucket.try_consume(now_ms, self.rate_per_sec, self.burst);
        self.buckets.insert(source, bucket);
        if allowed {
            RateDecision::Allowed
        } else {
            RateDecision::RateLimited
        }
    }

    fn remove(&mut self, source: SocketAddr) {
        self.buckets.remove(&source);
    }
}

/// Host-side event.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HostEvent {
    /// A peer joined and received a welcome snapshot.
    PeerJoined {
        /// Joined peer id.
        peer_id: PeerId,
        /// Peer role.
        role: PeerRole,
        /// Peer display name.
        name: String,
    },
    /// A peer updated presence.
    PresenceUpdated {
        /// Peer id.
        peer_id: PeerId,
        /// New presence.
        presence: PeerPresence,
    },
    /// An edit was committed.
    Committed {
        /// New authoritative revision.
        revision: Revision,
        /// Author peer id.
        author: PeerId,
        /// Operation bytes.
        op: Vec<u8>,
    },
    /// An edit was rejected.
    Rejected {
        /// Peer that sent the edit.
        peer_id: PeerId,
        /// Rejection reason.
        reason: CollabError,
    },
    /// A peer left or disconnected.
    PeerLeft {
        /// Peer id.
        peer_id: PeerId,
        /// Reason.
        reason: String,
    },
    /// A resync snapshot was sent.
    ResyncSent {
        /// Peer id.
        peer_id: PeerId,
        /// Revision included in snapshot.
        revision: Revision,
    },
    /// A lease was granted or refreshed.
    LeaseGranted {
        /// Lease key.
        key: String,
        /// Current holder.
        holder: PeerId,
        /// Granted TTL in milliseconds.
        ttl_ms: u64,
    },
    /// A lease request or foreign release was denied.
    LeaseDenied {
        /// Lease key.
        key: String,
        /// Current active holder blocking the request.
        holder: PeerId,
    },
    /// A lease was released, expired or its holder left.
    LeaseReleased {
        /// Lease key.
        key: String,
        /// Previous holder.
        holder: PeerId,
    },
    /// A live preview was accepted and relayed (or emitted by the host).
    Preview {
        /// Lease key.
        key: String,
        /// Sending peer, or [`PeerId::HOST`] for a local preview.
        from: PeerId,
        /// Sequence number.
        seq: u32,
        /// Opaque preview payload.
        payload: Vec<u8>,
    },
    /// The host replaced the authoritative document via
    /// [`CollabHost::replace_document`].
    DocumentReplaced {
        /// New authoritative revision.
        revision: Revision,
        /// Size of the replacement snapshot in bytes.
        snapshot_len: usize,
    },
    /// A chunked snapshot transfer or NACK was rejected/expired.
    SnapshotRejected {
        /// Peer whose transfer was rejected.
        peer_id: PeerId,
        /// Transfer identifier.
        transfer_id: u32,
        /// Typed rejection reason.
        reason: CollabError,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PeerState {
    id: PeerId,
    role: PeerRole,
    name: String,
    presence: PeerPresence,
    addr: SocketAddr,
    connected: bool,
    last_seen_ms: u64,
    last_sent_ms: u64,
}

impl PeerState {
    fn info(&self) -> PeerInfo {
        PeerInfo {
            id: self.id,
            role: self.role,
            name: self.name.clone(),
            presence: self.presence.clone(),
            connected: self.connected,
        }
    }

    fn wire_info(&self) -> WirePeerInfo {
        WirePeerInfo {
            id: self.id,
            role: self.role,
            name: self.name.clone(),
            presence: self.presence.clone(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Lease {
    holder: PeerId,
    ttl_ms: u64,
    expires_at_ms: u64,
    last_preview_seq: Option<u32>,
    preview_window_start_ms: u64,
    preview_count: u32,
}

impl Lease {
    fn info(&self, key: &str, now_ms: u64) -> LeaseInfo {
        LeaseInfo {
            key: key.to_owned(),
            holder: self.holder,
            expires_at_ms: self.expires_at_ms,
            remaining_ms: self.expires_at_ms.saturating_sub(now_ms),
        }
    }

    fn accept_preview(&mut self, seq: u32, now_ms: u64) -> Result<(), CollabError> {
        if let Some(last) = self.last_preview_seq {
            if seq <= last {
                return Err(CollabError::InvalidPacket(format!(
                    "preview seq {seq} не больше предыдущего {last}"
                )));
            }
        }
        if self.preview_count == 0
            || now_ms < self.preview_window_start_ms
            || now_ms.saturating_sub(self.preview_window_start_ms) >= 1_000
        {
            self.preview_window_start_ms = now_ms;
            self.preview_count = 0;
        }
        if self.preview_count >= MAX_PREVIEWS_PER_SECOND {
            return Err(CollabError::LimitExceeded(format!(
                "частота preview превышает лимит {MAX_PREVIEWS_PER_SECOND} в секунду"
            )));
        }
        self.last_preview_seq = Some(seq);
        self.preview_count = self.preview_count.saturating_add(1);
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct HostTransfer {
    transfer_id: u32,
    revision: Revision,
    data: Vec<u8>,
    chunk_size: u16,
    chunk_count: u16,
    nack_count: u32,
    started_ms: u64,
    last_activity_ms: u64,
}

#[derive(Clone, Debug)]
struct ClientTransfer {
    revision: Revision,
    total_len: usize,
    chunk_size: usize,
    chunk_count: usize,
    purpose: SnapshotPurpose,
    data: Vec<u8>,
    received: Vec<bool>,
    received_count: usize,
    started_ms: u64,
    last_nack_ms: u64,
    end_received: bool,
    nack_attempts: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PendingWelcome {
    peer_id: PeerId,
    role: PeerRole,
    revision: Revision,
    peers: Vec<WirePeerInfo>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SnapshotBeginInfo {
    transfer_id: u32,
    revision: Revision,
    total_len: u32,
    chunk_size: u16,
    chunk_count: u16,
    purpose: SnapshotPurpose,
}

/// Host configuration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CollabHostConfig {
    /// Host display name.
    pub host_name: String,
    /// Host workspace presence.
    pub host_workspace: String,
    /// Maximum peers including the host.
    pub max_peers: usize,
    /// Maximum accepted operation size.
    pub max_op_bytes: usize,
    /// Peer inactivity timeout in milliseconds.
    pub timeout_ms: u64,
    /// Heartbeat interval in milliseconds.
    pub heartbeat_interval_ms: u64,
    /// Optional host-required session token; `None` keeps the legacy
    /// tokenless behavior.
    pub session_token: Option<SessionToken>,
    /// Sustained incoming message rate per peer (messages per second).
    pub max_msgs_per_sec: u32,
    /// Incoming message burst per peer (token bucket capacity).
    pub max_msg_burst: u32,
    /// Maximum simultaneous leases a single guest peer may hold.
    pub max_leases_per_peer: usize,
}

impl Default for CollabHostConfig {
    fn default() -> Self {
        Self {
            host_name: "host".to_owned(),
            host_workspace: String::new(),
            max_peers: MAX_PEERS,
            max_op_bytes: MAX_OP_BYTES,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            heartbeat_interval_ms: DEFAULT_HEARTBEAT_INTERVAL_MS,
            session_token: None,
            max_msgs_per_sec: DEFAULT_MAX_MSGS_PER_SEC,
            max_msg_burst: DEFAULT_MAX_MSG_BURST,
            max_leases_per_peer: DEFAULT_MAX_LEASES_PER_PEER,
        }
    }
}

impl CollabHostConfig {
    /// Configures an explicit host session token (builder style).
    #[must_use]
    pub fn with_session_token(mut self, token: SessionToken) -> Self {
        self.session_token = Some(token);
        self
    }

    /// Configures a session token deterministically derived from `seed`.
    #[must_use]
    pub fn with_generated_session_token(mut self, seed: u64) -> Self {
        self.session_token = Some(SessionToken::from_seed(seed));
        self
    }

    fn validate(&self) -> Result<(), CollabError> {
        validate_text("host_name", &self.host_name, MAX_PEER_NAME_BYTES)?;
        if self.host_name.is_empty() {
            return Err(CollabError::InvalidPacket(
                "host_name не может быть пустым".into(),
            ));
        }
        validate_text("host_workspace", &self.host_workspace, MAX_WORKSPACE_BYTES)?;
        if self.max_peers < 2 || self.max_peers > MAX_PEERS {
            return Err(CollabError::LimitExceeded(format!(
                "max_peers должен быть в диапазоне 2..={MAX_PEERS}"
            )));
        }
        if self.max_op_bytes == 0 || self.max_op_bytes > MAX_OP_BYTES {
            return Err(CollabError::LimitExceeded(format!(
                "max_op_bytes должен быть в диапазоне 1..={MAX_OP_BYTES}"
            )));
        }
        if self.timeout_ms == 0 {
            return Err(CollabError::LimitExceeded(
                "timeout_ms не может быть 0".into(),
            ));
        }
        if self.heartbeat_interval_ms == 0 {
            return Err(CollabError::LimitExceeded(
                "heartbeat_interval_ms не может быть 0".into(),
            ));
        }
        if self.max_msgs_per_sec == 0 || self.max_msgs_per_sec > MAX_RATE_LIMIT_MSGS_PER_SEC {
            return Err(CollabError::LimitExceeded(format!(
                "max_msgs_per_sec должен быть в диапазоне 1..={MAX_RATE_LIMIT_MSGS_PER_SEC}"
            )));
        }
        if self.max_msg_burst == 0 || self.max_msg_burst > MAX_RATE_LIMIT_BURST {
            return Err(CollabError::LimitExceeded(format!(
                "max_msg_burst должен быть в диапазоне 1..={MAX_RATE_LIMIT_BURST}"
            )));
        }
        if self.max_leases_per_peer == 0 || self.max_leases_per_peer > MAX_LEASES {
            return Err(CollabError::LimitExceeded(format!(
                "max_leases_per_peer должен быть в диапазоне 1..={MAX_LEASES}"
            )));
        }
        Ok(())
    }
}

/// Host-authoritative collaboration session.
pub struct CollabHost<T: NetTransport, D: CollabDocument> {
    transport: T,
    document: D,
    revision: Revision,
    config: CollabHostConfig,
    peers: BTreeMap<PeerId, PeerState>,
    next_peer_id: u32,
    host_presence: PeerPresence,
    leases: BTreeMap<String, Lease>,
    transfers: BTreeMap<PeerId, HostTransfer>,
    next_transfer_id: u32,
    pending_events: Vec<HostEvent>,
    stats: CollabStats,
    audit: CollabAudit,
    rate_limiter: RateLimiter,
}

impl<T: NetTransport, D: CollabDocument> CollabHost<T, D> {
    /// Creates a new host session.
    pub fn new(transport: T, document: D, config: CollabHostConfig) -> Result<Self, CollabError> {
        config.validate()?;
        // Validate that the initial snapshot is representable.
        let snapshot = document.snapshot();
        if snapshot.len() > MAX_SNAPSHOT_BYTES {
            return Err(CollabError::LimitExceeded(format!(
                "начальный snapshot {} байт превышает лимит {MAX_SNAPSHOT_BYTES}",
                snapshot.len()
            )));
        }
        let host_presence = PeerPresence {
            workspace: config.host_workspace.clone(),
            selection: Vec::new(),
        };
        host_presence.validate()?;
        let rate_limiter = RateLimiter::new(config.max_msgs_per_sec, config.max_msg_burst);
        Ok(Self {
            transport,
            document,
            revision: Revision::ZERO,
            config,
            peers: BTreeMap::new(),
            next_peer_id: PeerId::HOST.get() + 1,
            host_presence,
            leases: BTreeMap::new(),
            transfers: BTreeMap::new(),
            next_transfer_id: 1,
            pending_events: Vec::new(),
            stats: CollabStats::default(),
            audit: CollabAudit::default(),
            rate_limiter,
        })
    }

    /// Returns the local transport address.
    pub fn local_addr(&self) -> Result<SocketAddr, CollabError> {
        self.transport.local_addr().map_err(CollabError::from)
    }

    /// Returns the current authoritative revision.
    #[must_use]
    pub const fn revision(&self) -> Revision {
        self.revision
    }

    /// Returns the configured host-required session token, if any.
    #[must_use]
    pub fn session_token(&self) -> Option<SessionToken> {
        self.config.session_token
    }

    /// Returns security/audit counters for dropped/rejected traffic.
    #[must_use]
    pub const fn audit(&self) -> CollabAudit {
        self.audit
    }

    /// Returns a full snapshot of the authoritative document.
    #[must_use]
    pub fn snapshot(&self) -> Vec<u8> {
        self.document.snapshot()
    }

    /// Returns a reference to the authoritative document.
    #[must_use]
    pub fn document(&self) -> &D {
        &self.document
    }

    /// Returns session statistics.
    #[must_use]
    pub const fn stats(&self) -> CollabStats {
        self.stats
    }

    /// Returns host peer id.
    #[must_use]
    pub const fn host_peer_id(&self) -> PeerId {
        PeerId::HOST
    }

    /// Returns peer info for all known peers, including host.
    #[must_use]
    pub fn peers(&self) -> Vec<PeerInfo> {
        let mut out = Vec::with_capacity(self.peers.len() + 1);
        out.push(PeerInfo {
            id: PeerId::HOST,
            name: self.config.host_name.clone(),
            role: PeerRole::Host,
            presence: self.host_presence.clone(),
            connected: true,
        });
        for peer in self.peers.values() {
            out.push(peer.info());
        }
        out
    }

    /// Returns the role of a peer.
    pub fn role_of(&self, peer_id: PeerId) -> Result<PeerRole, CollabError> {
        if peer_id.is_host() {
            return Ok(PeerRole::Host);
        }
        self.peers
            .get(&peer_id)
            .map(|peer| peer.role)
            .ok_or(CollabError::UnknownPeer(peer_id))
    }

    /// Updates host presence and broadcasts it.
    pub fn set_presence(&mut self, presence: PeerPresence, now_ms: u64) -> Result<(), CollabError> {
        presence.validate()?;
        self.host_presence = presence.clone();
        let msg = CollabMessage::Presence {
            peer_id: PeerId::HOST,
            presence,
        };
        self.broadcast(&msg, None, now_ms)?;
        self.stats.presence_updates = self.stats.presence_updates.saturating_add(1);
        Ok(())
    }

    /// Returns all active leases at `now_ms`, sorted by key.
    #[must_use]
    pub fn leases(&self, now_ms: u64) -> Vec<LeaseInfo> {
        self.leases
            .iter()
            .filter(|(_, lease)| lease.expires_at_ms > now_ms)
            .map(|(key, lease)| lease.info(key, now_ms))
            .collect()
    }

    /// Returns the current holder of `key` at `now_ms`, if active.
    #[must_use]
    pub fn lease_holder(&self, key: &str, now_ms: u64) -> Option<PeerId> {
        self.leases
            .get(key)
            .filter(|lease| lease.expires_at_ms > now_ms)
            .map(|lease| lease.holder)
    }

    /// Acquires or refreshes a lease for the local host peer.
    pub fn acquire_local_lease(
        &mut self,
        key: &str,
        ttl_ms: u64,
        now_ms: u64,
    ) -> Result<LeaseOutcome, CollabError> {
        validate_lease_key(key)?;
        validate_lease_ttl(ttl_ms)?;
        let expired = self.expire_leases(now_ms);
        self.pending_events.extend(expired);
        if let Some(existing) = self.leases.get(key) {
            if existing.holder != PeerId::HOST {
                let holder = existing.holder;
                self.pending_events.push(HostEvent::LeaseDenied {
                    key: key.to_owned(),
                    holder,
                });
                return Ok(LeaseOutcome::Denied { holder });
            }
        } else if self.leases.len() >= MAX_LEASES {
            return Err(CollabError::LimitExceeded(format!(
                "аренд уже {} при лимите {MAX_LEASES}",
                self.leases.len()
            )));
        }
        let expires_at_ms = now_ms.saturating_add(ttl_ms);
        let info = if let Some(lease) = self.leases.get_mut(key) {
            lease.ttl_ms = ttl_ms;
            lease.expires_at_ms = expires_at_ms;
            lease.info(key, now_ms)
        } else {
            let lease = Lease {
                holder: PeerId::HOST,
                ttl_ms,
                expires_at_ms,
                last_preview_seq: None,
                preview_window_start_ms: now_ms,
                preview_count: 0,
            };
            let info = lease.info(key, now_ms);
            self.leases.insert(key.to_owned(), lease);
            info
        };
        let granted = CollabMessage::LeaseGranted(LeaseGranted {
            key: key.to_owned(),
            holder: PeerId::HOST,
            ttl_ms,
        });
        self.broadcast(&granted, None, now_ms)?;
        self.pending_events.push(HostEvent::LeaseGranted {
            key: key.to_owned(),
            holder: PeerId::HOST,
            ttl_ms,
        });
        Ok(LeaseOutcome::Granted(info))
    }

    /// Releases a host-owned lease, returning `true` when it was removed.
    pub fn release_local_lease(&mut self, key: &str, now_ms: u64) -> Result<bool, CollabError> {
        validate_lease_key(key)?;
        let expired = self.expire_leases(now_ms);
        self.pending_events.extend(expired);
        let is_host_lease = match self.leases.get(key) {
            Some(lease) => lease.holder == PeerId::HOST,
            None => return Ok(false),
        };
        if !is_host_lease {
            return Ok(false);
        }
        if self.leases.remove(key).is_none() {
            return Ok(false);
        }
        let release = CollabMessage::LeaseRelease(LeaseRelease {
            key: key.to_owned(),
        });
        self.broadcast(&release, None, now_ms)?;
        self.pending_events.push(HostEvent::LeaseReleased {
            key: key.to_owned(),
            holder: PeerId::HOST,
        });
        Ok(true)
    }

    /// Sends a non-revisioned preview from the host to all guests.
    pub fn send_local_preview(
        &mut self,
        key: &str,
        seq: u32,
        payload: &[u8],
        now_ms: u64,
    ) -> Result<(), CollabError> {
        validate_lease_key(key)?;
        validate_preview_payload(payload)?;
        let expired = self.expire_leases(now_ms);
        self.pending_events.extend(expired);
        let is_live_host_lease = match self.leases.get(key) {
            Some(lease) => lease.holder == PeerId::HOST && lease.expires_at_ms > now_ms,
            None => false,
        };
        if !is_live_host_lease {
            return Err(CollabError::PermissionDenied {
                peer: PeerId::HOST,
                role: PeerRole::Host,
                action: "preview",
            });
        }
        if let Some(lease) = self.leases.get_mut(key) {
            lease.accept_preview(seq, now_ms)?;
        }
        let preview = CollabMessage::Preview(Preview {
            key: key.to_owned(),
            seq,
            payload: payload.to_vec(),
        });
        self.broadcast(&preview, None, now_ms)?;
        self.pending_events.push(HostEvent::Preview {
            key: key.to_owned(),
            from: PeerId::HOST,
            seq,
            payload: payload.to_vec(),
        });
        Ok(())
    }

    /// Applies a host-local document edit and broadcasts it as a `Commit`.
    ///
    /// The operation is validated with [`PeerRole::Host`] and applied
    /// speculatively to a snapshot clone before touching the authoritative
    /// document. On any error the document, revision and peers are unchanged.
    /// On success the revision is incremented, the `Commit` with
    /// [`PeerId::HOST`] is broadcast to all peers, and a
    /// [`HostEvent::Committed`] event is queued for the next [`Self::poll`].
    pub fn apply_local_edit(&mut self, op: &[u8], now_ms: u64) -> Result<Revision, CollabError> {
        if op.len() > self.config.max_op_bytes {
            return Err(CollabError::LimitExceeded(format!(
                "op: {} байт превышает лимит {}",
                op.len(),
                self.config.max_op_bytes
            )));
        }
        self.document
            .validate_op(op, PeerRole::Host)
            .map_err(CollabError::DocumentRejected)?;
        let snapshot_before = self.document.snapshot();
        let mut candidate = D::from_snapshot(&snapshot_before).map_err(|err| {
            CollabError::InvalidState(format!("snapshot/from_snapshot inconsistent: {err}"))
        })?;
        candidate.apply(op).map_err(CollabError::DocumentRejected)?;
        let candidate_len = candidate.snapshot().len();
        if candidate_len > MAX_SNAPSHOT_BYTES {
            return Err(CollabError::LimitExceeded(format!(
                "snapshot {candidate_len} байт превышает лимит {MAX_SNAPSHOT_BYTES}"
            )));
        }
        let next_revision = self.revision.next()?;
        self.document = candidate;
        self.revision = next_revision;
        let commit = CollabMessage::Commit {
            revision: next_revision,
            author: PeerId::HOST,
            op: op.to_vec(),
        };
        self.broadcast(&commit, None, now_ms)?;
        self.stats.commits_accepted = self.stats.commits_accepted.saturating_add(1);
        self.pending_events.push(HostEvent::Committed {
            revision: next_revision,
            author: PeerId::HOST,
            op: op.to_vec(),
        });
        Ok(next_revision)
    }

    /// Replaces the authoritative document, releasing all leases and
    /// broadcasting the new snapshot to every known peer.
    ///
    /// Validation is complete before any mutation: the replacement snapshot
    /// must be at most [`MAX_SNAPSHOT_BYTES`] and must round-trip through
    /// [`CollabDocument::from_snapshot`]. On success the host revision is
    /// incremented by one, every active lease is released and announced with
    /// `LeaseRelease`, and each peer receives either the inline `Snapshot`
    /// fast path (≤ [`MAX_INLINE_SNAPSHOT_BYTES`]) or a chunked snapshot
    /// transfer. A [`HostEvent::DocumentReplaced`] event is queued for the
    /// next [`Self::poll`]. On validation errors nothing changes.
    pub fn replace_document(&mut self, document: D, now_ms: u64) -> Result<Revision, CollabError> {
        let snapshot = document.snapshot();
        if snapshot.len() > MAX_SNAPSHOT_BYTES {
            return Err(CollabError::LimitExceeded(format!(
                "snapshot {} байт превышает лимит {MAX_SNAPSHOT_BYTES}",
                snapshot.len()
            )));
        }
        D::from_snapshot(&snapshot).map_err(CollabError::DocumentRejected)?;
        let next_revision = self.revision.next()?;
        let snapshot_len = snapshot.len();
        self.document = document;
        self.revision = next_revision;

        let lease_entries: Vec<(String, PeerId)> = self
            .leases
            .iter()
            .map(|(key, lease)| (key.clone(), lease.holder))
            .collect();
        self.leases.clear();
        for (key, holder) in lease_entries {
            let release = CollabMessage::LeaseRelease(LeaseRelease { key: key.clone() });
            let _ = self.broadcast(&release, None, now_ms);
            self.pending_events
                .push(HostEvent::LeaseReleased { key, holder });
        }

        let peer_ids: Vec<PeerId> = self.peers.keys().copied().collect();
        for peer_id in peer_ids {
            if snapshot.len() <= MAX_INLINE_SNAPSHOT_BYTES {
                self.transfers.remove(&peer_id);
                let message = CollabMessage::Snapshot {
                    revision: next_revision,
                    snapshot: snapshot.clone(),
                };
                let _ = self.send_to_peer(peer_id, &message, now_ms);
            } else {
                let _ = self.start_snapshot_transfer(
                    peer_id,
                    next_revision,
                    SnapshotPurpose::Snapshot,
                    snapshot.clone(),
                    now_ms,
                );
            }
        }
        self.pending_events.push(HostEvent::DocumentReplaced {
            revision: next_revision,
            snapshot_len,
        });
        Ok(next_revision)
    }

    fn expire_leases(&mut self, now_ms: u64) -> Vec<HostEvent> {
        let expired: Vec<(String, PeerId)> = self
            .leases
            .iter()
            .filter(|(_, lease)| lease.expires_at_ms <= now_ms)
            .map(|(key, lease)| (key.clone(), lease.holder))
            .collect();
        let mut events = Vec::new();
        for (key, holder) in expired {
            if self.leases.remove(&key).is_none() {
                continue;
            }
            let release = CollabMessage::LeaseRelease(LeaseRelease { key: key.clone() });
            let _ = self.broadcast(&release, None, now_ms);
            events.push(HostEvent::LeaseReleased { key, holder });
        }
        events
    }

    fn remove_leases_of_peer(&mut self, holder: PeerId, now_ms: u64) -> Vec<HostEvent> {
        let keys: Vec<String> = self
            .leases
            .iter()
            .filter(|(_, lease)| lease.holder == holder)
            .map(|(key, _)| key.clone())
            .collect();
        let mut events = Vec::new();
        for key in keys {
            if self.leases.remove(&key).is_none() {
                continue;
            }
            let release = CollabMessage::LeaseRelease(LeaseRelease { key: key.clone() });
            let _ = self.broadcast(&release, None, now_ms);
            events.push(HostEvent::LeaseReleased { key, holder });
        }
        events
    }

    fn send_active_leases_to_peer(
        &mut self,
        peer_id: PeerId,
        now_ms: u64,
    ) -> Result<(), CollabError> {
        let active: Vec<LeaseGranted> = self
            .leases
            .iter()
            .filter(|(_, lease)| lease.expires_at_ms > now_ms)
            .map(|(key, lease)| LeaseGranted {
                key: key.clone(),
                holder: lease.holder,
                ttl_ms: lease.ttl_ms,
            })
            .collect();
        for granted in active {
            self.send_to_peer(peer_id, &CollabMessage::LeaseGranted(granted), now_ms)?;
        }
        Ok(())
    }

    /// Polls transport and processes incoming collaboration messages.
    pub fn poll(&mut self, now_ms: u64) -> Result<Vec<HostEvent>, CollabError> {
        let mut events = std::mem::take(&mut self.pending_events);
        events.extend(self.expire_leases(now_ms));
        let mut buf = vec![0_u8; MAX_COLLAB_PACKET_BYTES];
        for _ in 0..MAX_DATAGRAMS_PER_POLL {
            let recv = self.transport.recv_datagram(&mut buf);
            let (len, source) = match recv {
                Ok(Some((len, source))) => (len, source),
                Ok(None) => break,
                Err(err) => {
                    self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
                    self.audit.dropped_invalid = self.audit.dropped_invalid.saturating_add(1);
                    events.push(HostEvent::Rejected {
                        peer_id: PeerId(0),
                        reason: CollabError::from(err),
                    });
                    continue;
                }
            };
            self.stats.packets_received = self.stats.packets_received.saturating_add(1);
            match self.rate_limiter.allow(source, now_ms) {
                RateDecision::Allowed => {}
                RateDecision::RateLimited => {
                    self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
                    self.audit.dropped_rate_limited =
                        self.audit.dropped_rate_limited.saturating_add(1);
                    continue;
                }
                RateDecision::BucketLimit => {
                    self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
                    self.audit.dropped_rate_limited =
                        self.audit.dropped_rate_limited.saturating_add(1);
                    self.audit.rate_bucket_overflows =
                        self.audit.rate_bucket_overflows.saturating_add(1);
                    continue;
                }
            }
            if len > MAX_COLLAB_PACKET_BYTES {
                self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
                self.audit.dropped_invalid = self.audit.dropped_invalid.saturating_add(1);
                events.push(HostEvent::Rejected {
                    peer_id: PeerId(0),
                    reason: CollabError::LimitExceeded("получен слишком большой пакет".into()),
                });
                continue;
            }
            let message = match decode_message(&buf[..len]) {
                Ok(message) => message,
                Err(err) => {
                    self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
                    self.audit.dropped_invalid = self.audit.dropped_invalid.saturating_add(1);
                    events.push(HostEvent::Rejected {
                        peer_id: PeerId(0),
                        reason: err,
                    });
                    continue;
                }
            };
            self.handle_message(source, message, now_ms, &mut events)?;
        }
        self.collect_timeouts(now_ms, &mut events);
        self.expire_transfers(now_ms, &mut events);
        self.send_heartbeats(now_ms)?;
        Ok(events)
    }

    /// Gracefully closes the session: notifies connected peers.
    pub fn close(&mut self, now_ms: u64) -> Result<(), CollabError> {
        let lease_keys: Vec<String> = self.leases.keys().cloned().collect();
        for key in lease_keys {
            let release = CollabMessage::LeaseRelease(LeaseRelease { key });
            let _ = self.broadcast(&release, None, now_ms);
        }
        self.leases.clear();
        self.transfers.clear();
        let ids: Vec<PeerId> = self.peers.keys().copied().collect();
        for peer_id in ids {
            let _ = self.send_to_peer(
                peer_id,
                &CollabMessage::Leave {
                    peer_id: PeerId::HOST,
                },
                now_ms,
            );
            if let Some(peer) = self.peers.get_mut(&peer_id) {
                peer.connected = false;
            }
        }
        Ok(())
    }

    fn handle_message(
        &mut self,
        source: SocketAddr,
        message: CollabMessage,
        now_ms: u64,
        events: &mut Vec<HostEvent>,
    ) -> Result<(), CollabError> {
        match message {
            CollabMessage::Hello {
                name,
                requested_role,
                token,
            } => self.handle_hello(source, name, requested_role, token, now_ms, events),
            CollabMessage::Presence { peer_id, presence } => {
                self.handle_presence(source, peer_id, presence, now_ms, events)
            }
            CollabMessage::Edit {
                peer_id,
                base_revision,
                op,
            } => self.handle_edit(source, peer_id, base_revision, op, now_ms, events),
            CollabMessage::ResyncRequest { peer_id } => {
                self.handle_resync_request(source, peer_id, now_ms, events)
            }
            CollabMessage::Leave { peer_id } => self.handle_leave(source, peer_id, now_ms, events),
            CollabMessage::Heartbeat { peer_id } => self.handle_heartbeat(source, peer_id, now_ms),
            CollabMessage::LeaseRequest(request) => {
                self.handle_lease_request(source, request, now_ms, events)
            }
            CollabMessage::LeaseRelease(release) => {
                self.handle_lease_release(source, release, now_ms, events)
            }
            CollabMessage::Preview(preview) => self.handle_preview(source, preview, now_ms, events),
            CollabMessage::SnapshotNack {
                transfer_id,
                missing,
            } => self.handle_snapshot_nack(source, transfer_id, missing, now_ms, events),
            CollabMessage::Welcome { .. }
            | CollabMessage::Commit { .. }
            | CollabMessage::Reject { .. }
            | CollabMessage::Snapshot { .. }
            | CollabMessage::SnapshotBegin { .. }
            | CollabMessage::SnapshotChunk { .. }
            | CollabMessage::SnapshotEnd { .. }
            | CollabMessage::LeaseGranted(_)
            | CollabMessage::LeaseDenied(_) => {
                self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
                self.audit.dropped_invalid = self.audit.dropped_invalid.saturating_add(1);
                events.push(HostEvent::Rejected {
                    peer_id: PeerId(0),
                    reason: CollabError::InvalidPacket(
                        "сообщение этого типа недопустимо для хоста".into(),
                    ),
                });
                Ok(())
            }
        }
    }

    fn handle_hello(
        &mut self,
        source: SocketAddr,
        name: String,
        requested_role: PeerRole,
        token: Option<SessionToken>,
        now_ms: u64,
        events: &mut Vec<HostEvent>,
    ) -> Result<(), CollabError> {
        if let Some(expected) = self.config.session_token {
            let token_ok = token.is_some_and(|presented| presented.constant_time_eq(expected));
            if !token_ok {
                self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
                self.audit.rejected_token = self.audit.rejected_token.saturating_add(1);
                let reject = self.make_reject(
                    RejectCode::InvalidToken,
                    "invalid or missing session token",
                    None,
                )?;
                let _ = self.send_to_addr(source, &reject, now_ms);
                events.push(HostEvent::Rejected {
                    peer_id: PeerId(0),
                    reason: CollabError::TokenRejected,
                });
                return Ok(());
            }
        }
        validate_text("name", &name, MAX_PEER_NAME_BYTES)?;
        if name.is_empty() {
            return self.reject_transportless(
                source,
                RejectCode::InvalidRequest,
                "имя peer не может быть пустым",
                now_ms,
                events,
            );
        }
        if matches!(requested_role, PeerRole::Host) {
            return self.reject_transportless(
                source,
                RejectCode::InvalidRequest,
                "роль host недопустима",
                now_ms,
                events,
            );
        }
        if let Some(existing_id) = self.peer_id_by_addr(source) {
            // Reconnect/resync: same address gets a fresh Welcome with current snapshot.
            let (role, existing_name) = match self.peers.get(&existing_id) {
                Some(peer) => (peer.role, peer.name.clone()),
                None => {
                    return Err(CollabError::InvalidState(
                        "peer есть в индексе адреса, но отсутствует в таблице".into(),
                    ));
                }
            };
            if let Some(peer) = self.peers.get_mut(&existing_id) {
                peer.connected = true;
                peer.last_seen_ms = now_ms;
                peer.name.clone_from(&name);
            }
            self.send_welcome_to_peer(existing_id, role, now_ms)?;
            self.send_active_leases_to_peer(existing_id, now_ms)?;
            events.push(HostEvent::ResyncSent {
                peer_id: existing_id,
                revision: self.revision,
            });
            // If the name changed, broadcast presence-like info is not required; keep simple.
            let _ = existing_name;
            return Ok(());
        }

        if self.connected_peer_count().saturating_add(1) >= self.config.max_peers {
            return self.reject_transportless(
                source,
                RejectCode::LimitExceeded,
                "достигнут лимит peer-ов",
                now_ms,
                events,
            );
        }

        let peer_id = self.allocate_peer_id()?;
        let state = PeerState {
            id: peer_id,
            role: requested_role,
            name: name.clone(),
            presence: PeerPresence::default(),
            addr: source,
            connected: true,
            last_seen_ms: now_ms,
            last_sent_ms: now_ms,
        };
        self.peers.insert(peer_id, state);
        self.send_welcome_to_peer(peer_id, requested_role, now_ms)?;
        self.send_active_leases_to_peer(peer_id, now_ms)?;

        // Notify existing peers about the new peer via presence snapshot message.
        let joined_presence = CollabMessage::Presence {
            peer_id,
            presence: PeerPresence::default(),
        };
        self.broadcast(&joined_presence, Some(peer_id), now_ms)?;

        events.push(HostEvent::PeerJoined {
            peer_id,
            role: requested_role,
            name,
        });
        Ok(())
    }
    fn handle_presence(
        &mut self,
        source: SocketAddr,
        peer_id: PeerId,
        presence: PeerPresence,
        now_ms: u64,
        events: &mut Vec<HostEvent>,
    ) -> Result<(), CollabError> {
        let Some(peer) = self.peers.get_mut(&peer_id) else {
            self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
            self.audit.dropped_unknown_peer = self.audit.dropped_unknown_peer.saturating_add(1);
            return self.reject_transportless(
                source,
                RejectCode::UnknownPeer,
                "peer не зарегистрирован",
                now_ms,
                events,
            );
        };
        if peer.addr != source {
            self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
            self.audit.dropped_invalid = self.audit.dropped_invalid.saturating_add(1);
            return self.reject_transportless(
                source,
                RejectCode::InvalidRequest,
                "адрес отправителя не совпадает с peer",
                now_ms,
                events,
            );
        }
        presence.validate()?;
        peer.presence = presence.clone();
        peer.last_seen_ms = now_ms;
        let msg = CollabMessage::Presence {
            peer_id,
            presence: presence.clone(),
        };
        self.broadcast(&msg, Some(peer_id), now_ms)?;
        self.stats.presence_updates = self.stats.presence_updates.saturating_add(1);
        events.push(HostEvent::PresenceUpdated { peer_id, presence });
        Ok(())
    }

    fn handle_edit(
        &mut self,
        source: SocketAddr,
        peer_id: PeerId,
        base_revision: Revision,
        op: Vec<u8>,
        now_ms: u64,
        events: &mut Vec<HostEvent>,
    ) -> Result<(), CollabError> {
        let Some(peer) = self.peers.get(&peer_id) else {
            self.stats.commits_rejected = self.stats.commits_rejected.saturating_add(1);
            self.audit.dropped_unknown_peer = self.audit.dropped_unknown_peer.saturating_add(1);
            let reject = self.make_reject(RejectCode::UnknownPeer, "unknown peer", None)?;
            let _ = self.send_to_addr(source, &reject, now_ms);
            events.push(HostEvent::Rejected {
                peer_id,
                reason: CollabError::UnknownPeer(peer_id),
            });
            return Ok(());
        };
        let (role, addr) = (peer.role, peer.addr);
        if addr != source {
            self.stats.commits_rejected = self.stats.commits_rejected.saturating_add(1);
            self.audit.dropped_invalid = self.audit.dropped_invalid.saturating_add(1);
            let reject =
                self.make_reject(RejectCode::InvalidRequest, "sender address mismatch", None)?;
            let _ = self.send_to_addr(source, &reject, now_ms);
            events.push(HostEvent::Rejected {
                peer_id,
                reason: CollabError::InvalidPacket("sender address mismatch".into()),
            });
            return Ok(());
        }
        if let Some(peer) = self.peers.get_mut(&peer_id) {
            peer.last_seen_ms = now_ms;
        }
        if !role.can_edit() {
            return self.reject_edit_permission(peer_id, role, now_ms, events);
        }
        if op.len() > self.config.max_op_bytes {
            let op_len = op.len();
            let max = self.config.max_op_bytes;
            self.stats.commits_rejected = self.stats.commits_rejected.saturating_add(1);
            let reject =
                self.make_reject(RejectCode::LimitExceeded, "op size exceeds limit", None)?;
            self.send_to_peer(peer_id, &reject, now_ms)?;
            events.push(HostEvent::Rejected {
                peer_id,
                reason: CollabError::LimitExceeded(format!(
                    "op: {op_len} bytes exceeds limit {max}"
                )),
            });
            return Ok(());
        }
        if base_revision != self.revision {
            self.stats.commits_rejected = self.stats.commits_rejected.saturating_add(1);
            self.send_reject_resync(
                peer_id,
                RejectCode::StaleRevision,
                "base_revision does not match current revision",
                Some(self.snapshot()),
                now_ms,
            )?;
            events.push(HostEvent::Rejected {
                peer_id,
                reason: CollabError::StaleRevision {
                    expected: self.revision,
                    got: base_revision,
                },
            });
            return Ok(());
        }
        if let Err(reason) = self.document.validate_op(&op, role) {
            self.stats.commits_rejected = self.stats.commits_rejected.saturating_add(1);
            let is_permission = reason == "host-only";
            let (code, event_reason) = if is_permission {
                (
                    RejectCode::PermissionDenied,
                    CollabError::PermissionDenied {
                        peer: peer_id,
                        role,
                        action: "edit",
                    },
                )
            } else {
                (
                    RejectCode::DocumentRejected,
                    CollabError::DocumentRejected(reason),
                )
            };
            let reject =
                self.make_reject(code, "operation rejected by document validation", None)?;
            let _ = self.send_to_peer(peer_id, &reject, now_ms);
            events.push(HostEvent::Rejected {
                peer_id,
                reason: event_reason,
            });
            return Ok(());
        }
        self.apply_edit(peer_id, op, now_ms, events)
    }

    fn reject_edit_permission(
        &mut self,
        peer_id: PeerId,
        role: PeerRole,
        now_ms: u64,
        events: &mut Vec<HostEvent>,
    ) -> Result<(), CollabError> {
        self.stats.commits_rejected = self.stats.commits_rejected.saturating_add(1);
        let reject = self.make_reject(
            RejectCode::PermissionDenied,
            "viewer role cannot edit",
            None,
        )?;
        self.send_to_peer(peer_id, &reject, now_ms)?;
        events.push(HostEvent::Rejected {
            peer_id,
            reason: CollabError::PermissionDenied {
                peer: peer_id,
                role,
                action: "edit",
            },
        });
        Ok(())
    }

    fn apply_edit(
        &mut self,
        peer_id: PeerId,
        op: Vec<u8>,
        now_ms: u64,
        events: &mut Vec<HostEvent>,
    ) -> Result<(), CollabError> {
        let snapshot_before = self.document.snapshot();
        let mut candidate = match D::from_snapshot(&snapshot_before) {
            Ok(doc) => doc,
            Err(err) => {
                self.stats.commits_rejected = self.stats.commits_rejected.saturating_add(1);
                let _ = self.send_reject_resync(
                    peer_id,
                    RejectCode::InvalidRequest,
                    "failed to build snapshot candidate",
                    Some(snapshot_before),
                    now_ms,
                );
                events.push(HostEvent::Rejected {
                    peer_id,
                    reason: CollabError::InvalidState(format!(
                        "snapshot/from_snapshot inconsistent: {err}"
                    )),
                });
                return Ok(());
            }
        };
        if let Err(err) = candidate.apply(&op) {
            self.stats.commits_rejected = self.stats.commits_rejected.saturating_add(1);
            let _ = self.send_reject_resync(
                peer_id,
                RejectCode::DocumentRejected,
                "document rejected operation",
                Some(snapshot_before),
                now_ms,
            );
            events.push(HostEvent::Rejected {
                peer_id,
                reason: CollabError::DocumentRejected(err),
            });
            return Ok(());
        }
        let candidate_len = candidate.snapshot().len();
        if candidate_len > MAX_SNAPSHOT_BYTES {
            self.stats.commits_rejected = self.stats.commits_rejected.saturating_add(1);
            let _ = self.send_reject_resync(
                peer_id,
                RejectCode::LimitExceeded,
                "resulting snapshot exceeds limit",
                Some(snapshot_before),
                now_ms,
            );
            events.push(HostEvent::Rejected {
                peer_id,
                reason: CollabError::LimitExceeded(format!(
                    "snapshot {candidate_len} байт превышает лимит {MAX_SNAPSHOT_BYTES}"
                )),
            });
            return Ok(());
        }
        let next_revision = self.revision.next()?;
        self.document = candidate;
        self.revision = next_revision;
        let commit = CollabMessage::Commit {
            revision: self.revision,
            author: peer_id,
            op: op.clone(),
        };
        self.broadcast(&commit, None, now_ms)?;
        self.stats.commits_accepted = self.stats.commits_accepted.saturating_add(1);
        events.push(HostEvent::Committed {
            revision: self.revision,
            author: peer_id,
            op,
        });
        Ok(())
    }

    fn handle_resync_request(
        &mut self,
        source: SocketAddr,
        peer_id: PeerId,
        now_ms: u64,
        events: &mut Vec<HostEvent>,
    ) -> Result<(), CollabError> {
        let Some(peer) = self.peers.get(&peer_id) else {
            self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
            self.audit.dropped_unknown_peer = self.audit.dropped_unknown_peer.saturating_add(1);
            return self.reject_transportless(
                source,
                RejectCode::UnknownPeer,
                "peer не зарегистрирован",
                now_ms,
                events,
            );
        };
        if peer.addr != source {
            self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
            self.audit.dropped_invalid = self.audit.dropped_invalid.saturating_add(1);
            return self.reject_transportless(
                source,
                RejectCode::InvalidRequest,
                "адрес отправителя не совпадает с peer",
                now_ms,
                events,
            );
        }
        if let Some(peer) = self.peers.get_mut(&peer_id) {
            peer.last_seen_ms = now_ms;
        }
        let snapshot = self.snapshot();
        if snapshot.len() > MAX_SNAPSHOT_BYTES {
            return Err(CollabError::LimitExceeded(format!(
                "snapshot {} байт превышает лимит {MAX_SNAPSHOT_BYTES}",
                snapshot.len()
            )));
        }
        if snapshot.len() <= MAX_INLINE_SNAPSHOT_BYTES {
            self.transfers.remove(&peer_id);
            let message = CollabMessage::Snapshot {
                revision: self.revision,
                snapshot,
            };
            self.send_to_peer(peer_id, &message, now_ms)?;
        } else {
            self.start_snapshot_transfer(
                peer_id,
                self.revision,
                SnapshotPurpose::Snapshot,
                snapshot,
                now_ms,
            )?;
        }
        self.stats.resyncs_sent = self.stats.resyncs_sent.saturating_add(1);
        events.push(HostEvent::ResyncSent {
            peer_id,
            revision: self.revision,
        });
        Ok(())
    }

    fn handle_snapshot_nack(
        &mut self,
        source: SocketAddr,
        transfer_id: u32,
        missing: Vec<u16>,
        now_ms: u64,
        events: &mut Vec<HostEvent>,
    ) -> Result<(), CollabError> {
        let Some((peer_id, _role)) = self.touch_source_peer(source, now_ms, events)? else {
            return Ok(());
        };
        if let Err(err) = validate_nack_indices(&missing) {
            return self.reject_peer_request(
                peer_id,
                RejectCode::InvalidRequest,
                "invalid snapshot nack",
                err,
                now_ms,
                events,
            );
        }
        let matches_active = self
            .transfers
            .get(&peer_id)
            .is_some_and(|transfer| transfer.transfer_id == transfer_id);
        if !matches_active {
            self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
            self.audit.dropped_invalid = self.audit.dropped_invalid.saturating_add(1);
            events.push(HostEvent::SnapshotRejected {
                peer_id,
                transfer_id,
                reason: CollabError::InvalidPacket(format!(
                    "SnapshotNack для неизвестной передачи {transfer_id}"
                )),
            });
            return Ok(());
        }
        let chunk_count = match self.transfers.get(&peer_id) {
            Some(transfer) => usize::from(transfer.chunk_count),
            None => return Ok(()),
        };
        if let Some(&index) = missing.iter().find(|&&idx| usize::from(idx) >= chunk_count) {
            return self.reject_peer_request(
                peer_id,
                RejectCode::InvalidRequest,
                "snapshot nack index out of range",
                CollabError::InvalidPacket(format!(
                    "SnapshotNack индекс {index} вне диапазона {chunk_count}"
                )),
                now_ms,
                events,
            );
        }
        let limit_reached = match self.transfers.get(&peer_id) {
            Some(transfer) => transfer.nack_count >= MAX_SNAPSHOT_NACK_ATTEMPTS,
            None => return Ok(()),
        };
        if limit_reached {
            self.transfers.remove(&peer_id);
            self.stats.snapshot_transfers_failed =
                self.stats.snapshot_transfers_failed.saturating_add(1);
            events.push(HostEvent::SnapshotRejected {
                peer_id,
                transfer_id,
                reason: CollabError::LimitExceeded(format!(
                    "превышен лимит NACK-повторов {MAX_SNAPSHOT_NACK_ATTEMPTS} для передачи {transfer_id}"
                )),
            });
            return Ok(());
        }
        if let Some(transfer) = self.transfers.get_mut(&peer_id) {
            transfer.nack_count = transfer.nack_count.saturating_add(1);
            transfer.last_activity_ms = now_ms;
        }
        for &index in &missing {
            let chunk_data = match self.transfer_chunk_data(peer_id, transfer_id, index) {
                Ok(data) => data,
                Err(err) => {
                    self.transfers.remove(&peer_id);
                    self.stats.snapshot_transfers_failed =
                        self.stats.snapshot_transfers_failed.saturating_add(1);
                    events.push(HostEvent::SnapshotRejected {
                        peer_id,
                        transfer_id,
                        reason: err,
                    });
                    return Ok(());
                }
            };
            let message = CollabMessage::SnapshotChunk {
                transfer_id,
                index,
                data: chunk_data,
            };
            if let Err(err) = self.send_to_peer(peer_id, &message, now_ms) {
                self.transfers.remove(&peer_id);
                self.stats.snapshot_transfers_failed =
                    self.stats.snapshot_transfers_failed.saturating_add(1);
                events.push(HostEvent::SnapshotRejected {
                    peer_id,
                    transfer_id,
                    reason: err,
                });
                return Ok(());
            }
            self.stats.snapshot_chunks_sent = self.stats.snapshot_chunks_sent.saturating_add(1);
        }
        Ok(())
    }

    fn expire_transfers(&mut self, now_ms: u64, events: &mut Vec<HostEvent>) {
        let expired: Vec<(PeerId, u32, Revision)> = self
            .transfers
            .iter()
            .filter(|(_, transfer)| {
                now_ms.saturating_sub(transfer.started_ms) > SNAPSHOT_TRANSFER_TIMEOUT_MS
            })
            .map(|(peer_id, transfer)| (*peer_id, transfer.transfer_id, transfer.revision))
            .collect();
        for (peer_id, transfer_id, _revision) in expired {
            if self.transfers.remove(&peer_id).is_none() {
                continue;
            }
            self.stats.snapshot_transfers_failed =
                self.stats.snapshot_transfers_failed.saturating_add(1);
            events.push(HostEvent::SnapshotRejected {
                peer_id,
                transfer_id,
                reason: CollabError::Timeout(peer_id),
            });
        }
    }

    fn resolve_source_peer(&self, source: SocketAddr) -> Option<PeerId> {
        self.peers
            .iter()
            .find(|(_, peer)| peer.connected && peer.addr == source)
            .map(|(id, _)| *id)
    }

    fn touch_source_peer(
        &mut self,
        source: SocketAddr,
        now_ms: u64,
        events: &mut Vec<HostEvent>,
    ) -> Result<Option<(PeerId, PeerRole)>, CollabError> {
        let Some(peer_id) = self.resolve_source_peer(source) else {
            self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
            self.audit.dropped_unknown_peer = self.audit.dropped_unknown_peer.saturating_add(1);
            self.reject_transportless(
                source,
                RejectCode::UnknownPeer,
                "peer не зарегистрирован",
                now_ms,
                events,
            )?;
            return Ok(None);
        };
        let Some(role) = self.peers.get(&peer_id).map(|peer| peer.role) else {
            return Ok(None);
        };
        if let Some(peer) = self.peers.get_mut(&peer_id) {
            peer.last_seen_ms = now_ms;
        }
        Ok(Some((peer_id, role)))
    }

    fn handle_lease_request(
        &mut self,
        source: SocketAddr,
        request: LeaseRequest,
        now_ms: u64,
        events: &mut Vec<HostEvent>,
    ) -> Result<(), CollabError> {
        let Some((peer_id, role)) = self.touch_source_peer(source, now_ms, events)? else {
            return Ok(());
        };
        if let Err(err) = validate_lease_key(&request.key) {
            return self.reject_peer_request(
                peer_id,
                RejectCode::InvalidRequest,
                "invalid lease key",
                err,
                now_ms,
                events,
            );
        }
        if let Err(err) = validate_lease_ttl(request.ttl_ms) {
            return self.reject_peer_request(
                peer_id,
                RejectCode::LimitExceeded,
                "invalid lease ttl",
                err,
                now_ms,
                events,
            );
        }
        if !role.can_edit() {
            return self.reject_peer_request(
                peer_id,
                RejectCode::PermissionDenied,
                "role cannot hold leases",
                CollabError::PermissionDenied {
                    peer: peer_id,
                    role,
                    action: "lease",
                },
                now_ms,
                events,
            );
        }
        if let Some(existing) = self.leases.get(&request.key) {
            if existing.holder != peer_id {
                let holder = existing.holder;
                let denied = CollabMessage::LeaseDenied(LeaseDenied {
                    key: request.key.clone(),
                    holder,
                });
                self.send_to_peer(peer_id, &denied, now_ms)?;
                events.push(HostEvent::LeaseDenied {
                    key: request.key,
                    holder,
                });
                return Ok(());
            }
        } else {
            if self.leases.len() >= MAX_LEASES {
                return self.reject_peer_request(
                    peer_id,
                    RejectCode::LimitExceeded,
                    "lease limit exceeded",
                    CollabError::LimitExceeded(format!(
                        "аренд уже {} при лимите {MAX_LEASES}",
                        self.leases.len()
                    )),
                    now_ms,
                    events,
                );
            }
            let peer_leases = self
                .leases
                .values()
                .filter(|lease| lease.holder == peer_id)
                .count();
            if peer_leases >= self.config.max_leases_per_peer {
                return self.reject_peer_request(
                    peer_id,
                    RejectCode::LimitExceeded,
                    "per-peer lease limit exceeded",
                    CollabError::LimitExceeded(format!(
                        "peer {peer_id} уже держит {peer_leases} аренд при лимите {}",
                        self.config.max_leases_per_peer
                    )),
                    now_ms,
                    events,
                );
            }
        }
        self.install_guest_lease(peer_id, &request, now_ms, events)?;
        Ok(())
    }

    fn install_guest_lease(
        &mut self,
        peer_id: PeerId,
        request: &LeaseRequest,
        now_ms: u64,
        events: &mut Vec<HostEvent>,
    ) -> Result<(), CollabError> {
        let expires_at_ms = now_ms.saturating_add(request.ttl_ms);
        match self.leases.get_mut(&request.key) {
            Some(lease) => {
                lease.ttl_ms = request.ttl_ms;
                lease.expires_at_ms = expires_at_ms;
            }
            None => {
                self.leases.insert(
                    request.key.clone(),
                    Lease {
                        holder: peer_id,
                        ttl_ms: request.ttl_ms,
                        expires_at_ms,
                        last_preview_seq: None,
                        preview_window_start_ms: now_ms,
                        preview_count: 0,
                    },
                );
            }
        }
        let granted = CollabMessage::LeaseGranted(LeaseGranted {
            key: request.key.clone(),
            holder: peer_id,
            ttl_ms: request.ttl_ms,
        });
        self.broadcast(&granted, None, now_ms)?;
        events.push(HostEvent::LeaseGranted {
            key: request.key.clone(),
            holder: peer_id,
            ttl_ms: request.ttl_ms,
        });
        Ok(())
    }

    fn handle_lease_release(
        &mut self,
        source: SocketAddr,
        release: LeaseRelease,
        now_ms: u64,
        events: &mut Vec<HostEvent>,
    ) -> Result<(), CollabError> {
        let Some((peer_id, _role)) = self.touch_source_peer(source, now_ms, events)? else {
            return Ok(());
        };
        if let Err(err) = validate_lease_key(&release.key) {
            return self.reject_peer_request(
                peer_id,
                RejectCode::InvalidRequest,
                "invalid lease key",
                err,
                now_ms,
                events,
            );
        }
        let holder = match self.leases.get(&release.key) {
            Some(lease) if lease.expires_at_ms > now_ms => lease.holder,
            _ => return Ok(()),
        };
        if holder != peer_id {
            let denied = CollabMessage::LeaseDenied(LeaseDenied {
                key: release.key.clone(),
                holder,
            });
            self.send_to_peer(peer_id, &denied, now_ms)?;
            events.push(HostEvent::LeaseDenied {
                key: release.key,
                holder,
            });
            return Ok(());
        }
        if self.leases.remove(&release.key).is_none() {
            return Ok(());
        }
        let msg = CollabMessage::LeaseRelease(LeaseRelease {
            key: release.key.clone(),
        });
        self.broadcast(&msg, None, now_ms)?;
        events.push(HostEvent::LeaseReleased {
            key: release.key,
            holder,
        });
        Ok(())
    }

    fn handle_preview(
        &mut self,
        source: SocketAddr,
        preview: Preview,
        now_ms: u64,
        events: &mut Vec<HostEvent>,
    ) -> Result<(), CollabError> {
        let Some((peer_id, role)) = self.touch_source_peer(source, now_ms, events)? else {
            return Ok(());
        };
        if let Err(err) = validate_lease_key(&preview.key) {
            return self.reject_peer_request(
                peer_id,
                RejectCode::InvalidRequest,
                "invalid preview key",
                err,
                now_ms,
                events,
            );
        }
        if let Err(err) = validate_preview_payload(&preview.payload) {
            return self.reject_peer_request(
                peer_id,
                RejectCode::LimitExceeded,
                "preview payload too large",
                err,
                now_ms,
                events,
            );
        }
        let is_live_owner = self
            .leases
            .get(&preview.key)
            .is_some_and(|lease| lease.holder == peer_id && lease.expires_at_ms > now_ms);
        if !is_live_owner {
            return self.reject_peer_request(
                peer_id,
                RejectCode::PermissionDenied,
                "preview requires an active lease",
                CollabError::PermissionDenied {
                    peer: peer_id,
                    role,
                    action: "preview",
                },
                now_ms,
                events,
            );
        }
        let accept = match self.leases.get_mut(&preview.key) {
            Some(lease) => lease.accept_preview(preview.seq, now_ms),
            None => Ok(()),
        };
        if let Err(err) = accept {
            let code = if matches!(err, CollabError::LimitExceeded(_)) {
                RejectCode::LimitExceeded
            } else {
                RejectCode::InvalidRequest
            };
            return self.reject_peer_request(
                peer_id,
                code,
                "preview rejected",
                err,
                now_ms,
                events,
            );
        }
        let message = CollabMessage::Preview(preview.clone());
        self.broadcast(&message, Some(peer_id), now_ms)?;
        events.push(HostEvent::Preview {
            key: preview.key,
            from: peer_id,
            seq: preview.seq,
            payload: preview.payload,
        });
        Ok(())
    }

    /// Handles an explicit `Leave` from a peer.
    ///
    /// The peer is removed from the peer table and active transfers
    /// immediately. Remaining peers are notified with `Leave`; all leases held
    /// by the leaving peer are removed, announced with a `LeaseRelease`
    /// broadcast and reported through [`HostEvent::LeaseReleased`], followed by
    /// [`HostEvent::PeerLeft`] with reason `"leave"`.
    fn handle_leave(
        &mut self,
        source: SocketAddr,
        peer_id: PeerId,
        now_ms: u64,
        events: &mut Vec<HostEvent>,
    ) -> Result<(), CollabError> {
        let Some(peer) = self.peers.get(&peer_id) else {
            self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
            self.audit.dropped_unknown_peer = self.audit.dropped_unknown_peer.saturating_add(1);
            return Ok(());
        };
        if peer.addr != source {
            self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
            self.audit.dropped_invalid = self.audit.dropped_invalid.saturating_add(1);
            return Ok(());
        }
        let peer_addr = peer.addr;
        self.peers.remove(&peer_id);
        self.transfers.remove(&peer_id);
        self.rate_limiter.remove(peer_addr);
        let msg = CollabMessage::Leave { peer_id };
        // Best-effort notify remaining peers; ignore send errors on close/leave fanout.
        let ids: Vec<PeerId> = self.peers.keys().copied().collect();
        for id in ids {
            let _ = self.send_to_peer(id, &msg, now_ms);
        }
        let lease_events = self.remove_leases_of_peer(peer_id, now_ms);
        events.extend(lease_events);
        events.push(HostEvent::PeerLeft {
            peer_id,
            reason: "leave".into(),
        });
        Ok(())
    }

    fn handle_heartbeat(
        &mut self,
        source: SocketAddr,
        peer_id: PeerId,
        now_ms: u64,
    ) -> Result<(), CollabError> {
        if let Some(peer) = self.peers.get_mut(&peer_id) {
            if peer.addr == source {
                peer.last_seen_ms = now_ms;
                peer.connected = true;
            } else {
                self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
                self.audit.dropped_invalid = self.audit.dropped_invalid.saturating_add(1);
            }
        } else {
            self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
            self.audit.dropped_unknown_peer = self.audit.dropped_unknown_peer.saturating_add(1);
        }
        Ok(())
    }

    fn collect_timeouts(&mut self, now_ms: u64, events: &mut Vec<HostEvent>) {
        let timeout_ms = self.config.timeout_ms;
        let mut timed_out: Vec<PeerId> = Vec::new();
        for (id, peer) in &self.peers {
            if peer.connected && now_ms.saturating_sub(peer.last_seen_ms) > timeout_ms {
                timed_out.push(*id);
            }
        }
        for peer_id in timed_out {
            if let Some(removed) = self.peers.remove(&peer_id) {
                self.rate_limiter.remove(removed.addr);
            }
            self.transfers.remove(&peer_id);
            self.stats.peers_timed_out = self.stats.peers_timed_out.saturating_add(1);
            let leave = CollabMessage::Leave { peer_id };
            let ids: Vec<PeerId> = self.peers.keys().copied().collect();
            for id in ids {
                let _ = self.send_to_peer(id, &leave, now_ms);
            }
            let lease_events = self.remove_leases_of_peer(peer_id, now_ms);
            events.extend(lease_events);
            events.push(HostEvent::PeerLeft {
                peer_id,
                reason: "timeout".into(),
            });
        }
    }

    fn send_heartbeats(&mut self, now_ms: u64) -> Result<(), CollabError> {
        let interval = self.config.heartbeat_interval_ms;
        let ids: Vec<PeerId> = self.peers.keys().copied().collect();
        for peer_id in ids {
            let should_send = match self.peers.get(&peer_id) {
                Some(peer) => {
                    peer.connected && now_ms.saturating_sub(peer.last_sent_ms) >= interval
                }
                None => false,
            };
            if should_send {
                let msg = CollabMessage::Heartbeat {
                    peer_id: PeerId::HOST,
                };
                self.send_to_peer(peer_id, &msg, now_ms)?;
            }
        }
        Ok(())
    }

    fn connected_peer_count(&self) -> usize {
        self.peers.values().filter(|peer| peer.connected).count()
    }

    fn allocate_peer_id(&mut self) -> Result<PeerId, CollabError> {
        for _ in 0..=u32::MAX {
            let candidate = self.next_peer_id;
            self.next_peer_id = self.next_peer_id.wrapping_add(1);
            if candidate == 0 || candidate == PeerId::HOST.get() {
                continue;
            }
            let id = PeerId(candidate);
            if !self.peers.contains_key(&id) {
                return Ok(id);
            }
        }
        Err(CollabError::LimitExceeded(
            "не удалось выделить peer id".into(),
        ))
    }

    fn peer_id_by_addr(&self, addr: SocketAddr) -> Option<PeerId> {
        self.peers
            .iter()
            .find(|(_, peer)| peer.addr == addr)
            .map(|(id, _)| *id)
    }

    fn make_welcome_peers(&self) -> Vec<WirePeerInfo> {
        let mut peers: Vec<WirePeerInfo> = Vec::with_capacity(self.peers.len() + 1);
        peers.push(WirePeerInfo {
            id: PeerId::HOST,
            role: PeerRole::Host,
            name: self.config.host_name.clone(),
            presence: self.host_presence.clone(),
        });
        for peer in self.peers.values() {
            peers.push(peer.wire_info());
        }
        peers
    }

    fn allocate_transfer_id(&mut self) -> u32 {
        let id = if self.next_transfer_id == 0 {
            1
        } else {
            self.next_transfer_id
        };
        self.next_transfer_id = id.wrapping_add(1);
        if self.next_transfer_id == 0 {
            self.next_transfer_id = 1;
        }
        id
    }

    fn send_welcome_to_peer(
        &mut self,
        peer_id: PeerId,
        role: PeerRole,
        now_ms: u64,
    ) -> Result<(), CollabError> {
        let snapshot = self.snapshot();
        if snapshot.len() > MAX_SNAPSHOT_BYTES {
            return Err(CollabError::LimitExceeded(format!(
                "snapshot {} байт превышает лимит {MAX_SNAPSHOT_BYTES}",
                snapshot.len()
            )));
        }
        let peers = self.make_welcome_peers();
        if snapshot.len() <= MAX_INLINE_SNAPSHOT_BYTES {
            self.transfers.remove(&peer_id);
            let welcome = CollabMessage::Welcome {
                peer_id,
                role,
                revision: self.revision,
                snapshot: Some(snapshot),
                peers,
            };
            self.send_to_peer(peer_id, &welcome, now_ms)
        } else {
            let welcome = CollabMessage::Welcome {
                peer_id,
                role,
                revision: self.revision,
                snapshot: None,
                peers,
            };
            self.send_to_peer(peer_id, &welcome, now_ms)?;
            self.start_snapshot_transfer(
                peer_id,
                self.revision,
                SnapshotPurpose::Welcome,
                snapshot,
                now_ms,
            )?;
            Ok(())
        }
    }

    fn start_snapshot_transfer(
        &mut self,
        peer_id: PeerId,
        revision: Revision,
        purpose: SnapshotPurpose,
        snapshot: Vec<u8>,
        now_ms: u64,
    ) -> Result<u32, CollabError> {
        let total_len = snapshot.len();
        if total_len == 0 || total_len > MAX_SNAPSHOT_BYTES {
            return Err(CollabError::LimitExceeded(format!(
                "snapshot transfer: размер {total_len} байт вне диапазона 1..={MAX_SNAPSHOT_BYTES}"
            )));
        }
        let chunk_size = DEFAULT_SNAPSHOT_CHUNK_SIZE;
        let chunk = usize::from(chunk_size);
        let numerator = total_len.checked_add(chunk - 1).ok_or_else(|| {
            CollabError::LimitExceeded("snapshot transfer: переполнение chunk_count".into())
        })?;
        let chunk_count_usize = numerator / chunk;
        let chunk_count = u16::try_from(chunk_count_usize).map_err(|_| {
            CollabError::LimitExceeded(format!(
                "snapshot transfer: chunk_count {chunk_count_usize} не помещается в u16"
            ))
        })?;
        let total_len_u32 = u32::try_from(total_len).map_err(|_| {
            CollabError::LimitExceeded("snapshot transfer: total_len не помещается в u32".into())
        })?;
        validate_transfer_params(total_len_u32, chunk_size, chunk_count)?;
        let transfer_id = self.allocate_transfer_id();
        self.transfers.insert(
            peer_id,
            HostTransfer {
                transfer_id,
                revision,
                data: snapshot,
                chunk_size,
                chunk_count,
                nack_count: 0,
                started_ms: now_ms,
                last_activity_ms: now_ms,
            },
        );
        self.stats.snapshot_transfers_started =
            self.stats.snapshot_transfers_started.saturating_add(1);
        let begin = CollabMessage::SnapshotBegin {
            transfer_id,
            revision,
            total_len: total_len_u32,
            chunk_size,
            chunk_count,
            purpose,
        };
        if let Err(err) = self.send_to_peer(peer_id, &begin, now_ms) {
            self.transfers.remove(&peer_id);
            return Err(err);
        }
        for index in 0..chunk_count {
            let chunk_data = match self.transfer_chunk_data(peer_id, transfer_id, index) {
                Ok(data) => data,
                Err(err) => {
                    self.transfers.remove(&peer_id);
                    return Err(err);
                }
            };
            let message = CollabMessage::SnapshotChunk {
                transfer_id,
                index,
                data: chunk_data,
            };
            if let Err(err) = self.send_to_peer(peer_id, &message, now_ms) {
                self.transfers.remove(&peer_id);
                return Err(err);
            }
            self.stats.snapshot_chunks_sent = self.stats.snapshot_chunks_sent.saturating_add(1);
        }
        let end = CollabMessage::SnapshotEnd { transfer_id };
        if let Err(err) = self.send_to_peer(peer_id, &end, now_ms) {
            self.transfers.remove(&peer_id);
            return Err(err);
        }
        Ok(transfer_id)
    }

    fn transfer_chunk_data(
        &self,
        peer_id: PeerId,
        transfer_id: u32,
        index: u16,
    ) -> Result<Vec<u8>, CollabError> {
        let Some(transfer) = self.transfers.get(&peer_id) else {
            return Err(CollabError::InvalidState(format!(
                "transfer {transfer_id} отсутствует у peer {peer_id}"
            )));
        };
        if transfer.transfer_id != transfer_id {
            return Err(CollabError::InvalidState(format!(
                "transfer_id {transfer_id} не совпадает с активным {}",
                transfer.transfer_id
            )));
        }
        let idx = usize::from(index);
        if idx >= usize::from(transfer.chunk_count) {
            return Err(CollabError::InvalidPacket(format!(
                "индекс чанка {index} вне диапазона {}",
                transfer.chunk_count
            )));
        }
        let chunk = usize::from(transfer.chunk_size);
        let start = idx.checked_mul(chunk).ok_or_else(|| {
            CollabError::InvalidState("переполнение смещения чанка snapshot".into())
        })?;
        let expected = chunk_expected_len(transfer.data.len(), chunk, idx)
            .ok_or_else(|| CollabError::InvalidState("чанк вне данных snapshot".into()))?;
        let end = start
            .checked_add(expected)
            .ok_or_else(|| CollabError::InvalidState("переполнение конца чанка snapshot".into()))?;
        transfer
            .data
            .get(start..end)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| CollabError::InvalidState("диапазон чанка вне snapshot".into()))
    }

    fn send_reject_resync(
        &mut self,
        peer_id: PeerId,
        code: RejectCode,
        message: &str,
        snapshot: Option<Vec<u8>>,
        now_ms: u64,
    ) -> Result<(), CollabError> {
        let (inline, transfer_data) = match snapshot {
            Some(bytes) if bytes.len() <= MAX_INLINE_SNAPSHOT_BYTES => (Some(bytes), None),
            other => (None, other),
        };
        if inline.is_some() {
            self.transfers.remove(&peer_id);
        }
        let reject = self.make_reject(code, message, inline)?;
        self.send_to_peer(peer_id, &reject, now_ms)?;
        if let Some(bytes) = transfer_data {
            if bytes.len() > MAX_SNAPSHOT_BYTES {
                return Err(CollabError::LimitExceeded(format!(
                    "snapshot {} байт превышает лимит {MAX_SNAPSHOT_BYTES}",
                    bytes.len()
                )));
            }
            self.start_snapshot_transfer(
                peer_id,
                self.revision,
                SnapshotPurpose::Snapshot,
                bytes,
                now_ms,
            )?;
        }
        Ok(())
    }

    fn make_reject(
        &self,
        code: RejectCode,
        message: &str,
        snapshot: Option<Vec<u8>>,
    ) -> Result<CollabMessage, CollabError> {
        if let Some(bytes) = &snapshot {
            validate_inline_snapshot(bytes, "snapshot")?;
        }
        Ok(CollabMessage::Reject {
            code,
            message: message.to_owned(),
            current_revision: self.revision,
            snapshot,
        })
    }

    fn reject_transportless(
        &mut self,
        source: SocketAddr,
        code: RejectCode,
        message: &str,
        now_ms: u64,
        events: &mut Vec<HostEvent>,
    ) -> Result<(), CollabError> {
        self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
        let reject = self.make_reject(code, message, None)?;
        let _ = self.send_to_addr(source, &reject, now_ms);
        events.push(HostEvent::Rejected {
            peer_id: PeerId(0),
            reason: CollabError::InvalidPacket(message.into()),
        });
        Ok(())
    }

    fn reject_peer_request(
        &mut self,
        peer_id: PeerId,
        code: RejectCode,
        message: &str,
        reason: CollabError,
        now_ms: u64,
        events: &mut Vec<HostEvent>,
    ) -> Result<(), CollabError> {
        self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
        self.audit.rejected_requests = self.audit.rejected_requests.saturating_add(1);
        let reject = self.make_reject(code, message, None)?;
        if let Some(addr) = self.peers.get(&peer_id).map(|peer| peer.addr) {
            let _ = self.send_to_addr(addr, &reject, now_ms);
        }
        events.push(HostEvent::Rejected { peer_id, reason });
        Ok(())
    }

    fn send_to_addr(
        &mut self,
        addr: SocketAddr,
        message: &CollabMessage,
        _now_ms: u64,
    ) -> Result<(), CollabError> {
        let packet = encode_message(message)?;
        self.transport
            .send_datagram(addr, &packet)
            .map_err(CollabError::from)?;
        self.stats.packets_sent = self.stats.packets_sent.saturating_add(1);
        Ok(())
    }

    fn send_to_peer(
        &mut self,
        peer_id: PeerId,
        message: &CollabMessage,
        now_ms: u64,
    ) -> Result<(), CollabError> {
        let addr = self
            .peers
            .get(&peer_id)
            .map(|peer| peer.addr)
            .ok_or(CollabError::UnknownPeer(peer_id))?;
        self.send_to_addr(addr, message, now_ms)?;
        if let Some(peer) = self.peers.get_mut(&peer_id) {
            peer.last_sent_ms = now_ms;
        }
        Ok(())
    }

    fn broadcast(
        &mut self,
        message: &CollabMessage,
        except: Option<PeerId>,
        now_ms: u64,
    ) -> Result<(), CollabError> {
        let ids: Vec<PeerId> = self
            .peers
            .keys()
            .copied()
            .filter(|id| Some(*id) != except)
            .collect();
        for id in ids {
            self.send_to_peer(id, message, now_ms)?;
        }
        Ok(())
    }
}

/// Client-side event.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ClientEvent {
    /// Connected and received authoritative snapshot.
    Connected {
        /// Assigned peer id.
        peer_id: PeerId,
        /// Assigned role.
        role: PeerRole,
        /// Current revision.
        revision: Revision,
    },
    /// A peer joined (derived from welcome peer list).
    PeerJoined {
        /// Peer id.
        peer_id: PeerId,
        /// Peer role.
        role: PeerRole,
        /// Peer name.
        name: String,
    },
    /// A peer left.
    PeerLeft {
        /// Peer id.
        peer_id: PeerId,
        /// Reason.
        reason: String,
    },
    /// Presence updated.
    Presence {
        /// Peer id.
        peer_id: PeerId,
        /// Presence.
        presence: PeerPresence,
    },
    /// Commit applied locally.
    Committed {
        /// New revision.
        revision: Revision,
        /// Author.
        author: PeerId,
        /// Operation bytes.
        op: Vec<u8>,
    },
    /// Edit rejected by host.
    Rejected {
        /// Rejection code.
        code: RejectCode,
        /// Human-readable reason.
        message: String,
        /// Current authoritative revision.
        current_revision: Revision,
        /// Whether snapshot was included.
        has_snapshot: bool,
    },
    /// Snapshot/resync applied.
    Resynced {
        /// Revision after resync.
        revision: Revision,
    },
    /// Disconnected from host.
    Disconnected {
        /// Reason.
        reason: String,
    },
    /// A lease was granted or refreshed by the host.
    LeaseGranted {
        /// Lease key.
        key: String,
        /// Current holder.
        holder: PeerId,
        /// Granted TTL in milliseconds.
        ttl_ms: u64,
    },
    /// A lease request or foreign release was denied.
    LeaseDenied {
        /// Lease key.
        key: String,
        /// Current active holder.
        holder: PeerId,
    },
    /// A lease was released or expired.
    LeaseReleased {
        /// Lease key.
        key: String,
    },
    /// A live preview from the current lease holder.
    Preview {
        /// Lease key.
        key: String,
        /// Sending peer, derived from the active lease (or host).
        from: PeerId,
        /// Sequence number.
        seq: u32,
        /// Opaque preview payload.
        payload: Vec<u8>,
    },
    /// A chunked snapshot transfer was rejected, expired or invalid.
    SnapshotRejected {
        /// Transfer identifier.
        transfer_id: u32,
        /// Revision carried by the transfer.
        revision: Revision,
        /// Typed rejection reason.
        reason: CollabError,
    },
}

/// Client configuration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CollabClientConfig {
    /// Display name.
    pub name: String,
    /// Requested role (Editor or Viewer).
    pub requested_role: PeerRole,
    /// Inactivity timeout for host heartbeats.
    pub timeout_ms: u64,
    /// Heartbeat interval.
    pub heartbeat_interval_ms: u64,
}

impl Default for CollabClientConfig {
    fn default() -> Self {
        Self {
            name: "client".to_owned(),
            requested_role: PeerRole::Editor,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            heartbeat_interval_ms: DEFAULT_HEARTBEAT_INTERVAL_MS,
        }
    }
}

impl CollabClientConfig {
    fn validate(&self) -> Result<(), CollabError> {
        validate_text("name", &self.name, MAX_PEER_NAME_BYTES)?;
        if self.name.is_empty() {
            return Err(CollabError::InvalidPacket(
                "name не может быть пустым".into(),
            ));
        }
        if matches!(self.requested_role, PeerRole::Host) {
            return Err(CollabError::InvalidPacket(
                "клиент не может запрашивать роль host".into(),
            ));
        }
        if self.timeout_ms == 0 || self.heartbeat_interval_ms == 0 {
            return Err(CollabError::LimitExceeded(
                "таймауты/heartbeat не могут быть 0".into(),
            ));
        }
        Ok(())
    }
}

/// Collaboration client.
pub struct CollabClient<T: NetTransport, D: CollabDocument> {
    transport: T,
    host_addr: SocketAddr,
    config: CollabClientConfig,
    document: Option<D>,
    peer_id: Option<PeerId>,
    role: Option<PeerRole>,
    revision: Revision,
    peers: BTreeMap<PeerId, PeerInfo>,
    leases: BTreeMap<String, LeaseInfo>,
    transfers: BTreeMap<u32, ClientTransfer>,
    pending_welcome: Option<PendingWelcome>,
    connected: bool,
    left: bool,
    last_host_seen_ms: u64,
    last_sent_ms: u64,
    stats: CollabStats,
    audit: CollabAudit,
    rate_limiter: RateLimiter,
    session_token: Option<SessionToken>,
    token_rejected: bool,
}

impl<T: NetTransport, D: CollabDocument> CollabClient<T, D> {
    /// Creates a client and sends initial Hello without a session token.
    ///
    /// This keeps backward compatibility with tokenless hosts. To join a host
    /// that requires a token use [`Self::connect_with_token`].
    pub fn connect(
        transport: T,
        host_addr: SocketAddr,
        config: CollabClientConfig,
        now_ms: u64,
    ) -> Result<Self, CollabError> {
        Self::connect_internal(transport, host_addr, config, None, now_ms)
    }

    /// Creates a client and sends initial Hello presenting `token`.
    ///
    /// The token is retained for subsequent [`Self::reconnect`] calls.
    pub fn connect_with_token(
        transport: T,
        host_addr: SocketAddr,
        config: CollabClientConfig,
        token: SessionToken,
        now_ms: u64,
    ) -> Result<Self, CollabError> {
        Self::connect_internal(transport, host_addr, config, Some(token), now_ms)
    }

    fn connect_internal(
        mut transport: T,
        host_addr: SocketAddr,
        config: CollabClientConfig,
        session_token: Option<SessionToken>,
        now_ms: u64,
    ) -> Result<Self, CollabError> {
        config.validate()?;
        let hello = CollabMessage::Hello {
            name: config.name.clone(),
            requested_role: config.requested_role,
            token: session_token,
        };
        let packet = encode_message(&hello)?;
        transport
            .send_datagram(host_addr, &packet)
            .map_err(CollabError::from)?;
        let stats = CollabStats {
            packets_sent: 1,
            ..CollabStats::default()
        };
        Ok(Self {
            transport,
            host_addr,
            config,
            document: None,
            peer_id: None,
            role: None,
            revision: Revision::ZERO,
            peers: BTreeMap::new(),
            leases: BTreeMap::new(),
            transfers: BTreeMap::new(),
            pending_welcome: None,
            connected: false,
            left: false,
            last_host_seen_ms: now_ms,
            last_sent_ms: now_ms,
            stats,
            audit: CollabAudit::default(),
            rate_limiter: RateLimiter::new(DEFAULT_MAX_MSGS_PER_SEC, DEFAULT_MAX_MSG_BURST),
            session_token,
            token_rejected: false,
        })
    }

    /// Returns local transport address.
    pub fn local_addr(&self) -> Result<SocketAddr, CollabError> {
        self.transport.local_addr().map_err(CollabError::from)
    }

    /// Returns assigned peer id, if connected.
    #[must_use]
    pub const fn peer_id(&self) -> Option<PeerId> {
        self.peer_id
    }

    /// Returns assigned role, if connected.
    #[must_use]
    pub const fn role(&self) -> Option<PeerRole> {
        self.role
    }

    /// Returns current revision.
    #[must_use]
    pub const fn revision(&self) -> Revision {
        self.revision
    }

    /// Returns local document snapshot, if synchronized.
    #[must_use]
    pub fn snapshot(&self) -> Option<Vec<u8>> {
        self.document.as_ref().map(CollabDocument::snapshot)
    }

    /// Returns local document reference, if synchronized.
    #[must_use]
    pub fn document(&self) -> Option<&D> {
        self.document.as_ref()
    }

    /// Returns known peers.
    #[must_use]
    pub fn peers(&self) -> Vec<PeerInfo> {
        self.peers.values().cloned().collect()
    }

    /// Returns session statistics.
    #[must_use]
    pub const fn stats(&self) -> CollabStats {
        self.stats
    }

    /// Returns security/audit counters for dropped/rejected traffic.
    #[must_use]
    pub const fn audit(&self) -> CollabAudit {
        self.audit
    }

    /// Returns the session token presented in Hello, if configured.
    #[must_use]
    pub const fn session_token(&self) -> Option<SessionToken> {
        self.session_token
    }

    /// Whether the host rejected this client's session token.
    #[must_use]
    pub const fn token_rejected(&self) -> bool {
        self.token_rejected
    }

    /// Replaces the session token used by subsequent [`Self::reconnect`] calls.
    pub fn set_session_token(&mut self, token: Option<SessionToken>) {
        self.session_token = token;
        self.token_rejected = false;
    }

    /// Returns whether the client has received a welcome/snapshot.
    #[must_use]
    pub const fn is_connected(&self) -> bool {
        self.connected
    }

    /// Sends an edit operation to the host.
    pub fn send_edit(&mut self, op: &[u8], now_ms: u64) -> Result<(), CollabError> {
        let peer_id = self.peer_id.ok_or(CollabError::NotConnected)?;
        let role = self.role.ok_or(CollabError::NotConnected)?;
        if !role.can_edit() {
            return Err(CollabError::PermissionDenied {
                peer: peer_id,
                role,
                action: "edit",
            });
        }
        if op.len() > MAX_OP_BYTES {
            return Err(CollabError::LimitExceeded(format!(
                "op: {} байт превышает лимит {MAX_OP_BYTES}",
                op.len()
            )));
        }
        let msg = CollabMessage::Edit {
            peer_id,
            base_revision: self.revision,
            op: op.to_vec(),
        };
        self.send(&msg, now_ms)
    }

    /// Sends local presence to the host.
    pub fn send_presence(
        &mut self,
        presence: PeerPresence,
        now_ms: u64,
    ) -> Result<(), CollabError> {
        let peer_id = self.peer_id.ok_or(CollabError::NotConnected)?;
        presence.validate()?;
        let msg = CollabMessage::Presence { peer_id, presence };
        self.send(&msg, now_ms)
    }

    /// Requests authoritative snapshot resync from host.
    pub fn request_resync(&mut self, now_ms: u64) -> Result<(), CollabError> {
        let peer_id = self.peer_id.ok_or(CollabError::NotConnected)?;
        let msg = CollabMessage::ResyncRequest { peer_id };
        self.send(&msg, now_ms)
    }

    /// Sends a reconnect hello (same as initial connect handshake).
    pub fn reconnect(&mut self, now_ms: u64) -> Result<(), CollabError> {
        let hello = CollabMessage::Hello {
            name: self.config.name.clone(),
            requested_role: self.config.requested_role,
            token: self.session_token,
        };
        let result = self.send(&hello, now_ms);
        if result.is_ok() {
            self.left = false;
        }
        result
    }

    /// Gracefully leaves the session, sending a `Leave` packet to the host.
    ///
    /// On the host side an explicit `Leave` removes the peer immediately,
    /// releases all leases held by that peer (broadcasting `LeaseRelease` and
    /// emitting [`HostEvent::LeaseReleased`]), notifies remaining peers and
    /// emits [`HostEvent::PeerLeft`].
    ///
    /// The call is idempotent: after the first call the client is marked as
    /// disconnected and subsequent calls return `Ok(())` without sending more
    /// packets. When no peer id has been assigned yet (no `Welcome` received)
    /// there is nothing to announce and the call also succeeds.
    ///
    /// # Errors
    ///
    /// Returns a transport/encoding [`CollabError`] if the single `Leave`
    /// datagram could not be sent. The client still transitions to the left
    /// state so a retry cannot double-send.
    pub fn leave(&mut self, now_ms: u64) -> Result<(), CollabError> {
        if self.left {
            return Ok(());
        }
        self.left = true;
        let peer_id = self.peer_id;
        self.connected = false;
        self.leases.clear();
        self.transfers.clear();
        self.pending_welcome = None;
        match peer_id {
            Some(peer_id) => {
                let message = CollabMessage::Leave { peer_id };
                self.send(&message, now_ms)
            }
            None => Ok(()),
        }
    }

    /// Closes the client session by sending `Leave` to the host.
    ///
    /// Equivalent to [`Self::leave`] and equally idempotent; safe to call
    /// during teardown or repeated stop paths.
    ///
    /// # Errors
    ///
    /// Returns a transport/encoding [`CollabError`] if the single `Leave`
    /// datagram could not be sent.
    pub fn close(&mut self, now_ms: u64) -> Result<(), CollabError> {
        self.leave(now_ms)
    }

    /// Requests or renews a lease for `key`.
    pub fn request_lease(
        &mut self,
        key: &str,
        ttl_ms: u64,
        now_ms: u64,
    ) -> Result<(), CollabError> {
        let peer_id = self.peer_id.ok_or(CollabError::NotConnected)?;
        let role = self.role.ok_or(CollabError::NotConnected)?;
        if !role.can_edit() {
            return Err(CollabError::PermissionDenied {
                peer: peer_id,
                role,
                action: "lease",
            });
        }
        validate_lease_key(key)?;
        validate_lease_ttl(ttl_ms)?;
        let message = CollabMessage::LeaseRequest(LeaseRequest {
            key: key.to_owned(),
            ttl_ms,
        });
        self.send(&message, now_ms)
    }

    /// Releases a lease held by this client.
    pub fn release_lease(&mut self, key: &str, now_ms: u64) -> Result<(), CollabError> {
        self.peer_id.ok_or(CollabError::NotConnected)?;
        validate_lease_key(key)?;
        let message = CollabMessage::LeaseRelease(LeaseRelease {
            key: key.to_owned(),
        });
        self.send(&message, now_ms)
    }

    /// Sends a non-revisioned preview to the host.
    pub fn send_preview(&mut self, key: &str, seq: u32, payload: &[u8]) -> Result<(), CollabError> {
        self.peer_id.ok_or(CollabError::NotConnected)?;
        validate_lease_key(key)?;
        validate_preview_payload(payload)?;
        let message = CollabMessage::Preview(Preview {
            key: key.to_owned(),
            seq,
            payload: payload.to_vec(),
        });
        self.send_without_clock(&message)
    }

    /// Returns currently known active leases, sorted by key.
    #[must_use]
    pub fn leases(&self) -> Vec<LeaseInfo> {
        self.leases.values().cloned().collect()
    }

    /// Returns the known holder of `key`, if any.
    #[must_use]
    pub fn lease_holder(&self, key: &str) -> Option<PeerId> {
        self.leases.get(key).map(|lease| lease.holder)
    }

    /// Polls transport and applies incoming messages.
    pub fn poll(&mut self, now_ms: u64) -> Result<Vec<ClientEvent>, CollabError> {
        let mut events = Vec::new();
        if self.left {
            return Ok(events);
        }
        let mut buf = vec![0_u8; MAX_COLLAB_PACKET_BYTES];
        for _ in 0..MAX_DATAGRAMS_PER_POLL {
            let recv = self.transport.recv_datagram(&mut buf);
            let (len, source) = match recv {
                Ok(Some((len, source))) => (len, source),
                Ok(None) => break,
                Err(err) => {
                    self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
                    self.audit.dropped_invalid = self.audit.dropped_invalid.saturating_add(1);
                    events.push(ClientEvent::Disconnected {
                        reason: CollabError::from(err).to_string(),
                    });
                    continue;
                }
            };
            if source != self.host_addr {
                self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
                self.audit.dropped_unknown_peer = self.audit.dropped_unknown_peer.saturating_add(1);
                continue;
            }
            self.stats.packets_received = self.stats.packets_received.saturating_add(1);
            match self.rate_limiter.allow(self.host_addr, now_ms) {
                RateDecision::Allowed => {}
                RateDecision::RateLimited => {
                    self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
                    self.audit.dropped_rate_limited =
                        self.audit.dropped_rate_limited.saturating_add(1);
                    continue;
                }
                RateDecision::BucketLimit => {
                    self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
                    self.audit.dropped_rate_limited =
                        self.audit.dropped_rate_limited.saturating_add(1);
                    self.audit.rate_bucket_overflows =
                        self.audit.rate_bucket_overflows.saturating_add(1);
                    continue;
                }
            }
            if len > MAX_COLLAB_PACKET_BYTES {
                self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
                self.audit.dropped_invalid = self.audit.dropped_invalid.saturating_add(1);
                continue;
            }
            let Ok(message) = decode_message(&buf[..len]) else {
                self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
                self.audit.dropped_invalid = self.audit.dropped_invalid.saturating_add(1);
                continue;
            };
            self.last_host_seen_ms = now_ms;
            self.handle_message(message, now_ms, &mut events)?;
        }
        self.poll_transfers(now_ms, &mut events);

        if self.connected && now_ms.saturating_sub(self.last_host_seen_ms) > self.config.timeout_ms
        {
            self.connected = false;
            self.leases.clear();
            self.transfers.clear();
            self.pending_welcome = None;
            self.stats.peers_timed_out = self.stats.peers_timed_out.saturating_add(1);
            events.push(ClientEvent::Disconnected {
                reason: "timeout".into(),
            });
        }

        if self.connected
            && now_ms.saturating_sub(self.last_sent_ms) >= self.config.heartbeat_interval_ms
        {
            if let Some(peer_id) = self.peer_id {
                let hb = CollabMessage::Heartbeat { peer_id };
                let _ = self.send(&hb, now_ms);
            }
        }
        Ok(events)
    }

    fn handle_message(
        &mut self,
        message: CollabMessage,
        now_ms: u64,
        events: &mut Vec<ClientEvent>,
    ) -> Result<(), CollabError> {
        match message {
            CollabMessage::Welcome {
                peer_id,
                role,
                revision,
                snapshot,
                peers,
            } => self.handle_welcome(peer_id, role, revision, snapshot, peers, events),
            CollabMessage::Presence { peer_id, presence } => {
                self.handle_presence_msg(peer_id, presence, events);
                Ok(())
            }
            CollabMessage::Commit {
                revision,
                author,
                op,
            } => self.handle_commit(revision, author, op, events),
            CollabMessage::Reject {
                code,
                message,
                current_revision,
                snapshot,
            } => self.handle_reject(code, message, current_revision, snapshot, events),
            CollabMessage::Snapshot { revision, snapshot } => {
                self.handle_snapshot(revision, snapshot, events)
            }
            CollabMessage::SnapshotBegin {
                transfer_id,
                revision,
                total_len,
                chunk_size,
                chunk_count,
                purpose,
            } => self.handle_snapshot_begin(
                SnapshotBeginInfo {
                    transfer_id,
                    revision,
                    total_len,
                    chunk_size,
                    chunk_count,
                    purpose,
                },
                now_ms,
                events,
            ),
            CollabMessage::SnapshotChunk {
                transfer_id,
                index,
                data,
            } => {
                self.handle_snapshot_chunk(transfer_id, index, &data);
                Ok(())
            }
            CollabMessage::SnapshotEnd { transfer_id } => {
                self.handle_snapshot_end(transfer_id);
                Ok(())
            }
            CollabMessage::Leave { peer_id } => {
                self.handle_leave_msg(peer_id, events);
                Ok(())
            }
            CollabMessage::Heartbeat { .. } => Ok(()),
            CollabMessage::LeaseGranted(granted) => {
                self.handle_lease_granted(granted, now_ms, events);
                Ok(())
            }
            CollabMessage::LeaseDenied(denied) => {
                events.push(ClientEvent::LeaseDenied {
                    key: denied.key,
                    holder: denied.holder,
                });
                Ok(())
            }
            CollabMessage::LeaseRelease(release) => {
                self.leases.remove(&release.key);
                events.push(ClientEvent::LeaseReleased { key: release.key });
                Ok(())
            }
            CollabMessage::Preview(preview) => {
                self.handle_preview_msg(preview, events);
                Ok(())
            }
            CollabMessage::Hello { .. }
            | CollabMessage::Edit { .. }
            | CollabMessage::ResyncRequest { .. }
            | CollabMessage::LeaseRequest(_)
            | CollabMessage::SnapshotNack { .. } => {
                self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
                self.audit.dropped_invalid = self.audit.dropped_invalid.saturating_add(1);
                Ok(())
            }
        }
    }

    fn handle_welcome(
        &mut self,
        peer_id: PeerId,
        role: PeerRole,
        revision: Revision,
        snapshot: Option<Vec<u8>>,
        peers: Vec<WirePeerInfo>,
        events: &mut Vec<ClientEvent>,
    ) -> Result<(), CollabError> {
        if let Some(snapshot) = snapshot {
            let doc = D::from_snapshot(&snapshot).map_err(|err| {
                CollabError::InvalidPacket(format!("snapshot from Welcome is invalid: {err}"))
            })?;
            self.apply_welcome_doc(peer_id, role, revision, doc, peers, events);
            return Ok(());
        }
        self.pending_welcome = Some(PendingWelcome {
            peer_id,
            role,
            revision,
            peers,
        });
        self.try_finalize_transfers(events);
        Ok(())
    }

    fn apply_welcome_doc(
        &mut self,
        peer_id: PeerId,
        role: PeerRole,
        revision: Revision,
        doc: D,
        peers: Vec<WirePeerInfo>,
        events: &mut Vec<ClientEvent>,
    ) {
        let was_connected = self.connected;
        let old_peers = self.peers.clone();
        self.document = Some(doc);
        self.peer_id = Some(peer_id);
        self.role = Some(role);
        self.revision = revision;
        self.connected = true;
        self.token_rejected = false;
        self.peers.clear();
        let cleared: Vec<String> = self.leases.keys().cloned().collect();
        self.leases.clear();
        for key in cleared {
            events.push(ClientEvent::LeaseReleased { key });
        }
        self.pending_welcome = None;
        self.remove_obsolete_transfers(revision);
        for info in peers {
            self.peers.insert(
                info.id,
                PeerInfo {
                    id: info.id,
                    name: info.name.clone(),
                    role: info.role,
                    presence: info.presence,
                    connected: true,
                },
            );
        }
        if was_connected {
            events.push(ClientEvent::Resynced { revision });
        } else {
            events.push(ClientEvent::Connected {
                peer_id,
                role,
                revision,
            });
        }
        for (id, info) in &self.peers {
            if *id == peer_id {
                continue;
            }
            if !old_peers.contains_key(id) {
                events.push(ClientEvent::PeerJoined {
                    peer_id: *id,
                    role: info.role,
                    name: info.name.clone(),
                });
            }
        }
    }

    fn apply_snapshot_doc(&mut self, revision: Revision, doc: D, events: &mut Vec<ClientEvent>) {
        self.document = Some(doc);
        self.revision = revision;
        self.connected = true;
        let cleared: Vec<String> = self.leases.keys().cloned().collect();
        self.leases.clear();
        for key in cleared {
            events.push(ClientEvent::LeaseReleased { key });
        }
        self.remove_obsolete_transfers(revision);
        events.push(ClientEvent::Resynced { revision });
    }

    fn remove_obsolete_transfers(&mut self, revision: Revision) {
        let obsolete: Vec<u32> = self
            .transfers
            .iter()
            .filter(|(_, transfer)| transfer.revision <= revision)
            .map(|(id, _)| *id)
            .collect();
        for id in obsolete {
            self.transfers.remove(&id);
        }
    }

    fn reject_snapshot_transfer(
        &mut self,
        transfer_id: u32,
        revision: Revision,
        reason: CollabError,
        events: &mut Vec<ClientEvent>,
    ) {
        self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
        self.audit.dropped_invalid = self.audit.dropped_invalid.saturating_add(1);
        self.stats.snapshot_transfers_failed =
            self.stats.snapshot_transfers_failed.saturating_add(1);
        events.push(ClientEvent::SnapshotRejected {
            transfer_id,
            revision,
            reason,
        });
    }

    fn handle_snapshot_begin(
        &mut self,
        begin: SnapshotBeginInfo,
        now_ms: u64,
        events: &mut Vec<ClientEvent>,
    ) -> Result<(), CollabError> {
        let (total, chunk) =
            match validate_transfer_params(begin.total_len, begin.chunk_size, begin.chunk_count) {
                Ok(params) => params,
                Err(reason) => {
                    self.reject_snapshot_transfer(
                        begin.transfer_id,
                        begin.revision,
                        reason,
                        events,
                    );
                    return Ok(());
                }
            };
        let count = usize::from(begin.chunk_count);
        if let Some(existing) = self.transfers.get(&begin.transfer_id) {
            if existing.revision == begin.revision
                && existing.total_len == total
                && existing.chunk_size == chunk
                && existing.chunk_count == count
                && existing.purpose == begin.purpose
            {
                return Ok(());
            }
            self.reject_snapshot_transfer(
                begin.transfer_id,
                begin.revision,
                CollabError::InvalidPacket("конфликтующий повторный SnapshotBegin".into()),
                events,
            );
            return Ok(());
        }
        if begin.revision < self.revision {
            self.reject_snapshot_transfer(
                begin.transfer_id,
                begin.revision,
                CollabError::InvalidPacket("устаревший revision в SnapshotBegin".into()),
                events,
            );
            return Ok(());
        }
        self.remove_obsolete_transfers(begin.revision);
        if self.transfers.len() >= MAX_INCOMING_TRANSFERS {
            self.reject_snapshot_transfer(
                begin.transfer_id,
                begin.revision,
                CollabError::LimitExceeded(format!(
                    "активных snapshot-передач уже {} при лимите {MAX_INCOMING_TRANSFERS}",
                    self.transfers.len()
                )),
                events,
            );
            return Ok(());
        }
        self.transfers.insert(
            begin.transfer_id,
            ClientTransfer {
                revision: begin.revision,
                total_len: total,
                chunk_size: chunk,
                chunk_count: count,
                purpose: begin.purpose,
                data: vec![0_u8; total],
                received: vec![false; count],
                received_count: 0,
                started_ms: now_ms,
                last_nack_ms: now_ms,
                end_received: false,
                nack_attempts: 0,
            },
        );
        self.stats.snapshot_transfers_started =
            self.stats.snapshot_transfers_started.saturating_add(1);
        Ok(())
    }

    fn handle_snapshot_chunk(&mut self, transfer_id: u32, index: u16, data: &[u8]) {
        // 0 = dropped, 1 = accepted, 2 = duplicate (ignored)
        let mut status = 0_u8;
        if let Some(transfer) = self.transfers.get_mut(&transfer_id) {
            let idx = usize::from(index);
            if idx < transfer.chunk_count {
                if let Some(expected) =
                    chunk_expected_len(transfer.total_len, transfer.chunk_size, idx)
                {
                    if data.len() == expected {
                        if transfer.received.get(idx).copied().unwrap_or(false) {
                            status = 2;
                        } else if let Some(start) = idx.checked_mul(transfer.chunk_size) {
                            if let Some(end) = start.checked_add(expected) {
                                if end <= transfer.total_len && end <= transfer.data.len() {
                                    if let Some(slot) = transfer.data.get_mut(start..end) {
                                        slot.copy_from_slice(data);
                                        if let Some(flag) = transfer.received.get_mut(idx) {
                                            *flag = true;
                                        }
                                        transfer.received_count =
                                            transfer.received_count.saturating_add(1);
                                        status = 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        match status {
            0 => {
                self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
            }
            1 => {
                self.stats.snapshot_chunks_received =
                    self.stats.snapshot_chunks_received.saturating_add(1);
            }
            _ => {}
        }
    }

    fn handle_snapshot_end(&mut self, transfer_id: u32) {
        if let Some(transfer) = self.transfers.get_mut(&transfer_id) {
            transfer.end_received = true;
        } else {
            self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
        }
    }

    fn poll_transfers(&mut self, now_ms: u64, events: &mut Vec<ClientEvent>) {
        let ids: Vec<u32> = self.transfers.keys().copied().collect();
        for id in ids {
            let Some(transfer) = self.transfers.get(&id) else {
                continue;
            };
            let timed_out =
                now_ms.saturating_sub(transfer.started_ms) > SNAPSHOT_TRANSFER_TIMEOUT_MS;
            let exhausted = transfer.nack_attempts >= MAX_SNAPSHOT_NACK_ATTEMPTS;
            if timed_out || exhausted {
                let Some(removed) = self.transfers.remove(&id) else {
                    continue;
                };
                let reason = if timed_out {
                    CollabError::Timeout(PeerId::HOST)
                } else {
                    CollabError::LimitExceeded(format!(
                        "превышен лимит NACK-попыток {MAX_SNAPSHOT_NACK_ATTEMPTS}"
                    ))
                };
                if removed.purpose == SnapshotPurpose::Welcome {
                    self.pending_welcome = None;
                }
                self.stats.snapshot_transfers_failed =
                    self.stats.snapshot_transfers_failed.saturating_add(1);
                events.push(ClientEvent::SnapshotRejected {
                    transfer_id: id,
                    revision: removed.revision,
                    reason,
                });
                continue;
            }
            if transfer.received_count >= transfer.chunk_count {
                continue;
            }
            let due = (transfer.end_received && transfer.nack_attempts == 0)
                || now_ms.saturating_sub(transfer.last_nack_ms) >= SNAPSHOT_NACK_INTERVAL_MS;
            if !due {
                continue;
            }
            let mut missing = Vec::new();
            for (index, received) in transfer.received.iter().enumerate() {
                if !*received {
                    if let Ok(idx) = u16::try_from(index) {
                        missing.push(idx);
                    }
                    if missing.len() >= MAX_NACK_INDICES {
                        break;
                    }
                }
            }
            if missing.is_empty() {
                continue;
            }
            if let Some(transfer) = self.transfers.get_mut(&id) {
                transfer.nack_attempts = transfer.nack_attempts.saturating_add(1);
                transfer.last_nack_ms = now_ms;
            }
            let nack = CollabMessage::SnapshotNack {
                transfer_id: id,
                missing,
            };
            if self.send(&nack, now_ms).is_err() {
                self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
            }
        }
        self.try_finalize_transfers(events);
    }

    fn try_finalize_transfers(&mut self, events: &mut Vec<ClientEvent>) {
        loop {
            let ready_ids: Vec<u32> = self
                .transfers
                .iter()
                .filter(|(_, transfer)| transfer.received_count >= transfer.chunk_count)
                .map(|(id, _)| *id)
                .collect();
            if ready_ids.is_empty() {
                break;
            }
            let mut progressed = false;
            for id in ready_ids {
                if self.finalize_transfer(id, events) {
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
    }

    fn finalize_transfer(&mut self, id: u32, events: &mut Vec<ClientEvent>) -> bool {
        let Some(transfer) = self.transfers.get(&id) else {
            return false;
        };
        match transfer.purpose {
            SnapshotPurpose::Welcome => self.finalize_welcome_transfer(id, events),
            SnapshotPurpose::Snapshot => self.finalize_snapshot_transfer(id, events),
        }
    }

    fn finalize_welcome_transfer(&mut self, id: u32, events: &mut Vec<ClientEvent>) -> bool {
        let Some(transfer) = self.transfers.get(&id) else {
            return false;
        };
        let Some(pending) = self.pending_welcome.as_ref() else {
            return false;
        };
        if pending.revision != transfer.revision {
            let Some(removed) = self.transfers.remove(&id) else {
                return false;
            };
            self.reject_snapshot_transfer(
                id,
                removed.revision,
                CollabError::InvalidPacket("revision SnapshotBegin не совпадает с Welcome".into()),
                events,
            );
            return true;
        }
        let Some(removed) = self.transfers.remove(&id) else {
            return false;
        };
        let Some(pending) = self.pending_welcome.take() else {
            return true;
        };
        match D::from_snapshot(&removed.data) {
            Ok(doc) => {
                self.apply_welcome_doc(
                    pending.peer_id,
                    pending.role,
                    pending.revision,
                    doc,
                    pending.peers,
                    events,
                );
                self.stats.snapshot_transfers_completed =
                    self.stats.snapshot_transfers_completed.saturating_add(1);
            }
            Err(err) => {
                self.reject_snapshot_transfer(
                    id,
                    removed.revision,
                    CollabError::InvalidPacket(format!(
                        "snapshot from Welcome transfer is invalid: {err}"
                    )),
                    events,
                );
            }
        }
        true
    }

    fn finalize_snapshot_transfer(&mut self, id: u32, events: &mut Vec<ClientEvent>) -> bool {
        let Some(removed) = self.transfers.remove(&id) else {
            return false;
        };
        if removed.revision < self.revision {
            self.reject_snapshot_transfer(
                id,
                removed.revision,
                CollabError::InvalidPacket("устаревший snapshot в завершённой передаче".into()),
                events,
            );
            return true;
        }
        match D::from_snapshot(&removed.data) {
            Ok(doc) => {
                self.apply_snapshot_doc(removed.revision, doc, events);
                self.stats.snapshot_transfers_completed =
                    self.stats.snapshot_transfers_completed.saturating_add(1);
            }
            Err(err) => {
                self.reject_snapshot_transfer(
                    id,
                    removed.revision,
                    CollabError::InvalidPacket(format!("snapshot from transfer is invalid: {err}")),
                    events,
                );
            }
        }
        true
    }

    fn handle_lease_granted(
        &mut self,
        granted: LeaseGranted,
        now_ms: u64,
        events: &mut Vec<ClientEvent>,
    ) {
        let info = LeaseInfo {
            key: granted.key.clone(),
            holder: granted.holder,
            expires_at_ms: now_ms.saturating_add(granted.ttl_ms),
            remaining_ms: granted.ttl_ms,
        };
        self.leases.insert(granted.key.clone(), info);
        events.push(ClientEvent::LeaseGranted {
            key: granted.key,
            holder: granted.holder,
            ttl_ms: granted.ttl_ms,
        });
    }

    fn handle_preview_msg(&mut self, preview: Preview, events: &mut Vec<ClientEvent>) {
        let Some(from) = self.leases.get(&preview.key).map(|lease| lease.holder) else {
            self.stats.packets_dropped = self.stats.packets_dropped.saturating_add(1);
            self.audit.dropped_unknown_peer = self.audit.dropped_unknown_peer.saturating_add(1);
            return;
        };
        events.push(ClientEvent::Preview {
            key: preview.key,
            from,
            seq: preview.seq,
            payload: preview.payload,
        });
    }

    fn handle_presence_msg(
        &mut self,
        peer_id: PeerId,
        presence: PeerPresence,
        events: &mut Vec<ClientEvent>,
    ) {
        if let Some(peer) = self.peers.get_mut(&peer_id) {
            peer.presence = presence.clone();
        } else {
            self.peers.insert(
                peer_id,
                PeerInfo {
                    id: peer_id,
                    name: String::new(),
                    role: PeerRole::Editor,
                    presence: presence.clone(),
                    connected: true,
                },
            );
        }
        self.stats.presence_updates = self.stats.presence_updates.saturating_add(1);
        events.push(ClientEvent::Presence { peer_id, presence });
    }

    fn handle_commit(
        &mut self,
        revision: Revision,
        author: PeerId,
        op: Vec<u8>,
        events: &mut Vec<ClientEvent>,
    ) -> Result<(), CollabError> {
        let expected = self.revision.next()?;
        if revision != expected {
            events.push(ClientEvent::Rejected {
                code: RejectCode::StaleRevision,
                message: "commit revision mismatch, resync required".into(),
                current_revision: self.revision,
                has_snapshot: false,
            });
            return Ok(());
        }
        let Some(doc) = self.document.as_mut() else {
            events.push(ClientEvent::Rejected {
                code: RejectCode::InvalidRequest,
                message: "commit received before Welcome/snapshot".into(),
                current_revision: self.revision,
                has_snapshot: false,
            });
            return Ok(());
        };
        let before = doc.snapshot();
        let mut candidate = D::from_snapshot(&before).map_err(|err| {
            CollabError::InvalidState(format!("local snapshot/from_snapshot is broken: {err}"))
        })?;
        candidate.apply(&op).map_err(|err| {
            CollabError::InvalidState(format!("local commit apply failed (desync): {err}"))
        })?;
        *doc = candidate;
        self.revision = revision;
        self.stats.commits_accepted = self.stats.commits_accepted.saturating_add(1);
        events.push(ClientEvent::Committed {
            revision,
            author,
            op,
        });
        Ok(())
    }

    fn handle_reject(
        &mut self,
        code: RejectCode,
        message: String,
        current_revision: Revision,
        snapshot: Option<Vec<u8>>,
        events: &mut Vec<ClientEvent>,
    ) -> Result<(), CollabError> {
        if let Some(bytes) = snapshot.as_ref() {
            let doc = D::from_snapshot(bytes).map_err(|err| {
                CollabError::InvalidPacket(format!("snapshot from Reject is invalid: {err}"))
            })?;
            self.apply_snapshot_doc(current_revision, doc, events);
        }
        if code == RejectCode::InvalidToken {
            self.audit.rejected_token = self.audit.rejected_token.saturating_add(1);
            self.token_rejected = true;
        }
        self.stats.commits_rejected = self.stats.commits_rejected.saturating_add(1);
        events.push(ClientEvent::Rejected {
            code,
            message,
            current_revision,
            has_snapshot: snapshot.is_some(),
        });
        Ok(())
    }

    fn handle_snapshot(
        &mut self,
        revision: Revision,
        snapshot: Vec<u8>,
        events: &mut Vec<ClientEvent>,
    ) -> Result<(), CollabError> {
        let doc = D::from_snapshot(&snapshot).map_err(|err| {
            CollabError::InvalidPacket(format!("snapshot from Snapshot is invalid: {err}"))
        })?;
        self.apply_snapshot_doc(revision, doc, events);
        Ok(())
    }

    fn handle_leave_msg(&mut self, peer_id: PeerId, events: &mut Vec<ClientEvent>) {
        if Some(peer_id) == self.peer_id || peer_id.is_host() {
            self.connected = false;
            self.leases.clear();
            self.transfers.clear();
            self.pending_welcome = None;
            events.push(ClientEvent::Disconnected {
                reason: "host left".into(),
            });
        } else {
            self.peers.remove(&peer_id);
            events.push(ClientEvent::PeerLeft {
                peer_id,
                reason: "leave".into(),
            });
        }
    }

    fn send(&mut self, message: &CollabMessage, now_ms: u64) -> Result<(), CollabError> {
        let packet = encode_message(message)?;
        self.transport
            .send_datagram(self.host_addr, &packet)
            .map_err(CollabError::from)?;
        self.stats.packets_sent = self.stats.packets_sent.saturating_add(1);
        self.last_sent_ms = now_ms;
        Ok(())
    }

    fn send_without_clock(&mut self, message: &CollabMessage) -> Result<(), CollabError> {
        let packet = encode_message(message)?;
        self.transport
            .send_datagram(self.host_addr, &packet)
            .map_err(CollabError::from)?;
        self.stats.packets_sent = self.stats.packets_sent.saturating_add(1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::{InMemoryNetwork, InMemoryTransport, NetTransport};
    use crate::net_sim::{LossySimConfig, LossySimStats, SimulatedNetwork, SimulatedTransport};
    use std::collections::BTreeMap;

    #[derive(Clone, Debug, Eq, PartialEq)]
    struct KvDoc {
        map: BTreeMap<String, String>,
    }

    impl KvDoc {
        fn new() -> Self {
            Self {
                map: BTreeMap::new(),
            }
        }

        fn get(&self, key: &str) -> Option<&str> {
            self.map.get(key).map(String::as_str)
        }
    }

    impl CollabDocument for KvDoc {
        fn apply(&mut self, op: &[u8]) -> Result<(), String> {
            let text = std::str::from_utf8(op).map_err(|_| "op не UTF-8".to_owned())?;
            if let Some(rest) = text.strip_prefix("SET ") {
                let (k, v) = rest
                    .split_once('=')
                    .ok_or_else(|| "SET формат: SET key=value".to_owned())?;
                if k.is_empty() {
                    return Err("пустой ключ".to_owned());
                }
                // No mutation before validation is complete.
                let key = k.to_owned();
                let value = v.to_owned();
                self.map.insert(key, value);
                return Ok(());
            }
            if let Some(rest) = text.strip_prefix("DEL ") {
                if rest.is_empty() {
                    return Err("пустой ключ".to_owned());
                }
                if !self.map.contains_key(rest) {
                    return Err("ключ не найден".to_owned());
                }
                self.map.remove(rest);
                return Ok(());
            }
            Err(format!("неизвестная операция: {text}"))
        }

        fn snapshot(&self) -> Vec<u8> {
            let mut out = String::new();
            for (k, v) in &self.map {
                out.push_str(k);
                out.push('=');
                out.push_str(v);
                out.push('\n');
            }
            out.into_bytes()
        }

        fn from_snapshot(bytes: &[u8]) -> Result<Self, String> {
            let text = std::str::from_utf8(bytes).map_err(|_| "snapshot не UTF-8".to_owned())?;
            let mut map = BTreeMap::new();
            if text.is_empty() {
                return Ok(Self { map });
            }
            for line in text.lines() {
                let (k, v) = line
                    .split_once('=')
                    .ok_or_else(|| "некорректная строка snapshot".to_owned())?;
                if k.is_empty() {
                    return Err("пустой ключ в snapshot".to_owned());
                }
                if map.insert(k.to_owned(), v.to_owned()).is_some() {
                    return Err("дубликат ключа в snapshot".to_owned());
                }
            }
            Ok(Self { map })
        }
    }

    fn setup_host(
        net: &InMemoryNetwork,
        cfg: CollabHostConfig,
    ) -> CollabHost<crate::net::InMemoryTransport, KvDoc> {
        let transport = net.endpoint(0).unwrap();
        CollabHost::new(transport, KvDoc::new(), cfg).unwrap()
    }

    fn setup_client(
        net: &InMemoryNetwork,
        host_addr: SocketAddr,
        name: &str,
        role: PeerRole,
        now_ms: u64,
    ) -> CollabClient<crate::net::InMemoryTransport, KvDoc> {
        let transport = net.endpoint(0).unwrap();
        let cfg = CollabClientConfig {
            name: name.to_owned(),
            requested_role: role,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            heartbeat_interval_ms: DEFAULT_HEARTBEAT_INTERVAL_MS,
        };
        CollabClient::connect(transport, host_addr, cfg, now_ms).unwrap()
    }

    fn pump(
        host: &mut CollabHost<crate::net::InMemoryTransport, KvDoc>,
        clients: &mut [&mut CollabClient<crate::net::InMemoryTransport, KvDoc>],
        now_ms: u64,
    ) {
        for _ in 0..8 {
            let _ = host.poll(now_ms).unwrap();
            for client in clients.iter_mut() {
                let _ = client.poll(now_ms).unwrap();
            }
            let _ = host.poll(now_ms).unwrap();
        }
    }

    #[test]
    fn host_two_clients_converge_and_late_join() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);

        assert!(c1.is_connected());
        assert!(c2.is_connected());
        assert_eq!(c1.revision(), Revision::ZERO);
        assert_eq!(c2.revision(), Revision::ZERO);
        assert_eq!(c1.snapshot().unwrap(), c2.snapshot().unwrap());

        c1.send_edit(b"SET a=1", 10).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2], 10);
        assert_eq!(host.revision(), Revision(1));
        assert_eq!(c1.revision(), Revision(1));
        assert_eq!(c2.revision(), Revision(1));
        assert_eq!(c1.document().unwrap().get("a"), Some("1"));
        assert_eq!(c2.document().unwrap().get("a"), Some("1"));

        c2.send_edit(b"SET b=2", 20).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2], 20);
        assert_eq!(host.revision(), Revision(2));
        assert_eq!(host.document().get("b"), Some("2"));

        // Late join gets current snapshot.
        let mut c3 = setup_client(&net, host_addr, "late", PeerRole::Editor, 30);
        pump(&mut host, &mut [&mut c1, &mut c2, &mut c3], 30);
        assert_eq!(c3.revision(), Revision(2));
        assert_eq!(c3.document().unwrap().get("a"), Some("1"));
        assert_eq!(c3.document().unwrap().get("b"), Some("2"));
        assert!(c3.peers().iter().any(|p| p.name == "alice"));
    }

    #[test]
    fn viewer_edit_is_denied_without_mutation() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut editor = setup_client(&net, host_addr, "ed", PeerRole::Editor, 0);
        let mut viewer = setup_client(&net, host_addr, "view", PeerRole::Viewer, 0);
        pump(&mut host, &mut [&mut editor, &mut viewer], 0);

        let before = host.snapshot();
        let before_rev = host.revision();
        // client-side local guard
        let err = viewer.send_edit(b"SET x=nope", 1).unwrap_err();
        assert!(matches!(err, CollabError::PermissionDenied { .. }));

        // Force a forged edit packet to verify host-side enforcement too.
        let forged = CollabMessage::Edit {
            peer_id: viewer.peer_id().unwrap(),
            base_revision: before_rev,
            op: b"SET x=nope".to_vec(),
        };
        let packet = encode_message(&forged).unwrap();
        viewer.transport.send_datagram(host_addr, &packet).unwrap();
        let events = host.poll(2).unwrap();
        assert!(events.iter().any(|e| matches!(
            e,
            HostEvent::Rejected {
                reason: CollabError::PermissionDenied { .. },
                ..
            }
        )));
        let client_events = viewer.poll(2).unwrap();
        assert!(client_events.iter().any(|e| matches!(
            e,
            ClientEvent::Rejected {
                code: RejectCode::PermissionDenied,
                ..
            }
        )));

        assert_eq!(host.revision(), before_rev);
        assert_eq!(host.snapshot(), before);
        assert_eq!(editor.document().unwrap().snapshot(), before);
    }

    #[test]
    fn stale_revision_is_rejected_and_resynced() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);

        c1.send_edit(b"SET a=1", 1).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2], 1);
        assert_eq!(host.revision(), Revision(1));

        // c2 sends stale edit based on rev 0.
        let stale = CollabMessage::Edit {
            peer_id: c2.peer_id().unwrap(),
            base_revision: Revision(0),
            op: b"SET b=stale".to_vec(),
        };
        c2.transport
            .send_datagram(host_addr, &encode_message(&stale).unwrap())
            .unwrap();
        let host_events = host.poll(2).unwrap();
        assert!(host_events.iter().any(|e| matches!(
            e,
            HostEvent::Rejected {
                reason: CollabError::StaleRevision { .. },
                ..
            }
        )));
        let c2_events = c2.poll(2).unwrap();
        assert!(c2_events.iter().any(|e| matches!(
            e,
            ClientEvent::Rejected {
                code: RejectCode::StaleRevision,
                has_snapshot: true,
                ..
            }
        )));
        assert!(c2_events
            .iter()
            .any(|e| matches!(e, ClientEvent::Resynced { revision } if *revision == Revision(1))));

        assert_eq!(host.revision(), Revision(1));
        assert_eq!(host.document().get("b"), None);
        assert_eq!(c2.revision(), Revision(1));
        assert_eq!(c2.document().unwrap().get("a"), Some("1"));
    }

    #[test]
    fn reducer_reject_has_no_partial_mutation() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1], 0);

        c1.send_edit(b"SET ok=1", 1).unwrap();
        pump(&mut host, &mut [&mut c1], 1);
        let before = host.snapshot();
        let rev = host.revision();

        c1.send_edit(b"DEL missing", 2).unwrap();
        let host_events = host.poll(2).unwrap();
        assert!(host_events.iter().any(|e| matches!(
            e,
            HostEvent::Rejected {
                reason: CollabError::DocumentRejected(_),
                ..
            }
        )));
        let c1_events = c1.poll(2).unwrap();
        assert!(c1_events.iter().any(|e| matches!(
            e,
            ClientEvent::Rejected {
                code: RejectCode::DocumentRejected,
                ..
            }
        )));

        assert_eq!(host.revision(), rev);
        assert_eq!(host.snapshot(), before);
        assert_eq!(host.document().get("ok"), Some("1"));
        assert_eq!(host.document().get("missing"), None);
    }

    #[test]
    fn presence_leave_timeout_and_peer_limit() {
        let net = InMemoryNetwork::new();
        let cfg = CollabHostConfig {
            max_peers: 2, // host + 1 client
            timeout_ms: 100,
            heartbeat_interval_ms: 50,
            ..CollabHostConfig::default()
        };
        let mut host = setup_host(&net, cfg);
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);
        assert!(c1.is_connected());
        // c2 should be rejected due to peer limit.
        let c2_events = c2.poll(1).unwrap();
        assert!(
            c2_events.iter().any(|e| matches!(
                e,
                ClientEvent::Rejected {
                    code: RejectCode::LimitExceeded,
                    ..
                }
            )) || !c2.is_connected()
        );

        // Presence update.
        c1.send_presence(
            PeerPresence {
                workspace: "scene/main".into(),
                selection: vec!["node-1".into(), "node-2".into()],
            },
            10,
        )
        .unwrap();
        let host_events = host.poll(10).unwrap();
        assert!(host_events.iter().any(|e| matches!(e, HostEvent::PresenceUpdated { peer_id, presence } if *peer_id == c1.peer_id().unwrap() && presence.workspace == "scene/main")));

        // Timeout.
        let events = host.poll(200).unwrap();
        assert!(events
            .iter()
            .any(|e| matches!(e, HostEvent::PeerLeft { reason, .. } if reason == "timeout")));
        assert!(host
            .peers()
            .iter()
            .all(|p| p.id.is_host() || !p.connected || p.id != c1.peer_id().unwrap()));
    }

    #[test]
    fn explicit_leave_is_reported() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1], 0);
        let peer_id = c1.peer_id().unwrap();
        let leave = CollabMessage::Leave { peer_id };
        c1.transport
            .send_datagram(host_addr, &encode_message(&leave).unwrap())
            .unwrap();
        let events = host.poll(1).unwrap();
        assert!(events.iter().any(|e| matches!(e, HostEvent::PeerLeft { peer_id: p, reason } if *p == peer_id && reason == "leave")));
    }

    #[test]
    fn client_leave_removes_peer_releases_leases_and_is_idempotent() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);
        let c1_id = c1.peer_id().unwrap();
        assert!(c1.is_connected());

        c1.request_lease("crate_a", 2_000, 10).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2], 10);
        assert_eq!(host.lease_holder("crate_a", 11), Some(c1_id));
        let _ = c2.poll(11).unwrap();

        c1.close(20).unwrap();
        assert!(!c1.is_connected());
        assert!(c1.poll(21).unwrap().is_empty());
        let sent_after_close = c1.stats().packets_sent;
        // Repeated leave/close calls are safe and do not resend packets.
        assert_eq!(c1.leave(22), Ok(()));
        assert_eq!(c1.close(23), Ok(()));
        assert_eq!(c1.stats().packets_sent, sent_after_close);

        let host_events = host.poll(24).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::LeaseReleased { key, holder } if key == "crate_a" && *holder == c1_id
        )));
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::PeerLeft { peer_id, reason } if *peer_id == c1_id && reason == "leave"
        )));
        assert!(host.leases(25).is_empty());
        assert_eq!(host.lease_holder("crate_a", 25), None);
        assert!(host.peers().iter().all(|peer| peer.id != c1_id));

        let c2_events = c2.poll(26).unwrap();
        assert!(c2_events.iter().any(|event| matches!(
            event,
            ClientEvent::PeerLeft { peer_id, reason } if *peer_id == c1_id && reason == "leave"
        )));
        assert!(c2_events.iter().any(|event| matches!(
            event,
            ClientEvent::LeaseReleased { key } if key == "crate_a"
        )));
        // Host still serves the remaining peer.
        c2.send_edit(b"SET ok=1", 30).unwrap();
        pump(&mut host, &mut [&mut c2], 30);
        assert_eq!(host.document().get("ok"), Some("1"));
    }

    #[test]
    fn client_leave_before_welcome_and_without_peer_is_safe() {
        let net = InMemoryNetwork::new();
        let transport = net.endpoint(0).unwrap();
        let host_addr: SocketAddr = "127.0.0.1:49999".parse().unwrap();
        let cfg = CollabClientConfig {
            name: "early".into(),
            requested_role: PeerRole::Editor,
            ..CollabClientConfig::default()
        };
        let mut client: CollabClient<InMemoryTransport, KvDoc> =
            CollabClient::connect(transport, host_addr, cfg, 0).unwrap();
        assert_eq!(client.peer_id(), None);
        assert_eq!(client.leave(1), Ok(()));
        assert_eq!(client.leave(2), Ok(()));
        assert_eq!(client.close(3), Ok(()));
        assert!(!client.is_connected());
        assert!(client.poll(4).unwrap().is_empty());
        assert_eq!(client.stats().packets_sent, 1);
    }

    #[test]
    fn bad_packets_and_limits_do_not_panic() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1], 0);

        // Too short.
        c1.transport.send_datagram(host_addr, &[1, 2, 3]).unwrap();
        // Bad magic.
        let mut bad_magic = encode_message(&CollabMessage::Heartbeat {
            peer_id: c1.peer_id().unwrap(),
        })
        .unwrap();
        bad_magic[0] = b'X';
        c1.transport.send_datagram(host_addr, &bad_magic).unwrap();
        // Bad version.
        let mut bad_ver = encode_message(&CollabMessage::Heartbeat {
            peer_id: c1.peer_id().unwrap(),
        })
        .unwrap();
        bad_ver[4] = 99;
        c1.transport.send_datagram(host_addr, &bad_ver).unwrap();
        // Unknown kind.
        let mut bad_kind = encode_message(&CollabMessage::Heartbeat {
            peer_id: c1.peer_id().unwrap(),
        })
        .unwrap();
        bad_kind[6] = 255;
        c1.transport.send_datagram(host_addr, &bad_kind).unwrap();
        // Truncated payload.
        let mut truncated = encode_message(&CollabMessage::Heartbeat {
            peer_id: c1.peer_id().unwrap(),
        })
        .unwrap();
        truncated.pop();
        c1.transport.send_datagram(host_addr, &truncated).unwrap();
        // Trailing bytes.
        let mut trailing = encode_message(&CollabMessage::Heartbeat {
            peer_id: c1.peer_id().unwrap(),
        })
        .unwrap();
        trailing.push(0);
        c1.transport.send_datagram(host_addr, &trailing).unwrap();

        let events = host.poll(1).unwrap();
        assert!(events
            .iter()
            .any(|e| matches!(e, HostEvent::Rejected { .. })));
        // Host is still healthy.
        c1.send_edit(b"SET ok=1", 2).unwrap();
        pump(&mut host, &mut [&mut c1], 2);
        assert_eq!(host.document().get("ok"), Some("1"));

        // Oversized op rejected by client API.
        let big = vec![b'a'; MAX_OP_BYTES + 1];
        let err = c1.send_edit(&big, 3).unwrap_err();
        assert!(matches!(err, CollabError::LimitExceeded(_)));

        // Unknown peer heartbeat is dropped (no panic).
        let unknown = encode_message(&CollabMessage::Heartbeat {
            peer_id: PeerId(999),
        })
        .unwrap();
        c1.transport.send_datagram(host_addr, &unknown).unwrap();
        let _ = host.poll(3).unwrap();
    }

    #[test]
    fn resync_and_reconnect_restore_state() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1], 0);

        c1.send_edit(b"SET a=1", 1).unwrap();
        pump(&mut host, &mut [&mut c1], 1);
        c1.send_edit(b"SET b=2", 2).unwrap();
        pump(&mut host, &mut [&mut c1], 2);
        assert_eq!(host.revision(), Revision(2));

        // Artificial desync: client requests resync.
        c1.request_resync(3).unwrap();
        pump(&mut host, &mut [&mut c1], 3);
        assert_eq!(c1.revision(), Revision(2));
        assert_eq!(c1.document().unwrap().get("b"), Some("2"));

        // Reconnect: send hello again from same endpoint.
        c1.reconnect(4).unwrap();
        pump(&mut host, &mut [&mut c1], 4);
        assert!(c1.is_connected());
        assert_eq!(c1.revision(), Revision(2));
        assert_eq!(c1.document().unwrap().get("a"), Some("1"));
    }

    #[test]
    fn commit_revision_gap_triggers_resync_signal() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1], 0);

        // Fabricate a future commit.
        let bad_commit = CollabMessage::Commit {
            revision: Revision(5),
            author: PeerId::HOST,
            op: b"SET x=bad".to_vec(),
        };
        // Inject directly to client.
        let client_addr = c1.local_addr().unwrap();
        net.inject(host_addr, client_addr, encode_message(&bad_commit).unwrap())
            .unwrap();
        let events = c1.poll(1).unwrap();
        assert!(events.iter().any(|e| matches!(
            e,
            ClientEvent::Rejected {
                code: RejectCode::StaleRevision,
                ..
            }
        )));
        // Local state unchanged.
        assert_eq!(c1.revision(), Revision(0));
        assert_eq!(c1.document().unwrap().get("x"), None);
    }

    #[test]
    fn determinism_same_script_same_snapshot() {
        fn run_script() -> (Vec<u8>, Revision, CollabStats, CollabStats) {
            let net = InMemoryNetwork::new();
            let mut host = setup_host(&net, CollabHostConfig::default());
            let host_addr = host.local_addr().unwrap();
            let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
            let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
            pump(&mut host, &mut [&mut c1, &mut c2], 0);
            c1.send_edit(b"SET a=1", 10).unwrap();
            pump(&mut host, &mut [&mut c1, &mut c2], 10);
            c2.send_edit(b"SET b=2", 20).unwrap();
            pump(&mut host, &mut [&mut c1, &mut c2], 20);
            c1.send_edit(b"SET c=3", 30).unwrap();
            pump(&mut host, &mut [&mut c1, &mut c2], 30);
            (host.snapshot(), host.revision(), host.stats(), c1.stats())
        }

        let a = run_script();
        let b = run_script();
        assert_eq!(a, b);
    }

    #[test]
    fn benchmark_smoke_many_edits() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);

        for i in 0..200_u32 {
            let op = format!("SET k{i}={i}");
            let sender = if i % 2 == 0 { &mut c1 } else { &mut c2 };
            sender.send_edit(op.as_bytes(), u64::from(i) + 1).unwrap();
            pump(&mut host, &mut [&mut c1, &mut c2], u64::from(i) + 1);
        }
        assert_eq!(host.revision(), Revision(200));
        assert_eq!(host.snapshot(), c1.snapshot().unwrap());
        assert_eq!(host.snapshot(), c2.snapshot().unwrap());
        assert_eq!(host.document().map.len(), 200);
        assert!(host.stats().commits_accepted >= 200);
    }

    #[test]
    fn packet_roundtrip_and_rejects() {
        let msg = CollabMessage::Edit {
            peer_id: PeerId(2),
            base_revision: Revision(7),
            op: b"SET x=1".to_vec(),
        };
        let bytes = encode_message(&msg).unwrap();
        let decoded = decode_message(&bytes).unwrap();
        assert_eq!(decoded, msg);

        // bad magic
        let mut bad = bytes.clone();
        bad[0] = 0;
        assert!(matches!(
            decode_message(&bad),
            Err(CollabError::InvalidPacket(_))
        ));
        // bad version
        let mut bad = bytes.clone();
        bad[4] = COLLAB_VERSION as u8 + 1;
        assert!(matches!(
            decode_message(&bad),
            Err(CollabError::UnsupportedVersion { .. })
        ));
        // truncated
        assert!(matches!(
            decode_message(&bytes[..10]),
            Err(CollabError::InvalidPacket(_))
        ));
    }

    fn raw_packet_with_version(version: u16, kind: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&COLLAB_MAGIC);
        out.extend_from_slice(&version.to_le_bytes());
        out.push(kind);
        out.push(0);
        let len = u32::try_from(payload.len()).unwrap();
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    fn raw_lease_key_payload(key: &str) -> Vec<u8> {
        let mut out = Vec::new();
        let len = u16::try_from(key.len()).unwrap();
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out
    }

    #[test]
    fn lease_grant_deny_and_concurrent_keys() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);
        let c1_id = c1.peer_id().unwrap();
        let c2_id = c2.peer_id().unwrap();

        c1.request_lease("crate_1", 500, 10).unwrap();
        let host_events = host.poll(10).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::LeaseGranted { key, holder, ttl_ms }
                if key == "crate_1" && *holder == c1_id && *ttl_ms == 500
        )));
        let c1_events = c1.poll(10).unwrap();
        assert!(c1_events.iter().any(|event| matches!(
            event,
            ClientEvent::LeaseGranted { key, holder, ttl_ms }
                if key == "crate_1" && *holder == c1_id && *ttl_ms == 500
        )));
        let c2_events = c2.poll(10).unwrap();
        assert!(c2_events.iter().any(|event| matches!(
            event,
            ClientEvent::LeaseGranted { key, holder, .. }
                if key == "crate_1" && *holder == c1_id
        )));
        assert_eq!(host.lease_holder("crate_1", 10), Some(c1_id));
        assert_eq!(c2.lease_holder("crate_1"), Some(c1_id));

        c2.request_lease("crate_1", 500, 20).unwrap();
        let host_events = host.poll(20).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::LeaseDenied { key, holder }
                if key == "crate_1" && *holder == c1_id
        )));
        assert!(!host_events
            .iter()
            .any(|event| matches!(event, HostEvent::LeaseGranted { .. })));
        let c2_events = c2.poll(20).unwrap();
        assert!(c2_events.iter().any(|event| matches!(
            event,
            ClientEvent::LeaseDenied { key, holder }
                if key == "crate_1" && *holder == c1_id
        )));
        assert_eq!(host.lease_holder("crate_1", 20), Some(c1_id));

        c2.request_lease("crate_2", 500, 30).unwrap();
        let host_events = host.poll(30).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::LeaseGranted { key, holder, .. }
                if key == "crate_2" && *holder == c2_id
        )));
        let _ = c1.poll(30).unwrap();
        let _ = c2.poll(30).unwrap();
        let leases = host.leases(30);
        assert_eq!(leases.len(), 2);
        assert_eq!(leases[0].key, "crate_1");
        assert_eq!(leases[0].holder, c1_id);
        assert_eq!(leases[1].key, "crate_2");
        assert_eq!(leases[1].holder, c2_id);
        assert_eq!(c1.lease_holder("crate_2"), Some(c2_id));
        assert_eq!(c2.lease_holder("crate_1"), Some(c1_id));
        assert_eq!(host.revision(), Revision::ZERO);
        assert!(host.snapshot().is_empty());
    }

    #[test]
    fn lease_renew_and_expire_broadcast_release() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);
        let c1_id = c1.peer_id().unwrap();

        c1.request_lease("object_1", 100, 10).unwrap();
        let events = host.poll(10).unwrap();
        assert!(events
            .iter()
            .any(|event| matches!(event, HostEvent::LeaseGranted { .. })));
        let _ = c1.poll(10).unwrap();
        let _ = c2.poll(10).unwrap();
        assert_eq!(host.lease_holder("object_1", 10), Some(c1_id));
        let info = host.leases(10);
        assert_eq!(info.len(), 1);
        assert_eq!(info[0].expires_at_ms, 110);
        assert_eq!(info[0].remaining_ms, 100);

        c1.request_lease("object_1", 200, 80).unwrap();
        let events = host.poll(80).unwrap();
        assert!(events.iter().any(|event| matches!(
            event,
            HostEvent::LeaseGranted { key, holder, ttl_ms }
                if key == "object_1" && *holder == c1_id && *ttl_ms == 200
        )));
        let c1_events = c1.poll(80).unwrap();
        assert!(c1_events.iter().any(
            |event| matches!(event, ClientEvent::LeaseGranted { ttl_ms, .. } if *ttl_ms == 200)
        ));
        let _ = c2.poll(80).unwrap();
        assert_eq!(host.lease_holder("object_1", 80), Some(c1_id));
        assert_eq!(host.leases(80)[0].expires_at_ms, 280);

        let events = host.poll(279).unwrap();
        assert!(!events
            .iter()
            .any(|event| matches!(event, HostEvent::LeaseReleased { .. })));
        assert_eq!(host.lease_holder("object_1", 279), Some(c1_id));

        let events = host.poll(280).unwrap();
        assert!(events.iter().any(|event| matches!(
            event,
            HostEvent::LeaseReleased { key, holder }
                if key == "object_1" && *holder == c1_id
        )));
        assert_eq!(host.lease_holder("object_1", 280), None);
        assert!(host.leases(280).is_empty());
        let c1_events = c1.poll(280).unwrap();
        assert!(c1_events.iter().any(|event| matches!(
            event,
            ClientEvent::LeaseReleased { key } if key == "object_1"
        )));
        let c2_events = c2.poll(280).unwrap();
        assert!(c2_events.iter().any(|event| matches!(
            event,
            ClientEvent::LeaseReleased { key } if key == "object_1"
        )));
        assert_eq!(c1.lease_holder("object_1"), None);
        assert_eq!(c2.lease_holder("object_1"), None);

        // After expiry the key is free again.
        c2.request_lease("object_1", 100, 281).unwrap();
        let events = host.poll(281).unwrap();
        assert!(events.iter().any(|event| matches!(
            event,
            HostEvent::LeaseGranted { key, holder, .. }
                if key == "object_1" && *holder == c2.peer_id().unwrap()
        )));
        assert_eq!(host.lease_holder("object_1", 281), c2.peer_id());
    }

    #[test]
    fn lease_owner_release_and_foreign_release_rejected() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);
        let c1_id = c1.peer_id().unwrap();

        c1.request_lease("crate_1", 1_000, 10).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2], 10);
        assert_eq!(host.lease_holder("crate_1", 10), Some(c1_id));

        c2.release_lease("crate_1", 20).unwrap();
        let events = host.poll(20).unwrap();
        assert!(events.iter().any(|event| matches!(
            event,
            HostEvent::LeaseDenied { key, holder }
                if key == "crate_1" && *holder == c1_id
        )));
        assert_eq!(host.lease_holder("crate_1", 20), Some(c1_id));
        let c2_events = c2.poll(20).unwrap();
        assert!(c2_events.iter().any(|event| matches!(
            event,
            ClientEvent::LeaseDenied { key, holder }
                if key == "crate_1" && *holder == c1_id
        )));
        let c1_events = c1.poll(20).unwrap();
        assert!(!c1_events
            .iter()
            .any(|event| matches!(event, ClientEvent::LeaseReleased { .. })));

        c1.release_lease("crate_1", 30).unwrap();
        let events = host.poll(30).unwrap();
        assert!(events.iter().any(|event| matches!(
            event,
            HostEvent::LeaseReleased { key, holder }
                if key == "crate_1" && *holder == c1_id
        )));
        assert_eq!(host.lease_holder("crate_1", 30), None);
        let c1_events = c1.poll(30).unwrap();
        assert!(c1_events.iter().any(|event| matches!(
            event,
            ClientEvent::LeaseReleased { key } if key == "crate_1"
        )));
        let c2_events = c2.poll(30).unwrap();
        assert!(c2_events.iter().any(|event| matches!(
            event,
            ClientEvent::LeaseReleased { key } if key == "crate_1"
        )));
        assert_eq!(c1.lease_holder("crate_1"), None);
        assert_eq!(c2.lease_holder("crate_1"), None);

        // Releasing an unknown key is a no-op.
        c1.release_lease("missing", 40).unwrap();
        let _ = host.poll(40).unwrap();
    }

    #[test]
    fn lease_late_join_leave_and_timeout_release() {
        let net = InMemoryNetwork::new();
        let cfg = CollabHostConfig {
            timeout_ms: 100,
            heartbeat_interval_ms: 1_000,
            ..CollabHostConfig::default()
        };
        let mut host = setup_host(&net, cfg);
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);
        let c1_id = c1.peer_id().unwrap();
        let c2_id = c2.peer_id().unwrap();

        c1.request_lease("crate_1", 5_000, 10).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2], 10);
        assert_eq!(host.lease_holder("crate_1", 10), Some(c1_id));

        let mut late = setup_client(&net, host_addr, "late", PeerRole::Editor, 20);
        let _ = host.poll(20).unwrap();
        let late_events = late.poll(20).unwrap();
        assert!(late_events
            .iter()
            .any(|event| matches!(event, ClientEvent::Connected { .. })));
        assert!(late_events.iter().any(|event| matches!(
            event,
            ClientEvent::LeaseGranted { key, holder, .. }
                if key == "crate_1" && *holder == c1_id
        )));
        assert_eq!(late.lease_holder("crate_1"), Some(c1_id));
        let _ = c1.poll(20).unwrap();
        let _ = c2.poll(20).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2, &mut late], 20);

        // Explicit leave releases leases of the leaving peer.
        let leave = CollabMessage::Leave { peer_id: c1_id };
        c1.transport
            .send_datagram(host_addr, &encode_message(&leave).unwrap())
            .unwrap();
        let host_events = host.poll(30).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::LeaseReleased { key, holder }
                if key == "crate_1" && *holder == c1_id
        )));
        assert!(host_events
            .iter()
            .any(|event| matches!(event, HostEvent::PeerLeft { .. })));
        assert_eq!(host.lease_holder("crate_1", 30), None);
        let late_events = late.poll(30).unwrap();
        assert!(late_events.iter().any(|event| matches!(
            event,
            ClientEvent::LeaseReleased { key } if key == "crate_1"
        )));
        assert_eq!(late.lease_holder("crate_1"), None);

        // Timeout releases leases and broadcasts release to remaining peers.
        c2.request_lease("crate_2", 5_000, 40).unwrap();
        pump(&mut host, &mut [&mut c2, &mut late], 40);
        assert_eq!(host.lease_holder("crate_2", 40), Some(c2_id));
        assert_eq!(late.lease_holder("crate_2"), Some(c2_id));

        let hb = CollabMessage::Heartbeat {
            peer_id: late.peer_id().unwrap(),
        };
        late.transport
            .send_datagram(host_addr, &encode_message(&hb).unwrap())
            .unwrap();
        let host_events = host.poll(150).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::PeerLeft { peer_id, reason }
                if *peer_id == c2_id && reason == "timeout"
        )));
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::LeaseReleased { key, holder }
                if key == "crate_2" && *holder == c2_id
        )));
        assert_eq!(host.lease_holder("crate_2", 150), None);
        let late_events = late.poll(150).unwrap();
        assert!(late_events.iter().any(|event| matches!(
            event,
            ClientEvent::LeaseReleased { key } if key == "crate_2"
        )));
        assert_eq!(late.lease_holder("crate_2"), None);
        assert!(late.is_connected());
    }

    #[test]
    fn preview_relay_requires_live_owner() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);
        let c1_id = c1.peer_id().unwrap();
        let initial_snapshot = host.snapshot();

        // Preview without a lease is rejected and never relayed.
        c2.send_preview("crate_1", 1, b"no-lease").unwrap();
        let host_events = host.poll(5).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::Rejected {
                reason: CollabError::PermissionDenied { action, .. },
                ..
            } if *action == "preview"
        )));
        let c2_events = c2.poll(5).unwrap();
        assert!(c2_events.iter().any(|event| matches!(
            event,
            ClientEvent::Rejected {
                code: RejectCode::PermissionDenied,
                ..
            }
        )));
        assert!(c1.poll(5).unwrap().is_empty());

        c1.request_lease("crate_1", 1_000, 10).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2], 10);
        assert_eq!(host.lease_holder("crate_1", 10), Some(c1_id));

        c1.send_preview("crate_1", 1, b"preview-1").unwrap();
        let host_events = host.poll(20).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::Preview { key, from, seq, payload }
                if key == "crate_1" && *from == c1_id && *seq == 1 && payload == b"preview-1"
        )));
        assert!(c1
            .poll(20)
            .unwrap()
            .iter()
            .all(|event| !matches!(event, ClientEvent::Preview { .. })));
        let c2_events = c2.poll(20).unwrap();
        assert!(c2_events.iter().any(|event| matches!(
            event,
            ClientEvent::Preview { key, from, seq, payload }
                if key == "crate_1" && *from == c1_id && *seq == 1 && payload == b"preview-1"
        )));
        assert_eq!(host.revision(), Revision::ZERO);
        assert_eq!(c1.revision(), Revision::ZERO);
        assert_eq!(c2.revision(), Revision::ZERO);
        assert_eq!(host.snapshot(), initial_snapshot);
        assert_eq!(c1.snapshot().unwrap(), initial_snapshot);
        assert_eq!(c2.snapshot().unwrap(), initial_snapshot);
        assert!(!host_events
            .iter()
            .any(|event| matches!(event, HostEvent::Committed { .. })));

        // Non-owner preview is rejected and not relayed.
        c2.send_preview("crate_1", 2, b"forged").unwrap();
        let host_events = host.poll(30).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::Rejected {
                reason: CollabError::PermissionDenied { action, .. },
                ..
            } if *action == "preview"
        )));
        assert!(!host_events
            .iter()
            .any(|event| matches!(event, HostEvent::Preview { .. })));
        let c2_events = c2.poll(30).unwrap();
        assert!(c2_events.iter().any(|event| matches!(
            event,
            ClientEvent::Rejected {
                code: RejectCode::PermissionDenied,
                ..
            }
        )));
        assert!(!c1
            .poll(30)
            .unwrap()
            .iter()
            .any(|event| matches!(event, ClientEvent::Preview { .. })));
    }

    #[test]
    fn preview_seq_and_payload_limits() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);
        let initial_snapshot = host.snapshot();
        c1.request_lease("crate_1", 1_000, 10).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2], 10);
        c1.send_preview("crate_1", 1, b"first").unwrap();
        let _ = host.poll(20).unwrap();
        let _ = c1.poll(20).unwrap();
        let _ = c2.poll(20).unwrap();

        // Duplicate/out-of-order seq is rejected; increasing seq is relayed.
        c1.send_preview("crate_1", 1, b"dup").unwrap();
        let host_events = host.poll(30).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::Rejected {
                reason: CollabError::InvalidPacket(_),
                ..
            }
        )));
        assert!(!host_events
            .iter()
            .any(|event| matches!(event, HostEvent::Preview { .. })));
        let c2_events = c2.poll(30).unwrap();
        assert!(!c2_events
            .iter()
            .any(|event| matches!(event, ClientEvent::Preview { .. })));
        let _ = c1.poll(30).unwrap();
        c1.send_preview("crate_1", 2, b"preview-2").unwrap();
        let _ = host.poll(40).unwrap();
        let c2_events = c2.poll(40).unwrap();
        assert!(c2_events.iter().any(|event| matches!(
            event,
            ClientEvent::Preview { seq, payload, .. }
                if *seq == 2 && payload == b"preview-2"
        )));

        // Local limits reject oversized payloads and bad keys.
        let oversized = vec![0_u8; MAX_PREVIEW_BYTES + 1];
        assert!(matches!(
            c1.send_preview("crate_1", 3, &oversized),
            Err(CollabError::LimitExceeded(_))
        ));
        assert!(matches!(
            c1.send_preview("", 3, b"x"),
            Err(CollabError::InvalidPacket(_))
        ));
        assert!(matches!(
            c1.send_preview("bad\0key", 3, b"x"),
            Err(CollabError::InvalidPacket(_))
        ));
        let max_payload = vec![7_u8; MAX_PREVIEW_BYTES];
        c1.send_preview("crate_1", 3, &max_payload).unwrap();
        let host_events = host.poll(50).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::Preview { seq, payload, .. }
                if *seq == 3 && payload.len() == MAX_PREVIEW_BYTES
        )));
        let _ = c1.poll(50).unwrap();
        let _ = c2.poll(50).unwrap();
        assert_eq!(host.revision(), Revision::ZERO);
        assert_eq!(host.snapshot(), initial_snapshot);
    }

    #[test]
    fn host_local_lease_competes_with_guests() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);

        let outcome = host.acquire_local_lease("crate_1", 500, 10).unwrap();
        match outcome {
            LeaseOutcome::Granted(info) => {
                assert_eq!(info.key, "crate_1");
                assert_eq!(info.holder, PeerId::HOST);
                assert_eq!(info.expires_at_ms, 510);
                assert_eq!(info.remaining_ms, 500);
            }
            LeaseOutcome::Denied { .. } => panic!("host lease must be granted"),
        }
        let _ = host.poll(10).unwrap();
        let c1_events = c1.poll(10).unwrap();
        assert!(c1_events.iter().any(|event| matches!(
            event,
            ClientEvent::LeaseGranted { key, holder, .. }
                if key == "crate_1" && *holder == PeerId::HOST
        )));
        let _ = c2.poll(10).unwrap();
        assert_eq!(c1.lease_holder("crate_1"), Some(PeerId::HOST));
        assert_eq!(c2.lease_holder("crate_1"), Some(PeerId::HOST));

        // Guest request for the host-owned lease is denied.
        c1.request_lease("crate_1", 500, 20).unwrap();
        let host_events = host.poll(20).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::LeaseDenied { key, holder }
                if key == "crate_1" && *holder == PeerId::HOST
        )));
        let c1_events = c1.poll(20).unwrap();
        assert!(c1_events.iter().any(|event| matches!(
            event,
            ClientEvent::LeaseDenied { key, holder }
                if key == "crate_1" && *holder == PeerId::HOST
        )));
        assert_eq!(host.lease_holder("crate_1", 20), Some(PeerId::HOST));

        // Guest lease is not releasable by the host local API.
        c2.request_lease("crate_2", 500, 30).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2], 30);
        assert_eq!(host.lease_holder("crate_2", 30), c2.peer_id());
        assert!(!host.release_local_lease("crate_2", 30).unwrap());
        assert_eq!(host.lease_holder("crate_2", 30), c2.peer_id());

        // Host release broadcasts release; guest can then acquire the key.
        assert!(host.release_local_lease("crate_1", 40).unwrap());
        let host_events = host.poll(40).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::LeaseReleased { key, holder }
                if key == "crate_1" && *holder == PeerId::HOST
        )));
        let c1_events = c1.poll(40).unwrap();
        assert!(c1_events.iter().any(|event| matches!(
            event,
            ClientEvent::LeaseReleased { key } if key == "crate_1"
        )));
        assert_eq!(host.lease_holder("crate_1", 40), None);
        let _ = c2.poll(40).unwrap();

        c1.request_lease("crate_1", 500, 50).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2], 50);
        assert_eq!(host.lease_holder("crate_1", 50), c1.peer_id());
        assert!(matches!(
            host.acquire_local_lease("crate_1", 500, 60).unwrap(),
            LeaseOutcome::Denied { holder } if holder == c1.peer_id().unwrap()
        ));
        assert_eq!(host.lease_holder("crate_1", 60), c1.peer_id());
    }

    #[test]
    fn host_local_preview_reaches_all_guests() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);
        let _ = host.acquire_local_lease("crate_1", 500, 10).unwrap();
        let _ = host.poll(10).unwrap();
        let _ = c1.poll(10).unwrap();
        let _ = c2.poll(10).unwrap();

        // Host preview reaches all guests with from=HOST and is not revisioned.
        host.send_local_preview("crate_1", 1, b"host-preview", 20)
            .unwrap();
        let host_events = host.poll(20).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::Preview { key, from, seq, payload }
                if key == "crate_1"
                    && *from == PeerId::HOST
                    && *seq == 1
                    && payload == b"host-preview"
        )));
        for client in [&mut c1, &mut c2] {
            let events = client.poll(20).unwrap();
            assert!(events.iter().any(|event| matches!(
                event,
                ClientEvent::Preview { key, from, seq, payload }
                    if key == "crate_1"
                        && *from == PeerId::HOST
                        && *seq == 1
                        && payload == b"host-preview"
            )));
            assert_eq!(client.revision(), Revision::ZERO);
        }
        assert_eq!(host.revision(), Revision::ZERO);
        assert!(matches!(
            host.send_local_preview("crate_1", 2, &vec![0_u8; MAX_PREVIEW_BYTES + 1], 20),
            Err(CollabError::LimitExceeded(_))
        ));

        // Guest cannot release by previewing or releasing a host lease.
        c1.send_preview("crate_1", 2, b"nope").unwrap();
        let host_events = host.poll(30).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::Rejected {
                reason: CollabError::PermissionDenied { action, .. },
                ..
            } if *action == "preview"
        )));
        let _ = c1.poll(30).unwrap();
        let _ = c2.poll(30).unwrap();
        c1.release_lease("crate_1", 40).unwrap();
        let host_events = host.poll(40).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::LeaseDenied { key, holder }
                if key == "crate_1" && *holder == PeerId::HOST
        )));
        assert_eq!(host.lease_holder("crate_1", 40), Some(PeerId::HOST));
        let c1_events = c1.poll(40).unwrap();
        assert!(c1_events.iter().any(|event| matches!(
            event,
            ClientEvent::LeaseDenied { key, holder }
                if key == "crate_1" && *holder == PeerId::HOST
        )));
        let _ = c2.poll(40).unwrap();
    }

    #[test]
    fn lease_limits_and_validation_errors() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();

        assert!(matches!(
            host.acquire_local_lease("", 100, 0),
            Err(CollabError::InvalidPacket(_))
        ));
        assert!(matches!(
            host.acquire_local_lease("bad\0key", 100, 0),
            Err(CollabError::InvalidPacket(_))
        ));
        let long_key = "k".repeat(MAX_LEASE_KEY_BYTES + 1);
        assert!(matches!(
            host.acquire_local_lease(&long_key, 100, 0),
            Err(CollabError::LimitExceeded(_))
        ));
        for ttl in [0, MAX_LEASE_TTL_MS + 1] {
            assert!(matches!(
                host.acquire_local_lease("k", ttl, 0),
                Err(CollabError::LimitExceeded(_))
            ));
        }
        assert!(matches!(
            host.acquire_local_lease("k", 10_000, 100),
            Ok(LeaseOutcome::Granted(_))
        ));
        assert!(host.release_local_lease("k", 100).unwrap());

        // Fill local lease table to its limit before clients join.
        for index in 0..MAX_LEASES {
            let key = format!("local_{index}");
            assert!(matches!(
                host.acquire_local_lease(&key, 10_000, 0).unwrap(),
                LeaseOutcome::Granted(_)
            ));
        }
        assert_eq!(host.leases(0).len(), MAX_LEASES);
        assert!(matches!(
            host.acquire_local_lease("overflow", 100, 0),
            Err(CollabError::LimitExceeded(_))
        ));

        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut viewer = setup_client(&net, host_addr, "watcher", PeerRole::Viewer, 0);
        pump(&mut host, &mut [&mut c1, &mut viewer], 0);
        for ttl in [0, MAX_LEASE_TTL_MS + 1] {
            assert!(matches!(
                c1.request_lease("k", ttl, 0),
                Err(CollabError::LimitExceeded(_))
            ));
        }
        assert!(matches!(
            c1.request_lease("", 100, 0),
            Err(CollabError::InvalidPacket(_))
        ));
        assert!(matches!(
            viewer.request_lease("k", 100, 0),
            Err(CollabError::PermissionDenied { .. })
        ));
        c1.request_lease("guest_overflow", 100, 10).unwrap();
        let host_events = host.poll(10).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::Rejected {
                reason: CollabError::LimitExceeded(_),
                ..
            }
        )));
        let c1_events = c1.poll(10).unwrap();
        assert!(c1_events.iter().any(|event| matches!(
            event,
            ClientEvent::Rejected {
                code: RejectCode::LimitExceeded,
                ..
            }
        )));
        assert!(host.acquire_local_lease("local_0", 10_000, 10).is_ok());
        assert!(host.release_local_lease("local_0", 10).unwrap());
        assert!(matches!(
            host.acquire_local_lease("overflow", 100, 10),
            Ok(LeaseOutcome::Granted(_))
        ));
        let _ = host.poll(10).unwrap();
        let _ = c1.poll(10).unwrap();
        let _ = viewer.poll(10).unwrap();
    }

    #[test]
    fn lease_preview_bad_packets_rejected() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut viewer = setup_client(&net, host_addr, "watcher", PeerRole::Viewer, 0);
        pump(&mut host, &mut [&mut c1, &mut viewer], 0);
        let c1_id = c1.peer_id().unwrap();

        // Viewer lease packet forged directly through the wire.
        let viewer_payload = {
            let mut payload = raw_lease_key_payload("crate_1");
            payload.extend_from_slice(&100_u64.to_le_bytes());
            payload
        };
        let forged_viewer = raw_packet_with_version(
            COLLAB_VERSION,
            MessageKind::LeaseRequest.code(),
            &viewer_payload,
        );
        net.inject(viewer.local_addr().unwrap(), host_addr, forged_viewer)
            .unwrap();
        let host_events = host.poll(20).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::Rejected {
                reason: CollabError::PermissionDenied { action, .. },
                ..
            } if *action == "lease"
        )));
        assert_eq!(host.lease_holder("crate_1", 20), None);
        let _ = viewer.poll(20).unwrap();

        // Old protocol version and malformed lease/preview packets are rejected.
        let old_version =
            raw_packet_with_version(1, MessageKind::LeaseRequest.code(), &viewer_payload);
        net.inject(c1.local_addr().unwrap(), host_addr, old_version)
            .unwrap();
        let truncated =
            raw_packet_with_version(COLLAB_VERSION, MessageKind::Preview.code(), &[0, 1, b'k']);
        net.inject(c1.local_addr().unwrap(), host_addr, truncated)
            .unwrap();
        let mut trailing_payload = raw_lease_key_payload("k");
        trailing_payload.extend_from_slice(&100_u64.to_le_bytes());
        trailing_payload.extend_from_slice(&0_u32.to_le_bytes());
        let trailing = raw_packet_with_version(
            COLLAB_VERSION,
            MessageKind::LeaseRequest.code(),
            &trailing_payload,
        );
        net.inject(c1.local_addr().unwrap(), host_addr, trailing)
            .unwrap();
        // Oversized preview payload declaration is rejected before allocation.
        let mut oversized_preview = raw_lease_key_payload("k");
        oversized_preview.extend_from_slice(&1_u32.to_le_bytes());
        oversized_preview
            .extend_from_slice(&u32::try_from(MAX_PREVIEW_BYTES + 1).unwrap().to_le_bytes());
        let oversized_packet = raw_packet_with_version(
            COLLAB_VERSION,
            MessageKind::Preview.code(),
            &oversized_preview,
        );
        net.inject(c1.local_addr().unwrap(), host_addr, oversized_packet)
            .unwrap();
        let host_events = host.poll(30).unwrap();
        assert!(host_events
            .iter()
            .any(|event| matches!(event, HostEvent::Rejected { .. })));

        // Host remains healthy and can still grant a lease to the editor.
        c1.request_lease("ok_key", 100, 40).unwrap();
        let host_events = host.poll(40).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::LeaseGranted { key, holder, .. }
                if key == "ok_key" && *holder == c1_id
        )));
        let _ = c1.poll(40).unwrap();
        let _ = viewer.poll(40).unwrap();
    }

    #[test]
    fn lease_preview_wire_roundtrip_and_strict_limits() {
        let messages = vec![
            CollabMessage::LeaseRequest(LeaseRequest {
                key: "crate_1".into(),
                ttl_ms: 500,
            }),
            CollabMessage::LeaseGranted(LeaseGranted {
                key: "crate_1".into(),
                holder: PeerId(2),
                ttl_ms: 500,
            }),
            CollabMessage::LeaseDenied(LeaseDenied {
                key: "crate_1".into(),
                holder: PeerId(2),
            }),
            CollabMessage::LeaseRelease(LeaseRelease {
                key: "crate_1".into(),
            }),
            CollabMessage::Preview(Preview {
                key: "crate_1".into(),
                seq: 7,
                payload: b"payload".to_vec(),
            }),
        ];
        for message in messages {
            let bytes = encode_message(&message).unwrap();
            assert_eq!(decode_message(&bytes).unwrap(), message);
        }
        assert!(encode_message(&CollabMessage::LeaseRequest(LeaseRequest {
            key: String::new(),
            ttl_ms: 100,
        }))
        .is_err());
        assert!(encode_message(&CollabMessage::LeaseRequest(LeaseRequest {
            key: "k".into(),
            ttl_ms: 0,
        }))
        .is_err());
        assert!(encode_message(&CollabMessage::Preview(Preview {
            key: "k".into(),
            seq: 1,
            payload: vec![0_u8; MAX_PREVIEW_BYTES + 1],
        }))
        .is_err());
    }

    type LeaseScriptResult = (
        Vec<u8>,
        Revision,
        Vec<LeaseInfo>,
        Vec<LeaseInfo>,
        Vec<LeaseInfo>,
        Vec<HostEvent>,
    );

    #[test]
    fn lease_preview_determinism_and_benchmark_without_instant() {
        fn run_script() -> LeaseScriptResult {
            let net = InMemoryNetwork::new();
            let mut host = setup_host(&net, CollabHostConfig::default());
            let host_addr = host.local_addr().unwrap();
            let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
            let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
            pump(&mut host, &mut [&mut c1, &mut c2], 0);
            let mut scripted_events = Vec::new();
            c1.request_lease("crate_1", 100, 10).unwrap();
            scripted_events.extend(host.poll(10).unwrap());
            let _ = c1.poll(10).unwrap();
            let _ = c2.poll(10).unwrap();
            c2.request_lease("crate_1", 100, 20).unwrap();
            scripted_events.extend(host.poll(20).unwrap());
            let _ = c1.poll(20).unwrap();
            let _ = c2.poll(20).unwrap();
            c2.request_lease("crate_2", 100, 30).unwrap();
            scripted_events.extend(host.poll(30).unwrap());
            let _ = c1.poll(30).unwrap();
            let _ = c2.poll(30).unwrap();
            c1.send_preview("crate_1", 1, b"p1").unwrap();
            scripted_events.extend(host.poll(40).unwrap());
            let _ = c1.poll(40).unwrap();
            let _ = c2.poll(40).unwrap();
            scripted_events.extend(host.poll(131).unwrap());
            let _ = c1.poll(131).unwrap();
            let _ = c2.poll(131).unwrap();
            (
                host.snapshot(),
                host.revision(),
                host.leases(140),
                c1.leases(),
                c2.leases(),
                scripted_events,
            )
        }

        let first = run_script();
        let second = run_script();
        assert_eq!(first, second);

        // Deterministic benchmark-smoke using explicit now_ms, never Instant.
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let mut checksum = 0_usize;
        for index in 0..200_u64 {
            let now_ms = index * 10;
            let key = format!("bench_{}", index % 4);
            if index % 4 == 0 {
                let _ = host.release_local_lease(&key, now_ms).unwrap();
            }
            let outcome = host.acquire_local_lease(&key, 5_000, now_ms).unwrap();
            match outcome {
                LeaseOutcome::Granted(info) => {
                    checksum = checksum.wrapping_add(info.key.len());
                    checksum = checksum.wrapping_add(info.remaining_ms as usize);
                }
                LeaseOutcome::Denied { .. } => {
                    checksum = checksum.wrapping_add(1);
                }
            }
            host.send_local_preview(
                &key,
                u32::try_from(index).unwrap(),
                b"bench-preview",
                now_ms,
            )
            .unwrap();
            let events = host.poll(now_ms).unwrap();
            checksum = checksum.wrapping_add(events.len());
        }
        assert!(checksum > 0);
        assert_eq!(host.revision(), Revision::ZERO);
        assert!(host.snapshot().is_empty());
    }

    fn large_kv_doc(tag: &str, keys: usize, value_len: usize) -> KvDoc {
        let mut map = BTreeMap::new();
        for index in 0..keys {
            let key = format!("{tag}_{index:04}");
            let pattern = format!("{tag}:{index:04}:");
            let mut value = String::with_capacity(value_len + pattern.len());
            while value.len() < value_len {
                value.push_str(&pattern);
            }
            value.truncate(value_len);
            map.insert(key, value);
        }
        KvDoc { map }
    }

    fn setup_host_with_doc(
        net: &InMemoryNetwork,
        doc: KvDoc,
        cfg: CollabHostConfig,
    ) -> CollabHost<InMemoryTransport, KvDoc> {
        let transport = net.endpoint(0).unwrap();
        CollabHost::new(transport, doc, cfg).unwrap()
    }

    fn setup_client_with_timeout(
        net: &InMemoryNetwork,
        host_addr: SocketAddr,
        name: &str,
        role: PeerRole,
        timeout_ms: u64,
        now_ms: u64,
    ) -> CollabClient<InMemoryTransport, KvDoc> {
        let transport = net.endpoint(0).unwrap();
        let cfg = CollabClientConfig {
            name: name.to_owned(),
            requested_role: role,
            timeout_ms,
            heartbeat_interval_ms: DEFAULT_HEARTBEAT_INTERVAL_MS,
        };
        CollabClient::connect(transport, host_addr, cfg, now_ms).unwrap()
    }

    fn inject_message(
        net: &InMemoryNetwork,
        source: SocketAddr,
        destination: SocketAddr,
        message: &CollabMessage,
    ) {
        net.inject(source, destination, encode_message(message).unwrap())
            .unwrap();
    }

    fn assert_client_replace_applied(
        client: &CollabClient<InMemoryTransport, KvDoc>,
        events: &[ClientEvent],
        snapshot: &[u8],
        revision: Revision,
    ) {
        for key in ["crate_1", "crate_2", "host_obj"] {
            assert!(events.iter().any(|event| matches!(
                event,
                ClientEvent::LeaseReleased { key: released } if released == key
            )));
        }
        assert!(events.iter().any(|event| matches!(
            event,
            ClientEvent::Resynced { revision: got } if *got == revision
        )));
        assert_eq!(client.revision(), revision);
        assert_eq!(client.snapshot().unwrap(), snapshot);
        assert!(client.leases().is_empty());
    }

    #[test]
    fn chunked_snapshot_join_late_join_resync_converge() {
        let net = InMemoryNetwork::new();
        let initial_doc = large_kv_doc("init", 32, 4096);
        let initial_snapshot = initial_doc.snapshot();
        assert!(initial_snapshot.len() > MAX_INLINE_SNAPSHOT_BYTES);
        assert!(initial_snapshot.len() <= MAX_SNAPSHOT_BYTES);
        let mut host = setup_host_with_doc(&net, initial_doc, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);
        assert!(c1.is_connected());
        assert!(c2.is_connected());
        assert_eq!(c1.snapshot().unwrap(), initial_snapshot);
        assert_eq!(c2.snapshot().unwrap(), initial_snapshot);
        assert_eq!(host.revision(), Revision::ZERO);
        assert!(host.stats().snapshot_chunks_sent > 0);
        assert!(c1.stats().snapshot_chunks_received > 0);
        assert_eq!(c1.stats().snapshot_transfers_completed, 1);
        assert_eq!(c2.stats().snapshot_transfers_completed, 1);

        c1.send_edit(b"SET edit1=1", 10).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2], 10);
        assert_eq!(host.revision(), Revision(1));
        assert_eq!(c2.revision(), Revision(1));
        assert_eq!(c2.document().unwrap().get("edit1"), Some("1"));
        assert_eq!(host.snapshot(), c1.snapshot().unwrap());
        assert_eq!(host.snapshot(), c2.snapshot().unwrap());

        let mut c3 = setup_client(&net, host_addr, "late", PeerRole::Editor, 20);
        pump(&mut host, &mut [&mut c1, &mut c2, &mut c3], 20);
        assert!(c3.is_connected());
        assert_eq!(c3.revision(), Revision(1));
        assert_eq!(c3.snapshot().unwrap(), host.snapshot());

        c2.request_resync(30).unwrap();
        let mut c2_events = Vec::new();
        for _ in 0..8 {
            let _ = host.poll(30).unwrap();
            c2_events.extend(c2.poll(30).unwrap());
            let _ = c1.poll(30).unwrap();
            let _ = c3.poll(30).unwrap();
            let _ = host.poll(30).unwrap();
        }
        assert!(c2_events.iter().any(
            |event| matches!(event, ClientEvent::Resynced { revision } if *revision == Revision(1))
        ));
        assert_eq!(c2.snapshot().unwrap(), host.snapshot());
        assert_eq!(c2.revision(), Revision(1));
    }

    #[test]
    fn chunked_snapshot_replace_document_clears_leases_and_continues() {
        let net = InMemoryNetwork::new();
        let initial_doc = large_kv_doc("init", 32, 4096);
        let initial_snapshot = initial_doc.snapshot();
        let mut host = setup_host_with_doc(&net, initial_doc, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);

        c1.request_lease("crate_1", 5_000, 40).unwrap();
        c2.request_lease("crate_2", 5_000, 40).unwrap();
        assert!(matches!(
            host.acquire_local_lease("host_obj", 5_000, 40).unwrap(),
            LeaseOutcome::Granted(_)
        ));
        pump(&mut host, &mut [&mut c1, &mut c2], 40);
        assert_eq!(
            host.lease_holder("crate_1", 40),
            Some(c1.peer_id().unwrap())
        );
        assert_eq!(
            host.lease_holder("crate_2", 40),
            Some(c2.peer_id().unwrap())
        );
        assert_eq!(host.lease_holder("host_obj", 40), Some(PeerId::HOST));

        let new_doc = large_kv_doc("next", 36, 4096);
        let new_snapshot = new_doc.snapshot();
        assert!(new_snapshot.len() > MAX_INLINE_SNAPSHOT_BYTES);
        assert_ne!(new_snapshot, initial_snapshot);
        let revision = host.replace_document(new_doc, 50).unwrap();
        assert_eq!(revision, Revision(1));
        assert_eq!(host.snapshot(), new_snapshot);
        assert!(host.leases(50).is_empty());
        let host_events = host.poll(50).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::DocumentReplaced {
                revision,
                snapshot_len
            } if *revision == Revision(1) && *snapshot_len == new_snapshot.len()
        )));
        for key in ["crate_1", "crate_2", "host_obj"] {
            assert!(host_events.iter().any(|event| matches!(
                event,
                HostEvent::LeaseReleased { key: released, .. } if released == key
            )));
        }

        let mut ev1 = Vec::new();
        let mut ev2 = Vec::new();
        for _ in 0..8 {
            let _ = host.poll(50).unwrap();
            ev1.extend(c1.poll(50).unwrap());
            ev2.extend(c2.poll(50).unwrap());
            let _ = host.poll(50).unwrap();
        }
        assert_client_replace_applied(&c1, &ev1, &new_snapshot, Revision(1));
        assert_client_replace_applied(&c2, &ev2, &new_snapshot, Revision(1));
        assert!(host.leases(50).is_empty());

        c2.send_edit(b"SET after=2", 60).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2], 60);
        assert_eq!(host.revision(), Revision(2));
        assert_eq!(c1.revision(), Revision(2));
        assert_eq!(host.document().get("after"), Some("2"));
        assert!(host.document().get("next_0000").is_some());
        assert_eq!(host.snapshot(), c1.snapshot().unwrap());

        let mut c3 = setup_client(&net, host_addr, "late", PeerRole::Editor, 70);
        pump(&mut host, &mut [&mut c1, &mut c2, &mut c3], 70);
        assert!(c3.is_connected());
        assert_eq!(c3.revision(), Revision(2));
        assert_eq!(c3.snapshot().unwrap(), host.snapshot());
    }

    struct LossyTransport {
        inner: InMemoryTransport,
        drop_chunks: BTreeMap<u16, u32>,
        duplicate_chunks: BTreeMap<u16, u32>,
        reorder_index: Option<u16>,
        reordered: bool,
        held: Option<Vec<u8>>,
        drop_end: u32,
        drop_nack: u32,
    }

    impl LossyTransport {
        fn new(inner: InMemoryTransport) -> Self {
            Self {
                inner,
                drop_chunks: BTreeMap::new(),
                duplicate_chunks: BTreeMap::new(),
                reorder_index: None,
                reordered: false,
                held: None,
                drop_end: 0,
                drop_nack: 0,
            }
        }

        fn drop_chunk_once(&mut self, index: u16) {
            self.drop_chunks.insert(index, 1);
        }

        fn duplicate_chunk_once(&mut self, index: u16) {
            self.duplicate_chunks.insert(index, 1);
        }

        fn reorder_chunk_once(&mut self, index: u16) {
            self.reorder_index = Some(index);
        }

        fn send_inner(
            &mut self,
            destination: SocketAddr,
            data: &[u8],
        ) -> Result<(), crate::net::NetError> {
            self.inner.send_datagram(destination, data)
        }

        fn flush_held(&mut self, destination: SocketAddr) -> Result<(), crate::net::NetError> {
            if let Some(packet) = self.held.take() {
                self.inner.send_datagram(destination, &packet)?;
            }
            Ok(())
        }
    }

    impl NetTransport for LossyTransport {
        fn local_addr(&self) -> Result<SocketAddr, crate::net::NetError> {
            self.inner.local_addr()
        }

        fn send_datagram(
            &mut self,
            destination: SocketAddr,
            data: &[u8],
        ) -> Result<(), crate::net::NetError> {
            let message = decode_message(data).ok();
            match message {
                Some(CollabMessage::SnapshotChunk { index, .. }) => {
                    if let Some(count) = self.drop_chunks.get_mut(&index) {
                        if *count > 0 {
                            *count -= 1;
                            return Ok(());
                        }
                    }
                    if self.reorder_index == Some(index) && !self.reordered {
                        self.reordered = true;
                        self.held = Some(data.to_vec());
                        return Ok(());
                    }
                    let mut duplicate = false;
                    if let Some(count) = self.duplicate_chunks.get_mut(&index) {
                        if *count > 0 {
                            *count -= 1;
                            duplicate = true;
                        }
                    }
                    self.send_inner(destination, data)?;
                    if duplicate {
                        self.send_inner(destination, data)?;
                    }
                    self.flush_held(destination)
                }
                Some(CollabMessage::SnapshotEnd { .. }) => {
                    if self.drop_end > 0 {
                        self.drop_end -= 1;
                        return Ok(());
                    }
                    self.send_inner(destination, data)?;
                    self.flush_held(destination)
                }
                Some(CollabMessage::SnapshotNack { .. }) => {
                    if self.drop_nack > 0 {
                        self.drop_nack -= 1;
                        return Ok(());
                    }
                    self.send_inner(destination, data)?;
                    self.flush_held(destination)
                }
                _ => {
                    self.send_inner(destination, data)?;
                    self.flush_held(destination)
                }
            }
        }

        fn recv_datagram(
            &mut self,
            buffer: &mut [u8],
        ) -> Result<Option<(usize, SocketAddr)>, crate::net::NetError> {
            self.inner.recv_datagram(buffer)
        }

        fn poll(&mut self) -> Result<(), crate::net::NetError> {
            self.inner.poll()
        }
    }

    #[test]
    fn chunked_snapshot_lossy_duplicate_reordered_nack_recovers() {
        let net = InMemoryNetwork::new();
        let mut host_transport = LossyTransport::new(net.endpoint(0).unwrap());
        host_transport.drop_chunk_once(2);
        host_transport.drop_chunk_once(7);
        host_transport.duplicate_chunk_once(1);
        host_transport.reorder_chunk_once(3);
        host_transport.drop_end = 1;
        let mut host =
            CollabHost::new(host_transport, KvDoc::new(), CollabHostConfig::default()).unwrap();
        let host_addr = host.local_addr().unwrap();
        let mut client_transport = LossyTransport::new(net.endpoint(0).unwrap());
        client_transport.drop_nack = 1;
        let client_cfg = CollabClientConfig {
            name: "lossy".to_owned(),
            requested_role: PeerRole::Editor,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            heartbeat_interval_ms: DEFAULT_HEARTBEAT_INTERVAL_MS,
        };
        let mut client: CollabClient<LossyTransport, KvDoc> =
            CollabClient::connect(client_transport, host_addr, client_cfg, 0).unwrap();
        for _ in 0..8 {
            let _ = host.poll(0).unwrap();
            let _ = client.poll(0).unwrap();
            let _ = host.poll(0).unwrap();
        }
        assert!(client.is_connected());
        let old_snapshot = host.snapshot();
        let old_revision = host.revision();

        let new_doc = large_kv_doc("lossy", 32, 4096);
        let new_snapshot = new_doc.snapshot();
        assert!(new_snapshot.len() > MAX_INLINE_SNAPSHOT_BYTES);
        let chunk_count = usize::from(
            u16::try_from(
                (new_snapshot.len() + usize::from(DEFAULT_SNAPSHOT_CHUNK_SIZE) - 1)
                    / usize::from(DEFAULT_SNAPSHOT_CHUNK_SIZE),
            )
            .unwrap(),
        );
        let base_rev = host.replace_document(new_doc, 100).unwrap();
        assert_eq!(base_rev, Revision(1));
        assert_eq!(host.revision(), Revision(1));

        // First poll receives partial/reordered/duplicated chunks; the old
        // document remains authoritative until the transfer completes.
        let early_events = client.poll(100).unwrap();
        assert_eq!(client.revision(), old_revision);
        assert_eq!(client.snapshot().unwrap(), old_snapshot);
        assert!(!early_events
            .iter()
            .any(|event| matches!(event, ClientEvent::Resynced { .. })));

        let mut now_ms = 100_u64;
        let mut converged = false;
        let mut resynced = false;
        for _ in 0..40 {
            now_ms += 100;
            let _ = host.poll(now_ms).unwrap();
            for event in client.poll(now_ms).unwrap() {
                if matches!(event, ClientEvent::Resynced { revision } if revision == Revision(1)) {
                    resynced = true;
                }
            }
            let _ = host.poll(now_ms).unwrap();
            if client.revision() == Revision(1) && client.snapshot().unwrap() == host.snapshot() {
                converged = true;
                break;
            }
        }
        assert!(converged, "lossy transfer did not converge");
        assert!(resynced, "Resynced event missing after retry");
        assert_eq!(client.snapshot().unwrap(), new_snapshot);
        assert_eq!(client.revision(), Revision(1));
        assert!(host.stats().snapshot_chunks_sent > chunk_count as u64);
        assert_eq!(client.stats().snapshot_transfers_completed, 1);
        assert!(client.stats().snapshot_chunks_received >= chunk_count as u64);
        assert_eq!(host.stats().snapshot_transfers_failed, 0);
    }

    #[test]
    fn chunked_snapshot_corrupt_and_bad_chunks_do_not_corrupt() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut client =
            setup_client_with_timeout(&net, host_addr, "victim", PeerRole::Editor, 60_000, 0);
        pump(&mut host, &mut [&mut client], 0);
        let client_addr = client.local_addr().unwrap();
        let old_snapshot = client.snapshot().unwrap();
        let old_revision = client.revision();

        // Completed transfer with a snapshot rejected by the document.
        let bad_snapshot = b"not-a-valid-line\n".to_vec();
        let begin = CollabMessage::SnapshotBegin {
            transfer_id: 90,
            revision: Revision(1),
            total_len: u32::try_from(bad_snapshot.len()).unwrap(),
            chunk_size: 64,
            chunk_count: 1,
            purpose: SnapshotPurpose::Snapshot,
        };
        let chunk = CollabMessage::SnapshotChunk {
            transfer_id: 90,
            index: 0,
            data: bad_snapshot,
        };
        let end = CollabMessage::SnapshotEnd { transfer_id: 90 };
        for message in [begin, chunk, end] {
            inject_message(&net, host_addr, client_addr, &message);
        }
        let events = client.poll(10).unwrap();
        assert!(events.iter().any(|event| matches!(
            event,
            ClientEvent::SnapshotRejected {
                transfer_id: 90,
                revision: Revision(1),
                ..
            }
        )));
        assert_eq!(client.revision(), old_revision);
        assert_eq!(client.snapshot().unwrap(), old_snapshot);

        // Wrong chunk length / out-of-range index are ignored; a valid chunk
        // for the same transfer still completes it.
        let valid_snapshot = b"x=1\n".to_vec();
        let begin = CollabMessage::SnapshotBegin {
            transfer_id: 91,
            revision: Revision(2),
            total_len: u32::try_from(valid_snapshot.len()).unwrap(),
            chunk_size: 64,
            chunk_count: 1,
            purpose: SnapshotPurpose::Snapshot,
        };
        let short_chunk = CollabMessage::SnapshotChunk {
            transfer_id: 91,
            index: 0,
            data: b"x=1".to_vec(),
        };
        let wild_chunk = CollabMessage::SnapshotChunk {
            transfer_id: 91,
            index: 5,
            data: vec![b'z'; 64],
        };
        for message in [begin, short_chunk, wild_chunk] {
            inject_message(&net, host_addr, client_addr, &message);
        }
        let events = client.poll(11).unwrap();
        assert!(!events
            .iter()
            .any(|event| matches!(event, ClientEvent::Resynced { .. })));
        assert_eq!(client.revision(), Revision(0));
        let good_chunk = CollabMessage::SnapshotChunk {
            transfer_id: 91,
            index: 0,
            data: valid_snapshot,
        };
        let end = CollabMessage::SnapshotEnd { transfer_id: 91 };
        for message in [good_chunk, end] {
            inject_message(&net, host_addr, client_addr, &message);
        }
        let events = client.poll(12).unwrap();
        assert!(events.iter().any(
            |event| matches!(event, ClientEvent::Resynced { revision } if *revision == Revision(2))
        ));
        assert_eq!(client.revision(), Revision(2));
        assert_eq!(client.document().unwrap().get("x"), Some("1"));
    }

    #[test]
    fn chunked_snapshot_timeout_and_host_nack_limits() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut client =
            setup_client_with_timeout(&net, host_addr, "victim", PeerRole::Editor, 60_000, 0);
        pump(&mut host, &mut [&mut client], 0);
        let client_addr = client.local_addr().unwrap();
        let old_snapshot = client.snapshot().unwrap();

        // Transfer timeout discards state, emits SnapshotRejected and leaves
        // the current document intact; late chunks are ignored.
        let timeout_begin = CollabMessage::SnapshotBegin {
            transfer_id: 92,
            revision: Revision(1),
            total_len: 200,
            chunk_size: 64,
            chunk_count: 4,
            purpose: SnapshotPurpose::Snapshot,
        };
        inject_message(&net, host_addr, client_addr, &timeout_begin);
        let _ = client.poll(100).unwrap();
        let events = client.poll(100 + SNAPSHOT_TRANSFER_TIMEOUT_MS + 1).unwrap();
        assert!(events.iter().any(|event| matches!(
            event,
            ClientEvent::SnapshotRejected {
                transfer_id: 92,
                revision: Revision(1),
                reason: CollabError::Timeout(_),
            }
        )));
        assert_eq!(client.revision(), Revision::ZERO);
        assert_eq!(client.snapshot().unwrap(), old_snapshot);
        let late_chunk = CollabMessage::SnapshotChunk {
            transfer_id: 92,
            index: 0,
            data: vec![b'q'; 64],
        };
        inject_message(&net, host_addr, client_addr, &late_chunk);
        let _ = client.poll(100 + SNAPSHOT_TRANSFER_TIMEOUT_MS + 2).unwrap();
        assert_eq!(client.revision(), Revision::ZERO);
        assert_eq!(client.snapshot().unwrap(), old_snapshot);

        // Host rejects NACK with unknown transfer / out-of-range index without
        // mutating the document.
        let host_before = host.snapshot();
        let unknown_nack = CollabMessage::SnapshotNack {
            transfer_id: 999,
            missing: vec![0],
        };
        inject_message(&net, client_addr, host_addr, &unknown_nack);
        let host_events = host.poll(200).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::SnapshotRejected {
                transfer_id: 999,
                ..
            }
        )));
        assert_eq!(host.snapshot(), host_before);
        assert_eq!(host.revision(), Revision::ZERO);

        let large_doc = large_kv_doc("nack", 32, 4096);
        let large_snapshot = large_doc.snapshot();
        assert!(large_snapshot.len() > MAX_INLINE_SNAPSHOT_BYTES);
        let rev = host.replace_document(large_doc, 210).unwrap();
        assert_eq!(rev, Revision(1));
        let peer_id = client.peer_id().unwrap();
        let active = host
            .transfers
            .get(&peer_id)
            .map(|transfer| (transfer.transfer_id, transfer.chunk_count))
            .unwrap();
        let out_of_range_nack = CollabMessage::SnapshotNack {
            transfer_id: active.0,
            missing: vec![active.1],
        };
        inject_message(&net, client_addr, host_addr, &out_of_range_nack);
        let host_events = host.poll(220).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::Rejected {
                reason: CollabError::InvalidPacket(_),
                ..
            }
        )));
        assert_eq!(host.revision(), Revision(1));
        assert_eq!(host.snapshot(), large_snapshot);
        let _ = client.poll(220).unwrap();
        host.close(230).unwrap();
        let _ = client.poll(230).unwrap();
        assert!(host.transfers.is_empty());
    }

    #[test]
    fn snapshot_chunk_wire_roundtrip_and_begin_limits() {
        let messages = vec![
            CollabMessage::SnapshotBegin {
                transfer_id: 7,
                revision: Revision(3),
                total_len: 200,
                chunk_size: 64,
                chunk_count: 4,
                purpose: SnapshotPurpose::Snapshot,
            },
            CollabMessage::SnapshotBegin {
                transfer_id: 8,
                revision: Revision(4),
                total_len: 100,
                chunk_size: 100,
                chunk_count: 1,
                purpose: SnapshotPurpose::Welcome,
            },
            CollabMessage::SnapshotChunk {
                transfer_id: 7,
                index: 2,
                data: vec![0xAB; 64],
            },
            CollabMessage::SnapshotEnd { transfer_id: 7 },
            CollabMessage::SnapshotNack {
                transfer_id: 7,
                missing: vec![0, 2, 3],
            },
        ];
        for message in messages {
            let bytes = encode_message(&message).unwrap();
            assert!(bytes.len() <= MAX_COLLAB_PACKET_BYTES);
            assert_eq!(decode_message(&bytes).unwrap(), message);
        }
        let bad_begins = vec![
            CollabMessage::SnapshotBegin {
                transfer_id: 0,
                revision: Revision(1),
                total_len: 200,
                chunk_size: 64,
                chunk_count: 4,
                purpose: SnapshotPurpose::Snapshot,
            },
            CollabMessage::SnapshotBegin {
                transfer_id: 1,
                revision: Revision(1),
                total_len: 0,
                chunk_size: 64,
                chunk_count: 0,
                purpose: SnapshotPurpose::Snapshot,
            },
            CollabMessage::SnapshotBegin {
                transfer_id: 1,
                revision: Revision(1),
                total_len: u32::try_from(MAX_SNAPSHOT_BYTES + 1).unwrap(),
                chunk_size: 64,
                chunk_count: 1,
                purpose: SnapshotPurpose::Snapshot,
            },
            CollabMessage::SnapshotBegin {
                transfer_id: 1,
                revision: Revision(1),
                total_len: 200,
                chunk_size: 63,
                chunk_count: 4,
                purpose: SnapshotPurpose::Snapshot,
            },
            CollabMessage::SnapshotBegin {
                transfer_id: 1,
                revision: Revision(1),
                total_len: 200,
                chunk_size: 16_385,
                chunk_count: 4,
                purpose: SnapshotPurpose::Snapshot,
            },
            CollabMessage::SnapshotBegin {
                transfer_id: 1,
                revision: Revision(1),
                total_len: 200,
                chunk_size: 64,
                chunk_count: 3,
                purpose: SnapshotPurpose::Snapshot,
            },
        ];
        for message in bad_begins {
            assert!(encode_message(&message).is_err());
        }
    }

    #[test]
    fn snapshot_chunk_wire_chunk_nack_and_inline_limits() {
        for message in [
            CollabMessage::SnapshotChunk {
                transfer_id: 0,
                index: 0,
                data: vec![1; 64],
            },
            CollabMessage::SnapshotChunk {
                transfer_id: 7,
                index: 0,
                data: Vec::new(),
            },
            CollabMessage::SnapshotChunk {
                transfer_id: 7,
                index: 0,
                data: vec![1; MAX_SNAPSHOT_CHUNK_SIZE + 1],
            },
            CollabMessage::SnapshotEnd { transfer_id: 0 },
            CollabMessage::SnapshotNack {
                transfer_id: 0,
                missing: vec![0],
            },
            CollabMessage::SnapshotNack {
                transfer_id: 7,
                missing: Vec::new(),
            },
            CollabMessage::SnapshotNack {
                transfer_id: 7,
                missing: vec![2, 1],
            },
            CollabMessage::SnapshotNack {
                transfer_id: 7,
                missing: vec![1, 1],
            },
            CollabMessage::SnapshotNack {
                transfer_id: 7,
                missing: vec![0; MAX_NACK_INDICES + 1],
            },
        ] {
            assert!(encode_message(&message).is_err());
        }
        let oversized_inline = vec![0_u8; MAX_INLINE_SNAPSHOT_BYTES + 1];
        assert!(encode_message(&CollabMessage::Snapshot {
            revision: Revision(1),
            snapshot: oversized_inline.clone(),
        })
        .is_err());
        assert!(encode_message(&CollabMessage::Welcome {
            peer_id: PeerId(2),
            role: PeerRole::Editor,
            revision: Revision(1),
            snapshot: Some(oversized_inline.clone()),
            peers: Vec::new(),
        })
        .is_err());
        assert!(encode_message(&CollabMessage::Reject {
            code: RejectCode::StaleRevision,
            message: "stale".into(),
            current_revision: Revision(1),
            snapshot: Some(oversized_inline),
        })
        .is_err());
    }

    #[test]
    fn snapshot_chunk_decode_rejects_malformed_wire_payloads() {
        // Decode rejects malformed wire payloads before allocation.
        let mut bad_payload = Vec::new();
        bad_payload.extend_from_slice(&7_u32.to_le_bytes());
        bad_payload.extend_from_slice(&3_u64.to_le_bytes());
        bad_payload.extend_from_slice(&200_u32.to_le_bytes());
        bad_payload.extend_from_slice(&64_u16.to_le_bytes());
        bad_payload.extend_from_slice(&99_u16.to_le_bytes());
        bad_payload.push(1);
        let packet = raw_packet_with_version(
            COLLAB_VERSION,
            MessageKind::SnapshotBegin.code(),
            &bad_payload,
        );
        assert!(matches!(
            decode_message(&packet),
            Err(CollabError::InvalidPacket(_))
        ));
        let empty_chunk_payload = {
            let mut payload = Vec::new();
            payload.extend_from_slice(&7_u32.to_le_bytes());
            payload.extend_from_slice(&0_u16.to_le_bytes());
            payload.extend_from_slice(&0_u32.to_le_bytes());
            payload
        };
        let packet = raw_packet_with_version(
            COLLAB_VERSION,
            MessageKind::SnapshotChunk.code(),
            &empty_chunk_payload,
        );
        assert!(matches!(
            decode_message(&packet),
            Err(CollabError::InvalidPacket(_))
        ));
    }

    #[test]
    fn host_local_edit_and_replace_document_validation() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);
        let c1_id = c1.peer_id().unwrap();

        c1.request_lease("obj1", 5_000, 10).unwrap();
        assert!(matches!(
            host.acquire_local_lease("obj2", 5_000, 10).unwrap(),
            LeaseOutcome::Granted(_)
        ));
        pump(&mut host, &mut [&mut c1, &mut c2], 10);
        assert_eq!(host.lease_holder("obj1", 10), Some(c1_id));
        assert_eq!(host.lease_holder("obj2", 10), Some(PeerId::HOST));

        let before = host.snapshot();
        assert!(matches!(
            host.apply_local_edit(b"DEL missing", 20),
            Err(CollabError::DocumentRejected(_))
        ));
        let oversized = vec![b'a'; MAX_OP_BYTES + 1];
        assert!(matches!(
            host.apply_local_edit(&oversized, 20),
            Err(CollabError::LimitExceeded(_))
        ));
        assert_eq!(host.revision(), Revision::ZERO);
        assert_eq!(host.snapshot(), before);
        assert!(host.poll(20).unwrap().is_empty());

        let revision = host.apply_local_edit(b"SET host=1", 21).unwrap();
        assert_eq!(revision, Revision(1));
        assert_eq!(host.document().get("host"), Some("1"));
        let host_events = host.poll(21).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::Committed {
                revision,
                author,
                op
            } if *revision == Revision(1) && *author == PeerId::HOST && op == b"SET host=1"
        )));
        let c1_events = c1.poll(21).unwrap();
        assert!(c1_events.iter().any(|event| matches!(
            event,
            ClientEvent::Committed {
                revision,
                author,
                op
            } if *revision == Revision(1) && *author == PeerId::HOST && op == b"SET host=1"
        )));
        assert_eq!(c1.document().unwrap().get("host"), Some("1"));
        let c2_events = c2.poll(21).unwrap();
        assert!(c2_events.iter().any(|event| matches!(
            event,
            ClientEvent::Committed { revision, author, .. }
                if *revision == Revision(1) && *author == PeerId::HOST
        )));
        assert_eq!(c2.document().unwrap().get("host"), Some("1"));
        assert_eq!(host.revision(), Revision(1));

        let after_local = host.snapshot();
        let mut bad_doc = KvDoc::new();
        bad_doc.map.insert("bad\nkey".to_owned(), "v".to_owned());
        assert!(matches!(
            host.replace_document(bad_doc, 30),
            Err(CollabError::DocumentRejected(_))
        ));
        assert_eq!(host.revision(), Revision(1));
        assert_eq!(host.snapshot(), after_local);
        assert_eq!(host.lease_holder("obj1", 30), Some(c1_id));
        assert_eq!(host.lease_holder("obj2", 30), Some(PeerId::HOST));

        let mut huge_doc = KvDoc::new();
        huge_doc
            .map
            .insert("huge".to_owned(), "x".repeat(MAX_SNAPSHOT_BYTES));
        assert!(matches!(
            host.replace_document(huge_doc, 31),
            Err(CollabError::LimitExceeded(_))
        ));
        assert_eq!(host.revision(), Revision(1));
        assert_eq!(host.snapshot(), after_local);
        assert_eq!(host.lease_holder("obj1", 31), Some(c1_id));
    }

    #[test]
    fn host_replace_document_leases_resync_and_fast_path() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);
        c1.request_lease("obj1", 5_000, 10).unwrap();
        assert!(matches!(
            host.acquire_local_lease("obj2", 5_000, 10).unwrap(),
            LeaseOutcome::Granted(_)
        ));
        pump(&mut host, &mut [&mut c1, &mut c2], 10);

        let new_doc = large_kv_doc("repl", 32, 4096);
        let new_snapshot = new_doc.snapshot();
        assert!(new_snapshot.len() > MAX_INLINE_SNAPSHOT_BYTES);
        let revision = host.replace_document(new_doc, 40).unwrap();
        assert_eq!(revision, Revision(1));
        assert_eq!(host.revision(), Revision(1));
        assert_eq!(host.snapshot(), new_snapshot);
        assert!(host.leases(40).is_empty());
        let host_events = host.poll(40).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::DocumentReplaced { revision, snapshot_len }
                if *revision == Revision(1) && *snapshot_len == new_snapshot.len()
        )));
        let mut ev1 = Vec::new();
        let mut ev2 = Vec::new();
        for _ in 0..8 {
            let _ = host.poll(40).unwrap();
            ev1.extend(c1.poll(40).unwrap());
            ev2.extend(c2.poll(40).unwrap());
            let _ = host.poll(40).unwrap();
        }
        for (client, events) in [(&c1, &ev1), (&c2, &ev2)] {
            assert!(events.iter().any(|event| matches!(
                event,
                ClientEvent::LeaseReleased { key } if key == "obj1" || key == "obj2"
            )));
            assert!(events.iter().any(|event| matches!(
                event,
                ClientEvent::Resynced { revision } if *revision == Revision(1)
            )));
            assert_eq!(client.revision(), Revision(1));
            assert_eq!(client.snapshot().unwrap(), new_snapshot);
            assert!(client.leases().is_empty());
        }
        c1.send_edit(b"SET after=ok", 50).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2], 50);
        assert_eq!(host.revision(), Revision(2));
        assert_eq!(c1.revision(), Revision(2));
        assert_eq!(c2.revision(), Revision(2));
        assert_eq!(c1.document().unwrap().get("after"), Some("ok"));
        assert_eq!(host.snapshot(), c2.snapshot().unwrap());

        // Small replacement uses the inline fast path and also clears leases.
        let mut small_doc = KvDoc::new();
        small_doc.map.insert("small".to_owned(), "1".to_owned());
        let small_snapshot = small_doc.snapshot();
        assert!(small_snapshot.len() <= MAX_INLINE_SNAPSHOT_BYTES);
        let revision = host.replace_document(small_doc, 60).unwrap();
        assert_eq!(revision, Revision(3));
        pump(&mut host, &mut [&mut c1, &mut c2], 60);
        assert_eq!(host.revision(), Revision(3));
        assert_eq!(c1.revision(), Revision(3));
        assert_eq!(c2.revision(), Revision(3));
        assert_eq!(c1.snapshot().unwrap(), small_snapshot);
        assert_eq!(c2.snapshot().unwrap(), small_snapshot);
    }

    #[test]
    fn chunked_snapshot_determinism_and_benchmark_smoke() {
        fn run_script() -> (
            Vec<u8>,
            Revision,
            CollabStats,
            CollabStats,
            Vec<u8>,
            Vec<u8>,
        ) {
            let net = InMemoryNetwork::new();
            let doc = large_kv_doc("init", 32, 4096);
            let mut host = setup_host_with_doc(&net, doc, CollabHostConfig::default());
            let host_addr = host.local_addr().unwrap();
            let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
            let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
            pump(&mut host, &mut [&mut c1, &mut c2], 0);
            c1.send_edit(b"SET a=1", 10).unwrap();
            pump(&mut host, &mut [&mut c1, &mut c2], 10);
            c2.request_resync(20).unwrap();
            pump(&mut host, &mut [&mut c1, &mut c2], 20);
            let replacement = large_kv_doc("next", 36, 4096);
            host.replace_document(replacement, 30).unwrap();
            pump(&mut host, &mut [&mut c1, &mut c2], 30);
            (
                host.snapshot(),
                host.revision(),
                host.stats(),
                c1.stats(),
                c1.snapshot().unwrap(),
                c2.snapshot().unwrap(),
            )
        }

        let first = run_script();
        let second = run_script();
        assert_eq!(first, second);
        assert_eq!(first.4, first.0);
        assert_eq!(first.5, first.0);

        // Deterministic benchmark-smoke over chunked replacements using only
        // explicit now_ms (never Instant).
        let net = InMemoryNetwork::new();
        let initial = large_kv_doc("bench", 24, 4096);
        let mut host = setup_host_with_doc(&net, initial, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);
        let mut checksum = 0_usize;
        let mut now_ms = 0_u64;
        for round in 0..3_u64 {
            now_ms += 50;
            let doc = large_kv_doc("bench", 24 + usize::try_from(round).unwrap(), 4096);
            let snapshot = doc.snapshot();
            let revision = host.replace_document(doc, now_ms).unwrap();
            pump(&mut host, &mut [&mut c1, &mut c2], now_ms);
            assert_eq!(host.revision(), revision);
            assert_eq!(c1.revision(), revision);
            assert_eq!(c2.revision(), revision);
            assert_eq!(c1.snapshot().unwrap(), snapshot);
            assert_eq!(c2.snapshot().unwrap(), snapshot);
            checksum = checksum
                .wrapping_add(snapshot.len())
                .wrapping_add(revision.get() as usize)
                .wrapping_add(host.stats().snapshot_chunks_sent as usize);
        }
        assert!(checksum > 0);
    }

    #[test]
    fn session_token_seed_hex_roundtrip_and_limits() {
        let token = SessionToken::from_seed(0x1234_5678_9ABC_DEF0);
        assert_eq!(token, SessionToken::from_seed(0x1234_5678_9ABC_DEF0));
        assert_ne!(token, SessionToken::from_seed(0x1234_5678_9ABC_DEF1));
        assert_ne!(token, SessionToken::from_seed(0));
        let hex = token.to_hex();
        assert_eq!(hex.len(), SESSION_TOKEN_HEX_LEN);
        assert!(hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
        assert_eq!(SessionToken::from_hex(&hex).unwrap(), token);
        assert_eq!(SessionToken::from_hex(&hex.to_uppercase()).unwrap(), token);
        assert_eq!(token.bytes().len(), SESSION_TOKEN_BYTES);
        assert!(token.constant_time_eq(token));
        assert!(!token.constant_time_eq(SessionToken::from_seed(99)));
        assert!(matches!(
            SessionToken::from_hex(""),
            Err(TokenError::InvalidLength {
                found: 0,
                expected: 32
            })
        ));
        assert!(matches!(
            SessionToken::from_hex(&hex[..31]),
            Err(TokenError::InvalidLength { found: 31, .. })
        ));
        assert!(matches!(
            SessionToken::from_hex(&format!("{hex}0")),
            Err(TokenError::InvalidLength { found: 33, .. })
        ));
        let mut bad = hex;
        bad.replace_range(5..6, "z");
        assert!(matches!(
            SessionToken::from_hex(&bad),
            Err(TokenError::InvalidChar { index: 5 })
        ));
        let error = TokenError::InvalidLength {
            found: 1,
            expected: 32,
        };
        assert!(!error.to_string().is_empty());
        let zero = SessionToken::from_bytes([0_u8; SESSION_TOKEN_BYTES]);
        assert_eq!(zero.to_hex(), "0".repeat(32));
    }

    #[test]
    fn hello_token_wire_roundtrip_and_malformed_rejects() {
        for token in [None, Some(SessionToken::from_seed(31))] {
            let message = CollabMessage::Hello {
                name: "alice".into(),
                requested_role: PeerRole::Editor,
                token,
            };
            let bytes = encode_message(&message).unwrap();
            assert!(bytes.len() <= MAX_COLLAB_PACKET_BYTES);
            assert_eq!(decode_message(&bytes).unwrap(), message);
        }
        let mut payload = Vec::new();
        payload.extend_from_slice(&1_u16.to_le_bytes());
        payload.push(b'a');
        payload.push(PeerRole::Editor.code());
        payload.push(2);
        let bad_flag = raw_packet_with_version(COLLAB_VERSION, MessageKind::Hello.code(), &payload);
        assert!(matches!(
            decode_message(&bad_flag),
            Err(CollabError::InvalidPacket(_))
        ));
        let mut truncated = Vec::new();
        truncated.extend_from_slice(&1_u16.to_le_bytes());
        truncated.push(b'a');
        truncated.push(PeerRole::Editor.code());
        truncated.push(1);
        truncated.extend_from_slice(&[0_u8; SESSION_TOKEN_BYTES - 1]);
        let truncated_packet =
            raw_packet_with_version(COLLAB_VERSION, MessageKind::Hello.code(), &truncated);
        assert!(matches!(
            decode_message(&truncated_packet),
            Err(CollabError::InvalidPacket(_))
        ));
        let mut trailing = Vec::new();
        trailing.extend_from_slice(&1_u16.to_le_bytes());
        trailing.push(b'a');
        trailing.push(PeerRole::Editor.code());
        trailing.push(0);
        trailing.push(0);
        let trailing_packet =
            raw_packet_with_version(COLLAB_VERSION, MessageKind::Hello.code(), &trailing);
        assert!(matches!(
            decode_message(&trailing_packet),
            Err(CollabError::InvalidPacket(_))
        ));
    }

    #[test]
    fn session_invite_format_parse_roundtrip_and_rejects() {
        let token = SessionToken::from_seed(777);
        let addr: SocketAddr = "192.168.1.10:47800".parse().unwrap();
        let invite = SessionInvite::new(addr, token).unwrap();
        let text = invite.format_string();
        assert_eq!(text, format!("192.168.1.10:47800#{}", token.to_hex()));
        assert_eq!(invite.to_string(), text);
        assert_eq!(SessionInvite::parse(&text).unwrap(), invite);

        assert_eq!(SessionInvite::parse(""), Err(InviteError::Empty));
        assert!(matches!(
            SessionInvite::parse(&format!("{}#{}", "1".repeat(60), token.to_hex())),
            Err(InviteError::TooLong { .. })
        ));
        assert_eq!(
            SessionInvite::parse("127.0.0.1:47800"),
            Err(InviteError::InvalidFormat)
        );
        assert_eq!(
            SessionInvite::parse(" 127.0.0.1:47800#00000000000000000000000000000000"),
            Err(InviteError::InvalidFormat)
        );
        assert_eq!(
            SessionInvite::parse("127.0.0.1:47800#00000000000000000000000000000000\n"),
            Err(InviteError::InvalidFormat)
        );
        assert_eq!(
            SessionInvite::parse("not-an-address#00000000000000000000000000000000"),
            Err(InviteError::InvalidAddress)
        );
        assert_eq!(
            SessionInvite::parse("[::1]:47800#00000000000000000000000000000000"),
            Err(InviteError::UnsupportedAddress)
        );
        assert_eq!(
            SessionInvite::parse("127.0.0.1:0#00000000000000000000000000000000"),
            Err(InviteError::InvalidPort(0))
        );
        assert_eq!(
            SessionInvite::parse("0.0.0.0:47800#00000000000000000000000000000000"),
            Err(InviteError::UnusableAddress)
        );
        assert_eq!(
            SessionInvite::parse("255.255.255.255:47800#00000000000000000000000000000000"),
            Err(InviteError::UnusableAddress)
        );
        assert_eq!(
            SessionInvite::parse("224.0.0.1:47800#00000000000000000000000000000000"),
            Err(InviteError::UnusableAddress)
        );
        assert!(matches!(
            SessionInvite::parse("127.0.0.1:47800#short"),
            Err(InviteError::InvalidToken(TokenError::InvalidLength { .. }))
        ));
        assert!(matches!(
            SessionInvite::parse("127.0.0.1:47800#zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"),
            Err(InviteError::InvalidToken(TokenError::InvalidChar { .. }))
        ));
        assert_eq!(
            SessionInvite::parse("127.0.0.1:47800#00000000000000000000000000000000#x"),
            Err(InviteError::InvalidFormat)
        );
        assert_eq!(
            SessionInvite::new("[::1]:47800".parse().unwrap(), token),
            Err(InviteError::UnsupportedAddress)
        );
        assert!(!InviteError::Empty.to_string().is_empty());
    }

    #[test]
    fn session_token_hello_accept_reject_and_backward_compat() {
        let token = SessionToken::from_seed(4242);
        let net = InMemoryNetwork::new();
        let cfg = CollabHostConfig::default().with_session_token(token);
        let mut host = setup_host(&net, cfg.clone());
        let host_addr = host.local_addr().unwrap();
        assert_eq!(host.session_token(), Some(token));

        // Missing token: rejected without peer allocation.
        let mut missing = setup_client(&net, host_addr, "missing", PeerRole::Editor, 0);
        let host_events = host.poll(10).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            HostEvent::Rejected {
                reason: CollabError::TokenRejected,
                ..
            }
        )));
        assert_eq!(host.audit().rejected_token, 1);
        let events = missing.poll(10).unwrap();
        assert!(events.iter().any(|event| matches!(
            event,
            ClientEvent::Rejected {
                code: RejectCode::InvalidToken,
                ..
            }
        )));
        assert!(!missing.is_connected());
        assert!(missing.token_rejected());
        assert_eq!(missing.audit().rejected_token, 1);
        assert_eq!(host.peers().len(), 1);

        // Wrong token: rejected too.
        let wrong_transport = net.endpoint(0).unwrap();
        let wrong_cfg = CollabClientConfig {
            name: "wrong".into(),
            requested_role: PeerRole::Editor,
            ..CollabClientConfig::default()
        };
        let mut wrong: CollabClient<InMemoryTransport, KvDoc> = CollabClient::connect_with_token(
            wrong_transport,
            host_addr,
            wrong_cfg,
            SessionToken::from_seed(4243),
            20,
        )
        .unwrap();
        let _ = host.poll(20).unwrap();
        let wrong_events = wrong.poll(20).unwrap();
        assert!(wrong_events.iter().any(|event| matches!(
            event,
            ClientEvent::Rejected {
                code: RejectCode::InvalidToken,
                ..
            }
        )));
        assert!(!wrong.is_connected());
        assert_eq!(host.audit().rejected_token, 2);
        assert_eq!(host.peers().len(), 1);

        // Replacing the rejected token and reconnecting succeeds.
        wrong.set_session_token(Some(token));
        assert!(!wrong.token_rejected());
        wrong.reconnect(25).unwrap();
        pump(&mut host, &mut [&mut wrong], 25);
        assert!(wrong.is_connected());
        assert_eq!(wrong.audit().rejected_token, 1);

        // Correct token: joins, edits, reconnects with retained token.
        let ok_transport = net.endpoint(0).unwrap();
        let ok_cfg = CollabClientConfig {
            name: "ok".into(),
            requested_role: PeerRole::Editor,
            ..CollabClientConfig::default()
        };
        let mut client: CollabClient<InMemoryTransport, KvDoc> =
            CollabClient::connect_with_token(ok_transport, host_addr, ok_cfg, token, 30).unwrap();
        assert_eq!(client.session_token(), Some(token));
        pump(&mut host, &mut [&mut client], 30);
        assert!(client.is_connected());
        assert!(!client.token_rejected());
        assert_eq!(client.audit().rejected_token, 0);
        client.send_edit(b"SET token_ok=1", 40).unwrap();
        pump(&mut host, &mut [&mut client], 40);
        assert_eq!(host.document().get("token_ok"), Some("1"));
        client.reconnect(50).unwrap();
        pump(&mut host, &mut [&mut client], 50);
        assert!(client.is_connected());
        assert_eq!(client.revision(), Revision(1));
        assert_eq!(host.audit().rejected_token, 2);
        assert!(CollabHost::new(net.endpoint(0).unwrap(), KvDoc::new(), cfg).is_ok());
    }

    #[test]
    fn session_token_legacy_host_and_config_validation() {
        let net = InMemoryNetwork::new();
        // Tokenless host remains backward compatible for tokenless and token clients.
        let mut legacy = setup_host(&net, CollabHostConfig::default());
        let legacy_addr = legacy.local_addr().unwrap();
        assert_eq!(legacy.session_token(), None);
        let mut plain = setup_client(&net, legacy_addr, "plain", PeerRole::Editor, 0);
        let with_cfg = CollabClientConfig {
            name: "with".into(),
            requested_role: PeerRole::Editor,
            ..CollabClientConfig::default()
        };
        let mut with_token: CollabClient<InMemoryTransport, KvDoc> =
            CollabClient::connect_with_token(
                net.endpoint(0).unwrap(),
                legacy_addr,
                with_cfg,
                SessionToken::from_seed(1),
                0,
            )
            .unwrap();
        pump(&mut legacy, &mut [&mut plain, &mut with_token], 0);
        assert!(plain.is_connected());
        assert!(with_token.is_connected());
        assert_eq!(legacy.audit().rejected_token, 0);

        // Builder helpers and validation.
        let generated = CollabHostConfig::default().with_generated_session_token(9);
        assert_eq!(generated.session_token, Some(SessionToken::from_seed(9)));
        let bad_rate = CollabHostConfig {
            max_msgs_per_sec: 0,
            ..CollabHostConfig::default()
        };
        assert!(CollabHost::new(net.endpoint(0).unwrap(), KvDoc::new(), bad_rate).is_err());
        let bad_burst = CollabHostConfig {
            max_msg_burst: MAX_RATE_LIMIT_BURST + 1,
            ..CollabHostConfig::default()
        };
        assert!(CollabHost::new(net.endpoint(0).unwrap(), KvDoc::new(), bad_burst).is_err());
        let bad_leases = CollabHostConfig {
            max_leases_per_peer: 0,
            ..CollabHostConfig::default()
        };
        assert!(CollabHost::new(net.endpoint(0).unwrap(), KvDoc::new(), bad_leases).is_err());
    }

    #[test]
    fn rate_limit_token_bucket_drops_excess_and_audits() {
        let net = InMemoryNetwork::new();
        let cfg = CollabHostConfig {
            max_msgs_per_sec: 10,
            max_msg_burst: 4,
            ..CollabHostConfig::default()
        };
        let mut host = setup_host(&net, cfg);
        let host_addr = host.local_addr().unwrap();
        let mut client = setup_client(&net, host_addr, "flood", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut client], 0);

        // At t=100ms the bucket is refilled to its full burst of 4 messages.
        let presence = PeerPresence {
            workspace: "location".into(),
            selection: Vec::new(),
        };
        for _ in 0..4 {
            client.send_presence(presence.clone(), 100).unwrap();
        }
        let _ = host.poll(100).unwrap();
        assert_eq!(host.audit().dropped_rate_limited, 0);
        // Send 6 more at the same instant: bucket empty -> all 6 dropped.
        for _ in 0..6 {
            client.send_presence(presence.clone(), 100).unwrap();
        }
        let events = host.poll(100).unwrap();
        assert!(!events
            .iter()
            .any(|event| matches!(event, HostEvent::PresenceUpdated { .. })));
        assert_eq!(host.audit().dropped_rate_limited, 6);
        assert!(host.stats().packets_dropped >= 6);

        // After 100ms one token refills (10/s * 100ms = 1 message).
        client.send_presence(presence.clone(), 200).unwrap();
        client.send_presence(presence, 200).unwrap();
        let events = host.poll(200).unwrap();
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, HostEvent::PresenceUpdated { .. }))
                .count(),
            1
        );
        assert_eq!(host.audit().dropped_rate_limited, 7);
    }

    #[test]
    fn rate_limit_buckets_bounded_and_audited_under_source_flood() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        for index in 0..(MAX_RATE_BUCKETS + 8) {
            let source: SocketAddr = format!("127.0.0.1:{}", 51_000 + index).parse().unwrap();
            let packet = raw_packet_with_version(
                COLLAB_VERSION,
                MessageKind::Heartbeat.code(),
                &1_u32.to_le_bytes(),
            );
            net.inject(source, host_addr, packet).unwrap();
        }
        for _ in 0..4 {
            let _ = host.poll(0).unwrap();
        }
        let audit = host.audit();
        assert!(audit.rate_bucket_overflows > 0);
        assert!(audit.dropped_rate_limited >= audit.rate_bucket_overflows);
        assert!(audit.dropped_unknown_peer > 0);
        assert!(host.rate_limiter.buckets.len() <= MAX_RATE_BUCKETS);
        // Expired buckets are pruned and new sources are accepted again.
        let _ = host.poll(RATE_BUCKET_IDLE_MS + 10).unwrap();
        let source: SocketAddr = "127.0.0.1:59999".parse().unwrap();
        net.inject(
            source,
            host_addr,
            raw_packet_with_version(
                COLLAB_VERSION,
                MessageKind::Heartbeat.code(),
                &1_u32.to_le_bytes(),
            ),
        )
        .unwrap();
        let _ = host.poll(RATE_BUCKET_IDLE_MS + 20).unwrap();
        assert!(host.rate_limiter.buckets.len() <= MAX_RATE_BUCKETS);
    }

    #[test]
    fn per_peer_lease_limit_is_additive_and_audited() {
        let net = InMemoryNetwork::new();
        let cfg = CollabHostConfig {
            max_leases_per_peer: 2,
            ..CollabHostConfig::default()
        };
        let mut host = setup_host(&net, cfg);
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut c2 = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1, &mut c2], 0);

        c1.request_lease("obj_1", 1_000, 10).unwrap();
        c1.request_lease("obj_2", 1_000, 10).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2], 10);
        assert_eq!(host.leases(20).len(), 2);

        // Renewing an existing key is still allowed at the per-peer limit.
        c1.request_lease("obj_1", 1_000, 20).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2], 20);
        assert_eq!(
            host.audit().rejected_requests,
            0,
            "renewal must not be rejected"
        );

        // A third distinct key is rejected for this peer.
        c1.request_lease("obj_3", 1_000, 30).unwrap();
        let events = host.poll(30).unwrap();
        assert!(events.iter().any(|event| matches!(
            event,
            HostEvent::Rejected {
                reason: CollabError::LimitExceeded(_),
                ..
            }
        )));
        assert_eq!(host.lease_holder("obj_3", 30), None);
        assert!(host.audit().rejected_requests >= 1);

        // Another peer still has its own independent per-peer capacity.
        c2.request_lease("obj_1", 1_000, 40).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2], 40);
        assert_eq!(host.lease_holder("obj_1", 40), Some(c1.peer_id().unwrap()));
        c2.request_lease("obj_2", 1_000, 40).unwrap();
        pump(&mut host, &mut [&mut c1, &mut c2], 40);
        assert_eq!(host.lease_holder("obj_2", 40), Some(c1.peer_id().unwrap()));
    }

    #[test]
    fn audit_counts_invalid_and_unknown_packets_without_panics() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net, CollabHostConfig::default());
        let host_addr = host.local_addr().unwrap();
        let mut c1 = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut c1], 0);
        c1.transport.send_datagram(host_addr, &[1, 2, 3]).unwrap();
        let mut bad_version = encode_message(&CollabMessage::Heartbeat {
            peer_id: c1.peer_id().unwrap(),
        })
        .unwrap();
        bad_version[4] = 99;
        c1.transport.send_datagram(host_addr, &bad_version).unwrap();
        c1.transport
            .send_datagram(
                host_addr,
                &encode_message(&CollabMessage::Heartbeat {
                    peer_id: PeerId(777),
                })
                .unwrap(),
            )
            .unwrap();
        let _ = host.poll(1).unwrap();
        let audit = host.audit();
        assert_eq!(audit.dropped_invalid, 2);
        assert_eq!(audit.dropped_unknown_peer, 1);
        assert_eq!(audit.rejected_token, 0);
        // Endpoint stays healthy.
        c1.send_edit(b"SET ok=1", 2).unwrap();
        pump(&mut host, &mut [&mut c1], 2);
        assert_eq!(host.document().get("ok"), Some("1"));
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct LossyScriptOutcome {
        host_snapshot: Vec<u8>,
        host_revision: u64,
        client_snapshot: Vec<u8>,
        client_revision: u64,
        steps: u32,
        sim: LossySimStats,
        host_audit: CollabAudit,
        client_audit: CollabAudit,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
    enum LossyStage {
        Lease,
        Preview,
        Commit,
        ReconnectRequested,
        ReconnectDone,
    }

    struct LossyScriptState {
        join_retry_at: u64,
        lease_retry_at: u64,
        preview_retry_at: u64,
        edit_retry_at: u64,
        reconnect_retry_at: u64,
        preview_seq: u32,
        stage: LossyStage,
    }

    impl LossyScriptState {
        fn new() -> Self {
            Self {
                join_retry_at: 0,
                lease_retry_at: 0,
                preview_retry_at: 0,
                edit_retry_at: 0,
                reconnect_retry_at: 0,
                preview_seq: 0,
                stage: LossyStage::Lease,
            }
        }
    }

    fn step_lossy_script(
        host: &mut CollabHost<SimulatedTransport, KvDoc>,
        client: &mut CollabClient<SimulatedTransport, KvDoc>,
        sim: &SimulatedNetwork,
        now_ms: u64,
        state: &mut LossyScriptState,
    ) -> bool {
        sim.advance_to(now_ms).unwrap();
        if !client.is_connected() && now_ms >= state.join_retry_at {
            let _ = client.reconnect(now_ms);
            state.join_retry_at = now_ms.saturating_add(150);
        }
        if state.stage == LossyStage::ReconnectRequested && now_ms >= state.reconnect_retry_at {
            let _ = client.reconnect(now_ms);
            state.reconnect_retry_at = now_ms.saturating_add(200);
        }
        let host_events = host.poll(now_ms).unwrap();
        let client_events = client.poll(now_ms).unwrap();
        if state.stage == LossyStage::ReconnectRequested
            && (host_events.iter().any(|event| {
                matches!(
                    event,
                    HostEvent::ResyncSent { .. } | HostEvent::PeerJoined { .. }
                )
            }) || client_events
                .iter()
                .any(|event| matches!(event, ClientEvent::Resynced { .. })))
        {
            state.stage = LossyStage::ReconnectDone;
        }
        if state.stage == LossyStage::Preview
            && host_events
                .iter()
                .any(|event| matches!(event, HostEvent::Preview { .. }))
        {
            state.stage = LossyStage::Commit;
        }
        if client.is_connected() {
            let peer_id = client.peer_id().unwrap_or(PeerId(0));
            match state.stage {
                LossyStage::Lease => {
                    if host.lease_holder("lossy_obj", now_ms) == Some(peer_id)
                        && client.lease_holder("lossy_obj") == Some(peer_id)
                    {
                        state.stage = LossyStage::Preview;
                    } else if now_ms >= state.lease_retry_at {
                        let _ = client.request_lease("lossy_obj", 2_000, now_ms);
                        state.lease_retry_at = now_ms.saturating_add(100);
                    }
                }
                LossyStage::Preview => {
                    if now_ms >= state.preview_retry_at {
                        state.preview_seq = state.preview_seq.saturating_add(1).max(1);
                        let _ =
                            client.send_preview("lossy_obj", state.preview_seq, b"lossy-preview");
                        state.preview_retry_at = now_ms.saturating_add(100);
                    }
                }
                LossyStage::Commit => {
                    if host.revision() == Revision(1)
                        && client.revision() == Revision(1)
                        && client.snapshot().as_deref() == Some(host.snapshot().as_slice())
                    {
                        state.stage = LossyStage::ReconnectRequested;
                    } else if now_ms >= state.edit_retry_at {
                        if host.revision() == Revision::ZERO || client.revision() < host.revision()
                        {
                            // Retry the edit (or send a stale edit so the host
                            // replies with Reject+snapshot) when a commit or
                            // snapshot packet was lost in transit.
                            let _ = client.send_edit(b"SET lossy=1", now_ms);
                        }
                        state.edit_retry_at = now_ms.saturating_add(120);
                    }
                }
                LossyStage::ReconnectRequested | LossyStage::ReconnectDone => {}
            }
        }
        state.stage == LossyStage::ReconnectDone
            && client.is_connected()
            && host.revision() == client.revision()
            && client.snapshot().as_deref() == Some(host.snapshot().as_slice())
    }

    fn run_lossy_collab_script(seed: u64, loss_permille: u16) -> LossyScriptOutcome {
        let sim_cfg = LossySimConfig {
            latency_ms: 30,
            jitter_ms: 90,
            loss_permille,
            duplicate_permille: 40,
            reorder_permille: 30,
            reorder_extra_ms: 50,
            max_queued: crate::net_sim::DEFAULT_SIM_MAX_QUEUED,
            seed,
        };
        let sim = SimulatedNetwork::new(sim_cfg).unwrap();
        let token = SessionToken::from_seed(seed);
        let host_cfg = CollabHostConfig::default().with_session_token(token);
        let mut host = CollabHost::new(sim.endpoint(0).unwrap(), KvDoc::new(), host_cfg).unwrap();
        let host_addr = host.local_addr().unwrap();
        let client_cfg = CollabClientConfig {
            name: "lossy".to_owned(),
            requested_role: PeerRole::Editor,
            ..CollabClientConfig::default()
        };
        let mut client: CollabClient<SimulatedTransport, KvDoc> = CollabClient::connect_with_token(
            sim.endpoint(0).unwrap(),
            host_addr,
            client_cfg,
            token,
            0,
        )
        .unwrap();
        let mut state = LossyScriptState::new();
        let mut now_ms = 0_u64;
        let mut steps = 0_u32;
        let mut converged = false;
        for step in 1..=3000_u32 {
            steps = step;
            now_ms = now_ms.saturating_add(10);
            if step_lossy_script(&mut host, &mut client, &sim, now_ms, &mut state) {
                converged = true;
                break;
            }
        }
        assert!(
            converged,
            "lossy collab script seed {seed} loss {loss_permille} did not converge in {steps} steps"
        );
        assert_eq!(state.stage, LossyStage::ReconnectDone);
        assert_eq!(host.document().get("lossy"), Some("1"));
        assert_eq!(client.document().unwrap().get("lossy"), Some("1"));
        let sim_stats = sim.stats().unwrap();
        assert!(
            sim_stats.dropped_loss > 0,
            "seed {seed} loss {loss_permille} produced no simulated loss"
        );
        assert!(sim.queued_len().unwrap() <= crate::net_sim::DEFAULT_SIM_MAX_QUEUED);
        LossyScriptOutcome {
            host_snapshot: host.snapshot(),
            host_revision: host.revision().get(),
            client_snapshot: client.snapshot().unwrap(),
            client_revision: client.revision().get(),
            steps,
            sim: sim_stats,
            host_audit: host.audit(),
            client_audit: client.audit(),
        }
    }

    #[test]
    fn collab_join_lease_preview_commit_reconnect_survives_loss_and_delay() {
        for (seed, loss) in [
            (20_270_111_u64, 50_u16),
            (20_270_102, 100),
            (20_270_103, 150),
        ] {
            let first = run_lossy_collab_script(seed, loss);
            let second = run_lossy_collab_script(seed, loss);
            assert_eq!(first, second, "lossy script must be deterministic");
            assert_eq!(first.host_snapshot, first.client_snapshot);
            assert_eq!(first.host_revision, first.client_revision);
            assert_eq!(first.host_audit.rejected_token, 0);
            assert!(first.steps <= 3000);
        }
    }

    #[test]
    fn collab_chunked_snapshot_nack_recovers_under_loss_delay_reorder() {
        use crate::net_sim::{LossySimConfig, SimulatedNetwork};
        let snapshot_for = |seed: u64| -> (
            Vec<u8>,
            u32,
            crate::net_sim::LossySimStats,
            Vec<u8>,
            Vec<u8>,
        ) {
            let sim_cfg = LossySimConfig {
                latency_ms: 25,
                jitter_ms: 85,
                loss_permille: 100,
                duplicate_permille: 30,
                reorder_permille: 20,
                reorder_extra_ms: 40,
                max_queued: crate::net_sim::DEFAULT_SIM_MAX_QUEUED,
                seed,
            };
            let sim = SimulatedNetwork::new(sim_cfg).unwrap();
            let doc = large_kv_doc("net", 24, 4096);
            let expected = doc.snapshot();
            let token = SessionToken::from_seed(seed ^ 0x55AA);
            let host_cfg = CollabHostConfig::default().with_session_token(token);
            let mut host = CollabHost::new(sim.endpoint(0).unwrap(), doc, host_cfg).unwrap();
            let host_addr = host.local_addr().unwrap();
            let client_cfg = CollabClientConfig {
                name: "nack-lossy".to_owned(),
                requested_role: PeerRole::Editor,
                ..CollabClientConfig::default()
            };
            let mut client: CollabClient<crate::net_sim::SimulatedTransport, KvDoc> =
                CollabClient::connect_with_token(
                    sim.endpoint(0).unwrap(),
                    host_addr,
                    client_cfg,
                    token,
                    0,
                )
                .unwrap();
            let mut now_ms = 0_u64;
            let mut retry_at = 0_u64;
            let mut steps = 0_u32;
            let mut converged = false;
            for step in 1..=4000_u32 {
                steps = step;
                now_ms = now_ms.saturating_add(20);
                sim.advance_to(now_ms).unwrap();
                if !client.is_connected() && now_ms >= retry_at {
                    let _ = client.reconnect(now_ms);
                    retry_at = now_ms.saturating_add(250);
                }
                let _ = host.poll(now_ms).unwrap();
                let _ = client.poll(now_ms).unwrap();
                if client.is_connected()
                    && client.revision() == host.revision()
                    && client.snapshot().as_deref() == Some(expected.as_slice())
                {
                    converged = true;
                    break;
                }
            }
            assert!(
                converged,
                "chunked snapshot did not converge in {steps} steps"
            );
            assert_eq!(host.snapshot(), expected);
            assert_eq!(client.snapshot().unwrap(), expected);
            assert!(client.stats().snapshot_transfers_completed >= 1);
            assert!(host.stats().snapshot_chunks_sent > 1);
            assert_eq!(host.audit().rejected_token, 0);
            let stats = sim.stats().unwrap();
            assert!(stats.dropped_loss > 0);
            (
                expected,
                steps,
                stats,
                host.snapshot(),
                client.snapshot().unwrap(),
            )
        };
        let first = snapshot_for(7_777);
        let second = snapshot_for(7_777);
        assert_eq!(first, second, "chunked lossy script must be deterministic");
        assert_eq!(first.0, first.3);
        assert_eq!(first.0, first.4);
    }
}
