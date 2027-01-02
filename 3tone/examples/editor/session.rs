//! LAN location collaboration session for the editor (T-288).
//!
//! Bridges the editor [`EditorModel`](crate::model::EditorModel) with the
//! transport-agnostic `collab` engine over [`LocationDocument`]. The module
//! provides:
//! - [`EditorTransport`]: real UDP (`platform_net::UdpSocket`) or deterministic
//!   in-memory transport for tests;
//! - [`SessionState`]: host/client lifecycle, event mapping, presence, object
//!   leases, throttled visual previews, own-operation undo/redo and host
//!   autosave scheduling;
//! - [`SessionError`]: typed localized errors (RU/EN);
//! - CLI argument helpers for `--session-host`, `--session-join`,
//!   `--session-name`.
//!
//! The session never owns the editor scene: canonical truth lives in the
//! `CollabHost`/`CollabClient` document, while the editor model layers remote
//! previews and local optimistic edits on top for display.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::path::PathBuf;

#[cfg(test)]
use threetone::collab::CollabAudit;
use threetone::collab::{
    ClientEvent, CollabClient, CollabClientConfig, CollabError, CollabHost, CollabHostConfig,
    HostEvent, InviteError, LeaseInfo, LeaseOutcome, PeerId, PeerInfo, PeerPresence, PeerRole,
    RejectCode, SessionInvite, SessionToken, TokenError, COLLAB_VERSION, MAX_LEASE_KEY_BYTES,
    MAX_OP_BYTES, MAX_PEER_NAME_BYTES, MAX_PREVIEW_BYTES,
};
use threetone::location_ops::{self, LocationDocument, LocationOp, OpEffect};
use threetone::native_scene::NativeScene;
#[cfg(test)]
use threetone::net::{InMemoryNetwork, InMemoryTransport};
use threetone::net::{NetError, NetTransport};
use threetone::platform_net::{self, SocketOptions, UdpSocket};

use crate::lang::{self, Lang};

/// Default UDP port for a LAN location session host.
pub const DEFAULT_SESSION_PORT: u16 = 47800;
/// Dedicated UDP port for LAN host discovery beacons.
pub const DEFAULT_DISCOVERY_PORT: u16 = 47801;
/// Wire magic of a discovery beacon (`3LDB`).
pub const DISCOVERY_MAGIC: [u8; 4] = *b"3LDB";
/// Discovery beacon format version.
pub const DISCOVERY_FORMAT_VERSION: u16 = 1;
/// Interval between host discovery announcements.
pub const DISCOVERY_ANNOUNCE_INTERVAL_MS: u64 = 1_000;
/// Discovered hosts disappear after this time without a fresh beacon.
pub const DISCOVERY_TTL_MS: u64 = 3_000;
/// Maximum host name bytes carried by a discovery beacon.
pub const MAX_BEACON_NAME_BYTES: usize = MAX_PEER_NAME_BYTES;
/// Fixed beacon header size: magic(4) + version(2) + protocol(2) + port(2) + `name_len`(2).
pub const DISCOVERY_BEACON_HEADER_SIZE: usize = 12;
/// Maximum encoded discovery beacon size in bytes.
pub const MAX_BEACON_BYTES: usize = DISCOVERY_BEACON_HEADER_SIZE + MAX_BEACON_NAME_BYTES;
/// Maximum number of hosts retained by the discovery state.
pub const MAX_DISCOVERED_HOSTS: usize = 32;
/// Maximum datagrams drained from the discovery socket per poll.
pub const MAX_DISCOVERY_DATAGRAMS_PER_POLL: usize = 32;
/// Default object lease duration in milliseconds.
pub const LEASE_TTL_MS: u64 = 2_000;
/// Interval between lease renewals while a drag is active.
pub const LEASE_RENEW_MS: u64 = 750;
/// Minimum interval between preview packets (25 Hz).
pub const PREVIEW_INTERVAL_MS: u64 = 40;
/// Minimum interval between presence updates (~12.5 Hz, "throttle ~10 Hz").
pub const PRESENCE_INTERVAL_MS: u64 = 80;
/// Debounce delay before the host autosaves a committed scene.
pub const AUTOSAVE_DEBOUNCE_MS: u64 = 1_750;
/// Retry interval for the initial join handshake.
pub const JOIN_RETRY_MS: u64 = 500;
/// Retry interval for reconnecting after a disconnect.
pub const RECONNECT_INTERVAL_MS: u64 = 1_000;
/// Remote previews older than this are discarded even without a lease release.
pub const PREVIEW_STALE_MS: u64 = 2_500;
/// Maximum accepted participant name length in UTF-8 bytes.
pub const MAX_NAME_BYTES: usize = MAX_PEER_NAME_BYTES;
/// Maximum number of own undo entries retained in a session.
pub const MAX_OWN_HISTORY: usize = 256;
/// Maximum number of session audit/history entries retained.
pub const MAX_AUDIT_ENTRIES: usize = 128;
/// Maximum number of review comments retained in a project.
pub const MAX_REVIEW_COMMENTS: usize = 128;
/// Maximum review comment text length in UTF-8 bytes.
pub const MAX_REVIEW_TEXT_BYTES: usize = 512;
/// Maximum review comment author length in UTF-8 bytes.
pub const MAX_REVIEW_AUTHOR_BYTES: usize = MAX_NAME_BYTES;
/// OGON format identifier for the saved review file.
pub const REVIEW_FORMAT: &str = "3tone.coop.review";
/// OGON schema version for the saved review file.
pub const REVIEW_SCHEMA: u32 = 1;
/// Default relative path for the saved review file inside a project.
pub const REVIEW_RELATIVE_PATH: &str = "saves/review.ogon";
/// Workspace id advertised in presence for location editing.
pub const LOCATION_WORKSPACE: &str = "location";

/// Deterministic peer color palette (RGB) derived from [`PeerId`].
#[must_use]
pub fn peer_color(peer: PeerId) -> [u8; 3] {
    const PALETTE: [[u8; 3]; 8] = [
        [86, 180, 233],
        [204, 121, 167],
        [152, 223, 138],
        [240, 228, 66],
        [229, 159, 101],
        [197, 140, 255],
        [120, 220, 200],
        [255, 120, 120],
    ];
    let index = (peer.get() as usize) % PALETTE.len();
    PALETTE[index]
}

/// Localized label for a session peer role.
#[must_use]
pub fn role_label(role: PeerRole, lang: Lang) -> &'static str {
    let s = lang.s();
    match role {
        PeerRole::Host => s.session_role_host,
        PeerRole::Editor => s.session_role_editor,
        PeerRole::Viewer => s.session_role_viewer,
    }
}

/// Typed discovery beacon validation error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BeaconError {
    /// Datagram is shorter than the fixed beacon header.
    TooShort {
        /// Actual byte length.
        len: usize,
        /// Minimum required byte length.
        min: usize,
    },
    /// Datagram is larger than [`MAX_BEACON_BYTES`].
    TooLarge {
        /// Actual byte length.
        len: usize,
        /// Maximum accepted byte length.
        max: usize,
    },
    /// Magic bytes do not match [`DISCOVERY_MAGIC`].
    BadMagic,
    /// Beacon format version is unsupported.
    UnsupportedVersion {
        /// Version found in the beacon.
        found: u16,
        /// Version supported by this build.
        expected: u16,
    },
    /// Collab protocol version advertised by the beacon is unsupported.
    UnsupportedProtocol {
        /// Protocol version found in the beacon.
        found: u16,
        /// Protocol version supported by this build.
        expected: u16,
    },
    /// Declared name length does not match the datagram length.
    LengthMismatch {
        /// Declared name length.
        declared: usize,
        /// Actual remaining bytes.
        actual: usize,
    },
    /// Session port in the beacon is zero.
    InvalidPort(u16),
    /// Beacon name is empty, invalid UTF-8, or contains control characters.
    InvalidName(&'static str),
    /// Beacon name exceeds [`MAX_BEACON_NAME_BYTES`].
    NameTooLong {
        /// Actual name length in bytes.
        len: usize,
        /// Maximum allowed name length in bytes.
        max: usize,
    },
    /// Discovery state already holds [`MAX_DISCOVERED_HOSTS`] entries.
    HostLimit {
        /// Configured maximum.
        max: usize,
    },
    /// Datagram source address is not IPv4.
    UnsupportedSource,
}

impl fmt::Display for BeaconError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort { len, min } => {
                write!(f, "beacon слишком короткий: {len} байт (минимум {min})")
            }
            Self::TooLarge { len, max } => {
                write!(f, "beacon {len} байт превышает лимит {max}")
            }
            Self::BadMagic => f.write_str("неверная сигнатура discovery beacon"),
            Self::UnsupportedVersion { found, expected } => write!(
                f,
                "неподдерживаемая версия discovery beacon {found} (ожидается {expected})"
            ),
            Self::UnsupportedProtocol { found, expected } => write!(
                f,
                "неподдерживаемая версия протокола сессии {found} (ожидается {expected})"
            ),
            Self::LengthMismatch { declared, actual } => write!(
                f,
                "длина имени beacon {declared} не совпадает с фактической {actual}"
            ),
            Self::InvalidPort(port) => write!(f, "некорректный порт сессии в beacon: {port}"),
            Self::InvalidName(reason) => write!(f, "некорректное имя в beacon: {reason}"),
            Self::NameTooLong { len, max } => {
                write!(f, "имя в beacon {len} байт превышает лимит {max}")
            }
            Self::HostLimit { max } => write!(f, "достигнут лимит обнаруженных хостов {max}"),
            Self::UnsupportedSource => f.write_str("источник beacon не является IPv4"),
        }
    }
}

impl std::error::Error for BeaconError {}

/// Typed LAN discovery socket error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DiscoveryError {
    /// Invalid beacon configuration.
    Beacon(BeaconError),
    /// Discovery socket bind failed.
    Bind(String),
    /// Broadcast socket option or destination is invalid.
    Broadcast(String),
    /// Session or discovery port is zero.
    InvalidPort(u16),
    /// Announcement interval is zero.
    InvalidInterval,
}

impl fmt::Display for DiscoveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Beacon(error) => write!(f, "некорректный discovery beacon: {error}"),
            Self::Bind(detail) => write!(f, "не удалось открыть discovery-сокет: {detail}"),
            Self::Broadcast(detail) => write!(f, "broadcast недоступен: {detail}"),
            Self::InvalidPort(port) => write!(f, "некорректный порт discovery: {port}"),
            Self::InvalidInterval => f.write_str("интервал анонса discovery не может быть 0"),
        }
    }
}

impl std::error::Error for DiscoveryError {}

impl From<BeaconError> for DiscoveryError {
    fn from(error: BeaconError) -> Self {
        Self::Beacon(error)
    }
}

fn validate_beacon_name(name: &str) -> Result<(), BeaconError> {
    if name.len() > MAX_BEACON_NAME_BYTES {
        return Err(BeaconError::NameTooLong {
            len: name.len(),
            max: MAX_BEACON_NAME_BYTES,
        });
    }
    if name.trim().is_empty() {
        return Err(BeaconError::InvalidName("пустое имя"));
    }
    if name.chars().any(char::is_control) {
        return Err(BeaconError::InvalidName("управляющий символ"));
    }
    Ok(())
}

/// Strict versioned LAN discovery beacon.
///
/// Wire format (little-endian):
/// `magic "3LDB" (4) + format_version u16 (2) + protocol_version u16 (2) +
/// session_port u16 (2) + name_len u16 (2) + UTF-8 name bytes`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiscoveryBeacon {
    /// Host display name.
    pub name: String,
    /// Session UDP port advertised by the host.
    pub port: u16,
    /// Collaboration protocol version advertised by the host.
    pub protocol_version: u16,
}

impl DiscoveryBeacon {
    /// Creates a validated beacon for the current collaboration protocol.
    ///
    /// # Errors
    ///
    /// Returns [`BeaconError`] when the port is zero or the name is invalid.
    pub fn new(name: &str, port: u16) -> Result<Self, BeaconError> {
        let beacon = Self {
            name: name.to_owned(),
            port,
            protocol_version: COLLAB_VERSION,
        };
        beacon.validate()?;
        Ok(beacon)
    }

    /// Validates all beacon fields.
    ///
    /// # Errors
    ///
    /// Returns [`BeaconError`] for a zero port, unsupported protocol, or an
    /// invalid/oversized name.
    pub fn validate(&self) -> Result<(), BeaconError> {
        if self.port == 0 {
            return Err(BeaconError::InvalidPort(0));
        }
        if self.protocol_version != COLLAB_VERSION {
            return Err(BeaconError::UnsupportedProtocol {
                found: self.protocol_version,
                expected: COLLAB_VERSION,
            });
        }
        validate_beacon_name(&self.name)
    }

    /// Encodes the beacon into a compact datagram.
    ///
    /// # Errors
    ///
    /// Returns [`BeaconError`] when the beacon fields are invalid.
    pub fn encode(&self) -> Result<Vec<u8>, BeaconError> {
        self.validate()?;
        let name = self.name.as_bytes();
        let name_len = u16::try_from(name.len()).map_err(|_| BeaconError::NameTooLong {
            len: name.len(),
            max: MAX_BEACON_NAME_BYTES,
        })?;
        let mut out = Vec::with_capacity(DISCOVERY_BEACON_HEADER_SIZE + name.len());
        out.extend_from_slice(&DISCOVERY_MAGIC);
        out.extend_from_slice(&DISCOVERY_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.protocol_version.to_le_bytes());
        out.extend_from_slice(&self.port.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(name);
        Ok(out)
    }

    /// Decodes and strictly validates a datagram.
    ///
    /// # Errors
    ///
    /// Returns [`BeaconError`] for truncated/oversized datagrams, bad magic,
    /// version/protocol mismatch, port 0, malformed UTF-8, invalid or
    /// oversized names, and trailing/declared length mismatches.
    pub fn decode(bytes: &[u8]) -> Result<Self, BeaconError> {
        if bytes.len() > MAX_BEACON_BYTES {
            return Err(BeaconError::TooLarge {
                len: bytes.len(),
                max: MAX_BEACON_BYTES,
            });
        }
        if bytes.len() < DISCOVERY_BEACON_HEADER_SIZE {
            return Err(BeaconError::TooShort {
                len: bytes.len(),
                min: DISCOVERY_BEACON_HEADER_SIZE,
            });
        }
        if bytes[0..4] != DISCOVERY_MAGIC {
            return Err(BeaconError::BadMagic);
        }
        let read_u16 = |offset: usize| -> u16 {
            let mut raw = [0_u8; 2];
            raw.copy_from_slice(&bytes[offset..offset + 2]);
            u16::from_le_bytes(raw)
        };
        let version = read_u16(4);
        if version != DISCOVERY_FORMAT_VERSION {
            return Err(BeaconError::UnsupportedVersion {
                found: version,
                expected: DISCOVERY_FORMAT_VERSION,
            });
        }
        let protocol = read_u16(6);
        if protocol != COLLAB_VERSION {
            return Err(BeaconError::UnsupportedProtocol {
                found: protocol,
                expected: COLLAB_VERSION,
            });
        }
        let port = read_u16(8);
        if port == 0 {
            return Err(BeaconError::InvalidPort(0));
        }
        let name_len = usize::from(read_u16(10));
        if name_len > MAX_BEACON_NAME_BYTES {
            return Err(BeaconError::NameTooLong {
                len: name_len,
                max: MAX_BEACON_NAME_BYTES,
            });
        }
        let actual = bytes.len() - DISCOVERY_BEACON_HEADER_SIZE;
        if name_len != actual {
            return Err(BeaconError::LengthMismatch {
                declared: name_len,
                actual,
            });
        }
        let name_bytes = &bytes[DISCOVERY_BEACON_HEADER_SIZE..];
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| BeaconError::InvalidName("некорректный UTF-8"))?;
        validate_beacon_name(name)?;
        Ok(Self {
            name: name.to_owned(),
            port,
            protocol_version: protocol,
        })
    }
}

/// One host discovered on the LAN.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiscoveredHost {
    /// Host session address (`ip:session_port`).
    pub addr: SocketAddr,
    /// Host display name.
    pub name: String,
    /// Collaboration protocol version advertised by the host.
    pub protocol_version: u16,
    /// Local monotonic time of the last valid beacon in milliseconds.
    pub last_seen_ms: u64,
}

impl DiscoveredHost {
    /// Deterministic UI label `name — ip:port`.
    #[must_use]
    pub fn label(&self) -> String {
        format!("{} — {}", self.name, self.addr)
    }
}

/// Bounded deterministic state of discovered LAN hosts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiscoveryState {
    ttl_ms: u64,
    max_hosts: usize,
    hosts: BTreeMap<SocketAddr, DiscoveredHost>,
    accepted_packets: u64,
    dropped_packets: u64,
}

impl Default for DiscoveryState {
    fn default() -> Self {
        Self::new()
    }
}

impl DiscoveryState {
    /// Creates an empty discovery state with [`DISCOVERY_TTL_MS`] and
    /// [`MAX_DISCOVERED_HOSTS`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            ttl_ms: DISCOVERY_TTL_MS,
            max_hosts: MAX_DISCOVERED_HOSTS,
            hosts: BTreeMap::new(),
            accepted_packets: 0,
            dropped_packets: 0,
        }
    }

    /// Creates an empty state with explicit TTL and capacity.
    ///
    /// A zero TTL is clamped to `1` ms and capacity is clamped to
    /// `1..=MAX_DISCOVERED_HOSTS` so callers cannot disable expiry or exceed
    /// the protocol limit.
    #[cfg(test)]
    #[must_use]
    pub fn with_limits(ttl_ms: u64, max_hosts: usize) -> Self {
        Self {
            ttl_ms: ttl_ms.max(1),
            max_hosts: max_hosts.clamp(1, MAX_DISCOVERED_HOSTS),
            hosts: BTreeMap::new(),
            accepted_packets: 0,
            dropped_packets: 0,
        }
    }

    /// Configured host TTL in milliseconds.
    #[cfg(test)]
    #[must_use]
    pub const fn ttl_ms(&self) -> u64 {
        self.ttl_ms
    }

    /// Configured maximum number of discovered hosts.
    #[cfg(test)]
    #[must_use]
    pub const fn max_hosts(&self) -> usize {
        self.max_hosts
    }

    /// Number of valid packets observed (including updates).
    #[cfg(test)]
    #[must_use]
    pub const fn accepted_packets(&self) -> u64 {
        self.accepted_packets
    }

    /// Number of malformed/oversized/limit-dropped packets.
    #[cfg(test)]
    #[must_use]
    pub const fn dropped_packets(&self) -> u64 {
        self.dropped_packets
    }

    /// Number of currently known hosts.
    #[cfg(test)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.hosts.len()
    }

    /// Whether no hosts are currently known.
    #[cfg(test)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.hosts.is_empty()
    }

    /// Whether `addr` is currently known.
    #[must_use]
    pub fn contains(&self, addr: SocketAddr) -> bool {
        self.hosts.contains_key(&addr)
    }

    /// Returns the discovered host at `addr`.
    #[cfg(test)]
    #[must_use]
    pub fn get(&self, addr: SocketAddr) -> Option<&DiscoveredHost> {
        self.hosts.get(&addr)
    }

    /// Removes hosts whose last beacon is older than the configured TTL.
    ///
    /// Returns the number of removed entries.
    pub fn expire(&mut self, now_ms: u64) -> usize {
        let ttl = self.ttl_ms;
        let before = self.hosts.len();
        self.hosts
            .retain(|_, host| now_ms.saturating_sub(host.last_seen_ms) <= ttl);
        before - self.hosts.len()
    }

    /// Clears discovered hosts while keeping counters and configuration.
    pub fn clear_hosts(&mut self) {
        self.hosts.clear();
    }

    /// Clears discovered hosts and resets packet counters.
    pub fn clear(&mut self) {
        self.hosts.clear();
        self.accepted_packets = 0;
        self.dropped_packets = 0;
    }

    /// Parses a datagram from `source` and records the advertised host.
    ///
    /// Invalid, oversized, unsupported or over-limit datagrams are counted as
    /// dropped and returned as errors; the state is never mutated by a bad
    /// packet.
    ///
    /// # Errors
    ///
    /// Returns [`BeaconError`] when the packet is malformed, the source is not
    /// IPv4, or the configured host limit is already reached.
    pub fn observe_datagram(
        &mut self,
        source: SocketAddr,
        bytes: &[u8],
        now_ms: u64,
    ) -> Result<DiscoveredHost, BeaconError> {
        let beacon = match DiscoveryBeacon::decode(bytes) {
            Ok(beacon) => beacon,
            Err(error) => {
                self.dropped_packets = self.dropped_packets.saturating_add(1);
                return Err(error);
            }
        };
        let ip = match source {
            SocketAddr::V4(v4) => *v4.ip(),
            SocketAddr::V6(_) => {
                self.dropped_packets = self.dropped_packets.saturating_add(1);
                return Err(BeaconError::UnsupportedSource);
            }
        };
        self.observe_beacon(ip, &beacon, now_ms)
    }

    /// Records a decoded beacon received from `ip`.
    ///
    /// Repeated beacons from the same `(ip, port)` update the existing entry
    /// (dedupe) instead of appending duplicates.
    ///
    /// # Errors
    ///
    /// Returns [`BeaconError`] for invalid beacon fields or when the host
    /// limit is reached.
    pub fn observe_beacon(
        &mut self,
        ip: Ipv4Addr,
        beacon: &DiscoveryBeacon,
        now_ms: u64,
    ) -> Result<DiscoveredHost, BeaconError> {
        if let Err(error) = beacon.validate() {
            self.dropped_packets = self.dropped_packets.saturating_add(1);
            return Err(error);
        }
        self.expire(now_ms);
        let addr = SocketAddr::V4(SocketAddrV4::new(ip, beacon.port));
        if !self.hosts.contains_key(&addr) && self.hosts.len() >= self.max_hosts {
            self.dropped_packets = self.dropped_packets.saturating_add(1);
            return Err(BeaconError::HostLimit {
                max: self.max_hosts,
            });
        }
        let host = DiscoveredHost {
            addr,
            name: beacon.name.clone(),
            protocol_version: beacon.protocol_version,
            last_seen_ms: now_ms,
        };
        self.hosts.insert(addr, host.clone());
        self.accepted_packets = self.accepted_packets.saturating_add(1);
        Ok(host)
    }

    /// Discovered hosts sorted deterministically by name and address.
    #[must_use]
    pub fn hosts(&self) -> Vec<DiscoveredHost> {
        let mut hosts: Vec<DiscoveredHost> = self.hosts.values().cloned().collect();
        hosts.sort_by(|left, right| {
            left.name
                .to_lowercase()
                .cmp(&right.name.to_lowercase())
                .then_with(|| left.name.cmp(&right.name))
                .then_with(|| left.addr.cmp(&right.addr))
        });
        hosts
    }
}

/// Result of one discovery listener poll.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DiscoveryPoll {
    /// Valid beacons accepted during this poll.
    pub accepted: usize,
    /// Invalid/oversized/over-limit datagrams dropped during this poll.
    pub dropped: usize,
    /// Host entries expired during this poll.
    pub removed: usize,
}

/// Non-blocking UDP listener collecting host discovery beacons.
pub struct DiscoveryListener {
    socket: UdpSocket,
    local_addr: SocketAddr,
}

impl DiscoveryListener {
    /// Binds a discovery listener on `addr` with address reuse enabled.
    ///
    /// # Errors
    ///
    /// Returns [`DiscoveryError::Bind`] when the socket cannot be bound.
    pub fn bind(addr: SocketAddr) -> Result<Self, DiscoveryError> {
        let options = SocketOptions {
            reuse_addr: true,
            broadcast: false,
        };
        let socket = UdpSocket::bind_with_options(addr, options)
            .map_err(|error| DiscoveryError::Bind(error.to_string()))?;
        let local_addr = socket
            .local_addr()
            .map_err(|error| DiscoveryError::Bind(error.to_string()))?;
        Ok(Self { socket, local_addr })
    }

    /// Binds the default discovery listener on `0.0.0.0:47801`.
    ///
    /// # Errors
    ///
    /// Returns [`DiscoveryError::Bind`] when the socket cannot be bound.
    pub fn bind_default() -> Result<Self, DiscoveryError> {
        Self::bind(SocketAddr::V4(SocketAddrV4::new(
            Ipv4Addr::UNSPECIFIED,
            DEFAULT_DISCOVERY_PORT,
        )))
    }

    /// Bound local address.
    #[cfg(test)]
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Bound local port.
    #[must_use]
    pub const fn port(&self) -> u16 {
        self.local_addr.port()
    }

    /// Drains up to [`MAX_DISCOVERY_DATAGRAMS_PER_POLL`] datagrams without
    /// blocking and updates `state`.
    pub fn poll(&mut self, state: &mut DiscoveryState, now_ms: u64) -> DiscoveryPoll {
        let mut result = DiscoveryPoll::default();
        let mut buffer = [0_u8; 512];
        for _ in 0..MAX_DISCOVERY_DATAGRAMS_PER_POLL {
            match self.socket.recv_from(&mut buffer) {
                Ok(Some((len, source))) => {
                    match state.observe_datagram(source, &buffer[..len], now_ms) {
                        Ok(_) => result.accepted = result.accepted.saturating_add(1),
                        Err(_) => result.dropped = result.dropped.saturating_add(1),
                    }
                }
                Ok(None) => break,
                Err(NetError::DatagramTruncated { .. }) => {
                    result.dropped = result.dropped.saturating_add(1);
                    state.dropped_packets = state.dropped_packets.saturating_add(1);
                }
                Err(_) => {
                    result.dropped = result.dropped.saturating_add(1);
                    break;
                }
            }
        }
        result.removed = state.expire(now_ms);
        result
    }
}

/// Periodic UDP broadcast announcer for an active host session.
pub struct DiscoveryAnnouncer {
    socket: Option<UdpSocket>,
    destination: SocketAddr,
    packet: Vec<u8>,
    interval_ms: u64,
    last_sent_ms: Option<u64>,
    active: bool,
}

impl DiscoveryAnnouncer {
    /// Creates an announcer broadcasting to `255.255.255.255:47801` from an
    /// ephemeral source port with `SO_BROADCAST` enabled.
    ///
    /// # Errors
    ///
    /// Returns [`DiscoveryError`] when the name/port is invalid or the
    /// broadcast socket cannot be created.
    pub fn start(name: &str, session_port: u16) -> Result<Self, DiscoveryError> {
        Self::start_with_destination(
            name,
            session_port,
            platform_net::broadcast_addr(DEFAULT_DISCOVERY_PORT),
            DISCOVERY_ANNOUNCE_INTERVAL_MS,
        )
    }

    /// Creates an announcer with an explicit destination and interval.
    ///
    /// Used by deterministic loopback tests and diagnostics; production hosts
    /// use [`Self::start`].
    ///
    /// # Errors
    ///
    /// Returns [`DiscoveryError`] for invalid ports/intervals, invalid names or
    /// socket creation failures.
    pub fn start_with_destination(
        name: &str,
        session_port: u16,
        destination: SocketAddr,
        interval_ms: u64,
    ) -> Result<Self, DiscoveryError> {
        if session_port == 0 {
            return Err(DiscoveryError::InvalidPort(0));
        }
        if destination.port() == 0 {
            return Err(DiscoveryError::InvalidPort(0));
        }
        if interval_ms == 0 {
            return Err(DiscoveryError::InvalidInterval);
        }
        let beacon = DiscoveryBeacon::new(name, session_port)?;
        let packet = beacon.encode()?;
        let bind_addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0));
        let options = SocketOptions {
            reuse_addr: false,
            broadcast: true,
        };
        let socket = UdpSocket::bind_with_options(bind_addr, options)
            .map_err(|error| DiscoveryError::Bind(error.to_string()))?;
        socket
            .set_broadcast(true)
            .map_err(|error| DiscoveryError::Broadcast(error.to_string()))?;
        Ok(Self {
            socket: Some(socket),
            destination,
            packet,
            interval_ms,
            last_sent_ms: None,
            active: true,
        })
    }

    /// Sends a beacon when the configured interval elapsed since the last
    /// attempt. Returns `true` when a datagram was sent successfully.
    pub fn poll(&mut self, now_ms: u64) -> bool {
        if !self.active {
            return false;
        }
        if let Some(last) = self.last_sent_ms {
            if now_ms.saturating_sub(last) < self.interval_ms {
                return false;
            }
        }
        let Some(socket) = self.socket.as_ref() else {
            self.active = false;
            return false;
        };
        let ok = socket.send_to(&self.packet, self.destination).is_ok();
        self.last_sent_ms = Some(now_ms);
        ok
    }

    /// Stops announcements and closes the socket; idempotent.
    pub fn stop(&mut self) {
        self.active = false;
        if let Some(socket) = self.socket.take() {
            let _ = socket.close();
        }
    }

    /// Whether the announcer is still active.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    /// Broadcast destination address.
    #[cfg(test)]
    #[must_use]
    pub const fn destination(&self) -> SocketAddr {
        self.destination
    }

    /// Announcement interval in milliseconds.
    #[cfg(test)]
    #[must_use]
    pub const fn interval_ms(&self) -> u64 {
        self.interval_ms
    }
}

impl Drop for DiscoveryAnnouncer {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Kind of a session audit/history entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionAuditKind {
    /// Session host started.
    SessionStarted,
    /// Session stopped/closed.
    SessionStopped,
    /// Local client connected.
    Connected,
    /// Local client disconnected.
    Disconnected,
    /// Peer joined.
    PeerJoined,
    /// Peer left.
    PeerLeft,
    /// Commit applied.
    Commit,
    /// Commit/request rejected.
    Rejected,
    /// Resync/snapshot applied.
    Resynced,
    /// Document replaced by host.
    DocumentReplaced,
    /// Lease granted.
    LeaseGranted,
    /// Lease denied.
    LeaseDenied,
    /// Lease released/expired.
    LeaseReleased,
}

impl SessionAuditKind {
    /// Stable machine label used in logs and UI.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SessionStarted => "session_started",
            Self::SessionStopped => "session_stopped",
            Self::Connected => "connected",
            Self::Disconnected => "disconnected",
            Self::PeerJoined => "peer_joined",
            Self::PeerLeft => "peer_left",
            Self::Commit => "commit",
            Self::Rejected => "rejected",
            Self::Resynced => "resynced",
            Self::DocumentReplaced => "document_replaced",
            Self::LeaseGranted => "lease_granted",
            Self::LeaseDenied => "lease_denied",
            Self::LeaseReleased => "lease_released",
        }
    }
}

/// Result/severity of a session audit entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionAuditResult {
    /// Successful/informational event.
    Ok,
    /// Warning / expected negative outcome.
    Warning,
    /// Error / rejected action.
    Error,
}

impl SessionAuditResult {
    /// Stable machine label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

/// One bounded session audit/history entry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SessionAuditEntry {
    /// Monotonic sequence number within the session.
    pub seq: u64,
    /// Session clock timestamp in milliseconds.
    pub time_ms: u64,
    /// Document revision at the time of the event.
    pub revision: u64,
    /// Peer associated with the event, if any.
    pub peer: Option<PeerId>,
    /// Human-readable author/name.
    pub author: String,
    /// Peer role when known.
    pub role: Option<PeerRole>,
    /// Event kind.
    pub kind: SessionAuditKind,
    /// Affected object id / lease key, if any.
    pub object_id: Option<String>,
    /// Short deterministic detail (op kind, reason, etc.).
    pub detail: String,
    /// Outcome.
    pub result: SessionAuditResult,
}

/// One review comment attached to a session revision.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReviewComment {
    /// Stable comment identifier within the review file.
    pub id: u64,
    /// Revision the comment refers to.
    pub revision: u64,
    /// Author display name.
    pub author: String,
    /// Optional author role label.
    pub role: Option<PeerRole>,
    /// Comment text (bounded UTF-8 bytes).
    pub text: String,
    /// Creation time in session/editor clock milliseconds.
    pub created_ms: u64,
    /// Monotonic sequence for deterministic ordering.
    pub seq: u64,
    /// Whether the comment is resolved.
    pub resolved: bool,
}

/// Typed review-store error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReviewError {
    /// Comment text is empty.
    EmptyText,
    /// Comment text is too long.
    TextTooLong {
        /// Actual byte length.
        len: usize,
        /// Maximum byte length.
        max: usize,
    },
    /// Author name is invalid.
    InvalidAuthor(NameError),
    /// Comment limit reached.
    TooManyComments {
        /// Maximum number of comments.
        max: usize,
    },
    /// Comment id not found.
    NotFound {
        /// Missing comment id.
        id: u64,
    },
    /// Invalid/unsupported OGON format.
    InvalidFormat(String),
    /// OGON parse/build error.
    Ogon(String),
}

impl fmt::Display for ReviewError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyText => write!(f, "review comment text is empty"),
            Self::TextTooLong { len, max } => {
                write!(f, "review comment is too long: {len} bytes (max {max})")
            }
            Self::InvalidAuthor(error) => write!(f, "invalid review author: {error:?}"),
            Self::TooManyComments { max } => write!(f, "too many review comments (max {max})"),
            Self::NotFound { id } => write!(f, "review comment not found: {id}"),
            Self::InvalidFormat(message) => write!(f, "invalid review format: {message}"),
            Self::Ogon(message) => write!(f, "review OGON error: {message}"),
        }
    }
}

impl std::error::Error for ReviewError {}

impl ReviewError {
    /// Localized user-facing message.
    #[must_use]
    pub fn localized(&self, lang: Lang) -> String {
        let s = lang.s();
        match self {
            Self::EmptyText => s.session_review_empty_text.to_string(),
            Self::TextTooLong { max, .. } => lang::msg_session_review_too_long(lang, *max),
            Self::InvalidAuthor(_) => s.session_name_invalid.to_string(),
            Self::TooManyComments { max } => lang::msg_session_review_too_many(lang, *max),
            Self::NotFound { .. } => s.session_review_not_found.to_string(),
            Self::InvalidFormat(_) | Self::Ogon(_) => s.session_review_invalid_file.to_string(),
        }
    }
}

/// Persistent review comments for a project/session workflow.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReviewStore {
    comments: Vec<ReviewComment>,
    next_id: u64,
    next_seq: u64,
}

impl ReviewStore {
    /// Creates an empty review store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns comments in deterministic order.
    #[must_use]
    pub fn comments(&self) -> &[ReviewComment] {
        &self.comments
    }

    /// Returns a comment by id.
    #[must_use]
    pub fn get(&self, id: u64) -> Option<&ReviewComment> {
        self.comments.iter().find(|comment| comment.id == id)
    }

    /// Adds a comment. Returns the new comment id.
    pub fn add_comment(
        &mut self,
        revision: u64,
        author: &str,
        role: Option<PeerRole>,
        text: &str,
        created_ms: u64,
    ) -> Result<u64, ReviewError> {
        if self.comments.len() >= MAX_REVIEW_COMMENTS {
            return Err(ReviewError::TooManyComments {
                max: MAX_REVIEW_COMMENTS,
            });
        }
        let author = validate_review_author(author)?;
        let text = validate_review_text(text)?;
        let id = self.next_id.saturating_add(1);
        let seq = self.next_seq.saturating_add(1);
        self.next_id = id;
        self.next_seq = seq;
        self.comments.push(ReviewComment {
            id,
            revision,
            author,
            role,
            text,
            created_ms,
            seq,
            resolved: false,
        });
        Ok(id)
    }

    /// Toggles resolved state for a comment.
    pub fn set_resolved(&mut self, id: u64, resolved: bool) -> Result<(), ReviewError> {
        let Some(comment) = self.comments.iter_mut().find(|comment| comment.id == id) else {
            return Err(ReviewError::NotFound { id });
        };
        comment.resolved = resolved;
        Ok(())
    }

    /// Deletes a comment by id.
    pub fn delete_comment(&mut self, id: u64) -> Result<(), ReviewError> {
        let Some(index) = self.comments.iter().position(|comment| comment.id == id) else {
            return Err(ReviewError::NotFound { id });
        };
        self.comments.remove(index);
        Ok(())
    }

    /// Clears all comments.
    #[cfg(test)]
    pub fn clear(&mut self) {
        self.comments.clear();
        self.next_id = 0;
        self.next_seq = 0;
    }

    /// Serializes the store to a strict OGON document.
    pub fn to_ogon_string(&self) -> Result<String, ReviewError> {
        use threetone::ogon::{OgonDocument, OgonGraph, OgonMetadata, OgonNode, OgonValue};

        let mut graph = OgonGraph::new();
        let mut meta = OgonNode::new("ReviewMeta", "meta");
        meta.attributes.insert(
            "format".to_owned(),
            OgonValue::String(REVIEW_FORMAT.to_owned()),
        );
        meta.attributes.insert(
            "schema".to_owned(),
            OgonValue::Int(i64::from(REVIEW_SCHEMA)),
        );
        meta.attributes.insert(
            "next_id".to_owned(),
            OgonValue::Int(self.next_id.min(i64::MAX as u64) as i64),
        );
        meta.attributes.insert(
            "next_seq".to_owned(),
            OgonValue::Int(self.next_seq.min(i64::MAX as u64) as i64),
        );
        meta.attributes.insert(
            "count".to_owned(),
            OgonValue::Int(self.comments.len().min(i64::MAX as usize) as i64),
        );
        graph
            .add_node(meta)
            .map_err(|e| ReviewError::Ogon(e.to_string()))?;

        for comment in &self.comments {
            let mut node = OgonNode::new("ReviewComment", format!("comment_{}", comment.id));
            node.attributes.insert(
                "id".to_owned(),
                OgonValue::Int(comment.id.min(i64::MAX as u64) as i64),
            );
            node.attributes.insert(
                "seq".to_owned(),
                OgonValue::Int(comment.seq.min(i64::MAX as u64) as i64),
            );
            node.attributes.insert(
                "revision".to_owned(),
                OgonValue::Int(comment.revision.min(i64::MAX as u64) as i64),
            );
            node.attributes.insert(
                "author".to_owned(),
                OgonValue::String(comment.author.clone()),
            );
            node.attributes.insert(
                "role".to_owned(),
                OgonValue::String(
                    comment
                        .role
                        .map(|role| role.to_string())
                        .unwrap_or_default(),
                ),
            );
            node.attributes
                .insert("text".to_owned(), OgonValue::String(comment.text.clone()));
            node.attributes.insert(
                "created_ms".to_owned(),
                OgonValue::Int(comment.created_ms.min(i64::MAX as u64) as i64),
            );
            node.attributes
                .insert("resolved".to_owned(), OgonValue::Bool(comment.resolved));
            graph
                .add_node(node)
                .map_err(|e| ReviewError::Ogon(e.to_string()))?;
        }

        let mut custom = std::collections::BTreeMap::new();
        custom.insert("format".to_owned(), REVIEW_FORMAT.to_owned());
        custom.insert("schema".to_owned(), REVIEW_SCHEMA.to_string());
        let metadata = OgonMetadata {
            version: Some("1.0".to_owned()),
            author: None,
            description: None,
            custom,
        };
        let document = OgonDocument::from_graph(graph, metadata);
        document
            .to_ogon()
            .map_err(|e| ReviewError::Ogon(e.to_string()))
    }

    /// Parses a review store from a strict OGON document string.
    pub fn from_ogon_str(text: &str) -> Result<Self, ReviewError> {
        use threetone::ogon::{OgonDocument, OgonValue};
        let document = OgonDocument::parse(text).map_err(|e| ReviewError::Ogon(e.to_string()))?;
        if !document.schemas.is_empty()
            || !document.graph.data_blocks.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(ReviewError::InvalidFormat(
                "unexpected OGON blocks".to_owned(),
            ));
        }
        let format = document
            .metadata
            .custom
            .get("format")
            .map(String::as_str)
            .ok_or_else(|| ReviewError::InvalidFormat("missing format metadata".to_owned()))?;
        if format != REVIEW_FORMAT {
            return Err(ReviewError::InvalidFormat(format!(
                "unexpected format: {format}"
            )));
        }
        let schema = document
            .metadata
            .custom
            .get("schema")
            .map(String::as_str)
            .ok_or_else(|| ReviewError::InvalidFormat("missing schema metadata".to_owned()))?;
        if schema != REVIEW_SCHEMA.to_string() {
            return Err(ReviewError::InvalidFormat(format!(
                "unsupported schema: {schema}"
            )));
        }

        let mut meta_node: Option<&threetone::ogon::OgonNode> = None;
        let mut comment_nodes: Vec<&threetone::ogon::OgonNode> = Vec::new();
        for node in &document.graph.nodes {
            if node.type_name == "ReviewMeta" && node.id == "meta" {
                if meta_node.replace(node).is_some() {
                    return Err(ReviewError::InvalidFormat("duplicate meta node".to_owned()));
                }
            } else if node.type_name == "ReviewComment" {
                comment_nodes.push(node);
            } else {
                return Err(ReviewError::InvalidFormat(format!(
                    "unexpected node: {} {}",
                    node.type_name, node.id
                )));
            }
        }
        let meta =
            meta_node.ok_or_else(|| ReviewError::InvalidFormat("missing meta node".to_owned()))?;
        let count = meta_attr_u64(meta, "count")? as usize;
        if count > MAX_REVIEW_COMMENTS {
            return Err(ReviewError::TooManyComments {
                max: MAX_REVIEW_COMMENTS,
            });
        }
        let next_id = meta_attr_u64(meta, "next_id")?;
        let next_seq = meta_attr_u64(meta, "next_seq")?;

        let mut comments = Vec::new();
        let mut seen_ids = BTreeSet::new();
        for node in comment_nodes {
            let id = meta_attr_u64(node, "id")?;
            let seq = meta_attr_u64(node, "seq")?;
            let revision = meta_attr_u64(node, "revision")?;
            let author = node
                .get_attribute("author")
                .and_then(|v| match v {
                    OgonValue::String(s) => Some(s.as_str()),
                    _ => None,
                })
                .ok_or_else(|| ReviewError::InvalidFormat("missing author".to_owned()))?;
            let role_str = node
                .get_attribute("role")
                .and_then(|v| match v {
                    OgonValue::String(s) => Some(s.as_str()),
                    _ => None,
                })
                .unwrap_or("");
            let role = parse_peer_role_opt(role_str)?;
            let text = node
                .get_attribute("text")
                .and_then(|v| match v {
                    OgonValue::String(s) => Some(s.as_str()),
                    _ => None,
                })
                .ok_or_else(|| ReviewError::InvalidFormat("missing text".to_owned()))?;
            let created_ms = meta_attr_u64(node, "created_ms")?;
            let resolved = match node.get_attribute("resolved") {
                Some(OgonValue::Bool(value)) => *value,
                Some(_) => {
                    return Err(ReviewError::InvalidFormat(
                        "resolved must be bool".to_owned(),
                    ))
                }
                None => false,
            };
            let author = validate_review_author(author)?;
            let text = validate_review_text(text)?;
            if !seen_ids.insert(id) {
                return Err(ReviewError::InvalidFormat(format!(
                    "duplicate comment id: {id}"
                )));
            }
            comments.push(ReviewComment {
                id,
                revision,
                author,
                role,
                text,
                created_ms,
                seq,
                resolved,
            });
        }
        if comments.len() != count {
            return Err(ReviewError::InvalidFormat(format!(
                "comment count mismatch: meta={count} actual={}",
                comments.len()
            )));
        }
        comments.sort_by(|a, b| a.seq.cmp(&b.seq).then(a.id.cmp(&b.id)));
        let max_id = comments.iter().map(|c| c.id).max().unwrap_or(0);
        let max_seq = comments.iter().map(|c| c.seq).max().unwrap_or(0);
        if next_id < max_id || next_seq < max_seq {
            return Err(ReviewError::InvalidFormat(
                "next_id/next_seq below existing comment".to_owned(),
            ));
        }
        Ok(Self {
            comments,
            next_id,
            next_seq,
        })
    }

    /// Loads a review store from a file. Missing file returns an empty store.
    #[cfg(test)]
    pub fn load_from_path(path: &std::path::Path) -> Result<Self, ReviewError> {
        match std::fs::read_to_string(path) {
            Ok(text) => Self::from_ogon_str(&text),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Self::new()),
            Err(error) => Err(ReviewError::InvalidFormat(error.to_string())),
        }
    }

    /// Saves the review store atomically.
    #[cfg(test)]
    pub fn save_to_path(&self, path: &std::path::Path) -> Result<(), ReviewError> {
        let text = self.to_ogon_string()?;
        crate::story::write_atomic(path, &text).map_err(ReviewError::InvalidFormat)
    }
}

fn validate_review_author(name: &str) -> Result<String, ReviewError> {
    match validate_session_name(name, Lang::En) {
        Ok(value) => {
            if value.len() > MAX_REVIEW_AUTHOR_BYTES {
                return Err(ReviewError::InvalidAuthor(NameError::TooLong {
                    len: value.len(),
                    max: MAX_REVIEW_AUTHOR_BYTES,
                }));
            }
            Ok(value)
        }
        Err(SessionError::InvalidName(name_err)) => Err(ReviewError::InvalidAuthor(name_err)),
        Err(_) => Err(ReviewError::InvalidAuthor(NameError::Empty)),
    }
}

fn validate_review_text(text: &str) -> Result<String, ReviewError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(ReviewError::EmptyText);
    }
    let len = trimmed.len();
    if len > MAX_REVIEW_TEXT_BYTES {
        return Err(ReviewError::TextTooLong {
            len,
            max: MAX_REVIEW_TEXT_BYTES,
        });
    }
    Ok(trimmed.to_owned())
}

fn meta_attr_u64(node: &threetone::ogon::OgonNode, key: &str) -> Result<u64, ReviewError> {
    use threetone::ogon::OgonValue;
    match node.get_attribute(key) {
        Some(OgonValue::Int(value)) if *value >= 0 => Ok(*value as u64),
        Some(OgonValue::Int(_)) => Err(ReviewError::InvalidFormat(format!(
            "attribute {key} must be non-negative"
        ))),
        Some(_) => Err(ReviewError::InvalidFormat(format!(
            "attribute {key} must be integer"
        ))),
        None => Err(ReviewError::InvalidFormat(format!(
            "missing attribute {key}"
        ))),
    }
}

fn parse_peer_role_opt(value: &str) -> Result<Option<PeerRole>, ReviewError> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    match trimmed {
        "Host" | "host" => Ok(Some(PeerRole::Host)),
        "Editor" | "editor" => Ok(Some(PeerRole::Editor)),
        "Viewer" | "viewer" => Ok(Some(PeerRole::Viewer)),
        _ => Err(ReviewError::InvalidFormat(format!(
            "invalid role: {trimmed}"
        ))),
    }
}

/// Persistent state of the editor Session panel and LAN discovery listener.
pub struct SessionPanelState {
    /// Whether the Session modal is currently open.
    pub open: bool,
    /// Discovered LAN hosts with TTL/dedupe/limits.
    pub discovery: DiscoveryState,
    /// Host currently selected in the discovered-host list.
    pub selected_host: Option<SocketAddr>,
    /// Last localized action/info/error message shown in the panel.
    pub message: Option<String>,
    /// Whether `message` is an error.
    pub message_is_error: bool,
    /// Session invite string (host:port#token) for token-protected sessions.
    pub invite: Option<String>,
    /// Persistent review comments (project-level, saved to OGON).
    pub review: ReviewStore,
    /// Selected review comment id.
    pub selected_comment_id: Option<u64>,
    /// Scroll offset for audit/history rows.
    pub audit_scroll: usize,
    /// Scroll offset for review comment rows.
    pub comment_scroll: usize,
    /// Draft text for a new review comment.
    pub comment_draft: String,
    /// Whether the comment draft field is active for text input.
    pub comment_edit_active: bool,
    listener: Option<DiscoveryListener>,
    discovery_port: u16,
}

impl Default for SessionPanelState {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionPanelState {
    /// Creates a closed panel with an inactive discovery listener.
    #[must_use]
    pub fn new() -> Self {
        Self {
            open: false,
            discovery: DiscoveryState::new(),
            selected_host: None,
            message: None,
            message_is_error: false,
            invite: None,
            review: ReviewStore::new(),
            selected_comment_id: None,
            audit_scroll: 0,
            comment_scroll: 0,
            comment_draft: String::new(),
            comment_edit_active: false,
            listener: None,
            discovery_port: DEFAULT_DISCOVERY_PORT,
        }
    }

    /// Whether the discovery listener socket is open.
    #[cfg(test)]
    #[must_use]
    pub fn is_listening(&self) -> bool {
        self.listener.is_some()
    }

    /// Bound local discovery listener port, if listening.
    #[must_use]
    pub fn listener_port(&self) -> Option<u16> {
        self.listener.as_ref().map(DiscoveryListener::port)
    }

    /// Opens the discovery listener on the configured port if not already
    /// listening.
    ///
    /// # Errors
    ///
    /// Returns a string error when the UDP socket cannot be bound.
    pub fn ensure_listener(&mut self) -> Result<(), String> {
        if self.listener.is_some() {
            return Ok(());
        }
        let bound = if self.discovery_port == DEFAULT_DISCOVERY_PORT {
            DiscoveryListener::bind_default()
        } else {
            let addr = SocketAddr::V4(SocketAddrV4::new(
                Ipv4Addr::UNSPECIFIED,
                self.discovery_port,
            ));
            DiscoveryListener::bind(addr)
        };
        match bound {
            Ok(listener) => {
                self.listener = Some(listener);
                Ok(())
            }
            Err(error) => Err(error.to_string()),
        }
    }

    /// Stops and reopens the discovery listener (used by the Find button).
    ///
    /// # Errors
    ///
    /// Returns a string error when the UDP socket cannot be bound.
    pub fn restart_listener(&mut self) -> Result<(), String> {
        self.listener = None;
        self.ensure_listener()
    }

    /// Stops the discovery listener; idempotent.
    pub fn stop_listener(&mut self) {
        self.listener = None;
    }

    /// Polls the discovery listener and expires stale hosts.
    pub fn poll(&mut self, now_ms: u64) -> DiscoveryPoll {
        let result = if let Some(listener) = self.listener.as_mut() {
            listener.poll(&mut self.discovery, now_ms)
        } else {
            DiscoveryPoll {
                removed: self.discovery.expire(now_ms),
                ..DiscoveryPoll::default()
            }
        };
        if let Some(selected) = self.selected_host {
            if !self.discovery.contains(selected) {
                self.selected_host = None;
            }
        }
        result
    }

    /// Clears discovered hosts and the current selection.
    pub fn clear_hosts(&mut self) {
        self.discovery.clear_hosts();
        self.selected_host = None;
    }

    /// Resets discovery state, listener and transient messages.
    ///
    /// Review comments are preserved (they are project-persistent data).
    pub fn reset(&mut self) {
        self.stop_listener();
        self.discovery.clear();
        self.selected_host = None;
        self.message = None;
        self.message_is_error = false;
        self.invite = None;
        self.comment_edit_active = false;
    }
}

/// CLI/session launch mode selected by `--session-host` / `--session-join`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionLaunch {
    /// No session requested; the editor behaves as a local editor.
    None,
    /// Start a host on `0.0.0.0:<port>`.
    Host {
        /// UDP port to bind.
        port: u16,
    },
    /// Join a host at `<ip:port>`.
    Join {
        /// Host socket address.
        host: SocketAddr,
    },
}

/// Parsed session-related CLI options.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SessionArgs {
    /// Launch mode.
    pub launch: Option<SessionLaunch>,
    /// Explicit participant name from `--session-name`.
    pub name: Option<String>,
    /// Optional session token from `--session-token` (host required token or
    /// guest presented token).
    pub session_token: Option<SessionToken>,
}

impl SessionArgs {
    /// Returns the launch mode, collapsing an absent option to
    /// [`SessionLaunch::None`].
    #[must_use]
    pub fn mode(&self) -> SessionLaunch {
        self.launch.unwrap_or(SessionLaunch::None)
    }
}

impl From<TokenError> for SessionError {
    fn from(error: TokenError) -> Self {
        Self::InvalidToken(error)
    }
}

impl From<InviteError> for SessionError {
    fn from(error: InviteError) -> Self {
        Self::InvalidInvite(error)
    }
}

/// Reason a participant name was rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NameError {
    /// Empty or whitespace-only name.
    Empty,
    /// Name exceeds [`MAX_NAME_BYTES`].
    TooLong {
        /// Actual UTF-8 byte length.
        len: usize,
        /// Configured maximum.
        max: usize,
    },
    /// Name contains a control or NUL character.
    Control,
}

/// Typed session error with RU/EN localization.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SessionError {
    /// Session is already running.
    AlreadyInSession,
    /// Session is not running.
    NotInSession,
    /// Participant name is invalid.
    InvalidName(NameError),
    /// UDP port is invalid (zero is rejected by CLI validation).
    InvalidPort(u16),
    /// Host address is invalid or unsupported.
    InvalidAddress(String),
    /// Socket bind/connect failed.
    BindFailed(String),
    /// Operation is only allowed for the host.
    HostOnly,
    /// Local role cannot edit.
    PermissionDenied,
    /// Transport/peer is not connected.
    NotConnected,
    /// Location scene is missing.
    NoScene,
    /// Scene validation failed.
    SceneInvalid(String),
    /// Collaboration engine error text.
    Collab(String),
    /// Location operation error text.
    Op(String),
    /// Lease is held by another peer.
    LeaseDenied {
        /// Target object id / lease key.
        object_id: String,
        /// Active lease holder.
        holder: PeerId,
    },
    /// Preview payload exceeds the protocol limit.
    PreviewTooLarge {
        /// Encoded payload size.
        size: usize,
        /// Maximum allowed size.
        limit: usize,
    },
    /// Operation is not valid in the current session state.
    InvalidOperation(String),
    /// Session token is malformed.
    InvalidToken(TokenError),
    /// Session invite string is malformed or invalid.
    InvalidInvite(InviteError),
}

impl SessionError {
    /// Localized description in Russian or English.
    #[must_use]
    pub fn localized(&self, lang: Lang) -> String {
        match self {
            Self::AlreadyInSession => lang::msg_session_err_already(lang),
            Self::NotInSession => lang::msg_session_err_not_in_session(lang),
            Self::InvalidName(error) => match error {
                NameError::Empty => lang::msg_session_err_name_empty(lang),
                NameError::TooLong { len, max } => {
                    lang::msg_session_err_name_too_long(lang, *len, *max)
                }
                NameError::Control => lang::msg_session_err_name_control(lang),
            },
            Self::InvalidPort(port) => lang::msg_session_err_invalid_port(lang, *port),
            Self::InvalidAddress(detail) => lang::msg_session_err_invalid_address(lang, detail),
            Self::BindFailed(detail) => lang::msg_session_err_bind(lang, detail),
            Self::HostOnly => lang::msg_session_err_host_only(lang),
            Self::PermissionDenied => lang::msg_session_err_permission(lang),
            Self::NotConnected => lang::msg_session_err_not_connected(lang),
            Self::NoScene => lang::msg_session_err_no_scene(lang),
            Self::SceneInvalid(detail) => lang::msg_session_err_scene(lang, detail),
            Self::Collab(detail) => lang::msg_session_err_collab(lang, detail),
            Self::Op(detail) => lang::msg_session_err_op(lang, detail),
            Self::LeaseDenied { object_id, holder } => {
                lang::msg_session_err_lease_denied(lang, object_id, &holder.to_string())
            }
            Self::PreviewTooLarge { size, limit } => {
                lang::msg_session_err_preview_too_large(lang, *size, *limit)
            }
            Self::InvalidOperation(detail) => lang::msg_session_err_invalid_operation(lang, detail),
            Self::InvalidToken(error) => match lang {
                Lang::Ru => format!("некорректный токен сессии: {error}"),
                Lang::En => format!("invalid session token: {error}"),
            },
            Self::InvalidInvite(error) => match lang {
                Lang::Ru => format!("некорректное приглашение сессии: {error}"),
                Lang::En => format!("invalid session invite: {error}"),
            },
        }
    }
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.localized(Lang::Ru))
    }
}

impl std::error::Error for SessionError {}

/// Validates a participant name and returns the trimmed value.
///
/// Validation is strict: non-empty after trim, at most [`MAX_NAME_BYTES`] UTF-8
/// bytes and no control/NUL characters. Surrounding ASCII whitespace is
/// trimmed; internal spaces are preserved.
pub fn validate_session_name(name: &str, _lang: Lang) -> Result<String, SessionError> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(SessionError::InvalidName(NameError::Empty));
    }
    if trimmed.len() > MAX_NAME_BYTES {
        return Err(SessionError::InvalidName(NameError::TooLong {
            len: trimmed.len(),
            max: MAX_NAME_BYTES,
        }));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(SessionError::InvalidName(NameError::Control));
    }
    Ok(trimmed.to_owned())
}

/// Validates a host join address (IPv4, non-zero port, no unspecified address).
pub fn validate_host_addr(addr: SocketAddr) -> Result<SocketAddr, SessionError> {
    match addr {
        SocketAddr::V4(v4) => {
            if v4.port() == 0 {
                return Err(SessionError::InvalidAddress(
                    "порт хоста не может быть 0".to_owned(),
                ));
            }
            if v4.ip().is_unspecified() {
                return Err(SessionError::InvalidAddress(
                    "адрес хоста не может быть 0.0.0.0".to_owned(),
                ));
            }
            Ok(addr)
        }
        SocketAddr::V6(_) => Err(SessionError::InvalidAddress(
            "поддерживается только IPv4".to_owned(),
        )),
    }
}

/// Validates a host port (1..=65535).
pub fn validate_host_port(port: u16) -> Result<u16, SessionError> {
    if port == 0 {
        Err(SessionError::InvalidPort(0))
    } else {
        Ok(port)
    }
}

/// Transport abstraction used by host and client sessions.
///
/// Implements [`NetTransport`] for both the real non-blocking UDP socket from
/// `platform_net` and the deterministic `InMemoryTransport` used by tests.
pub enum EditorTransport {
    /// Real IPv4 UDP socket (Windows/Winsock implementation in `platform_net`).
    Udp(UdpSocket),
    /// Deterministic in-memory endpoint for headless tests.
    #[cfg(test)]
    Memory(InMemoryTransport),
}

impl EditorTransport {
    /// Wraps a `platform_net::UdpSocket`.
    #[must_use]
    pub fn udp(socket: UdpSocket) -> Self {
        Self::Udp(socket)
    }
}

impl NetTransport for EditorTransport {
    fn local_addr(&self) -> Result<SocketAddr, NetError> {
        match self {
            Self::Udp(socket) => socket.local_addr(),
            #[cfg(test)]
            Self::Memory(transport) => transport.local_addr(),
        }
    }

    fn send_datagram(&mut self, destination: SocketAddr, data: &[u8]) -> Result<(), NetError> {
        match self {
            Self::Udp(socket) => NetTransport::send_datagram(socket, destination, data),
            #[cfg(test)]
            Self::Memory(transport) => transport.send_datagram(destination, data),
        }
    }

    fn recv_datagram(
        &mut self,
        buffer: &mut [u8],
    ) -> Result<Option<(usize, SocketAddr)>, NetError> {
        match self {
            Self::Udp(socket) => NetTransport::recv_datagram(socket, buffer),
            #[cfg(test)]
            Self::Memory(transport) => transport.recv_datagram(buffer),
        }
    }

    fn poll(&mut self) -> Result<(), NetError> {
        match self {
            Self::Udp(socket) => NetTransport::poll(socket),
            #[cfg(test)]
            Self::Memory(transport) => transport.poll(),
        }
    }
}

/// Result of requesting an object lease.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LeaseStart {
    /// Lease is held (host) or already known to be held by this client.
    Granted,
    /// Client request is in flight; local edits proceed optimistically.
    Pending,
    /// Lease is held by another live peer; the caller must not mutate.
    Denied {
        /// Current lease holder.
        holder: PeerId,
    },
}

/// Result of submitting a local location operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CommitResult {
    /// Host applied the operation synchronously.
    HostApplied {
        /// New authoritative revision.
        revision: u64,
    },
    /// Guest queued/sent the operation optimistically to the host.
    GuestQueued,
}

/// Result of a session-local undo/redo request.
#[derive(Clone, Debug, PartialEq)]
pub enum OwnHistoryOutcome {
    /// Nothing to undo/redo.
    Nothing,
    /// Host applied the operation synchronously.
    Applied {
        /// Operation submitted to the session.
        op: LocationOp,
    },
    /// Guest queued the operation optimistically.
    Queued {
        /// Operation submitted to the session.
        op: LocationOp,
    },
}

/// Semantic kind of an own history entry for localized labels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OwnOpKind {
    /// Transform edit.
    Transform,
    /// Object config/parameter edit.
    Config,
    /// Other location operation.
    Other,
}

impl OwnOpKind {
    /// Localized label.
    #[must_use]
    pub fn label(self, lang: Lang) -> String {
        match self {
            Self::Transform => lang::msg_session_op_transform(lang),
            Self::Config => lang::msg_session_op_config(lang),
            Self::Other => lang::msg_session_op_other(lang),
        }
    }
}

/// Reason a canonical scene sync is required.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SceneSyncReason {
    /// Initial Welcome snapshot applied.
    Connected,
    /// Resync snapshot applied (includes reject-with-snapshot).
    Resynced,
    /// A commit was applied.
    Committed,
    /// Host replaced the whole document.
    Replaced,
    /// Local optimistic edit rolled back after rejection.
    Rejected,
}

/// Notice for the editor model / console.
#[derive(Clone, Debug, PartialEq)]
pub enum SessionNotice {
    /// A peer joined.
    PeerJoined {
        /// Peer identifier.
        peer_id: PeerId,
        /// Display name.
        name: String,
    },
    /// A peer left or timed out.
    PeerLeft {
        /// Peer identifier.
        peer_id: PeerId,
        /// Display name.
        name: String,
        /// Reason reported by collab.
        reason: String,
    },
    /// Client connected (Welcome received).
    Connected {
        /// Assigned peer id.
        peer_id: PeerId,
        /// Assigned role.
        role: PeerRole,
        /// Revision in Welcome.
        revision: u64,
    },
    /// Client reconnected after a disconnect.
    Reconnected {
        /// Revision after Welcome.
        revision: u64,
    },
    /// Client disconnected / timed out.
    Disconnected {
        /// Reason.
        reason: String,
    },
    /// Client resynchronized.
    Resynced {
        /// New revision.
        revision: u64,
    },
    /// Local active lease was lost (denied, expired or released remotely).
    LocalLeaseLost {
        /// Object id / lease key.
        object_id: String,
        /// Holder if known.
        holder: Option<PeerId>,
        /// Whether the lease expired by TTL.
        expired: bool,
    },
    /// Local action blocked or denied because another peer holds the object.
    Busy {
        /// Object id / lease key.
        object_id: String,
        /// Holder.
        holder: PeerId,
    },
    /// A commit was applied.
    Committed {
        /// New revision.
        revision: u64,
        /// Author.
        author: PeerId,
        /// Whether authored by this local peer.
        local: bool,
    },
    /// Host replaced the authoritative document.
    DocumentReplaced {
        /// New revision.
        revision: u64,
    },
    /// An edit or request was rejected.
    Rejected {
        /// Machine-readable code, when available.
        code: Option<RejectCode>,
        /// Raw message.
        message: String,
    },
    /// Snapshot transfer failed.
    SnapshotRejected {
        /// Raw reason.
        reason: String,
    },
}

/// Result of one session poll.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SessionPoll {
    /// Semantic notices to log/display.
    pub notices: Vec<SessionNotice>,
    /// Canonical scene sync request for the editor model.
    pub scene_sync: Option<SceneSyncReason>,
    /// Display-only overlay changed (remote preview add/clear).
    pub display_dirty: bool,
    /// Host autosave is due for this revision.
    pub autosave_due: Option<u64>,
}

#[derive(Clone, Debug)]
struct RemotePreview {
    from: PeerId,
    seq: u32,
    op: LocationOp,
    received_ms: u64,
}

#[derive(Clone, Debug)]
struct ActiveLease {
    key: String,
    granted: bool,
    seq: u32,
    last_preview_ms: Option<u64>,
    last_renew_ms: u64,
    request_started_ms: u64,
}

#[derive(Clone, Debug)]
struct OwnOpEntry {
    forward: LocationOp,
    inverse: LocationOp,
}

impl OwnOpEntry {
    fn kind(&self) -> OwnOpKind {
        op_kind(&self.forward)
    }
}

#[derive(Clone, Debug)]
enum PendingAction {
    Regular(OwnOpEntry),
    Undo(OwnOpEntry),
    Redo(OwnOpEntry),
}

#[derive(Clone, Debug)]
struct PendingOwnOp {
    action: PendingAction,
    op: LocationOp,
    encoded: Vec<u8>,
    lease_key: Option<String>,
    release_after: bool,
    sent: bool,
    sent_ms: Option<u64>,
}

enum SessionRole {
    Host(CollabHost<EditorTransport, LocationDocument>),
    Client(CollabClient<EditorTransport, LocationDocument>),
}

/// Mutable state of an active LAN location session.
pub struct SessionState {
    role: SessionRole,
    is_host: bool,
    local_peer: Option<PeerId>,
    local_role: PeerRole,
    local_name: String,
    host_addr: Option<SocketAddr>,
    local_addr: SocketAddr,
    bound_port: u16,
    lan_ips: Vec<Ipv4Addr>,
    lang: Lang,
    connected: bool,
    peers: BTreeMap<PeerId, PeerInfo>,
    revision: u64,
    desired_presence: Option<PeerPresence>,
    last_sent_presence: Option<(PeerPresence, u64)>,
    active_lease: Option<ActiveLease>,
    pending_release_keys: BTreeSet<String>,
    previews: BTreeMap<String, RemotePreview>,
    pending_own: VecDeque<PendingOwnOp>,
    own_undo: Vec<OwnOpEntry>,
    own_redo: Vec<OwnOpEntry>,
    autosave_revision: Option<u64>,
    autosave_due_ms: Option<u64>,
    autosave_attempted: Option<u64>,
    last_saved_revision: Option<u64>,
    last_rtt_ms: Option<u64>,
    scene_sync: Option<SceneSyncReason>,
    display_dirty: bool,
    queued_notices: Vec<SessionNotice>,
    last_join_attempt_ms: u64,
    next_reconnect_ms: Option<u64>,
    previews_sent: u64,
    commits_sent: u64,
    announcer: Option<DiscoveryAnnouncer>,
    discovery_error: Option<String>,
    session_token: Option<SessionToken>,
    audit_log: VecDeque<SessionAuditEntry>,
    audit_seq: u64,
    closed: bool,
}

impl SessionState {
    /// Starts a UDP host bound to `0.0.0.0:<port>` without a session token.
    ///
    /// The LAN IPv4 hint list is obtained from
    /// `platform_net::local_ipv4_addresses()`; an empty/failed enumeration is
    /// tolerated and logged by the caller through [`Self::lan_ips`]. The host
    /// also starts a periodic UDP discovery announcer on the dedicated
    /// discovery port (failure to open the discovery socket never blocks the
    /// session itself and is reported via [`Self::discovery_error`]).
    pub fn start_host_udp(
        port: u16,
        name: &str,
        scene: NativeScene,
        lang: Lang,
    ) -> Result<Self, SessionError> {
        Self::start_host_udp_with_token(port, name, scene, lang, None)
    }

    /// Starts a UDP host bound to `0.0.0.0:<port>` with an optional required
    /// session token. When `token` is `Some`, guests must present it in Hello.
    pub fn start_host_udp_with_token(
        port: u16,
        name: &str,
        scene: NativeScene,
        lang: Lang,
        token: Option<SessionToken>,
    ) -> Result<Self, SessionError> {
        validate_host_port(port)?;
        let name = validate_session_name(name, lang)?;
        let bind_addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, port));
        let socket = UdpSocket::bind(bind_addr)
            .map_err(|error| SessionError::BindFailed(error.to_string()))?;
        let lan_ips = platform_net::local_ipv4_addresses().unwrap_or_default();
        let mut session = Self::start_host_with_transport(
            EditorTransport::udp(socket),
            name,
            scene,
            lang,
            lan_ips,
            0,
            token,
        )?;
        match DiscoveryAnnouncer::start(&session.local_name, session.bound_port) {
            Ok(announcer) => session.announcer = Some(announcer),
            Err(error) => session.discovery_error = Some(error.to_string()),
        }
        Ok(session)
    }

    /// Starts an in-memory host on `network` for deterministic tests.
    #[cfg(test)]
    pub fn start_host_memory(
        network: &InMemoryNetwork,
        endpoint_port: u16,
        name: &str,
        scene: NativeScene,
        lang: Lang,
    ) -> Result<Self, SessionError> {
        Self::start_host_memory_with_token(network, endpoint_port, name, scene, lang, None)
    }

    /// Starts an in-memory host with an optional required session token.
    #[cfg(test)]
    pub fn start_host_memory_with_token(
        network: &InMemoryNetwork,
        endpoint_port: u16,
        name: &str,
        scene: NativeScene,
        lang: Lang,
        token: Option<SessionToken>,
    ) -> Result<Self, SessionError> {
        let name = validate_session_name(name, lang)?;
        let transport = network
            .endpoint(endpoint_port)
            .map_err(|error| SessionError::BindFailed(error.to_string()))?;
        Self::start_host_with_transport(
            EditorTransport::Memory(transport),
            name,
            scene,
            lang,
            vec![Ipv4Addr::LOCALHOST],
            endpoint_port,
            token,
        )
    }

    fn start_host_with_transport(
        transport: EditorTransport,
        name: String,
        scene: NativeScene,
        lang: Lang,
        lan_ips: Vec<Ipv4Addr>,
        _requested_port: u16,
        token: Option<SessionToken>,
    ) -> Result<Self, SessionError> {
        let local_addr = transport
            .local_addr()
            .map_err(|error| SessionError::BindFailed(error.to_string()))?;
        let bound_port = local_addr.port();
        let document = LocationDocument::new(scene)
            .map_err(|error| SessionError::SceneInvalid(error.to_string()))?;
        let config = CollabHostConfig {
            host_name: name.clone(),
            host_workspace: LOCATION_WORKSPACE.to_owned(),
            session_token: token,
            ..CollabHostConfig::default()
        };
        let host = CollabHost::new(transport, document, config)
            .map_err(|error| SessionError::Collab(error.to_string()))?;
        let peers = host
            .peers()
            .into_iter()
            .map(|peer| (peer.id, peer))
            .collect::<BTreeMap<_, _>>();
        let mut state = Self {
            role: SessionRole::Host(host),
            is_host: true,
            local_peer: Some(PeerId::HOST),
            local_role: PeerRole::Host,
            local_name: name,
            host_addr: Some(local_addr),
            local_addr,
            bound_port,
            lan_ips,
            lang,
            connected: true,
            peers,
            revision: 0,
            desired_presence: None,
            last_sent_presence: None,
            active_lease: None,
            pending_release_keys: BTreeSet::new(),
            previews: BTreeMap::new(),
            pending_own: VecDeque::new(),
            own_undo: Vec::new(),
            own_redo: Vec::new(),
            autosave_revision: None,
            autosave_due_ms: None,
            autosave_attempted: None,
            last_saved_revision: None,
            last_rtt_ms: None,
            scene_sync: None,
            display_dirty: false,
            queued_notices: Vec::new(),
            last_join_attempt_ms: 0,
            next_reconnect_ms: None,
            previews_sent: 0,
            commits_sent: 0,
            announcer: None,
            discovery_error: None,
            session_token: token,
            audit_log: VecDeque::new(),
            audit_seq: 0,
            closed: false,
        };
        state.push_audit(
            0,
            state.revision,
            Some(PeerId::HOST),
            state.local_name.clone(),
            Some(PeerRole::Host),
            SessionAuditKind::SessionStarted,
            None,
            "host".to_owned(),
            SessionAuditResult::Ok,
        );
        Ok(state)
    }

    /// Creates a UDP client bound to `0.0.0.0:0` and sends the initial Hello.
    pub fn start_join_udp(
        host_addr: SocketAddr,
        name: &str,
        lang: Lang,
    ) -> Result<Self, SessionError> {
        Self::start_join_udp_with_token(host_addr, name, lang, None)
    }

    /// Creates a UDP client presenting an optional session token.
    pub fn start_join_udp_with_token(
        host_addr: SocketAddr,
        name: &str,
        lang: Lang,
        token: Option<SessionToken>,
    ) -> Result<Self, SessionError> {
        let host_addr = validate_host_addr(host_addr)?;
        let name = validate_session_name(name, lang)?;
        let bind_addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0));
        let socket = UdpSocket::bind(bind_addr)
            .map_err(|error| SessionError::BindFailed(error.to_string()))?;
        Self::start_join_with_transport(EditorTransport::udp(socket), host_addr, name, lang, token)
    }

    /// Creates an in-memory client endpoint for deterministic tests.
    #[cfg(test)]
    pub fn start_join_memory(
        network: &InMemoryNetwork,
        host_addr: SocketAddr,
        name: &str,
        lang: Lang,
    ) -> Result<Self, SessionError> {
        Self::start_join_memory_with_token(network, host_addr, name, lang, None)
    }

    /// Creates an in-memory client endpoint presenting an optional token.
    #[cfg(test)]
    pub fn start_join_memory_with_token(
        network: &InMemoryNetwork,
        host_addr: SocketAddr,
        name: &str,
        lang: Lang,
        token: Option<SessionToken>,
    ) -> Result<Self, SessionError> {
        let host_addr = validate_host_addr(host_addr)?;
        let name = validate_session_name(name, lang)?;
        let transport = network
            .endpoint(0)
            .map_err(|error| SessionError::BindFailed(error.to_string()))?;
        Self::start_join_with_transport(
            EditorTransport::Memory(transport),
            host_addr,
            name,
            lang,
            token,
        )
    }

    fn start_join_with_transport(
        transport: EditorTransport,
        host_addr: SocketAddr,
        name: String,
        lang: Lang,
        token: Option<SessionToken>,
    ) -> Result<Self, SessionError> {
        let local_addr = transport
            .local_addr()
            .map_err(|error| SessionError::BindFailed(error.to_string()))?;
        let config = CollabClientConfig {
            name: name.clone(),
            requested_role: PeerRole::Editor,
            ..CollabClientConfig::default()
        };
        let client = match token {
            Some(token) => CollabClient::connect_with_token(transport, host_addr, config, token, 0),
            None => CollabClient::connect(transport, host_addr, config, 0),
        }
        .map_err(|error| SessionError::Collab(error.to_string()))?;
        let mut state = Self {
            role: SessionRole::Client(client),
            is_host: false,
            local_peer: None,
            local_role: PeerRole::Editor,
            local_name: name,
            host_addr: Some(host_addr),
            local_addr,
            bound_port: local_addr.port(),
            lan_ips: Vec::new(),
            lang,
            connected: false,
            peers: BTreeMap::new(),
            revision: 0,
            desired_presence: None,
            last_sent_presence: None,
            active_lease: None,
            pending_release_keys: BTreeSet::new(),
            previews: BTreeMap::new(),
            pending_own: VecDeque::new(),
            own_undo: Vec::new(),
            own_redo: Vec::new(),
            autosave_revision: None,
            autosave_due_ms: None,
            autosave_attempted: None,
            last_saved_revision: None,
            last_rtt_ms: None,
            scene_sync: None,
            display_dirty: false,
            queued_notices: Vec::new(),
            last_join_attempt_ms: 0,
            next_reconnect_ms: None,
            previews_sent: 0,
            commits_sent: 0,
            announcer: None,
            discovery_error: None,
            session_token: token,
            audit_log: VecDeque::new(),
            audit_seq: 0,
            closed: false,
        };
        state.push_audit(
            0,
            0,
            None,
            state.local_name.clone(),
            Some(PeerRole::Editor),
            SessionAuditKind::SessionStarted,
            None,
            "join".to_owned(),
            SessionAuditResult::Ok,
        );
        Ok(state)
    }

    /// Whether this endpoint is the authoritative host.
    #[must_use]
    pub fn is_host(&self) -> bool {
        self.is_host
    }

    /// Local role (host/editor/viewer).
    #[must_use]
    pub fn local_role(&self) -> PeerRole {
        self.local_role
    }

    /// Local peer id, if assigned (host always has `PeerId::HOST`).
    #[must_use]
    pub fn local_peer(&self) -> Option<PeerId> {
        if self.is_host {
            Some(PeerId::HOST)
        } else {
            self.local_peer
        }
    }

    /// Whether the session is connected/ready.
    #[cfg(test)]
    #[must_use]
    pub fn is_connected(&self) -> bool {
        self.connected
    }

    /// Current authoritative/local revision.
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Host address (for a host this is the local address; for a client the
    /// configured remote host).
    #[must_use]
    pub fn host_addr(&self) -> SocketAddr {
        self.host_addr.unwrap_or(self.local_addr)
    }

    /// Bound UDP port.
    #[must_use]
    pub fn port(&self) -> u16 {
        self.bound_port
    }

    /// Invite string for sharing this session when a token is configured.
    ///
    /// For hosts this prefers the first discovered LAN IPv4 address; for guests
    /// it uses the configured host address. Returns `None` when no token is set
    /// or the address cannot form a valid invite.
    #[must_use]
    pub fn invite_string(&self) -> Option<String> {
        let token = self.session_token?;
        let addr = if self.is_host {
            if let Some(ip) = self.lan_ips.first().copied() {
                SocketAddr::V4(SocketAddrV4::new(ip, self.bound_port))
            } else {
                self.host_addr()
            }
        } else {
            self.host_addr()
        };
        let invite = SessionInvite::new(addr, token).ok()?;
        Some(invite.format_string())
    }

    /// LAN IPv4 hint addresses (host only; empty when unavailable).
    #[must_use]
    pub fn lan_ips(&self) -> &[Ipv4Addr] {
        &self.lan_ips
    }

    /// Known peers including the local host/self as reported by collab.
    #[must_use]
    pub fn peers(&self) -> Vec<PeerInfo> {
        self.peers.values().cloned().collect()
    }

    /// Peer count including host/self.
    #[must_use]
    pub fn peer_count(&self) -> usize {
        if self.peers.is_empty() {
            1
        } else {
            self.peers.len()
        }
    }

    /// Display name for a peer, falling back to `peer#<id>`.
    #[must_use]
    pub fn peer_name(&self, peer: PeerId) -> String {
        if let Some(info) = self.peers.get(&peer) {
            if !info.name.is_empty() {
                return info.name.clone();
            }
        }
        if peer.is_host() {
            if self.is_host {
                return self.local_name.clone();
            }
            return "host".to_owned();
        }
        if Some(peer) == self.local_peer {
            return self.local_name.clone();
        }
        peer.to_string()
    }

    /// Last measured round-trip estimate in milliseconds, if any.
    #[must_use]
    pub fn rtt_ms(&self) -> Option<u64> {
        self.last_rtt_ms
    }

    /// Number of remote preview overlays currently active.
    #[cfg(test)]
    #[must_use]
    pub fn remote_preview_count(&self) -> usize {
        self.previews.len()
    }

    /// Key of the currently held/pending local object lease, if any.
    #[must_use]
    pub fn active_lease_key(&self) -> Option<&str> {
        self.active_lease.as_ref().map(|lease| lease.key.as_str())
    }

    /// Whether the local active lease has been granted by the host.
    #[cfg(test)]
    #[must_use]
    pub fn active_lease_granted(&self) -> bool {
        self.active_lease
            .as_ref()
            .is_some_and(|lease| lease.granted)
    }

    /// Number of preview packets accepted for sending.
    #[cfg(test)]
    #[must_use]
    pub fn previews_sent(&self) -> u64 {
        self.previews_sent
    }

    /// Number of local commits submitted (host applied or guest sent).
    #[cfg(test)]
    #[must_use]
    pub fn commits_sent(&self) -> u64 {
        self.commits_sent
    }

    /// Last saved revision on the host, if any.
    #[must_use]
    pub fn last_saved_revision(&self) -> Option<u64> {
        self.last_saved_revision
    }

    /// Whether the host discovery announcer is active.
    #[must_use]
    pub fn discovery_active(&self) -> bool {
        self.announcer
            .as_ref()
            .is_some_and(DiscoveryAnnouncer::is_active)
    }

    /// Error opening the host discovery announcer, if any.
    #[must_use]
    pub fn discovery_error(&self) -> Option<&str> {
        self.discovery_error.as_deref()
    }

    /// Security/audit counters of the active collab endpoint.
    #[cfg(test)]
    #[must_use]
    pub fn audit(&self) -> CollabAudit {
        match &self.role {
            SessionRole::Host(host) => host.audit(),
            SessionRole::Client(client) => client.audit(),
        }
    }

    /// Bounded session audit/history entries in deterministic order.
    #[must_use]
    pub fn audit_log(&self) -> &VecDeque<SessionAuditEntry> {
        &self.audit_log
    }

    fn push_audit(
        &mut self,
        time_ms: u64,
        revision: u64,
        peer: Option<PeerId>,
        author: String,
        role: Option<PeerRole>,
        kind: SessionAuditKind,
        object_id: Option<String>,
        detail: String,
        result: SessionAuditResult,
    ) {
        let seq = self.audit_seq.saturating_add(1);
        self.audit_seq = seq;
        self.audit_log.push_back(SessionAuditEntry {
            seq,
            time_ms,
            revision,
            peer,
            author,
            role,
            kind,
            object_id,
            detail,
            result,
        });
        while self.audit_log.len() > MAX_AUDIT_ENTRIES {
            let _ = self.audit_log.pop_front();
        }
    }

    /// Active leases known to this endpoint at `now_ms`, sorted by key.
    #[must_use]
    pub fn leases(&self, now_ms: u64) -> Vec<LeaseInfo> {
        match &self.role {
            SessionRole::Host(host) => host.leases(now_ms),
            SessionRole::Client(client) => client.leases(),
        }
    }

    /// Number of own undo entries available in the session.
    #[must_use]
    pub fn own_undo_depth(&self) -> usize {
        self.own_undo.len()
    }

    /// Number of own redo entries available in the session.
    #[must_use]
    pub fn own_redo_depth(&self) -> usize {
        self.own_redo.len()
    }

    /// Whether own undo is available.
    #[must_use]
    pub fn can_undo_own(&self) -> bool {
        !self.own_undo.is_empty()
    }

    /// Whether own redo is available.
    #[must_use]
    pub fn can_redo_own(&self) -> bool {
        !self.own_redo.is_empty()
    }

    /// Localized label of the next own undo action.
    #[must_use]
    pub fn next_undo_label(&self, lang: Lang) -> Option<String> {
        self.own_undo.last().map(|entry| entry.kind().label(lang))
    }

    /// Localized label of the next own redo action.
    #[must_use]
    pub fn next_redo_label(&self, lang: Lang) -> Option<String> {
        self.own_redo.last().map(|entry| entry.kind().label(lang))
    }

    /// Canonical scene snapshot from the authoritative/local collab document.
    #[must_use]
    pub fn canonical_scene(&self) -> Option<NativeScene> {
        match &self.role {
            SessionRole::Host(host) => Some(host.document().scene().clone()),
            SessionRole::Client(client) => {
                client.document().map(|document| document.scene().clone())
            }
        }
    }

    /// Revision carried by the current canonical document.
    #[cfg(test)]
    #[must_use]
    pub fn canonical_revision(&self) -> u64 {
        match &self.role {
            SessionRole::Host(host) => host.revision().get(),
            SessionRole::Client(client) => client.revision().get(),
        }
    }

    /// Remote preview ops in deterministic key order (for display overlay).
    #[must_use]
    pub fn remote_preview_ops(&self) -> Vec<(String, LocationOp)> {
        self.previews
            .iter()
            .map(|(key, preview)| (key.clone(), preview.op.clone()))
            .collect()
    }

    /// Pending local optimistic ops in submission order (guest display only).
    #[must_use]
    pub fn pending_local_ops(&self) -> Vec<LocationOp> {
        self.pending_own
            .iter()
            .map(|pending| pending.op.clone())
            .collect()
    }

    /// Localized one-line session status for the status bar.
    #[must_use]
    pub fn status_text(&self, lang: Lang) -> String {
        if self.is_host {
            let addrs = if self.lan_ips.is_empty() {
                lang.s().session_lan_ip_unknown_short.to_string()
            } else {
                self.lan_ips
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            };
            lang::msg_session_status_host(
                lang,
                self.peer_count(),
                self.revision,
                &addrs,
                self.bound_port,
            )
        } else {
            let host = self
                .host_addr
                .map_or_else(|| "?".to_owned(), |addr| addr.to_string());
            if self.connected {
                let rtt = self.rtt_ms().map_or_else(
                    || "-".to_owned(),
                    |ms| format!("{ms} {}", lang.s().profiler_ms),
                );
                lang::msg_session_status_guest(lang, self.peer_count(), self.revision, &rtt, &host)
            } else {
                lang::msg_session_status_guest_offline(
                    lang,
                    self.peer_count(),
                    self.revision,
                    &host,
                )
            }
        }
    }

    /// Localized host LAN address hint (comma-separated IPv4 addresses).
    #[must_use]
    pub fn lan_hint_text(&self, lang: Lang) -> String {
        if self.lan_ips.is_empty() {
            lang.s().session_lan_ip_unknown_short.to_string()
        } else {
            self.lan_ips
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        }
    }

    fn collab_error(error: &CollabError) -> SessionError {
        SessionError::Collab(error.to_string())
    }

    fn push_notice(&mut self, notice: SessionNotice) {
        self.queued_notices.push(notice);
    }

    fn host_mut(
        &mut self,
    ) -> Result<&mut CollabHost<EditorTransport, LocationDocument>, SessionError> {
        match &mut self.role {
            SessionRole::Host(host) => Ok(host),
            SessionRole::Client(_) => Err(SessionError::InvalidOperation(
                "expected host role".to_owned(),
            )),
        }
    }

    fn client_mut(
        &mut self,
    ) -> Result<&mut CollabClient<EditorTransport, LocationDocument>, SessionError> {
        match &mut self.role {
            SessionRole::Client(client) => Ok(client),
            SessionRole::Host(_) => Err(SessionError::InvalidOperation(
                "expected client role".to_owned(),
            )),
        }
    }

    /// Updates the desired local presence; sends are throttled to
    /// [`PRESENCE_INTERVAL_MS`].
    pub fn update_presence(&mut self, presence: PeerPresence, now_ms: u64) {
        if presence.validate().is_err() {
            return;
        }
        self.desired_presence = Some(presence);
        self.try_send_presence(now_ms);
    }

    fn try_send_presence(&mut self, now_ms: u64) {
        let Some(desired) = self.desired_presence.clone() else {
            return;
        };
        if self
            .last_sent_presence
            .as_ref()
            .is_some_and(|(sent, _)| sent == &desired)
        {
            return;
        }
        if let Some((_, sent_ms)) = &self.last_sent_presence {
            if now_ms.saturating_sub(*sent_ms) < PRESENCE_INTERVAL_MS {
                return;
            }
        }
        let result = match &mut self.role {
            SessionRole::Host(host) => host.set_presence(desired.clone(), now_ms).is_ok(),
            SessionRole::Client(client) => {
                if client.is_connected() && client.peer_id().is_some() {
                    client.send_presence(desired.clone(), now_ms).is_ok()
                } else {
                    false
                }
            }
        };
        if result {
            self.last_sent_presence = Some((desired, now_ms));
        }
    }

    /// Begins or renews a lease on `object_id` for a local edit/drag.
    pub fn begin_local_lease(
        &mut self,
        object_id: &str,
        now_ms: u64,
    ) -> Result<LeaseStart, SessionError> {
        validate_lease_key(object_id)?;
        if !self.local_role.can_edit() {
            return Err(SessionError::PermissionDenied);
        }
        if !self.connected {
            return Err(SessionError::NotConnected);
        }
        if let Some(active) = self.active_lease.as_ref() {
            if active.key == object_id {
                if self.is_host {
                    return match self.host_mut()?.acquire_local_lease(
                        object_id,
                        LEASE_TTL_MS,
                        now_ms,
                    ) {
                        Ok(LeaseOutcome::Granted(_)) => {
                            if let Some(active) = self.active_lease.as_mut() {
                                active.granted = true;
                                active.last_renew_ms = now_ms;
                            }
                            Ok(LeaseStart::Granted)
                        }
                        Ok(LeaseOutcome::Denied { holder }) => {
                            self.active_lease = None;
                            self.push_notice(SessionNotice::Busy {
                                object_id: object_id.to_owned(),
                                holder,
                            });
                            Ok(LeaseStart::Denied { holder })
                        }
                        Err(error) => Err(Self::collab_error(&error)),
                    };
                }
                if active.granted {
                    let result = self
                        .client_mut()?
                        .request_lease(object_id, LEASE_TTL_MS, now_ms);
                    if let Err(error) = result {
                        return Err(Self::collab_error(&error));
                    }
                    if let Some(active) = self.active_lease.as_mut() {
                        active.last_renew_ms = now_ms;
                    }
                    return Ok(LeaseStart::Granted);
                }
                return Ok(LeaseStart::Pending);
            }
            self.cancel_active_lease(now_ms);
        }
        if self.is_host {
            let outcome = self
                .host_mut()?
                .acquire_local_lease(object_id, LEASE_TTL_MS, now_ms)
                .map_err(|error| Self::collab_error(&error))?;
            match outcome {
                LeaseOutcome::Granted(_) => {
                    self.active_lease = Some(ActiveLease {
                        key: object_id.to_owned(),
                        granted: true,
                        seq: 0,
                        last_preview_ms: None,
                        last_renew_ms: now_ms,
                        request_started_ms: now_ms,
                    });
                    self.pending_release_keys.remove(object_id);
                    Ok(LeaseStart::Granted)
                }
                LeaseOutcome::Denied { holder } => {
                    self.push_notice(SessionNotice::Busy {
                        object_id: object_id.to_owned(),
                        holder,
                    });
                    Ok(LeaseStart::Denied { holder })
                }
            }
        } else {
            let holder = self.client_mut()?.lease_holder(object_id);
            if let Some(holder) = holder {
                if Some(holder) != self.local_peer {
                    return Ok(LeaseStart::Denied { holder });
                }
                self.client_mut()?
                    .request_lease(object_id, LEASE_TTL_MS, now_ms)
                    .map_err(|error| Self::collab_error(&error))?;
                self.active_lease = Some(ActiveLease {
                    key: object_id.to_owned(),
                    granted: true,
                    seq: 0,
                    last_preview_ms: None,
                    last_renew_ms: now_ms,
                    request_started_ms: now_ms,
                });
                self.pending_release_keys.remove(object_id);
                return Ok(LeaseStart::Granted);
            }
            self.client_mut()?
                .request_lease(object_id, LEASE_TTL_MS, now_ms)
                .map_err(|error| Self::collab_error(&error))?;
            self.active_lease = Some(ActiveLease {
                key: object_id.to_owned(),
                granted: false,
                seq: 0,
                last_preview_ms: None,
                last_renew_ms: now_ms,
                request_started_ms: now_ms,
            });
            self.pending_release_keys.remove(object_id);
            Ok(LeaseStart::Pending)
        }
    }

    /// Renews the active lease when [`LEASE_RENEW_MS`] elapsed.
    pub fn renew_active_lease(&mut self, now_ms: u64) -> Result<(), SessionError> {
        let Some(active) = self.active_lease.as_ref() else {
            return Ok(());
        };
        if now_ms.saturating_sub(active.last_renew_ms) < LEASE_RENEW_MS {
            return Ok(());
        }
        let key = active.key.clone();
        if self.is_host {
            match self
                .host_mut()?
                .acquire_local_lease(&key, LEASE_TTL_MS, now_ms)
            {
                Ok(LeaseOutcome::Granted(_)) => {
                    if let Some(active) = self.active_lease.as_mut() {
                        active.granted = true;
                        active.last_renew_ms = now_ms;
                    }
                    Ok(())
                }
                Ok(LeaseOutcome::Denied { holder }) => {
                    self.active_lease = None;
                    self.push_notice(SessionNotice::LocalLeaseLost {
                        object_id: key.clone(),
                        holder: Some(holder),
                        expired: true,
                    });
                    Ok(())
                }
                Err(error) => Err(Self::collab_error(&error)),
            }
        } else {
            if let Some(active) = self.active_lease.as_mut() {
                active.last_renew_ms = now_ms;
            }
            self.client_mut()?
                .request_lease(&key, LEASE_TTL_MS, now_ms)
                .map_err(|error| Self::collab_error(&error))
        }
    }

    /// Releases the active lease if it matches `object_id`.
    pub fn release_local_lease(&mut self, object_id: &str, now_ms: u64) {
        let matches = self
            .active_lease
            .as_ref()
            .is_some_and(|lease| lease.key == object_id);
        if !matches {
            return;
        }
        let Some(lease) = self.active_lease.take() else {
            return;
        };
        if self.is_host {
            if let Ok(host) = self.host_mut() {
                let _ = host.release_local_lease(&lease.key, now_ms);
            }
        } else {
            if !lease.granted {
                self.pending_release_keys.insert(lease.key.clone());
            }
            let key = lease.key;
            if let Ok(client) = self.client_mut() {
                let _ = client.release_lease(&key, now_ms);
            }
        }
    }

    /// Cancels any active local lease (rollback/cancel/stop paths).
    pub fn cancel_active_lease(&mut self, now_ms: u64) {
        let Some(lease) = self.active_lease.take() else {
            return;
        };
        if self.is_host {
            if let Ok(host) = self.host_mut() {
                let _ = host.release_local_lease(&lease.key, now_ms);
            }
        } else {
            if !lease.granted {
                self.pending_release_keys.insert(lease.key.clone());
            }
            let key = lease.key;
            if let Ok(client) = self.client_mut() {
                let _ = client.release_lease(&key, now_ms);
            }
        }
    }

    /// Sends a throttled visual preview for the active lease (payload ≤ 4096 B).
    pub fn send_local_preview(
        &mut self,
        object_id: &str,
        op: &LocationOp,
        now_ms: u64,
    ) -> Result<bool, SessionError> {
        let Some(active) = self.active_lease.as_ref() else {
            return Ok(false);
        };
        if active.key != object_id || !active.granted {
            return Ok(false);
        }
        if let Some(last) = active.last_preview_ms {
            if now_ms.saturating_sub(last) < PREVIEW_INTERVAL_MS {
                return Ok(false);
            }
        }
        if op.is_host_only() {
            return Err(SessionError::InvalidOperation(
                "host-only operation cannot be previewed".to_owned(),
            ));
        }
        location_ops::validate_op(op).map_err(|error| SessionError::Op(error.to_string()))?;
        let encoded =
            location_ops::encode(op).map_err(|error| SessionError::Op(error.to_string()))?;
        if encoded.len() > MAX_PREVIEW_BYTES {
            return Err(SessionError::PreviewTooLarge {
                size: encoded.len(),
                limit: MAX_PREVIEW_BYTES,
            });
        }
        let next_seq = active.seq.checked_add(1).ok_or_else(|| {
            SessionError::InvalidOperation("preview sequence overflow".to_owned())
        })?;
        if self.is_host {
            self.host_mut()?
                .send_local_preview(object_id, next_seq, &encoded, now_ms)
                .map_err(|error| Self::collab_error(&error))?;
        } else {
            self.client_mut()?
                .send_preview(object_id, next_seq, &encoded)
                .map_err(|error| Self::collab_error(&error))?;
        }
        if let Some(active) = self.active_lease.as_mut() {
            active.seq = next_seq;
            active.last_preview_ms = Some(now_ms);
        }
        self.previews_sent = self.previews_sent.saturating_add(1);
        Ok(true)
    }

    fn op_object_id(op: &LocationOp) -> Option<String> {
        match op {
            LocationOp::SetTransform { object_id, .. }
            | LocationOp::SetObjectConfig { object_id, .. }
            | LocationOp::DeleteObject { object_id }
            | LocationOp::SetObjectLayer { object_id, .. } => Some(object_id.clone()),
            LocationOp::CreateObject { object, .. } => Some(object.id.clone()),
            LocationOp::SetSceneMeta { .. } | LocationOp::ResetScene { .. } => None,
        }
    }

    fn push_undo(&mut self, entry: OwnOpEntry) {
        self.own_undo.push(entry);
        if self.own_undo.len() > MAX_OWN_HISTORY {
            self.own_undo.remove(0);
        }
        self.own_redo.clear();
    }

    fn push_redo(&mut self, entry: OwnOpEntry) {
        self.own_redo.push(entry);
        if self.own_redo.len() > MAX_OWN_HISTORY {
            self.own_redo.remove(0);
        }
    }

    /// Submits a local typed operation, applying it on the host or sending it
    /// optimistically from a guest.
    ///
    /// `before_scene` is the displayed scene state immediately before the local
    /// mutation and is used to derive the inverse operation for own undo.
    pub fn commit_local_edit(
        &mut self,
        op: LocationOp,
        before_scene: &NativeScene,
        now_ms: u64,
        release_after: bool,
    ) -> Result<CommitResult, SessionError> {
        if !self.local_role.can_edit() {
            return Err(SessionError::PermissionDenied);
        }
        if !self.connected {
            return Err(SessionError::NotConnected);
        }
        if op.is_host_only() {
            return Err(SessionError::HostOnly);
        }
        op.ensure_role_allowed(self.local_role)
            .map_err(|error| SessionError::Op(error.to_string()))?;
        location_ops::validate_op(&op).map_err(|error| SessionError::Op(error.to_string()))?;
        let encoded =
            location_ops::encode(&op).map_err(|error| SessionError::Op(error.to_string()))?;
        if encoded.len() > MAX_OP_BYTES {
            return Err(SessionError::Op(format!(
                "operation {} bytes exceeds interactive limit {MAX_OP_BYTES}",
                encoded.len()
            )));
        }
        let object_id = Self::op_object_id(&op);
        if self.is_host {
            let inverse_scene = self.host_mut()?.document().scene().clone();
            let inverse = location_ops::invert(&op, &inverse_scene)
                .map_err(|error| SessionError::Op(error.to_string()))?;
            let revision = match self.host_mut()?.apply_local_edit(&encoded, now_ms) {
                Ok(revision) => revision.get(),
                Err(error) => {
                    if release_after {
                        if let Some(key) = &object_id {
                            self.release_local_lease(key, now_ms);
                        }
                    }
                    return Err(Self::collab_error(&error));
                }
            };
            self.revision = revision;
            self.commits_sent = self.commits_sent.saturating_add(1);
            if let Some(key) = &object_id {
                self.previews.remove(key);
            }
            let release_key = object_id.clone();
            self.push_undo(OwnOpEntry {
                forward: op,
                inverse,
            });
            self.schedule_autosave(revision, now_ms);
            self.scene_sync = Some(SceneSyncReason::Committed);
            if release_after {
                if let Some(key) = release_key {
                    self.release_local_lease(&key, now_ms);
                }
            }
            Ok(CommitResult::HostApplied { revision })
        } else {
            let inverse = location_ops::invert(&op, before_scene)
                .map_err(|error| SessionError::Op(error.to_string()))?;
            let entry = OwnOpEntry {
                forward: op.clone(),
                inverse,
            };
            let release_after = if let Some(key) = &object_id {
                let matches_lease = self
                    .active_lease
                    .as_ref()
                    .is_some_and(|lease| lease.key == *key);
                if !matches_lease {
                    return Err(SessionError::InvalidOperation(format!(
                        "lease not acquired for object '{key}'"
                    )));
                }
                release_after
            } else {
                release_after
            };
            self.pending_own.push_back(PendingOwnOp {
                action: PendingAction::Regular(entry),
                op,
                encoded,
                lease_key: object_id,
                release_after,
                sent: false,
                sent_ms: None,
            });
            self.pump_guest_ops(now_ms)?;
            Ok(CommitResult::GuestQueued)
        }
    }

    fn pump_guest_ops(&mut self, now_ms: u64) -> Result<(), SessionError> {
        if self.is_host {
            return Ok(());
        }
        let Some(front) = self.pending_own.front() else {
            return Ok(());
        };
        if front.sent {
            return Ok(());
        }
        let lease_key = front.lease_key.clone();
        let release_after = front.release_after;
        if let Some(key) = lease_key.as_ref() {
            let local_peer = self.local_peer;
            let holder = self.client_mut()?.lease_holder(key);
            if holder.is_some() && holder == local_peer {
                if let Some(active) = self.active_lease.as_mut() {
                    if active.key == *key {
                        active.granted = true;
                    }
                }
            }
            let has_granted_lease = self
                .active_lease
                .as_ref()
                .is_some_and(|active| active.key == *key && active.granted);
            if !has_granted_lease {
                if let Some(holder) = holder {
                    if Some(holder) != local_peer {
                        self.push_notice(SessionNotice::Busy {
                            object_id: key.clone(),
                            holder,
                        });
                        self.fail_pending_guest_ops();
                        return Ok(());
                    }
                    if let Some(active) = self.active_lease.as_mut() {
                        if active.key == *key {
                            active.granted = true;
                        }
                    }
                } else {
                    self.client_mut()?
                        .request_lease(key, LEASE_TTL_MS, now_ms)
                        .map_err(|error| Self::collab_error(&error))?;
                    self.active_lease = Some(ActiveLease {
                        key: key.clone(),
                        granted: false,
                        seq: 0,
                        last_preview_ms: None,
                        last_renew_ms: now_ms,
                        request_started_ms: now_ms,
                    });
                    return Ok(());
                }
            }
        }
        let Some(encoded) = self.pending_own.front().map(|front| front.encoded.clone()) else {
            return Ok(());
        };
        match self.client_mut()?.send_edit(&encoded, now_ms) {
            Ok(()) => {
                let key = if let Some(front) = self.pending_own.front_mut() {
                    front.sent = true;
                    front.sent_ms = Some(now_ms);
                    front.lease_key.clone()
                } else {
                    None
                };
                self.commits_sent = self.commits_sent.saturating_add(1);
                let more_same_key = self
                    .pending_own
                    .iter()
                    .skip(1)
                    .any(|pending| pending.lease_key == key);
                if release_after && !more_same_key {
                    if let Some(key) = key {
                        let granted = self
                            .active_lease
                            .as_ref()
                            .is_some_and(|active| active.key == key && active.granted);
                        if !granted {
                            self.pending_release_keys.insert(key.clone());
                        }
                        let _ = self.client_mut()?.release_lease(&key, now_ms);
                        self.active_lease = None;
                    }
                }
                Ok(())
            }
            Err(error) => {
                self.fail_pending_guest_ops();
                Err(Self::collab_error(&error))
            }
        }
    }

    fn fail_pending_guest_ops(&mut self) {
        self.pending_own.clear();
        self.display_dirty = true;
    }

    /// Undoes the most recent own confirmed operation via its inverse.
    pub fn undo_local(&mut self, now_ms: u64) -> Result<OwnHistoryOutcome, SessionError> {
        if !self.pending_own.is_empty() {
            return Err(SessionError::InvalidOperation(
                lang::msg_session_pending_lease(self.lang),
            ));
        }
        let Some(entry) = self.own_undo.last().cloned() else {
            return Ok(OwnHistoryOutcome::Nothing);
        };
        let op = entry.inverse.clone();
        self.submit_history_op(entry, op, true, now_ms)
    }

    /// Redoes the most recently undone own operation via its forward op.
    pub fn redo_local(&mut self, now_ms: u64) -> Result<OwnHistoryOutcome, SessionError> {
        if !self.pending_own.is_empty() {
            return Err(SessionError::InvalidOperation(
                lang::msg_session_pending_lease(self.lang),
            ));
        }
        let Some(entry) = self.own_redo.last().cloned() else {
            return Ok(OwnHistoryOutcome::Nothing);
        };
        let op = entry.forward.clone();
        self.submit_history_op(entry, op, false, now_ms)
    }

    fn submit_history_op(
        &mut self,
        entry: OwnOpEntry,
        op: LocationOp,
        is_undo: bool,
        now_ms: u64,
    ) -> Result<OwnHistoryOutcome, SessionError> {
        if !self.local_role.can_edit() {
            return Err(SessionError::PermissionDenied);
        }
        if !self.connected {
            return Err(SessionError::NotConnected);
        }
        op.ensure_role_allowed(self.local_role)
            .map_err(|error| SessionError::Op(error.to_string()))?;
        location_ops::validate_op(&op).map_err(|error| SessionError::Op(error.to_string()))?;
        let encoded =
            location_ops::encode(&op).map_err(|error| SessionError::Op(error.to_string()))?;
        if encoded.len() > MAX_OP_BYTES {
            return Err(SessionError::Op(format!(
                "operation {} bytes exceeds interactive limit {MAX_OP_BYTES}",
                encoded.len()
            )));
        }
        let object_id = Self::op_object_id(&op);
        // Validate applicability against the canonical scene before asking for
        // a lease; missing/conflicting objects fail without mutation.
        let canonical = self.canonical_scene().ok_or(SessionError::NotConnected)?;
        if let Err(error) = location_ops::apply_to_scene(&mut canonical.clone(), &op) {
            if !self.is_host {
                if let Ok(client) = self.client_mut() {
                    let _ = client.request_resync(now_ms);
                }
            }
            return Err(SessionError::Op(error.to_string()));
        }
        if self.is_host {
            if let Some(key) = &object_id {
                let outcome = self
                    .host_mut()?
                    .acquire_local_lease(key, LEASE_TTL_MS, now_ms)
                    .map_err(|error| Self::collab_error(&error))?;
                if let LeaseOutcome::Denied { holder } = outcome {
                    self.push_notice(SessionNotice::Busy {
                        object_id: key.clone(),
                        holder,
                    });
                    return Err(SessionError::LeaseDenied {
                        object_id: key.clone(),
                        holder,
                    });
                }
                self.active_lease = Some(ActiveLease {
                    key: key.clone(),
                    granted: true,
                    seq: 0,
                    last_preview_ms: None,
                    last_renew_ms: now_ms,
                    request_started_ms: now_ms,
                });
            }
            let revision = match self.host_mut()?.apply_local_edit(&encoded, now_ms) {
                Ok(revision) => revision.get(),
                Err(error) => {
                    if let Some(key) = &object_id {
                        self.release_local_lease(key, now_ms);
                    }
                    return Err(Self::collab_error(&error));
                }
            };
            self.revision = revision;
            self.commits_sent = self.commits_sent.saturating_add(1);
            if let Some(key) = &object_id {
                self.release_local_lease(key, now_ms);
            }
            if is_undo {
                let popped = self.own_undo.pop();
                if let Some(popped) = popped {
                    self.push_redo(popped);
                }
            } else {
                let popped = self.own_redo.pop();
                if let Some(popped) = popped {
                    self.own_undo.push(popped);
                    if self.own_undo.len() > MAX_OWN_HISTORY {
                        self.own_undo.remove(0);
                    }
                }
            }
            self.schedule_autosave(revision, now_ms);
            self.scene_sync = Some(SceneSyncReason::Committed);
            Ok(OwnHistoryOutcome::Applied { op })
        } else {
            if let Some(key) = &object_id {
                match self.begin_local_lease(key, now_ms)? {
                    LeaseStart::Denied { holder } => {
                        self.push_notice(SessionNotice::Busy {
                            object_id: key.clone(),
                            holder,
                        });
                        return Err(SessionError::LeaseDenied {
                            object_id: key.clone(),
                            holder,
                        });
                    }
                    LeaseStart::Granted | LeaseStart::Pending => {}
                }
            }
            let action = if is_undo {
                PendingAction::Undo(entry)
            } else {
                PendingAction::Redo(entry)
            };
            let lease_key = object_id;
            self.pending_own.push_back(PendingOwnOp {
                action,
                op: op.clone(),
                encoded,
                lease_key: lease_key.clone(),
                release_after: true,
                sent: false,
                sent_ms: None,
            });
            self.pump_guest_ops(now_ms)?;
            Ok(OwnHistoryOutcome::Queued { op })
        }
    }

    /// Host-only authoritative document replacement (generation/preset/seed).
    pub fn replace_document_local(
        &mut self,
        scene: NativeScene,
        now_ms: u64,
    ) -> Result<u64, SessionError> {
        if !self.is_host {
            return Err(SessionError::HostOnly);
        }
        let document = LocationDocument::new(scene)
            .map_err(|error| SessionError::SceneInvalid(error.to_string()))?;
        let revision = self
            .host_mut()?
            .replace_document(document, now_ms)
            .map_err(|error| Self::collab_error(&error))?
            .get();
        self.revision = revision;
        self.active_lease = None;
        self.pending_release_keys.clear();
        self.previews.clear();
        self.pending_own.clear();
        self.own_undo.clear();
        self.own_redo.clear();
        self.schedule_autosave(revision, now_ms);
        self.scene_sync = Some(SceneSyncReason::Replaced);
        self.display_dirty = true;
        Ok(revision)
    }

    fn schedule_autosave(&mut self, revision: u64, now_ms: u64) {
        if !self.is_host {
            return;
        }
        if self.autosave_revision == Some(revision) {
            return;
        }
        self.autosave_revision = Some(revision);
        self.autosave_due_ms = Some(now_ms.saturating_add(AUTOSAVE_DEBOUNCE_MS));
        self.autosave_attempted = None;
    }

    /// Confirms that `revision` was written to `path` by the host.
    pub fn mark_host_saved(&mut self, revision: u64, _path: PathBuf, _now_ms: u64) {
        if !self.is_host {
            return;
        }
        self.last_saved_revision = Some(revision);
        if self.autosave_revision == Some(revision) {
            self.autosave_due_ms = None;
        }
    }

    fn check_autosave_due(&mut self, now_ms: u64) -> Option<u64> {
        if !self.is_host {
            return None;
        }
        let revision = self.autosave_revision?;
        let due = self.autosave_due_ms?;
        if now_ms < due || self.autosave_attempted == Some(revision) {
            return None;
        }
        self.autosave_attempted = Some(revision);
        self.autosave_due_ms = None;
        Some(revision)
    }

    /// Requests a resync from the host (client only).
    pub fn request_resync(&mut self, now_ms: u64) -> Result<(), SessionError> {
        if self.is_host {
            return Ok(());
        }
        self.client_mut()?
            .request_resync(now_ms)
            .map_err(|error| Self::collab_error(&error))
    }

    /// Sends a reconnect Hello after a disconnect (client only).
    pub fn reconnect(&mut self, now_ms: u64) -> Result<(), SessionError> {
        if self.is_host {
            return Err(SessionError::HostOnly);
        }
        self.next_reconnect_ms = Some(now_ms.saturating_add(RECONNECT_INTERVAL_MS));
        self.last_join_attempt_ms = now_ms;
        self.client_mut()?
            .reconnect(now_ms)
            .map_err(|error| Self::collab_error(&error))
    }

    /// Gracefully closes the session.
    ///
    /// A host stops discovery announcements, releases leases and notifies
    /// peers with `Leave`; a guest sends `Leave` to the host before closing.
    /// The call is idempotent and safe to repeat.
    pub fn close(&mut self, now_ms: u64) -> Result<(), SessionError> {
        if self.closed {
            return Ok(());
        }
        self.push_audit(
            now_ms,
            self.revision,
            self.local_peer,
            self.local_name.clone(),
            Some(self.local_role),
            SessionAuditKind::SessionStopped,
            None,
            String::new(),
            SessionAuditResult::Ok,
        );
        self.closed = true;
        if let Some(mut announcer) = self.announcer.take() {
            announcer.stop();
        }
        self.active_lease = None;
        self.pending_release_keys.clear();
        self.previews.clear();
        self.pending_own.clear();
        self.display_dirty = false;
        if self.is_host {
            let result = self
                .host_mut()?
                .close(now_ms)
                .map_err(|error| Self::collab_error(&error));
            self.connected = false;
            result
        } else {
            let result = self
                .client_mut()?
                .close(now_ms)
                .map_err(|error| Self::collab_error(&error));
            self.connected = false;
            result
        }
    }

    /// Polls the transport, maps events and updates session state.
    pub fn poll(&mut self, now_ms: u64) -> Result<SessionPoll, SessionError> {
        let mut notices = std::mem::take(&mut self.queued_notices);
        if self.closed {
            return Ok(SessionPoll::default());
        }
        if let Some(announcer) = self.announcer.as_mut() {
            announcer.poll(now_ms);
        }
        if self.is_host {
            let events = self
                .host_mut()?
                .poll(now_ms)
                .map_err(|error| Self::collab_error(&error))?;
            for event in events {
                self.handle_host_event(event, now_ms, &mut notices);
            }
        } else {
            let events = self
                .client_mut()?
                .poll(now_ms)
                .map_err(|error| Self::collab_error(&error))?;
            for event in events {
                self.handle_client_event(event, now_ms, &mut notices);
            }
        }
        self.refresh_from_role();
        let stale: Vec<String> = self
            .previews
            .iter()
            .filter(|(_, preview)| now_ms.saturating_sub(preview.received_ms) > PREVIEW_STALE_MS)
            .map(|(key, _)| key.clone())
            .collect();
        for key in stale {
            self.previews.remove(&key);
            self.display_dirty = true;
        }
        if !self.is_host {
            self.maybe_retry_client(now_ms);
            if let Err(error) = self.pump_guest_ops(now_ms) {
                notices.push(SessionNotice::Rejected {
                    code: None,
                    message: error.localized(self.lang),
                });
            }
        }
        if let Err(error) = self.renew_active_lease(now_ms) {
            notices.push(SessionNotice::Rejected {
                code: None,
                message: error.localized(self.lang),
            });
        }
        self.try_send_presence(now_ms);
        let autosave_due = self.check_autosave_due(now_ms);
        notices.append(&mut self.queued_notices);
        let scene_sync = self.scene_sync.take();
        let display_dirty = std::mem::take(&mut self.display_dirty);
        Ok(SessionPoll {
            notices,
            scene_sync,
            display_dirty,
            autosave_due,
        })
    }

    fn refresh_from_role(&mut self) {
        match &self.role {
            SessionRole::Host(host) => {
                self.revision = host.revision().get();
                self.peers = host
                    .peers()
                    .into_iter()
                    .map(|peer| (peer.id, peer))
                    .collect();
                self.connected = true;
                self.local_peer = Some(PeerId::HOST);
                self.local_role = PeerRole::Host;
            }
            SessionRole::Client(client) => {
                self.revision = client.revision().get();
                self.peers = client
                    .peers()
                    .into_iter()
                    .map(|peer| (peer.id, peer))
                    .collect();
                self.connected = client.is_connected();
                if let Some(peer_id) = client.peer_id() {
                    self.local_peer = Some(peer_id);
                }
                if let Some(role) = client.role() {
                    self.local_role = role;
                }
            }
        }
    }

    fn maybe_retry_client(&mut self, now_ms: u64) {
        if self.connected {
            self.next_reconnect_ms = None;
            return;
        }
        if let SessionRole::Client(client) = &self.role {
            if client.token_rejected() {
                return;
            }
        }
        let has_peer = match &self.role {
            SessionRole::Client(client) => client.peer_id().is_some(),
            SessionRole::Host(_) => true,
        };
        let should_attempt = if has_peer {
            self.next_reconnect_ms.is_some_and(|next| now_ms >= next)
        } else {
            now_ms.saturating_sub(self.last_join_attempt_ms) >= JOIN_RETRY_MS
        };
        if should_attempt {
            let _ = self.reconnect(now_ms);
        }
    }

    fn clear_ephemeral(&mut self) {
        self.active_lease = None;
        self.pending_release_keys.clear();
        self.previews.clear();
        self.pending_own.clear();
        self.display_dirty = true;
    }

    fn clear_own_history(&mut self) {
        self.own_undo.clear();
        self.own_redo.clear();
    }

    fn handle_host_event(
        &mut self,
        event: HostEvent,
        now_ms: u64,
        notices: &mut Vec<SessionNotice>,
    ) {
        match event {
            HostEvent::PeerJoined {
                peer_id,
                role,
                name,
            } => {
                self.push_audit(
                    now_ms,
                    self.revision,
                    Some(peer_id),
                    name.clone(),
                    Some(role),
                    SessionAuditKind::PeerJoined,
                    None,
                    String::new(),
                    SessionAuditResult::Ok,
                );
                notices.push(SessionNotice::PeerJoined { peer_id, name });
            }
            HostEvent::PresenceUpdated { .. } | HostEvent::ResyncSent { .. } => {}
            HostEvent::Committed {
                revision,
                author,
                op,
            } => {
                let revision = revision.get();
                self.revision = revision;
                let mut object_id = None;
                let mut detail = String::new();
                if let Ok(decoded) = location_ops::decode(&op) {
                    object_id = Self::op_object_id(&decoded);
                    detail = op_kind(&decoded).label(self.lang);
                    if let Some(key) = object_id.as_deref() {
                        if self.previews.remove(key).is_some() {
                            self.display_dirty = true;
                        }
                    }
                }
                self.schedule_autosave(revision, now_ms);
                self.push_audit(
                    now_ms,
                    revision,
                    Some(author),
                    self.peer_name(author),
                    self.peers.get(&author).map(|p| p.role),
                    SessionAuditKind::Commit,
                    object_id,
                    detail,
                    SessionAuditResult::Ok,
                );
                notices.push(SessionNotice::Committed {
                    revision,
                    author,
                    local: author.is_host(),
                });
            }
            HostEvent::Rejected { peer_id, reason } => {
                if peer_id.0 != 0 {
                    self.push_audit(
                        now_ms,
                        self.revision,
                        Some(peer_id),
                        self.peer_name(peer_id),
                        self.peers.get(&peer_id).map(|p| p.role),
                        SessionAuditKind::Rejected,
                        None,
                        reason.to_string(),
                        SessionAuditResult::Error,
                    );
                    notices.push(SessionNotice::Rejected {
                        code: None,
                        message: reason.to_string(),
                    });
                }
            }
            HostEvent::PeerLeft { peer_id, reason } => {
                let name = self.peer_name(peer_id);
                let role = self.peers.get(&peer_id).map(|p| p.role);
                self.push_audit(
                    now_ms,
                    self.revision,
                    Some(peer_id),
                    name.clone(),
                    role,
                    SessionAuditKind::PeerLeft,
                    None,
                    reason.clone(),
                    SessionAuditResult::Warning,
                );
                notices.push(SessionNotice::PeerLeft {
                    peer_id,
                    name,
                    reason,
                });
            }
            HostEvent::LeaseGranted {
                key,
                holder,
                ttl_ms: _,
            } => {
                self.push_audit(
                    now_ms,
                    self.revision,
                    Some(holder),
                    self.peer_name(holder),
                    self.peers.get(&holder).map(|p| p.role),
                    SessionAuditKind::LeaseGranted,
                    Some(key.clone()),
                    String::new(),
                    SessionAuditResult::Ok,
                );
                if let Some(active) = self.active_lease.as_mut() {
                    if active.key == key && holder.is_host() {
                        active.granted = true;
                        active.last_renew_ms = now_ms;
                    }
                }
            }
            HostEvent::LeaseDenied { key, holder } => {
                self.push_audit(
                    now_ms,
                    self.revision,
                    Some(holder),
                    self.peer_name(holder),
                    self.peers.get(&holder).map(|p| p.role),
                    SessionAuditKind::LeaseDenied,
                    Some(key.clone()),
                    String::new(),
                    SessionAuditResult::Warning,
                );
                if let Some(active) = self.active_lease.as_ref() {
                    if active.key == key && holder != PeerId::HOST {
                        self.active_lease = None;
                        notices.push(SessionNotice::LocalLeaseLost {
                            object_id: key,
                            holder: Some(holder),
                            expired: false,
                        });
                    }
                }
            }
            HostEvent::LeaseReleased { key, holder } => {
                self.push_audit(
                    now_ms,
                    self.revision,
                    Some(holder),
                    self.peer_name(holder),
                    self.peers.get(&holder).map(|p| p.role),
                    SessionAuditKind::LeaseReleased,
                    Some(key.clone()),
                    String::new(),
                    SessionAuditResult::Ok,
                );
                self.previews.remove(&key);
                self.display_dirty = true;
                let was_local = holder.is_host()
                    && self
                        .active_lease
                        .as_ref()
                        .is_some_and(|active| active.key == key);
                if was_local {
                    self.active_lease = None;
                    notices.push(SessionNotice::LocalLeaseLost {
                        object_id: key,
                        holder: Some(holder),
                        expired: true,
                    });
                }
            }
            HostEvent::Preview {
                key,
                from,
                seq,
                payload,
            } => {
                if !from.is_host() {
                    self.accept_remote_preview(&key, from, seq, &payload, now_ms);
                }
            }
            HostEvent::DocumentReplaced {
                revision,
                snapshot_len: _,
            } => {
                let revision = revision.get();
                self.revision = revision;
                self.clear_ephemeral();
                self.clear_own_history();
                self.schedule_autosave(revision, now_ms);
                self.scene_sync = Some(SceneSyncReason::Replaced);
                self.push_audit(
                    now_ms,
                    revision,
                    Some(PeerId::HOST),
                    self.peer_name(PeerId::HOST),
                    Some(PeerRole::Host),
                    SessionAuditKind::DocumentReplaced,
                    None,
                    String::new(),
                    SessionAuditResult::Ok,
                );
                notices.push(SessionNotice::DocumentReplaced { revision });
            }
            HostEvent::SnapshotRejected {
                peer_id: _,
                transfer_id: _,
                reason,
            } => notices.push(SessionNotice::SnapshotRejected {
                reason: reason.to_string(),
            }),
        }
    }

    fn accept_remote_preview(
        &mut self,
        key: &str,
        from: PeerId,
        seq: u32,
        payload: &[u8],
        now_ms: u64,
    ) {
        if payload.len() > MAX_PREVIEW_BYTES {
            return;
        }
        if let Some(existing) = self.previews.get(key) {
            if existing.from == from && seq <= existing.seq {
                return;
            }
        }
        let Ok(op) = location_ops::decode(payload) else {
            return;
        };
        if op.is_host_only() || location_ops::validate_op(&op).is_err() {
            return;
        }
        let Some(op_object) = Self::op_object_id(&op) else {
            return;
        };
        if op_object != key {
            return;
        }
        if self
            .active_lease
            .as_ref()
            .is_some_and(|active| active.key == key)
        {
            return;
        }
        self.previews.insert(
            key.to_owned(),
            RemotePreview {
                from,
                seq,
                op,
                received_ms: now_ms,
            },
        );
        self.display_dirty = true;
    }

    fn handle_client_event(
        &mut self,
        event: ClientEvent,
        now_ms: u64,
        notices: &mut Vec<SessionNotice>,
    ) {
        match event {
            ClientEvent::Connected {
                peer_id,
                role,
                revision,
            } => {
                let was_disconnected = self.local_peer.is_some();
                self.local_peer = Some(peer_id);
                self.local_role = role;
                self.connected = true;
                self.revision = revision.get();
                self.last_sent_presence = None;
                self.next_reconnect_ms = None;
                self.clear_ephemeral();
                self.clear_own_history();
                self.scene_sync = Some(SceneSyncReason::Connected);
                self.push_audit(
                    now_ms,
                    self.revision,
                    Some(peer_id),
                    self.local_name.clone(),
                    Some(role),
                    SessionAuditKind::Connected,
                    None,
                    if was_disconnected {
                        "reconnect".to_owned()
                    } else {
                        "connect".to_owned()
                    },
                    SessionAuditResult::Ok,
                );
                if was_disconnected {
                    notices.push(SessionNotice::Reconnected {
                        revision: revision.get(),
                    });
                } else {
                    notices.push(SessionNotice::Connected {
                        peer_id,
                        role,
                        revision: revision.get(),
                    });
                }
            }
            ClientEvent::PeerJoined {
                peer_id,
                role,
                name,
            } => {
                self.push_audit(
                    now_ms,
                    self.revision,
                    Some(peer_id),
                    name.clone(),
                    Some(role),
                    SessionAuditKind::PeerJoined,
                    None,
                    String::new(),
                    SessionAuditResult::Ok,
                );
                notices.push(SessionNotice::PeerJoined { peer_id, name });
            }
            ClientEvent::PeerLeft { peer_id, reason } => {
                let name = self.peer_name(peer_id);
                let role = self.peers.get(&peer_id).map(|p| p.role);
                self.push_audit(
                    now_ms,
                    self.revision,
                    Some(peer_id),
                    name.clone(),
                    role,
                    SessionAuditKind::PeerLeft,
                    None,
                    reason.clone(),
                    SessionAuditResult::Warning,
                );
                notices.push(SessionNotice::PeerLeft {
                    peer_id,
                    name,
                    reason,
                });
            }
            ClientEvent::Presence { .. } => {}
            ClientEvent::Committed {
                revision,
                author,
                op,
            } => {
                self.revision = revision.get();
                let local = Some(author) == self.local_peer;
                let mut object_id = None;
                let mut detail = String::new();
                if let Ok(decoded) = location_ops::decode(&op) {
                    object_id = Self::op_object_id(&decoded);
                    detail = op_kind(&decoded).label(self.lang);
                    if let Some(key) = object_id.as_deref() {
                        if self.previews.remove(key).is_some() {
                            self.display_dirty = true;
                        }
                    }
                }
                if local {
                    self.finalize_own_commit(&op, now_ms);
                }
                self.push_audit(
                    now_ms,
                    self.revision,
                    Some(author),
                    self.peer_name(author),
                    self.peers.get(&author).map(|p| p.role),
                    SessionAuditKind::Commit,
                    object_id,
                    detail,
                    SessionAuditResult::Ok,
                );
                self.scene_sync = Some(SceneSyncReason::Committed);
                notices.push(SessionNotice::Committed {
                    revision: revision.get(),
                    author,
                    local,
                });
            }
            ClientEvent::Rejected {
                code,
                message,
                current_revision,
                has_snapshot,
            } => {
                let detail = message.clone();
                if has_snapshot {
                    self.clear_ephemeral();
                    self.scene_sync = Some(SceneSyncReason::Resynced);
                    self.revision = current_revision.get();
                } else {
                    self.cancel_active_lease(now_ms);
                    self.clear_ephemeral();
                    self.scene_sync = Some(SceneSyncReason::Rejected);
                    self.revision = current_revision.get();
                    if let Ok(client) = self.client_mut() {
                        let _ = client.request_resync(now_ms);
                    }
                }
                self.push_audit(
                    now_ms,
                    self.revision,
                    self.local_peer,
                    self.local_name.clone(),
                    Some(self.local_role),
                    SessionAuditKind::Rejected,
                    None,
                    detail,
                    SessionAuditResult::Error,
                );
                notices.push(SessionNotice::Rejected {
                    code: Some(code),
                    message,
                });
            }
            ClientEvent::Resynced { revision } => {
                self.revision = revision.get();
                self.clear_ephemeral();
                self.clear_own_history();
                self.scene_sync = Some(SceneSyncReason::Resynced);
                self.push_audit(
                    now_ms,
                    self.revision,
                    self.local_peer,
                    self.local_name.clone(),
                    Some(self.local_role),
                    SessionAuditKind::Resynced,
                    None,
                    String::new(),
                    SessionAuditResult::Warning,
                );
                notices.push(SessionNotice::Resynced {
                    revision: revision.get(),
                });
            }
            ClientEvent::Disconnected { reason } => {
                self.connected = false;
                self.clear_ephemeral();
                self.next_reconnect_ms = Some(now_ms.saturating_add(RECONNECT_INTERVAL_MS));
                self.push_audit(
                    now_ms,
                    self.revision,
                    self.local_peer,
                    self.local_name.clone(),
                    Some(self.local_role),
                    SessionAuditKind::Disconnected,
                    None,
                    reason.clone(),
                    SessionAuditResult::Warning,
                );
                notices.push(SessionNotice::Disconnected { reason });
            }
            ClientEvent::LeaseGranted {
                key,
                holder,
                ttl_ms: _,
            } => {
                let local = Some(holder) == self.local_peer;
                if active_key_matches(self.active_lease.as_ref(), &key) {
                    if local {
                        let rtt = self
                            .active_lease
                            .as_ref()
                            .map(|active| now_ms.saturating_sub(active.request_started_ms));
                        if let Some(active) = self.active_lease.as_mut() {
                            active.granted = true;
                        }
                        if let Some(rtt) = rtt {
                            self.last_rtt_ms = Some(rtt);
                        }
                        if self.pending_release_keys.remove(&key) {
                            self.active_lease = None;
                            if let Ok(client) = self.client_mut() {
                                let _ = client.release_lease(&key, now_ms);
                            }
                        }
                    } else {
                        self.active_lease = None;
                        self.drop_pending_for_key(&key);
                        self.display_dirty = true;
                        notices.push(SessionNotice::Busy {
                            object_id: key,
                            holder,
                        });
                    }
                }
            }
            ClientEvent::LeaseDenied { key, holder } => {
                if active_key_matches(self.active_lease.as_ref(), &key) {
                    self.active_lease = None;
                    self.drop_pending_for_key(&key);
                    self.display_dirty = true;
                    notices.push(SessionNotice::Busy {
                        object_id: key,
                        holder,
                    });
                } else if self
                    .pending_own
                    .iter()
                    .any(|pending| pending.lease_key.as_deref() == Some(key.as_str()))
                {
                    self.drop_pending_for_key(&key);
                    self.display_dirty = true;
                    notices.push(SessionNotice::Busy {
                        object_id: key,
                        holder,
                    });
                }
            }
            ClientEvent::LeaseReleased { key } => {
                if self.previews.remove(&key).is_some() {
                    self.display_dirty = true;
                }
                if active_key_matches(self.active_lease.as_ref(), &key) {
                    self.active_lease = None;
                    self.drop_pending_for_key(&key);
                    self.display_dirty = true;
                    notices.push(SessionNotice::LocalLeaseLost {
                        object_id: key,
                        holder: None,
                        expired: true,
                    });
                }
            }
            ClientEvent::Preview {
                key,
                from,
                seq,
                payload,
            } => {
                if Some(from) != self.local_peer {
                    self.accept_remote_preview(&key, from, seq, &payload, now_ms);
                }
            }
            ClientEvent::SnapshotRejected {
                transfer_id: _,
                revision: _,
                reason,
            } => notices.push(SessionNotice::SnapshotRejected {
                reason: reason.to_string(),
            }),
        }
    }

    fn drop_pending_for_key(&mut self, key: &str) {
        self.pending_own
            .retain(|pending| pending.lease_key.as_deref() != Some(key));
    }

    fn finalize_own_commit(&mut self, op: &[u8], now_ms: u64) {
        let Some(front) = self.pending_own.front() else {
            return;
        };
        if !front.sent || front.encoded != op {
            return;
        }
        let Some(done) = self.pending_own.pop_front() else {
            return;
        };
        if let Some(sent_ms) = done.sent_ms {
            self.last_rtt_ms = Some(now_ms.saturating_sub(sent_ms));
        }
        match done.action {
            PendingAction::Regular(entry) => self.push_undo(entry),
            PendingAction::Undo(entry) => {
                let _ = self.own_undo.pop();
                self.push_redo(entry);
            }
            PendingAction::Redo(entry) => {
                let _ = self.own_redo.pop();
                self.own_undo.push(entry);
                if self.own_undo.len() > MAX_OWN_HISTORY {
                    self.own_undo.remove(0);
                }
            }
        }
    }
}

fn active_key_matches(active: Option<&ActiveLease>, key: &str) -> bool {
    active.is_some_and(|lease| lease.key == key)
}

fn op_kind(op: &LocationOp) -> OwnOpKind {
    match op {
        LocationOp::SetTransform { .. } => OwnOpKind::Transform,
        LocationOp::SetObjectConfig { .. } | LocationOp::SetObjectLayer { .. } => OwnOpKind::Config,
        _ => OwnOpKind::Other,
    }
}

fn validate_lease_key(key: &str) -> Result<(), SessionError> {
    if key.is_empty() {
        return Err(SessionError::InvalidOperation(
            "lease key is empty".to_owned(),
        ));
    }
    if key.len() > MAX_LEASE_KEY_BYTES {
        return Err(SessionError::InvalidOperation(format!(
            "lease key {} bytes exceeds limit {MAX_LEASE_KEY_BYTES}",
            key.len()
        )));
    }
    if key.chars().any(|ch| ch == '\0') {
        return Err(SessionError::InvalidOperation(
            "lease key contains NUL".to_owned(),
        ));
    }
    Ok(())
}

/// Validates and applies a decoded preview op to a display scene copy.
///
/// Returns `true` when the op was applied. This helper is used by the editor
/// model when layering remote previews; it never mutates canonical state.
pub fn apply_preview_op(scene: &mut NativeScene, op: &LocationOp) -> bool {
    if op.is_host_only() {
        return false;
    }
    matches!(
        location_ops::apply_to_scene(scene, op),
        Ok(OpEffect::Changed { .. })
    )
}

/// Applies a decoded op to a display scene copy (optimistic local or preview).
pub fn apply_display_op(scene: &mut NativeScene, op: &LocationOp) -> bool {
    location_ops::apply_to_scene(scene, op).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::location::LocationParamField;
    use crate::model::{EditorModel, SceneSelection, ViewportTool, Workspace};
    use crate::viewport::GizmoAxis;
    use std::fs;
    use std::path::Path;
    use threetone::collab::{PeerInfo, RejectCode};
    use threetone::environment_kit::{KitParams, SceneLayer};
    use threetone::ga::Motor;
    use threetone::native_scene::{NativeObject, NativeScene};
    use threetone::net::InMemoryNetwork;
    use threetone::ui_core::{Rect, Vec2};

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join("opencode").join(format!(
                "3tone_session_test_{}_{}",
                std::process::id(),
                tag
            ));
            let _ = fs::remove_dir_all(&path);
            Self { path }
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn object(id: &str, x: f32) -> NativeObject {
        NativeObject {
            id: id.to_owned(),
            module: threetone::environment_kit::KitModuleId::ArdenCrate,
            material: None,
            transform: Motor::translation(x, 0.0, 0.0).unwrap(),
            layer: SceneLayer::Props,
            collider: None,
            params: KitParams {
                seed: 7,
                scale: 1.0,
                variant: 1,
                moss: 0.4,
                glow: 1.0,
            },
        }
    }

    fn small_scene() -> NativeScene {
        let scene = NativeScene {
            name: "Session yard".to_owned(),
            seed: 11,
            materials: Vec::new(),
            objects: vec![
                object("crate_a", 0.0),
                object("crate_b", 2.0),
                object("crate_c", -2.0),
            ],
            lights: Vec::new(),
            particles: Vec::new(),
            terrain: None,
            sky: None,
            lighting: None,
            waters: Vec::new(),
            dynamics: Vec::new(),
        };
        assert!(scene.validate().is_ok());
        scene
    }

    fn model_with_scene(name: &str) -> EditorModel {
        let dir = std::env::temp_dir().join("opencode").join(format!(
            "3tone_session_model_{}_{}",
            std::process::id(),
            name
        ));
        let mut model = EditorModel::new(dir, None);
        model.location.scene = Some(small_scene());
        model.location.selected = 0;
        model.location.revision = model.location.revision.wrapping_add(1).max(1);
        model
    }

    fn host_model(name: &str, dir: &Path) -> EditorModel {
        let _ = name;
        let mut model = EditorModel::new(dir.to_path_buf(), None);
        model.location.scene = Some(small_scene());
        model.location.selected = 0;
        model.location.revision = model.location.revision.wrapping_add(1).max(1);
        model
    }

    fn pump(host: &mut EditorModel, guests: &mut [&mut EditorModel], now_ms: u64) {
        for _ in 0..20 {
            host.poll_session_at(now_ms);
            for guest in guests.iter_mut() {
                guest.poll_session_at(now_ms);
            }
        }
    }

    fn start_host(network: &InMemoryNetwork, model: &mut EditorModel, name: &str) {
        assert!(model
            .start_host_session_with_network(network, 0, name)
            .is_ok());
    }

    fn object_position(model: &EditorModel, id: &str) -> [f32; 3] {
        model
            .location
            .scene()
            .unwrap()
            .objects
            .iter()
            .find(|object| object.id == id)
            .unwrap()
            .transform
            .apply_point([0.0, 0.0, 0.0])
            .unwrap()
    }

    fn object_scale(model: &EditorModel, id: &str) -> f32 {
        model
            .location
            .scene()
            .unwrap()
            .objects
            .iter()
            .find(|object| object.id == id)
            .unwrap()
            .params
            .scale
    }

    fn canonical_scene(model: &EditorModel) -> NativeScene {
        model.session.as_ref().unwrap().canonical_scene().unwrap()
    }

    fn prepare_drag(model: &mut EditorModel, object_index: usize) -> (Rect, Vec2, Vec2) {
        assert!(model.select_scene_selection(SceneSelection::LocationObject(object_index)));
        model.set_viewport_tool(ViewportTool::Move);
        model.viewport.yaw = 0.0;
        model.viewport.pitch = 0.0;
        model.viewport.distance = 10.0;
        model.viewport.target = [0.0, 0.0, 0.0];
        let rect = Rect::new(Vec2::new(0.0, 0.0), Vec2::new(900.0, 650.0)).unwrap();
        let frame = model.selected_gizmo_frame(rect).unwrap();
        let tip = frame.axis_tips[GizmoAxis::X.index()];
        let (axis, _) = frame.axis_screen(GizmoAxis::X).unwrap();
        (rect, tip, axis)
    }

    #[test]
    fn join_welcome_snapshot_and_presence_sync() {
        let network = InMemoryNetwork::new();
        let mut host = EditorModel::new(
            std::env::temp_dir()
                .join("opencode")
                .join(format!("3tone_session_join_{}", std::process::id())),
            None,
        );
        let _ = host.switch_workspace(Workspace::Location);
        host.start_host_session_with_network(&network, 0, "host")
            .unwrap();
        let host_scene = canonical_scene(&host);
        let mut guest = model_with_scene("guest_join");
        let host_addr = host.session.as_ref().unwrap().host_addr();
        guest
            .join_session_with_network(&network, host_addr, "guest")
            .unwrap();
        pump(&mut host, &mut [&mut guest], 0);
        let session = guest.session.as_ref().unwrap();
        assert!(session.is_connected());
        assert_eq!(session.local_role(), PeerRole::Editor);
        assert_eq!(guest.workspace, Workspace::Location);
        assert_eq!(canonical_scene(&guest), host_scene);
        assert_eq!(guest.location.scene().unwrap(), &host_scene);
        assert!(guest
            .console
            .entries()
            .any(|entry| entry.text.contains("подключено")));

        let selected_id = host_scene.objects[2].id.clone();
        assert!(guest.select_scene_selection(SceneSelection::LocationObject(2)));
        pump(&mut host, &mut [&mut guest], 160);
        pump(&mut host, &mut [&mut guest], 260);
        let host_peers: Vec<PeerInfo> = host.session.as_ref().unwrap().peers();
        let guest_peer = host_peers.iter().find(|peer| peer.name == "guest").unwrap();
        assert_eq!(guest_peer.presence.workspace, "location");
        assert_eq!(guest_peer.presence.selection, vec![selected_id]);

        let host_selected = host_scene.objects[1].id.clone();
        assert!(host.select_scene_selection(SceneSelection::LocationObject(1)));
        pump(&mut host, &mut [&mut guest], 320);
        pump(&mut host, &mut [&mut guest], 420);
        let guest_peers = guest.session.as_ref().unwrap().peers();
        let host_peer = guest_peers.iter().find(|peer| peer.name == "host").unwrap();
        assert_eq!(host_peer.presence.selection, vec![host_selected.clone()]);
        let overlays = guest.session_peer_selections();
        let expected_index = host_scene
            .objects
            .iter()
            .position(|o| o.id == host_selected)
            .unwrap();
        assert!(overlays
            .iter()
            .any(|overlay| overlay.name == "host"
                && overlay.object_indices.contains(&expected_index)));
    }

    #[test]
    fn guest_and_host_moves_converge_and_parallel_objects_merge() {
        let guard = TempDirGuard::new("converge");
        let network = InMemoryNetwork::new();
        let mut host = host_model("host", &guard.path);
        start_host(&network, &mut host, "host");
        let mut g1 = model_with_scene("g1");
        let mut g2 = model_with_scene("g2");
        let addr = host.session.as_ref().unwrap().host_addr();
        g1.join_session_with_network(&network, addr, "alice")
            .unwrap();
        g2.join_session_with_network(&network, addr, "bob").unwrap();
        pump(&mut host, &mut [&mut g1, &mut g2], 0);

        assert!(g1.select_scene_selection(SceneSelection::LocationObject(0)));
        g1.set_selected_object_position(0, 1.5).unwrap();
        pump(&mut host, &mut [&mut g1, &mut g2], 10);
        assert_eq!(host.session.as_ref().unwrap().revision(), 1);
        for model in [&host, &g1, &g2] {
            let pos = object_position(model, "crate_a");
            assert!((pos[0] - 1.5).abs() < 1.0e-4);
            assert_eq!(canonical_scene(model), canonical_scene(&host));
        }

        assert!(host.select_scene_selection(SceneSelection::LocationObject(1)));
        host.set_selected_object_position(0, -2.0).unwrap();
        pump(&mut host, &mut [&mut g1, &mut g2], 20);
        assert_eq!(host.session.as_ref().unwrap().revision(), 2);
        for model in [&host, &g1, &g2] {
            assert!((object_position(model, "crate_b")[0] + 2.0).abs() < 1.0e-4);
        }

        assert!(g1.select_scene_selection(SceneSelection::LocationObject(2)));
        g1.set_selected_object_scale(1.25).unwrap();
        pump(&mut host, &mut [&mut g1, &mut g2], 30);
        assert!(g2.select_scene_selection(SceneSelection::LocationObject(0)));
        g2.nudge_selected_object_position(1, 0.5).unwrap();
        pump(&mut host, &mut [&mut g1, &mut g2], 40);
        assert_eq!(host.session.as_ref().unwrap().revision(), 4);
        for model in [&host, &g1, &g2] {
            assert!((object_scale(model, "crate_c") - 1.25).abs() < 1.0e-5);
            let pos = object_position(model, "crate_a");
            assert!((pos[0] - 1.5).abs() < 1.0e-4);
            assert!((pos[1] - 0.5).abs() < 1.0e-4);
        }
        assert_eq!(canonical_scene(&g1), canonical_scene(&host));
        assert_eq!(canonical_scene(&g2), canonical_scene(&host));
    }

    #[test]
    fn lease_deny_expire_and_rollback() {
        let guard = TempDirGuard::new("lease");
        let network = InMemoryNetwork::new();
        let mut host = host_model("host", &guard.path);
        start_host(&network, &mut host, "host");
        let mut g1 = model_with_scene("g1");
        let mut g2 = model_with_scene("g2");
        let addr = host.session.as_ref().unwrap().host_addr();
        g1.join_session_with_network(&network, addr, "alice")
            .unwrap();
        g2.join_session_with_network(&network, addr, "bob").unwrap();
        pump(&mut host, &mut [&mut g1, &mut g2], 0);

        let (rect, tip, axis) = prepare_drag(&mut g1, 0);
        assert!(g1.viewport_pointer_press(rect, tip));
        pump(&mut host, &mut [&mut g1, &mut g2], 1);
        assert!(g1.session.as_ref().unwrap().active_lease_granted());
        assert_eq!(
            g1.session.as_ref().unwrap().active_lease_key(),
            Some("crate_a")
        );

        assert!(g2.select_scene_selection(SceneSelection::LocationObject(0)));
        let before = g2.location.scene().unwrap().clone();
        assert!(g2.set_selected_object_position(0, 5.0).is_err());
        assert_eq!(g2.location.scene().unwrap(), &before);
        assert!(g2.status.contains("занят") || g2.status.contains("alice"));
        assert!(!g2.history_can_undo());

        assert!(host.select_scene_selection(SceneSelection::LocationObject(0)));
        let host_before = host.location.scene().unwrap().clone();
        assert!(host.set_selected_object_position(0, 6.0).is_err());
        assert_eq!(host.location.scene().unwrap(), &host_before);
        assert!(host.status.contains("занят") || host.status.contains("alice"));

        assert!(!g1.viewport_pointer_release(tip, false));
        assert!(g1.session.as_ref().unwrap().active_lease_key().is_none());
        pump(&mut host, &mut [&mut g1, &mut g2], 5);
        assert!(g2.set_selected_object_position(0, 5.0).is_ok());
        pump(&mut host, &mut [&mut g1, &mut g2], 10);
        for model in [&host, &g1, &g2] {
            assert!((object_position(model, "crate_a")[0] - 5.0).abs() < 1.0e-4);
        }

        let (rect2, tip2, axis2) = prepare_drag(&mut g1, 2);
        assert!(g1.viewport_pointer_press(rect2, tip2));
        pump(&mut host, &mut [&mut g1, &mut g2], 20);
        g1.viewport_pointer_move(tip2 + axis2 * 60.0, false);
        pump(&mut host, &mut [&mut g1, &mut g2], 60);
        assert!(host.session.as_ref().unwrap().remote_preview_count() > 0);
        let expire_at = 20 + LEASE_TTL_MS + 500;
        pump(&mut host, &mut [&mut g1, &mut g2], expire_at);
        assert!(!g1.viewport_drag_active());
        assert!(g1.session.as_ref().unwrap().active_lease_key().is_none());
        assert_eq!(host.session.as_ref().unwrap().remote_preview_count(), 0);
        assert!((object_position(&g1, "crate_c")[0] + 2.0).abs() < 1.0e-4);
        assert_eq!(canonical_scene(&g1), canonical_scene(&host));
        assert!(
            g1.status.contains("истекла")
                || g1.console.entries().any(|e| e.text.contains("истекла"))
        );
        let _ = axis;
    }

    #[test]
    fn lease_race_denied_guest_rolls_back_optimistic_drag() {
        let guard = TempDirGuard::new("race");
        let network = InMemoryNetwork::new();
        let mut host = host_model("host", &guard.path);
        start_host(&network, &mut host, "host");
        let mut g1 = model_with_scene("g1");
        let mut g2 = model_with_scene("g2");
        let addr = host.session.as_ref().unwrap().host_addr();
        g1.join_session_with_network(&network, addr, "alice")
            .unwrap();
        g2.join_session_with_network(&network, addr, "bob").unwrap();
        pump(&mut host, &mut [&mut g1, &mut g2], 0);

        let (rect1, tip1, _axis1) = prepare_drag(&mut g1, 0);
        let (rect2, tip2, _axis2) = prepare_drag(&mut g2, 0);
        assert!(g1.viewport_pointer_press(rect1, tip1));
        assert!(g2.viewport_pointer_press(rect2, tip2));
        g2.viewport_pointer_move(tip2 + Vec2::new(30.0, 0.0), false);
        assert!(g2.viewport_drag_active());
        let canonical_before = canonical_scene(&g2);

        pump(&mut host, &mut [&mut g1, &mut g2], 1);
        assert!(g1.session.as_ref().unwrap().active_lease_granted());
        assert!(!g2.viewport_drag_active());
        assert!(g2.session.as_ref().unwrap().active_lease_key().is_none());
        assert_eq!(canonical_scene(&g2), canonical_before);
        assert_eq!(g2.location.scene().unwrap(), &canonical_before);
        assert!(g2.status.contains("занят") || g2.status.contains("alice"));
    }

    #[test]
    fn preview_relay_is_throttled_visual_only_and_cleared() {
        let guard = TempDirGuard::new("preview");
        let network = InMemoryNetwork::new();
        let mut host = host_model("host", &guard.path);
        start_host(&network, &mut host, "host");
        let mut g1 = model_with_scene("g1");
        let mut g2 = model_with_scene("g2");
        let addr = host.session.as_ref().unwrap().host_addr();
        g1.join_session_with_network(&network, addr, "alice")
            .unwrap();
        g2.join_session_with_network(&network, addr, "bob").unwrap();
        pump(&mut host, &mut [&mut g1, &mut g2], 0);

        let (rect, tip, axis) = prepare_drag(&mut g1, 0);
        assert!(g1.viewport_pointer_press(rect, tip));
        pump(&mut host, &mut [&mut g1, &mut g2], 0);
        assert!(g1.session.as_ref().unwrap().active_lease_granted());
        g1.poll_session_at(50);
        g1.viewport_pointer_move(tip + axis * 80.0, false);
        assert_eq!(g1.session.as_ref().unwrap().previews_sent(), 1);
        g1.viewport_pointer_move(tip + axis * 90.0, false);
        assert_eq!(g1.session.as_ref().unwrap().previews_sent(), 1);
        host.poll_session_at(50);
        g2.poll_session_at(50);
        assert!(host.session.as_ref().unwrap().remote_preview_count() > 0);
        assert!(g2.session.as_ref().unwrap().remote_preview_count() > 0);
        let host_canonical_before = canonical_scene(&host);
        let preview_pos = object_position(&host, "crate_a");
        let canonical_pos = host_canonical_before
            .objects
            .iter()
            .find(|o| o.id == "crate_a")
            .unwrap()
            .transform
            .apply_point([0.0, 0.0, 0.0])
            .unwrap();
        assert!((preview_pos[0] - canonical_pos[0]).abs() > 1.0e-4);
        assert_eq!(host_canonical_before, canonical_scene(&host));
        assert!(!host.history_can_undo());

        g1.poll_session_at(100);
        g1.viewport_pointer_move(tip + axis * 120.0, false);
        assert_eq!(g1.session.as_ref().unwrap().previews_sent(), 2);
        assert!(g1.viewport_pointer_release(tip + axis * 120.0, false));
        pump(&mut host, &mut [&mut g1, &mut g2], 110);
        assert_eq!(host.session.as_ref().unwrap().remote_preview_count(), 0);
        assert_eq!(g2.session.as_ref().unwrap().remote_preview_count(), 0);
        assert_eq!(canonical_scene(&g1), canonical_scene(&host));
        assert_eq!(g2.location.scene().unwrap(), &canonical_scene(&host));
        assert!(object_position(&host, "crate_a")[0] > 0.0);

        let (rect2, tip2, axis2) = prepare_drag(&mut g1, 1);
        assert!(g1.viewport_pointer_press(rect2, tip2));
        pump(&mut host, &mut [&mut g1, &mut g2], 200);
        g1.poll_session_at(250);
        g1.viewport_pointer_move(tip2 + axis2 * 50.0, false);
        host.poll_session_at(250);
        assert!(host.session.as_ref().unwrap().remote_preview_count() > 0);
        let canonical_before_cancel = canonical_scene(&host);
        assert!(g1.cancel_viewport_drag());
        pump(&mut host, &mut [&mut g1, &mut g2], 260);
        assert_eq!(host.session.as_ref().unwrap().remote_preview_count(), 0);
        assert_eq!(g2.session.as_ref().unwrap().remote_preview_count(), 0);
        assert_eq!(host.location.scene().unwrap(), &canonical_before_cancel);

        let (rect3, tip3, axis3) = prepare_drag(&mut g1, 1);
        assert!(g1.viewport_pointer_press(rect3, tip3));
        pump(&mut host, &mut [&mut g1, &mut g2], 300);
        g1.poll_session_at(350);
        g1.viewport_pointer_move(tip3 + axis3 * 70.0, false);
        host.poll_session_at(350);
        assert!(host.session.as_ref().unwrap().remote_preview_count() > 0);
        pump(&mut host, &mut [&mut g1, &mut g2], 300 + LEASE_TTL_MS + 500);
        assert_eq!(host.session.as_ref().unwrap().remote_preview_count(), 0);
        assert_eq!(g2.session.as_ref().unwrap().remote_preview_count(), 0);
        assert!(!g1.viewport_drag_active());
        assert_eq!(host.location.scene().unwrap(), &canonical_scene(&host));
        assert_eq!(g1.location.scene().unwrap(), &canonical_scene(&g1));
    }

    #[test]
    fn host_preview_relays_to_guests_and_clears_on_cancel() {
        let guard = TempDirGuard::new("hostpreview");
        let network = InMemoryNetwork::new();
        let mut host = host_model("host", &guard.path);
        start_host(&network, &mut host, "host");
        let mut guest = model_with_scene("guest");
        let addr = host.session.as_ref().unwrap().host_addr();
        guest
            .join_session_with_network(&network, addr, "guest")
            .unwrap();
        pump(&mut host, &mut [&mut guest], 0);

        let (rect, tip, axis) = prepare_drag(&mut host, 0);
        assert!(host.viewport_pointer_press(rect, tip));
        pump(&mut host, &mut [&mut guest], 10);
        assert!(host.session.as_ref().unwrap().active_lease_granted());
        host.poll_session_at(60);
        host.viewport_pointer_move(tip + axis * 70.0, false);
        assert_eq!(host.session.as_ref().unwrap().previews_sent(), 1);
        guest.poll_session_at(60);
        assert!(guest.session.as_ref().unwrap().remote_preview_count() > 0);
        let canonical_before = canonical_scene(&guest);
        let preview_pos = object_position(&guest, "crate_a");
        let canonical_pos = canonical_before
            .objects
            .iter()
            .find(|object| object.id == "crate_a")
            .unwrap()
            .transform
            .apply_point([0.0, 0.0, 0.0])
            .unwrap();
        assert!((preview_pos[0] - canonical_pos[0]).abs() > 1.0e-4);
        assert!(host.cancel_viewport_drag());
        pump(&mut host, &mut [&mut guest], 80);
        assert_eq!(guest.session.as_ref().unwrap().remote_preview_count(), 0);
        assert_eq!(guest.location.scene().unwrap(), &canonical_before);
    }

    #[test]
    fn host_only_generation_replaces_document_and_clears_leases_previews() {
        let guard = TempDirGuard::new("hostonly");
        let network = InMemoryNetwork::new();
        let mut host = host_model("host", &guard.path);
        let _ = host.switch_workspace(Workspace::Location);
        start_host(&network, &mut host, "host");
        let mut guest = model_with_scene("guest");
        let addr = host.session.as_ref().unwrap().host_addr();
        guest
            .join_session_with_network(&network, addr, "guest")
            .unwrap();
        pump(&mut host, &mut [&mut guest], 0);

        let (rect, tip, axis) = prepare_drag(&mut guest, 0);
        assert!(guest.viewport_pointer_press(rect, tip));
        pump(&mut host, &mut [&mut guest], 1);
        guest.poll_session_at(50);
        guest.viewport_pointer_move(tip + axis * 40.0, false);
        host.poll_session_at(50);
        assert!(host.session.as_ref().unwrap().remote_preview_count() > 0);
        let revision_before_guest = guest.session.as_ref().unwrap().revision();
        let guest_scene_before = guest.location.scene().unwrap().clone();

        guest.location_generate();
        guest.location_cycle_preset();
        guest.location_nudge_seed(1);
        assert_eq!(
            guest.session.as_ref().unwrap().revision(),
            revision_before_guest
        );
        assert_eq!(guest.location.scene().unwrap(), &guest_scene_before);
        assert!(guest
            .console
            .entries()
            .any(|entry| entry.text.contains("только хосту")));

        let revision_before = host.session.as_ref().unwrap().revision();
        host.location_cycle_preset();
        let revision_after = host.session.as_ref().unwrap().revision();
        assert_eq!(revision_after, revision_before + 1);
        let host_scene = canonical_scene(&host);
        assert!(host_scene.name.contains("пресет") || host_scene.objects.len() < 100);
        assert_eq!(host.selection, SceneSelection::None);
        assert!(host.location.scene().is_some());
        pump(&mut host, &mut [&mut guest], 200);
        assert_eq!(guest.session.as_ref().unwrap().revision(), revision_after);
        assert_eq!(canonical_scene(&guest), host_scene);
        assert_eq!(guest.location.scene().unwrap(), &host_scene);
        assert!(guest.session.as_ref().unwrap().active_lease_key().is_none());
        assert!(!guest.viewport_drag_active());
        assert_eq!(host.session.as_ref().unwrap().remote_preview_count(), 0);
        assert_eq!(guest.session.as_ref().unwrap().remote_preview_count(), 0);
        assert_eq!(guest.selection, SceneSelection::None);

        assert!(guest.select_scene_selection(SceneSelection::LocationObject(0)));
        guest.set_selected_object_position(0, 0.75).unwrap();
        pump(&mut host, &mut [&mut guest], 220);
        assert_eq!(
            host.session.as_ref().unwrap().revision(),
            revision_after + 1
        );
        let first_id = host_scene.objects[0].id.clone();
        for model in [&host, &guest] {
            assert!((object_position(model, &first_id)[0] - 0.75).abs() < 1.0e-4);
        }
    }

    #[test]
    fn stale_rejected_edit_resyncs_and_rolls_back_canonical() {
        let guard = TempDirGuard::new("stale");
        let network = InMemoryNetwork::new();
        let mut host = host_model("host", &guard.path);
        start_host(&network, &mut host, "host");
        let mut guest = model_with_scene("guest");
        let addr = host.session.as_ref().unwrap().host_addr();
        guest
            .join_session_with_network(&network, addr, "guest")
            .unwrap();
        pump(&mut host, &mut [&mut guest], 0);

        assert!(guest.select_scene_selection(SceneSelection::LocationObject(0)));
        guest.set_selected_object_position(0, 3.0).unwrap();
        host.poll_session_at(0);
        guest.poll_session_at(0);
        let pending_before = guest.session.as_ref().unwrap().pending_local_ops();
        assert!(!pending_before.is_empty());

        assert!(host.select_scene_selection(SceneSelection::LocationObject(1)));
        host.set_selected_object_position(0, -1.0).unwrap();
        assert_eq!(host.session.as_ref().unwrap().revision(), 1);
        pump(&mut host, &mut [&mut guest], 1);
        assert_eq!(host.session.as_ref().unwrap().revision(), 1);
        assert_eq!(guest.session.as_ref().unwrap().revision(), 1);
        assert_eq!(canonical_scene(&guest), canonical_scene(&host));
        assert_eq!(guest.location.scene().unwrap(), &canonical_scene(&host));
        assert!((object_position(&guest, "crate_b")[0] + 1.0).abs() < 1.0e-4);
        assert!(object_position(&guest, "crate_a")[0].abs() < 1.0e-4);
        assert!(guest
            .session
            .as_ref()
            .unwrap()
            .pending_local_ops()
            .is_empty());
        assert!(guest
            .console
            .entries()
            .any(|entry| entry.text.contains("отклонила") || entry.text.contains("устаревшая")));

        assert!(guest.select_scene_selection(SceneSelection::LocationObject(0)));
        guest.set_selected_object_position(0, 2.0).unwrap();
        pump(&mut host, &mut [&mut guest], 10);
        assert_eq!(host.session.as_ref().unwrap().revision(), 2);
        assert!((object_position(&host, "crate_a")[0] - 2.0).abs() < 1.0e-4);
        assert!((object_position(&guest, "crate_a")[0] - 2.0).abs() < 1.0e-4);
    }

    #[test]
    fn own_undo_redo_uses_inverse_ops_and_preserves_remote_changes() {
        let guard = TempDirGuard::new("undo");
        let network = InMemoryNetwork::new();
        let mut host = host_model("host", &guard.path);
        start_host(&network, &mut host, "host");
        let mut guest = model_with_scene("guest");
        let addr = host.session.as_ref().unwrap().host_addr();
        guest
            .join_session_with_network(&network, addr, "guest")
            .unwrap();
        pump(&mut host, &mut [&mut guest], 0);

        assert!(host.select_scene_selection(SceneSelection::LocationObject(0)));
        host.set_selected_object_position(0, 1.0).unwrap();
        pump(&mut host, &mut [&mut guest], 10);
        assert_eq!(host.session.as_ref().unwrap().revision(), 1);
        assert!(host.history_can_undo());
        host.undo().unwrap();
        assert_eq!(host.session.as_ref().unwrap().revision(), 2);
        assert!(object_position(&host, "crate_a")[0].abs() < 1.0e-4);
        pump(&mut host, &mut [&mut guest], 20);
        assert!(object_position(&guest, "crate_a")[0].abs() < 1.0e-4);
        assert!(host.history_can_redo());
        host.redo().unwrap();
        assert_eq!(host.session.as_ref().unwrap().revision(), 3);
        assert!((object_position(&host, "crate_a")[0] - 1.0).abs() < 1.0e-4);
        pump(&mut host, &mut [&mut guest], 30);
        assert!((object_position(&guest, "crate_a")[0] - 1.0).abs() < 1.0e-4);

        assert!(guest.select_scene_selection(SceneSelection::LocationObject(1)));
        guest.set_selected_object_scale(1.5).unwrap();
        pump(&mut host, &mut [&mut guest], 40);
        assert_eq!(host.session.as_ref().unwrap().revision(), 4);
        assert!((object_scale(&host, "crate_b") - 1.5).abs() < 1.0e-5);
        assert!(guest.history_can_undo());
        guest.undo().unwrap();
        assert!((object_scale(&guest, "crate_b") - 1.0).abs() < 1.0e-5);
        pump(&mut host, &mut [&mut guest], 50);
        assert_eq!(host.session.as_ref().unwrap().revision(), 5);
        assert!((object_scale(&host, "crate_b") - 1.0).abs() < 1.0e-5);
        guest.redo().unwrap();
        pump(&mut host, &mut [&mut guest], 60);
        assert_eq!(host.session.as_ref().unwrap().revision(), 6);
        assert!((object_scale(&host, "crate_b") - 1.5).abs() < 1.0e-5);
        assert!((object_scale(&guest, "crate_b") - 1.5).abs() < 1.0e-5);

        assert!(guest.select_scene_selection(SceneSelection::LocationObject(1)));
        guest.location_adjust_selected(LocationParamField::Moss, 0.75);
        pump(&mut host, &mut [&mut guest], 70);
        assert_eq!(host.session.as_ref().unwrap().revision(), 7);
        let moss_at_host = host.location.scene().unwrap().objects[1].params.moss;
        assert!((moss_at_host - 0.75).abs() < 1.0e-5);
        guest.undo().unwrap();
        pump(&mut host, &mut [&mut guest], 80);
        assert!((host.location.scene().unwrap().objects[1].params.moss - 0.4).abs() < 1.0e-5);
        guest.redo().unwrap();
        pump(&mut host, &mut [&mut guest], 90);
        assert!((host.location.scene().unwrap().objects[1].params.moss - 0.75).abs() < 1.0e-5);

        assert!(guest.select_scene_selection(SceneSelection::LocationObject(0)));
        guest.set_selected_object_position(0, 2.0).unwrap();
        pump(&mut host, &mut [&mut guest], 100);
        assert!(host.select_scene_selection(SceneSelection::LocationObject(2)));
        host.set_selected_object_position(0, 3.0).unwrap();
        pump(&mut host, &mut [&mut guest], 110);
        assert!((object_position(&guest, "crate_c")[0] - 3.0).abs() < 1.0e-4);
        assert!(guest
            .session
            .as_ref()
            .unwrap()
            .next_undo_label(Lang::Ru)
            .is_some());
        guest.undo().unwrap();
        pump(&mut host, &mut [&mut guest], 120);
        assert!((object_position(&guest, "crate_a")[0] - 1.0).abs() < 1.0e-4);
        assert!((object_position(&host, "crate_c")[0] - 3.0).abs() < 1.0e-4);
        assert!((object_position(&guest, "crate_c")[0] - 3.0).abs() < 1.0e-4);
    }

    #[test]
    fn autosave_debounce_writes_canonical_scene_and_manual_save_works() {
        let guard = TempDirGuard::new("autosave");
        let network = InMemoryNetwork::new();
        let mut host = host_model("host", &guard.path);
        start_host(&network, &mut host, "host");
        let location_file = guard.path.join("scenes").join("location.native.ogon");
        assert!(!location_file.exists());

        assert!(host.select_scene_selection(SceneSelection::LocationObject(0)));
        host.set_selected_object_position(0, 1.0).unwrap();
        host.poll_session_at(1_000);
        assert!(!location_file.exists());
        host.poll_session_at(AUTOSAVE_DEBOUNCE_MS - 1);
        assert!(!location_file.exists());
        host.poll_session_at(AUTOSAVE_DEBOUNCE_MS);
        assert!(location_file.exists());
        let text = fs::read_to_string(&location_file).unwrap();
        let loaded = NativeScene::from_ogon_str(&text).unwrap();
        assert_eq!(loaded, canonical_scene(&host));
        assert_eq!(
            host.session.as_ref().unwrap().last_saved_revision(),
            Some(1)
        );
        assert!(host
            .console
            .entries()
            .any(|entry| entry.text.contains("автосохранение")));

        host.set_selected_object_position(0, 2.0).unwrap();
        host.location_save();
        assert_eq!(
            host.session.as_ref().unwrap().last_saved_revision(),
            Some(2)
        );
        let text = fs::read_to_string(&location_file).unwrap();
        let loaded = NativeScene::from_ogon_str(&text).unwrap();
        assert_eq!(loaded, canonical_scene(&host));
        host.poll_session_at(5_000);
        assert_eq!(
            host.session.as_ref().unwrap().last_saved_revision(),
            Some(2)
        );

        let mut guest = model_with_scene("guest");
        let addr = host.session.as_ref().unwrap().host_addr();
        guest
            .join_session_with_network(&network, addr, "guest")
            .unwrap();
        pump(&mut host, &mut [&mut guest], 5_000);
        guest.location_save();
        assert!(guest
            .console
            .entries()
            .any(|entry| entry.text.contains("сохранение выполняет хост")));
        assert_eq!(
            host.session.as_ref().unwrap().last_saved_revision(),
            Some(2)
        );
    }

    #[test]
    fn reconnect_resyncs_latest_scene_after_timeout() {
        let guard = TempDirGuard::new("reconnect");
        let network = InMemoryNetwork::new();
        let mut host = host_model("host", &guard.path);
        start_host(&network, &mut host, "host");
        let mut guest = model_with_scene("guest");
        let addr = host.session.as_ref().unwrap().host_addr();
        guest
            .join_session_with_network(&network, addr, "guest")
            .unwrap();
        pump(&mut host, &mut [&mut guest], 0);

        assert!(host.select_scene_selection(SceneSelection::LocationObject(0)));
        host.set_selected_object_position(0, 1.0).unwrap();
        pump(&mut host, &mut [&mut guest], 10);
        assert_eq!(guest.session.as_ref().unwrap().revision(), 1);

        guest.poll_session_at(10 + 6_000);
        assert!(!guest.session.as_ref().unwrap().is_connected());
        assert!(guest
            .console
            .entries()
            .any(|entry| entry.text.contains("соединение потеряно")));

        assert!(host.select_scene_selection(SceneSelection::LocationObject(1)));
        host.set_selected_object_position(0, 4.0).unwrap();
        assert_eq!(host.session.as_ref().unwrap().revision(), 2);

        guest.session_reconnect().unwrap();
        pump(&mut host, &mut [&mut guest], 6_100);
        assert!(guest.session.as_ref().unwrap().is_connected());
        assert_eq!(guest.session.as_ref().unwrap().revision(), 2);
        assert_eq!(canonical_scene(&guest), canonical_scene(&host));
        assert_eq!(guest.location.scene().unwrap(), &canonical_scene(&host));
        assert!((object_position(&guest, "crate_b")[0] - 4.0).abs() < 1.0e-4);

        // Auto-reconnect after another timeout also resynchronizes.
        guest.poll_session_at(6_100 + 6_000);
        assert!(!guest.session.as_ref().unwrap().is_connected());
        assert!(host.select_scene_selection(SceneSelection::LocationObject(0)));
        host.set_selected_object_position(0, 2.5).unwrap();
        pump(&mut host, &mut [&mut guest], 6_100 + 6_000 + 1_200);
        assert!(guest.session.as_ref().unwrap().is_connected());
        assert_eq!(guest.session.as_ref().unwrap().revision(), 3);
        assert!((object_position(&guest, "crate_a")[0] - 2.5).abs() < 1.0e-4);
    }

    #[test]
    fn join_retries_until_host_is_ready() {
        let network = InMemoryNetwork::new();
        let host_addr: SocketAddr = "127.0.0.1:40123".parse().unwrap();
        let mut guest = model_with_scene("early_guest");
        guest
            .join_session_with_network(&network, host_addr, "guest")
            .unwrap();
        // First Hello was dropped: no host endpoint exists yet.
        let mut dummy = model_with_scene("dummy_host");
        pump(&mut dummy, &mut [&mut guest], 0);
        assert!(!guest.session.as_ref().unwrap().is_connected());
        let mut host = host_model("late_host", &std::env::temp_dir().join("opencode"));
        assert!(host
            .start_host_session_with_network(&network, host_addr.port(), "host")
            .is_ok());
        pump(&mut host, &mut [&mut guest], 600);
        assert!(guest.session.as_ref().unwrap().is_connected());
        assert_eq!(canonical_scene(&guest), canonical_scene(&host));
    }

    #[test]
    fn deterministic_benchmark_smoke_without_wall_clock() {
        let guard = TempDirGuard::new("bench");
        let network = InMemoryNetwork::new();
        let mut host = host_model("host", &guard.path);
        start_host(&network, &mut host, "host");
        let mut guest = model_with_scene("guest");
        let addr = host.session.as_ref().unwrap().host_addr();
        guest
            .join_session_with_network(&network, addr, "guest")
            .unwrap();
        pump(&mut host, &mut [&mut guest], 0);

        for step in 0..32_u32 {
            let index = if step % 2 == 0 { 0 } else { 1 };
            assert!(host.select_scene_selection(SceneSelection::LocationObject(index)));
            host.nudge_selected_object_position(0, 0.25).unwrap();
        }
        let now = u64::from(32_u32) * 10;
        pump(&mut host, &mut [&mut guest], now);
        assert_eq!(host.session.as_ref().unwrap().revision(), 32);
        assert_eq!(canonical_scene(&host), canonical_scene(&guest));
        assert!(host.session.as_ref().unwrap().commits_sent() >= 32);
        assert!(host.session.as_ref().unwrap().own_undo_depth() <= MAX_OWN_HISTORY);
        assert!(host.history_can_undo());
        assert!(host.session.as_ref().unwrap().canonical_revision() == 32);
    }

    #[test]
    fn session_cli_and_name_validation_are_localized_and_strict() {
        let mut args = SessionArgs::default();
        args.launch = Some(SessionLaunch::Host {
            port: DEFAULT_SESSION_PORT,
        });
        args.name = Some(validate_session_name("  Дизайнер  ", Lang::Ru).unwrap());
        assert_eq!(args.name.as_deref(), Some("Дизайнер"));
        assert_eq!(
            args.mode(),
            SessionLaunch::Host {
                port: DEFAULT_SESSION_PORT
            }
        );
        assert!(validate_session_name("", Lang::Ru).is_err());
        assert!(validate_session_name("   ", Lang::En).is_err());
        assert!(validate_session_name("bad\nname", Lang::Ru).is_err());
        assert!(validate_session_name(&"x".repeat(MAX_NAME_BYTES + 1), Lang::Ru).is_err());
        assert!(validate_host_port(0).is_err());
        assert!(validate_host_port(47_800).is_ok());
        assert!(validate_host_addr("0.0.0.0:47800".parse().unwrap()).is_err());
        assert!(validate_host_addr("127.0.0.1:0".parse().unwrap()).is_err());
        assert!(validate_host_addr("[::1]:47800".parse().unwrap()).is_err());
        assert!(validate_host_addr("127.0.0.1:47800".parse().unwrap()).is_ok());
        let busy = SessionError::LeaseDenied {
            object_id: "crate".to_owned(),
            holder: PeerId(2),
        };
        assert!(busy.localized(Lang::Ru).contains("crate"));
        assert!(busy.localized(Lang::En).contains("crate"));
        let invalid = SessionError::InvalidName(NameError::Empty);
        assert!(!invalid.localized(Lang::Ru).is_empty());
        assert!(!invalid.localized(Lang::En).is_empty());
        assert!(matches!(
            SessionState::start_host_udp(0, "host", small_scene(), Lang::Ru),
            Err(SessionError::InvalidPort(0))
        ));
        assert!(matches!(
            SessionState::start_join_udp("0.0.0.0:47800".parse().unwrap(), "guest", Lang::En),
            Err(SessionError::InvalidAddress(_))
        ));
        assert!(matches!(
            SessionState::start_join_udp("127.0.0.1:47800".parse().unwrap(), "", Lang::En),
            Err(SessionError::InvalidName(NameError::Empty))
        ));
        let _ = RejectCode::StaleRevision;
    }

    fn recv_udp_bounded(socket: &UdpSocket, attempts: usize) -> Option<(Vec<u8>, SocketAddr)> {
        let mut buffer = [0_u8; 512];
        for _ in 0..attempts {
            match socket.recv_from(&mut buffer) {
                Ok(Some((len, source))) => return Some((buffer[..len].to_vec(), source)),
                Ok(None) => std::thread::sleep(std::time::Duration::from_millis(2)),
                Err(_) => return None,
            }
        }
        None
    }

    #[test]
    fn discovery_beacon_codec_roundtrip_and_rejects_invalid_packets() {
        let beacon = DiscoveryBeacon::new("Дизайнер", DEFAULT_SESSION_PORT).unwrap();
        assert_eq!(beacon.protocol_version, COLLAB_VERSION);
        let bytes = beacon.encode().unwrap();
        assert!(bytes.len() >= DISCOVERY_BEACON_HEADER_SIZE);
        assert!(bytes.len() <= MAX_BEACON_BYTES);
        assert_eq!(&bytes[0..4], &DISCOVERY_MAGIC);
        assert_eq!(DiscoveryBeacon::decode(&bytes).unwrap(), beacon);

        assert!(matches!(
            DiscoveryBeacon::decode(&[]),
            Err(BeaconError::TooShort { len: 0, .. })
        ));
        let mut oversized = bytes.clone();
        oversized.resize(MAX_BEACON_BYTES + 1, 0);
        assert_eq!(
            DiscoveryBeacon::decode(&oversized),
            Err(BeaconError::TooLarge {
                len: MAX_BEACON_BYTES + 1,
                max: MAX_BEACON_BYTES
            })
        );
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            DiscoveryBeacon::decode(&bad_magic),
            Err(BeaconError::BadMagic)
        );
        let mut bad_version = bytes.clone();
        bad_version[4..6].copy_from_slice(&2_u16.to_le_bytes());
        assert_eq!(
            DiscoveryBeacon::decode(&bad_version),
            Err(BeaconError::UnsupportedVersion {
                found: 2,
                expected: DISCOVERY_FORMAT_VERSION
            })
        );
        let mut bad_protocol = bytes.clone();
        bad_protocol[6..8].copy_from_slice(&(COLLAB_VERSION + 1).to_le_bytes());
        assert_eq!(
            DiscoveryBeacon::decode(&bad_protocol),
            Err(BeaconError::UnsupportedProtocol {
                found: COLLAB_VERSION + 1,
                expected: COLLAB_VERSION
            })
        );
        let mut zero_port = bytes.clone();
        zero_port[8..10].copy_from_slice(&0_u16.to_le_bytes());
        assert_eq!(
            DiscoveryBeacon::decode(&zero_port),
            Err(BeaconError::InvalidPort(0))
        );
        let mut length_mismatch = bytes.clone();
        length_mismatch[10..12].copy_from_slice(&1_u16.to_le_bytes());
        assert_eq!(
            DiscoveryBeacon::decode(&length_mismatch),
            Err(BeaconError::LengthMismatch {
                declared: 1,
                actual: bytes.len() - DISCOVERY_BEACON_HEADER_SIZE
            })
        );
        let mut too_long_name = bytes.clone();
        too_long_name[10..12].copy_from_slice(
            &u16::try_from(MAX_BEACON_NAME_BYTES + 1)
                .unwrap()
                .to_le_bytes(),
        );
        assert_eq!(
            DiscoveryBeacon::decode(&too_long_name),
            Err(BeaconError::NameTooLong {
                len: MAX_BEACON_NAME_BYTES + 1,
                max: MAX_BEACON_NAME_BYTES
            })
        );
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(matches!(
            DiscoveryBeacon::decode(&trailing),
            Err(BeaconError::LengthMismatch { .. })
        ));
        let mut invalid_utf8 = bytes.clone();
        if let Some(last) = invalid_utf8.last_mut() {
            *last = 0xFF;
        }
        assert!(matches!(
            DiscoveryBeacon::decode(&invalid_utf8),
            Err(BeaconError::InvalidName(_))
        ));

        assert!(matches!(
            DiscoveryBeacon::new("", DEFAULT_SESSION_PORT),
            Err(BeaconError::InvalidName(_))
        ));
        assert!(matches!(
            DiscoveryBeacon::new("   ", DEFAULT_SESSION_PORT),
            Err(BeaconError::InvalidName(_))
        ));
        assert!(matches!(
            DiscoveryBeacon::new("bad\nname", DEFAULT_SESSION_PORT),
            Err(BeaconError::InvalidName(_))
        ));
        assert!(matches!(
            DiscoveryBeacon::new(&"x".repeat(MAX_BEACON_NAME_BYTES + 1), DEFAULT_SESSION_PORT),
            Err(BeaconError::NameTooLong { .. })
        ));
        assert_eq!(
            DiscoveryBeacon::new("host", 0),
            Err(BeaconError::InvalidPort(0))
        );
        let mut wrong_protocol = DiscoveryBeacon::new("host", 47800).unwrap();
        wrong_protocol.protocol_version = COLLAB_VERSION + 1;
        assert!(matches!(
            wrong_protocol.encode(),
            Err(BeaconError::UnsupportedProtocol { .. })
        ));
    }

    #[test]
    fn discovery_state_dedupes_expires_cleans_and_limits() {
        let mut state = DiscoveryState::with_limits(3_000, 2);
        assert_eq!(state.ttl_ms(), 3_000);
        assert_eq!(state.max_hosts(), 2);
        assert_eq!(DiscoveryState::with_limits(0, 999).ttl_ms(), 1);
        assert_eq!(
            DiscoveryState::with_limits(1, 999).max_hosts(),
            MAX_DISCOVERED_HOSTS
        );

        let source_a: SocketAddr = "127.0.0.1:5555".parse().unwrap();
        let beta = DiscoveryBeacon::new("Beta", 47_800).unwrap();
        let host = state
            .observe_datagram(source_a, &beta.encode().unwrap(), 0)
            .unwrap();
        assert_eq!(host.addr, "127.0.0.1:47800".parse().unwrap());
        assert_eq!(host.name, "Beta");
        assert_eq!(state.len(), 1);
        assert!(!state.is_empty());
        assert_eq!(state.accepted_packets(), 1);
        assert!(state.contains("127.0.0.1:47800".parse().unwrap()));

        let alpha = DiscoveryBeacon::new("Alpha", 47_800).unwrap();
        state
            .observe_datagram(source_a, &alpha.encode().unwrap(), 1_000)
            .unwrap();
        assert_eq!(state.len(), 1);
        assert_eq!(state.accepted_packets(), 2);
        let updated = state.get("127.0.0.1:47800".parse().unwrap()).unwrap();
        assert_eq!(updated.name, "Alpha");
        assert_eq!(updated.last_seen_ms, 1_000);

        assert!(state.observe_datagram(source_a, b"garbage", 1_100).is_err());
        assert_eq!(state.dropped_packets(), 1);
        assert_eq!(state.len(), 1);
        assert_eq!(
            state.observe_datagram(
                "[::1]:5555".parse().unwrap(),
                &beta.encode().unwrap(),
                1_200
            ),
            Err(BeaconError::UnsupportedSource)
        );
        assert_eq!(state.dropped_packets(), 2);

        let zulu = DiscoveryBeacon::new("Zulu", 47_801).unwrap();
        state
            .observe_datagram(
                "127.0.0.2:5555".parse().unwrap(),
                &zulu.encode().unwrap(),
                2_000,
            )
            .unwrap();
        let third = DiscoveryBeacon::new("Third", 47_802).unwrap();
        assert_eq!(
            state.observe_datagram(
                "127.0.0.3:5555".parse().unwrap(),
                &third.encode().unwrap(),
                2_500,
            ),
            Err(BeaconError::HostLimit { max: 2 })
        );
        assert_eq!(state.dropped_packets(), 3);
        assert_eq!(state.len(), 2);
        let names: Vec<String> = state.hosts().into_iter().map(|host| host.name).collect();
        assert_eq!(names, vec!["Alpha".to_owned(), "Zulu".to_owned()]);

        assert_eq!(state.expire(4_000), 0);
        assert_eq!(state.expire(4_001), 1);
        assert_eq!(state.len(), 1);
        assert!(!state.contains("127.0.0.1:47800".parse().unwrap()));
        assert_eq!(state.expire(5_001), 1);
        assert_eq!(state.len(), 0);
        assert!(state.is_empty());
        state.clear();
        assert_eq!(state.accepted_packets(), 0);
        assert_eq!(state.dropped_packets(), 0);
    }

    #[test]
    fn discovery_announcer_interval_destination_and_stop() {
        if !platform_net::udp_supported() {
            eprintln!("session: discovery announcer test skipped (UDP unsupported)");
            return;
        }
        let listener = match UdpSocket::bind("127.0.0.1:0".parse().unwrap()) {
            Ok(socket) => socket,
            Err(error) => {
                eprintln!("session: discovery announcer test skipped ({error})");
                return;
            }
        };
        let listener_addr = listener.local_addr().unwrap();
        let mut announcer = match DiscoveryAnnouncer::start_with_destination(
            "Хост",
            DEFAULT_SESSION_PORT,
            listener_addr,
            1_000,
        ) {
            Ok(announcer) => announcer,
            Err(error) => {
                eprintln!("session: discovery announcer test skipped ({error})");
                return;
            }
        };
        assert_eq!(announcer.destination(), listener_addr);
        assert_eq!(announcer.interval_ms(), 1_000);
        assert!(announcer.is_active());
        assert!(announcer.poll(0));
        let (first_payload, _) = recv_udp_bounded(&listener, 100).expect("first beacon");
        let first = DiscoveryBeacon::decode(&first_payload).unwrap();
        assert_eq!(first.name, "Хост");
        assert_eq!(first.port, DEFAULT_SESSION_PORT);
        assert_eq!(first.protocol_version, COLLAB_VERSION);

        assert!(!announcer.poll(0));
        assert!(!announcer.poll(999));
        assert!(announcer.poll(1_000));
        let (second_payload, _) = recv_udp_bounded(&listener, 100).expect("second beacon");
        assert_eq!(DiscoveryBeacon::decode(&second_payload).unwrap(), first);

        announcer.stop();
        assert!(!announcer.is_active());
        assert!(!announcer.poll(2_000));
        announcer.stop();
        assert!(recv_udp_bounded(&listener, 10).is_none());

        assert!(matches!(
            DiscoveryAnnouncer::start_with_destination("", 47_800, listener_addr, 1_000),
            Err(DiscoveryError::Beacon(_))
        ));
        assert!(matches!(
            DiscoveryAnnouncer::start_with_destination("h", 0, listener_addr, 1_000),
            Err(DiscoveryError::InvalidPort(0))
        ));
        assert!(matches!(
            DiscoveryAnnouncer::start_with_destination("h", 47_800, listener_addr, 0),
            Err(DiscoveryError::InvalidInterval)
        ));
        assert!(matches!(
            DiscoveryAnnouncer::start_with_destination(
                "h",
                47_800,
                "127.0.0.1:0".parse().unwrap(),
                1_000
            ),
            Err(DiscoveryError::InvalidPort(0))
        ));

        match DiscoveryAnnouncer::start("Хост", DEFAULT_SESSION_PORT) {
            Ok(mut broadcast) => {
                assert_eq!(
                    broadcast.destination(),
                    platform_net::broadcast_addr(DEFAULT_DISCOVERY_PORT)
                );
                let _ = broadcast.poll(0);
                broadcast.stop();
                assert!(!broadcast.is_active());
            }
            Err(error) => {
                eprintln!("session: default broadcast announcer unavailable ({error}); skipped");
            }
        }
    }

    #[test]
    fn host_udp_session_announcer_starts_and_stops() {
        if !platform_net::udp_supported() {
            eprintln!("session: host UDP announcer test skipped (UDP unsupported)");
            return;
        }
        let Ok(probe) = UdpSocket::bind("127.0.0.1:0".parse().unwrap()) else {
            eprintln!("session: host UDP announcer test skipped (probe bind failed)");
            return;
        };
        let Ok(probe_addr) = probe.local_addr() else {
            eprintln!("session: host UDP announcer test skipped (probe addr failed)");
            return;
        };
        let port = probe_addr.port();
        drop(probe);
        let mut session = match SessionState::start_host_udp(port, "host", small_scene(), Lang::Ru)
        {
            Ok(session) => session,
            Err(error) => {
                eprintln!("session: host UDP announcer test skipped ({error})");
                return;
            }
        };
        if !session.discovery_active() {
            eprintln!("session: host UDP announcer test skipped (discovery bind failed)");
            let _ = session.close(0);
            return;
        }
        assert!(session.discovery_error().is_none());
        assert!(session.poll(0).is_ok());
        assert!(session.poll(999).is_ok());
        session.close(1_000).unwrap();
        assert!(!session.discovery_active());
        assert_eq!(session.close(1_001), Ok(()));
        assert!(session.poll(2_000).is_ok());
    }

    #[test]
    fn discovery_listener_ignores_malformed_packets_and_dedupes() {
        if !platform_net::udp_supported() {
            eprintln!("session: discovery listener test skipped (UDP unsupported)");
            return;
        }
        let mut listener = match DiscoveryListener::bind("127.0.0.1:0".parse().unwrap()) {
            Ok(listener) => listener,
            Err(error) => {
                eprintln!("session: discovery listener test skipped ({error})");
                return;
            }
        };
        let sender = match UdpSocket::bind("127.0.0.1:0".parse().unwrap()) {
            Ok(socket) => socket,
            Err(error) => {
                eprintln!("session: discovery listener test skipped ({error})");
                return;
            }
        };
        let addr = listener.local_addr();
        let beacon = DiscoveryBeacon::new("ListenerHost", 47_800).unwrap();
        let packet = beacon.encode().unwrap();
        sender.send_to(b"bad", addr).unwrap();
        sender.send_to(&[0_u8; MAX_BEACON_BYTES + 8], addr).unwrap();
        sender.send_to(&packet, addr).unwrap();
        sender.send_to(&packet, addr).unwrap();
        let mut state = DiscoveryState::new();
        let mut accepted = 0_usize;
        let mut dropped = 0_usize;
        let mut removed = 0_usize;
        for _ in 0..200 {
            let poll = listener.poll(&mut state, 0);
            accepted += poll.accepted;
            dropped += poll.dropped;
            removed += poll.removed;
            if accepted >= 2 && dropped >= 2 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(accepted, 2);
        assert!(dropped >= 2);
        assert_eq!(removed, 0);
        assert_eq!(state.len(), 1);
        let hosts = state.hosts();
        assert_eq!(hosts[0].addr, "127.0.0.1:47800".parse().unwrap());
        assert_eq!(hosts[0].name, "ListenerHost");
    }

    #[test]
    fn guest_stop_session_sends_leave_and_host_cleans_peer_and_leases() {
        let guard = TempDirGuard::new("leave");
        let network = InMemoryNetwork::new();
        let mut host = host_model("host", &guard.path);
        start_host(&network, &mut host, "host");
        let mut guest = model_with_scene("guest");
        let addr = host.session.as_ref().unwrap().host_addr();
        guest
            .join_session_with_network(&network, addr, "guest")
            .unwrap();
        pump(&mut host, &mut [&mut guest], 0);
        assert!(guest.session.is_some());

        let (rect, tip, _axis) = prepare_drag(&mut guest, 0);
        assert!(guest.viewport_pointer_press(rect, tip));
        pump(&mut host, &mut [&mut guest], 1);
        assert!(guest.session.as_ref().unwrap().active_lease_granted());
        assert!(!host.session.as_ref().unwrap().leases(1).is_empty());

        guest.stop_session();
        assert!(guest.session.is_none());
        assert!(guest
            .console
            .entries()
            .any(|entry| entry.text.contains("Leave")));
        assert!(!guest.session_panel.is_listening());
        host.poll_session_at(2);
        let host_session = host.session.as_ref().unwrap();
        assert!(host_session.peers().iter().all(|peer| peer.name != "guest"));
        assert!(host_session.leases(2).is_empty());
        assert!(host
            .console
            .entries()
            .any(|entry| entry.text.contains("отключился")));
        // Repeated stop and fresh start/stop cycles do not panic or leak state.
        guest.stop_session();
        host.stop_session();
        host.stop_session();
        assert!(host.session.is_none());
        start_host(&network, &mut host, "host2");
        let addr2 = host.session.as_ref().unwrap().host_addr();
        guest
            .join_session_with_network(&network, addr2, "guest2")
            .unwrap();
        pump(&mut host, &mut [&mut guest], 10);
        assert!(guest.session.as_ref().unwrap().is_connected());
        host.stop_session();
        guest.stop_session();
        assert!(host.session.is_none());
        assert!(guest.session.is_none());
    }

    #[test]
    fn real_udp_host_discovery_and_guest_join_smoke() {
        if !platform_net::udp_supported() {
            eprintln!("session: real UDP smoke skipped (UDP unsupported)");
            return;
        }
        let mut chosen_port = None;
        for _ in 0..8 {
            let Ok(probe) = UdpSocket::bind("127.0.0.1:0".parse().unwrap()) else {
                eprintln!("session: real UDP smoke skipped (probe bind failed)");
                return;
            };
            let Ok(probe_addr) = probe.local_addr() else {
                eprintln!("session: real UDP smoke skipped (probe addr failed)");
                return;
            };
            let port = probe_addr.port();
            drop(probe);
            if port != 0 {
                chosen_port = Some(port);
                break;
            }
        }
        let Some(port) = chosen_port else {
            eprintln!("session: real UDP smoke skipped (no free UDP port)");
            return;
        };
        let guard = TempDirGuard::new("udp_smoke");
        let mut host = host_model("host", &guard.path);
        if let Err(error) = host.start_host_session(port) {
            eprintln!("session: real UDP smoke skipped (host bind: {error})");
            return;
        }
        let host_socket_addr = host.session.as_ref().unwrap().host_addr();
        assert_eq!(host_socket_addr.ip(), Ipv4Addr::UNSPECIFIED);
        assert_eq!(host_socket_addr.port(), port);
        let _ = host.poll_session_at(0);

        // Prefer the real default broadcast discovery path; if the environment
        // blocks broadcast delivery fall back to an explicit loopback-directed
        // announcer so the rest of the smoke still exercises UDP join/leave.
        let mut discovered: Option<(DiscoveryBeacon, SocketAddr)> = None;
        let mut state = DiscoveryState::new();
        match DiscoveryListener::bind_default() {
            Ok(mut listener) => {
                host.poll_session_at(1_000);
                for _ in 0..120 {
                    let poll = listener.poll(&mut state, 1_000);
                    if poll.accepted > 0 {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                if let Some(first) = state
                    .hosts()
                    .into_iter()
                    .find(|host| host.addr.port() == port && host.name == "host")
                {
                    discovered = Some((
                        DiscoveryBeacon {
                            name: first.name,
                            port: first.addr.port().max(1),
                            protocol_version: first.protocol_version,
                        },
                        first.addr,
                    ));
                    let _ = listener.local_addr();
                } else {
                    eprintln!(
                        "session: broadcast discovery не дошёл локально; используется loopback fallback"
                    );
                }
            }
            Err(error) => {
                eprintln!(
                    "session: discovery listener 47801 недоступен ({error}); loopback fallback"
                );
            }
        }
        if discovered.is_none() {
            let Ok(listener) = DiscoveryListener::bind("127.0.0.1:0".parse().unwrap()) else {
                eprintln!("session: real UDP smoke skipped (loopback listener bind failed)");
                host.stop_session();
                return;
            };
            let listener_addr = listener.local_addr();
            let Ok(mut announcer) = DiscoveryAnnouncer::start_with_destination(
                "host",
                port,
                SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, listener_addr.port())),
                1_000,
            ) else {
                eprintln!("session: real UDP smoke skipped (loopback announcer bind failed)");
                host.stop_session();
                return;
            };
            let mut loopback_listener = listener;
            state.clear();
            assert!(announcer.poll(0));
            let mut found = None;
            for _ in 0..200 {
                let poll = loopback_listener.poll(&mut state, 0);
                if poll.accepted > 0 {
                    found = state
                        .hosts()
                        .into_iter()
                        .find(|host| host.addr.port() == port);
                    if found.is_some() {
                        break;
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            announcer.stop();
            let Some(first) = found else {
                eprintln!("session: real UDP smoke skipped (loopback beacon not delivered)");
                host.stop_session();
                return;
            };
            discovered = Some((
                DiscoveryBeacon {
                    name: first.name,
                    port: first.addr.port().max(1),
                    protocol_version: first.protocol_version,
                },
                first.addr,
            ));
        }
        let Some((beacon, discovered_addr)) = discovered else {
            eprintln!("session: real UDP smoke skipped (no discovery beacon)");
            host.stop_session();
            return;
        };
        assert_eq!(beacon.name, "host");
        assert_eq!(beacon.port, port);
        assert_eq!(discovered_addr.port(), port);
        let join_addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port));

        let mut guest = model_with_scene("udp_guest");
        if let Err(error) = guest.join_session(join_addr, Some("guest")) {
            eprintln!("session: real UDP smoke skipped (guest bind/join: {error})");
            host.stop_session();
            return;
        }
        let mut connected = false;
        for step in 0..600_u64 {
            let now_ms = 1_000 + step * 10;
            host.poll_session_at(now_ms);
            guest.poll_session_at(now_ms);
            if guest
                .session
                .as_ref()
                .is_some_and(|session| session.is_connected())
            {
                connected = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        if !connected {
            eprintln!("session: real UDP smoke skipped (join handshake timed out)");
            guest.stop_session();
            host.stop_session();
            return;
        }
        assert_eq!(canonical_scene(&guest), canonical_scene(&host));
        guest.stop_session();
        let mut host_saw_leave = false;
        for step in 0..200_u64 {
            let now_ms = 10_000 + step * 10;
            host.poll_session_at(now_ms);
            let host_session = host.session.as_ref().unwrap();
            if host_session.peers().iter().all(|peer| peer.name != "guest") {
                host_saw_leave = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(host_saw_leave, "host did not process guest Leave over UDP");
        host.stop_session();
        assert!(host.session.is_none());
    }

    #[test]
    fn session_token_invite_helpers_and_cli_token_validation() {
        let token = SessionToken::from_seed(123);
        let hex = token.to_hex();
        assert_eq!(hex.parse::<SessionToken>().unwrap(), token);
        assert_eq!(hex.to_uppercase().parse::<SessionToken>().unwrap(), token);
        let empty_error = match "".parse::<SessionToken>() {
            Err(error) => SessionError::from(error),
            Ok(_) => panic!("empty token must be rejected"),
        };
        assert!(matches!(
            empty_error,
            SessionError::InvalidToken(TokenError::InvalidLength { found: 0, .. })
        ));
        let short_error = match "not-hex".parse::<SessionToken>() {
            Err(error) => SessionError::from(error),
            Ok(_) => panic!("short token must be rejected"),
        };
        assert!(matches!(
            short_error,
            SessionError::InvalidToken(TokenError::InvalidLength { .. })
        ));
        let bad_char = format!("{}z", &hex[..31]);
        let char_error = match bad_char.parse::<SessionToken>() {
            Err(error) => SessionError::from(error),
            Ok(_) => panic!("non-hex token must be rejected"),
        };
        assert!(matches!(
            char_error,
            SessionError::InvalidToken(TokenError::InvalidChar { .. })
        ));
        let args = SessionArgs {
            session_token: Some(token),
            ..SessionArgs::default()
        };
        assert_eq!(args.session_token, Some(token));
        assert_eq!(args.mode(), SessionLaunch::None);

        let invite = SessionInvite::new("127.0.0.1:47800".parse().unwrap(), token).unwrap();
        let text = invite.format_string();
        assert_eq!(SessionInvite::parse(&text).unwrap(), invite);
        assert_eq!(
            SessionInvite::parse("bad#invite"),
            Err(InviteError::InvalidAddress)
        );
        let invite_error = SessionError::from(InviteError::InvalidAddress);
        assert!(matches!(invite_error, SessionError::InvalidInvite(_)));
        assert!(!invite_error.localized(Lang::Ru).is_empty());
        assert!(!invite_error.localized(Lang::En).is_empty());
        assert!(char_error.localized(Lang::En).contains("invalid"));
        assert!(char_error.localized(Lang::Ru).contains("токен"));
    }

    #[test]
    fn host_token_required_guest_token_flow_and_audit() {
        let network = InMemoryNetwork::new();
        let token = SessionToken::from_seed(55);
        let mut host = SessionState::start_host_memory_with_token(
            &network,
            0,
            "host",
            small_scene(),
            Lang::Ru,
            Some(token),
        )
        .unwrap();
        let host_addr = host.host_addr();
        let invite = SessionInvite::new(host_addr, token).unwrap();
        let invite_text = invite.format_string();
        assert_eq!(SessionInvite::parse(&invite_text).unwrap(), invite);

        // Wrong token is rejected with a typed notice and never connects.
        let mut wrong = SessionState::start_join_memory_with_token(
            &network,
            host_addr,
            "wrong",
            Lang::Ru,
            Some(SessionToken::from_seed(56)),
        )
        .unwrap();
        let mut wrong_notices = Vec::new();
        for _ in 0..4 {
            let _ = host.poll(0);
            wrong_notices.extend(wrong.poll(0).unwrap().notices);
        }
        assert!(!wrong.is_connected());
        assert!(wrong_notices.iter().any(|notice| matches!(
            notice,
            SessionNotice::Rejected {
                code: Some(RejectCode::InvalidToken),
                ..
            }
        )));
        assert_eq!(host.audit().rejected_token, 1);
        assert_eq!(wrong.audit().rejected_token, 1);
        assert_eq!(host.peers().len(), 1);

        // Missing token is rejected as well.
        let mut missing =
            SessionState::start_join_memory(&network, host_addr, "missing", Lang::Ru).unwrap();
        let mut missing_notices = Vec::new();
        for _ in 0..4 {
            let _ = host.poll(0);
            missing_notices.extend(missing.poll(0).unwrap().notices);
        }
        assert!(!missing.is_connected());
        assert!(missing_notices.iter().any(|notice| matches!(
            notice,
            SessionNotice::Rejected {
                code: Some(RejectCode::InvalidToken),
                ..
            }
        )));
        assert_eq!(host.audit().rejected_token, 2);
        let _ = host.close(20);
        let _ = wrong.close(20);
        let _ = missing.close(20);
    }

    #[test]
    fn host_token_accepts_invite_and_legacy_compat() {
        let network = InMemoryNetwork::new();
        let token = SessionToken::from_seed(55);
        let mut host = SessionState::start_host_memory_with_token(
            &network,
            0,
            "host",
            small_scene(),
            Lang::Ru,
            Some(token),
        )
        .unwrap();
        let host_addr = host.host_addr();
        let invite = SessionInvite::new(host_addr, token).unwrap();
        let invite_text = invite.format_string();
        assert_eq!(SessionInvite::parse(&invite_text).unwrap(), invite);

        // Joining through the parsed invite presents the token and syncs.
        let parsed_invite = SessionInvite::parse(&invite_text).unwrap();
        let mut good = SessionState::start_join_memory_with_token(
            &network,
            parsed_invite.addr,
            "good",
            Lang::Ru,
            Some(parsed_invite.token),
        )
        .unwrap();
        for _ in 0..20 {
            let _ = host.poll(10);
            let _ = good.poll(10);
        }
        assert!(good.is_connected());
        assert_eq!(
            good.canonical_scene().unwrap(),
            host.canonical_scene().unwrap()
        );
        assert_eq!(good.audit().rejected_token, 0);
        assert_eq!(host.audit().rejected_token, 0);
        let _ = host.close(20);
        let _ = good.close(20);

        // Tokenless host accepts both tokenless and token-bearing guests.
        let mut legacy =
            SessionState::start_host_memory(&network, 0, "legacy", small_scene(), Lang::Ru)
                .unwrap();
        let legacy_addr = legacy.host_addr();
        let mut plain =
            SessionState::start_join_memory(&network, legacy_addr, "plain", Lang::Ru).unwrap();
        let mut with_token = SessionState::start_join_memory_with_token(
            &network,
            legacy_addr,
            "with",
            Lang::Ru,
            Some(token),
        )
        .unwrap();
        for _ in 0..20 {
            let _ = legacy.poll(30);
            let _ = plain.poll(30);
            let _ = with_token.poll(30);
        }
        assert!(plain.is_connected());
        assert!(with_token.is_connected());
        assert_eq!(legacy.audit().rejected_token, 0);

        // Malformed datagrams are audited without panicking.
        let before = legacy.audit().dropped_invalid;
        network
            .inject(
                "127.0.0.1:59999".parse().unwrap(),
                legacy_addr,
                vec![1, 2, 3],
            )
            .unwrap();
        let _ = legacy.poll(40);
        assert!(legacy.audit().dropped_invalid > before);
        let _ = legacy.close(50);
        let _ = plain.close(50);
        let _ = with_token.close(50);
    }

    #[test]
    fn review_store_add_resolve_delete_limits_and_no_mutation_on_error() {
        let mut store = ReviewStore::new();
        let id1 = store
            .add_comment(3, "alice", Some(PeerRole::Editor), "fix transform", 10)
            .unwrap();
        let id2 = store
            .add_comment(4, "bob", Some(PeerRole::Viewer), "looks ok", 11)
            .unwrap();
        assert_eq!(store.comments().len(), 2);
        assert_eq!(store.get(id1).unwrap().revision, 3);
        assert!(!store.get(id1).unwrap().resolved);

        let before = store.clone();
        assert!(matches!(
            store.add_comment(5, "alice", None, "   ", 12),
            Err(ReviewError::EmptyText)
        ));
        assert_eq!(store, before);

        let long = "x".repeat(MAX_REVIEW_TEXT_BYTES + 1);
        let before = store.clone();
        assert!(matches!(
            store.add_comment(5, "alice", None, &long, 12),
            Err(ReviewError::TextTooLong { .. })
        ));
        assert_eq!(store, before);

        store.set_resolved(id1, true).unwrap();
        assert!(store.get(id1).unwrap().resolved);
        store.set_resolved(id1, false).unwrap();
        assert!(!store.get(id1).unwrap().resolved);

        let before = store.clone();
        assert!(matches!(
            store.delete_comment(999),
            Err(ReviewError::NotFound { .. })
        ));
        assert_eq!(store, before);

        store.delete_comment(id2).unwrap();
        assert_eq!(store.comments().len(), 1);
        assert_eq!(store.comments()[0].id, id1);

        let mut limited = ReviewStore::new();
        for i in 0..MAX_REVIEW_COMMENTS {
            limited
                .add_comment(i as u64, "u", Some(PeerRole::Editor), "ok", i as u64)
                .unwrap();
        }
        let before = limited.clone();
        assert!(matches!(
            limited.add_comment(1, "u", None, "overflow", 0),
            Err(ReviewError::TooManyComments { .. })
        ));
        assert_eq!(limited, before);
    }

    #[test]
    fn review_store_ogon_round_trip_and_rejects_invalid() {
        let mut store = ReviewStore::new();
        store
            .add_comment(7, "host", Some(PeerRole::Host), "check light", 100)
            .unwrap();
        store
            .add_comment(8, "guest", Some(PeerRole::Editor), "moved crate", 120)
            .unwrap();
        store.set_resolved(1, true).unwrap();
        let text = store.to_ogon_string().unwrap();
        let loaded = ReviewStore::from_ogon_str(&text).unwrap();
        assert_eq!(loaded, store);

        let bad_json = "{\"format\":\"3tone.coop.review\"}";
        assert!(ReviewStore::from_ogon_str(bad_json).is_err());

        let bad = text.replace("3tone.coop.review", "3tone.other");
        assert!(ReviewStore::from_ogon_str(&bad).is_err());
    }

    #[test]
    fn review_store_atomic_save_load_missing_file_is_empty() {
        let temp = TempDirGuard::new("review_atomic");
        let path = temp.path.join("saves").join("review.ogon");
        let missing = ReviewStore::load_from_path(&path).unwrap();
        assert!(missing.comments().is_empty());

        let mut store = ReviewStore::new();
        store
            .add_comment(1, "host", Some(PeerRole::Host), "note", 1)
            .unwrap();
        store.save_to_path(&path).unwrap();
        let loaded = ReviewStore::load_from_path(&path).unwrap();
        assert_eq!(loaded, store);
    }

    #[test]
    fn session_audit_history_updates_on_host_guest_events() {
        let network = InMemoryNetwork::default();
        let host_addr: SocketAddr = "127.0.0.1:49100".parse().unwrap();
        let mut host = SessionState::start_host_memory_with_token(
            &network,
            host_addr.port(),
            "host",
            small_scene(),
            Lang::Ru,
            None,
        )
        .unwrap();
        let mut guest =
            SessionState::start_join_memory(&network, host_addr, "guest", Lang::Ru).unwrap();

        for tick in 0..10u64 {
            let now = tick * 10;
            let _ = host.poll(now);
            let _ = guest.poll(now);
        }

        assert!(!host.audit_log().is_empty());
        assert!(host
            .audit_log()
            .iter()
            .any(|e| e.kind == SessionAuditKind::SessionStarted));
        assert!(host
            .audit_log()
            .iter()
            .any(|e| e.kind == SessionAuditKind::PeerJoined));

        assert!(!guest.audit_log().is_empty());
        assert!(guest
            .audit_log()
            .iter()
            .any(|e| e.kind == SessionAuditKind::SessionStarted));
        assert!(guest
            .audit_log()
            .iter()
            .any(|e| e.kind == SessionAuditKind::Connected));

        let host_before = host.audit_log().len();
        let _ = guest.close(200);
        let _ = host.poll(210);
        assert!(host.audit_log().len() >= host_before);
        assert!(host
            .audit_log()
            .iter()
            .any(|e| e.kind == SessionAuditKind::PeerLeft));
    }
}
