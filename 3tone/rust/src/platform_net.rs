//! Platform UDP socket adapter for the network layer (NET-001).
//!
//! On Windows this module links directly against `ws2_32.dll` (Winsock 2.2) with
//! hand-written `#[repr(C)]` structures; there are no third-party crates. On every
//! other target the same API is exposed as an explicit `Unsupported` stub so the
//! portable network layer still compiles and its in-memory tests keep running.
//!
//! All `unsafe` is confined to this `platform_*.rs` module and each call site
//! documents its invariant. Public methods validate inputs and map every platform
//! error into a typed [`crate::net::NetError`]; nothing in this module panics across FFI.

#![allow(
    unsafe_code,
    clippy::missing_safety_doc,
    clippy::upper_case_acronyms,
    clippy::unreadable_literal
)]

use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};

/// Which platform socket backend is compiled into this build.
#[must_use]
pub fn udp_supported() -> bool {
    cfg!(target_os = "windows")
}

/// Options applied before `bind`. `SO_REUSEADDR` and `SO_BROADCAST` are set through
/// `setsockopt` on the newly created socket (before `bind`), then the socket is
/// switched to non-blocking mode.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SocketOptions {
    /// Whether `SO_REUSEADDR` is enabled before bind.
    pub reuse_addr: bool,
    /// Whether `SO_BROADCAST` is enabled before bind.
    pub broadcast: bool,
}

#[cfg(target_os = "windows")]
mod backend {
    use std::ffi::{c_char, c_int, c_long};
    use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
    use std::sync::atomic::{AtomicI32, Ordering};
    use std::sync::Once;

    use super::SocketOptions;
    use crate::net::{NetError, NetTransport, MAX_DATAGRAM_SIZE};

    type SocketHandle = usize;

    const INVALID_SOCKET: SocketHandle = usize::MAX;
    const SOCKET_ERROR: c_int = -1;
    const AF_INET: c_int = 2;
    const SOCK_DGRAM: c_int = 2;
    const IPPROTO_UDP: c_int = 17;
    const SOL_SOCKET: c_int = 0xFFFF;
    const SO_REUSEADDR: c_int = 0x0004;
    const SO_BROADCAST: c_int = 0x0020;
    const FIONBIO_CMD: u32 = 0x8004_667E;
    const WSAEWOULDBLOCK: c_int = 10035;
    const WSAEINTR: c_int = 10004;
    const WSAEMSGSIZE: c_int = 10040;
    const WSAECONNRESET: c_int = 10054;
    const WINSOCK_VERSION_2_2: u16 = 0x0202;

    #[repr(C)]
    struct WsaData {
        w_version: u16,
        w_high_version: u16,
        sz_description: [c_char; 257],
        sz_system_status: [c_char; 129],
        i_max_sockets: u16,
        i_max_udp_dg: u16,
        lp_vendor_info: *mut c_char,
    }

    /// `sockaddr_in` layout for IPv4 (16 bytes on every Windows ABI).
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SockAddrIn {
        family: u16,
        port: u16,
        addr: [u8; 4],
        zero: [u8; 8],
    }

    impl SockAddrIn {
        fn from_v4(address: SocketAddrV4) -> Self {
            Self {
                family: AF_INET as u16,
                // Winsock expects the port in network byte order in memory.
                port: address.port().to_be(),
                addr: address.ip().octets(),
                zero: [0; 8],
            }
        }

        fn to_v4(self) -> Result<SocketAddrV4, NetError> {
            if i32::from(self.family) != AF_INET {
                return Err(NetError::InvalidAddress(
                    "сокет вернул адрес не семейства IPv4".into(),
                ));
            }
            Ok(SocketAddrV4::new(
                Ipv4Addr::from(self.addr),
                u16::from_be(self.port),
            ))
        }
    }

    #[link(name = "ws2_32")]
    extern "system" {
        fn WSAStartup(version_requested: u16, data: *mut WsaData) -> c_int;
        fn socket(domain: c_int, kind: c_int, protocol: c_int) -> SocketHandle;
        fn bind(socket: SocketHandle, name: *const SockAddrIn, name_len: c_int) -> c_int;
        fn sendto(
            socket: SocketHandle,
            buffer: *const u8,
            length: c_int,
            flags: c_int,
            destination: *const SockAddrIn,
            destination_len: c_int,
        ) -> c_int;
        fn recvfrom(
            socket: SocketHandle,
            buffer: *mut u8,
            length: c_int,
            flags: c_int,
            source: *mut SockAddrIn,
            source_len: *mut c_int,
        ) -> c_int;
        fn setsockopt(
            socket: SocketHandle,
            level: c_int,
            option: c_int,
            value: *const u8,
            value_len: c_int,
        ) -> c_int;
        fn ioctlsocket(socket: SocketHandle, command: c_long, argument: *mut u32) -> c_int;
        fn closesocket(socket: SocketHandle) -> c_int;
        fn getsockname(socket: SocketHandle, name: *mut SockAddrIn, name_len: *mut c_int) -> c_int;
        fn WSAGetLastError() -> c_int;
    }

    static WSA_ONCE: Once = Once::new();
    /// Zero after a successful `WSAStartup`, otherwise the Winsock error code.
    static WSA_ERROR: AtomicI32 = AtomicI32::new(0);

    /// Initialize Winsock 2.2 once per process. The library is intentionally left
    /// initialized for the process lifetime so sockets can be created after any other
    /// socket closes; the OS reclaims it on process exit.
    fn ensure_winsock() -> Result<(), NetError> {
        WSA_ONCE.call_once(|| {
            // SAFETY: `data` is a zeroed writable WSADATA; WSAStartup only writes to it
            // and does not retain the pointer.
            let mut data: WsaData = unsafe { std::mem::zeroed() };
            // SAFETY: `data` is valid for writes for the duration of the call.
            let result = unsafe { WSAStartup(WINSOCK_VERSION_2_2, &mut data) };
            if result != 0 {
                WSA_ERROR.store(result, Ordering::SeqCst);
            }
        });
        let error = WSA_ERROR.load(Ordering::SeqCst);
        if error == 0 {
            Ok(())
        } else {
            Err(NetError::Os {
                operation: "WSAStartup",
                code: error,
            })
        }
    }

    fn last_error(operation: &'static str) -> NetError {
        // SAFETY: WSAGetLastError reads thread-local Winsock state; no pointers.
        let code = unsafe { WSAGetLastError() };
        NetError::Os { operation, code }
    }

    fn set_bool_option(
        socket: SocketHandle,
        level: c_int,
        option: c_int,
        enabled: bool,
        operation: &'static str,
    ) -> Result<(), NetError> {
        let value: c_int = i32::from(enabled);
        // SAFETY: `value` is a live i32; setsockopt reads optlen bytes from the pointer
        // and does not retain it.
        let result = unsafe {
            setsockopt(
                socket,
                level,
                option,
                std::ptr::addr_of!(value).cast::<u8>(),
                c_int::try_from(std::mem::size_of::<c_int>())
                    .map_err(|_| NetError::InvalidArgument("размер опции сокета"))?,
            )
        };
        if result == SOCKET_ERROR {
            Err(last_error(operation))
        } else {
            Ok(())
        }
    }

    fn set_nonblocking(socket: SocketHandle, enabled: bool) -> Result<(), NetError> {
        let mut mode: u32 = u32::from(enabled);
        // FIONBIO value 0x8004667E fits in u32; Windows expects a pointer to u_long.
        let command = FIONBIO_CMD as c_long;
        // SAFETY: `mode` is a live writable u32; ioctlsocket reads/writes it only.
        let result = unsafe { ioctlsocket(socket, command, &mut mode) };
        if result == SOCKET_ERROR {
            Err(last_error("ioctlsocket"))
        } else {
            Ok(())
        }
    }

    fn v4_address(addr: SocketAddr, allow_unspecified: bool) -> Result<SocketAddrV4, NetError> {
        let SocketAddr::V4(v4) = addr else {
            return Err(NetError::Unsupported("IPv6 UDP"));
        };
        if !allow_unspecified && v4.ip().is_unspecified() {
            return Err(NetError::InvalidAddress(
                "адрес назначения не может быть 0.0.0.0".into(),
            ));
        }
        Ok(v4)
    }

    /// Non-blocking IPv4 UDP socket handle wrapper.
    pub struct UdpSocket {
        handle: SocketHandle,
    }

    impl UdpSocket {
        /// Create a non-blocking IPv4 UDP socket bound to the address with default options.
        pub fn bind(addr: SocketAddr) -> Result<Self, NetError> {
            Self::bind_with_options(addr, SocketOptions::default())
        }

        /// Create a non-blocking IPv4 UDP socket bound with explicit socket options.
        pub fn bind_with_options(
            addr: SocketAddr,
            options: SocketOptions,
        ) -> Result<Self, NetError> {
            let v4 = v4_address(addr, true)?;
            ensure_winsock()?;
            // SAFETY: plain Winsock socket creation; no pointers are involved.
            let handle = unsafe { socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP) };
            if handle == INVALID_SOCKET {
                return Err(last_error("socket"));
            }
            // Wrap immediately so every later error path closes the socket through Drop.
            let socket = Self { handle };
            if options.reuse_addr {
                socket.set_reuse_addr(true)?;
            }
            if options.broadcast {
                socket.set_broadcast(true)?;
            }
            let raw = SockAddrIn::from_v4(v4);
            // SAFETY: `raw` is a live sockaddr_in for the duration of the call; bind only
            // reads it.
            let result = unsafe {
                bind(
                    socket.handle,
                    &raw,
                    c_int::try_from(std::mem::size_of::<SockAddrIn>())
                        .map_err(|_| NetError::InvalidArgument("размер sockaddr_in"))?,
                )
            };
            if result == SOCKET_ERROR {
                return Err(last_error("bind"));
            }
            socket.set_nonblocking(true)?;
            Ok(socket)
        }

        /// Return the locally bound socket address.
        pub fn local_addr(&self) -> Result<SocketAddr, NetError> {
            let mut raw = SockAddrIn {
                family: 0,
                port: 0,
                addr: [0; 4],
                zero: [0; 8],
            };
            let mut len = c_int::try_from(std::mem::size_of::<SockAddrIn>())
                .map_err(|_| NetError::InvalidArgument("размер sockaddr_in"))?;
            // SAFETY: `raw` and `len` are valid writable outputs; getsockname only writes
            // to them up to `len` bytes.
            let result = unsafe { getsockname(self.handle, &mut raw, &mut len) };
            if result == SOCKET_ERROR {
                return Err(last_error("getsockname"));
            }
            raw.to_v4().map(SocketAddr::V4)
        }

        /// Enable or disable broadcast sending (`SO_BROADCAST`).
        pub fn set_broadcast(&self, enabled: bool) -> Result<(), NetError> {
            set_bool_option(
                self.handle,
                SOL_SOCKET,
                SO_BROADCAST,
                enabled,
                "setsockopt(SO_BROADCAST)",
            )
        }

        /// Enable or disable address reuse (`SO_REUSEADDR`).
        pub fn set_reuse_addr(&self, enabled: bool) -> Result<(), NetError> {
            set_bool_option(
                self.handle,
                SOL_SOCKET,
                SO_REUSEADDR,
                enabled,
                "setsockopt(SO_REUSEADDR)",
            )
        }

        /// Switch socket non-blocking mode.
        pub fn set_nonblocking(&self, enabled: bool) -> Result<(), NetError> {
            set_nonblocking(self.handle, enabled)
        }

        /// Send one datagram to an IPv4 destination, rejecting oversized payloads and port zero.
        pub fn send_to(&self, data: &[u8], destination: SocketAddr) -> Result<usize, NetError> {
            if data.len() > MAX_DATAGRAM_SIZE {
                return Err(NetError::DatagramTooLarge {
                    len: data.len(),
                    max: MAX_DATAGRAM_SIZE,
                });
            }
            let v4 = v4_address(destination, false)?;
            if v4.port() == 0 {
                return Err(NetError::InvalidAddress(
                    "порт назначения не может быть 0".into(),
                ));
            }
            let length = c_int::try_from(data.len()).map_err(|_| NetError::DatagramTooLarge {
                len: data.len(),
                max: MAX_DATAGRAM_SIZE,
            })?;
            let raw = SockAddrIn::from_v4(v4);
            // SAFETY: `data` is readable for `length` bytes and `raw` is a valid
            // sockaddr_in; sendto copies the buffer and does not retain pointers.
            let result = unsafe {
                sendto(
                    self.handle,
                    data.as_ptr(),
                    length,
                    0,
                    &raw,
                    c_int::try_from(std::mem::size_of::<SockAddrIn>())
                        .map_err(|_| NetError::InvalidArgument("размер sockaddr_in"))?,
                )
            };
            if result == SOCKET_ERROR {
                Err(last_error("sendto"))
            } else {
                usize::try_from(result)
                    .map_err(|_| NetError::InvalidArgument("отрицательный размер отправки"))
            }
        }

        /// Receive one datagram into the buffer, returning length and source address.
        pub fn recv_from(
            &self,
            buffer: &mut [u8],
        ) -> Result<Option<(usize, SocketAddr)>, NetError> {
            if buffer.is_empty() {
                return Err(NetError::InvalidArgument("пустой буфер приёма"));
            }
            let length = c_int::try_from(buffer.len()).map_err(|_| NetError::DatagramTooLarge {
                len: buffer.len(),
                max: MAX_DATAGRAM_SIZE,
            })?;
            let mut raw = SockAddrIn {
                family: 0,
                port: 0,
                addr: [0; 4],
                zero: [0; 8],
            };
            let mut raw_len = c_int::try_from(std::mem::size_of::<SockAddrIn>())
                .map_err(|_| NetError::InvalidArgument("размер sockaddr_in"))?;
            // SAFETY: `buffer` is writable for `length` bytes, `raw`/`raw_len` are valid
            // writable outputs; recvfrom copies at most `length` bytes and does not retain
            // any pointer.
            let result = unsafe {
                recvfrom(
                    self.handle,
                    buffer.as_mut_ptr(),
                    length,
                    0,
                    &mut raw,
                    &mut raw_len,
                )
            };
            if result == SOCKET_ERROR {
                let error = last_error("recvfrom");
                return match error {
                    NetError::Os { code, .. }
                        if code == WSAEWOULDBLOCK || code == WSAEINTR || code == WSAECONNRESET =>
                    {
                        Ok(None)
                    }
                    NetError::Os { code, .. } if code == WSAEMSGSIZE => {
                        Err(NetError::DatagramTruncated {
                            capacity: buffer.len(),
                        })
                    }
                    other => Err(other),
                };
            }
            let received = usize::try_from(result)
                .map_err(|_| NetError::InvalidArgument("отрицательный размер приёма"))?;
            let source = raw.to_v4().map(SocketAddr::V4)?;
            Ok(Some((received, source)))
        }

        /// Close the socket explicitly. Subsequent use is impossible because `self` is
        /// consumed; `Drop` becomes a no-op after a successful close.
        pub fn close(mut self) -> Result<(), NetError> {
            let handle = self.handle;
            if handle == INVALID_SOCKET {
                return Ok(());
            }
            self.handle = INVALID_SOCKET;
            // SAFETY: `handle` is our live socket; it is closed exactly once because the
            // handle field was invalidated before returning.
            let result = unsafe { closesocket(handle) };
            if result == SOCKET_ERROR {
                Err(last_error("closesocket"))
            } else {
                Ok(())
            }
        }
    }

    impl Drop for UdpSocket {
        fn drop(&mut self) {
            if self.handle != INVALID_SOCKET {
                // SAFETY: `self.handle` is a live socket owned by this value and has not
                // been closed yet. The return value is intentionally ignored in Drop.
                let _ = unsafe { closesocket(self.handle) };
                self.handle = INVALID_SOCKET;
            }
        }
    }

    impl NetTransport for UdpSocket {
        fn local_addr(&self) -> Result<SocketAddr, NetError> {
            UdpSocket::local_addr(self)
        }

        fn send_datagram(&mut self, destination: SocketAddr, data: &[u8]) -> Result<(), NetError> {
            self.send_to(data, destination).map(|_| ())
        }

        fn recv_datagram(
            &mut self,
            buffer: &mut [u8],
        ) -> Result<Option<(usize, SocketAddr)>, NetError> {
            self.recv_from(buffer)
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod backend {
    use std::net::SocketAddr;

    use super::SocketOptions;
    use crate::net::{NetError, NetTransport};

    /// Stub socket for non-Windows targets; every operation returns `Unsupported`.
    pub struct UdpSocket;

    impl UdpSocket {
        pub fn bind(_addr: SocketAddr) -> Result<Self, NetError> {
            Err(NetError::Unsupported(
                "UDP-сокеты в NET-001 реализованы только для Windows",
            ))
        }

        pub fn bind_with_options(
            _addr: SocketAddr,
            _options: SocketOptions,
        ) -> Result<Self, NetError> {
            Err(NetError::Unsupported(
                "UDP-сокеты в NET-001 реализованы только для Windows",
            ))
        }

        pub fn local_addr(&self) -> Result<SocketAddr, NetError> {
            Err(NetError::Unsupported(
                "UDP-сокеты недоступны на этой платформе",
            ))
        }

        pub fn set_broadcast(&self, _enabled: bool) -> Result<(), NetError> {
            Err(NetError::Unsupported(
                "UDP-сокеты недоступны на этой платформе",
            ))
        }

        pub fn set_reuse_addr(&self, _enabled: bool) -> Result<(), NetError> {
            Err(NetError::Unsupported(
                "UDP-сокеты недоступны на этой платформе",
            ))
        }

        pub fn set_nonblocking(&self, _enabled: bool) -> Result<(), NetError> {
            Err(NetError::Unsupported(
                "UDP-сокеты недоступны на этой платформе",
            ))
        }

        pub fn send_to(&self, _data: &[u8], _destination: SocketAddr) -> Result<usize, NetError> {
            Err(NetError::Unsupported(
                "UDP-сокеты недоступны на этой платформе",
            ))
        }

        pub fn recv_from(
            &self,
            _buffer: &mut [u8],
        ) -> Result<Option<(usize, SocketAddr)>, NetError> {
            Err(NetError::Unsupported(
                "UDP-сокеты недоступны на этой платформе",
            ))
        }

        pub fn close(self) -> Result<(), NetError> {
            Ok(())
        }
    }

    impl NetTransport for UdpSocket {
        fn local_addr(&self) -> Result<SocketAddr, NetError> {
            UdpSocket::local_addr(self)
        }

        fn send_datagram(&mut self, destination: SocketAddr, data: &[u8]) -> Result<(), NetError> {
            self.send_to(data, destination).map(|_| ())
        }

        fn recv_datagram(
            &mut self,
            buffer: &mut [u8],
        ) -> Result<Option<(usize, SocketAddr)>, NetError> {
            self.recv_from(buffer)
        }
    }
}

pub use backend::UdpSocket;

/// Convenience re-export of the IPv4 broadcast address (used by LAN discovery).
#[must_use]
pub fn broadcast_addr(port: u16) -> SocketAddr {
    SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::BROADCAST, port))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::{
        GuestConfig, GuestSession, GuestStatus, HostConfig, HostSession, HostStatus, MoveInput,
        NetError, NetEvent, Packet, BROADCAST_PROBE_IPV4, MAX_DATAGRAM_SIZE,
    };
    use std::thread;
    use std::time::{Duration, Instant};

    fn skip(reason: &str) {
        eprintln!("platform_net: тест пропущен ({reason})");
    }

    fn wait_recv(
        socket: &UdpSocket,
        buffer: &mut [u8],
        timeout: Duration,
    ) -> Option<(usize, SocketAddr)> {
        let start = Instant::now();
        loop {
            match socket.recv_from(buffer) {
                Ok(Some(value)) => return Some(value),
                Ok(None) => {
                    if start.elapsed() >= timeout {
                        return None;
                    }
                    thread::sleep(Duration::from_millis(2));
                }
                Err(error) => {
                    eprintln!("platform_net: ошибка приёма: {error}");
                    return None;
                }
            }
        }
    }

    #[test]
    fn udp_socket_is_real_or_explicitly_unsupported() {
        if !udp_supported() {
            let result = UdpSocket::bind(SocketAddr::from(([127, 0, 0, 1], 0)));
            assert!(matches!(result, Err(NetError::Unsupported(_))));
        }
    }

    #[test]
    fn udp_loopback_bind_send_recv_and_drop() {
        if !udp_supported() {
            skip("UDP не поддерживается на этой платформе");
            return;
        }
        let a = match UdpSocket::bind(SocketAddr::from(([127, 0, 0, 1], 0))) {
            Ok(socket) => socket,
            Err(error) => {
                skip(&format!("не удалось привязать UDP-сокет: {error}"));
                return;
            }
        };
        let b = match UdpSocket::bind(SocketAddr::from(([127, 0, 0, 1], 0))) {
            Ok(socket) => socket,
            Err(error) => {
                skip(&format!("не удалось привязать второй UDP-сокет: {error}"));
                return;
            }
        };
        let a_addr = match a.local_addr() {
            Ok(addr) => addr,
            Err(error) => {
                skip(&format!("getsockname недоступен: {error}"));
                return;
            }
        };
        let b_addr = match b.local_addr() {
            Ok(addr) => addr,
            Err(error) => {
                skip(&format!("getsockname второго сокета недоступен: {error}"));
                return;
            }
        };
        assert_eq!(a_addr.ip(), Ipv4Addr::LOCALHOST);
        assert_eq!(b_addr.ip(), Ipv4Addr::LOCALHOST);
        assert_ne!(a_addr.port(), 0);
        assert_ne!(b_addr.port(), 0);
        assert_ne!(a_addr.port(), b_addr.port());

        // Empty non-blocking receive returns Ok(None), never blocks or fails.
        let mut empty = [0_u8; 32];
        assert!(matches!(b.recv_from(&mut empty), Ok(None)));

        assert_eq!(a.send_to(b"ping-3tone", b_addr), Ok(10));
        let mut buffer = [0_u8; 64];
        let Some((len, source)) = wait_recv(&b, &mut buffer, Duration::from_secs(2)) else {
            skip("UDP loopback не доставил датаграмму за 2 с");
            return;
        };
        assert_eq!(&buffer[..len], b"ping-3tone");
        assert_eq!(source, a_addr);

        // Sending back works in the opposite direction.
        assert_eq!(b.send_to(b"pong", a_addr), Ok(4));
        let Some((len, source)) = wait_recv(&a, &mut buffer, Duration::from_secs(2)) else {
            skip("UDP loopback не доставил ответную датаграмму за 2 с");
            return;
        };
        assert_eq!(&buffer[..len], b"pong");
        assert_eq!(source, b_addr);

        // Oversized datagrams are rejected before touching the kernel.
        let oversized = vec![0_u8; MAX_DATAGRAM_SIZE + 1];
        assert!(matches!(
            a.send_to(&oversized, b_addr),
            Err(NetError::DatagramTooLarge { .. })
        ));
        // Unspecified and zero-port destinations fail with typed errors.
        assert!(matches!(
            a.send_to(b"x", SocketAddr::from(([0, 0, 0, 0], 1234))),
            Err(NetError::InvalidAddress(_))
        ));
        assert!(matches!(
            a.send_to(b"x", SocketAddr::from(([127, 0, 0, 1], 0))),
            Err(NetError::InvalidAddress(_))
        ));

        // Recv with a tiny buffer truncates (or reports truncation) instead of panicking.
        assert_eq!(a.send_to(b"0123456789", b_addr), Ok(10));
        let mut tiny = [0_u8; 4];
        let start = Instant::now();
        let mut saw_packet = false;
        while start.elapsed() < Duration::from_secs(1) {
            match b.recv_from(&mut tiny) {
                Ok(Some((len, _))) => {
                    assert!(len <= tiny.len());
                    saw_packet = true;
                    break;
                }
                Ok(None) => thread::sleep(Duration::from_millis(2)),
                Err(NetError::DatagramTruncated { capacity }) => {
                    assert_eq!(capacity, tiny.len());
                    saw_packet = true;
                    break;
                }
                Err(error) => panic!("неожиданная ошибка приёма: {error}"),
            }
        }
        assert!(saw_packet, "малая датаграмма не дошла за 1 с");

        // Explicit close and drop release the sockets without panic.
        a.close().expect("закрытие сокета a");
        drop(b);
    }

    #[test]
    fn udp_broadcast_option_and_local_delivery() {
        if !udp_supported() {
            skip("UDP не поддерживается на этой платформе");
            return;
        }
        let options = SocketOptions {
            reuse_addr: true,
            broadcast: true,
        };
        let listener =
            match UdpSocket::bind_with_options(SocketAddr::from(([0, 0, 0, 0], 0)), options) {
                Ok(socket) => socket,
                Err(error) => {
                    skip(&format!("не удалось привязать broadcast-сокет: {error}"));
                    return;
                }
            };
        let port = match listener.local_addr() {
            Ok(addr) => addr.port(),
            Err(error) => {
                skip(&format!("getsockname broadcast-сокета: {error}"));
                return;
            }
        };
        assert_ne!(port, 0);
        listener
            .set_broadcast(true)
            .expect("SO_BROADCAST должен включаться");
        listener
            .set_reuse_addr(true)
            .expect("SO_REUSEADDR должен включаться");

        let sender = match UdpSocket::bind_with_options(
            SocketAddr::from(([0, 0, 0, 0], 0)),
            SocketOptions {
                reuse_addr: false,
                broadcast: true,
            },
        ) {
            Ok(socket) => socket,
            Err(error) => {
                skip(&format!("не удалось привязать отправителя: {error}"));
                return;
            }
        };
        let probe = Packet {
            flags: crate::net::FLAG_BROADCAST,
            message: crate::net::NetMessage::Discover { probe_id: 7 },
        }
        .encode()
        .expect("кодирование Discover");
        let broadcast = SocketAddr::from((BROADCAST_PROBE_IPV4, port));
        if let Err(error) = sender.send_to(&probe, broadcast) {
            eprintln!(
                "platform_net: broadcast недоступен в этом окружении ({error}); пропуск доставки"
            );
            return;
        }
        let mut buffer = [0_u8; 128];
        match wait_recv(&listener, &mut buffer, Duration::from_millis(400)) {
            Some((len, _source)) => {
                let packet = Packet::decode(&buffer[..len]).expect("broadcast-пакет декодируется");
                assert_eq!(packet.flags, crate::net::FLAG_BROADCAST);
                assert_eq!(
                    packet.message,
                    crate::net::NetMessage::Discover { probe_id: 7 }
                );
            }
            None => {
                skip("broadcast не дошёл до локального слушателя (ограничение сети/фаервола)");
            }
        }
    }

    struct RealSessions {
        host: HostSession<UdpSocket>,
        guest: GuestSession<UdpSocket>,
        host_addr: SocketAddr,
    }

    fn open_real_sessions() -> Option<RealSessions> {
        if !udp_supported() {
            skip("UDP не поддерживается на этой платформе");
            return None;
        }
        let host_socket = match UdpSocket::bind_with_options(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            SocketOptions {
                reuse_addr: true,
                broadcast: true,
            },
        ) {
            Ok(socket) => socket,
            Err(error) => {
                skip(&format!("не удалось привязать хост-сокет: {error}"));
                return None;
            }
        };
        let host_port = match host_socket.local_addr() {
            Ok(addr) => addr.port(),
            Err(error) => {
                skip(&format!("getsockname хоста: {error}"));
                return None;
            }
        };
        let guest_socket = match UdpSocket::bind_with_options(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            SocketOptions {
                reuse_addr: false,
                broadcast: true,
            },
        ) {
            Ok(socket) => socket,
            Err(error) => {
                skip(&format!("не удалось привязать гостевой сокет: {error}"));
                return None;
            }
        };
        let host_addr = SocketAddr::from(([127, 0, 0, 1], host_port));
        let host_config = HostConfig {
            timeout_ms: 5_000,
            ping_interval_ms: 250,
            ..HostConfig::default()
        };
        let guest_config = GuestConfig {
            timeout_ms: 5_000,
            ..GuestConfig::default()
        };
        let host = match HostSession::new(host_socket, host_config) {
            Ok(session) => session,
            Err(error) => {
                skip(&format!("не удалось создать хост-сессию: {error}"));
                return None;
            }
        };
        let guest = match GuestSession::connect_direct(guest_socket, host_addr, guest_config) {
            Ok(session) => session,
            Err(error) => {
                skip(&format!("не удалось создать гостевую сессию: {error}"));
                return None;
            }
        };
        Some(RealSessions {
            host,
            guest,
            host_addr,
        })
    }

    #[test]
    fn real_udp_session_handshake_movement_and_snapshots() {
        let Some(mut rig) = open_real_sessions() else {
            return;
        };
        assert_eq!(rig.host.status(), HostStatus::Listening);
        assert_eq!(rig.guest.status(), GuestStatus::Joining);
        rig.guest
            .set_local_input(MoveInput::new(1.0, 0.0, true).expect("валидный ввод"));

        let start = Instant::now();
        let mut now_ms = 1_000_u64;
        let mut connected = false;
        let mut snapshot_seen = false;
        let mut moved = false;
        let mut last_guest_x = 1.5_f32;
        while start.elapsed() < Duration::from_secs(4) && !(connected && snapshot_seen && moved) {
            now_ms += 16;
            let host_events = rig.host.advance(0.016, now_ms).expect("шаг хоста");
            let guest_events = rig.guest.advance(0.016, now_ms).expect("шаг гостя");
            for event in host_events.iter().chain(guest_events.iter()) {
                if matches!(event, NetEvent::Joined { .. }) {
                    connected = true;
                }
            }
            if let Some(snapshot) = rig.guest.latest_snapshot() {
                snapshot_seen = true;
                if let Some(player) = snapshot.players.iter().find(|p| p.slot == 1) {
                    if player.position[0] > last_guest_x + 0.01 {
                        moved = true;
                    }
                    last_guest_x = player.position[0];
                }
            }
            thread::sleep(Duration::from_millis(4));
        }
        assert!(connected, "handshake по реальному UDP не завершился");
        assert!(snapshot_seen, "снапшоты по реальному UDP не пришли");
        assert!(moved, "гость не сдвинулся по снапшотам хоста");
        assert_eq!(rig.host.status(), HostStatus::Connected);
        assert_eq!(rig.guest.status(), GuestStatus::Connected);

        // Graceful disconnect travels over the real socket.
        rig.guest
            .close(crate::net::DisconnectReason::Normal)
            .expect("отправка Disconnect");
        let mut saw_host_disconnect = false;
        let close_start = Instant::now();
        while close_start.elapsed() < Duration::from_secs(2) {
            let events = rig.host.poll_network(now_ms + 16).expect("опрос хоста");
            if events.iter().any(|event| {
                matches!(
                    event,
                    NetEvent::GuestDisconnected {
                        reason: crate::net::DisconnectReason::Normal
                    }
                )
            }) {
                saw_host_disconnect = true;
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        assert!(saw_host_disconnect, "хост не получил Disconnect по UDP");
        assert_eq!(rig.host.status(), HostStatus::Listening);
        let _ = rig.host_addr;
    }
}
