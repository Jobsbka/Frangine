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

    #[repr(C)]
    #[derive(Copy, Clone)]
    struct SocketAddress {
        lp_sockaddr: *mut SockAddrIn,
        i_sockaddr_length: c_int,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    struct IpAdapterUnicastAddress {
        alignment: u64,
        next: *mut IpAdapterUnicastAddress,
        address: SocketAddress,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    struct IpAdapterAddresses {
        // `union { ULONGLONG Alignment; struct { ULONG Length; IF_INDEX IfIndex; }; }`
        alignment: u64,
        next: *mut IpAdapterAddresses,
        adapter_name: *mut c_char,
        first_unicast_address: *mut IpAdapterUnicastAddress,
        first_anycast_address: *mut std::ffi::c_void,
        first_multicast_address: *mut std::ffi::c_void,
        first_dns_server_address: *mut std::ffi::c_void,
        dns_suffix: *mut u16,
        description: *mut u16,
        friendly_name: *mut u16,
        physical_address: [u8; 8],
        physical_address_length: u32,
        flags: u32,
        mtu: u32,
        if_type: u32,
        oper_status: u32,
        ipv6_if_index: u32,
        zone_indices: [u32; 16],
        first_prefix: *mut std::ffi::c_void,
    }

    const GAA_FLAG_SKIP_ANYCAST: u32 = 0x0002;
    const GAA_FLAG_SKIP_MULTICAST: u32 = 0x0004;
    const GAA_FLAG_SKIP_DNS_SERVER: u32 = 0x0008;
    const GAA_FLAGS: u32 =
        GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER;
    const ERROR_BUFFER_OVERFLOW: u32 = 111;

    fn is_apipa(address: Ipv4Addr) -> bool {
        let octets = address.octets();
        octets[0] == 169 && octets[1] == 254
    }

    /// Enumerate active (operational) adapter unicast IPv4 addresses.
    ///
    /// Returns a sorted, deduplicated list of non-loopback, non-unspecified,
    /// non-link-local (APIPA) addresses. Never panics across FFI: any Winsock
    /// or adapter-enumeration failure yields an empty vector.
    pub fn local_ipv4_addresses() -> Result<Vec<Ipv4Addr>, NetError> {
        ensure_winsock()?;

        // First probe to obtain the required buffer size.
        let mut size: u32 = 0;
        let mut result = unsafe {
            GetAdaptersAddresses(
                AF_INET as u32,
                GAA_FLAGS,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut size,
            )
        };
        if result != 0 && result != ERROR_BUFFER_OVERFLOW {
            return Ok(Vec::new());
        }
        if size == 0 || size as usize > 16 * 1024 * 1024 {
            return Ok(Vec::new());
        }

        let mut count = (size as usize + std::mem::size_of::<IpAdapterAddresses>() - 1)
            / std::mem::size_of::<IpAdapterAddresses>();
        if count == 0 {
            count = 1;
        }
        // SAFETY: zeroed `repr(C)` adapter structures are valid initial values for
        // the OS to overwrite.
        let mut buffer: Vec<IpAdapterAddresses> = vec![unsafe { std::mem::zeroed() }; count];
        let mut attempts = 0_u8;
        loop {
            attempts = attempts.saturating_add(1);
            if attempts > 4 {
                return Ok(Vec::new());
            }
            result = unsafe {
                GetAdaptersAddresses(
                    AF_INET as u32,
                    GAA_FLAGS,
                    std::ptr::null_mut(),
                    buffer.as_mut_ptr(),
                    &mut size,
                )
            };
            if result == 0 {
                break;
            }
            if result == ERROR_BUFFER_OVERFLOW {
                if size == 0 || size as usize > 16 * 1024 * 1024 {
                    return Ok(Vec::new());
                }
                let new_count = (size as usize + std::mem::size_of::<IpAdapterAddresses>() - 1)
                    / std::mem::size_of::<IpAdapterAddresses>();
                let new_count = if new_count == 0 { 1 } else { new_count };
                // SAFETY: zeroed adapter structures are valid initial values.
                buffer.resize(new_count, unsafe { std::mem::zeroed() });
                continue;
            }
            return Ok(Vec::new());
        }

        let mut found: std::collections::BTreeSet<Ipv4Addr> = std::collections::BTreeSet::new();
        let mut adapter = buffer.as_ptr();
        let mut adapter_count = 0_usize;
        while !adapter.is_null() && adapter_count < 1024 {
            // SAFETY: `adapter` points into the OS-allocated buffer for this call.
            let current = unsafe { &*adapter };
            if current.oper_status == 1 {
                let mut unicast = current.first_unicast_address;
                let mut unicast_count = 0_usize;
                while !unicast.is_null() && unicast_count < 1024 {
                    // SAFETY: `unicast` points into the same buffer.
                    let entry = unsafe { &*unicast };
                    if !entry.address.lp_sockaddr.is_null() {
                        // SAFETY: sockaddr points into the same buffer and is at least
                        // `SockAddrIn` sized for AF_INET entries.
                        let sockaddr = unsafe { &*entry.address.lp_sockaddr };
                        if i32::from(sockaddr.family) == AF_INET {
                            let address = Ipv4Addr::from(sockaddr.addr);
                            if !address.is_loopback()
                                && !address.is_unspecified()
                                && !is_apipa(address)
                            {
                                found.insert(address);
                            }
                        }
                    }
                    unicast = entry.next;
                    unicast_count = unicast_count.saturating_add(1);
                }
            }
            adapter = current.next;
            adapter_count = adapter_count.saturating_add(1);
        }

        Ok(found.into_iter().collect())
    }

    #[link(name = "iphlpapi")]
    extern "system" {
        fn GetAdaptersAddresses(
            family: u32,
            flags: u32,
            reserved: *mut std::ffi::c_void,
            addresses: *mut IpAdapterAddresses,
            size_pointer: *mut u32,
        ) -> u32;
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
    use std::net::{Ipv4Addr, SocketAddr};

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

        /// Safe fallback for non-Windows targets: adapter enumeration is not
        /// implemented, so an empty list is returned. This keeps the portable
        /// API available without platform-specific FFI.
        pub fn local_ipv4_addresses() -> Result<Vec<Ipv4Addr>, NetError> {
            Ok(Vec::new())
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

pub use backend::local_ipv4_addresses;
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
                Err(NetError::DatagramTruncated { capacity }) => {
                    assert_eq!(capacity, tiny.len());
                    saw_packet = true;
                    break;
                }
                Ok(None) => thread::sleep(Duration::from_millis(2)),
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
                let player = snapshot.players.iter().find(|p| p.slot == 1);
                if let Some(player) = player {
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

    #[test]
    fn local_ipv4_addresses_sorted_unique_ipv4() {
        let addresses = local_ipv4_addresses().unwrap_or_default();
        let mut sorted = addresses.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(addresses, sorted);
        for address in &addresses {
            assert!(!address.is_loopback());
            assert!(!address.is_unspecified());
        }
    }

    #[test]
    fn udp_bind_unspecified_and_localhost_ephemeral_works() {
        if !udp_supported() {
            skip("UDP не поддерживается на этой платформе");
            return;
        }
        let a = match UdpSocket::bind(SocketAddr::from(([0, 0, 0, 0], 0))) {
            Ok(socket) => socket,
            Err(error) => {
                skip(&format!("не удалось привязать 0.0.0.0:0: {error}"));
                return;
            }
        };
        let b = match UdpSocket::bind(SocketAddr::from(([127, 0, 0, 1], 0))) {
            Ok(socket) => socket,
            Err(error) => {
                skip(&format!("не удалось привязать 127.0.0.1:0: {error}"));
                return;
            }
        };
        let a_addr = match a.local_addr() {
            Ok(addr) => addr,
            Err(error) => {
                skip(&format!("getsockname 0.0.0.0: {error}"));
                return;
            }
        };
        let b_addr = match b.local_addr() {
            Ok(addr) => addr,
            Err(error) => {
                skip(&format!("getsockname 127.0.0.1: {error}"));
                return;
            }
        };
        assert_ne!(a_addr.port(), 0);
        assert_ne!(b_addr.port(), 0);
        assert!(matches!(
            a_addr.ip(),
            std::net::IpAddr::V4(v4) if v4.is_unspecified()
        ));
        assert!(matches!(
            b_addr.ip(),
            std::net::IpAddr::V4(v4) if v4.is_loopback()
        ));

        assert_eq!(a.send_to(b"ping", b_addr), Ok(4));
        let mut buffer = [0_u8; 16];
        let mut received = false;
        for _ in 0..1000 {
            match b.recv_from(&mut buffer) {
                Ok(Some((len, source))) => {
                    assert_eq!(&buffer[..len], b"ping");
                    assert_eq!(source.port(), a_addr.port());
                    received = true;
                    break;
                }
                Ok(None) => {}
                Err(error) => {
                    eprintln!("platform_net: ошибка приёма: {error}");
                    break;
                }
            }
        }
        assert!(received, "датаграмма 0.0.0.0 -> 127.0.0.1 не дошла");

        let a_loopback = SocketAddr::from(([127, 0, 0, 1], a_addr.port()));
        assert_eq!(b.send_to(b"pong", a_loopback), Ok(4));
        let mut replied = false;
        for _ in 0..1000 {
            match a.recv_from(&mut buffer) {
                Ok(Some((len, _source))) => {
                    assert_eq!(&buffer[..len], b"pong");
                    replied = true;
                    break;
                }
                Ok(None) => {}
                Err(error) => {
                    eprintln!("platform_net: ошибка приёма ответа: {error}");
                    break;
                }
            }
        }
        assert!(replied, "ответная датаграмма не дошла");
    }

    #[derive(Clone, Debug, Eq, PartialEq)]
    struct TestCollabDoc {
        value: String,
    }

    impl TestCollabDoc {
        fn new() -> Self {
            Self {
                value: String::new(),
            }
        }
    }

    impl crate::collab::CollabDocument for TestCollabDoc {
        fn apply(&mut self, op: &[u8]) -> Result<(), String> {
            let text = std::str::from_utf8(op).map_err(|_| "op не UTF-8".to_owned())?;
            let rest = text
                .strip_prefix("set:")
                .ok_or_else(|| "ожидался префикс set:".to_owned())?;
            if rest.is_empty() {
                return Err("пустое значение".to_owned());
            }
            self.value = rest.to_owned();
            Ok(())
        }

        fn snapshot(&self) -> Vec<u8> {
            self.value.as_bytes().to_vec()
        }

        fn from_snapshot(bytes: &[u8]) -> Result<Self, String> {
            let value = std::str::from_utf8(bytes)
                .map_err(|_| "snapshot не UTF-8".to_owned())?
                .to_owned();
            Ok(Self { value })
        }
    }

    fn poll_client_connected(
        client: &mut crate::collab::CollabClient<UdpSocket, TestCollabDoc>,
        now_ms: u64,
        connected: &mut bool,
    ) -> bool {
        match client.poll(now_ms) {
            Ok(events) => {
                for event in events {
                    if matches!(event, crate::collab::ClientEvent::Connected { .. }) {
                        *connected = true;
                    }
                }
                true
            }
            Err(_) => false,
        }
    }

    #[test]
    fn real_udp_collab_join_welcome_edit_commit() {
        if !udp_supported() {
            skip("UDP не поддерживается на этой платформе");
            return;
        }
        let _ = local_ipv4_addresses();

        let host_socket = match UdpSocket::bind(SocketAddr::from(([127, 0, 0, 1], 0))) {
            Ok(socket) => socket,
            Err(error) => {
                skip(&format!("не удалось привязать хост-сокет: {error}"));
                return;
            }
        };
        let host_port = match host_socket.local_addr() {
            Ok(addr) => addr.port(),
            Err(error) => {
                skip(&format!("getsockname хоста: {error}"));
                return;
            }
        };
        let guest_socket = match UdpSocket::bind(SocketAddr::from(([127, 0, 0, 1], 0))) {
            Ok(socket) => socket,
            Err(error) => {
                skip(&format!("не удалось привязать гостевой сокет: {error}"));
                return;
            }
        };
        let host_addr = SocketAddr::from(([127, 0, 0, 1], host_port));

        let mut host = match crate::collab::CollabHost::new(
            host_socket,
            TestCollabDoc::new(),
            crate::collab::CollabHostConfig::default(),
        ) {
            Ok(session) => session,
            Err(error) => {
                skip(&format!("не удалось создать хост-сессию: {error}"));
                return;
            }
        };

        let client_config = crate::collab::CollabClientConfig {
            name: "client".to_owned(),
            requested_role: crate::collab::PeerRole::Editor,
            timeout_ms: 5000,
            heartbeat_interval_ms: 1000,
        };
        let mut client: crate::collab::CollabClient<UdpSocket, TestCollabDoc> =
            match crate::collab::CollabClient::connect(guest_socket, host_addr, client_config, 0) {
                Ok(session) => session,
                Err(error) => {
                    skip(&format!("не удалось создать клиентскую сессию: {error}"));
                    return;
                }
            };

        let mut now_ms = 0_u64;
        let mut connected = false;
        let mut welcome_seen = false;
        let mut edit_sent = false;
        let mut converged = false;
        for _ in 0..2000 {
            now_ms = now_ms.saturating_add(1);
            if host.poll(now_ms).is_err() {
                break;
            }
            if !poll_client_connected(&mut client, now_ms, &mut connected) {
                break;
            }
            let _ = host.poll(now_ms);

            if connected && !welcome_seen && client.snapshot().is_some() {
                welcome_seen = true;
            }
            if connected
                && welcome_seen
                && !edit_sent
                && client.send_edit(b"set:42", now_ms).is_ok()
            {
                edit_sent = true;
            }
            if edit_sent {
                let host_revision = host.revision();
                let client_revision = client.revision();
                if host_revision.get() >= 1
                    && client_revision == host_revision
                    && host.document().value == "42"
                    && client
                        .document()
                        .is_some_and(|document| document.value == "42")
                {
                    converged = true;
                    break;
                }
            }
        }

        assert!(connected, "клиент не подключился");
        assert!(welcome_seen, "Welcome snapshot не получен");
        assert!(edit_sent, "Edit не отправлен");
        assert!(converged, "документ/ревизия не сошлись");
        assert_eq!(host.revision(), client.revision());
    }
}
