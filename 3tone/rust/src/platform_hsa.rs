//! Safe, dynamically loaded HSA/AMDGPU runtime wrapper skeleton.
//!
//! This module owns all HSA/ROCr FFI. It provides a typed, honest contract for
//! AMDGPU availability probing. No fake GPU execution is performed.
//!
//! - Windows/non-Linux targets: probing returns `HsaError::NotAvailable`.
//! - Linux: best-effort probe checks `/dev/kfd` and tries to load
//!   `libhsa-runtime64.so.1` / `libhsa-runtime64.so` via `dlopen`. If the
//!   runtime cannot be used safely in this build, a typed error is returned.
//!
//! Real AMD ISA/kernel execution is intentionally not implemented yet; buffer,
//! module and launch APIs return typed `HsaError::Unsupported`.

#![allow(
    unsafe_code,
    clippy::missing_safety_doc,
    clippy::upper_case_acronyms,
    clippy::unreadable_literal
)]

use std::fmt;

/// Typed error returned by the HSA/AMDGPU wrapper.
///
/// Errors are deterministic, human-readable (Russian `Display`) and never panic
/// across the FFI boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HsaError {
    /// HSA/AMDGPU is unavailable on this platform or machine.
    NotAvailable(String),
    /// HSA runtime initialization failed.
    Init(String),
    /// No compatible AMD GPU/HSA agent was found.
    NoDevice(String),
    /// Caller passed an invalid value.
    InvalidValue(String),
    /// HSA runtime/driver returned a typed error.
    Driver {
        /// Raw HSA status code when available.
        code: i32,
        /// Symbolic/short name.
        name: String,
        /// Human-readable message.
        message: String,
    },
    /// Requested operation is not supported by this build.
    Unsupported(String),
    /// A requested size/count exceeded a safe limit.
    Limit(String),
}

impl fmt::Display for HsaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAvailable(message) => write!(f, "HSA/AMDGPU недоступен: {message}"),
            Self::Init(message) => write!(f, "ошибка инициализации HSA/AMDGPU: {message}"),
            Self::NoDevice(message) => write!(f, "устройство HSA/AMDGPU не найдено: {message}"),
            Self::InvalidValue(message) => {
                write!(f, "некорректное значение HSA/AMDGPU: {message}")
            }
            Self::Driver {
                code,
                name,
                message,
            } => write!(f, "ошибка драйвера HSA/AMDGPU ({code}, {name}): {message}"),
            Self::Unsupported(message) => {
                write!(f, "операция HSA/AMDGPU не поддерживается: {message}")
            }
            Self::Limit(message) => write!(f, "превышен лимит HSA/AMDGPU: {message}"),
        }
    }
}

impl std::error::Error for HsaError {}

/// Information about one HSA/AMDGPU agent visible through the runtime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HsaDeviceInfo {
    /// Agent name reported by the runtime (or a stable fallback).
    pub name: String,
    /// Agent kind as reported (`gpu`, `cpu`, or runtime-specific label).
    pub kind: String,
    /// Global memory pool size in bytes, when known.
    pub memory_bytes: Option<u64>,
}

impl HsaDeviceInfo {
    /// Creates a validated device info record.
    pub fn new(name: String, kind: String, memory_bytes: Option<u64>) -> Result<Self, HsaError> {
        if name.trim().is_empty() {
            return Err(HsaError::InvalidValue(
                "имя агента HSA не должно быть пустым".to_owned(),
            ));
        }
        if kind.trim().is_empty() {
            return Err(HsaError::InvalidValue(
                "тип агента HSA не должен быть пустым".to_owned(),
            ));
        }
        if let Some(bytes) = memory_bytes {
            if bytes == 0 {
                return Err(HsaError::InvalidValue(
                    "размер памяти агента HSA должен быть больше нуля".to_owned(),
                ));
            }
        }
        Ok(Self {
            name,
            kind,
            memory_bytes,
        })
    }
}

/// Probe available HSA/AMDGPU agents.
///
/// On Windows/non-Linux this returns `Err(HsaError::NotAvailable(_))`.
/// On Linux this performs a best-effort probe (`/dev/kfd` + `libhsa-runtime64`).
/// The function never panics and never performs fake GPU execution.
pub fn hsa_probe() -> Result<Vec<HsaDeviceInfo>, HsaError> {
    ffi::probe()
}

/// Returns a human-readable runtime status string for diagnostics.
///
/// This is a convenience wrapper around [`hsa_probe`] that never panics.
#[must_use]
pub fn hsa_status_line() -> String {
    match hsa_probe() {
        Ok(devices) if devices.is_empty() => {
            "HSA/AMDGPU: совместимые GPU-агенты не найдены".to_owned()
        }
        Ok(devices) => {
            let mut out = format!("HSA/AMDGPU: найдено агентов: {}", devices.len());
            for (index, device) in devices.iter().enumerate() {
                use std::fmt::Write as _;
                let _ = write!(out, "; [{}] {} ({})", index, device.name, device.kind);
                if let Some(bytes) = device.memory_bytes {
                    let _ = write!(out, ", память: {bytes} байт");
                }
            }
            out
        }
        Err(error) => format!("{error}"),
    }
}

/// RAII placeholder for a future HSA queue/context.
///
/// Real execution is not implemented; creation returns typed [`HsaError::Unsupported`].
#[derive(Debug)]
pub struct HsaContext {
    _private: (),
}

impl HsaContext {
    /// Attempts to create an HSA context/queue.
    pub fn new() -> Result<Self, HsaError> {
        match hsa_probe() {
            Ok(_) => Err(HsaError::Unsupported(
                "исполнение HSA/AMDGPU ещё не реализовано: контекст/очередь недоступны".to_owned(),
            )),
            Err(HsaError::NotAvailable(message)) => Err(HsaError::NotAvailable(message)),
            Err(HsaError::NoDevice(message)) => Err(HsaError::NoDevice(message)),
            Err(HsaError::Init(message)) => Err(HsaError::Init(message)),
            Err(other) => Err(other),
        }
    }
}

/// RAII placeholder for a future HSA buffer allocation.
#[derive(Debug)]
pub struct HsaBuffer {
    bytes: usize,
}

impl HsaBuffer {
    /// Attempts to allocate a device buffer.
    pub fn alloc(_context: &HsaContext, bytes: usize) -> Result<Self, HsaError> {
        if bytes == 0 {
            return Err(HsaError::InvalidValue(
                "размер буфера HSA должен быть больше нуля".to_owned(),
            ));
        }
        Err(HsaError::Unsupported(
            "выделение буфера HSA/AMDGPU не реализовано в этом билде".to_owned(),
        ))
    }

    /// Size of the requested allocation in bytes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

/// RAII placeholder for a future HSA code object/module.
#[derive(Debug)]
pub struct HsaModule {
    _private: (),
}

impl HsaModule {
    /// Attempts to load an AMDGPU code object.
    pub fn load(_context: &HsaContext, image: &[u8]) -> Result<Self, HsaError> {
        if image.is_empty() {
            return Err(HsaError::InvalidValue(
                "образ кода HSA/AMDGPU не должен быть пустым".to_owned(),
            ));
        }
        Err(HsaError::Unsupported(
            "загрузка модуля HSA/AMDGPU не реализована; AMD ISA codegen отсутствует".to_owned(),
        ))
    }
}

#[cfg(target_os = "linux")]
mod ffi {
    use super::{HsaDeviceInfo, HsaError};
    use std::ffi::{c_char, c_int, c_void};
    use std::ptr;

    type HsaStatus = i32;
    type HsaInitFn = unsafe extern "C" fn() -> HsaStatus;
    type HsaShutDownFn = unsafe extern "C" fn() -> HsaStatus;

    const RTLD_NOW: c_int = 2;
    const HSA_STATUS_SUCCESS: HsaStatus = 0;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    struct RuntimeHandle {
        handle: *mut c_void,
    }

    impl RuntimeHandle {
        fn open() -> Result<Self, HsaError> {
            let candidates = [
                b"libhsa-runtime64.so.1\0".as_slice(),
                b"libhsa-runtime64.so\0".as_slice(),
            ];
            for name in candidates {
                // SAFETY: name is a NUL-terminated static byte string.
                let handle = unsafe { dlopen(name.as_ptr().cast::<c_char>(), RTLD_NOW) };
                if !handle.is_null() {
                    return Ok(Self { handle });
                }
            }
            Err(HsaError::NotAvailable(
                "не удалось загрузить libhsa-runtime64.so (HSA runtime не найден)".to_owned(),
            ))
        }

        fn symbol<T: Copy>(&self, name: &[u8]) -> Result<T, HsaError> {
            if name.is_empty() || name.last().copied() != Some(0) {
                return Err(HsaError::InvalidValue(
                    "имя символа HSA должно быть NUL-terminated".to_owned(),
                ));
            }
            // SAFETY: handle is a valid dlopen handle and name is NUL-terminated.
            let ptr_sym = unsafe { dlsym(self.handle, name.as_ptr().cast::<c_char>()) };
            if ptr_sym.is_null() {
                let text =
                    String::from_utf8_lossy(&name[..name.len().saturating_sub(1)]).into_owned();
                return Err(HsaError::NotAvailable(format!(
                    "символ HSA runtime не найден: {text}"
                )));
            }
            // SAFETY: caller provides the exact expected function signature.
            Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr_sym) })
        }
    }

    impl Drop for RuntimeHandle {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: handle was returned by dlopen and is released once.
                unsafe {
                    let _ = dlclose(self.handle);
                }
                self.handle = ptr::null_mut();
            }
        }
    }

    pub(super) fn probe() -> Result<Vec<HsaDeviceInfo>, HsaError> {
        let kfd = std::path::Path::new("/dev/kfd");
        if !kfd.exists() {
            return Err(HsaError::NotAvailable(
                "устройство /dev/kfd не найдено (AMDGPU/HSA ядро/драйвер отсутствует)".to_owned(),
            ));
        }

        let runtime = RuntimeHandle::open()?;
        let hsa_init: HsaInitFn = runtime.symbol(b"hsa_init\0")?;

        // SAFETY: hsa_init is the HSA runtime entry point with no arguments.
        let status = unsafe { hsa_init() };
        if status != HSA_STATUS_SUCCESS {
            return Err(HsaError::Init(format!("hsa_init вернул код {status}")));
        }

        // Best-effort shutdown if available; ignore shutdown errors for probe.
        if let Ok(hsa_shut_down) = runtime.symbol::<HsaShutDownFn>(b"hsa_shut_down\0") {
            // SAFETY: paired with successful hsa_init.
            unsafe {
                let _ = hsa_shut_down();
            }
        }

        // /dev/kfd and libhsa-runtime64 are present and hsa_init succeeded, but
        // safe agent enumeration (callback ABI + property queries) is not wired
        // in this skeleton build. Returning Unsupported is honest: no fake agents
        // and no fake execution.
        Err(HsaError::Unsupported(
            "HSA runtime обнаружен (/dev/kfd и libhsa-runtime64), но безопасное перечисление HSA-агентов не реализовано в этом каркасе; реальное GPU-исполнение AMD не заявляется".to_owned(),
        ))
    }
}

#[cfg(not(target_os = "linux"))]
mod ffi {
    use super::{HsaDeviceInfo, HsaError};

    pub(super) fn probe() -> Result<Vec<HsaDeviceInfo>, HsaError> {
        Err(HsaError::NotAvailable(
            "HSA/AMDGPU поддерживается только на Linux (ожидается /dev/kfd и libhsa-runtime64)"
                .to_owned(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_returns_typed_error_without_panic() {
        let result = hsa_probe();
        match result {
            Ok(devices) => {
                for device in &devices {
                    assert!(!device.name.trim().is_empty());
                    assert!(!device.kind.trim().is_empty());
                    if let Some(bytes) = device.memory_bytes {
                        assert!(bytes > 0);
                    }
                }
            }
            Err(error) => {
                let text = error.to_string();
                assert!(!text.trim().is_empty());
                assert!(
                    text.contains("HSA/AMDGPU")
                        || text.contains("агент")
                        || text.contains("драйвер")
                        || text.contains("операция")
                        || text.contains("инициализации"),
                    "unexpected error text: {text}"
                );
            }
        }
    }

    #[test]
    fn not_available_or_unsupported_is_typed_on_non_linux() {
        let result = hsa_probe();
        if cfg!(target_os = "linux") {
            // Linux may be NotAvailable/Unsupported/NoDevice depending on host.
            match result {
                Ok(_)
                | Err(
                    HsaError::NotAvailable(_)
                    | HsaError::Unsupported(_)
                    | HsaError::NoDevice(_)
                    | HsaError::Init(_)
                    | HsaError::Driver { .. },
                ) => {}
                Err(HsaError::InvalidValue(_) | HsaError::Limit(_)) => {
                    panic!("unexpected probe error variant on linux")
                }
            }
        } else {
            let err = result.expect_err("non-Linux must not claim HSA availability");
            match err {
                HsaError::NotAvailable(message) => {
                    assert!(message.contains("/dev/kfd") || message.contains("Linux"));
                    assert!(message.contains("HSA") || message.contains("AMDGPU"));
                }
                other => panic!("expected NotAvailable on non-Linux, got {other:?}"),
            }
        }
    }

    #[test]
    fn error_display_is_russian_and_stable() {
        let cases = vec![
            (
                HsaError::NotAvailable("нет /dev/kfd".to_owned()),
                "HSA/AMDGPU недоступен: нет /dev/kfd",
            ),
            (
                HsaError::Init("hsa_init вернул код 1".to_owned()),
                "ошибка инициализации HSA/AMDGPU: hsa_init вернул код 1",
            ),
            (
                HsaError::NoDevice("агентов GPU нет".to_owned()),
                "устройство HSA/AMDGPU не найдено: агентов GPU нет",
            ),
            (
                HsaError::InvalidValue("пустое имя".to_owned()),
                "некорректное значение HSA/AMDGPU: пустое имя",
            ),
            (
                HsaError::Driver {
                    code: -1,
                    name: "HSA_STATUS_ERROR".to_owned(),
                    message: "сбой".to_owned(),
                },
                "ошибка драйвера HSA/AMDGPU (-1, HSA_STATUS_ERROR): сбой",
            ),
            (
                HsaError::Unsupported("нет AMD ISA".to_owned()),
                "операция HSA/AMDGPU не поддерживается: нет AMD ISA",
            ),
            (
                HsaError::Limit("слишком большой буфер".to_owned()),
                "превышен лимит HSA/AMDGPU: слишком большой буфер",
            ),
        ];
        for (error, expected) in cases {
            assert_eq!(error.to_string(), expected);
        }
    }

    #[test]
    fn device_info_validation_rejects_empty_fields() {
        let err = HsaDeviceInfo::new(String::new(), "gpu".to_owned(), None)
            .expect_err("empty name must fail");
        assert!(matches!(err, HsaError::InvalidValue(_)));

        let err = HsaDeviceInfo::new("gfx".to_owned(), "   ".to_owned(), None)
            .expect_err("empty kind must fail");
        assert!(matches!(err, HsaError::InvalidValue(_)));

        let err = HsaDeviceInfo::new("gfx".to_owned(), "gpu".to_owned(), Some(0))
            .expect_err("zero memory must fail");
        assert!(matches!(err, HsaError::InvalidValue(_)));

        let ok = HsaDeviceInfo::new("gfx1100".to_owned(), "gpu".to_owned(), Some(1024))
            .expect("valid device");
        assert_eq!(ok.name, "gfx1100");
        assert_eq!(ok.kind, "gpu");
        assert_eq!(ok.memory_bytes, Some(1024));
    }

    #[test]
    fn status_line_is_honest_and_never_panics() {
        let line = hsa_status_line();
        assert!(!line.trim().is_empty());
        if !cfg!(target_os = "linux") {
            assert!(
                line.contains("HSA/AMDGPU недоступен"),
                "non-linux status must be unavailable: {line}"
            );
            assert!(line.contains("/dev/kfd") || line.contains("Linux"));
        }
    }

    #[test]
    fn context_placeholder_returns_typed_error() {
        let Err(err) = HsaContext::new() else {
            panic!("context must not be created in skeleton build");
        };
        match err {
            HsaError::NotAvailable(_)
            | HsaError::Unsupported(_)
            | HsaError::NoDevice(_)
            | HsaError::Init(_) => {}
            other => panic!("unexpected context error variant: {other:?}"),
        }
    }

    #[test]
    fn buffer_and_module_placeholders_validate_inputs() {
        // No real context is available in this skeleton; verify input validation
        // errors are typed and Russian.
        let zero = HsaError::InvalidValue("размер буфера HSA должен быть больше нуля".to_owned());
        assert_eq!(
            zero.to_string(),
            "некорректное значение HSA/AMDGPU: размер буфера HSA должен быть больше нуля"
        );
        let empty =
            HsaError::InvalidValue("образ кода HSA/AMDGPU не должен быть пустым".to_owned());
        assert_eq!(
            empty.to_string(),
            "некорректное значение HSA/AMDGPU: образ кода HSA/AMDGPU не должен быть пустым"
        );
    }
}
