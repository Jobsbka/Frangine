//! Cross-platform system adapters for windowing, graphics contexts, and audio output.
//!
//! The engine core is dependency-free and platform-neutral. This module defines the
//! contracts every target implements, then provides hand-written FFI backends for
//! Windows (User32 window + WGL/OpenGL context + WASAPI output) and Linux (X11 window +
//! GLX/OpenGL context + ALSA output). Other targets (Android, iOS, consoles) add their
//! own `#[cfg]`-gated modules without touching the core.
//!
//! All `unsafe` is confined to these thin adapters and is documented at each site.

use crate::audio::AudioSpec;
use crate::audio_nodes::AudioProcessor;
use crate::input::InputEvent;
use crate::render::Renderer;
use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
/// Errors reported by platform adapters.
pub enum PlatformError {
    /// Operation is unsupported on this platform or feature.
    Unsupported(&'static str),
    /// Backend-specific platform error.
    Backend(String),
    /// Platform configuration is invalid.
    InvalidConfig,
    /// Native device or graphics context was lost.
    DeviceLost,
}

impl fmt::Display for PlatformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(target) => write!(f, "платформа {target} не поддерживается"),
            Self::Backend(message) => write!(f, "ошибка платформенного бэкенда: {message}"),
            Self::InvalidConfig => f.write_str("некорректная конфигурация платформы"),
            Self::DeviceLost => f.write_str("устройство платформы потеряно"),
        }
    }
}

impl std::error::Error for PlatformError {}

/// Native window contract. Event translation belongs to the backend so the core only
/// sees [`InputEvent`]. Implementations must be safe to drop without an active loop.
pub trait Window: Send {
    /// Return the window title.
    fn title(&self) -> &str;
    /// Return the client size in pixels.
    fn size(&self) -> [u32; 2];
    /// Whether the window remains open.
    fn is_open(&self) -> bool;
    /// Drain and translate pending native events.
    fn poll_events(&mut self) -> Result<Vec<InputEvent>, PlatformError>;

    /// Enable/disable relative mouse capture (hidden cursor, clipped to the
    /// window, recentered on every move). Backends without capture support keep
    /// the default no-op so existing window implementations remain valid.
    fn set_cursor_captured(&mut self, _captured: bool) -> Result<(), PlatformError> {
        Ok(())
    }

    /// Whether the window is currently in relative mouse-capture mode.
    fn is_cursor_captured(&self) -> bool {
        false
    }

    /// Switch between windowed and borderless fullscreen modes.
    ///
    /// Implementations must be idempotent: requesting the current mode is a no-op.
    /// On error the window mode, client size and saved windowed placement stay
    /// unchanged. Backends without fullscreen support keep the default no-op.
    fn set_fullscreen(&mut self, _fullscreen: bool) -> Result<(), PlatformError> {
        Ok(())
    }

    /// Whether the window is currently in fullscreen mode.
    fn is_fullscreen(&self) -> bool {
        false
    }
}

/// Graphics context contract. Backends translate [`crate::render::DrawCommand`] streams into the
/// target graphics API; resource handles are validated by the engine before submit.
pub trait GraphicsContext: Renderer + Send {
    /// Present the back buffer and swap buffers.
    fn swap_buffers(&mut self) -> Result<(), PlatformError>;

    /// Optional framebuffer capture (RGBA8, bottom-up rows) used by render checks and
    /// screenshots. Backends without readback support return an explicit error.
    fn read_pixels(&mut self, _width: u32, _height: u32) -> Result<Vec<u8>, String> {
        Err("графический бэкенд не поддерживает чтение пикселей".into())
    }
}

/// Native audio output contract. `render` is called on the audio thread and must not
/// allocate, lock, or panic; processors are prepared before the device starts.
pub trait AudioOutput: Send {
    /// Return the output device audio format.
    fn spec(&self) -> AudioSpec;
    /// Start audio playback.
    fn start(&mut self) -> Result<(), PlatformError>;
    /// Stop audio playback.
    fn stop(&mut self) -> Result<(), PlatformError>;

    /// Non-fatal device/render-thread error observed by the backend. Real-time
    /// backends surface failures here because the audio callback cannot return them.
    fn last_error(&self) -> Option<String> {
        None
    }

    /// Lock-free callback counters for profiling backends that render on a worker thread.
    fn stats(&self) -> Option<crate::profile::AudioStats> {
        None
    }

    /// Synchronous backends (headless/null) render one block on demand. Real-time
    /// backends run their own callback/thread and keep the default no-op.
    fn pump(&mut self) -> Result<(), PlatformError> {
        Ok(())
    }
}

/// A native window and the graphics context bound to its device at creation time.
pub type RenderTarget = (Box<dyn Window>, Box<dyn GraphicsContext>);

/// Factory a [`crate::game::GameHost`] can use without knowing the concrete platform.
/// Window and graphics context are created together because most native APIs bind a
/// context to the window's device at creation time.
pub trait Platform: Send + Sync {
    /// Stable name of the platform backend.
    fn name(&self) -> &'static str;
    /// Create a platform window with the given title and size in pixels.
    fn create_window(
        &self,
        title: &str,
        width: u32,
        height: u32,
    ) -> Result<Box<dyn Window>, PlatformError>;
    /// Create a window together with its graphics context.
    fn create_render_target(
        &self,
        title: &str,
        width: u32,
        height: u32,
    ) -> Result<RenderTarget, PlatformError>;
    /// Create a native audio output for a processor and format.
    fn create_audio_output(
        &self,
        _spec: AudioSpec,
        _processor: Box<dyn AudioProcessor>,
    ) -> Result<Box<dyn AudioOutput>, PlatformError> {
        Err(PlatformError::Unsupported(self.name()))
    }
}

/// Selects the platform backend compiled for this target. A generic stub is provided so
/// unsupported targets still build the engine core (headless tools, CI, tests).
#[cfg(target_os = "windows")]
pub fn platform() -> impl Platform {
    crate::platform_win32::Win32Platform
}

#[cfg(target_os = "linux")]
pub fn platform() -> impl Platform {
    crate::platform_x11::X11Platform
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
pub fn platform() -> impl Platform {
    StubPlatform
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
struct StubPlatform;

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
impl Platform for StubPlatform {
    fn name(&self) -> &'static str {
        "stub"
    }

    fn create_window(
        &self,
        _title: &str,
        _width: u32,
        _height: u32,
    ) -> Result<Box<dyn Window>, PlatformError> {
        Err(PlatformError::Unsupported("this target"))
    }

    fn create_render_target(
        &self,
        _title: &str,
        _width: u32,
        _height: u32,
    ) -> Result<RenderTarget, PlatformError> {
        Err(PlatformError::Unsupported("this target"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn platform_errors_are_descriptive() {
        let unsupported = PlatformError::Unsupported("test").to_string();
        let backend = PlatformError::Backend("oops".into()).to_string();
        let invalid = PlatformError::InvalidConfig.to_string();
        let lost = PlatformError::DeviceLost.to_string();
        assert!(unsupported.contains("test"));
        assert!(backend.contains("oops"));
        assert!(unsupported.contains("не поддерживается"));
        assert!(backend.contains("ошибка платформенного бэкенда"));
        assert!(invalid.contains("конфигурация"));
        assert!(lost.contains("устройство"));
    }

    struct MinimalWindow;

    impl Window for MinimalWindow {
        fn title(&self) -> &'static str {
            "minimal"
        }

        fn size(&self) -> [u32; 2] {
            [320, 240]
        }

        fn is_open(&self) -> bool {
            true
        }

        fn poll_events(&mut self) -> Result<Vec<InputEvent>, PlatformError> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn window_fullscreen_defaults_are_noop_and_non_fullscreen() {
        let mut window = MinimalWindow;
        assert!(!window.is_fullscreen());
        assert_eq!(window.set_fullscreen(true), Ok(()));
        assert!(!window.is_fullscreen());
        assert_eq!(window.set_fullscreen(false), Ok(()));
        assert!(!window.is_fullscreen());
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    #[test]
    fn stub_platform_reports_unsupported() {
        let platform = platform();
        assert_eq!(platform.name(), "stub");
        assert!(platform.create_window("test", 640, 480).is_err());
        assert!(platform.create_render_target("test", 640, 480).is_err());
    }
}
