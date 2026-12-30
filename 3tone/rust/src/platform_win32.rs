//! Hand-written Win32 + WGL backend. No external crates: every symbol is declared
//! here and resolved from `user32.dll` / `opengl32.dll` at link time.
//!
//! Unsafe is confined to this module. Each call site documents its invariant.

#![allow(
    unsafe_code,
    clippy::missing_safety_doc,
    clippy::upper_case_acronyms,
    clippy::unreadable_literal
)]

use std::ffi::{c_int, c_uint, c_void};
use std::ptr;

use crate::assets::{MeshAsset, TextureAsset};
use crate::audio::AudioSpec;
use crate::audio_nodes::AudioProcessor;
use crate::input::{ButtonState, InputEvent};
use crate::platform::{
    AudioOutput, GraphicsContext, Platform, PlatformError, RenderTarget, Window,
};
use crate::platform_gl::{initialize_context, GlRenderer};
use crate::platform_wasapi::WasapiOutput;
use crate::render::{DrawCommand, Material, Renderer};
use crate::resource::ResourceHandle;

/// Win32 object handles are opaque pointers. Moving the handle value between threads is
/// safe; the object lifetime is owned by the wrapper and all API calls are synchronized
/// by the caller's event loop. This is the standard FFI handle pattern.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct NativeHandle(*mut c_void);

// SAFETY: `NativeHandle` owns neither the referenced object nor its destruction; it is a
// plain value like an integer. Actual lifetime is managed by `Win32Window`/`WglContext`.
unsafe impl Send for NativeHandle {}
unsafe impl Sync for NativeHandle {}

type HWND = NativeHandle;
type HINSTANCE = *mut c_void;
type HDC = NativeHandle;
type HGLRC = NativeHandle;
type WPARAM = usize;
type LPARAM = isize;
type LRESULT = isize;

const WM_DESTROY: c_uint = 0x0002;
const WM_SIZE: c_uint = 0x0005;
const WM_SETFOCUS: c_uint = 0x0007;
const WM_KILLFOCUS: c_uint = 0x0008;
const WM_CLOSE: c_uint = 0x0010;
const WM_KEYDOWN: c_uint = 0x0100;
const WM_KEYUP: c_uint = 0x0101;
const WM_SYSKEYDOWN: c_uint = 0x0104;
const WM_SYSKEYUP: c_uint = 0x0105;
const WM_LBUTTONDOWN: c_uint = 0x0201;
const WM_LBUTTONUP: c_uint = 0x0202;
const WM_RBUTTONDOWN: c_uint = 0x0204;
const WM_RBUTTONUP: c_uint = 0x0205;
const WM_MBUTTONDOWN: c_uint = 0x0207;
const WM_MBUTTONUP: c_uint = 0x0208;
const WM_MOUSEMOVE: c_uint = 0x0200;
const WM_MOUSEWHEEL: c_uint = 0x020A;
const CS_OWNDC: c_uint = 0x0020;
const WS_OVERLAPPEDWINDOW: c_uint = 0x00CF0000;
const WS_POPUP: c_uint = 0x8000_0000;
const WS_VISIBLE: c_uint = 0x10000000;
const CW_USEDEFAULT: c_int = i32::MIN;
const SM_CXSCREEN: c_int = 0;
const SM_CYSCREEN: c_int = 1;
const PM_REMOVE: c_uint = 0x0001;
const PFD_DRAW_TO_WINDOW: u32 = 0x0000_0004;
const PFD_SUPPORT_OPENGL: u32 = 0x0000_0020;
const PFD_DOUBLEBUFFER: u32 = 0x0000_0001;
const PFD_TYPE_RGBA: u8 = 0;
const PFD_MAIN_PLANE: u8 = 0;
const ERROR_CLASS_ALREADY_EXISTS: u32 = 1410;

#[repr(C)]
struct WndClassExW {
    size: c_uint,
    style: c_uint,
    window_proc: Option<unsafe extern "system" fn(HWND, c_uint, WPARAM, LPARAM) -> LRESULT>,
    cls_extra: c_int,
    wnd_extra: c_int,
    instance: HINSTANCE,
    icon: *mut c_void,
    cursor: *mut c_void,
    background: *mut c_void,
    menu_name: *const u16,
    class_name: *const u16,
    small_icon: *mut c_void,
}

#[repr(C)]
struct Point {
    x: i32,
    y: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Rect {
    left: c_int,
    top: c_int,
    right: c_int,
    bottom: c_int,
}

#[repr(C)]
struct Msg {
    hwnd: HWND,
    message: c_uint,
    w_param: WPARAM,
    l_param: LPARAM,
    time: c_uint,
    pt: Point,
    l_private: c_uint,
}

#[repr(C)]
struct PixelFormatDescriptor {
    size: u16,
    version: u16,
    flags: u32,
    pixel_type: u8,
    color_bits: u8,
    red_bits: u8,
    red_shift: u8,
    green_bits: u8,
    green_shift: u8,
    blue_bits: u8,
    blue_shift: u8,
    alpha_bits: u8,
    alpha_shift: u8,
    accum_bits: u8,
    accum_red_bits: u8,
    accum_green_bits: u8,
    accum_blue_bits: u8,
    accum_alpha_bits: u8,
    depth_bits: u8,
    stencil_bits: u8,
    aux_buffers: u8,
    layer_type: u8,
    reserved: u8,
    layer_mask: u32,
    visible_mask: u32,
    damage_mask: u32,
}

#[link(name = "user32")]
extern "system" {
    fn RegisterClassExW(class: *const WndClassExW) -> u16;
    fn CreateWindowExW(
        style_ex: c_uint,
        class_name: *const u16,
        window_name: *const u16,
        style: c_uint,
        x: c_int,
        y: c_int,
        width: c_int,
        height: c_int,
        parent: HWND,
        menu: *mut c_void,
        instance: HINSTANCE,
        param: *mut c_void,
    ) -> HWND;
    fn DestroyWindow(window: HWND) -> c_int;
    fn ShowWindow(window: HWND, command: c_int) -> c_int;
    fn PeekMessageW(
        message: *mut Msg,
        window: HWND,
        min: c_uint,
        max: c_uint,
        remove: c_uint,
    ) -> c_int;
    fn TranslateMessage(message: *const Msg) -> c_int;
    fn DispatchMessageW(message: *const Msg) -> LRESULT;
    fn DefWindowProcW(window: HWND, message: c_uint, w_param: WPARAM, l_param: LPARAM) -> LRESULT;
    fn PostQuitMessage(code: c_int);
    fn GetDC(window: HWND) -> HDC;
    fn ReleaseDC(window: HWND, device: HDC) -> c_int;
    fn AdjustWindowRectEx(rect: *mut Rect, style: c_uint, menu: c_int, style_ex: c_uint) -> c_int;
    fn GetClientRect(window: HWND, rect: *mut Rect) -> c_int;
    fn SetCapture(window: HWND) -> HWND;
    fn ReleaseCapture() -> c_int;
    fn GetCapture() -> HWND;
    fn ClipCursor(rect: *const Rect) -> c_int;
    fn ShowCursor(show: c_int) -> c_int;
    fn SetCursorPos(x: c_int, y: c_int) -> c_int;
    fn ClientToScreen(window: HWND, point: *mut Point) -> c_int;
    fn GetForegroundWindow() -> HWND;
    fn GetSystemMetrics(index: c_int) -> c_int;
}

#[link(name = "kernel32")]
extern "system" {
    fn GetLastError() -> u32;
}

#[link(name = "gdi32")]
extern "system" {
    fn ChoosePixelFormat(device: HDC, descriptor: *const PixelFormatDescriptor) -> c_int;
    fn SetPixelFormat(
        device: HDC,
        format: c_int,
        descriptor: *const PixelFormatDescriptor,
    ) -> c_int;
}

#[link(name = "opengl32")]
extern "system" {
    fn wglCreateContext(device: HDC) -> HGLRC;
    fn wglDeleteContext(context: HGLRC) -> c_int;
    fn wglMakeCurrent(device: HDC, context: HGLRC) -> c_int;
    fn wglSwapBuffers(device: HDC) -> c_int;
}

unsafe extern "system" fn window_proc(
    window: HWND,
    message: c_uint,
    w_param: WPARAM,
    l_param: LPARAM,
) -> LRESULT {
    match message {
        WM_CLOSE => 0,
        WM_DESTROY => {
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(window, message, w_param, l_param),
    }
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Translate a Win32 virtual-key code into the GLFW-compatible numeric key codes used
/// by the portable input layer (`headless::keys`).
fn virtual_key_to_key(vk: u32) -> Option<i32> {
    let code = match vk {
        0x08 => 259,        // Back
        0x09 => 258,        // Tab
        0x0D => 257,        // Return
        0x10 | 0xA0 => 340, // Shift / LShift
        0x11 | 0xA2 => 341, // Control / LControl
        0x12 | 0xA4 => 342, // Menu / LMenu
        0x13 => 284,        // Pause
        0x14 => 280,        // Capital
        0x1B => 256,        // Escape
        0x20 => 32,         // Space
        0x21 => 266,        // Prior / Page_Up
        0x22 => 267,        // Next / Page_Down
        0x23 => 269,        // End
        0x24 => 268,        // Home
        0x25 => 263,        // Left
        0x26 => 265,        // Up
        0x27 => 262,        // Right
        0x28 => 264,        // Down
        0x2C => 283,        // Snapshot / Print
        0x2D => 260,        // Insert
        0x2E => 261,        // Delete
        0x30..=0x39 | 0x41..=0x5A => vk as i32,
        0x5B => 343,                             // LWin
        0x5C => 347,                             // RWin
        0x70..=0x7B => 290 + (vk - 0x70) as i32, // F1..F12
        0x90 => 282,                             // Num_lock
        0xA1 => 344,                             // RShift
        0xA3 => 345,                             // RControl
        0xA5 => 346,                             // RMenu
        0xBA => 59,                              // OEM_1 ';'
        0xBB => 61,                              // OEM_PLUS '='
        0xBC => 44,                              // OEM_COMMA ','
        0xBD => 45,                              // OEM_MINUS '-'
        0xBE => 46,                              // OEM_PERIOD '.'
        0xBF => 47,                              // OEM_2 '/'
        0xC0 => 96,                              // OEM_3 '`'
        0xDB => 91,                              // OEM_4 '['
        0xDC => 92,                              // OEM_5 '\'
        0xDD => 93,                              // OEM_6 ']'
        0xDE => 39,                              // OEM_7 '\''
        _ => return None,
    };
    Some(code)
}

const WINDOW_OPEN: u8 = 0x01;
const WINDOW_CURSOR_CAPTURED: u8 = 0x02;
const WINDOW_CURSOR_HIDDEN: u8 = 0x04;
const WINDOW_FOCUSED: u8 = 0x08;

pub struct Win32Window {
    hwnd: HWND,
    title: String,
    size: [u32; 2],
    mouse_buttons_down: u32,
    flags: u8,
    virtual_cursor: (f64, f64),
    pending_events: Vec<InputEvent>,
}

impl Win32Window {
    const fn flag(&self, mask: u8) -> bool {
        (self.flags & mask) != 0
    }

    fn set_flag(&mut self, mask: u8, value: bool) {
        if value {
            self.flags |= mask;
        } else {
            self.flags &= !mask;
        }
    }
}

/// Computes outer window dimensions such that the client area is exactly `width Р вЂњРІР‚вЂќ height`.
///
/// The process has no DPI-awareness manifest, so Windows treats it as system-DPI aware
/// and `AdjustWindowRectEx` returns frame extents in the same coordinate space that
/// `CreateWindowExW` consumes. If per-monitor DPI awareness is added later, this call
/// must switch to `AdjustWindowRectExForDpi` with the target window's DPI.
fn outer_window_size(width: u32, height: u32) -> Result<(c_int, c_int), PlatformError> {
    let client_width = c_int::try_from(width).map_err(|_| PlatformError::InvalidConfig)?;
    let client_height = c_int::try_from(height).map_err(|_| PlatformError::InvalidConfig)?;
    let mut rect = Rect {
        left: 0,
        top: 0,
        right: client_width,
        bottom: client_height,
    };
    // SAFETY: `rect` is a live, writable RECT initialized to the desired client
    // rectangle; `AdjustWindowRectEx` only writes to it and does not retain the pointer.
    let ok = unsafe { AdjustWindowRectEx(&mut rect, WS_OVERLAPPEDWINDOW, 0, 0) };
    if ok == 0 {
        return Err(PlatformError::Backend(
            "Р РЋР С“Р В Р’В±Р В РЎвЂўР В РІвЂћвЂ“ AdjustWindowRectEx".into(),
        ));
    }
    outer_size_from_rect(&rect, client_width, client_height)
}

/// Converts an `AdjustWindowRectEx` result into checked outer dimensions. The Win32
/// result has a negative `top` for the caption, so extents are `right - left` and
/// `bottom - top`.
fn outer_size_from_rect(
    rect: &Rect,
    client_width: c_int,
    client_height: c_int,
) -> Result<(c_int, c_int), PlatformError> {
    let outer_width = rect
        .right
        .checked_sub(rect.left)
        .ok_or_else(|| PlatformError::Backend("AdjustWindowRectEx width overflow".into()))?;
    let outer_height = rect
        .bottom
        .checked_sub(rect.top)
        .ok_or_else(|| PlatformError::Backend("AdjustWindowRectEx height overflow".into()))?;
    // Never create a window smaller than the requested client area, even if a style
    // without decorations (or a custom window proc) yields a smaller outer rectangle.
    Ok((
        outer_width.max(client_width),
        outer_height.max(client_height),
    ))
}

/// Extracts the client size reported by `GetClientRect`, clamping non-positive extents
/// to 1 so the `Window::size()` contract always returns usable pixel dimensions.
fn client_size_from_rect(rect: &Rect) -> Result<[u32; 2], PlatformError> {
    let width = rect
        .right
        .checked_sub(rect.left)
        .ok_or_else(|| PlatformError::Backend("GetClientRect width overflow".into()))?
        .max(1);
    let height = rect
        .bottom
        .checked_sub(rect.top)
        .ok_or_else(|| PlatformError::Backend("GetClientRect height overflow".into()))?
        .max(1);
    let width = u32::try_from(width)
        .map_err(|_| PlatformError::Backend("GetClientRect invalid width".into()))?;
    let height = u32::try_from(height)
        .map_err(|_| PlatformError::Backend("GetClientRect invalid height".into()))?;
    Ok([width, height])
}

fn should_use_borderless(
    width: u32,
    height: u32,
    screen_width: c_int,
    screen_height: c_int,
) -> bool {
    screen_width > 0
        && screen_height > 0
        && i64::from(width) >= i64::from(screen_width)
        && i64::from(height) >= i64::from(screen_height)
}

impl Win32Window {
    pub fn create(title: &str, width: u32, height: u32) -> Result<Self, PlatformError> {
        if width == 0 || height == 0 {
            return Err(PlatformError::InvalidConfig);
        }
        // SAFETY: GetSystemMetrics reads immutable display metrics for the primary screen.
        let (screen_width, screen_height) =
            unsafe { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) };
        let borderless = should_use_borderless(width, height, screen_width, screen_height);
        let (style, x, y, outer_width, outer_height) = if borderless {
            (
                WS_POPUP | WS_VISIBLE,
                0,
                0,
                c_int::try_from(width).map_err(|_| PlatformError::InvalidConfig)?,
                c_int::try_from(height).map_err(|_| PlatformError::InvalidConfig)?,
            )
        } else {
            let (outer_width, outer_height) = outer_window_size(width, height)?;
            (
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                outer_width,
                outer_height,
            )
        };
        // SAFETY: `class_name` points to a live, NUL-terminated wide string for the
        // duration of the call; the window proc is a plain function conforming to WNDPROC.
        unsafe {
            let class_name = wide("3ToneWindow");
            let class = WndClassExW {
                size: std::mem::size_of::<WndClassExW>() as c_uint,
                style: CS_OWNDC,
                window_proc: Some(window_proc),
                cls_extra: 0,
                wnd_extra: 0,
                instance: ptr::null_mut(),
                icon: ptr::null_mut(),
                cursor: ptr::null_mut(),
                background: ptr::null_mut(),
                menu_name: ptr::null(),
                class_name: class_name.as_ptr(),
                small_icon: ptr::null_mut(),
            };
            if RegisterClassExW(&class) == 0 {
                // SAFETY: `GetLastError` reads thread-local error state; no pointers involved.
                let error = GetLastError();
                if error != ERROR_CLASS_ALREADY_EXISTS {
                    return Err(PlatformError::Backend(format!(
                        "Р РЋР С“Р В Р’В±Р В РЎвЂўР В РІвЂћвЂ“ RegisterClassExW: {error}"
                    )));
                }
            }
            let window_name = wide(title);
            let hwnd = CreateWindowExW(
                0,
                class_name.as_ptr(),
                window_name.as_ptr(),
                style,
                x,
                y,
                outer_width,
                outer_height,
                NativeHandle(ptr::null_mut()),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            );
            if hwnd.0.is_null() {
                return Err(PlatformError::Backend(
                    "Р РЋР С“Р В Р’В±Р В РЎвЂўР В РІвЂћвЂ“ CreateWindowExW".into(),
                ));
            }
            let mut client_rect = Rect::default();
            // SAFETY: `hwnd` was just created and is live; `client_rect` is a writable
            // RECT that `GetClientRect` fills with the actual client area.
            if GetClientRect(hwnd, &mut client_rect) == 0 {
                // SAFETY: `hwnd` is owned here and is not wrapped in `Self` (so `Drop`
                // will not run); destroy it before propagating the error.
                DestroyWindow(hwnd);
                return Err(PlatformError::Backend(
                    "Р РЋР С“Р В Р’В±Р В РЎвЂўР В РІвЂћвЂ“ GetClientRect".into(),
                ));
            }
            let size = match client_size_from_rect(&client_rect) {
                Ok(size) => size,
                Err(error) => {
                    // SAFETY: same ownership rule as above; release the window so the
                    // failure path does not leak an HWND.
                    DestroyWindow(hwnd);
                    return Err(error);
                }
            };
            ShowWindow(hwnd, 5);
            Ok(Self {
                hwnd,
                title: title.into(),
                size,
                mouse_buttons_down: 0,
                flags: WINDOW_OPEN,
                virtual_cursor: (0.0, 0.0),
                pending_events: Vec::new(),
            })
        }
    }
}

impl Window for Win32Window {
    fn title(&self) -> &str {
        &self.title
    }

    fn size(&self) -> [u32; 2] {
        self.size
    }

    fn is_open(&self) -> bool {
        self.flag(WINDOW_OPEN)
    }

    fn poll_events(&mut self) -> Result<Vec<InputEvent>, PlatformError> {
        let mut events = std::mem::take(&mut self.pending_events);
        self.sync_focus(&mut events);
        loop {
            let mut message = Msg {
                hwnd: NativeHandle(ptr::null_mut()),
                message: 0,
                w_param: 0,
                l_param: 0,
                time: 0,
                pt: Point { x: 0, y: 0 },
                l_private: 0,
            };
            // SAFETY: `message` is a valid, zeroed MSG; `PeekMessageW` writes only to it.
            let result = unsafe { PeekMessageW(&mut message, self.hwnd, 0, 0, PM_REMOVE) };
            if result == 0 {
                break;
            }
            self.handle_window_message(&message, &mut events);
            unsafe {
                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
        }
        Ok(events)
    }

    fn set_cursor_captured(&mut self, captured: bool) -> Result<(), PlatformError> {
        if captured == self.flag(WINDOW_CURSOR_CAPTURED) {
            return Ok(());
        }
        self.set_flag(WINDOW_CURSOR_CAPTURED, captured);
        if captured {
            let focused = self.is_foreground();
            self.set_flag(WINDOW_FOCUSED, focused);
            if focused {
                self.apply_capture_visual();
            }
        } else {
            self.release_capture_visual();
        }
        Ok(())
    }

    fn is_cursor_captured(&self) -> bool {
        self.flag(WINDOW_CURSOR_CAPTURED)
    }
}

impl Win32Window {
    fn is_foreground(&self) -> bool {
        // SAFETY: querying the foreground window is side-effect free; handles are
        // compared by value only.
        unsafe { GetForegroundWindow() == self.hwnd }
    }

    fn sync_focus(&mut self, events: &mut Vec<InputEvent>) {
        let focused = self.is_foreground();
        if focused == self.flag(WINDOW_FOCUSED) {
            return;
        }
        self.set_flag(WINDOW_FOCUSED, focused);
        events.push(InputEvent::Focused(focused));
        if focused {
            if self.flag(WINDOW_CURSOR_CAPTURED) {
                self.apply_capture_visual();
                events.append(&mut self.pending_events);
            }
        } else {
            self.mouse_buttons_down = 0;
            self.release_capture_visual();
        }
    }

    fn handle_window_message(&mut self, message: &Msg, events: &mut Vec<InputEvent>) {
        match message.message {
            WM_CLOSE | WM_DESTROY => self.set_flag(WINDOW_OPEN, false),
            WM_SETFOCUS => {
                self.set_flag(WINDOW_FOCUSED, true);
                events.push(InputEvent::Focused(true));
                if self.flag(WINDOW_CURSOR_CAPTURED) {
                    self.apply_capture_visual();
                    events.append(&mut self.pending_events);
                }
            }
            WM_KILLFOCUS => {
                self.set_flag(WINDOW_FOCUSED, false);
                self.mouse_buttons_down = 0;
                self.release_capture_visual();
                // SAFETY: release only our own capture.
                unsafe {
                    if GetCapture() == self.hwnd {
                        ReleaseCapture();
                    }
                }
                events.push(InputEvent::Focused(false));
            }
            WM_SIZE => {
                let width = (message.l_param as u32) & 0xFFFF;
                let height = ((message.l_param as u32) >> 16) & 0xFFFF;
                if width > 0 && height > 0 {
                    self.size = [width, height];
                    if self.flag(WINDOW_CURSOR_CAPTURED) && self.flag(WINDOW_FOCUSED) {
                        self.apply_capture_visual();
                        events.append(&mut self.pending_events);
                    }
                }
            }
            WM_KEYDOWN | WM_SYSKEYDOWN => {
                if let Some(code) = virtual_key_to_key(message.w_param as u32) {
                    events.push(InputEvent::Key {
                        code,
                        state: ButtonState::Pressed,
                    });
                }
            }
            WM_KEYUP | WM_SYSKEYUP => {
                if let Some(code) = virtual_key_to_key(message.w_param as u32) {
                    events.push(InputEvent::Key {
                        code,
                        state: ButtonState::Released,
                    });
                }
            }
            WM_LBUTTONDOWN => self.set_mouse_button(events, 0, true),
            WM_LBUTTONUP => self.set_mouse_button(events, 0, false),
            WM_RBUTTONDOWN => self.set_mouse_button(events, 1, true),
            WM_RBUTTONUP => self.set_mouse_button(events, 1, false),
            WM_MBUTTONDOWN => self.set_mouse_button(events, 2, true),
            WM_MBUTTONUP => self.set_mouse_button(events, 2, false),
            WM_MOUSEMOVE => {
                let packed = message.l_param as u32;
                let x = i32::from((packed & 0xFFFF) as u16 as i16);
                let y = i32::from((packed >> 16) as u16 as i16);
                if self.flag(WINDOW_CURSOR_CAPTURED) && self.flag(WINDOW_FOCUSED) {
                    if let Some(center) = self.client_center() {
                        let dx = x - center.0;
                        let dy = y - center.1;
                        if dx != 0 || dy != 0 {
                            self.virtual_cursor.0 += f64::from(dx);
                            self.virtual_cursor.1 += f64::from(dy);
                            events.push(InputEvent::Cursor {
                                x: self.virtual_cursor.0,
                                y: self.virtual_cursor.1,
                            });
                            self.warp_to_center();
                        }
                    }
                } else {
                    events.push(InputEvent::Cursor {
                        x: f64::from(x),
                        y: f64::from(y),
                    });
                }
            }
            WM_MOUSEWHEEL => {
                let delta = f32::from((message.w_param >> 16) as i16) / 120.0;
                events.push(InputEvent::Scroll {
                    x: 0.0,
                    y: f64::from(delta),
                });
            }
            _ => {}
        }
        // SAFETY: `message` is a valid MSG filled by `PeekMessageW`.
    }

    fn client_center(&self) -> Option<(i32, i32)> {
        let mut rect = Rect::default();
        // SAFETY: `self.hwnd` is live and `rect` is writable for the call.
        if unsafe { GetClientRect(self.hwnd, &mut rect) } == 0 {
            return None;
        }
        Some(((rect.left + rect.right) / 2, (rect.top + rect.bottom) / 2))
    }

    fn client_rect_screen(&self) -> Option<Rect> {
        let mut rect = Rect::default();
        // SAFETY: `self.hwnd` is live and `rect` is writable for the call.
        if unsafe { GetClientRect(self.hwnd, &mut rect) } == 0 {
            return None;
        }
        let mut top_left = Point {
            x: rect.left,
            y: rect.top,
        };
        let mut bottom_right = Point {
            x: rect.right,
            y: rect.bottom,
        };
        // SAFETY: both points are live and the window belongs to this thread.
        if unsafe { ClientToScreen(self.hwnd, &mut top_left) } == 0
            || unsafe { ClientToScreen(self.hwnd, &mut bottom_right) } == 0
        {
            return None;
        }
        Some(Rect {
            left: top_left.x,
            top: top_left.y,
            right: bottom_right.x,
            bottom: bottom_right.y,
        })
    }

    fn warp_to_center(&self) {
        let Some((cx, cy)) = self.client_center() else {
            return;
        };
        let mut point = Point { x: cx, y: cy };
        // SAFETY: `self.hwnd` is live and `point` is a valid writable POINT.
        if unsafe { ClientToScreen(self.hwnd, &mut point) } != 0 {
            // SAFETY: plain cursor warp; coordinates come from our client area.
            unsafe {
                SetCursorPos(point.x, point.y);
            }
        }
    }

    fn hide_cursor(&mut self) {
        if self.flag(WINDOW_CURSOR_HIDDEN) {
            return;
        }
        // SAFETY: ShowCursor affects only this thread's display counter. Loop until
        // the counter becomes negative so the cursor is actually hidden.
        unsafe {
            let mut guard = 0u32;
            while ShowCursor(0) >= 0 && guard < 32 {
                guard += 1;
            }
        }
        self.set_flag(WINDOW_CURSOR_HIDDEN, true);
    }

    fn show_cursor(&mut self) {
        if !self.flag(WINDOW_CURSOR_HIDDEN) {
            return;
        }
        // SAFETY: restore the display counter raised by `hide_cursor`.
        unsafe {
            let mut guard = 0u32;
            while ShowCursor(1) < 0 && guard < 32 {
                guard += 1;
            }
        }
        self.set_flag(WINDOW_CURSOR_HIDDEN, false);
    }

    fn apply_capture_visual(&mut self) {
        if let Some(rect) = self.client_rect_screen() {
            // SAFETY: `rect` is a valid screen rectangle for the lifetime of the call.
            unsafe {
                ClipCursor(&rect);
            }
        }
        if let Some((cx, cy)) = self.client_center() {
            self.virtual_cursor = (f64::from(cx), f64::from(cy));
            self.pending_events.push(InputEvent::Cursor {
                x: self.virtual_cursor.0,
                y: self.virtual_cursor.1,
            });
        }
        self.warp_to_center();
        self.hide_cursor();
    }

    fn release_capture_visual(&mut self) {
        // SAFETY: null removes any cursor clip owned by this process.
        unsafe {
            ClipCursor(ptr::null());
        }
        self.show_cursor();
    }

    fn set_mouse_button(&mut self, events: &mut Vec<InputEvent>, code: i32, pressed: bool) {
        let bit = 1u32 << code as u32;
        if pressed {
            self.mouse_buttons_down |= bit;
            // SAFETY: `self.hwnd` is a live window owned by this struct.
            unsafe {
                SetCapture(self.hwnd);
            }
            events.push(InputEvent::MouseButton {
                code,
                state: ButtonState::Pressed,
            });
        } else {
            self.mouse_buttons_down &= !bit;
            if self.mouse_buttons_down == 0 {
                // SAFETY: release only our own capture.
                unsafe {
                    if GetCapture() == self.hwnd {
                        ReleaseCapture();
                    }
                }
            }
            events.push(InputEvent::MouseButton {
                code,
                state: ButtonState::Released,
            });
        }
    }
}

impl Drop for Win32Window {
    fn drop(&mut self) {
        self.release_capture_visual();
        if !self.hwnd.0.is_null() {
            // SAFETY: `self.hwnd` was created by `CreateWindowExW` and is owned here.
            // Destroying an already-destroyed window is avoided by nulling the handle.
            unsafe {
                DestroyWindow(self.hwnd);
            }
            self.hwnd = NativeHandle(ptr::null_mut());
        }
    }
}

pub struct WglContext {
    window: HWND,
    device: HDC,
    context: HGLRC,
    gl: GlRenderer,
}

impl WglContext {
    fn create(window: &Win32Window) -> Result<Self, PlatformError> {
        // SAFETY: the window handle is owned by `window`, which outlives this context.
        // WGL requires an OWNDC class style, which `Win32Window::create` sets.
        unsafe {
            let device = GetDC(window.hwnd);
            if device.0.is_null() {
                return Err(PlatformError::Backend(
                    "Р РЋР С“Р В Р’В±Р В РЎвЂўР В РІвЂћвЂ“ GetDC".into(),
                ));
            }
            let descriptor = PixelFormatDescriptor {
                size: std::mem::size_of::<PixelFormatDescriptor>() as u16,
                version: 1,
                flags: PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER,
                pixel_type: PFD_TYPE_RGBA,
                color_bits: 32,
                red_bits: 0,
                red_shift: 0,
                green_bits: 0,
                green_shift: 0,
                blue_bits: 0,
                blue_shift: 0,
                alpha_bits: 8,
                alpha_shift: 0,
                accum_bits: 0,
                accum_red_bits: 0,
                accum_green_bits: 0,
                accum_blue_bits: 0,
                accum_alpha_bits: 0,
                depth_bits: 24,
                stencil_bits: 8,
                aux_buffers: 0,
                layer_type: PFD_MAIN_PLANE,
                reserved: 0,
                layer_mask: 0,
                visible_mask: 0,
                damage_mask: 0,
            };
            let format = ChoosePixelFormat(device, &descriptor);
            if format == 0 || SetPixelFormat(device, format, &descriptor) == 0 {
                ReleaseDC(window.hwnd, device);
                return Err(PlatformError::Backend(
                    "Р РЋР С“Р В Р’В±Р В РЎвЂўР В РІвЂћвЂ“ SetPixelFormat".into(),
                ));
            }
            let context = wglCreateContext(device);
            if context.0.is_null() {
                ReleaseDC(window.hwnd, device);
                return Err(PlatformError::Backend(
                    "Р РЋР С“Р В Р’В±Р В РЎвЂўР В РІвЂћвЂ“ wglCreateContext".into(),
                ));
            }
            if wglMakeCurrent(device, context) == 0 {
                wglDeleteContext(context);
                ReleaseDC(window.hwnd, device);
                return Err(PlatformError::Backend(
                    "Р РЋР С“Р В Р’В±Р В РЎвЂўР В РІвЂћвЂ“ wglMakeCurrent".into(),
                ));
            }
            initialize_context();
            Ok(Self {
                window: window.hwnd,
                device,
                context,
                gl: GlRenderer::new(),
            })
        }
    }
}

impl Renderer for WglContext {
    fn backend_info(&self) -> Option<String> {
        self.gl.backend_info()
    }

    fn begin_frame(&mut self, viewport: [u32; 2]) -> Result<(), String> {
        self.gl.begin_frame(viewport)
    }

    fn submit(&mut self, commands: &[DrawCommand]) -> Result<(), String> {
        self.gl.submit(commands)
    }

    fn end_frame(&mut self) -> Result<(), String> {
        self.gl.end_frame()
    }

    fn submit_ui(
        &mut self,
        list: &crate::ui_core::UiDrawList,
        atlases: &std::collections::BTreeMap<u32, TextureAsset>,
        viewport: [u32; 2],
    ) -> Result<(), String> {
        self.gl.submit_ui(list, atlases, viewport)
    }

    fn upload_mesh(&mut self, handle: ResourceHandle, mesh: &MeshAsset) -> Result<(), String> {
        self.gl.upload_mesh(handle, mesh)
    }

    fn upload_skinned_mesh(
        &mut self,
        handle: ResourceHandle,
        mesh: &MeshAsset,
        weights: &[crate::skinning::SkinWeights],
    ) -> Result<(), String> {
        self.gl.upload_skinned_mesh(handle, mesh, weights)
    }

    fn upload_skinned_palette(
        &mut self,
        handle: ResourceHandle,
        palette: &[crate::ga::Motor],
    ) -> Result<(), String> {
        self.gl.upload_skinned_palette(handle, palette)
    }

    fn update_skinned_palette(
        &mut self,
        handle: ResourceHandle,
        palette: &[crate::ga::Motor],
    ) -> Result<(), String> {
        self.gl.update_skinned_palette(handle, palette)
    }

    fn upload_texture(
        &mut self,
        handle: ResourceHandle,
        texture: &TextureAsset,
    ) -> Result<(), String> {
        self.gl.upload_texture(handle, texture)
    }

    fn upload_material(
        &mut self,
        handle: ResourceHandle,
        material: &Material,
    ) -> Result<(), String> {
        self.gl.upload_material(handle, material)
    }

    fn upload_render_target(
        &mut self,
        handle: ResourceHandle,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        self.gl.upload_render_target(handle, width, height)
    }

    fn upload_particle_batch(
        &mut self,
        handle: ResourceHandle,
        capacity: usize,
    ) -> Result<(), String> {
        self.gl.upload_particle_batch(handle, capacity)
    }

    fn update_particle_batch(
        &mut self,
        handle: ResourceHandle,
        particles: &[crate::particles::ParticleInstance],
    ) -> Result<(), String> {
        self.gl.update_particle_batch(handle, particles)
    }

    fn release_resource(&mut self, handle: ResourceHandle) -> Result<(), String> {
        self.gl.release_resource(handle)
    }

    fn release_all(&mut self) -> Result<(), String> {
        self.gl.release_all()
    }
}

impl GraphicsContext for WglContext {
    fn swap_buffers(&mut self) -> Result<(), PlatformError> {
        // SAFETY: `self.device` is the device associated with the current WGL context.
        let result = unsafe { wglSwapBuffers(self.device) };
        if result == 0 {
            Err(PlatformError::DeviceLost)
        } else {
            Ok(())
        }
    }

    fn read_pixels(&mut self, width: u32, height: u32) -> Result<Vec<u8>, String> {
        self.gl.read_pixels(width, height)
    }
}

impl Drop for WglContext {
    fn drop(&mut self) {
        // SAFETY: this is the sole owner of the WGL context and device created above.
        // Texture objects must be deleted while their context is still current.
        self.gl.delete_textures_for_drop();
        unsafe {
            wglMakeCurrent(NativeHandle(ptr::null_mut()), NativeHandle(ptr::null_mut()));
            wglDeleteContext(self.context);
            ReleaseDC(self.window, self.device);
        }
    }
}

pub struct Win32Platform;

impl Platform for Win32Platform {
    fn name(&self) -> &'static str {
        "win32"
    }

    fn create_window(
        &self,
        title: &str,
        width: u32,
        height: u32,
    ) -> Result<Box<dyn Window>, PlatformError> {
        Ok(Box::new(Win32Window::create(title, width, height)?))
    }

    fn create_render_target(
        &self,
        title: &str,
        width: u32,
        height: u32,
    ) -> Result<RenderTarget, PlatformError> {
        let window = Win32Window::create(title, width, height)?;
        let context = WglContext::create(&window)?;
        Ok((Box::new(window), Box::new(context)))
    }

    fn create_audio_output(
        &self,
        spec: AudioSpec,
        processor: Box<dyn AudioProcessor>,
    ) -> Result<Box<dyn AudioOutput>, PlatformError> {
        Ok(Box::new(WasapiOutput::new(spec, processor)?))
    }
}

pub fn create_graphics_context(window: &Win32Window) -> Result<WglContext, PlatformError> {
    WglContext::create(window)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_keys_map_to_portable_key_codes() {
        assert_eq!(virtual_key_to_key(0x41), Some(65)); // A
        assert_eq!(virtual_key_to_key(0x31), Some(49)); // 1
        assert_eq!(virtual_key_to_key(0x20), Some(32)); // Space
        assert_eq!(virtual_key_to_key(0x1B), Some(256)); // Escape
        assert_eq!(virtual_key_to_key(0x26), Some(265)); // Up
        assert_eq!(virtual_key_to_key(0xA0), Some(340)); // LShift
        assert_eq!(virtual_key_to_key(0x70), Some(290)); // F1
        assert_eq!(virtual_key_to_key(0x70 + 11), Some(301)); // F12
        assert_eq!(virtual_key_to_key(0x99), None);
    }

    #[test]
    fn outer_size_accounts_for_negative_caption_top() {
        // Typical AdjustWindowRectEx output for WS_OVERLAPPEDWINDOW: the caption extends
        // above the client origin, so `top` is negative and `bottom - top` is used.
        let rect = Rect {
            left: -8,
            top: -31,
            right: 1108,
            bottom: 751,
        };
        assert_eq!(outer_size_from_rect(&rect, 1100, 720), Ok((1116, 782)));
    }

    #[test]
    fn outer_size_never_shrinks_below_client_dimensions() {
        let rect = Rect {
            left: 0,
            top: 0,
            right: 99,
            bottom: 49,
        };
        assert_eq!(outer_size_from_rect(&rect, 100, 50), Ok((100, 50)));
    }

    #[test]
    fn outer_size_reports_checked_arithmetic_overflow() {
        let width_overflow = Rect {
            left: c_int::MIN,
            top: 0,
            right: 0,
            bottom: 10,
        };
        assert!(matches!(
            outer_size_from_rect(&width_overflow, 1, 1),
            Err(PlatformError::Backend(_))
        ));
        let height_overflow = Rect {
            left: 0,
            top: c_int::MIN,
            right: 10,
            bottom: 0,
        };
        assert!(matches!(
            outer_size_from_rect(&height_overflow, 1, 1),
            Err(PlatformError::Backend(_))
        ));
    }

    #[test]
    fn client_size_clamps_and_validates() {
        let normal = Rect {
            left: 0,
            top: 0,
            right: 1100,
            bottom: 720,
        };
        assert_eq!(client_size_from_rect(&normal), Ok([1100, 720]));

        let collapsed = Rect {
            left: 5,
            top: 7,
            right: 5,
            bottom: 3,
        };
        assert_eq!(client_size_from_rect(&collapsed), Ok([1, 1]));

        let inverted = Rect {
            left: c_int::MIN,
            top: 0,
            right: 0,
            bottom: 1,
        };
        assert!(matches!(
            client_size_from_rect(&inverted),
            Err(PlatformError::Backend(_))
        ));
    }

    #[test]
    fn outer_window_size_rejects_dimensions_outside_c_int() {
        assert!(matches!(
            outer_window_size(u32::MAX, 1),
            Err(PlatformError::InvalidConfig)
        ));
        assert!(matches!(
            outer_window_size(1, u32::MAX),
            Err(PlatformError::InvalidConfig)
        ));
    }

    #[test]
    fn outer_window_size_matches_adjust_window_rect_ex() {
        let (outer_width, outer_height) =
            outer_window_size(1100, 720).expect("AdjustWindowRectEx should succeed");
        assert!(outer_width >= 1100);
        assert!(outer_height >= 720);
        // The outer size must include frame/caption overhead on a standard window.
        assert!(outer_width > 1100);
        assert!(outer_height > 720);
    }

    #[test]
    fn borderless_is_used_when_requested_client_covers_the_screen() {
        assert!(should_use_borderless(1920, 1080, 1920, 1080));
        assert!(should_use_borderless(2560, 1440, 1920, 1080));
        assert!(!should_use_borderless(1280, 720, 1920, 1080));
        assert!(!should_use_borderless(1920, 1080, 0, 1080));
        assert!(!should_use_borderless(1920, 1080, -1, 1080));
    }
}
