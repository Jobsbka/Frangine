//! Hand-written X11 + GLX backend for Linux. No external crates: Xlib, GLX and OpenGL
//! symbols are declared here and resolved from `libX11` / `libGL` at link time.
//!
//! Unsafe is confined to this module and the shared OpenGL translation unit. All FFI
//! struct layouts and event offsets match the system X11 headers (LP64 Linux verified).

#![allow(
    unsafe_code,
    clippy::missing_safety_doc,
    clippy::upper_case_acronyms,
    clippy::unreadable_literal
)]

use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void, CString};
use std::ptr;
use std::sync::Arc;
use std::time::Duration;

use crate::assets::{MeshAsset, TextureAsset};
use crate::audio::AudioSpec;
use crate::audio_nodes::AudioProcessor;
use crate::input::{ButtonState, InputEvent};
use crate::platform::{
    AudioOutput, GraphicsContext, Platform, PlatformError, RenderTarget, Window,
};
use crate::platform_alsa::AlsaOutput;
use crate::platform_gl::{initialize_context, GlRenderer};
use crate::platform_time::PlatformTimeError;
use crate::render::{DrawCommand, Material, Renderer};
use crate::resource::ResourceHandle;

type XWindow = c_ulong;
type XColormap = c_ulong;
type XAtom = c_ulong;

const KEY_PRESS: c_int = 2;
const KEY_RELEASE: c_int = 3;
const BUTTON_PRESS: c_int = 4;
const BUTTON_RELEASE: c_int = 5;
const MOTION_NOTIFY: c_int = 6;
const FOCUS_IN: c_int = 9;
const FOCUS_OUT: c_int = 10;
const DESTROY_NOTIFY: c_int = 17;
const CONFIGURE_NOTIFY: c_int = 22;
const CLIENT_MESSAGE: c_int = 33;

/// EWMH `_NET_WM_STATE` client-message actions (see `ewmh.h`).
const NET_WM_STATE_REMOVE: c_long = 0;
const NET_WM_STATE_ADD: c_long = 1;
/// EWMH source indication for a normal application request.
const NET_WM_STATE_SOURCE_APPLICATION: c_long = 1;

const SUBSTRUCTURE_NOTIFY_MASK: c_long = 0x0008_0000;
const SUBSTRUCTURE_REDIRECT_MASK: c_long = 0x0010_0000;

const KEY_PRESS_MASK: c_long = 0x0000_0001;
const KEY_RELEASE_MASK: c_long = 0x0000_0002;
const BUTTON_PRESS_MASK: c_long = 0x0000_0004;
const BUTTON_RELEASE_MASK: c_long = 0x0000_0008;
const POINTER_MOTION_MASK: c_long = 0x0000_0040;
const STRUCTURE_NOTIFY_MASK: c_long = 0x0002_0000;
const FOCUS_CHANGE_MASK: c_long = 0x0020_0000;
const EVENT_MASK: c_long = KEY_PRESS_MASK
    | KEY_RELEASE_MASK
    | BUTTON_PRESS_MASK
    | BUTTON_RELEASE_MASK
    | POINTER_MOTION_MASK
    | STRUCTURE_NOTIFY_MASK
    | FOCUS_CHANGE_MASK;

const CW_BACK_PIXEL: c_ulong = 0x0002;
const CW_EVENT_MASK: c_ulong = 0x0800;
const CW_COLORMAP: c_ulong = 0x2000;
const INPUT_OUTPUT: c_uint = 1;
const ALLOC_NONE: c_int = 0;

const GLX_RGBA: c_int = 4;
const GLX_DOUBLEBUFFER: c_int = 5;
const GLX_DEPTH_SIZE: c_int = 12;
const GLX_ALPHA_SIZE: c_int = 11;
const NONE: c_int = 0;

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
struct XKeyEvent {
    kind: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut c_void,
    window: XWindow,
    root: XWindow,
    subwindow: XWindow,
    time: c_ulong,
    x: c_int,
    y: c_int,
    x_root: c_int,
    y_root: c_int,
    state: c_uint,
    keycode: c_uint,
    same_screen: c_int,
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
struct XButtonEvent {
    kind: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut c_void,
    window: XWindow,
    root: XWindow,
    subwindow: XWindow,
    time: c_ulong,
    x: c_int,
    y: c_int,
    x_root: c_int,
    y_root: c_int,
    state: c_uint,
    button: c_uint,
    same_screen: c_int,
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
struct XMotionEvent {
    kind: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut c_void,
    window: XWindow,
    root: XWindow,
    subwindow: XWindow,
    time: c_ulong,
    x: c_int,
    y: c_int,
    x_root: c_int,
    y_root: c_int,
    state: c_uint,
    is_hint: c_char,
    same_screen: c_int,
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
struct XConfigureEvent {
    kind: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut c_void,
    event: XWindow,
    window: XWindow,
    x: c_int,
    y: c_int,
    width: c_int,
    height: c_int,
    border_width: c_int,
    above: XWindow,
    override_redirect: c_int,
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
union ClientMessageData {
    b: [c_char; 20],
    s: [i16; 10],
    l: [c_long; 5],
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
struct XClientMessageEvent {
    kind: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut c_void,
    window: XWindow,
    message_type: XAtom,
    format: c_int,
    data: ClientMessageData,
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
struct XFocusChangeEvent {
    kind: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut c_void,
    window: XWindow,
    mode: c_int,
    detail: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
union XEvent {
    kind: c_int,
    key: XKeyEvent,
    button: XButtonEvent,
    motion: XMotionEvent,
    configure: XConfigureEvent,
    client: XClientMessageEvent,
    focus: XFocusChangeEvent,
    pad: [c_long; 24],
}

#[allow(dead_code)]
#[repr(C)]
struct XVisualInfo {
    visual: *mut c_void,
    visualid: c_ulong,
    screen: c_int,
    depth: c_int,
    class: c_int,
    red_mask: c_ulong,
    green_mask: c_ulong,
    blue_mask: c_ulong,
    colormap_size: c_int,
    bits_per_rgb: c_int,
}

#[allow(dead_code)]
#[repr(C)]
struct XSetWindowAttributes {
    background_pixmap: c_ulong,
    background_pixel: c_ulong,
    border_pixmap: c_ulong,
    border_pixel: c_ulong,
    bit_gravity: c_int,
    win_gravity: c_int,
    backing_store: c_int,
    backing_planes: c_ulong,
    backing_pixel: c_ulong,
    save_under: c_int,
    event_mask: c_long,
    do_not_propagate_mask: c_long,
    override_redirect: c_int,
    colormap: XColormap,
    cursor: c_ulong,
}

#[link(name = "X11")]
extern "C" {
    fn XOpenDisplay(name: *const c_char) -> *mut c_void;
    fn XCloseDisplay(display: *mut c_void) -> c_int;
    fn XDefaultScreen(display: *mut c_void) -> c_int;
    fn XRootWindow(display: *mut c_void, screen: c_int) -> XWindow;
    fn XBlackPixel(display: *mut c_void, screen: c_int) -> c_ulong;
    fn XCreateSimpleWindow(
        display: *mut c_void,
        parent: XWindow,
        x: c_int,
        y: c_int,
        width: c_uint,
        height: c_uint,
        border_width: c_uint,
        border: c_ulong,
        background: c_ulong,
    ) -> XWindow;
    fn XCreateColormap(
        display: *mut c_void,
        window: XWindow,
        visual: *mut c_void,
        alloc: c_int,
    ) -> XColormap;
    fn XFreeColormap(display: *mut c_void, colormap: XColormap) -> c_int;
    fn XCreateWindow(
        display: *mut c_void,
        parent: XWindow,
        x: c_int,
        y: c_int,
        width: c_uint,
        height: c_uint,
        border_width: c_uint,
        depth: c_int,
        class: c_uint,
        visual: *mut c_void,
        valuemask: c_ulong,
        attributes: *const XSetWindowAttributes,
    ) -> XWindow;
    fn XDestroyWindow(display: *mut c_void, window: XWindow) -> c_int;
    fn XMapWindow(display: *mut c_void, window: XWindow) -> c_int;
    fn XStoreName(display: *mut c_void, window: XWindow, name: *const c_char) -> c_int;
    fn XSelectInput(display: *mut c_void, window: XWindow, event_mask: c_long) -> c_int;
    fn XInternAtom(display: *mut c_void, name: *const c_char, only_if_exists: c_int) -> XAtom;
    fn XSetWMProtocols(
        display: *mut c_void,
        window: XWindow,
        protocols: *mut XAtom,
        count: c_int,
    ) -> c_int;
    fn XFlush(display: *mut c_void) -> c_int;
    fn XSendEvent(
        display: *mut c_void,
        window: XWindow,
        propagate: c_int,
        event_mask: c_long,
        event: *mut XEvent,
    ) -> c_int;
    fn XGetGeometry(
        display: *mut c_void,
        drawable: XWindow,
        root_return: *mut XWindow,
        x_return: *mut c_int,
        y_return: *mut c_int,
        width_return: *mut c_uint,
        height_return: *mut c_uint,
        border_width_return: *mut c_uint,
        depth_return: *mut c_uint,
    ) -> c_int;
    fn XPending(display: *mut c_void) -> c_int;
    fn XNextEvent(display: *mut c_void, event: *mut XEvent) -> c_int;
    fn XPeekEvent(display: *mut c_void, event: *mut XEvent) -> c_int;
    fn XLookupKeysym(event: *mut XKeyEvent, index: c_int) -> c_ulong;
    fn XFree(data: *mut c_void) -> c_int;
    fn XkbSetDetectableAutoRepeat(
        display: *mut c_void,
        detectable: c_int,
        supported_rtrn: *mut c_int,
    ) -> c_int;
}

#[link(name = "GL")]
extern "C" {
    fn glXChooseVisual(
        display: *mut c_void,
        screen: c_int,
        attrib_list: *const c_int,
    ) -> *mut XVisualInfo;
    fn glXCreateContext(
        display: *mut c_void,
        visual: *mut XVisualInfo,
        share_list: *mut c_void,
        direct: c_int,
    ) -> *mut c_void;
    fn glXMakeCurrent(display: *mut c_void, drawable: XWindow, context: *mut c_void) -> c_int;
    fn glXSwapBuffers(display: *mut c_void, drawable: XWindow);
    fn glXDestroyContext(display: *mut c_void, context: *mut c_void);
}

/// Xlib display connections are not thread-safe, but the host owns the window and
/// context together on one thread and only moves them as a unit. Wrapping the opaque
/// pointer makes the `Send` contract on the platform traits explicit.
struct DisplayHandle(*mut c_void);

unsafe impl Send for DisplayHandle {}
unsafe impl Sync for DisplayHandle {}

struct X11Connection {
    display: DisplayHandle,
}

impl X11Connection {
    fn open() -> Result<Self, PlatformError> {
        // SAFETY: `XOpenDisplay` returns a new connection or null for the default display.
        let display = unsafe { XOpenDisplay(ptr::null()) };
        if display.is_null() {
            return Err(PlatformError::Backend(
                "сбой XOpenDisplay: переменная DISPLAY задана?".into(),
            ));
        }
        // SAFETY: `display` is a live X11 connection and the out-pointer is writable.
        unsafe {
            let mut supported = 0;
            let _ = XkbSetDetectableAutoRepeat(display, 1, &mut supported);
        }
        Ok(Self {
            display: DisplayHandle(display),
        })
    }

    fn raw(&self) -> *mut c_void {
        self.display.0
    }
}

impl Drop for X11Connection {
    fn drop(&mut self) {
        // SAFETY: this is the sole owner of the connection opened above.
        unsafe {
            XCloseDisplay(self.display.0);
        }
    }
}

fn title_cstring(title: &str) -> Result<CString, PlatformError> {
    CString::new(title).map_err(|_| PlatformError::InvalidConfig)
}

fn configure_window(
    display: *mut c_void,
    window: XWindow,
    title: &str,
) -> Result<(XAtom, XAtom), PlatformError> {
    let c_title = title_cstring(title)?;
    // SAFETY: all pointers are valid for the duration of their calls; the window is live.
    unsafe {
        XStoreName(display, window, c_title.as_ptr());
        XSelectInput(display, window, EVENT_MASK);
        let wm_protocols = XInternAtom(display, b"WM_PROTOCOLS\0".as_ptr().cast::<c_char>(), 0);
        let wm_delete = XInternAtom(display, b"WM_DELETE_WINDOW\0".as_ptr().cast::<c_char>(), 0);
        if wm_protocols == 0 || wm_delete == 0 {
            return Err(PlatformError::Backend(
                "сбой XInternAtom(WM_PROTOCOLS/WM_DELETE_WINDOW)".into(),
            ));
        }
        let mut atom = wm_delete;
        XSetWMProtocols(display, window, &mut atom, 1);
        XMapWindow(display, window);
        XFlush(display);
        Ok((wm_protocols, wm_delete))
    }
}

/// Build the EWMH `_NET_WM_STATE` client message requesting or removing
/// `_NET_WM_STATE_FULLSCREEN` on `window`.
fn net_wm_state_event(
    display: *mut c_void,
    window: XWindow,
    state_atom: XAtom,
    fullscreen_atom: XAtom,
    fullscreen: bool,
) -> XEvent {
    let mut event = XEvent { pad: [0; 24] };
    event.client = XClientMessageEvent {
        kind: CLIENT_MESSAGE,
        serial: 0,
        send_event: 1,
        display,
        window,
        message_type: state_atom,
        format: 32,
        data: ClientMessageData {
            l: [
                if fullscreen {
                    NET_WM_STATE_ADD
                } else {
                    NET_WM_STATE_REMOVE
                },
                c_long::try_from(fullscreen_atom).unwrap_or(0),
                0,
                NET_WM_STATE_SOURCE_APPLICATION,
                0,
            ],
        },
    };
    event
}

pub struct X11Window {
    connection: Arc<X11Connection>,
    window: XWindow,
    colormap: Option<XColormap>,
    title: String,
    size: [u32; 2],
    open: bool,
    destroyed: bool,
    fullscreen: bool,
    wm_protocols: XAtom,
    wm_delete: XAtom,
}

impl X11Window {
    pub fn create(title: &str, width: u32, height: u32) -> Result<Self, PlatformError> {
        if width == 0 || height == 0 {
            return Err(PlatformError::InvalidConfig);
        }
        let connection = Arc::new(X11Connection::open()?);
        let display = connection.raw();
        // SAFETY: `display` is an open Xlib connection; all calls use valid handles.
        let window = unsafe {
            let screen = XDefaultScreen(display);
            let root = XRootWindow(display, screen);
            let black = XBlackPixel(display, screen);
            XCreateSimpleWindow(display, root, 0, 0, width, height, 0, black, black)
        };
        if window == 0 {
            return Err(PlatformError::Backend("сбой XCreateSimpleWindow".into()));
        }
        let (wm_protocols, wm_delete) = match configure_window(display, window, title) {
            Ok(atoms) => atoms,
            Err(error) => {
                // SAFETY: `window` was created above and is owned by this call path.
                unsafe {
                    XDestroyWindow(display, window);
                }
                return Err(error);
            }
        };
        Ok(Self {
            connection,
            window,
            colormap: None,
            title: title.into(),
            size: [width, height],
            open: true,
            destroyed: false,
            fullscreen: false,
            wm_protocols,
            wm_delete,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn create_glx(
        connection: Arc<X11Connection>,
        title: &str,
        width: u32,
        height: u32,
    ) -> Result<(Self, *mut XVisualInfo), PlatformError> {
        if width == 0 || height == 0 {
            return Err(PlatformError::InvalidConfig);
        }
        let display = connection.raw();
        // SAFETY: `display` is open; visuals and colormaps are owned by this function
        // until moved into the window or freed on the error path.
        let (window, colormap, visual_info) = unsafe {
            let screen = XDefaultScreen(display);
            let root = XRootWindow(display, screen);
            let mut visual_info = glXChooseVisual(
                display,
                screen,
                [
                    GLX_RGBA,
                    GLX_DOUBLEBUFFER,
                    GLX_DEPTH_SIZE,
                    24,
                    GLX_ALPHA_SIZE,
                    8,
                    NONE,
                ]
                .as_ptr(),
            );
            if visual_info.is_null() {
                visual_info = glXChooseVisual(
                    display,
                    screen,
                    [GLX_RGBA, GLX_DOUBLEBUFFER, GLX_DEPTH_SIZE, 16, NONE].as_ptr(),
                );
            }
            if visual_info.is_null() {
                return Err(PlatformError::Backend("сбой glXChooseVisual".into()));
            }
            let visual = (*visual_info).visual;
            let depth = (*visual_info).depth;
            let colormap = XCreateColormap(display, root, visual, ALLOC_NONE);
            if colormap == 0 {
                XFree(visual_info.cast());
                return Err(PlatformError::Backend("сбой XCreateColormap".into()));
            }
            let black = XBlackPixel(display, screen);
            let attributes = XSetWindowAttributes {
                background_pixmap: 0,
                background_pixel: black,
                border_pixmap: 0,
                border_pixel: black,
                bit_gravity: 0,
                win_gravity: 0,
                backing_store: 0,
                backing_planes: 0,
                backing_pixel: 0,
                save_under: 0,
                event_mask: EVENT_MASK,
                do_not_propagate_mask: 0,
                override_redirect: 0,
                colormap,
                cursor: 0,
            };
            let window = XCreateWindow(
                display,
                root,
                0,
                0,
                width,
                height,
                0,
                depth,
                INPUT_OUTPUT,
                visual,
                CW_BACK_PIXEL | CW_EVENT_MASK | CW_COLORMAP,
                &attributes,
            );
            if window == 0 {
                XFreeColormap(display, colormap);
                XFree(visual_info.cast());
                return Err(PlatformError::Backend("сбой XCreateWindow".into()));
            }
            (window, colormap, visual_info)
        };
        let (wm_protocols, wm_delete) = match configure_window(display, window, title) {
            Ok(atoms) => atoms,
            Err(error) => {
                // SAFETY: `colormap` and `visual_info` are owned by this call path.
                unsafe {
                    XDestroyWindow(display, window);
                    XFreeColormap(display, colormap);
                    XFree(visual_info.cast());
                }
                return Err(error);
            }
        };
        Ok((
            Self {
                connection,
                window,
                colormap: Some(colormap),
                title: title.into(),
                size: [width, height],
                open: true,
                destroyed: false,
                fullscreen: false,
                wm_protocols,
                wm_delete,
            },
            visual_info,
        ))
    }

    fn request_fullscreen_state(&mut self, fullscreen: bool) -> Result<(), PlatformError> {
        if fullscreen == self.fullscreen {
            return Ok(());
        }
        if self.destroyed || self.window == 0 {
            return Err(PlatformError::Backend("X11 window is destroyed".into()));
        }
        let display = self.connection.raw();
        // SAFETY: `display` and `self.window` are live handles owned by this window; the
        // atoms are interned on that connection and the client message is a stack value
        // valid for the duration of `XSendEvent`.
        let flushed = unsafe {
            let state_atom = XInternAtom(display, b"_NET_WM_STATE\0".as_ptr().cast::<c_char>(), 0);
            let fullscreen_atom = XInternAtom(
                display,
                b"_NET_WM_STATE_FULLSCREEN\0".as_ptr().cast::<c_char>(),
                0,
            );
            if state_atom == 0 || fullscreen_atom == 0 {
                return Err(PlatformError::Backend(
                    "сбой XInternAtom(_NET_WM_STATE/_NET_WM_STATE_FULLSCREEN)".into(),
                ));
            }
            let mut event = net_wm_state_event(
                display,
                self.window,
                state_atom,
                fullscreen_atom,
                fullscreen,
            );
            let root = XRootWindow(display, XDefaultScreen(display));
            let status = XSendEvent(
                display,
                root,
                0,
                SUBSTRUCTURE_REDIRECT_MASK | SUBSTRUCTURE_NOTIFY_MASK,
                &mut event,
            );
            if status == 0 {
                return Err(PlatformError::Backend(
                    "сбой XSendEvent(_NET_WM_STATE)".into(),
                ));
            }
            XFlush(display) != 0
        };
        if !flushed {
            return Err(PlatformError::Backend("сбой XFlush(_NET_WM_STATE)".into()));
        }
        self.fullscreen = fullscreen;
        Ok(())
    }

    fn poll_events_impl(&mut self) -> Result<Vec<InputEvent>, PlatformError> {
        let display = self.connection.raw();
        let mut events = Vec::new();
        loop {
            // SAFETY: `display` is an open connection; XPending only inspects its queue.
            if unsafe { XPending(display) } <= 0 {
                break;
            }
            let mut event = XEvent { pad: [0; 24] };
            // SAFETY: `event` is a valid out-pointer for XNextEvent; every union variant
            // read below matches the event type written by Xlib and the X11 ABI layouts.
            unsafe {
                XNextEvent(display, &mut event);
                match event.kind {
                    KEY_PRESS | KEY_RELEASE => {
                        let mut key = event.key;
                        if event.kind == KEY_RELEASE {
                            let mut next = XEvent { pad: [0; 24] };
                            let has_next =
                                XPending(display) > 0 && XPeekEvent(display, &mut next) == 0;
                            if has_next {
                                let next_kind = next.kind;
                                if next_kind == KEY_PRESS
                                    && is_x11_auto_repeat_pair(
                                        key_event_identity(&key),
                                        next_kind,
                                        key_event_identity(&next.key),
                                    )
                                {
                                    // Consume the synthetic KeyPress paired with an auto-repeat KeyRelease.
                                    let mut consumed = XEvent { pad: [0; 24] };
                                    XNextEvent(display, &mut consumed);
                                    continue;
                                }
                            }
                        }
                        if let Some(code) = keysym_to_key(XLookupKeysym(&mut key, 0)) {
                            events.push(InputEvent::Key {
                                code,
                                state: if event.kind == KEY_PRESS {
                                    ButtonState::Pressed
                                } else {
                                    ButtonState::Released
                                },
                            });
                        }
                    }
                    BUTTON_PRESS | BUTTON_RELEASE => {
                        let button = event.button;
                        let press = event.kind == BUTTON_PRESS;
                        match button.button {
                            4 if press => events.push(InputEvent::Scroll { x: 0.0, y: 1.0 }),
                            5 if press => events.push(InputEvent::Scroll { x: 0.0, y: -1.0 }),
                            6 if press => events.push(InputEvent::Scroll { x: -1.0, y: 0.0 }),
                            7 if press => events.push(InputEvent::Scroll { x: 1.0, y: 0.0 }),
                            1..=3 => events.push(InputEvent::MouseButton {
                                code: i32::try_from(button.button - 1).unwrap_or(0),
                                state: if press {
                                    ButtonState::Pressed
                                } else {
                                    ButtonState::Released
                                },
                            }),
                            8..=10 => events.push(InputEvent::MouseButton {
                                code: i32::try_from(button.button - 5).unwrap_or(0),
                                state: if press {
                                    ButtonState::Pressed
                                } else {
                                    ButtonState::Released
                                },
                            }),
                            _ => {}
                        }
                    }
                    MOTION_NOTIFY => {
                        let motion = event.motion;
                        events.push(InputEvent::Cursor {
                            x: f64::from(motion.x),
                            y: f64::from(motion.y),
                        });
                    }
                    FOCUS_IN => events.push(InputEvent::Focused(true)),
                    FOCUS_OUT => events.push(InputEvent::Focused(false)),
                    CONFIGURE_NOTIFY => {
                        let configure = event.configure;
                        if configure.width > 0 && configure.height > 0 {
                            self.size = [
                                u32::try_from(configure.width).unwrap_or(self.size[0]),
                                u32::try_from(configure.height).unwrap_or(self.size[1]),
                            ];
                        }
                    }
                    CLIENT_MESSAGE => {
                        let client = event.client;
                        if client.message_type == self.wm_protocols
                            && client.data.l[0] == self.wm_delete as c_long
                        {
                            self.open = false;
                        }
                    }
                    DESTROY_NOTIFY => {
                        self.destroyed = true;
                        self.open = false;
                    }
                    _ => {}
                }
            }
        }
        Ok(events)
    }
}

impl Window for X11Window {
    fn title(&self) -> &str {
        &self.title
    }

    fn size(&self) -> [u32; 2] {
        self.size
    }

    fn is_open(&self) -> bool {
        self.open
    }

    fn poll_events(&mut self) -> Result<Vec<InputEvent>, PlatformError> {
        self.poll_events_impl()
    }

    /// Request borderless fullscreen through EWMH `_NET_WM_STATE_FULLSCREEN`.
    ///
    /// The request is addressed to the root window for the window manager. The tracked
    /// state changes only after `XSendEvent` and `XFlush` succeed, so a failed request
    /// leaves [`Window::is_fullscreen`] unchanged. On a bare X server without an
    /// EWMH-compliant window manager the request is accepted at the protocol level but
    /// no visual mode change occurs.
    fn set_fullscreen(&mut self, fullscreen: bool) -> Result<(), PlatformError> {
        self.request_fullscreen_state(fullscreen)
    }

    fn is_fullscreen(&self) -> bool {
        self.fullscreen
    }
}

impl Drop for X11Window {
    fn drop(&mut self) {
        let display = self.connection.raw();
        // SAFETY: this owns the X window and colormap created above and destroys them once.
        unsafe {
            if !self.destroyed && self.window != 0 {
                XDestroyWindow(display, self.window);
            }
            if let Some(colormap) = self.colormap.take() {
                XFreeColormap(display, colormap);
            }
            XFlush(display);
        }
    }
}

#[repr(transparent)]
struct GlxHandle(*mut c_void);

// SAFETY: the GLX context is created on the host thread and owned by one GlxContext.
unsafe impl Send for GlxHandle {}

pub struct GlxContext {
    connection: Arc<X11Connection>,
    window: XWindow,
    context: GlxHandle,
    gl: GlRenderer,
}

impl GlxContext {
    fn create(window: &X11Window, visual_info: *mut XVisualInfo) -> Result<Self, PlatformError> {
        let display = window.connection.raw();
        // SAFETY: `visual_info` is owned by this call and freed after context creation.
        let context = unsafe {
            let mut context = glXCreateContext(display, visual_info, ptr::null_mut(), 1);
            if context.is_null() {
                context = glXCreateContext(display, visual_info, ptr::null_mut(), 0);
            }
            XFree(visual_info.cast());
            context
        };
        if context.is_null() {
            return Err(PlatformError::Backend("сбой glXCreateContext".into()));
        }
        // SAFETY: both the drawable and context belong to this connection.
        if unsafe { glXMakeCurrent(display, window.window, context) } == 0 {
            // SAFETY: context was created above and is not current.
            unsafe {
                glXDestroyContext(display, context);
            }
            return Err(PlatformError::Backend("сбой glXMakeCurrent".into()));
        }
        initialize_context();
        Ok(Self {
            connection: Arc::clone(&window.connection),
            window: window.window,
            context: GlxHandle(context),
            gl: GlRenderer::new(),
        })
    }
}

/// Convert an `XGetGeometry` status and drawable dimensions into the renderer
/// framebuffer size. Failed queries and zero-sized drawables report `[0, 0]` so callers
/// fall back to their logical viewport.
fn drawable_size_from_geometry(status: c_int, width: c_uint, height: c_uint) -> [u32; 2] {
    if status != 0 && width > 0 && height > 0 {
        [width, height]
    } else {
        [0, 0]
    }
}

impl Renderer for GlxContext {
    fn backend_info(&self) -> Option<String> {
        self.gl.backend_info()
    }

    fn framebuffer_size(&self) -> [u32; 2] {
        if self.window == 0 {
            return [0, 0];
        }
        let mut root: XWindow = 0;
        let mut x: c_int = 0;
        let mut y: c_int = 0;
        let mut width: c_uint = 0;
        let mut height: c_uint = 0;
        let mut border_width: c_uint = 0;
        let mut depth: c_uint = 0;
        // SAFETY: the display and GLX drawable belong to this live context; every
        // out-pointer refers to a distinct stack variable of the documented Xlib type.
        let status = unsafe {
            XGetGeometry(
                self.connection.raw(),
                self.window,
                &mut root,
                &mut x,
                &mut y,
                &mut width,
                &mut height,
                &mut border_width,
                &mut depth,
            )
        };
        drawable_size_from_geometry(status, width, height)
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

    fn update_skinned_mesh_vertices(
        &mut self,
        handle: ResourceHandle,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
    ) -> Result<(), String> {
        self.gl
            .update_skinned_mesh_vertices(handle, positions, normals)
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

impl GraphicsContext for GlxContext {
    fn swap_buffers(&mut self) -> Result<(), PlatformError> {
        // SAFETY: the GLX connection and drawable belong to this context and stay alive.
        unsafe {
            glXSwapBuffers(self.connection.raw(), self.window);
        }
        Ok(())
    }

    fn read_pixels(&mut self, width: u32, height: u32) -> Result<Vec<u8>, String> {
        self.gl.read_pixels(width, height)
    }
}

impl Drop for GlxContext {
    fn drop(&mut self) {
        self.gl.delete_textures_for_drop();
        // SAFETY: this is the sole owner of the GLX context created above.
        unsafe {
            glXMakeCurrent(self.connection.raw(), 0, ptr::null_mut());
            glXDestroyContext(self.connection.raw(), self.context.0);
        }
    }
}

/// Translate an X11 `KeySym` into the GLFW-compatible numeric key codes used by the
/// engine's portable input layer (`headless::keys`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct KeyEventIdentity {
    window: XWindow,
    keycode: c_uint,
    time: c_ulong,
}

fn key_event_identity(event: &XKeyEvent) -> KeyEventIdentity {
    KeyEventIdentity {
        window: event.window,
        keycode: event.keycode,
        time: event.time,
    }
}

fn is_x11_auto_repeat_pair(
    release: KeyEventIdentity,
    next_kind: c_int,
    next: KeyEventIdentity,
) -> bool {
    next_kind == KEY_PRESS
        && release.window == next.window
        && release.keycode == next.keycode
        && release.time == next.time
}

fn keysym_to_key(keysym: c_ulong) -> Option<i32> {
    let sym = u32::try_from(keysym).ok()?;
    if let Ok(byte) = u8::try_from(sym) {
        if (0x20..=0x7e).contains(&byte) {
            let key = if byte.is_ascii_lowercase() {
                byte.to_ascii_uppercase()
            } else {
                byte
            };
            return Some(i32::from(key));
        }
    }
    let key = match sym {
        0xff08 => 259,                                                     // BackSpace
        0xff09 => 258,                                                     // Tab
        0xff0d | 0xff8d => 257,                                            // Return / KP_Enter
        0xff13 => 284,                                                     // Pause
        0xff1b => 256,                                                     // Escape
        0xff50 => 268,                                                     // Home
        0xff51 => 263,                                                     // Left
        0xff52 => 265,                                                     // Up
        0xff53 => 262,                                                     // Right
        0xff54 => 264,                                                     // Down
        0xff55 => 266,                                                     // Prior / Page_Up
        0xff56 => 267,                                                     // Next / Page_Down
        0xff57 => 269,                                                     // End
        0xff61 => 283,                                                     // Print
        0xff63 => 260,                                                     // Insert
        0xff7f => 282,                                                     // Num_Lock
        0xffbe..=0xffc9 => 290 + i32::try_from(sym - 0xffbe).unwrap_or(0), // F1..F12
        0xffe1 => 340,                                                     // Shift_L
        0xffe2 => 344,                                                     // Shift_R
        0xffe3 => 341,                                                     // Control_L
        0xffe4 => 345,                                                     // Control_R
        0xffe5 => 280,                                                     // Caps_Lock
        0xffe9 => 342,                                                     // Alt_L
        0xffea => 346,                                                     // Alt_R
        0xffeb => 343,                                                     // Super_L
        0xffec => 347,                                                     // Super_R
        0xffff => 261,                                                     // Delete
        _ => return None,
    };
    Some(key)
}

/// Sleeps for `duration` using the portable `std::thread::sleep` fallback.
///
/// On Linux `thread::sleep` uses `clock_nanosleep` with nanosecond precision (actual
/// wake-up is typically tens of microseconds later due to scheduler latency). Zero is
/// a no-op; durations above [`crate::platform_time::MAX_SLEEP_DURATION`] are rejected
/// with [`PlatformTimeError::DurationTooLarge`]. No `unsafe` is involved.
pub(crate) fn sleep_precise(duration: Duration) -> Result<(), PlatformTimeError> {
    crate::platform_time::validate_sleep_duration(duration)?;
    if duration.is_zero() {
        return Ok(());
    }
    std::thread::sleep(duration);
    Ok(())
}

pub struct X11Platform;

impl Platform for X11Platform {
    fn name(&self) -> &'static str {
        "x11"
    }

    fn create_window(
        &self,
        title: &str,
        width: u32,
        height: u32,
    ) -> Result<Box<dyn Window>, PlatformError> {
        Ok(Box::new(X11Window::create(title, width, height)?))
    }

    fn create_render_target(
        &self,
        title: &str,
        width: u32,
        height: u32,
    ) -> Result<RenderTarget, PlatformError> {
        let connection = Arc::new(X11Connection::open()?);
        let (window, visual_info) =
            X11Window::create_glx(Arc::clone(&connection), title, width, height)?;
        let context = GlxContext::create(&window, visual_info)?;
        Ok((Box::new(window), Box::new(context)))
    }

    fn create_audio_output(
        &self,
        spec: AudioSpec,
        processor: Box<dyn AudioProcessor>,
    ) -> Result<Box<dyn AudioOutput>, PlatformError> {
        Ok(Box::new(AlsaOutput::new(spec, processor)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keysyms_map_to_portable_key_codes() {
        assert_eq!(keysym_to_key(0x61), Some(65)); // a -> A
        assert_eq!(keysym_to_key(0x41), Some(65)); // A -> A
        assert_eq!(keysym_to_key(0x31), Some(49)); // 1
        assert_eq!(keysym_to_key(0xff1b), Some(256)); // Escape
        assert_eq!(keysym_to_key(0xff52), Some(265)); // Up
        assert_eq!(keysym_to_key(0xffe1), Some(340)); // Left shift
        assert_eq!(keysym_to_key(0xffbe), Some(290)); // F1
        assert_eq!(keysym_to_key(0xffc8), Some(300)); // F11
        assert_eq!(keysym_to_key(0xffc8), Some(crate::headless::keys::F11));
        assert_eq!(keysym_to_key(0xffc9), Some(301)); // F12
        assert_eq!(keysym_to_key(0x1234), None);
    }

    #[test]
    fn fullscreen_client_message_requests_ewmh_state_add_and_remove() {
        let display = ptr::null_mut();
        let fullscreen = net_wm_state_event(display, 42, 100, 200, true);
        // SAFETY: the helper initializes the union through `client` and the test reads
        // that same variant.
        let client = unsafe { fullscreen.client };
        assert_eq!(client.kind, CLIENT_MESSAGE);
        assert_eq!(client.send_event, 1);
        assert_eq!(client.window, 42);
        assert_eq!(client.message_type, 100);
        assert_eq!(client.format, 32);
        // SAFETY: `format == 32` means the message payload is stored in `data.l`.
        let payload = unsafe { client.data.l };
        assert_eq!(payload[0], NET_WM_STATE_ADD);
        assert_eq!(payload[1], 200);
        assert_eq!(payload[2], 0);
        assert_eq!(payload[3], NET_WM_STATE_SOURCE_APPLICATION);
        assert_eq!(payload[4], 0);

        let windowed = net_wm_state_event(display, 42, 100, 200, false);
        // SAFETY: same union variant initialized above is read here.
        let client = unsafe { windowed.client };
        // SAFETY: same `data.l` payload contract for format 32.
        let payload = unsafe { client.data.l };
        assert_eq!(payload[0], NET_WM_STATE_REMOVE);
        assert_eq!(payload[1], 200);
    }

    #[test]
    fn drawable_size_geometry_validates_status_and_dimensions() {
        assert_eq!(drawable_size_from_geometry(1, 1920, 1080), [1920, 1080]);
        assert_eq!(drawable_size_from_geometry(0, 1920, 1080), [0, 0]);
        assert_eq!(drawable_size_from_geometry(1, 0, 1080), [0, 0]);
        assert_eq!(drawable_size_from_geometry(1, 1920, 0), [0, 0]);
        assert_eq!(drawable_size_from_geometry(1, 0, 0), [0, 0]);
    }

    #[test]
    fn x11_sleep_precise_validates_and_sleeps_short_interval() {
        assert_eq!(sleep_precise(Duration::ZERO), Ok(()));
        assert!(matches!(
            sleep_precise(crate::platform_time::MAX_SLEEP_DURATION + Duration::from_nanos(1)),
            Err(PlatformTimeError::DurationTooLarge { .. })
        ));
        let start = std::time::Instant::now();
        assert_eq!(sleep_precise(Duration::from_millis(2)), Ok(()));
        let elapsed = start.elapsed();
        assert!(elapsed >= Duration::from_millis(1));
        assert!(elapsed < Duration::from_secs(5));
    }

    #[test]
    fn auto_repeat_pair_requires_matching_press_identity() {
        let release = KeyEventIdentity {
            window: 10,
            keycode: 38,
            time: 1234,
        };
        let matching_press = KeyEventIdentity {
            window: 10,
            keycode: 38,
            time: 1234,
        };
        assert!(is_x11_auto_repeat_pair(release, KEY_PRESS, matching_press));
        assert!(!is_x11_auto_repeat_pair(
            release,
            KEY_RELEASE,
            matching_press
        ));
        assert!(!is_x11_auto_repeat_pair(
            release,
            KEY_PRESS,
            KeyEventIdentity {
                time: 9999,
                ..matching_press
            }
        ));
        assert!(!is_x11_auto_repeat_pair(
            release,
            KEY_PRESS,
            KeyEventIdentity {
                keycode: 39,
                ..matching_press
            }
        ));
    }
}
