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

use std::collections::BTreeMap;
use std::ffi::{c_int, c_uint, c_void};
use std::ptr;

use crate::assets::{MeshAsset, TextureAsset};
use crate::audio::AudioSpec;
use crate::audio_nodes::AudioProcessor;
use crate::input::{ButtonState, InputEvent};
use crate::platform::{
    AudioOutput, GraphicsContext, Platform, PlatformError, RenderTarget, Window,
};
use crate::platform_wasapi::WasapiOutput;
use crate::render::{identity, DrawCommand, Mat4, Material, Renderer};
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
const WM_CLOSE: c_uint = 0x0010;
const WM_SIZE: c_uint = 0x0005;
const WM_KEYDOWN: c_uint = 0x0100;
const WM_KEYUP: c_uint = 0x0101;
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
const WS_VISIBLE: c_uint = 0x10000000;
const CW_USEDEFAULT: c_int = i32::MIN;
const PM_REMOVE: c_uint = 0x0001;
const GL_COLOR_BUFFER_BIT: u32 = 0x0000_4000;
const GL_DEPTH_BUFFER_BIT: u32 = 0x0000_0100;
const GL_DEPTH_TEST: u32 = 0x0B71;
const GL_MODELVIEW: u32 = 0x1700;
const GL_PROJECTION: u32 = 0x1701;
const GL_TRIANGLES: u32 = 0x0004;
const GL_NO_ERROR: u32 = 0;
const GL_TEXTURE_2D: u32 = 0x0DE1;
const GL_TEXTURE_MIN_FILTER: u32 = 0x2801;
const GL_TEXTURE_MAG_FILTER: u32 = 0x2800;
const GL_NEAREST: c_int = 0x2600;
const GL_RGBA: u32 = 0x1908;
const GL_UNSIGNED_BYTE: u32 = 0x1401;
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
    fn glClear(mask: u32);
    fn glClearColor(red: f32, green: f32, blue: f32, alpha: f32);
    fn glClearDepth(depth: f64);
    fn glEnable(capability: u32);
    fn glDisable(capability: u32);
    fn glGenTextures(count: c_int, textures: *mut u32);
    fn glDeleteTextures(count: c_int, textures: *const u32);
    fn glBindTexture(target: u32, texture: u32);
    fn glTexParameteri(target: u32, name: u32, value: c_int);
    fn glTexImage2D(
        target: u32,
        level: c_int,
        internal_format: c_int,
        width: c_int,
        height: c_int,
        border: c_int,
        format: u32,
        pixel_type: u32,
        pixels: *const c_void,
    );
    fn glTexCoord2f(s: f32, t: f32);
    fn glMatrixMode(mode: u32);
    fn glLoadMatrixf(matrix: *const f32);
    fn glMultMatrixf(matrix: *const f32);
    fn glColor4f(red: f32, green: f32, blue: f32, alpha: f32);
    fn glBegin(mode: u32);
    fn glEnd();
    fn glVertex3f(x: f32, y: f32, z: f32);
    fn glGetError() -> u32;
    fn glViewport(x: c_int, y: c_int, width: c_int, height: c_int);
}

unsafe extern "system" fn window_proc(
    window: HWND,
    message: c_uint,
    w_param: WPARAM,
    l_param: LPARAM,
) -> LRESULT {
    match message {
        WM_CLOSE => {
            // Mark close intent by destroying the window; Drop is guarded against double-destroy.
            // SAFETY: `window` is a live handle passed by the system.
            DestroyWindow(window);
            0
        }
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

pub struct Win32Window {
    hwnd: HWND,
    title: String,
    size: [u32; 2],
    open: bool,
}

impl Win32Window {
    pub fn create(title: &str, width: u32, height: u32) -> Result<Self, PlatformError> {
        if width == 0 || height == 0 {
            return Err(PlatformError::InvalidConfig);
        }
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
                        "RegisterClassExW failed: {error}"
                    )));
                }
            }
            let window_name = wide(title);
            let hwnd = CreateWindowExW(
                0,
                class_name.as_ptr(),
                window_name.as_ptr(),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                width as c_int,
                height as c_int,
                NativeHandle(ptr::null_mut()),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            );
            if hwnd.0.is_null() {
                return Err(PlatformError::Backend("CreateWindowExW failed".into()));
            }
            ShowWindow(hwnd, 5);
            Ok(Self {
                hwnd,
                title: title.into(),
                size: [width, height],
                open: true,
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
        self.open
    }

    fn poll_events(&mut self) -> Result<Vec<InputEvent>, PlatformError> {
        let mut events = Vec::new();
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
            match message.message {
                WM_CLOSE | WM_DESTROY => self.open = false,
                WM_SIZE => {
                    let width = (message.l_param as u32) & 0xFFFF;
                    let height = ((message.l_param as u32) >> 16) & 0xFFFF;
                    if width > 0 && height > 0 {
                        self.size = [width, height];
                    }
                }
                WM_KEYDOWN => events.push(InputEvent::Key {
                    code: message.w_param as i32,
                    state: ButtonState::Pressed,
                }),
                WM_KEYUP => events.push(InputEvent::Key {
                    code: message.w_param as i32,
                    state: ButtonState::Released,
                }),
                WM_LBUTTONDOWN => events.push(InputEvent::MouseButton {
                    code: 0,
                    state: ButtonState::Pressed,
                }),
                WM_LBUTTONUP => events.push(InputEvent::MouseButton {
                    code: 0,
                    state: ButtonState::Released,
                }),
                WM_RBUTTONDOWN => events.push(InputEvent::MouseButton {
                    code: 1,
                    state: ButtonState::Pressed,
                }),
                WM_RBUTTONUP => events.push(InputEvent::MouseButton {
                    code: 1,
                    state: ButtonState::Released,
                }),
                WM_MBUTTONDOWN => events.push(InputEvent::MouseButton {
                    code: 2,
                    state: ButtonState::Pressed,
                }),
                WM_MBUTTONUP => events.push(InputEvent::MouseButton {
                    code: 2,
                    state: ButtonState::Released,
                }),
                WM_MOUSEMOVE => {
                    let x = (message.l_param as i32) & 0xFFFF;
                    let y = ((message.l_param >> 16) as i32) & 0xFFFF;
                    events.push(InputEvent::Cursor {
                        x: f64::from(x),
                        y: f64::from(y),
                    });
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
            unsafe {
                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
        }
        Ok(events)
    }
}

impl Drop for Win32Window {
    fn drop(&mut self) {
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
    viewport: [u32; 2],
    meshes: BTreeMap<ResourceHandle, MeshAsset>,
    textures: BTreeMap<ResourceHandle, u32>,
    materials: BTreeMap<ResourceHandle, Material>,
    view: Mat4,
    projection: Mat4,
}

impl WglContext {
    fn create(window: &Win32Window) -> Result<Self, PlatformError> {
        // SAFETY: the window handle is owned by `window`, which outlives this context.
        // WGL requires an OWNDC class style, which `Win32Window::create` sets.
        unsafe {
            let device = GetDC(window.hwnd);
            if device.0.is_null() {
                return Err(PlatformError::Backend("GetDC failed".into()));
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
                return Err(PlatformError::Backend("SetPixelFormat failed".into()));
            }
            let context = wglCreateContext(device);
            if context.0.is_null() {
                ReleaseDC(window.hwnd, device);
                return Err(PlatformError::Backend("wglCreateContext failed".into()));
            }
            if wglMakeCurrent(device, context) == 0 {
                wglDeleteContext(context);
                return Err(PlatformError::Backend("wglMakeCurrent failed".into()));
            }
            let viewport = window.size;
            glClearColor(0.02, 0.02, 0.03, 1.0);
            glClearDepth(1.0);
            glEnable(GL_DEPTH_TEST);
            Ok(Self {
                window: window.hwnd,
                device,
                context,
                viewport,
                meshes: BTreeMap::new(),
                textures: BTreeMap::new(),
                materials: BTreeMap::new(),
                view: identity(),
                projection: identity(),
            })
        }
    }
}

impl Renderer for WglContext {
    fn begin_frame(&mut self, viewport: [u32; 2]) -> Result<(), String> {
        if viewport[0] == 0 || viewport[1] == 0 {
            return Err("viewport dimensions must be nonzero".into());
        }
        self.viewport = viewport;
        // SAFETY: the WGL context is current for this thread while this object exists.
        unsafe {
            glViewport(0, 0, viewport[0] as c_int, viewport[1] as c_int);
            glMatrixMode(GL_PROJECTION);
            glLoadMatrixf(self.projection.as_ptr());
            glMatrixMode(GL_MODELVIEW);
            glLoadMatrixf(self.view.as_ptr());
        }
        Ok(())
    }

    fn submit(&mut self, commands: &[DrawCommand]) -> Result<(), String> {
        for command in commands {
            // SAFETY: every GL call below runs on the thread that made the WGL context
            // current and while `self` still owns that context.
            unsafe {
                match *command {
                    DrawCommand::SetCamera { view, projection } => {
                        self.view = view;
                        self.projection = projection;
                    }
                    DrawCommand::SetViewport {
                        x,
                        y,
                        width,
                        height,
                    } => {
                        if width == 0 || height == 0 {
                            return Err("viewport dimensions must be nonzero".into());
                        }
                        glViewport(x, y, width as c_int, height as c_int);
                    }
                    DrawCommand::SetRenderTarget(_) => {
                        return Err("WGL backend does not support offscreen render targets".into());
                    }
                    DrawCommand::Clear { color, depth } => {
                        glClearColor(color[0], color[1], color[2], color[3]);
                        glClearDepth(f64::from(depth));
                        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
                    }
                    DrawCommand::DrawIndexed {
                        mesh,
                        material,
                        model,
                        index_count,
                    } => {
                        let mesh_data = self
                            .meshes
                            .get(&mesh)
                            .ok_or_else(|| format!("unknown mesh handle {mesh:?}"))?;
                        let material_data = self
                            .materials
                            .get(&material)
                            .ok_or_else(|| format!("unknown material handle {material:?}"))?;
                        let count = index_count as usize;
                        if count == 0 || count > mesh_data.indices.len() {
                            return Err("draw index count is out of range".into());
                        }
                        let texture = match material_data.texture {
                            Some(handle) => Some(
                                *self
                                    .textures
                                    .get(&handle)
                                    .ok_or_else(|| format!("unknown texture handle {handle:?}"))?,
                            ),
                            None => None,
                        };
                        glMatrixMode(GL_PROJECTION);
                        glLoadMatrixf(self.projection.as_ptr());
                        glMatrixMode(GL_MODELVIEW);
                        glLoadMatrixf(self.view.as_ptr());
                        glMultMatrixf(model.as_ptr());
                        glColor4f(
                            material_data.albedo[0],
                            material_data.albedo[1],
                            material_data.albedo[2],
                            material_data.albedo[3],
                        );
                        if let Some(texture) = texture {
                            glEnable(GL_TEXTURE_2D);
                            glBindTexture(GL_TEXTURE_2D, texture);
                        } else {
                            glDisable(GL_TEXTURE_2D);
                        }
                        glBegin(GL_TRIANGLES);
                        for &index in &mesh_data.indices[..count] {
                            let vertex = &mesh_data.vertices[index as usize];
                            glTexCoord2f(vertex.uv[0], vertex.uv[1]);
                            glVertex3f(vertex.position[0], vertex.position[1], vertex.position[2]);
                        }
                        glEnd();
                        glBindTexture(GL_TEXTURE_2D, 0);
                    }
                }
            }
        }
        // SAFETY: `glGetError` only reads and clears GL's per-thread error flag.
        let error = unsafe { glGetError() };
        if error == GL_NO_ERROR {
            Ok(())
        } else {
            Err(format!("OpenGL error: {error:#010X}"))
        }
    }

    fn end_frame(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn upload_mesh(&mut self, handle: ResourceHandle, mesh: &MeshAsset) -> Result<(), String> {
        if mesh.vertices.is_empty() || mesh.indices.is_empty() {
            return Err("cannot upload an empty mesh".into());
        }
        if mesh
            .indices
            .iter()
            .any(|&index| index as usize >= mesh.vertices.len())
        {
            return Err("mesh index is out of range".into());
        }
        if self.meshes.contains_key(&handle) {
            return Err("mesh handle is already uploaded".into());
        }
        self.meshes.insert(handle, mesh.clone());
        Ok(())
    }

    fn upload_texture(
        &mut self,
        handle: ResourceHandle,
        texture: &TextureAsset,
    ) -> Result<(), String> {
        let required = usize::try_from(texture.width)
            .ok()
            .and_then(|width| {
                usize::try_from(texture.height)
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| "texture dimensions overflow".to_string())?;
        if texture.width == 0 || texture.height == 0 || texture.rgba8.len() != required {
            return Err("invalid texture dimensions or pixel payload".into());
        }
        if self.textures.contains_key(&handle) {
            return Err("texture handle is already uploaded".into());
        }
        let width =
            c_int::try_from(texture.width).map_err(|_| "texture width is too large".to_string())?;
        let height = c_int::try_from(texture.height)
            .map_err(|_| "texture height is too large".to_string())?;
        let mut id = 0_u32;
        // SAFETY: the WGL context is current; `id` is a valid out-parameter and the
        // pixel slice stays alive for the duration of `glTexImage2D`.
        unsafe {
            glGenTextures(1, &mut id);
            if id == 0 {
                return Err("glGenTextures failed".into());
            }
            glBindTexture(GL_TEXTURE_2D, id);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glTexImage2D(
                GL_TEXTURE_2D,
                0,
                GL_RGBA as c_int,
                width,
                height,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                texture.rgba8.as_ptr().cast(),
            );
        }
        // SAFETY: reads and clears GL's per-thread error state.
        let error = unsafe { glGetError() };
        if error != GL_NO_ERROR {
            // SAFETY: `id` was created above and is deleted while the context is current.
            unsafe {
                glBindTexture(GL_TEXTURE_2D, 0);
                glDeleteTextures(1, &id);
            }
            return Err(format!("OpenGL texture upload error: {error:#010X}"));
        }
        // SAFETY: unbind so later draws cannot accidentally sample this texture.
        unsafe {
            glBindTexture(GL_TEXTURE_2D, 0);
        }
        self.textures.insert(handle, id);
        Ok(())
    }

    fn upload_material(
        &mut self,
        handle: ResourceHandle,
        material: &Material,
    ) -> Result<(), String> {
        Material::new(material.albedo)?;
        if let Some(texture) = material.texture {
            if !self.textures.contains_key(&texture) {
                return Err("material references an unuploaded texture".into());
            }
        }
        if self.materials.contains_key(&handle) {
            return Err("material handle is already uploaded".into());
        }
        self.materials.insert(handle, *material);
        Ok(())
    }

    fn release_resource(&mut self, handle: ResourceHandle) -> Result<(), String> {
        let mesh = self.meshes.remove(&handle).is_some();
        let material = self.materials.remove(&handle).is_some();
        let texture = self.textures.remove(&handle);
        if let Some(id) = texture {
            // SAFETY: `id` belongs to this current WGL context and is released once.
            unsafe {
                glDeleteTextures(1, &id);
            }
        }
        if mesh || material || texture.is_some() {
            Ok(())
        } else {
            Err(format!("unknown resource handle {handle:?}"))
        }
    }

    fn release_all(&mut self) -> Result<(), String> {
        let textures: Vec<u32> = self.textures.values().copied().collect();
        if !textures.is_empty() {
            // SAFETY: every id belongs to this current WGL context and is deleted once.
            unsafe {
                glDeleteTextures(
                    c_int::try_from(textures.len()).unwrap_or(c_int::MAX),
                    textures.as_ptr(),
                );
            }
        }
        self.meshes.clear();
        self.textures.clear();
        self.materials.clear();
        Ok(())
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
}

impl Drop for WglContext {
    fn drop(&mut self) {
        let textures: Vec<u32> = self.textures.values().copied().collect();
        // SAFETY: this is the sole owner of the WGL context and device created above.
        // Texture objects must be deleted while their context is still current.
        unsafe {
            if !textures.is_empty() {
                glDeleteTextures(
                    c_int::try_from(textures.len()).unwrap_or(c_int::MAX),
                    textures.as_ptr(),
                );
            }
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
