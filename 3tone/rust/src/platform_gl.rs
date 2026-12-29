//! Shared OpenGL renderer used by native window-system backends.
//!
//! The module owns the OpenGL command translation and resource lifetime. Draws use the
//! GLSL 120 standard material shader programs when the context provides the required
//! entry points and the programs compile and link; otherwise the renderer transparently
//! falls back to the legacy fixed-function pipeline. Each platform backend owns the native
//! context and keeps it current around calls into this renderer. Unsafe FFI is confined
//! here and in the platform adapters.

#![allow(
    unsafe_code,
    clippy::missing_safety_doc,
    clippy::upper_case_acronyms,
    clippy::unreadable_literal
)]

use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_void};
use std::ptr;

use crate::assets::{MeshAsset, TextureAsset};
use crate::render::{identity, DrawCommand, Mat4, Material, Renderer};
use crate::resource::ResourceHandle;
use crate::shader::{standard_material_shader, standard_material_shader_lit, ShaderProgram};
use crate::ui_core::{ClipRect, Color, UiBatch, UiDrawList, UiShader, UiVertex};

const GL_COLOR_BUFFER_BIT: u32 = 0x0000_4000;
const GL_DEPTH_BUFFER_BIT: u32 = 0x0000_0100;
const GL_DEPTH_TEST: u32 = 0x0B71;
const GL_CULL_FACE: u32 = 0x0B44;
const GL_BLEND: u32 = 0x0BE2;
const GL_SCISSOR_TEST: u32 = 0x0C11;
const GL_ONE: u32 = 1;
const GL_ONE_MINUS_SRC_ALPHA: u32 = 0x0303;
const GL_MODELVIEW: u32 = 0x1700;
const GL_PROJECTION: u32 = 0x1701;
const GL_TRIANGLES: u32 = 0x0004;
const GL_NO_ERROR: u32 = 0;
const GL_TEXTURE_2D: u32 = 0x0DE1;
const GL_TEXTURE_MIN_FILTER: u32 = 0x2801;
const GL_TEXTURE_MAG_FILTER: u32 = 0x2800;
const GL_TEXTURE_WRAP_S: u32 = 0x2802;
const GL_TEXTURE_WRAP_T: u32 = 0x2803;
const GL_NEAREST: c_int = 0x2600;
const GL_LINEAR: c_int = 0x2601;
const GL_CLAMP_TO_EDGE: c_int = 0x812F;
const GL_RGBA: u32 = 0x1908;
const GL_UNSIGNED_BYTE: u32 = 0x1401;
const GL_FRAMEBUFFER: u32 = 0x8D40;
const GL_RENDERBUFFER: u32 = 0x8D41;
const GL_COLOR_ATTACHMENT0: u32 = 0x8CE0;
const GL_DEPTH_ATTACHMENT: u32 = 0x8D00;
const GL_DEPTH_COMPONENT24: u32 = 0x81A6;
const GL_FRAMEBUFFER_COMPLETE: u32 = 0x8CD5;
const GL_FRAGMENT_SHADER: u32 = 0x8B30;
const GL_VERTEX_SHADER: u32 = 0x8B31;
const GL_COMPILE_STATUS: u32 = 0x8B81;
const GL_LINK_STATUS: u32 = 0x8B82;
const GL_FLOAT: u32 = 0x1406;
const GL_UNSIGNED_INT: u32 = 0x1405;
/// Default directional light direction: `normalize([1, 1, 1])`.
const DEFAULT_LIGHT_DIR: [f32; 3] = [0.577_350_3, 0.577_350_3, 0.577_350_3];
/// Default directional light colour (white).
const DEFAULT_LIGHT_COLOR: [f32; 3] = [1.0, 1.0, 1.0];
/// Default ambient term so unlit sides remain visible.
const DEFAULT_AMBIENT: [f32; 3] = [0.15, 0.15, 0.15];

#[cfg(target_os = "windows")]
#[link(name = "opengl32")]
extern "system" {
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
    fn glScissor(x: c_int, y: c_int, width: c_int, height: c_int);
    fn glBlendFunc(source: u32, destination: u32);
    fn glReadPixels(
        x: c_int,
        y: c_int,
        width: c_int,
        height: c_int,
        format: u32,
        pixel_type: u32,
        pixels: *mut c_void,
    );
    fn wglGetProcAddress(name: *const std::ffi::c_char) -> *const c_void;
}

#[cfg(target_os = "linux")]
#[link(name = "GL")]
extern "C" {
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
    fn glScissor(x: c_int, y: c_int, width: c_int, height: c_int);
    fn glBlendFunc(source: u32, destination: u32);
    fn glReadPixels(
        x: c_int,
        y: c_int,
        width: c_int,
        height: c_int,
        format: u32,
        pixel_type: u32,
        pixels: *mut c_void,
    );
    fn glXGetProcAddressARB(name: *const u8) -> *const c_void;
}

fn load_symbol(name: &[u8]) -> *const c_void {
    // SAFETY: `name` is NUL-terminated and the owning OpenGL context is current.
    unsafe {
        #[cfg(target_os = "windows")]
        {
            wglGetProcAddress(name.as_ptr().cast::<std::ffi::c_char>())
        }
        #[cfg(target_os = "linux")]
        {
            glXGetProcAddressARB(name.as_ptr())
        }
    }
}

macro_rules! load_proc {
    ($name:literal, $ty:ty) => {{
        let pointer = load_symbol(concat!($name, "\0").as_bytes());
        let address = pointer as usize;
        // `wglGetProcAddress` may report failure with small sentinel values (1, 2, 3, -1)
        // instead of a null pointer; treating them as missing keeps probing safe.
        if pointer.is_null() || address <= 3 || address == usize::MAX {
            return None;
        }
        // SAFETY: OpenGL entry points for these names have the declared signatures.
        unsafe { std::mem::transmute::<*const c_void, $ty>(pointer) }
    }};
}

/// Framebuffer-object entry points resolved through the platform GL proc loader.
/// These are core in OpenGL 3.0 and shipped as the widely available FBO extension on
/// older compatibility contexts; `load` returns `None` when the driver lacks them.
#[derive(Clone, Copy)]
struct FboApi {
    gen_framebuffers: unsafe extern "system" fn(c_int, *mut u32),
    delete_framebuffers: unsafe extern "system" fn(c_int, *const u32),
    bind_framebuffer: unsafe extern "system" fn(u32, u32),
    framebuffer_texture_2d: unsafe extern "system" fn(u32, u32, u32, u32, c_int),
    check_framebuffer_status: unsafe extern "system" fn(u32) -> u32,
    gen_renderbuffers: unsafe extern "system" fn(c_int, *mut u32),
    delete_renderbuffers: unsafe extern "system" fn(c_int, *const u32),
    bind_renderbuffer: unsafe extern "system" fn(u32, u32),
    renderbuffer_storage: unsafe extern "system" fn(u32, u32, c_int, c_int),
    framebuffer_renderbuffer: unsafe extern "system" fn(u32, u32, u32, u32),
}

impl FboApi {
    fn load() -> Option<Self> {
        Some(Self {
            gen_framebuffers: load_proc!(
                "glGenFramebuffers",
                unsafe extern "system" fn(c_int, *mut u32)
            ),
            delete_framebuffers: load_proc!(
                "glDeleteFramebuffers",
                unsafe extern "system" fn(c_int, *const u32)
            ),
            bind_framebuffer: load_proc!("glBindFramebuffer", unsafe extern "system" fn(u32, u32)),
            framebuffer_texture_2d: load_proc!(
                "glFramebufferTexture2D",
                unsafe extern "system" fn(u32, u32, u32, u32, c_int)
            ),
            check_framebuffer_status: load_proc!(
                "glCheckFramebufferStatus",
                unsafe extern "system" fn(u32) -> u32
            ),
            gen_renderbuffers: load_proc!(
                "glGenRenderbuffers",
                unsafe extern "system" fn(c_int, *mut u32)
            ),
            delete_renderbuffers: load_proc!(
                "glDeleteRenderbuffers",
                unsafe extern "system" fn(c_int, *const u32)
            ),
            bind_renderbuffer: load_proc!(
                "glBindRenderbuffer",
                unsafe extern "system" fn(u32, u32)
            ),
            renderbuffer_storage: load_proc!(
                "glRenderbufferStorage",
                unsafe extern "system" fn(u32, u32, c_int, c_int)
            ),
            framebuffer_renderbuffer: load_proc!(
                "glFramebufferRenderbuffer",
                unsafe extern "system" fn(u32, u32, u32, u32)
            ),
        })
    }
}

/// OpenGL 2.0 shader entry points resolved through the platform GL proc loader.
/// `load` returns `None` when any required function is absent so the renderer can keep
/// using the fixed-function path.
#[derive(Clone, Copy)]
struct ShaderApi {
    create_shader: unsafe extern "system" fn(u32) -> u32,
    shader_source: unsafe extern "system" fn(u32, c_int, *const *const c_char, *const c_int),
    compile_shader: unsafe extern "system" fn(u32),
    get_shader_iv: unsafe extern "system" fn(u32, u32, *mut c_int),
    get_shader_info_log: unsafe extern "system" fn(u32, c_int, *mut c_int, *mut c_char),
    delete_shader: unsafe extern "system" fn(u32),
    create_program: unsafe extern "system" fn() -> u32,
    attach_shader: unsafe extern "system" fn(u32, u32),
    link_program: unsafe extern "system" fn(u32),
    get_program_iv: unsafe extern "system" fn(u32, u32, *mut c_int),
    get_program_info_log: unsafe extern "system" fn(u32, c_int, *mut c_int, *mut c_char),
    delete_program: unsafe extern "system" fn(u32),
    use_program: unsafe extern "system" fn(u32),
    get_uniform_location: unsafe extern "system" fn(u32, *const c_char) -> c_int,
    get_attrib_location: unsafe extern "system" fn(u32, *const c_char) -> c_int,
    uniform_matrix_4fv: unsafe extern "system" fn(c_int, c_int, u8, *const f32),
    uniform_4f: unsafe extern "system" fn(c_int, f32, f32, f32, f32),
    uniform_3f: unsafe extern "system" fn(c_int, f32, f32, f32),
    uniform_2f: unsafe extern "system" fn(c_int, f32, f32),
    uniform_1i: unsafe extern "system" fn(c_int, c_int),
    vertex_attrib_pointer: unsafe extern "system" fn(u32, c_int, u32, u8, c_int, *const c_void),
    enable_vertex_attrib_array: unsafe extern "system" fn(u32),
    disable_vertex_attrib_array: unsafe extern "system" fn(u32),
    draw_elements: unsafe extern "system" fn(u32, c_int, u32, *const c_void),
}

impl ShaderApi {
    fn load() -> Option<Self> {
        Some(Self {
            create_shader: load_proc!("glCreateShader", unsafe extern "system" fn(u32) -> u32),
            shader_source: load_proc!(
                "glShaderSource",
                unsafe extern "system" fn(u32, c_int, *const *const c_char, *const c_int)
            ),
            compile_shader: load_proc!("glCompileShader", unsafe extern "system" fn(u32)),
            get_shader_iv: load_proc!(
                "glGetShaderiv",
                unsafe extern "system" fn(u32, u32, *mut c_int)
            ),
            get_shader_info_log: load_proc!(
                "glGetShaderInfoLog",
                unsafe extern "system" fn(u32, c_int, *mut c_int, *mut c_char)
            ),
            delete_shader: load_proc!("glDeleteShader", unsafe extern "system" fn(u32)),
            create_program: load_proc!("glCreateProgram", unsafe extern "system" fn() -> u32),
            attach_shader: load_proc!("glAttachShader", unsafe extern "system" fn(u32, u32)),
            link_program: load_proc!("glLinkProgram", unsafe extern "system" fn(u32)),
            get_program_iv: load_proc!(
                "glGetProgramiv",
                unsafe extern "system" fn(u32, u32, *mut c_int)
            ),
            get_program_info_log: load_proc!(
                "glGetProgramInfoLog",
                unsafe extern "system" fn(u32, c_int, *mut c_int, *mut c_char)
            ),
            delete_program: load_proc!("glDeleteProgram", unsafe extern "system" fn(u32)),
            use_program: load_proc!("glUseProgram", unsafe extern "system" fn(u32)),
            get_uniform_location: load_proc!(
                "glGetUniformLocation",
                unsafe extern "system" fn(u32, *const c_char) -> c_int
            ),
            get_attrib_location: load_proc!(
                "glGetAttribLocation",
                unsafe extern "system" fn(u32, *const c_char) -> c_int
            ),
            uniform_matrix_4fv: load_proc!(
                "glUniformMatrix4fv",
                unsafe extern "system" fn(c_int, c_int, u8, *const f32)
            ),
            uniform_4f: load_proc!(
                "glUniform4f",
                unsafe extern "system" fn(c_int, f32, f32, f32, f32)
            ),
            uniform_3f: load_proc!(
                "glUniform3f",
                unsafe extern "system" fn(c_int, f32, f32, f32)
            ),
            uniform_2f: load_proc!("glUniform2f", unsafe extern "system" fn(c_int, f32, f32)),
            uniform_1i: load_proc!("glUniform1i", unsafe extern "system" fn(c_int, c_int)),
            vertex_attrib_pointer: load_proc!(
                "glVertexAttribPointer",
                unsafe extern "system" fn(u32, c_int, u32, u8, c_int, *const c_void)
            ),
            enable_vertex_attrib_array: load_proc!(
                "glEnableVertexAttribArray",
                unsafe extern "system" fn(u32)
            ),
            disable_vertex_attrib_array: load_proc!(
                "glDisableVertexAttribArray",
                unsafe extern "system" fn(u32)
            ),
            draw_elements: load_proc!(
                "glDrawElements",
                unsafe extern "system" fn(u32, c_int, u32, *const c_void)
            ),
        })
    }
}

#[derive(Clone, Copy)]
struct GlShaderProgram {
    program: u32,
    u_projection: c_int,
    u_view: c_int,
    u_model: c_int,
    u_albedo: c_int,
    u_texture: c_int,
    u_use_texture: c_int,
    u_light_dir: c_int,
    u_light_color: c_int,
    u_ambient: c_int,
    a_position: c_int,
    a_uv: c_int,
    a_normal: c_int,
}

/// Compiled standard material programs and the entry points that operate on them.
///
/// Lit variants are best-effort: a compilation or link failure leaves the corresponding
/// `Option` as `None` so drawing falls back to the base program (or fixed-function
/// rendering when the base shader state itself is unavailable).
struct ShaderState {
    api: ShaderApi,
    untextured: GlShaderProgram,
    textured: GlShaderProgram,
    lit_untextured: Option<GlShaderProgram>,
    lit_textured: Option<GlShaderProgram>,
}

fn shader_log_message(log: &[u8], length: c_int) -> String {
    let available = usize::try_from(length).unwrap_or(0).min(log.len());
    let bytes = &log[..available];
    let end = bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_string()
}

fn compile_shader_stage_report(api: &ShaderApi, stage: u32, source: &str) -> Result<u32, String> {
    let length =
        c_int::try_from(source.len()).map_err(|_| "shader source is too large".to_string())?;
    // SAFETY: the owning context is current; source stays alive across `glShaderSource`
    // and `length` describes exactly its byte count.
    unsafe {
        let shader = (api.create_shader)(stage);
        if shader == 0 {
            return Err("glCreateShader returned 0".into());
        }
        let source_pointer = source.as_ptr().cast::<c_char>();
        (api.shader_source)(shader, 1, &source_pointer, &length);
        (api.compile_shader)(shader);
        let mut status: c_int = 0;
        (api.get_shader_iv)(shader, GL_COMPILE_STATUS, &mut status);
        if status == 0 {
            let mut log = [0_u8; 512];
            let mut log_length: c_int = 0;
            (api.get_shader_info_log)(
                shader,
                c_int::try_from(log.len()).unwrap_or(c_int::MAX),
                &mut log_length,
                log.as_mut_ptr().cast::<c_char>(),
            );
            let message = shader_log_message(&log, log_length);
            (api.delete_shader)(shader);
            let stage_name = if stage == GL_VERTEX_SHADER {
                "vertex"
            } else {
                "fragment"
            };
            return Err(if message.is_empty() {
                format!("GLSL {stage_name} shader compilation failed")
            } else {
                format!("GLSL {stage_name} shader compilation failed: {message}")
            });
        }
        Ok(shader)
    }
}

fn compile_shader_stage(api: &ShaderApi, stage: u32, source: &str) -> Option<u32> {
    compile_shader_stage_report(api, stage, source).ok()
}

fn build_shader_program(
    api: &ShaderApi,
    source: &ShaderProgram,
    textured: bool,
    lit: bool,
) -> Option<GlShaderProgram> {
    let vertex = compile_shader_stage(api, GL_VERTEX_SHADER, &source.vertex)?;
    let Some(fragment) = compile_shader_stage(api, GL_FRAGMENT_SHADER, &source.fragment) else {
        // SAFETY: `vertex` was created in the current context and is deleted once.
        unsafe {
            (api.delete_shader)(vertex);
        }
        return None;
    };
    // SAFETY: shader objects were created in the current context; every created object is
    // deleted on both success and failure paths while the context is current.
    unsafe {
        let program = (api.create_program)();
        if program == 0 {
            (api.delete_shader)(vertex);
            (api.delete_shader)(fragment);
            return None;
        }
        (api.attach_shader)(program, vertex);
        (api.attach_shader)(program, fragment);
        (api.link_program)(program);
        (api.delete_shader)(vertex);
        (api.delete_shader)(fragment);
        let mut status: c_int = 0;
        (api.get_program_iv)(program, GL_LINK_STATUS, &mut status);
        if status == 0 {
            let mut log = [0; 256];
            let mut log_length: c_int = 0;
            (api.get_program_info_log)(
                program,
                c_int::try_from(log.len()).unwrap_or(c_int::MAX),
                &mut log_length,
                log.as_mut_ptr(),
            );
            let _ = log_length;
            (api.delete_program)(program);
            return None;
        }
        let u_projection = (api.get_uniform_location)(program, b"u_projection\0".as_ptr().cast());
        let u_view = (api.get_uniform_location)(program, b"u_view\0".as_ptr().cast());
        let u_model = (api.get_uniform_location)(program, b"u_model\0".as_ptr().cast());
        let u_albedo = (api.get_uniform_location)(program, b"u_albedo\0".as_ptr().cast());
        let (u_texture, u_use_texture) = if textured {
            (
                (api.get_uniform_location)(program, b"u_texture\0".as_ptr().cast()),
                (api.get_uniform_location)(program, b"u_use_texture\0".as_ptr().cast()),
            )
        } else {
            (-1, -1)
        };
        let (u_light_dir, u_light_color, u_ambient, a_normal) = if lit {
            (
                (api.get_uniform_location)(program, b"u_light_dir\0".as_ptr().cast()),
                (api.get_uniform_location)(program, b"u_light_color\0".as_ptr().cast()),
                (api.get_uniform_location)(program, b"u_ambient\0".as_ptr().cast()),
                (api.get_attrib_location)(program, b"a_normal\0".as_ptr().cast()),
            )
        } else {
            (-1, -1, -1, -1)
        };
        let a_position = (api.get_attrib_location)(program, b"a_position\0".as_ptr().cast());
        let a_uv = (api.get_attrib_location)(program, b"a_uv\0".as_ptr().cast());
        let valid = u_projection >= 0
            && u_view >= 0
            && u_model >= 0
            && u_albedo >= 0
            && a_position >= 0
            && (!textured || (u_texture >= 0 && u_use_texture >= 0 && a_uv >= 0))
            && (!lit
                || (u_light_dir >= 0 && u_light_color >= 0 && u_ambient >= 0 && a_normal >= 0));
        if !valid {
            (api.delete_program)(program);
            return None;
        }
        Some(GlShaderProgram {
            program,
            u_projection,
            u_view,
            u_model,
            u_albedo,
            u_texture,
            u_use_texture,
            u_light_dir,
            u_light_color,
            u_ambient,
            a_position,
            a_uv,
            a_normal,
        })
    }
}

impl ShaderState {
    fn load() -> Option<Self> {
        let api = ShaderApi::load()?;
        let untextured =
            build_shader_program(&api, &standard_material_shader(false), false, false)?;
        let Some(textured) =
            build_shader_program(&api, &standard_material_shader(true), true, false)
        else {
            // SAFETY: program id belongs to the current context and is deleted once.
            unsafe {
                (api.delete_program)(untextured.program);
            }
            return None;
        };
        // Lit programs are optional: any failure keeps the base shader path intact.
        let lit_untextured =
            build_shader_program(&api, &standard_material_shader_lit(false), false, true);
        let lit_textured =
            build_shader_program(&api, &standard_material_shader_lit(true), true, true);
        Some(Self {
            api,
            untextured,
            textured,
            lit_untextured,
            lit_textured,
        })
    }

    fn destroy(&self) {
        // SAFETY: program ids belong to the current context and are deleted exactly once
        // by the renderer that owns them. `ShaderState` is moved out of `GlRenderer` via
        // `Option::take`, so subsequent release calls cannot delete them again.
        unsafe {
            (self.api.use_program)(0);
            (self.api.delete_program)(self.untextured.program);
            (self.api.delete_program)(self.textured.program);
            if let Some(program) = self.lit_untextured.as_ref() {
                (self.api.delete_program)(program.program);
            }
            if let Some(program) = self.lit_textured.as_ref() {
                (self.api.delete_program)(program.program);
            }
        }
    }
}

/// GLSL 120 vertex shader mapping top-left physical pixel positions to clip space.
///
/// Positions are divided by the physical viewport so UI coordinates stay in the same
/// top-left pixel space as [`crate::ui_core::UiDrawList`] vertices.
const UI_VERTEX_SHADER_SOURCE: &str = "\
#version 120
attribute vec2 a_pos;
attribute vec2 a_uv;
attribute vec4 a_color;
uniform vec2 u_viewport;
varying vec2 v_uv;
varying vec4 v_color;
void main() {
    gl_Position = vec4(
        a_pos.x / u_viewport.x * 2.0 - 1.0,
        1.0 - a_pos.y / u_viewport.y * 2.0,
        0.0,
        1.0
    );
    v_uv = a_uv;
    v_color = a_color;
}
";

/// GLSL 120 fragment shader matching the UI-054a software reference semantics.
///
/// `Rect` batches use the interpolated vertex colour (`u_textured == 0`); `Text` and
/// `Sdf` batches sample the atlas, multiplying RGB and alpha by the texel (`u_textured
/// != 0`). Output is premultiplied and blended with `GL_ONE` /
/// `GL_ONE_MINUS_SRC_ALPHA`.
const UI_FRAGMENT_SHADER_SOURCE: &str = "\
#version 120
uniform sampler2D u_texture;
uniform int u_textured;
varying vec2 v_uv;
varying vec4 v_color;
void main() {
    vec4 c = v_color;
    if (u_textured != 0) {
        vec4 t = texture2D(u_texture, v_uv);
        c.rgb *= t.rgb;
        c.a *= t.a;
    }
    gl_FragColor = vec4(c.rgb * c.a, c.a);
}
";

/// Interleaved UI vertex layout: position (2 f32), UV (2 f32), color (4 f32).
const UI_VERTEX_STRIDE: c_int = 32;
const UI_UV_OFFSET: usize = 8;
const UI_COLOR_OFFSET: usize = 16;

#[derive(Clone, Copy)]
struct UiShaderProgram {
    program: u32,
    u_viewport: c_int,
    u_texture: c_int,
    u_textured: c_int,
    a_pos: c_int,
    a_uv: c_int,
    a_color: c_int,
}

enum UiShaderState {
    Unloaded,
    Ready {
        api: ShaderApi,
        program: UiShaderProgram,
    },
    Failed(String),
}

fn build_ui_shader_program(api: &ShaderApi) -> Result<UiShaderProgram, String> {
    let vertex = compile_shader_stage_report(api, GL_VERTEX_SHADER, UI_VERTEX_SHADER_SOURCE)?;
    let fragment =
        match compile_shader_stage_report(api, GL_FRAGMENT_SHADER, UI_FRAGMENT_SHADER_SOURCE) {
            Ok(shader) => shader,
            Err(error) => {
                // SAFETY: `vertex` was created above in the current context.
                unsafe {
                    (api.delete_shader)(vertex);
                }
                return Err(error);
            }
        };
    // SAFETY: shader and program objects are created in the current context and every
    // created object is deleted on both success and failure paths.
    unsafe {
        let program = (api.create_program)();
        if program == 0 {
            (api.delete_shader)(vertex);
            (api.delete_shader)(fragment);
            return Err("glCreateProgram returned 0 for the UI shader".into());
        }
        (api.attach_shader)(program, vertex);
        (api.attach_shader)(program, fragment);
        (api.link_program)(program);
        (api.delete_shader)(vertex);
        (api.delete_shader)(fragment);
        let mut status: c_int = 0;
        (api.get_program_iv)(program, GL_LINK_STATUS, &mut status);
        if status == 0 {
            let mut log = [0_u8; 512];
            let mut log_length: c_int = 0;
            (api.get_program_info_log)(
                program,
                c_int::try_from(log.len()).unwrap_or(c_int::MAX),
                &mut log_length,
                log.as_mut_ptr().cast::<c_char>(),
            );
            let message = shader_log_message(&log, log_length);
            (api.delete_program)(program);
            return Err(if message.is_empty() {
                "UI shader program link failed".into()
            } else {
                format!("UI shader program link failed: {message}")
            });
        }
        let u_viewport = (api.get_uniform_location)(program, b"u_viewport\0".as_ptr().cast());
        let u_texture = (api.get_uniform_location)(program, b"u_texture\0".as_ptr().cast());
        let u_textured = (api.get_uniform_location)(program, b"u_textured\0".as_ptr().cast());
        let a_pos = (api.get_attrib_location)(program, b"a_pos\0".as_ptr().cast());
        let a_uv = (api.get_attrib_location)(program, b"a_uv\0".as_ptr().cast());
        let a_color = (api.get_attrib_location)(program, b"a_color\0".as_ptr().cast());
        if u_viewport < 0 || u_texture < 0 || u_textured < 0 || a_pos < 0 || a_uv < 0 || a_color < 0
        {
            (api.delete_program)(program);
            return Err("UI shader program is missing required uniforms or attributes".into());
        }
        Ok(UiShaderProgram {
            program,
            u_viewport,
            u_texture,
            u_textured,
            a_pos,
            a_uv,
            a_color,
        })
    }
}

struct GlRenderTarget {
    framebuffer: u32,
    color_texture: u32,
    depth_renderbuffer: u32,
    #[allow(dead_code)]
    width: u32,
    #[allow(dead_code)]
    height: u32,
}

/// Apply the fixed render state once a fresh context is current.
pub fn initialize_context() {
    // SAFETY: the caller must have made a valid OpenGL context current on this thread.
    unsafe {
        glClearColor(0.02, 0.02, 0.03, 1.0);
        glClearDepth(1.0);
        glEnable(GL_DEPTH_TEST);
    }
}

fn destroy_render_target_objects(
    fbo: FboApi,
    framebuffer: u32,
    color_texture: u32,
    depth_renderbuffer: u32,
) {
    // SAFETY: nonzero ids were created in the current context and are deleted once.
    unsafe {
        if framebuffer != 0 {
            (fbo.delete_framebuffers)(1, &framebuffer);
        }
        if color_texture != 0 {
            glDeleteTextures(1, &color_texture);
        }
        if depth_renderbuffer != 0 {
            (fbo.delete_renderbuffers)(1, &depth_renderbuffer);
        }
    }
}

fn create_render_target_objects(
    fbo: FboApi,
    restore_fbo: u32,
    width: u32,
    height: u32,
) -> Result<(u32, u32, u32), String> {
    let width_i =
        c_int::try_from(width).map_err(|_| "render target width is too large".to_string())?;
    let height_i =
        c_int::try_from(height).map_err(|_| "render target height is too large".to_string())?;
    let mut color_texture = 0_u32;
    let mut framebuffer = 0_u32;
    let mut depth_renderbuffer = 0_u32;
    // SAFETY: the owning context is current; the ids are valid out-parameters and a
    // null pixel pointer is a valid storage-only call to `glTexImage2D`.
    unsafe {
        glGetError();
        glGenTextures(1, &mut color_texture);
        if color_texture != 0 {
            glBindTexture(GL_TEXTURE_2D, color_texture);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glTexImage2D(
                GL_TEXTURE_2D,
                0,
                GL_RGBA as c_int,
                width_i,
                height_i,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                ptr::null(),
            );
            glBindTexture(GL_TEXTURE_2D, 0);
            (fbo.gen_framebuffers)(1, &mut framebuffer);
        }
        if framebuffer != 0 {
            (fbo.bind_framebuffer)(GL_FRAMEBUFFER, framebuffer);
            (fbo.framebuffer_texture_2d)(
                GL_FRAMEBUFFER,
                GL_COLOR_ATTACHMENT0,
                GL_TEXTURE_2D,
                color_texture,
                0,
            );
            (fbo.gen_renderbuffers)(1, &mut depth_renderbuffer);
        }
        if depth_renderbuffer != 0 {
            (fbo.bind_renderbuffer)(GL_RENDERBUFFER, depth_renderbuffer);
            (fbo.renderbuffer_storage)(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, width_i, height_i);
            (fbo.framebuffer_renderbuffer)(
                GL_FRAMEBUFFER,
                GL_DEPTH_ATTACHMENT,
                GL_RENDERBUFFER,
                depth_renderbuffer,
            );
            (fbo.bind_renderbuffer)(GL_RENDERBUFFER, 0);
        }
    }
    let created = color_texture != 0 && framebuffer != 0 && depth_renderbuffer != 0;
    // SAFETY: reads and clears GL errors and, when complete, queries framebuffer status.
    let creation_error = unsafe { glGetError() };
    let status = if created {
        // SAFETY: `framebuffer` is bound in the current context.
        unsafe { (fbo.check_framebuffer_status)(GL_FRAMEBUFFER) }
    } else {
        0
    };
    let status_error = unsafe { glGetError() };
    // SAFETY: restores whatever framebuffer was bound before this allocation.
    unsafe {
        (fbo.bind_framebuffer)(GL_FRAMEBUFFER, restore_fbo);
    }
    let error = if creation_error != 0 {
        creation_error
    } else {
        status_error
    };
    if created && status == GL_FRAMEBUFFER_COMPLETE && error == GL_NO_ERROR {
        Ok((framebuffer, color_texture, depth_renderbuffer))
    } else {
        destroy_render_target_objects(fbo, framebuffer, color_texture, depth_renderbuffer);
        if !created {
            Err("failed to create framebuffer objects for render target".into())
        } else if status != GL_FRAMEBUFFER_COMPLETE {
            Err(format!("framebuffer is incomplete (status {status:#010X})"))
        } else {
            Err(format!(
                "OpenGL render target creation error: {error:#010X}"
            ))
        }
    }
}

/// Pixel scissor rectangle in OpenGL's bottom-left window coordinates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct GlScissor {
    x: i32,
    y: i32,
    width: i32,
    height: i32,
}

/// Convert a top-left-origin physical pixel clip rectangle into an OpenGL
/// bottom-left scissor rectangle clipped to `viewport`.
///
/// Bounds are rounded outward (`floor(min)`, `ceil(max)`) and clamped to the
/// viewport exactly like the software reference renderer in `crate::ui_render`.
/// Returns `None` when the effective rectangle is empty or cannot be represented
/// in OpenGL's signed integer coordinates.
fn ui_scissor_rect(clip: ClipRect, viewport: [u32; 2]) -> Option<GlScissor> {
    if viewport[0] == 0 || viewport[1] == 0 {
        return None;
    }
    let rect = clip.rect();
    if !rect.min.x.is_finite()
        || !rect.min.y.is_finite()
        || !rect.max.x.is_finite()
        || !rect.max.y.is_finite()
        || rect.max.x <= rect.min.x
        || rect.max.y <= rect.min.y
    {
        return None;
    }
    let width = f64::from(viewport[0]);
    let height = f64::from(viewport[1]);
    let x0 = f64::from(rect.min.x).floor().clamp(0.0, width);
    let x1 = f64::from(rect.max.x).ceil().clamp(0.0, width);
    let y0 = f64::from(rect.min.y).floor().clamp(0.0, height);
    let y1 = f64::from(rect.max.y).ceil().clamp(0.0, height);
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    let x0 = x0 as u32;
    let x1 = x1 as u32;
    let y0 = y0 as u32;
    let y1 = y1 as u32;
    let flipped_y = viewport[1].checked_sub(y1)?;
    Some(GlScissor {
        x: i32::try_from(x0).ok()?,
        y: i32::try_from(flipped_y).ok()?,
        width: i32::try_from(x1.checked_sub(x0)?).ok()?,
        height: i32::try_from(y1.checked_sub(y0)?).ok()?,
    })
}

/// Normalize an 8-bit UI colour to straight `0..=1` floats for vertex attributes.
fn ui_color_to_f32(color: Color) -> [f32; 4] {
    [
        f32::from(color.r) / 255.0,
        f32::from(color.g) / 255.0,
        f32::from(color.b) / 255.0,
        f32::from(color.a) / 255.0,
    ]
}

/// Whether a UI batch has any geometry to draw.
fn ui_batch_has_draw(batch: &UiBatch) -> bool {
    !batch.vertices.is_empty() && !batch.indices.is_empty()
}

/// Interleave UI vertices as `pos2/uv2/color4` floats matching [`UI_VERTEX_STRIDE`].
fn ui_vertex_buffer(vertices: &[UiVertex]) -> Vec<f32> {
    let mut buffer = Vec::with_capacity(vertices.len().saturating_mul(8));
    for vertex in vertices {
        let color = ui_color_to_f32(vertex.color);
        buffer.extend_from_slice(&[
            vertex.pos.x,
            vertex.pos.y,
            vertex.uv.x,
            vertex.uv.y,
            color[0],
            color[1],
            color[2],
            color[3],
        ]);
    }
    buffer
}

fn validate_ui_atlas(texture: &TextureAsset) -> Result<(), &'static str> {
    if texture.width == 0 || texture.height == 0 {
        return Err("dimensions must be nonzero");
    }
    if c_int::try_from(texture.width).is_err() || c_int::try_from(texture.height).is_err() {
        return Err("dimensions exceed OpenGL limits");
    }
    let width = usize::try_from(texture.width).map_err(|_| "width overflows usize")?;
    let height = usize::try_from(texture.height).map_err(|_| "height overflows usize")?;
    let expected = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or("pixel byte length overflows usize")?;
    if texture.rgba8.len() != expected {
        return Err("pixel payload length mismatch");
    }
    Ok(())
}

fn validate_ui_submission(
    list: &UiDrawList,
    atlases: &BTreeMap<u32, TextureAsset>,
    viewport: [u32; 2],
) -> Result<(), String> {
    if viewport[0] == 0 || viewport[1] == 0 {
        return Err("UI viewport is zero".into());
    }
    if c_int::try_from(viewport[0]).is_err() || c_int::try_from(viewport[1]).is_err() {
        return Err("UI viewport dimensions are too large".into());
    }
    list.validate()
        .map_err(|error| format!("invalid UI draw list: {error}"))?;
    for (batch_index, batch) in list.batches.iter().enumerate() {
        let vertex_count = u32::try_from(batch.vertices.len())
            .map_err(|_| format!("UI batch {batch_index} vertex count exceeds u32"))?;
        if batch.indices.len() % 3 != 0 {
            return Err(format!(
                "invalid UI batch {batch_index}: index count must be a multiple of 3"
            ));
        }
        for &index in &batch.indices {
            if index >= vertex_count {
                return Err(format!(
                    "UI batch {batch_index} index {index} is out of range"
                ));
            }
        }
        for vertex in &batch.vertices {
            if !vertex.pos.x.is_finite()
                || !vertex.pos.y.is_finite()
                || !vertex.uv.x.is_finite()
                || !vertex.uv.y.is_finite()
            {
                return Err(format!("non-finite UI geometry in batch {batch_index}"));
            }
        }
        if let Some(clip) = batch.scissor {
            let rect = clip.rect();
            if !rect.min.x.is_finite()
                || !rect.min.y.is_finite()
                || !rect.max.x.is_finite()
                || !rect.max.y.is_finite()
                || rect.max.x < rect.min.x
                || rect.max.y < rect.min.y
            {
                return Err(format!("invalid UI scissor in batch {batch_index}"));
            }
        }
        match batch.shader {
            UiShader::Rect => {}
            UiShader::Text | UiShader::Sdf => {
                let texture = atlases
                    .get(&batch.atlas_id)
                    .ok_or_else(|| format!("missing UI atlas {}", batch.atlas_id))?;
                validate_ui_atlas(texture)
                    .map_err(|reason| format!("invalid UI atlas {}: {reason}", batch.atlas_id))?;
            }
        }
    }
    Ok(())
}

fn upload_ui_atlas_texture(texture: &TextureAsset) -> Result<u32, String> {
    validate_ui_atlas(texture).map_err(|reason| format!("invalid UI atlas: {reason}"))?;
    let width =
        c_int::try_from(texture.width).map_err(|_| "UI atlas width is too large".to_string())?;
    let height =
        c_int::try_from(texture.height).map_err(|_| "UI atlas height is too large".to_string())?;
    let mut id = 0_u32;
    // SAFETY: the owning context is current; `id` is a valid out-parameter and the
    // pixel slice stays alive for the duration of `glTexImage2D`.
    unsafe {
        glGetError();
        glGenTextures(1, &mut id);
        if id == 0 {
            return Err("glGenTextures failed for a UI atlas".into());
        }
        glBindTexture(GL_TEXTURE_2D, id);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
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
        let error = glGetError();
        if error != GL_NO_ERROR {
            glBindTexture(GL_TEXTURE_2D, 0);
            glDeleteTextures(1, &id);
            return Err(format!("OpenGL UI atlas upload error: {error:#010X}"));
        }
    }
    Ok(id)
}

/// Restores the OpenGL state borrowed by [`Renderer::submit_ui`] and deletes the
/// temporary UI atlas textures on both success and error paths.
struct UiDrawCleanup {
    api: ShaderApi,
    attrib_locations: [u32; 3],
    textures: Vec<u32>,
}

impl UiDrawCleanup {
    fn new(api: ShaderApi, program: UiShaderProgram) -> Self {
        Self {
            api,
            attrib_locations: [
                program.a_pos as u32,
                program.a_uv as u32,
                program.a_color as u32,
            ],
            textures: Vec::new(),
        }
    }
}

impl Drop for UiDrawCleanup {
    fn drop(&mut self) {
        // SAFETY: the guard only lives inside `render_ui_batches`, which requires the
        // owning GL context to be current. Attribute locations, program and textures were
        // created or enabled by this UI submission and are released exactly once here.
        unsafe {
            for location in self.attrib_locations {
                (self.api.disable_vertex_attrib_array)(location);
            }
            glBindTexture(GL_TEXTURE_2D, 0);
            for &texture in &self.textures {
                glDeleteTextures(1, &texture);
            }
            (self.api.use_program)(0);
            glDisable(GL_SCISSOR_TEST);
            glDisable(GL_BLEND);
            glEnable(GL_DEPTH_TEST);
        }
    }
}

fn ui_atlas_texture(
    batch: &UiBatch,
    atlases: &BTreeMap<u32, TextureAsset>,
    cleanup: &mut UiDrawCleanup,
    atlas_textures: &mut BTreeMap<u32, u32>,
) -> Result<u32, String> {
    if let Some(&texture) = atlas_textures.get(&batch.atlas_id) {
        return Ok(texture);
    }
    let asset = atlases
        .get(&batch.atlas_id)
        .ok_or_else(|| format!("missing UI atlas {}", batch.atlas_id))?;
    let id = upload_ui_atlas_texture(asset)?;
    cleanup.textures.push(id);
    atlas_textures.insert(batch.atlas_id, id);
    Ok(id)
}

fn draw_ui_batch(
    batch: &UiBatch,
    atlases: &BTreeMap<u32, TextureAsset>,
    viewport: [u32; 2],
    api: ShaderApi,
    program: UiShaderProgram,
    cleanup: &mut UiDrawCleanup,
    atlas_textures: &mut BTreeMap<u32, u32>,
) -> Result<(), String> {
    if !ui_batch_has_draw(batch) {
        return Ok(());
    }
    let scissor = match batch.scissor {
        Some(clip) => match ui_scissor_rect(clip, viewport) {
            Some(rect) => Some(rect),
            None => return Ok(()),
        },
        None => None,
    };
    let textured = matches!(batch.shader, UiShader::Text | UiShader::Sdf);
    let texture = if textured {
        ui_atlas_texture(batch, atlases, cleanup, atlas_textures)?
    } else {
        0
    };
    let index_count = c_int::try_from(batch.indices.len())
        .ok()
        .filter(|&count| count > 0)
        .ok_or_else(|| format!("invalid UI batch index count {}", batch.indices.len()))?;
    let interleaved = ui_vertex_buffer(&batch.vertices);
    // SAFETY: the owning context is current; the program and attribute locations were
    // validated during link, `interleaved` holds 8 f32 per vertex and stays alive until
    // the draw returns, and `batch.indices` is a valid u32 slice of `index_count` entries.
    unsafe {
        if let Some(rect) = scissor {
            glEnable(GL_SCISSOR_TEST);
            glScissor(rect.x, rect.y, rect.width, rect.height);
        } else {
            glDisable(GL_SCISSOR_TEST);
        }
        if textured {
            glBindTexture(GL_TEXTURE_2D, texture);
            (api.uniform_1i)(program.u_textured, 1);
        } else {
            glBindTexture(GL_TEXTURE_2D, 0);
            (api.uniform_1i)(program.u_textured, 0);
        }
        let base = interleaved.as_ptr().cast::<u8>();
        let position_location = program.a_pos as u32;
        let uv_location = program.a_uv as u32;
        let color_location = program.a_color as u32;
        (api.vertex_attrib_pointer)(
            position_location,
            2,
            GL_FLOAT,
            0,
            UI_VERTEX_STRIDE,
            base.cast::<c_void>(),
        );
        (api.vertex_attrib_pointer)(
            uv_location,
            2,
            GL_FLOAT,
            0,
            UI_VERTEX_STRIDE,
            base.add(UI_UV_OFFSET).cast::<c_void>(),
        );
        (api.vertex_attrib_pointer)(
            color_location,
            4,
            GL_FLOAT,
            0,
            UI_VERTEX_STRIDE,
            base.add(UI_COLOR_OFFSET).cast::<c_void>(),
        );
        (api.draw_elements)(
            GL_TRIANGLES,
            index_count,
            GL_UNSIGNED_INT,
            batch.indices.as_ptr().cast::<c_void>(),
        );
        let error = glGetError();
        if error == GL_NO_ERROR {
            Ok(())
        } else {
            Err(format!("OpenGL UI draw error: {error:#010X}"))
        }
    }
}

fn render_ui_batches(
    list: &UiDrawList,
    atlases: &BTreeMap<u32, TextureAsset>,
    viewport: [u32; 2],
    api: ShaderApi,
    program: UiShaderProgram,
) -> Result<(), String> {
    // SAFETY: the owning context is current; stale errors from earlier work are drained
    // so failures below are attributed to this UI submission.
    unsafe {
        glGetError();
    }
    let mut cleanup = UiDrawCleanup::new(api, program);
    // SAFETY: the owning context is current and the UI program was linked in it.
    unsafe {
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        glDisable(GL_SCISSOR_TEST);
        (api.use_program)(program.program);
        (api.uniform_2f)(program.u_viewport, viewport[0] as f32, viewport[1] as f32);
        (api.uniform_1i)(program.u_texture, 0);
        (api.enable_vertex_attrib_array)(program.a_pos as u32);
        (api.enable_vertex_attrib_array)(program.a_uv as u32);
        (api.enable_vertex_attrib_array)(program.a_color as u32);
    }
    let mut atlas_textures = BTreeMap::new();
    for batch in &list.batches {
        draw_ui_batch(
            batch,
            atlases,
            viewport,
            api,
            program,
            &mut cleanup,
            &mut atlas_textures,
        )?;
    }
    Ok(())
}

/// Renderer state shared by WGL and GLX contexts. Native context objects stay in the
/// platform modules; the `unsafe` calls inside this type are valid while that context is
/// current on the calling thread.
pub struct GlRenderer {
    viewport: [u32; 2],
    meshes: BTreeMap<ResourceHandle, MeshAsset>,
    textures: BTreeMap<ResourceHandle, u32>,
    materials: BTreeMap<ResourceHandle, Material>,
    render_targets: BTreeMap<ResourceHandle, GlRenderTarget>,
    bound_target: Option<ResourceHandle>,
    fbo: Option<FboApi>,
    shaders: Option<ShaderState>,
    ui_shader: UiShaderState,
    view: Mat4,
    projection: Mat4,
}

impl Default for GlRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl GlRenderer {
    pub fn new() -> Self {
        // The platform adapters make the context current before constructing the renderer.
        let shaders = ShaderState::load();
        // Probe setup may leave GL errors on failure paths; clear them so they are not
        // reported as errors of the first frame.
        // SAFETY: reads and clears GL's per-thread error flag while the context is current.
        unsafe {
            glGetError();
        }
        Self {
            viewport: [1, 1],
            meshes: BTreeMap::new(),
            textures: BTreeMap::new(),
            materials: BTreeMap::new(),
            render_targets: BTreeMap::new(),
            bound_target: None,
            fbo: FboApi::load(),
            shaders,
            ui_shader: UiShaderState::Unloaded,
            view: identity(),
            projection: identity(),
        }
    }

    fn ensure_ui_shader(&mut self) -> Result<(ShaderApi, UiShaderProgram), String> {
        match &self.ui_shader {
            UiShaderState::Ready { api, program } => return Ok((*api, *program)),
            UiShaderState::Failed(message) => return Err(message.clone()),
            UiShaderState::Unloaded => {}
        }
        let loaded = match ShaderApi::load() {
            Some(api) => build_ui_shader_program(&api).map(|program| (api, program)),
            None => Err(
                "UI shader pipeline is unavailable: OpenGL shader entry points are \
                         missing"
                    .to_string(),
            ),
        };
        match loaded {
            Ok((api, program)) => {
                self.ui_shader = UiShaderState::Ready { api, program };
                Ok((api, program))
            }
            Err(message) => {
                self.ui_shader = UiShaderState::Failed(message.clone());
                Err(message)
            }
        }
    }

    /// Bind the shader program, set its stage uniforms, and bind the optional texture.
    ///
    /// # Safety
    /// The owning GL context must be current on this thread and `program` must be a
    /// linked program created in that context.
    unsafe fn bind_shader_draw_state(
        &self,
        api: &ShaderApi,
        program: &GlShaderProgram,
        material: &Material,
        model: &Mat4,
        texture: Option<u32>,
        lit: bool,
    ) {
        (api.use_program)(program.program);
        // `render.rs` matrices are stored column-major, matching OpenGL's default
        // non-transposed uniform layout.
        (api.uniform_matrix_4fv)(program.u_projection, 1, 0, self.projection.as_ptr());
        (api.uniform_matrix_4fv)(program.u_view, 1, 0, self.view.as_ptr());
        (api.uniform_matrix_4fv)(program.u_model, 1, 0, model.as_ptr());
        (api.uniform_4f)(
            program.u_albedo,
            material.albedo[0],
            material.albedo[1],
            material.albedo[2],
            material.albedo[3],
        );
        if lit {
            (api.uniform_3f)(
                program.u_light_dir,
                DEFAULT_LIGHT_DIR[0],
                DEFAULT_LIGHT_DIR[1],
                DEFAULT_LIGHT_DIR[2],
            );
            (api.uniform_3f)(
                program.u_light_color,
                DEFAULT_LIGHT_COLOR[0],
                DEFAULT_LIGHT_COLOR[1],
                DEFAULT_LIGHT_COLOR[2],
            );
            (api.uniform_3f)(
                program.u_ambient,
                DEFAULT_AMBIENT[0],
                DEFAULT_AMBIENT[1],
                DEFAULT_AMBIENT[2],
            );
        }
        if let Some(texture_id) = texture {
            glBindTexture(GL_TEXTURE_2D, texture_id);
            (api.uniform_1i)(program.u_texture, 0);
            (api.uniform_1i)(program.u_use_texture, 1);
        }
    }

    fn draw_indexed_shader(
        &self,
        mesh: &MeshAsset,
        material: &Material,
        model: &Mat4,
        texture: Option<u32>,
        indices: &[u32],
    ) -> Result<(), String> {
        let shaders = self
            .shaders
            .as_ref()
            .ok_or_else(|| "shader pipeline is unavailable".to_string())?;
        let count = c_int::try_from(indices.len())
            .map_err(|_| "draw index count is too large".to_string())?;
        let api = &shaders.api;
        let mesh_normals = mesh
            .normals()
            .filter(|normals| normals.len() == mesh.vertices.len());
        let lit_program = if mesh.has_normals() && mesh_normals.is_some() {
            if texture.is_some() {
                shaders.lit_textured.as_ref()
            } else {
                shaders.lit_untextured.as_ref()
            }
        } else {
            None
        };
        let program = if let Some(program) = lit_program {
            program
        } else if texture.is_some() {
            &shaders.textured
        } else {
            &shaders.untextured
        };
        let mut positions = Vec::with_capacity(mesh.vertices.len().saturating_mul(3));
        let mut uvs = Vec::with_capacity(mesh.vertices.len().saturating_mul(2));
        for vertex in &mesh.vertices {
            positions.extend_from_slice(&vertex.position);
            uvs.extend_from_slice(&vertex.uv);
        }
        let mut normals = Vec::new();
        if let Some(mesh_normals) = lit_program.and(mesh_normals) {
            normals.reserve(mesh.vertices.len().saturating_mul(3));
            for normal in mesh_normals {
                normals.extend_from_slice(normal);
            }
        }
        // SAFETY: the owning context is current, all arrays live until the draw returns,
        // and the program locations were validated when the program was linked.
        unsafe {
            self.bind_shader_draw_state(
                api,
                program,
                material,
                model,
                texture,
                lit_program.is_some(),
            );
            let position_location = program.a_position as u32;
            (api.enable_vertex_attrib_array)(position_location);
            (api.vertex_attrib_pointer)(
                position_location,
                3,
                GL_FLOAT,
                0,
                0,
                positions.as_ptr().cast(),
            );
            let uv_location = if program.a_uv >= 0 {
                let location = program.a_uv as u32;
                (api.enable_vertex_attrib_array)(location);
                (api.vertex_attrib_pointer)(location, 2, GL_FLOAT, 0, 0, uvs.as_ptr().cast());
                Some(location)
            } else {
                None
            };
            let normal_location = if lit_program.is_some() {
                let location = program.a_normal as u32;
                (api.enable_vertex_attrib_array)(location);
                (api.vertex_attrib_pointer)(location, 3, GL_FLOAT, 0, 0, normals.as_ptr().cast());
                Some(location)
            } else {
                None
            };
            (api.draw_elements)(
                GL_TRIANGLES,
                count,
                GL_UNSIGNED_INT,
                indices.as_ptr().cast::<c_void>(),
            );
            if let Some(location) = normal_location {
                (api.disable_vertex_attrib_array)(location);
            }
            if let Some(location) = uv_location {
                (api.disable_vertex_attrib_array)(location);
            }
            (api.disable_vertex_attrib_array)(position_location);
            if texture.is_some() {
                glBindTexture(GL_TEXTURE_2D, 0);
            }
            (api.use_program)(0);
        }
        Ok(())
    }

    fn bind_default_target(&mut self) {
        if let Some(fbo) = self.fbo {
            // SAFETY: the owning platform context is current on this thread.
            unsafe {
                (fbo.bind_framebuffer)(GL_FRAMEBUFFER, 0);
            }
        }
        self.bound_target = None;
    }

    fn delete_target_objects(&self, target: &GlRenderTarget) {
        if let Some(fbo) = self.fbo {
            // SAFETY: every id belongs to the current context and is deleted once.
            unsafe {
                (fbo.delete_framebuffers)(1, &target.framebuffer);
                glDeleteTextures(1, &target.color_texture);
                (fbo.delete_renderbuffers)(1, &target.depth_renderbuffer);
            }
        }
    }

    /// Read the currently bound framebuffer (an offscreen render target or the default
    /// back buffer) as tightly packed RGBA8 pixels. The returned rows are in OpenGL's
    /// bottom-up order; callers may flip them for image export.
    pub fn read_pixels(&mut self, width: u32, height: u32) -> Result<Vec<u8>, String> {
        if width == 0 || height == 0 {
            return Err("readback dimensions must be nonzero".into());
        }
        if width > 16_384 || height > 16_384 {
            return Err("readback dimensions are too large".into());
        }
        let width_i =
            c_int::try_from(width).map_err(|_| "readback width is too large".to_string())?;
        let height_i =
            c_int::try_from(height).map_err(|_| "readback height is too large".to_string())?;
        let byte_len = usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| "readback dimensions overflow".to_string())?;
        let mut pixels = vec![0_u8; byte_len];
        // SAFETY: the owning context is current, the buffer is writable for exactly
        // `width * height * 4` bytes, and GL_RGBA/GL_UNSIGNED_BYTE matches RGBA8.
        let error = unsafe {
            glGetError();
            glReadPixels(
                0,
                0,
                width_i,
                height_i,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                pixels.as_mut_ptr().cast(),
            );
            glGetError()
        };
        if error == GL_NO_ERROR {
            Ok(pixels)
        } else {
            Err(format!("OpenGL readback error: {error:#010X}"))
        }
    }

    /// Delete remaining GPU objects while the owning context is still current.
    pub fn delete_textures_for_drop(&mut self) {
        if let Some(shaders) = self.shaders.take() {
            shaders.destroy();
        }
        match std::mem::replace(&mut self.ui_shader, UiShaderState::Unloaded) {
            UiShaderState::Ready { api, program } => {
                // SAFETY: the program belongs to the current context and is deleted once.
                unsafe {
                    (api.use_program)(0);
                    (api.delete_program)(program.program);
                }
            }
            UiShaderState::Unloaded | UiShaderState::Failed(_) => {}
        }
        if let Some(fbo) = self.fbo {
            // SAFETY: the current context owns these objects; unbind before deletion.
            unsafe {
                (fbo.bind_framebuffer)(GL_FRAMEBUFFER, 0);
            }
            for target in self.render_targets.values() {
                self.delete_target_objects(target);
            }
        }
        let textures: Vec<u32> = self.textures.values().copied().collect();
        if !textures.is_empty() {
            // SAFETY: every id belongs to the current context and is deleted once.
            unsafe {
                glDeleteTextures(
                    c_int::try_from(textures.len()).unwrap_or(c_int::MAX),
                    textures.as_ptr(),
                );
            }
        }
        self.bound_target = None;
        self.meshes.clear();
        self.textures.clear();
        self.materials.clear();
        self.render_targets.clear();
    }
}

impl Renderer for GlRenderer {
    fn begin_frame(&mut self, viewport: [u32; 2]) -> Result<(), String> {
        if viewport[0] == 0 || viewport[1] == 0 {
            return Err("viewport dimensions must be nonzero".into());
        }
        self.viewport = viewport;
        self.bind_default_target();
        // SAFETY: the owning platform context is current for this thread.
        unsafe {
            glViewport(0, 0, viewport[0] as c_int, viewport[1] as c_int);
            glMatrixMode(GL_PROJECTION);
            glLoadMatrixf(self.projection.as_ptr());
            glMatrixMode(GL_MODELVIEW);
            glLoadMatrixf(self.view.as_ptr());
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn submit(&mut self, commands: &[DrawCommand]) -> Result<(), String> {
        for command in commands {
            // SAFETY: every GL call runs while the owning context is current.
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
                    DrawCommand::SetRenderTarget(target) => match target {
                        Some(handle) => {
                            let fbo = self.fbo.ok_or_else(|| {
                                "OpenGL framebuffer objects are not supported by this context"
                                    .to_string()
                            })?;
                            let framebuffer = self
                                .render_targets
                                .get(&handle)
                                .ok_or_else(|| format!("unknown render target handle {handle:?}"))?
                                .framebuffer;
                            (fbo.bind_framebuffer)(GL_FRAMEBUFFER, framebuffer);
                            self.bound_target = Some(handle);
                        }
                        None => self.bind_default_target(),
                    },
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
                        if self.shaders.is_some() {
                            self.draw_indexed_shader(
                                mesh_data,
                                material_data,
                                &model,
                                texture,
                                &mesh_data.indices[..count],
                            )?;
                        } else {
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
                                glVertex3f(
                                    vertex.position[0],
                                    vertex.position[1],
                                    vertex.position[2],
                                );
                            }
                            glEnd();
                            glBindTexture(GL_TEXTURE_2D, 0);
                        }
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
        // Never leave an offscreen target bound across frame/present boundaries.
        self.bind_default_target();
        Ok(())
    }

    /// Draw a UI draw list in batch order over the current framebuffer.
    ///
    /// The UI program is a GLSL 120 compatibility shader compiled lazily on the first
    /// non-empty submission; compilation/link errors are cached and returned as `Err`
    /// (callers can fall back to the `ui_render` software path). The submission borrows
    /// depth/cull/blend/scissor/program/attribute/texture state and restores the default
    /// renderer state (`GL_DEPTH_TEST` enabled, blend/scissor disabled, program 0,
    /// texture 0, UI attributes disabled) even when a draw fails. Atlas textures are
    /// uploaded temporarily per call and deleted before returning.
    fn submit_ui(
        &mut self,
        list: &UiDrawList,
        atlases: &BTreeMap<u32, TextureAsset>,
        viewport: [u32; 2],
    ) -> Result<(), String> {
        validate_ui_submission(list, atlases, viewport)?;
        if !list.batches.iter().any(ui_batch_has_draw) {
            return Ok(());
        }
        let (api, program) = self.ensure_ui_shader()?;
        render_ui_batches(list, atlases, viewport, api, program)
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
        // SAFETY: the owning context is current; `id` is a valid out-parameter and the
        // pixel slice stays alive for the duration of `glTexImage2D`.
        unsafe {
            glGetError();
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

    fn upload_render_target(
        &mut self,
        handle: ResourceHandle,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Err("render target dimensions must be nonzero".into());
        }
        if width > 16_384 || height > 16_384 {
            return Err("render target dimensions are too large".into());
        }
        if self.render_targets.contains_key(&handle) {
            return Err("render target handle is already uploaded".into());
        }
        let fbo = self.fbo.ok_or_else(|| {
            "OpenGL framebuffer objects are not supported by this context".to_string()
        })?;
        let restore_fbo = self
            .bound_target
            .and_then(|bound| self.render_targets.get(&bound))
            .map_or(0, |target| target.framebuffer);
        let (framebuffer, color_texture, depth_renderbuffer) =
            create_render_target_objects(fbo, restore_fbo, width, height)?;
        self.render_targets.insert(
            handle,
            GlRenderTarget {
                framebuffer,
                color_texture,
                depth_renderbuffer,
                width,
                height,
            },
        );
        Ok(())
    }

    fn release_resource(&mut self, handle: ResourceHandle) -> Result<(), String> {
        let mesh = self.meshes.remove(&handle).is_some();
        let material = self.materials.remove(&handle).is_some();
        let texture = self.textures.remove(&handle);
        if let Some(id) = texture {
            // SAFETY: `id` belongs to the current context and is released once.
            unsafe {
                glDeleteTextures(1, &id);
            }
        }
        let render_target = self.render_targets.remove(&handle);
        if render_target.is_some() && self.bound_target == Some(handle) {
            self.bind_default_target();
        }
        if let Some(target) = render_target.as_ref() {
            self.delete_target_objects(target);
        }
        if mesh || material || texture.is_some() || render_target.is_some() {
            Ok(())
        } else {
            Err(format!("unknown resource handle {handle:?}"))
        }
    }

    fn release_all(&mut self) -> Result<(), String> {
        self.delete_textures_for_drop();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui_core::{Rect, Vec2};

    fn clip(x0: f32, y0: f32, x1: f32, y1: f32) -> ClipRect {
        ClipRect::new(Rect::new(Vec2::new(x0, y0), Vec2::new(x1, y1)).expect("valid test rect"))
            .expect("valid clip")
    }

    fn vertex(x: f32, y: f32, u: f32, v: f32, color: Color) -> UiVertex {
        UiVertex::new(Vec2::new(x, y), Vec2::new(u, v), color, 0)
    }

    fn atlas(width: u32, height: u32, rgba8: Vec<u8>) -> BTreeMap<u32, TextureAsset> {
        let mut map = BTreeMap::new();
        map.insert(
            1,
            TextureAsset::new(width, height, rgba8).expect("valid test atlas"),
        );
        map
    }

    #[test]
    fn scissor_flips_y_and_rounds_outward() {
        assert_eq!(
            ui_scissor_rect(clip(10.0, 5.0, 20.0, 15.0), [100, 50]),
            Some(GlScissor {
                x: 10,
                y: 35,
                width: 10,
                height: 10,
            })
        );
        // Fractional bounds round outward: 1.2..2.2 -> 1..3.
        assert_eq!(
            ui_scissor_rect(clip(1.2, 1.2, 2.2, 2.2), [4, 4]),
            Some(GlScissor {
                x: 1,
                y: 1,
                width: 2,
                height: 2,
            })
        );
        // Partially outside the viewport clamps to the visible region.
        assert_eq!(
            ui_scissor_rect(clip(-5.0, -5.0, 2.0, 2.0), [4, 4]),
            Some(GlScissor {
                x: 0,
                y: 2,
                width: 2,
                height: 2,
            })
        );
        assert_eq!(
            ui_scissor_rect(clip(99.5, 49.5, 120.0, 70.0), [100, 50]),
            Some(GlScissor {
                x: 99,
                y: 0,
                width: 1,
                height: 1,
            })
        );
    }

    #[test]
    fn scissor_empty_outside_and_zero_viewport_are_skipped() {
        assert_eq!(ui_scissor_rect(clip(5.0, 5.0, 5.0, 5.0), [4, 4]), None);
        assert_eq!(
            ui_scissor_rect(clip(-10.0, -10.0, -1.0, -1.0), [4, 4]),
            None
        );
        assert_eq!(ui_scissor_rect(clip(10.0, 10.0, 20.0, 20.0), [4, 4]), None);
        assert_eq!(
            ui_scissor_rect(clip(0.0, 0.0, 4.0, 4.0), [4, 4]),
            Some(GlScissor {
                x: 0,
                y: 0,
                width: 4,
                height: 4,
            })
        );
        assert_eq!(ui_scissor_rect(clip(0.0, 0.0, 4.0, 4.0), [0, 4]), None);
        assert_eq!(ui_scissor_rect(clip(0.0, 0.0, 4.0, 4.0), [4, 0]), None);
    }

    #[test]
    fn ndc_conversion_matches_ui_vertex_shader_formula() {
        fn ndc(position: [f32; 2], viewport: [u32; 2]) -> [f32; 2] {
            let width = viewport[0] as f32;
            let height = viewport[1] as f32;
            [
                position[0] / width * 2.0 - 1.0,
                1.0 - position[1] / height * 2.0,
            ]
        }
        let viewport = [800, 600];
        assert_eq!(ndc([0.0, 0.0], viewport), [-1.0, 1.0]);
        assert_eq!(ndc([800.0, 0.0], viewport), [1.0, 1.0]);
        assert_eq!(ndc([0.0, 600.0], viewport), [-1.0, -1.0]);
        assert_eq!(ndc([800.0, 600.0], viewport), [1.0, -1.0]);
        assert_eq!(ndc([400.0, 300.0], viewport), [0.0, 0.0]);
    }

    #[test]
    fn color_normalization_maps_u8_to_unit_range() {
        assert_eq!(
            ui_color_to_f32(Color::new(0, 255, 128, 64)),
            [0.0, 1.0, 128.0 / 255.0, 64.0 / 255.0,]
        );
        assert_eq!(ui_color_to_f32(Color::TRANSPARENT), [0.0; 4]);
        assert_eq!(ui_color_to_f32(Color::WHITE), [1.0; 4]);
    }

    #[test]
    fn vertex_buffer_interleaves_pos_uv_color() {
        let vertices = [
            vertex(1.5, 2.5, 0.25, 0.75, Color::new(255, 0, 128, 64)),
            vertex(-1.0, 4.0, 1.0, 0.0, Color::WHITE),
        ];
        let buffer = ui_vertex_buffer(&vertices);
        assert_eq!(buffer.len(), 16);
        assert_eq!(
            buffer[..8],
            [1.5, 2.5, 0.25, 0.75, 1.0, 0.0, 128.0 / 255.0, 64.0 / 255.0,]
        );
        assert_eq!(buffer[8..], [-1.0, 4.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!((UI_VERTEX_STRIDE as usize), std::mem::size_of::<[f32; 8]>());
        assert_eq!(UI_UV_OFFSET, 2 * std::mem::size_of::<f32>());
        assert_eq!(UI_COLOR_OFFSET, 4 * std::mem::size_of::<f32>());
    }

    #[test]
    fn empty_batches_are_skipped_by_draw_helper() {
        let mut empty = UiBatch::new(0, UiShader::Rect, None);
        assert!(!ui_batch_has_draw(&empty));
        empty
            .vertices
            .push(vertex(0.0, 0.0, 0.0, 0.0, Color::WHITE));
        assert!(!ui_batch_has_draw(&empty));
        empty.indices.extend_from_slice(&[0, 0, 0]);
        assert!(ui_batch_has_draw(&empty));

        let mut list = UiDrawList::new();
        list.batches.push(UiBatch::new(0, UiShader::Rect, None));
        assert!(validate_ui_submission(&list, &BTreeMap::new(), [32, 32]).is_ok());
    }

    #[test]
    fn submission_validation_rejects_bad_inputs_without_gl() {
        let atlases = atlas(1, 1, vec![255, 255, 255, 255]);

        let empty = UiDrawList::new();
        assert_eq!(
            validate_ui_submission(&empty, &BTreeMap::new(), [0, 10]),
            Err("UI viewport is zero".into())
        );
        assert_eq!(
            validate_ui_submission(&empty, &BTreeMap::new(), [10, 0]),
            Err("UI viewport is zero".into())
        );
        assert!(validate_ui_submission(&empty, &BTreeMap::new(), [10, 10]).is_ok());

        let rect = Rect::new(Vec2::new(0.0, 0.0), Vec2::new(10.0, 10.0)).expect("valid rect");
        let mut rect_list = UiDrawList::new();
        rect_list
            .rect(rect, Color::RED, 0, UiShader::Rect)
            .expect("rect batch");
        assert!(validate_ui_submission(&rect_list, &BTreeMap::new(), [10, 10]).is_ok());

        let mut text_list = UiDrawList::new();
        text_list
            .rect(rect, Color::WHITE, 1, UiShader::Text)
            .expect("text batch");
        assert_eq!(
            validate_ui_submission(&text_list, &BTreeMap::new(), [10, 10]),
            Err("missing UI atlas 1".into())
        );
        assert!(validate_ui_submission(&text_list, &atlases, [10, 10]).is_ok());

        let mut sdf_list = UiDrawList::new();
        sdf_list
            .rect(rect, Color::WHITE, 9, UiShader::Sdf)
            .expect("sdf batch");
        assert_eq!(
            validate_ui_submission(&sdf_list, &atlases, [10, 10]),
            Err("missing UI atlas 9".into())
        );

        let mut bad_triples = UiDrawList::new();
        bad_triples.batches.push(UiBatch {
            atlas_id: 0,
            scissor: None,
            shader: UiShader::Rect,
            vertices: vec![vertex(0.0, 0.0, 0.0, 0.0, Color::RED)],
            indices: vec![0, 0],
        });
        let error = validate_ui_submission(&bad_triples, &BTreeMap::new(), [10, 10])
            .expect_err("index count must be a multiple of 3");
        assert!(error.contains("multiple of 3"), "unexpected error: {error}");

        let mut bad_index = UiDrawList::new();
        bad_index.batches.push(UiBatch {
            atlas_id: 0,
            scissor: None,
            shader: UiShader::Rect,
            vertices: vec![vertex(0.0, 0.0, 0.0, 0.0, Color::RED)],
            indices: vec![0, 0, 5],
        });
        assert!(validate_ui_submission(&bad_index, &BTreeMap::new(), [10, 10]).is_err());

        let mut corrupt_atlas = BTreeMap::new();
        corrupt_atlas.insert(
            1,
            TextureAsset {
                width: 2,
                height: 2,
                rgba8: vec![0; 4],
            },
        );
        let error = validate_ui_submission(&text_list, &corrupt_atlas, [10, 10])
            .expect_err("corrupt atlas payload must be rejected");
        assert!(
            error.contains("invalid UI atlas 1"),
            "unexpected error: {error}"
        );
    }
}
